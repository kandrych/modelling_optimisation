"""Consolidate warm-start histories for analysis without modifying source runs.

Only Python's standard library is required. This is an analysis snapshot, not
an optimiser checkpoint: no intensifier/optimisation state is fabricated.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile


MANIFEST = "consolidation.json"


def read_json(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def history_path(path):
    path = Path(path).expanduser().resolve()
    return path / "runhistory.json" if path.is_dir() else path


def exclusion(row, penalty_limit):
    if row.get("status") != 1:
        return "non_success"
    cost = row.get("cost")
    if not isinstance(cost, (int, float)) or not math.isfinite(cost):
        return "non_finite_cost"
    if cost >= penalty_limit:
        return "penalty_cost"
    if (row.get("additional_info") or {}).get("failure"):
        return "recorded_failure"
    return None


def same_realization(first, second):
    """Require identical results AND evidence of a copy, not just equal inputs."""
    if any(canonical(first.get(k)) != canonical(second.get(k))
           for k in ("status", "cost", "additional_info")):
        return False
    folder = (first.get("additional_info") or {}).get("trial_dir")
    if folder:
        return True  # Equality of additional_info above includes this folder.
    times = ("starttime", "endtime")
    if all(first.get(k, 0) > 0 and first.get(k) == second.get(k) for k in times):
        return True
    # This project's warm-start importer resets all timing fields to zero.
    def imported(row):
        return all(row.get(k) == 0 for k in (*times, "time", "cpu_time"))
    return imported(first) != imported(second)


def build_snapshot(inputs, penalty_limit=1e90):
    paths = [history_path(p) for p in inputs]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError("Provide at least two distinct source histories, oldest first.")
    roots = {p.parent.parent.parent for p in paths}
    if len(roots) != 1 or any(p.parent.parent.name != "optimization" for p in paths):
        raise ValueError("Sources must belong to the same RUN/optimization directory.")
    sources, spaces, scenarios = [], [], []
    for path in paths:
        if (path.parent / MANIFEST).exists():
            raise ValueError("Use original histories, not an already consolidated snapshot.")
        space = path.parent / "configspace.json"
        scenario = path.parent / "scenario.json"
        spaces.append(read_json(space))
        scenarios.append(read_json(scenario))
        sources.append(dict(path=str(path), sha256=file_hash(path),
            configspace_sha256=file_hash(space), scenario_sha256=file_hash(scenario)))
    if any(space != spaces[0] for space in spaces[1:]):
        raise ValueError("Source configuration spaces differ.")
    if len({canonical(s.get("max_budget")) for s in scenarios}) != 1:
        raise ValueError("Source maximum budgets differ.")

    configs, origins, config_ids, trials, keys, provenance, omitted = {}, {}, {}, [], {}, [], []
    input_count, duplicate_count = 0, 0
    for path in paths:
        payload = read_json(path)
        for index, original in enumerate(payload["data"]):
            if not isinstance(original, dict):
                raise ValueError("Only dictionary trial rows are supported.")
            input_count += 1
            source = dict(history_path=str(path), row_index=index,
                          config_id=original["config_id"])
            reason = exclusion(original, penalty_limit)
            if reason:
                omitted.append(dict(**source, reason=reason, trial=original))
                continue
            cfg = payload["configs"][str(original["config_id"])]
            cfg_key = canonical(cfg)
            key = canonical([cfg, original.get("instance"), original.get("seed"),
                             original.get("budget")])
            if key in keys:
                position = keys[key]
                if not same_realization(trials[position], original):
                    raise ValueError(f"Distinct successful realizations share a SMAC trial key: "
                                     f"{provenance[position]['sources'][0]} and {source}. "
                                     "Cannot collapse them without losing a genuine evaluation.")
                provenance[position]["sources"].append(source)
                duplicate_count += 1
                # Prefer actual execution timings over warm-start placeholder zeros.
                if original.get("endtime", 0) > trials[position].get("endtime", 0):
                    retained_id = trials[position]["config_id"]
                    trials[position] = deepcopy(original)
                    trials[position]["config_id"] = retained_id
                continue
            if cfg_key not in config_ids:
                cid = len(config_ids) + 1
                config_ids[cfg_key] = cid
                configs[str(cid)] = cfg
                origins[str(cid)] = payload.get("config_origins", {}).get(str(original["config_id"]))
            row = deepcopy(original)
            row["config_id"] = config_ids[cfg_key]
            keys[key] = len(trials)
            trials.append(row)
            provenance.append(dict(sources=[source]))
    if not trials:
        raise ValueError("No successful finite non-penalty trials to consolidate.")
    # Keep genuine execution chronology rather than the warm-start cost ordering.
    order = sorted(range(len(trials)), key=lambda i: trials[i].get("endtime", 0))
    trials = [trials[i] for i in order]
    provenance = [provenance[i] for i in order]
    summary = dict(input_trials=input_count, retained_trials=len(trials),
        imported_duplicates_removed=duplicate_count, excluded_trials=len(omitted),
        exclusions=dict(Counter(r["reason"] for r in omitted)))
    payload = dict(stats=dict(submitted=len(trials), finished=len(trials), running=0),
                   data=trials, configs=configs, config_origins=origins)
    manifest = dict(schema_version=1, purpose="analysis_only", sources=sources,
                    penalty_limit=penalty_limit, summary=summary, rows=provenance)
    return paths[0].parent.parent, payload, manifest, omitted, spaces[0], scenarios[-1]


def consolidate(inputs, output_name="analysis_merged", dry_run=False, penalty_limit=1e90):
    if not output_name or output_name.startswith(".") or Path(output_name).name != output_name:
        raise ValueError("Output name must be one non-hidden directory name.")
    if not math.isfinite(penalty_limit) or penalty_limit <= 0:
        raise ValueError("Penalty limit must be positive and finite.")
    parent, payload, manifest, omitted, space, scenario = build_snapshot(inputs, penalty_limit)
    output = parent / output_name
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Move the generated directory "
                              "outside optimization before rebuilding; never overwrite original histories.")
    if not dry_run:
        staging = Path(tempfile.mkdtemp(prefix=".consolidating-", dir=parent))
        try:
            # Original scenario is copied for analysis metadata only, not continuation.
            for name, value in [("runhistory.json", payload), ("configspace.json", space),
                                ("scenario.json", scenario), ("excluded_trials.json", omitted)]:
                (staging / name).write_text(json.dumps(value, indent=2) + "\n")
            manifest["output_sha256"] = file_hash(staging / "runhistory.json")
            (staging / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
            staging.rename(output)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return output, manifest["summary"]


def prefer_consolidated_histories(entries, is_excluded):
    """Replace sources only when their validated snapshot was also discovered."""
    replacements, claimed, skipped = {}, {}, set()
    for entry in entries:
        path = entry["path"]
        manifest_path = path.parent / MANIFEST
        if not manifest_path.exists():
            continue
        manifest = read_json(manifest_path)
        if manifest.get("schema_version") != 1 or manifest.get("purpose") != "analysis_only":
            raise ValueError(f"Unsupported consolidation manifest: {manifest_path}")
        sources = [Path(s["path"]).resolve() for s in manifest["sources"]]
        if any(is_excluded(source) for source in sources):
            # A snapshot containing excluded evidence must not bypass exclusions.
            skipped.add(path)
            continue
        if any(source.parent.parent != path.parent.parent or source == path for source in sources):
            raise ValueError(f"Invalid consolidation sources: {manifest_path}")
        checks = [(path, manifest["output_sha256"])]
        for source, meta in zip(sources, manifest["sources"]):
            checks.extend([(source, meta["sha256"]),
                (source.parent / "configspace.json", meta["configspace_sha256"]),
                (source.parent / "scenario.json", meta["scenario_sha256"])])
        for checked, expected in checks:
            if not checked.is_file() or file_hash(checked) != expected:
                raise ValueError(f"Stale consolidated history {path}: {checked} changed or is missing. "
                                 "Move the generated snapshot outside optimization and rebuild it.")
        for source in sources:
            if source in claimed:
                raise ValueError(f"Overlapping consolidated histories: {claimed[source]} and {path}")
            claimed[source] = path
        replacements[path] = manifest
    result = []
    for entry in entries:
        path = entry["path"]
        if path in skipped or path in claimed:
            continue
        if path in replacements:
            entry = dict(entry, consolidation=replacements[path],
                         history=f"{entry['run']} [consolidated {path.parent.name}]")
        result.append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", nargs="+", help="Original histories/directories, oldest first")
    parser.add_argument("--output-name", default="analysis_merged")
    parser.add_argument("--penalty-limit", type=float, default=1e90)
    parser.add_argument("--dry-run", action="store_true", help="Validate and report without writing")
    args = parser.parse_args()
    output, summary = consolidate(args.histories, args.output_name, args.dry_run, args.penalty_limit)
    print(json.dumps(dict(output=str(output), dry_run=args.dry_run, **summary), indent=2))


if __name__ == "__main__":
    main()
