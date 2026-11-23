"""Warm-start snapshot identity, automatic discovery and figure provenance."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/post-processing"))
from consolidate_runhistories import consolidate, file_hash, read_json
from run_summary_utils import discover_histories, load_runs, resolve_model_files
from fit_assessment_utils import resolve_diagnostics


class ConsolidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "run"
        self.old = self.root / "optimization" / "111"
        self.new = self.root / "optimization" / "222"
        self.folder = self.root / "trials" / "config_8_budget_1.00"
        self.folder.mkdir(parents=True)
        self.info = dict(sed=dict(chi2_reduced=2.),
                         fidelity=dict(budget=1., products=["sed"]), trial_dir=str(self.folder))
        self.row = dict(config_id=8, budget=1., seed=7, instance=None, cost=2., status=1,
                        starttime=10., endtime=12., time=2., cpu_time=1., additional_info=self.info)
        imported = dict(self.row, config_id=1, starttime=0., endtime=0., time=0., cpu_time=0.)
        failed = dict(self.row, config_id=9, cost=float("inf"), status=2)
        new = deepcopy(self.row)
        new.update(config_id=2, seed=9, starttime=20., endtime=22.)
        new["additional_info"]["trial_dir"] = str(self.root / "trials" / "config_2_budget_1.00")
        self.write_history(self.old, [self.row, failed], {"8": {"mass": 1.}, "9": {"mass": 3.}})
        self.write_history(self.new, [imported, new], {"1": {"mass": 1.}, "2": {"mass": 1.}})
        (self.root / "simulation.para").write_text("same template")
        (self.folder / "config_used.json").write_text(json.dumps(
            dict(cfg=dict(mass=1.), fidelity=self.info["fidelity"])))
        (self.folder / "trial_status.json").write_text(json.dumps(dict(seed=7, instance=None, cost=2.)))

    def write_history(self, folder, rows, configs):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "runhistory.json").write_text(json.dumps(dict(data=rows, configs=configs)))
        (folder / "scenario.json").write_text(json.dumps(dict(seed=int(folder.name), max_budget=1.)))
        (folder / "configspace.json").write_text(json.dumps(dict(hyperparameters=[
            dict(name="mass", type="uniform_float", lower=.1, upper=10.)])))

    def build(self):
        return consolidate([self.old, self.new])

    def test_deduplication_preserves_scores_timings_seeds_and_sources(self):
        before = {p: file_hash(p) for p in self.root.glob("optimization/*/*.json")}
        output, summary = self.build()
        self.assertEqual(summary["retained_trials"], 2)
        self.assertEqual(summary["imported_duplicates_removed"], 1)
        self.assertEqual(summary["excluded_trials"], 1)
        data = read_json(output / "runhistory.json")
        self.assertEqual(data["data"][0]["endtime"], 12.)
        self.assertEqual([r["cost"] for r in data["data"]], [2., 2.])
        self.assertEqual([r["seed"] for r in data["data"]], [7, 9])
        self.assertEqual(len(data["configs"]), 1)
        self.assertEqual(len(read_json(output / "consolidation.json")["rows"][0]["sources"]), 2)
        self.assertEqual(read_json(output / "excluded_trials.json")[0]["trial"]["status"], 2)
        self.assertEqual(before, {p: file_hash(p) for p in before})

    def test_existing_loader_uses_snapshot_and_resolves_original_folder(self):
        output, _ = self.build()
        found = discover_histories({"parent": self.root.parent, "overlap": self.new})
        self.assertEqual([e["path"] for e in found], [output / "runhistory.json"])
        frame, inventory, records, _ = load_runs({"parent": self.root.parent})
        self.assertEqual(len(frame), 2)
        self.assertEqual(inventory.iloc[0].optimizer_seed, "merged")
        folders, audit = resolve_diagnostics(frame.iloc[:1], records)
        self.assertEqual(folders[frame.iloc[0].evaluation_id], self.folder)
        self.assertEqual(audit.iloc[0].status, "verified realization")

    def test_original_history_also_uses_recorded_trial_dir(self):
        frame, _, records, _ = load_runs({"new": self.new})
        self.assertEqual(resolve_model_files(frame.iloc[0], records)[0]["folder"], self.folder)
        saved = read_json(self.folder / "config_used.json")
        saved["cfg"]["mass"] = 99.
        (self.folder / "config_used.json").write_text(json.dumps(saved))
        self.assertEqual(resolve_model_files(frame.iloc[0], records), [])

    def test_provenance_fallback_without_recorded_folder(self):
        for source in [self.old, self.new]:
            payload = read_json(source / "runhistory.json")
            for row in payload["data"]:
                row["additional_info"].pop("trial_dir", None)
            (source / "runhistory.json").write_text(json.dumps(payload))
        self.build()
        frame, _, records, _ = load_runs({"run": self.root})
        self.assertEqual(resolve_model_files(frame.iloc[0], records)[0]["folder"], self.folder)

    def test_recorded_folder_takes_precedence_over_matching_inferred_folder(self):
        alternative = self.folder.with_name("config_1_budget_1.00")
        alternative.mkdir()
        for name in ["config_used.json", "trial_status.json"]:
            (alternative / name).write_bytes((self.folder / name).read_bytes())
        frame, _, records, _ = load_runs({"new": self.new})
        folders, audit = resolve_diagnostics(frame.iloc[:1], records)
        self.assertEqual(folders[frame.iloc[0].evaluation_id], self.folder)
        self.assertEqual(audit.iloc[0].status, "verified realization")
        # An invalid recorded folder must not silently select the alternative.
        (self.folder / "config_used.json").unlink()
        self.assertEqual(resolve_model_files(frame.iloc[0], records), [])

    def test_missing_recorded_folder_uses_source_id_fallback(self):
        self.build()
        frame, _, records, _ = load_runs({"run": self.root})
        records[frame.iloc[0].evaluation_id]["info"]["trial_dir"] = str(self.root / "moved")
        self.assertEqual(resolve_model_files(frame.iloc[0], records)[0]["folder"], self.folder)

    def test_stale_snapshot_is_rejected(self):
        self.build()
        path = self.new / "runhistory.json"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "Stale consolidated history"):
            discover_histories({"run": self.root})

    def test_tampered_output_is_rejected(self):
        output, _ = self.build()
        path = output / "runhistory.json"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "Stale consolidated history"):
            discover_histories({"run": self.root})

    def test_explicit_sources_and_exclusions_are_respected(self):
        output, _ = self.build()
        self.assertEqual(discover_histories({"old": self.old})[0]["path"], self.old / "runhistory.json")
        found = discover_histories({"run": self.root}, exclude_folders=[self.old])
        self.assertEqual([e["path"] for e in found], [self.new / "runhistory.json"])
        found = discover_histories({"run": self.root}, exclude_folders=[output])
        self.assertEqual(len(found), 2)

    def test_distinct_realization_with_same_key_is_not_silently_lost(self):
        payload = read_json(self.new / "runhistory.json")
        payload["data"][0]["additional_info"]["trial_dir"] = "different_realization"
        (self.new / "runhistory.json").write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "Distinct successful realizations"):
            self.build()
        self.assertFalse((self.old.parent / "analysis_merged").exists())

    def test_dry_run_and_no_overwrite(self):
        output, _ = consolidate([self.old, self.new], dry_run=True)
        self.assertFalse(output.exists())
        self.build()
        with self.assertRaises(FileExistsError):
            self.build()

    def test_incompatible_spaces_are_rejected(self):
        (self.new / "configspace.json").write_text('{}')
        with self.assertRaisesRegex(ValueError, "configuration spaces differ"):
            self.build()


if __name__ == "__main__":
    unittest.main()
