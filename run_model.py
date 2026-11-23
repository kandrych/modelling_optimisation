#!/usr/bin/env python3
"""Generate MCFOST outputs from one supplied .para file without scoring.

The selected fidelity stage controls the observables, just as in optimisation.
Physical parameters, photon counts and image resolution come from the supplied
.para file. Relative input/output paths (including --phantom) use --working-root.
Extra --mcfost-args are passed verbatim; paths within them use the output directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import time


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-root", type=Path, required=True,
                        help="Folder containing the .para file and fidelity.txt.")
    parser.add_argument("--para-file", type=Path,
                        help="Parameter file, relative to working root or absolute; required if ambiguous.")
    parser.add_argument("--fidelity-config", type=Path, default=Path("fidelity.txt"),
                        help="Fidelity file, relative to working root or absolute.")
    parser.add_argument("--stage", help="Stage name; defaults to the last stage in the fidelity file.")
    parser.add_argument("--output-dir", type=Path, default=Path("model_results"),
                        help="New output directory, relative to working root or absolute.")
    parser.add_argument("--data-root", default="demo_ozstar",
                        choices=("demo_ozstar", "demo_mac", "ar_pup_ozstar"),
                        help="ALMA FITS-header preset for image geometry only (default: demo_ozstar).")
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--puffed-up-rim", type=float, nargs=3,
                        metavar=("H_OVER_R", "R_AU", "DELTA_R"),
                        help="Optional MCFOST puffed-rim arguments; these are not stored in .para.")
    geometry.add_argument("--phantom", type=str, default=None,
                          help="Phantom snapshot, relative to working root or absolute.")

    parser.add_argument("--mcfost-args", type=shlex.split, default=[], metavar="OPTIONS",
                        help="Extra options appended to every MCFOST command. "
                             "Use --mcfost-args='-fix_star'; quote paths containing spaces inside the value.")

    args = parser.parse_args(argv)
    if args.puffed_up_rim is not None and not all(math.isfinite(x) for x in args.puffed_up_rim):
        parser.error("Puffed-rim arguments must be finite.")
    return args


def resolve_inputs(args):
    root = args.working_root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Working root is not a directory: {root}")

    def resolve(path):
        return (root / path.expanduser()).resolve()

    if args.para_file is None:
        candidates = sorted(root.glob("*.para"))
        if len(candidates) != 1:
            raise ValueError("Specify --para-file: expected exactly one .para file directly in working root; "
                             f"found {len(candidates)}.")
        para = candidates[0].resolve()
    else:
        para = resolve(args.para_file)
    fidelity = resolve(args.fidelity_config)
    for path in (para, fidelity):
        if not path.is_file():
            raise ValueError(f"Input file does not exist: {path}")
    if args.phantom is not None:
        phantom = resolve(Path(args.phantom))
        if not phantom.is_file():
            raise ValueError(f"Phantom snapshot does not exist: {phantom}")
        # MCFOST runs with the output directory as its cwd.
        args.phantom = str(phantom)
    output = resolve(args.output_dir)
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}. Choose a new --output-dir.")
    return para, fidelity, output


def select_fidelity(settings, stage_name):
    from lib.obriy_fidelity import map_budget_to_fidelity

    if stage_name is None:
        return map_budget_to_fidelity(settings["stages"][-1]["budget"], settings)
    for stage in settings["stages"]:
        if stage["stage"] == stage_name:
            return map_budget_to_fidelity(stage["budget"], settings)
    names = ", ".join(stage["stage"] for stage in settings["stages"])
    raise ValueError(f"Unknown stage {stage_name!r}; choose from: {names}")


def local_input_files(parameters, source_dir):
    """Preserve local wavelength, dust and stellar files when changing run directory.

    Missing local files are left to MCFOST's normal utility-file lookup. Absolute
    references need no copying. Parent-relative local references cannot be copied
    safely into an isolated output directory without changing the .para file.
    """
    files = set()
    for key, value in parameters.items():
        if key != "wavelength_file" and not key.endswith(("_spectrum_file", "_optical_indices_file")):
            continue
        path = Path(str(value))
        if path.is_absolute() or not (source_dir / path).is_file():
            continue
        if ".." in path.parts:
            raise ValueError(f"Local reference {value!r} in {key} contains '..'. "
                             "Use an absolute reference in your input .para file.")
        if path.parts[0] in {"model.para", "fidelity.txt", "evaluation.json", "data_th", "figures", "data_figures"}:
            raise ValueError(f"Local reference conflicts with an output path: {path}")
        files.add(path)
    return sorted(files)


def json_ready(value):
    """Keep run metadata readable as standard JSON; non-finite values become null."""
    from lib.obriy_json import json_default

    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return json_ready(json_default(value))


def write_report(output, report):
    temporary = output / "evaluation.json.tmp"
    temporary.write_text(json.dumps(json_ready(report), indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "evaluation.json")


def load_pipeline():
    os.environ["MPLBACKEND"] = "Agg"
    from lib import obriy_mcfost
    return obriy_mcfost


def load_alma_spec(data_root):
    """Read only the header needed to preserve the shared ALMA simulation grid."""
    from astropy.io import fits
    from lib.obriy_alma import alma_image_spec

    folders = {
        "demo_ozstar": Path("/fred/oz061/kandrych/Data/ALMA/IRAS08544-4431"),
        "demo_mac": Path("/Users/katerynaandrych/Work/lin/Postdoc/Data/ALMA/IRAS08544-4431"),
    }
    if data_root not in folders:
        raise ValueError(f"No ALMA image header configured for {data_root}.")
    path = folders[data_root] / "IRAS08_cont_multiscale_robust0_2mas.image.pbcor.fits"
    return alma_image_spec(fits.getheader(path))


def evaluate(args):
    """Generate the selected products and record execution status; no scoring."""
    from lib.obriy_fidelity import load_fidelity_config

    para, fidelity_path, output = resolve_inputs(args)
    settings = load_fidelity_config(fidelity_path)
    fidelity = select_fidelity(settings, args.stage)
    mcfost = load_pipeline()
    parameters = mcfost.ParaFile(str(para)).params
    cfg = dict(parameters)
    puffed_up_rim = args.puffed_up_rim is not None
    if puffed_up_rim:
        height, radius, width = args.puffed_up_rim
        cfg.update(puffed_h_rim_over_h0=height,
                   puffed_r_rim=radius,
                   puffed_delta_r=width)
    alma_spec = load_alma_spec(args.data_root) if "alma" in fidelity["products"] else None
    auxiliary_files = local_input_files(parameters, para.parent)
    if shutil.which("mcfost") is None:
        raise RuntimeError("mcfost is not available in PATH. Load your normal modelling environment.")

    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "RUNNING", "source_para": str(para), "source_fidelity": str(fidelity_path),
        "output_dir": str(output), "fidelity": fidelity, "arguments": vars(args),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "auxiliary_files": auxiliary_files,
    }
    started = time.monotonic()
    try:
        write_report(output, report)
        model_path = output / "model.para"
        shutil.copy2(para, model_path)
        shutil.copy2(fidelity_path, output / "fidelity.txt")
        for relative in auxiliary_files:
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(para.parent / relative, destination)
        print(f"[run_model] Stage: {fidelity['stage']}; products: {fidelity['products']}", flush=True)
        print(f"[run_model] Output: {output}", flush=True)
        if getattr(args, "mcfost_args", None):
            print(f"[run_model] Extra MCFOST arguments: {shlex.join(args.mcfost_args)}", flush=True)
        mcfost.run_mcfost(
            fidelity, model_path, output, puffed_up_rim, args.phantom, cfg,
            alma_spec=alma_spec,
            extra_args=getattr(args, "mcfost_args", None),
        )
        report.update(status="SUCCESS")
    except Exception as error:
        report.update(status="FAILED", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        write_report(output, report)
    print(f"[run_model] Simulation complete. Report: {output / 'evaluation.json'}", flush=True)
    return report


def main(argv=None):
    evaluate(parse_args(argv))


if __name__ == "__main__":
    main()
