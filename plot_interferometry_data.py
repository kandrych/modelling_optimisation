#!/usr/bin/env python3
"""Plot observed interferometry using a fidelity stage's wavelength selections.

Example:
    python plot_interferometry_data.py --fidelity-config /path/to/fidelity.txt \
        --data-root demo_ozstar --output-dir interferometry_data_plots

The last fidelity stage is selected unless --stage is supplied. Only the
interferometry product is loaded; no model files or scoring are required.
"""
import argparse
import copy
from pathlib import Path

from lib.obriy_fidelity import load_fidelity_config
from lib.obriy_interferometry_data import load_interferometry_data
from run_model import positive_float, select_fidelity


def filter_correlated_flux(container, max_error_jy):
    """Select plotted correlated-flux samples without changing the input container."""
    if max_error_jy is None or not container.vis_in_fcorr:
        return container
    import numpy as np

    errors = np.asarray(container.v_err)
    keep = (np.isfinite(container.v) & np.isfinite(errors)
            & (errors > 0) & (errors <= max_error_jy))
    if not np.any(keep):
        raise ValueError(f"No correlated-flux points remain with positive uncertainty <= {max_error_jy:g} Jy.")
    filtered = copy.copy(container)
    # Keep coordinates, wavelengths, values and errors aligned. V² and closure
    # phases are separate observables and retain their original selections.
    for field in ("v", "v_err", "v_uf", "v_vf", "v_wave", "v_base"):
        setattr(filtered, field, np.asarray(getattr(container, field))[keep].copy())
    return filtered


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fidelity-config", type=Path, default=Path("fidelity.txt"),
                        help="Fidelity file (default: fidelity.txt in the current directory).")
    parser.add_argument("--stage", help="Stage name; defaults to the last stage.")
    parser.add_argument("--data-root", choices=("demo_ozstar", "demo_mac"), default="demo_ozstar",
                        help="Interferometry observation preset (default: demo_ozstar).")
    parser.add_argument("--output-dir", type=Path, default=Path("interferometry_data_plots"),
                        help="Output folder for the data plots (default: interferometry_data_plots).")
    parser.add_argument("--max-corr-flux-error-jy", type=positive_float,
                        help="Only plot correlated-flux points with positive finite uncertainty "
                             "at or below this value in Jy. No cutoff by default; plotting only.")
    args = parser.parse_args(argv)

    settings = load_fidelity_config(args.fidelity_config.expanduser().resolve())
    fidelity = select_fidelity(settings, args.stage)
    modes = [product for product in fidelity["products"]
             if product in ("vis2_1perband", "vis2_chromatic")]
    if not modes:
        parser.error(f"Stage {fidelity['stage']!r} has no interferometry product.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import distroi
    # Match the optimisation's portable serif-font fallback on compute nodes.
    matplotlib.rcParams["font.family"] = "serif"
    matplotlib.rcParams["font.serif"] = ["DejaVu Serif", "Liberation Serif", "Times New Roman"]

    observations = load_interferometry_data(
        args.data_root, modes, distroi.read_oi_container_from_oifits)
    output = args.output_dir.expanduser().resolve()
    print(f"[plot_interferometry_data] Stage: {fidelity['stage']}; mode: {modes[0]}", flush=True)
    for mode, instruments in observations.items():
        for instrument, container in instruments.items():
            if container.vis_in_fcorr and args.max_corr_flux_error_jy is not None:
                original_count = len(container.v)
                container = filter_correlated_flux(container, args.max_corr_flux_error_jy)
                print(f"[plot_interferometry_data] {instrument}: kept {len(container.v)}/{original_count} "
                      f"correlated-flux points; excluded {original_count - len(container.v)}; "
                      f"uncertainty cutoff {args.max_corr_flux_error_jy:g} Jy", flush=True)
            directory = output / mode / instrument
            directory.mkdir(parents=True, exist_ok=True)
            existing_figures = set(plt.get_fignums())
            try:
                container.plot_data(
                    fig_dir=str(directory),
                    plot_vistype="vis" if container.vis_in_fcorr else "vis2",
                    log_plotv=instrument == "matisse_l",
                    show_plots=False)
            finally:
                for number in set(plt.get_fignums()) - existing_figures:
                    plt.close(number)
            print(f"[plot_interferometry_data] {instrument}: {directory}", flush=True)
    return output


if __name__ == "__main__":
    main()
