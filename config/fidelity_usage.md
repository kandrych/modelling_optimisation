# Observable stages

Create `fidelity.txt` in your run directory, selecting the observables needed
for that run. This text file uses YAML syntax, but is read independently of the
ConfigSpace YAML. For example, a SED-only run can use:

```yaml
fidelity_stages:
  - name: sed
    products: [sed]
```

```bash
python SMAC3.py --data-root demo_ozstar --working-root /path/to/run/ \
  --config-space /path/to/run/parameters.yaml \
  --fidelity-config /path/to/run/fidelity.txt \
  --n-trials 1000 --n-workers 10
```

Add the existing geometry, dust-sharing and plotting flags as needed.

`SMAC3.py`, `SMAC3_initial_design_256.py`, and `run_model.py` accept
`--mcfost-args="-option value -flag"` for additional MCFOST options (replace
these placeholders with your options). Use the `=` form so leading dashes
are passed as the value. For paths containing spaces, quote the path inside
the value, for example `--mcfost-args='-option "/absolute/path with spaces"'`.
Options are appended to every thermal, disk-structure, and image command,
including ALMA and the final best-model regeneration. Omitting the argument
keeps the existing commands. Shell operators and variables are not expanded
by the runner; relative paths are interpreted from each model's output directory.
Use options compatible with all these MCFOST modes, and retain the same
options when resuming a run so its physical assumptions remain consistent.

Remove `--min-budget` and `--max-budget` from launch scripts: supplying them
now produces an explanatory error. File order defines stages; default eta=3
assigns budgets 1, 3, 9, etc. Optional top-level `eta: 2` assigns 1, 2, 4, etc.
A single stage uses min_budget=max_budget=1. Stage names must be unique.

`--fidelity-config` defaults to `fidelity.txt` directly in the working root.
If `--config-space` is omitted, exactly one YAML configuration must be found
under that root; ambiguous selection fails instead of choosing the first file.
An explicitly selected fidelity file is excluded from ConfigSpace discovery.

Stages accept sed, pdi_V, pdi_I, pdi_H, alma, vis2_1perband or vis2_chromatic.
Choose only one interferometry mode per stage. Data loading uses the union of
all stages, even when the last stage does not include all earlier products.
Observable scoring formulas and weights are unchanged. Image resolution
metadata is 2, matching the prior joint stages; the parameter writer still
does not change image resolution or photon counts based on budget.

Hyperband still chooses promotions and can start some trials directly at a
higher stage. The final model uses the last stage. Stage names, products and
budgets are logged and stored in trial additional_info and config_used.json.
The resolved schedule is saved as fidelity_resolved.json; a changed schedule
requires a new working root so automatic resume cannot mix stage meanings.

Warm starts skip trials without compatible per-trial fidelity metadata,
including histories from the old numeric stage mapping. Matching metadata
does not establish compatibility of observations, physical templates or cost
code; those must still match. Previous map_budget_to_fidelity code remains
commented in SMAC3.py for reference.

## Scoring a stage without SED

When the selected stage's products do not include `sed`, `score_model.py`
accepts a fixed foreground E(B-V) in magnitudes for interferometry:

```yaml
fidelity_stages:
  - name: interferometry
    products: [vis2_1perband]
```

```bash
python score_model.py --model-dir /path/to/model \
  --fidelity-config /path/to/fidelity.txt --ebv 0.3
```

Products come directly from the selected stage (the last stage by default,
or `--stage NAME`). No observed SED is loaded or fitted when `sed` is absent.
`--ebv` accepts finite nonnegative values, including zero, and defaults to
zero in this case. It is rejected if the selected stage includes `sed`;
normal SED scoring continues to fit reddening. Cost formulas and weights
are unchanged. Fixed reddening uses the existing interferometry correction
for correlated flux and adds no correction to PDI or ALMA.

Without SED scoring, `scoring.json` records the reddening value and source
(`supplied` or `defaulted`) under `additional_info.reddening`. The selected
products remain recorded under `fidelity.products`.

When `sed` is absent, interferometry uses image-flux normalisation and does
not read `data_th/sed_rt.fits.gz`, even if that file exists. The integrated
Stokes-I flux of `data_1.65/RT.fits.gz` sets the 4000 K secondary's brightness:
`F_secondary(1.65) = 0.039 / (1 - 0.039) * F_image(1.65)` in Jy. This image
is required for every interferometry mode. Each instrument's disc flux comes
from its own images. Distroi uses the image's spectral dependence (flat
F_lambda by default) for monochromatic images and linear F_nu interpolation
in wavelength for chromatic image sets. Foreground reddening is applied
after combining the intrinsic components.

Background fitting uses image fluxes interpolated at the requested reference
wavelength, which must lie within the selected image wavelength grid. The
secondary's absolute flux stays fixed when adding a background component.
The same normalisation is used for scoring and comparison plots. Its source,
reference flux in Jy, reference image, temperature and fraction are recorded
under `additional_info.interferometry_normalization` in `scoring.json`.

This changes the interferometric flux normalisation relative to a model SED;
finite image fields of view can give different integrated fluxes and scores.
Stages that include `sed` retain the existing SED-based normalisation and
require the synthetic SED file. PDI and ALMA scoring are unchanged.

## Generating a model without scoring

`run_model.py` generates the products in the selected fidelity stage without
scoring, fitting, or comparison plots. `--mcfost-args="-fix_star"` applies to
every MCFOST command. The input `.para` file and local auxiliary files are
copied into the output directory as before.

`evaluation.json` records execution status, inputs, arguments and elapsed time;
it contains no cost or comparison results. SED, polarimetry and interferometry
observations are not loaded. For ALMA, `--data-root` selects only the FITS header
needed to retain the existing wavelength and image geometry. Scoring and
plotting options have been removed from this driver; use `score_model.py`
separately when comparisons are wanted.
