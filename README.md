# Process-to-photon co-design of optical coatings

[![main](../../actions/workflows/main.yml/badge.svg)](../../actions/workflows/main.yml)

Code and data for the article *"Process-to-photon co-design of optical coatings with a calibrated growth digital twin and one-step generative models"*.

The framework links deposition conditions to the optical response of a multilayer and designs both together:

| Module | What it does | Language |
|---|---|---|
| **M1** `kmc/` | 3D kinetic Monte Carlo growth: transient mobility, Arrhenius diffusion, ion assistance (sputtering + knock-on), vapour shadowing, optional gas scattering | C |
| **M2** `optics.py`, `growth.py`, `materials.py` | Bruggeman effective medium, transfer matrices with Névot–Croce factors, linear-growth interface spectra, first-order multilayer scattering (BRDF / TIS); differentiable | Python / JAX |
| **M3** `twin/` | Gaussian-process digital twin of the process, active learning, split-conformal intervals, Sobol sensitivity, bootstrap | Python |
| **M4/M5** `gen/` | Co-design of stack + per-layer recipe, conditional MeanFlow generator, gradient guidance, conformal-robust and humidity-robust design | Python / JAX |
| `validation/` | Comparison with published oblique-angle deposition data; gas-scattering prediction from chamber pressure | Python |
| `paper/` | Manuscript source (LaTeX), figures and figure scripts | LaTeX / Python |

Everything runs on a laptop CPU (no GPU). All results in the article were produced on two CPU cores.

## Quick start

```bash
git clone <repository URL>
cd process-to-photon
python3 -m pip install -r requirements.txt   # Python 3.13 recommended
make kmc                                    # compile the KMC code (gcc)
make test-fast                              # 23 checks, about 2 minutes
make test-calibration                       # KMC vs published SiO2 densities, about 5 minutes
```

`make test-fast` runs:

- `tests/test_physics.py` – 11 optics/growth checks (transfer matrix vs the independent `tmm` package, energy conservation, quarter-wave analytic limit, Névot–Croce, Bruggeman, Davies scattering limit, replicated-multilayer scattering limit, growth-model limits, autodiff vs finite differences);
- `kmc/test_kmc.py` – 6 statistical checks (Poisson random deposition, island-density exponent, process trends);
- `tests/test_smoke.py` – 6 checks of the trained twin, forward model and MeanFlow generator.

The same tests run automatically on GitHub Actions on every push (`.github/workflows/main.yml`), which also rebuilds the manuscript PDF (Actions tab → latest run → Artifacts → `manuscript-pdf`). The calibration test runs when the workflow is started by hand with its box ticked.

## KMC command line

```bash
kmc/kmc -L 64 -H 900 -ml 120 -snaps 12 -T 323 -E0 0.40 -Eb 0.30 -ntr 5 -pext 1.0 \
        -thdep 0 -phidep -1 -ionratio 0.2 -Eion 300 -seed 1 -out run
```

| option | meaning |
|---|---|
| `-L`, `-H` | lateral size and height of the lattice (sites) |
| `-ml`, `-snaps` | monolayers to deposit, number of height-map snapshots |
| `-T`, `-E0`, `-Eb`, `-nu0` | substrate temperature (K); hop barrier $E_0+nE_b$ (eV); attempt frequency |
| `-ntr`, `-pext` | transient-mobility steps; probability of diagonal transient moves |
| `-thdep`, `-phidep` | vapour polar angle (deg); azimuth (deg, `-1` = rotating substrate) |
| `-ionratio`, `-Eion`, `-thion` | ion-to-atom flux ratio, ion energy (eV), ion angle |
| `-Q`, `-Eth`, `-f`, `-Ed`, `-Rp100` | sputter yield prefactor, threshold, angular exponent; displacement energy; range at 100 eV |
| `-fscat` | fraction of vapour scattered by background gas (cosine-law arrival) |
| `-slice` | write an x–z cross-section |

Calibrated parameters: SiO₂ `-E0 0.40 -Eb 0.30 -ntr 5 -pext 1.0`; HfO₂ barriers × 3031/1986. Output columns: `ML mean_h sigma rho_whole time_s rho_slab`.

## Reproducing the article

Run each script from its own folder (`cd twin && python3 make_dataset.py`, etc.). Results files are included, so figures can be redrawn without re-running simulations.

| Result | Generate data | Draw |
|---|---|---|
| Fig. 1 (framework) | – | `paper/fig_pipeline.py` |
| Fig. 2 (calibrated growth, cross-sections) | `kmc/test_calibration.py`; cross-sections: `kmc/run_crosssections.sh` | `paper/fig_kmc.py` |
| Fig. 3 (comparison with experiments) | `validation/oad_kmc.py`, `validation/knudsen.py` | `paper/fig_validation.py` |
| Twin, sensitivity and atlas figures | `twin/make_dataset.py` → `twin/analyses.py`, `twin/maps.py`, `twin/bootstrap.py` | `twin/figures.py` |
| Table 2, co-design and speed figures | `gen/make_amortized.py` → `gen/meanflow.py` (training) → `gen/evaluate.py`, `gen/fair_baseline.py`, `gen/validate_kmc.py` | `gen/figures_gen.py` |
| Robustness figure (seeds, angle model, moisture) | `gen/study.py` (about 1 h on 2 cores) | `paper/fig_robust.py` |
| Supplementary Fig. S1 (31-layer mirror) | `chain.py` | `figure_chain.py` |

Approximate costs on two CPU cores: twin data set 6 min, amortised training set 23 min, MeanFlow training 6 min, robustness study 60 min.

Included artefacts: `twin/dataset.jsonl` (260 KMC runs), `gen/amortized.npz` (12 000 optimised designs), `gen/meanflow.pkl` (trained generator), `gen/fm_test.pkl` (flow-matching baseline) and all JSON result files. The 39 MB random-design set from the failed first generator (`gen/make_data.py`) is not included; it is regenerated in a few minutes.

## Limitations

The article lists them in full. In short: a coarse-grained simple-cubic lattice (no stoichiometry); HfO₂ kinetics scaled from SiO₂ rather than calibrated; absolute densities are reliable only for collimated (high-vacuum) vapour; the Bruggeman model ignores anisotropy of tilted columns; scattering is first order; no experiments by the authors.

## Citation

See `CITATION.cff`. Please cite the article once published.

## License

Code: MIT (see `LICENSE`). Optical constants in `data/rii/`: refractiveindex.info, CC0.
