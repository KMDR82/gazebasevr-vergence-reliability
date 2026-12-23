# gazebasevr-vergence-reliability

Analysis code for the manuscript

> **Test–Retest Reliability of Vergence Dynamics Measured With a Virtual Reality
> Headset**
> Ahmet Akkaya, Bandırma Onyedi Eylül University (ORCID 0000-0003-4836-2310).
> Manuscript submitted for publication.

The study uses the vergence (VRG) task of the public GazeBaseVR dataset. It
compares two ways of reading vergence dynamics from the same step responses:

- **point estimates** read from the numerically differentiated response
  (latency, gain, peak velocity, settling time);
- **model-based estimates** from a delayed first-order step-response model,
  `v(t) = A·(1 − exp(−(t − t0)/τ))`, fitted to stimulus-locked ensemble
  templates (peak velocity `A/τ`, latency `t0`, time constant `τ`).

Main results (1004 recordings, 740 after quality control, 316 within-round
session pairs from 274 observers):

| Measure | Point estimate ICC | Model-based ICC |
|---|---|---|
| Peak velocity, convergence | 0.29 | 0.53 |
| Peak velocity, divergence | 0.25 | 0.57 |

Point-estimate peak velocity rose as the valid-sample fraction fell
(Spearman ρ ≈ −0.7); the model-based estimate did not depend on data quality.
Every number and figure in the manuscript is produced by the scripts below.

## Data

No data are included in this repository.

- **GazeBaseVR** (Lohr et al., 2023): figshare,
  [doi:10.6084/m9.figshare.21308391](https://doi.org/10.6084/m9.figshare.21308391).
  The analysis needs the VRG recordings and `participant_details.xlsx`.
  See [`data/README.md`](data/README.md) for the expected layout.
- **Second dataset** (Arefin et al., 2025, *PLoS One* 20(11): e0333043): raw gaze
  data on OSF, used only by stages 12 and 13. Obtain it from the original
  authors' OSF project. Neither the raw data nor any trial-level table derived
  from it is redistributed here.

## Pipeline

| Stage | Script | Output (in `--out`) | Manuscript |
|---|---|---|---|
| 01 | `01_build_manifest.py` | `vrg_manifest.csv` | Table 1 |
| 02 | `02_extract_biomarkers.py` | `biomarker_table.csv` (point estimates, QC fields) | Table 4 |
| 03 | `03_fit_models.py` | `model_biomarker_table.csv`, `model2_table.csv` | Tables 3, 6 |
| 04 | `04_reliability.py` | ICC(2,1), bootstrap CIs, SEM, MDC, Spearman–Brown | Tables 4, 6; Number of Sessions |
| 05 | `05_confounds.py` | quality dependence of each measure | Dependence on Data Quality |
| 06 | `06_make_figures.py` | `figure01`–`figure06` | Figs. 2, 3, 5–8 |
| 07 | `07_vac_offset.py` | `vac_offset_table.csv`, `vac_offset_summary.csv` | Table 2 |
| 08 | `08_noise_bank.py` | `noise_bank/` (real noise and gaps) | Recovery of Known Parameters |
| 09 | `09_synthetic.py` | `synthetic/` | Recovery of Known Parameters |
| 10 | `10_sensitivity.py` | `sens_independence.csv`, `sens_rounds.csv`, `sens_qc.csv` | Table 7 |
| 11 | `11_extra_figures.py` | VAC, synthetic and second-dataset figures | Figs. 4, 9, 10, S1 |
| 12 | `12_external_arefin.py` | trial-level analysis of the second dataset | Table S1 |
| 13 | `13_external_templates.py` | split-half template analysis | Table S2 |
| — | `make_block_diagram.py` | `fig_pipeline.{pdf,png,drawio}` (editable draw.io) | Fig. 1 |
| 14 | `14_demographics.py` | `demographics/` (QC exclusions, sex, data quality, FDR screen) | Cohort and Signal Quality, Dependence on Data Quality; Table 5 |

Algorithm 1 in the manuscript follows `src/signal_processing.py`, `src/segmentation.py`,
`src/biomarkers.py` and `src/models.py` step by step.

Every script takes `--raw` (raw data folder) and/or `--out` (results folder,
default `results/`). Figures are written as PNG and PDF (300 dpi) together with
a CSV of the plotted data. Central constants (sampling rate, QC thresholds,
filter and fitting settings, baseline windows) are in `src/config.py`.

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py --raw data/raw --out results --figdir figures   # stages 01-06
python scripts/07_vac_offset.py --raw data/raw --out results              # and so on
```

## Running on Kaggle

`notebooks/vergence_reliability_analyses.ipynb` runs stages 06–14 on Kaggle. Attach
GazeBaseVR (and, for stages 12–13, the second dataset), set the paths in the
configuration cell and run all cells. The stage tables of 01–03 are taken from
the attached input. The second-to-last cell compares key results with the
reference values in the manuscript and prints `OK` or `CHECK` for each. A full
run takes about one hour; the synthetic study (stage 09) takes most of it. The
output archive leaves out trial-level tables of the second dataset.

## Repository layout

```
src/          configuration, I/O, signal processing, segmentation, measures,
              models, reliability, quality, synthetic data, second dataset, figures
scripts/      stages 01-14 (see the table above) and run_all.py
notebooks/    Kaggle notebook
exploratory/  analyses not reported in the manuscript
data/         instructions for obtaining the data (no data files)
docs/         pipeline notes
```

## Citation

Please cite the article when it is published (see `CITATION.cff`) and the
GazeBaseVR dataset:

Lohr, D., Aziz, S., Friedman, L., Komogortsev, O. V. (2023). GazeBaseVR, a
large-scale, longitudinal, binocular eye-tracking dataset collected in virtual
reality. *Scientific Data* 10, 177. doi:10.1038/s41597-023-02075-5

## License

Code: MIT (see `LICENSE`).
