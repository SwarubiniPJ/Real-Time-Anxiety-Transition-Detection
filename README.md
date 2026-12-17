# Cardiac Responses at Anxiety-Inducing Video Transitions: Physiological Effects, Protocol Confounding and Limits of ECG-Based Detection

This repository contains the analysis code for the ECG transition and
participant-independent state-classification study. The public code mirrors the
order of the final analysis notebook so that the generated results can be traced
to the manuscript without changing the statistical implementation.

## Repository layout

```text
.
├── analysis/
│   └── full_analysis.py       # Authoritative end-to-end analysis
├── notebooks/
│   └── ecg_analysis.ipynb     # Output-free readable notebook
├── config/
│   └── offsets.example.json   # Optional participant alignment offsets
├── data/
│   └── README.md              # Input format and access information
├── analysis_outputs/
│   └── README.md              # Description of generated artifacts
├── run_analysis.py            # Command-line launcher
├── requirements.txt           # Exact Python package versions
├── environment.yml            # Conda environment definition
└── .gitignore
```

Keep the manuscript's existing `figures/` and `tables/` directories alongside
these files. Do not duplicate manuscript figures inside the code directory.

## Analyses included

The pipeline performs:

1. ECG loading, filtering, R-peak detection, RR correction and quality control;
2. time-domain, frequency-domain, nonlinear and signal-level feature extraction;
3. prespecified 60-s transition comparisons with bootstrap confidence intervals,
   sign-flip tests and max-*T* multiplicity correction;
4. window-duration sensitivity, settling-latency and switch-heterogeneity analyses;
5. leakage-controlled leave-one-participant-out state models;
6. protocol-time, clip-identity, signal-quality and double-holdout controls;
7. direction-specific transition classifiers and structured circular-shift nulls;
8. nested expert-feature and tsfresh models; and
9. coefficient-stability and reproducibility exports.


## Contents

| Path | Contents |
| --- | --- |
| `notebooks/ECG_analysis_v7_A_NA.ipynb` | Authoritative complete v7 analysis, with a portable data path and an added export of primary participant-level changes. |
| `code/plot_supplementary_figures.py` | Rebuilds supplementary figures S1 and S2 from checked-in v7 CSVs. |
| `code/table_s4_cluster_robust_v7.py` | Standalone participant-clustered Table S4 analysis using an existing latency CSV. |
| `environment/requirements.txt` | Pinned direct dependencies from the supplied project. |
| `environment/environment.yml` | Conda environment file. Run from `environment/`, because it refers to `requirements.txt` by relative path. |
| `supplementary_data/v7_outputs/` | Supplied v7 derived CSVs, predictions, numerical summaries, configuration and recorded environment freeze. |
| `results/main_figures/` | Figure files supplied in the v7 output archive. |
| `results/supplementary_figures/` | Rebuilt S1 and S2 figures in PNG and vector PDF. The previous S1 image is retained for comparison. |
| `data/README.md` | Raw recording format and public source. Raw recordings are not included here. |

See `supplementary_data/README.md` for the manuscript-to-file mapping and
important limitations. Source filenames reflect notebook export names and do
**not** necessarily match final manuscript table or figure numbering.

## Dataset and scope

The source recordings and associated metadata are available from the dataset
creators at [Anxiety Dataset 2022](https://figshare.com/articles/dataset/Anxiety_Dataset_2022/19875217).
The study reanalyses ECG from 19 participants who viewed eight clips in one
fixed order. Recording-to-video alignment is not verified; the zero-offset
primary analysis is an assumption. Illustrative common-offset analyses are
included, but they do not determine true participant-specific timing.

Only derived outputs are packaged here. They include participant identifiers
and individual-level physiological measures or predictions; public release
must comply with the original data terms, consent and institutional rules.
Do not infer that an identifier or derived file is safe to publish merely
because the dataset itself is public.

## Set up the environment

The original analysis environment used Python 3.11. Create a fresh environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r environment/requirements.txt
```

Alternatively, from the repository root:

```bash
cd environment
conda env create -f environment.yml
conda activate anxiety-ecg
cd ..
```

On Apple silicon the optional XGBoost candidate may require `brew install libomp`.
XGBoost availability changes the secondary model candidate set; check warnings
and the recorded freeze before comparing a rerun. The installed-package freeze
from the supplied run is in `supplementary_data/v7_outputs/requirements_freeze.txt`.
It is an environment record, not a cross-platform lock file.

## Run the analysis

1. Obtain the original `.mat` recordings under the source's terms. The code
   expects one file per participant, a MATLAB variable named `data`, ECG in
   column 0 and 500 Hz sampling. See `data/README.md`.
2. From the repository root, set the paths for the current shell:

   ```bash
   export ANXIETY_ECG_DATA_DIR="/absolute/path/to/recordings"
   export ANXIETY_ECG_OUTPUT_DIR="/absolute/path/to/new_analysis_outputs"
   jupyter lab
   ```

3. Open `notebooks/ECG_analysis_v7_A_NA.ipynb`, select the installed kernel,
   restart it and run all cells in order. If the variables are not set, the
   notebook uses `data/` and `analysis_outputs_new/` under the current working
   directory. It does not download the recordings.

The circular-shift section refits the transition pipeline for 1,000 shifts per
direction and can take many hours. Retain `RUN_TSFRESH=True`, secondary models
enabled and the full resampling settings to reproduce the reported analyses;
reduced runs are checks only. Numerical results can differ across environments.
The checked-in notebook is an output-free v7 copy: only paths, removal of the
interactive installation cell, and the additional participant-change CSV
export were changed for portability. The submitted v7 archive predates that
export, so run the notebook to produce it (see the data mapping).

## Rebuild supplementary figures from supplied outputs

From the repository root, with the dependencies installed:

```bash
python code/plot_supplementary_figures.py
```

This rebuilds S1 from all 70 balanced assignments and S2 from the two sets of
1,000 circular-shift null AUCs. S2's observed AUCs and add-one Monte Carlo
probabilities are checked against `Table_S9c_transition_controls.csv`.

## Recalculate exploratory Table S4 without raw ECG

```bash
python code/table_s4_cluster_robust_v7.py \
  supplementary_data/v7_outputs/Table_S5_subject_switch_latency.csv \
  analysis_outputs_new/table_s4
```

Table S4 uses exploratory ordinary least squares with participant-clustered CR1
standard errors (19 participant clusters), not a random-intercept mixed model.
The earlier singular mixed-model outputs must not be substituted for this
analysis. All available target changes are used, including those below the
latency-estimation threshold; inference is unadjusted and descriptive.

## Analysis and interpretation notes

- The primary 60-s feature-by-direction results supplied here use
  Benjamini–Hochberg adjustment across eight tests, not max-T. The v7 study was
  not preregistered; do not describe this correction as prespecified without
  separate documentation.
- The timing-sensitivity scenarios are unadjusted exploratory comparisons;
  they do not re-evaluate all modelling or latency analyses.
- The secondary SVM's built-in probability cross-validation is not explicitly
  participant-grouped, although the outer test participant is held out.
- Circular shifts refit the transition model pipeline on shifted labels; they
  do not re-extract physiological features.
- State and transition discrimination is evaluated within the fixed protocol;
  time and clip identity controls demonstrate structural confounding.
- No clinical-diagnostic or real-time deployment claim is established.

## Contact

- Swarubini P J, Khalifa University (swarubinipj@gmail.com)
- Mohamed Elgendi, Khalifa University (moe.elgendi@ku.ac.ae)
