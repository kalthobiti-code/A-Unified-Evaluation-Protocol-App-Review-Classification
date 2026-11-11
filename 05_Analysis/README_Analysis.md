# Analysis & Results Summary

This folder contains the consolidated analyses, statistical results, qualitative error-analysis artefacts, and references to re-execution materials used to support the results reported in the paper.

## 1. Main Results

### `ALL_results_summary.xlsx`

Contains ten consolidated experimental result sheets used to construct the manuscript results:

| Sheet | Current Paper Table | Content |
|---|---:|---|
| T1_ZeroShot | Table 9 | Zero-Shot classification results (13 models × 3 datasets) |
| T2_Prompting | Table 10 | Prompting strategy results (7 configurations × 2 models × 3 datasets) |
| T3_PEFT | Table 11 | PEFT results (LoRA/DoRA × Sparse ON/OFF × 3 datasets) |
| T4_LLaMA_Paradigms | Table 12 | Meta-Llama-3-8B-Instruct across paradigms |
| T5_GPT_Paradigms | Table 13 | GPT-4o across Zero-Shot and Prompting |
| T6_Latency_ZSL | Table 14 | Zero-Shot inference latency and throughput |
| T7_Latency_Prompt | Table 15 | Prompting inference latency |
| T8_PEFT_Efficiency | Table 17 | PEFT computational efficiency |
| T9_PEFT_Stability | Table 18 | PEFT fold-level dispersion across 10 folds |
| T10_ReRun | Table 19 | Independent re-execution consistency |

The workbook sheet names retain their internal `T1`–`T10` identifiers; the table-number column above maps them to the current manuscript numbering.

## 2. Statistical Analysis

### `ANALYSIS.xlsx`

Contains the statistical and descriptive analyses supporting the paper's claims:

| Sheet | Content |
|---|---|
| A1 Pre-specified | Paradigm comparison using the fixed inferential configurations |
| A2 Best per dataset | Paradigm comparison using the best configuration per dataset |
| B Variability | Cross-dataset descriptive variability in Macro-F1 |
| C McNemar | Pairwise McNemar tests with global Bonferroni correction |
| D Bootstrap CI | Paired 95% bootstrap confidence intervals for Macro-F1 differences |
| E Absolute vs Relative | Absolute and relative gains between paradigms |
| F Efficiency 3D | Training cost, inference latency, and throughput |
| G Latency spread | Descriptive latency summaries across prompting configurations |
| H Interaction | GEE logistic regression and Wald test for the paradigm × dataset interaction in per-instance correctness |

For the inferential paradigm comparisons, the fixed configurations are instruction-only Zero-Shot, Few-Shot Prompting, and DoRA + Compound Sparse Attention PEFT, all using Meta-Llama-3-8B-Instruct. McNemar tests assess asymmetry in paired correctness outcomes, whereas paired bootstrap intervals quantify differences in Macro-F1. The paired analyses use pooled out-of-fold PEFT predictions rather than fold-averaged Macro-F1. Predictions are matched using review text, true labels, and an occurrence index to distinguish repeated instances, retaining all instances without deduplication: 2,841 for F-Droid, 3,000 for CLAP, and 1,390 for Pan (7,231 matched instances and 21,693 paradigm-level observations).

### Statistical analysis script and inputs

Place `statistical_analysis.py` directly in `05_Analysis/`. The script reads the following nine prediction files from `Error_Analysis/`; these are the same inputs used for error extraction. They represent the fixed inferential configurations, not the best-performing configuration selected separately for each dataset.

| Dataset | Paradigm / configuration | Input file within `Error_Analysis/` |
|---|---|---|
| F-Droid | Instruction-only Zero-Shot | `RESULT_f-droid_meta-llama-3-8b-instruct_zeroshot.xlsx` |
| F-Droid | Few-Shot Prompting | `RESULT_f-droid_meta-llama-3-8b-instruct_fewshot.xlsx` |
| F-Droid | DoRA + Sparse ON PEFT | `all_folds_predictionsf-droid.xlsx` |
| CLAP | Instruction-only Zero-Shot | `RESULT_clap_meta-llama-3-8b-instruct_zeroshot.xlsx` |
| CLAP | Few-Shot Prompting | `RESULT_clap_meta-llama-3-8b-instruct_fewshot.xlsx` |
| CLAP | DoRA + Sparse ON PEFT | `all_folds_predictionsclap.xlsx` |
| Pan | Instruction-only Zero-Shot | `RESULT_pan_meta-llama-3-8b-instruct_zeroshot.xlsx` |
| Pan | Few-Shot Prompting | `RESULT_pan_meta-llama-3-8b-instruct_fewshot.xlsx` |
| Pan | DoRA + Sparse ON PEFT | `all_folds_predictionspan.xlsx` |

The six inference workbooks supply the `Predictions` sheet with columns `text`, `gold`, and `Predicted`. Each PEFT workbook supplies its first sheet with columns `text`, `true_label`, and `pred_label`, containing one out-of-fold prediction per dataset record.

The script verifies the expected row counts, non-missing inputs, unique occurrence keys, and complete one-to-one matching of text and gold labels. Zero-Shot and Prompting must retain the same text and gold-label order. Because PEFT rows are ordered by fold, the script also checks that PEFT predictions are identical within every repeated `(text, true_label)` group; otherwise, it stops and requires stable instance identifiers. These checks prevent silent record loss and ambiguous duplicate pairing. Retaining repeated records preserves the published datasets; it does not establish their statistical independence.

The analyses are:

- **McNemar (Table 20):** nine paired comparisons of correctness, using the continuity-corrected chi-square approximation when at least 25 discordant pairs are present and the exact two-sided binomial test otherwise. All nine reported comparisons use the approximation. Global Bonferroni correction uses `0.05 / 9`.
- **Paired Bootstrap (Table 21):** 2,000 resamples per dataset, with `numpy.random.default_rng(42)` initialized separately for each dataset. Each resample uses the same review indices for all three paradigms. The script computes Macro-F1 differences and the 2.5th and 97.5th percentiles. These are unadjusted 95% confidence intervals; Bonferroni correction applies to McNemar, not to these intervals. For each printed comparison `A vs B`, the bootstrap difference is **B minus A**.
- **GEE (Table 22):** binomial logistic regression of per-instance correctness on paradigm, dataset, and their interaction, with an exchangeable working correlation and robust covariance, clustered by matched instance. The reference categories are instruction-only Zero-Shot and F-Droid. The joint Wald test covers the four interaction terms.

### Running the statistical analysis

The script requires `numpy`, `pandas`, `scipy`, `scikit-learn`, `openpyxl`, `statsmodels`, and `patsy`. With these installed, run the following commands from `05_Analysis/`:

```bash
cd Error_Analysis
python ../statistical_analysis.py
```

To retain the console output as a text file instead:

```bash
cd Error_Analysis
python ../statistical_analysis.py > ../statistical_analysis_results.txt 2>&1
```

Run either command sequence from `05_Analysis/`. The working directory must be `Error_Analysis/` when Python starts because input paths are relative to the working directory. The script prints the matching counts, McNemar results, bootstrap intervals, GEE coefficient summary, and joint interaction test; it does not write or overwrite the Excel workbooks. The two command sequences are alternatives, so do not execute `cd Error_Analysis` twice in the same terminal session.

Expected totals are 7,231 matched instances and 21,693 observations. All nine McNemar comparisons remain significant after Bonferroni correction, and all nine bootstrap intervals exclude zero. The GEE interaction test yields Wald chi-square approximately 315.17 with 4 degrees of freedom and `p ≈ 5.79e-67`. The `H Interaction` sheet reports coefficient statistics computed before rounding; a z-statistic need not equal the ratio of the displayed rounded coefficient and standard error.

## 3. Error Analysis (`Error_Analysis/`)

The qualitative error analysis contains **135 coded misclassified instances** across nine dataset–paradigm conditions. The six Zero-Shot and Prompting conditions contain 79 instances; the three PEFT conditions contain 56.

| Dataset | Zero-Shot | Prompting | PEFT | Total |
|---|---:|---:|---:|---:|
| F-Droid | 13 | 14 | 13 | 40 |
| CLAP | 13 | 13 | 27 | 53 |
| Pan | 13 | 13 | 16 | 42 |
| Total | 39 | 40 | 56 | 135 |

For the six inference-based conditions, sampling used an initial analysis sample of 10 instances and a stopping criterion of three consecutive instances introducing no new fine-grained code. F-Droid Prompting reached the criterion at 14 instances; the other five conditions reached it at 13. Per-case fine-grained codes were not retained, so their complete emergence sequence cannot be independently reconstructed from the retained records.

For PEFT, a label-pair stopping rule was applied retrospectively to the ordered misclassified instances: an initial 10 instances followed by three consecutive instances introducing no new (true, predicted) label pair. The retained samples contain 13 F-Droid, 27 CLAP, and 16 Pan instances. This rule does not establish semantic code saturation. The same five-category coding frame (C1–C5) was applied across all nine conditions.

A stratified random subsample of **34 instances (25.2%)**, selected using seed 42, was independently coded by a second coder blinded to the first coder's assignments. It contains 12 Zero-Shot, 12 Prompting, and 10 PEFT instances. Pre-consensus agreement was **28/34 (82.4%)**, with **Cohen's κ ≈ 0.77**. The six disagreements were resolved through discussion and consensus; four primary category assignments changed. Reliability is computed from the independent, pre-consensus assignments, while reported category counts use the final consensus coding.

| File | Content |
|---|---|
| `Error_Coding_Complete_135.xlsx` | Final 135-case coding, category definitions, and sampling audit |
| `SECOND_CODER_34_TEMPLATE.xlsx` | Blinded second-coder template and codebook |
| `SECOND_CODER_34_RECEIVED.xlsx` | Completed second-coder assignments |
| `SECOND_CODER_34_FINAL.xlsx` | Independent assignments, agreement assessment, and final consensus decisions |
| `Master_34_Internal.xlsx` | First-coder assignments for the sampled cases; kept separate from the blinded template |
| `error_code.py` | Extracts misclassified instances and generates a seeded, class-stratified coding order; it does not determine semantic code saturation |
| `second_coder_sample.py` | Draws the stratified 34-case second-coder sample using seed 42 |
| `requirements_error_analysis.txt` | Dependencies for the error-analysis workflow |
| `README_Analysis.md` | Detailed error-analysis documentation within `Error_Analysis/` |

The nine prediction input files required by the error-extraction script are retained within `Error_Analysis/`: six `RESULT_*.xlsx` files for instruction-only Zero-Shot and Few-Shot Prompting, and three PEFT out-of-fold files named `all_folds_predictionsclap.xlsx`, `all_folds_predictionsf-droid.xlsx`, and `all_folds_predictionspan.xlsx`.

The reported category counts describe the retained samples and are not estimates of category prevalence in the full error population. For execution instructions and the distinction between automated sampling and manual coding, see `Error_Analysis/README_Analysis.md`.

## 4. Re-execution Consistency (`../Reproducibility_Rerun/`)

The sibling folder `../Reproducibility_Rerun/` contains the independent re-execution materials for five representative configurations, including logs, metadata, result files, and the retrained PEFT fold outputs. The maximum observed Macro-F1 deviation was 0.0056 for GPT-4o CoT + Few-Shot on CLAP; the locally executed representative configurations reproduced their values at the reported precision. This check concerns execution consistency under the same seed and protocol; it does not establish robustness to seed variation. GPT-4o was accessed through an unpinned model alias, which limits long-term reproducibility of its results.

## Source files and verification

The consolidated analyses are derived from the experiment-level result files under:

- `../02_Zero_Shot/`
- `../03_Prompting/`
- `../04_PEFT/`
- `../Reproducibility_Rerun/`

Error-analysis inputs come from the `Predictions` sheets of the relevant `RESULT_*.xlsx` files and the out-of-fold PEFT prediction files.


The workbook table captions and the mapping above use the manuscript table numbering; internal sheet identifiers remain `T1`–`T10`.
