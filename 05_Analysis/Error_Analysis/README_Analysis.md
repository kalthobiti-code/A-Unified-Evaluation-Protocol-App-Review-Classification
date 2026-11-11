# Qualitative Error Analysis

This folder documents the qualitative error analysis across F-Droid, CLAP, and Pan under three fixed configurations of Meta-Llama-3-8B-Instruct: instruction-only Zero-Shot, Few-Shot Prompting, and DoRA with Compound Sparse Attention. It contains the prediction inputs, sampling scripts, coded cases, second-coder materials, and consensus decisions supporting the manuscript's qualitative analysis.

The consolidated performance and statistical workbooks are located in the parent folder: `../ALL_results_summary.xlsx` and `../ANALYSIS.xlsx`. This README concerns the qualitative error analysis only.

## 1. Prediction inputs and error ordering

Nine prediction files are supplied in this folder. Zero-Shot and Prompting inputs use the `Predictions` sheet, with columns `text`, `gold`, and `Predicted`. PEFT inputs contain pooled out-of-fold predictions, with columns `text`, `true_label`, and `pred_label`.

| Dataset | Paradigm | Input file | Misclassified instances |
|---|---|---|---:|
| F-Droid | Zero-Shot | `RESULT_f-droid_meta-llama-3-8b-instruct_zeroshot.xlsx` | 870 |
| F-Droid | Prompting | `RESULT_f-droid_meta-llama-3-8b-instruct_fewshot.xlsx` | 1,224 |
| F-Droid | PEFT | `all_folds_predictionsf-droid.xlsx` | 244 |
| CLAP | Zero-Shot | `RESULT_clap_meta-llama-3-8b-instruct_zeroshot.xlsx` | 1,764 |
| CLAP | Prompting | `RESULT_clap_meta-llama-3-8b-instruct_fewshot.xlsx` | 2,050 |
| CLAP | PEFT | `all_folds_predictionsclap.xlsx` | 312 |
| Pan | Zero-Shot | `RESULT_pan_meta-llama-3-8b-instruct_zeroshot.xlsx` | 486 |
| Pan | Prompting | `RESULT_pan_meta-llama-3-8b-instruct_fewshot.xlsx` | 835 |
| Pan | PEFT | `all_folds_predictionspan.xlsx` | 257 |

`error_code.py` filters misclassified instances separately within each condition. Using NumPy's `default_rng` with seed 42, it shuffles instances within ground-truth classes and alternates across classes to construct the coding order. Classes are initially ordered by their error counts. The script assigns case identifiers and a `coding_order` to the resulting sequence.

The script orders the error pool; it does not assign qualitative categories or determine semantic code saturation. Reproducing the sequence requires the supplied input files, their row order, the script, and a compatible software environment; seed 42 alone does not uniquely specify a sample.

## 2. Retained samples and stopping criteria

The analysis contains **135 coded instances** across nine dataset–paradigm conditions.

| Dataset | Zero-Shot | Prompting | PEFT | Total |
|---|---:|---:|---:|---:|
| F-Droid | 13 | 14 | 13 | 40 |
| CLAP | 13 | 13 | 27 | 53 |
| Pan | 13 | 13 | 16 | 42 |
| Total | 39 | 40 | 56 | 135 |

### Zero-Shot and Prompting

The six inference-based conditions contain 79 instances. Fine-grained code saturation was assessed prospectively during open coding, using an initial analysis sample of 10 instances and a stopping criterion of three consecutive instances introducing no new fine-grained code.

In F-Droid Prompting, case 11 introduced a new fine-grained working code, a feature request interpreted as an operational failure. This reset the stopping count; cases 12–14 introduced no additional code. The other five inference-based conditions reached the criterion at case 13.

Fine-grained codes were consolidated into the five higher-level categories C1–C5 for reporting. Per-case fine-grained codes were not retained in the coding record. The retained audit and coding notes document the saturation decisions, but the full sequence of fine-grained code emergence cannot be independently reconstructed from the per-case category assignments. Higher-level category repetition is not a substitute for that fine-grained record.

### PEFT

The three PEFT conditions contain 56 instances. Per-case fine-grained codes were not tracked during coding. A label-pair stopping rule was applied retrospectively to the ordered misclassified instances: examine an initial 10 instances, then identify the first point at which three consecutive instances introduce no new `(true_label, predicted_label)` pair. The retained sample includes those three stopping instances.

This rule yields 13 cases for F-Droid, 27 for CLAP, and 16 for Pan. These stopping points can be checked against the ordered label-pair sequences generated from the supplied PEFT predictions. The same five-category coding frame was applied to the retained PEFT cases.

The label-pair rule does **not** establish semantic code saturation or complete coverage of error mechanisms. Instances sharing the same label pair may still differ in why they were misclassified. The PEFT rule and the fine-grained saturation procedure used for the inference-based conditions are therefore reported separately. Label-pair counts in the audit for the inference-based conditions are descriptive; they do not determine those conditions' semantic saturation points.

## 3. Coding frame

Each instance receives one primary category:

| Code | Category | Operational meaning |
|---|---|---|
| C1 | Label / Annotation Ambiguity | The gold label is reasonably questionable given the review text; another label may be more appropriate. |
| C2 | Label Overlap | Overlapping class definitions make both the gold and predicted labels plausible interpretations. |
| C3 | Incomplete / Underspecified Description | The review provides insufficient contextual or semantic information to determine the intended class confidently. |
| C4 | Multiple Issues / Intents | The review expresses distinct issues or intents that could map to different labels. |
| C5 | Model Misclassification | The text and gold label are comparatively clear, C1–C4 do not apply, and the predicted label is unsupported. |

C5 is a residual category. The final workbook provides the coding frame and sampling audit. The primary coding and second-coder records must remain distinguishable from the final consensus assignments.

## 4. Independent second coding and consensus

A stratified random subsample of **34 of 135 instances (25.2%)** was selected using `second_coder_sample.py` with seed 42. Each of the nine conditions forms a sampling stratum. The script allocates three or four cases per condition, producing 12 Zero-Shot, 12 Prompting, and 10 PEFT cases, and shuffles their presentation order.

The second coder received the review text, gold label, model prediction, and category definitions, but was blinded to the first coder's category assignments. The blinded template and the primary coder's master are separate files; the master is not part of the material supplied for independent coding.

Independent agreement before consensus was **28/34 (82.4%)**, with **Cohen's κ approximately 0.77**. The six disagreements were reviewed jointly and resolved through discussion and consensus. Four primary category assignments changed, affecting four of the 135 coded instances.

The agreement and κ values use the two independent codings before consensus. Reported category counts use the final consensus coding. Consensus resolution does not constitute an additional measure of independent agreement.

## 5. Files

| File | Purpose |
|---|---|
| `Error_Coding_Complete_135.xlsx` | Final 135-case qualitative coding, category definitions, and sampling audit |
| `SECOND_CODER_34_TEMPLATE.xlsx` | Blinded template with an empty second-coder code column and the codebook |
| `SECOND_CODER_34_RECEIVED.xlsx` | Completed second-coder assignments |
| `Master_34_Internal.xlsx` | Primary coder's master for the sampled cases, kept separate from the blinded template |
| `SECOND_CODER_34_FINAL.xlsx` | Independent coder assignments, disagreement resolutions, and agreement summary |
| `error_code.py` | Extracts errors and generates the seeded, class-stratified coding order |
| `second_coder_sample.py` | Selects the stratified 34-case second-coder sample |
| `requirements_error_analysis.txt` | Dependency specifications for the error-analysis workflow |
| Nine prediction workbooks listed in Section 1 | Source predictions used to extract and order errors |
| `README_Analysis.md` | This documentation |

## 6. Execution and verification

Use a separate working copy of this folder when executing scripts, so generated files do not overwrite the supplied coding evidence. Run commands from that working folder, with the nine prediction inputs and the coded workbook retaining their supplied filenames.

```bash
pip install -r requirements_error_analysis.txt
python error_code.py
python second_coder_sample.py
```

The first script generates the ordered error pools. It does not recreate human coding or the inference-based semantic saturation decisions. The second script draws the 34-case sample from the coded workbook; compare its selected case identifiers with the supplied second-coder records.

Check the retained case counts against the table in Section 2. For reliability, compare the independent first- and second-coder columns in `SECOND_CODER_34_FINAL.xlsx`, rather than substituting consensus labels. The primary coder's independent assignments are preserved separately from the final consensus categories; regenerating a master from the final coded workbook is not a reconstruction of the pre-consensus coding.

## 7. Interpretation limits

The category counts describe the retained qualitative samples. They are not estimates of error-category prevalence in the complete error populations, and unequal sample sizes should not be interpreted as differences in error frequency. The analysis characterizes errors accompanying the quantitative results; it does not establish their causes. The two stopping procedures have different evidential meanings, and the retained fine-grained record limits independent verification of semantic saturation in the inference-based conditions.
