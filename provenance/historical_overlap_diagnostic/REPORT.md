# Exploratory overlap diagnostic — 19 December 2026

This analysis reuses fixed, archived predictions. It does not retrain, remove leakage from fitted models, estimate a causal inflation effect, or replace grouped cross-validation. No significance tests or confidence intervals were added.

## Data and verification

Archive: Replication_Package_v1.0.3.zip. All three datasets were evaluated using the same Meta-Llama-3-8B-Instruct outputs: instruction-only zero-shot, all seven prompting configurations, and all four PEFT configurations (36 stored prediction files). Every inference text and gold label was checked against source row order. Every PEFT fold text and true label was checked against reconstructed stratified folds. Duplicate source rows were retained. All predicted labels belong to the dataset label set. Selected DoRA ON predictions independently reproduce 244, 312, and 257 errors.

All F1 values here are pooled instance-level scores, NOT arithmetic means of fold scores. The full dataset label set is fixed for each subset; zero_division=0. Some small overlapping subsets omit classes: e.g. CLAP exact-overlap contains only four of seven classes and 22 instances. Its fixed-seven-class Macro-F1 is therefore not interpretable as a clean comparison of subgroup difficulty, even when accuracy is perfect. Class counts and accuracy are supplied for this reason. Macro-F1 is nonlinear: subgroup scores do not average to the overall score.

## Overlap definitions

- exact_outer: a test row has identical raw text in the other nine folds, before internal validation is separated.
- exact_gradient: identical text appears among reconstructed actual training rows after the internal validation split. Oversampling does not add new text identities.
- near_or_exact_outer: exact overlap or a distinct normalized lexical candidate (character 3–5 gram TF-IDF cosine >=0.90; both strings >=20 characters) in another fold. These candidates do not establish a common source review or semantic equivalence. The exact original candidate file is included.
- id_outer / id_gradient (Pan only): same released id appears in the relevant counterpart partition. The meaning and global uniqueness of id remain undocumented; this is identifier overlap, not confirmed same-review leakage.
- exact_or_id_outer: union of the Pan text and identifier flags.

Training partitions are reconstructed from the archived split procedure; the previous audit checked output alignment and reported sizes. Actual historical training-source IDs are not retained for all runs. Source row index is zero-based. For each evaluation instance the flag is defined relative to its own held-out fold. Inference-only models use the same subset masks for descriptive, same-instance comparisons; this does not imply they were trained on those folds.

## Selected PEFT configuration: pooled Macro-F1

|Dataset / screen|All cases|Nonoverlap cases|Macro-F1 all|Macro-F1 nonoverlap|
|---|---:|---:|---:|---:|
|f-droid / exact_outer|2841|2656|0.911730|0.907850|
|clap / exact_outer|3000|2978|0.825893|0.824889|
|pan / exact_outer|1390|1355|0.780122|0.775952|
|pan / id_outer|1390|1027|0.780122|0.776528|
|pan / id_gradient|1390|1051|0.780122|0.779215|

## Pan identifier screen: same-instance comparisons

|Configuration|All 1,390|Nonoverlap 1,027|Overlap 363|
|---|---:|---:|---:|
|LLAMA_zeroshot|0.526790|0.517555|0.549716|
|LLAMA_fewshot|0.367645|0.358171|0.388941|
|LLAMA_fewshot_cot|0.656395|0.662661|0.634449|
|PEFT_dora_sparse-ON|0.780122|0.776528|0.775703|

For Pan, DoRA ON remains above the evaluated prompting and zero-shot outputs on the identifier-nonoverlapping subset; plain Few-Shot remains below instruction-only zero-shot, and Few-Shot+CoT remains above it. Across all three datasets, every PEFT configuration remains above all evaluated inference configurations on the text-nonoverlapping subset. These are descriptive rankings under stored predictions, not new significance conclusions.

## Interpretation and limits

The selected Pan PEFT score changes from 0.780122 to 0.776528 when the 363 identifier-overlapping rows are omitted (remaining n=1,027). This small descriptive change does not quantify leakage inflation or prove independence. Overlapping and nonoverlapping subsets have different class compositions: Pan problem discovery is 42.15% versus 33.20%, and information giving is 34.44% versus 46.54%, respectively. The model is not refitted. Undetected related sentences, near-duplicates, common applications, and dependencies induced by overlapping cross-validation training sets can remain. Screening out held-out rows cannot remove their influence from models trained on other rows.

This analysis complements the leakage audit. It is not sufficient by itself to certify absence of leakage or to establish that a grouped evaluation would preserve rankings. A targeted grouped or deduplicated refit may still be appropriate; grouping by Pan id would require an explicit provisional-ID assumption unless provenance is recovered. No manuscript or original replication archive was edited.

## Files / reproduction

- diagnostic.py: executable analysis, no model training; requires Python, numpy, pandas, scikit-learn and openpyxl.
- performance_by_subset.csv: all 12 configurations per dataset, all scopes and subsets; pooled Macro-F1, Weighted-F1, accuracy, counts and class coverage.
- class_distributions.csv: class support and proportion for every subset.
- *_row_flags.csv: reproducible source-row fold memberships and overlap flags.
- near_duplicate_candidates.json: original lexical screen results.
- alignment_checks.json and metadata.json: verification and input archive hash.

Run: python diagnostic.py --archive /path/to/Replication_Package_v1.0.3.zip --output /path/to/output
Keep near_duplicate_candidates.json beside diagnostic.py. The flag logic uses the full source data, but TF-IDF is used only for the diagnostic screen, never as a model training or preprocessing step.
