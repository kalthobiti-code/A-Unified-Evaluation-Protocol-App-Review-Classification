UEP INITIAL LEAKAGE AND INSTANCE-DEPENDENCY AUDIT
Date: 19 December 2026

Scope
Read-only audit of Replication_Package_v1.0.3.zip. No models trained, predictions changed, or manuscript edited.
Archive MD5: 30951a84c7f4f4db4397290620fbe2d3
Archive SHA-256: 38b1c90d5c2bbd20b09f18bc7d3624ed765e111226b2b335089a2f7ea41d7e33

1. Evidence supporting the split/resampling procedure
The archived code creates outer stratified ten-fold splits, selects an internal validation subset from original training rows, and oversamples only the remaining training rows. The pre-validation oversampled CSV is a legacy export, not the input used by prepare_fold_datasets.
All 120 stored held-out fold outputs (four PEFT configurations x three datasets x ten folds) match the reconstructed test texts and labels in order. All 120 reported training, validation, and test sizes match the reconstructed procedure.
Forty saved rerun CSVs (original training, actual oversampled training, validation, and test for ten F-Droid folds) match reconstruction in order. These saved row files exist for the F-Droid DoRA+Sparse rerun. For the other main runs, consistency of source code, test outputs, and sizes is supporting evidence, not an independent record of every actual training row.
No source-row overlap exists in the reconstructed gradient-training, validation, and test partitions. This is distinct from text-level overlap.

2. Exact text overlap
Counts refer to dataset rows, not unique strings, and are per dataset; the four configurations share the same reconstructed folds.
Dataset | N | Repeated-text groups | Test rows also in outer train | Test rows also in gradient train
f-droid | 2841 | 98 | 185 (6.51%) | 166 (5.84%)
clap | 3000 | 14 | 22 (0.73%) | 20 (0.67%)
pan | 1390 | 11 | 35 (2.52%) | 33 (2.37%)

Outer training includes rows subsequently allocated to internal validation. Gradient training means the reconstructed post-validation training subset. These denominators must not be mixed.
These overlaps establish lack of text-disjoint evaluation. They do not quantify the resulting score inflation or prove that paradigm rankings would change.

3. Near-duplicate screening
Screen: distinct Unicode-NFKC, casefolded, whitespace-normalized strings; character 3-5 gram TF-IDF cosine >= 0.90; both strings at least 20 characters. This is a lexical candidate screen, not a semantic-identity test or an exhaustive guarantee.
Cross-fold candidate pairs: F-Droid 5; CLAP 6; Pan 7. See near_duplicate_candidates.json. Several Pan pairs are generic phrases, so similarity alone does not establish a shared source review.

4. Pan provenance and group dependencies
The packaged Pan workbook has columns id, review, class. Its 1,390 id/text/label records match the CSV linked from the original author's website exactly.
There are 1,176 distinct id values; 177 repeated-id groups contain 391 rows. Of these groups, 163 span outer folds. A total of 363 test rows have an id also present in the corresponding outer training partition.
Examples contain apparently related sentences, but the meaning and global uniqueness of id are not independently documented by the retained CSV. Treat the count as shared-ID exposure, not confirmed same-review leakage, until provenance is verified.
F-Droid and CLAP retain only text and class fields; Pan adds id. No explicit application identifier is included in the three packaged dataset files. Application-level dependence cannot be quantified from those fields alone.

5. Preprocessing and model selection
In the archived PEFT code, label normalization uses fixed mappings; tokenization uses the loaded pretrained tokenizer, with no corpus-fitted vectorizer in the PEFT pipeline. Trainer checkpoint selection uses internal validation Macro-F1; held-out test prediction follows training.
Source inspection and saved outputs cannot independently prove that no unrecorded manual test-informed selection occurred. This audit does not assess pretraining contamination or the full provenance of externally constructed exemplars and keyword lists.

6. Decisions still required
Confirm the meaning of Pan id and seek original review/application metadata where available. Determine a proportionate grouped or deduplicated evaluation after assessing exact duplicates, near-duplicate candidates, and source groups. Do not remove rows retrospectively and describe the original models as trained under a grouped protocol. Do not state that leakage is absent merely because oversampling is training-only.

Reproduction
python audit.py --archive /path/to/Replication_Package_v1.0.3.zip --output /path/to/audit_output
Dependencies: Python, numpy, pandas, scikit-learn and the Excel reader required by pandas. The script executes only the two archived pure helper functions for label normalization and resampling; it does not execute the training program.
The original Pan CSV and a source-verification record are included separately.