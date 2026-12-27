# Reproduction map for the revised manuscript

Numbers refer to the 27 December manuscript; table titles identify content if
later editorial renumbering occurs. `run.py` commands write new output folders.

| Result | Source / reproduction |
|---|---|
| Zero-shot and prompting classification tables | `inference-metrics`; raw 81 `RESULT_*.xlsx`, Predictions and Summary sheets |
| Table 12 PEFT classification; Table 19 fold dispersion | `metrics`; 120 held-out fold prediction exports and 12 summaries in `04_PEFT/outputs` |
| Best-per-dataset cross-paradigm tables | Maxima from the corresponding raw classification results; plot source CSVs under `07_Figures/data` |
| Efficiency Tables 15–18 | Recorded Summary sheets / PEFT fold summaries; remeasurement requires running models on comparable hardware |
| Table 20 re-execution | Original inference rerun records in historical archive; final F-Droid PEFT evidence `verification/historical/FINAL_RETRAINING_REPORT.json` |
| Table 21 McNemar | `statistics`: `primary_nine_comparisons.csv` |
| Table 22 bootstrap | `statistics`: same CSV, delta and individual interval columns |
| Table 23 GEE | `statistics`: `gee_coefficients.csv`, `gee_summary.json` |
| Configuration sensitivity | `statistics`: `exploratory/configuration_sensitivity.csv` and bootstrap draws |
| Grouped comparison | `statistics`: `grouped_comparison.csv`; `grouped-check` validates saved group partitions |
| Table 24 qualitative sample sizes | `qualitative`: `Table24_sample_sizes.csv` |
| Table 25 qualitative codebook | `Error_Coding_Complete_118.xlsx` Codebook sheet; definitions are human-authored |
| Table 26 qualitative category counts | `qualitative`: `Table26_category_counts.csv`; final coded cases and independent evidence |
| Tables 1–11 methodological/literature/model/prompt descriptions; Table 27 validity | Original source, benchmark files, prompt materials and manuscript synthesis; these are not automatically generated empirical results |
| Figures 1–5 | `figures`; outputs retain final manuscript numbering |

Figure source CSVs retain manuscript display precision. Bootstrap plots use
pooled out-of-fold scores; the PEFT classification bar/scatter values are fold
means. The Pan Few-Shot difference computed from printed scores can differ by
0.0001 from the unrounded paired-analysis estimate. No data were changed to force
those quantities to agree.
