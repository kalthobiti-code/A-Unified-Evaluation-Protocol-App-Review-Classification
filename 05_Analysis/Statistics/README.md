# Stored-prediction statistical analyses

From the package root: `python run.py statistics --output ../statistics_reproduced`.
Install `requirements-analysis.txt` in a separate Python environment first.

The archived inputs contain 7,231 source rows and twelve configurations per row:
instruction-only inference, seven prompting configurations and four PEFT settings.
`reproduce.py` verifies them against raw exports, runs `sensitivity.py` unchanged,
and regenerates nine primary comparisons, 33 exploratory comparisons, paired
bootstrap intervals (2,000 resamples; seed 42), the GEE interaction model and the
grouped-versus-original comparison. Primary McNemar tests use global Bonferroni
across nine; exploratory McNemar tests use Holm across 33. Bootstrap intervals
are individual unadjusted 95% percentile intervals conditional on predictions.
McNemar and GEE concern correctness; neither directly tests Macro-F1.
Overlapping CV training sets and source dependencies are not fully captured.

Saved results in this folder are the reference. New results go to a fresh folder.
`provenance/historical_recompute.py` records the original computation workflow;
its old workspace paths are historical evidence, not reproduction instructions.
Original OFF prediction exports omit source-row IDs. Their archived occurrence
alignment is retained and full text/gold/prediction multiplicities are checked.
Current manuscript: Table 21 McNemar; Table 22 bootstrap; Table 23 GEE.
