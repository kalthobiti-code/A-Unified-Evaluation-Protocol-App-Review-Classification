Updated statistical analyses, 22 December 2026.

Corrected Sparse ON predictions replace only the six affected configuration-dataset outputs. Stable source-row IDs, exact text, gold labels, and complete coverage verified. Unchanged inference and Sparse OFF inputs are retained from the previously audited alignment; their 27 contrasts and bootstrap intervals match the earlier analysis.

Primary: nine paired correctness comparisons, global Bonferroni; individual unadjusted 95% paired bootstrap intervals from 2,000 resamples, default_rng(42) restarted for each dataset. Three configurations retained: instruction-only zero-shot, plain Few-Shot, DoRA Sparse ON. No retrospective best-configuration replacement.

Exploratory: seven prompting and four PEFT configurations versus zero-shot per dataset (33); global Holm adjustment for correctness tests; individual unadjusted bootstrap intervals. All four PEFT configurations remain above zero-shot in pooled Macro-F1 on each dataset; all 12 individual intervals are positive and all 12 correctness tests survive Holm.

McNemar uses Edwards continuity correction for discordant counts >=25 and exact binomial below 25. A raw numeric p-value of 0 in CSV denotes floating-point underflow, not a probability of exactly zero; report <1e-300.

GEE: binary correctness, exchangeable correlation clustered by instance, paradigm x dataset interaction, Zero-Shot and F-Droid references.

Grouped sensitivity uses DoRA Sparse OFF and compares pooled scores with the matching original DoRA Sparse OFF scores, not with Sparse ON or fold means. This is a separate targeted evaluation. It does not establish the absence of near-duplicate or application-level dependencies.

Limitations: post hoc exploratory design; fixed predictions; instance bootstrap does not model retraining, seed variation, shared source reviews or overlapping CV training sets. Grouped comparisons also differ in splits and execution provenance, so differences are descriptive rather than isolated causal leakage effects.

Run from the original workspace layout: python outputs/revision_dec22_statistics/recompute.py. The archive and earlier alignment inputs named in provenance.json are required to rebuild alignment. Already aligned inputs and sensitivity.py can be run standalone for the 33-comparison analysis.
