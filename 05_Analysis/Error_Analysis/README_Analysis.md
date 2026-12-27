# Qualitative error analysis

Final data for the manuscript dated 25 December 2026. The configurations are
Meta-Llama-3-8B-Instruct instruction-only Zero-Shot, Few-Shot Prompting, and
DoRA with Compound Sparse Attention enabled. These are the selected
configurations used in the primary paired statistical analysis.

## Main files

- `Error_Coding_Complete_118.xlsx`: final coded cases, live category-count and
  reliability formulas, independent assignments, six consensus decisions,
  codebook and sampling summary. Open the Summary sheet first.
- `qualitative_final.json`: authoritative machine-readable final coding and
  independent-coder records. No unreviewed category assignments remain.
- `results/coded_cases_118.csv`: final case-level export using the final model
  predictions, not historical predictions.
- `results/independent_coding_30.csv`: two independent assignments before consensus.
- `results/Table24_sample_sizes.csv` and `results/Table26_category_counts.csv`:
  values corresponding to the manuscript tables.
- `results/QUALITATIVE_VERIFICATION_REPORT.json`: verification of all case-level
  predictions, counts, independent evidence and reliability.
- Nine prediction workbooks: six inference inputs and three final PEFT pooled
  out-of-fold prediction inputs. Original input bytes are preserved.
- `inference_sampling_notes.csv`: retained prospective stopping notes for the
  six inference-based conditions. Per-case fine-grained codes are unavailable.
- `error_code.py`: verifies the evidence and regenerates CSV tables and the
  verification report. It does not generate human codes or resample cases.
- `audit/`: separate provenance and original coding evidence. Historical files
  in its evidence archive are not inputs to the final manuscript tables.

## Final sample and error pools

| Dataset | Zero-Shot sample | Prompting sample | PEFT sample | Sample total |
|---|---:|---:|---:|---:|
| F-Droid | 13 | 14 | 4 | 31 |
| CLAP | 13 | 13 | 22 | 48 |
| Pan | 13 | 13 | 13 | 39 |
| Total | 39 | 40 | 39 | 118 |

| Dataset | Zero-Shot errors | Prompting errors | PEFT errors |
|---|---:|---:|---:|
| F-Droid | 870 | 1224 | 252 |
| CLAP | 1764 | 2050 | 355 |
| Pan | 486 | 835 | 290 |

Error-pool counts and qualitative sample sizes measure different quantities.
Sample identifiers are stable and may contain gaps. Do not renumber them or
infer the final sample size from the largest identifier or coding-order value.
Source-row candidate identifiers are included for PEFT where available. If a
text-label match has multiple source candidates, the evidence does not select
an arbitrary unique occurrence.

## Sampling and interpretation

For Zero-Shot and Prompting, error instances were ordered separately within
each condition using seed42 and class-stratified ordering. The initial sample
of ten was followed by three consecutive cases introducing no new fine-grained
code. F-Droid Prompting stopped at14 because case11 introduced a new code.
The other five inference conditions stopped at13. These decisions are recorded
in the retained notes. Full per-case code emergence cannot be reconstructed.

PEFT uses a non-probability sample of39 verified errors. No new random sampling,
new label-pair stopping point, semantic saturation or complete coverage of error
types is claimed. Its provenance is available separately in the audit record.
Category frequencies describe these cases, not the full error populations.
Unequal sample sizes are not evidence of differences in error prevalence.

The five-category frame is unchanged. Each case has one primary category.
C5 is a residual category used when C1–C4 do not apply. Final category totals
are C1=12, C2=38, C3=18, C4=15 and C5=35. PEFT category totals are5,8,11,6,9.

## Independent coding and consensus

The independent subset contains30 cases:12 Zero-Shot,12 Prompting and6 PEFT,
covering all nine dataset–paradigm conditions. It is an eligibility-filtered
subset of existing independent evidence, not a newly drawn random sample of
the final118 cases. The source eligibility trail is in `audit/`.

The second coder was blinded to the first coder's assignment. Agreement before
discussion is24/30 (80.0%), Cohen's kappa0.7424892703862661 (0.74 as reported),
and coverage30/118=25.4%. Six disagreements were resolved by consensus, with
four category changes. Original independent assignments are preserved and are
not replaced by consensus assignments in the reliability calculation. The
remaining88 cases are single-coded. No new independent second coding is claimed
for the three PEFT cases whose predictions required renewed primary review.

## Reproduce the checks

Use Python3.10 or later. No external packages, model access or GPU is required.

```bash
python error_code.py
```

The script verifies118 unique errors against all nine prediction inputs,
source-row candidates, category totals, all30 independent cases and the six
consensus decisions. It also checks the case-level workbook export. Outputs
are regenerated in `results/`, or in a separate folder with `--output PATH`.
The human coding itself and semantic saturation decisions cannot be recreated
automatically. Excel formulas make table counts and kappa auditable, but an
edit to the workbook does not automatically change the authoritative JSON.

## Package scope

This directory replaces the complete previous `05_Analysis/Error_Analysis/`
directory. Its final workbook supersedes the135-case and34-case workbooks in
the old active directory. Those original records survive only in the clearly
labelled audit evidence archive. Old sampling scripts must not be used to
claim that the current39-case PEFT sample follows a new stopping rule.

This update does not alter PEFT training code, zero-shot or prompting code,
quantitative statistical analyses, datasets or scientific predictions.
No separate fine-grained-code taxonomy/mapping file was present in the supplied
qualitative source files. The retained notes and the five-category codebook
are supplied, without inventing missing fine-grained records.
