# UEP replication package

Version **1.0.4**, prepared 27 December 2026.
It combines the final scientific results, analysis inputs, source and figures.
The single documented entry point is `run.py`. No repair script must be applied.
The PEFT engine is `04_PEFT/code/Experiment_3_PEFT_FineTuning.py`, accompanied by
`sparse_attention_fixed.py`; helper modules are normal implementation dependencies.

## Start without model downloads

Extract into a new folder. From that package root:

```bash
python run.py verify-files
python3.12 -m venv ../uep-analysis-env
source ../uep-analysis-env/bin/activate
python -m pip install -r requirements-analysis.txt
python run.py analysis-audit --output ../complete_cpu_audit
```

Or run the checks separately:

```bash
python run.py metrics --output ../peft_metrics
python run.py inference-metrics --output ../inference_metrics
python run.py statistics --output ../statistical_results
python run.py qualitative --output ../qualitative_results
python run.py grouped-check
python run.py leakage-audit --output ../leakage_results
python run.py figures --output ../publication_figures
```

These commands use stored predictions and supplied evidence. They do not load
8B weights, retrain, call GPT-4o, sample new qualitative cases or create human codes.
Outputs must be new directories. `verify-files` uses Python's standard library.
The analysis environment is separate from the historical GPU environment because
the recorded experiment and subsequent analysis used different library versions.

The reference and current verification records are under `verification/`.
`verification/current_20261227/CPU_ANALYSIS_AUDIT_REPORT.json` records the CPU
stored-evidence checks; `verification/historical/` preserves the original Lambda
reports. The personal preparation summary is not distributed in this package.
Passing stored-result checks is not a claim of robustness across seeds or hardware.

## Re-run PEFT on a GPU

Historical corrected execution: Python 3.12.3, NVIDIA A100-SXM4-40GB,
PyTorch 2.14.0+cu130, Transformers 5.17.0, PEFT 0.20.0, Accelerate 1.15.0,
bitsandbytes 0.51.0. Exact distributions and hardware are recorded in
`provenance/executed_environment.json` and adjacent files. Install
`requirements.txt` in a separate CUDA-compatible environment; do not install the
analysis pins over it. CUDA wheel availability and driver compatibility must be
checked for the target machine. A clean GPU installation was not tested by this
package assembly.

```bash
python run.py environment
python run.py verify
python -u run.py reviewer-audit --gpu --output ../gpu_reviewer_audit
```

`verify` retains strict checks of recorded core versions. The GPU audit runs the
actual PEFT engine with two diagnostic optimizer steps for each adapter method,
checks save/reload, and reloads the two supplied Pan research adapters against
139 held-out classifications each. Diagnostic scores are not paper results.

Full ten-fold training is explicit and expensive:

```bash
python -u run.py train --dataset pan --method dora --sparse on --output ../pan_dora_full
python -u run.py grouped-train --dataset pan --output ../pan_grouped_dora_off
```

Main training supports datasets `pan`, `f-droid`, `clap`, methods `lora`, `dora`,
and sparse `on`, `off`. Grouped training is specifically DoRA Sparse OFF and
consumes the archived group-disjoint train/validation/test partitions.

Access to `meta-llama/Meta-Llama-3-8B-Instruct` requires authorization from its
provider. Authenticate locally or supply `HF_TOKEN` privately. Main corrected
PEFT and grouped tokenizer/model revision is
`8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`. Base weights are not redistributed.

Main PEFT settings: seed 42; stratified ten-fold CV; stratified internal validation
of 10% of outer training rows; training-only oversampling after that split; rank 8,
alpha 16, dropout .05; learning rate 5e-5; three epochs; train/eval batches 4/16;
maximum length 256; weight decay .01; 10% warmup; early-stopping patience two;
NF4 loading with BF16 computation. The exact engine hash matches the V2 source
used for the recorded Sparse OFF and F-Droid retraining checks. Its one export
assignment is guarded when sparse metadata are absent; no model/training change
was introduced by this package assembly.

Compound Sparse Attention uses a dense additive mask and dense attention backend,
not an optimized sparse kernel. It combines keyword-driven global positions with
a causal local band (`band_width=32`, radius 16 before causal intersection),
preserves padding/causality and falls back to native causal attention when no
keyword is present. Masking alone establishes no speedup or memory reduction.

## Inference and prompting

```bash
python run.py inference --dataset f-droid --model distilbert-base-uncased --output ../embedding_run
python run.py inference --dataset clap --model meta-llama-3-8b-instruct --few-shot --output ../fewshot_run
```

`--few-shot`, `--persona`, and `--cot` default OFF. Prompt text, seed examples,
model registry and original inference logic are retained. Additional dependencies
are listed in `requirements-inference.txt`; API runs require private credentials
and can incur costs. The supplied `gpt-4o` alias was not dated-snapshot pinned.
The original inference source also lacks immutable HF revision pins. The registry
is exported under `provenance/inference_model_registry.json`; unavailable historical
revisions are not reconstructed or replaced by present-day revisions. Stored
inference classifications are reproducible as analysis inputs, but future API or
unpinned-model runs cannot be guaranteed to return identical predictions.

## Contents and reported quantities

| Location | Contents |
|---|---|
| `01_Datasets/` | Exact three benchmark files; hashes in `provenance/dataset_files.json` |
| `02_Zero_Shot/` | Inference source and 39 evaluation exports |
| `03_Prompting/` | Same inference source, fixed templates, external few-shot examples and 42 exports |
| `04_PEFT/` | Final engine, attention module, fixed keyword resources, 12 evaluations with ten folds each |
| `05_Analysis/Statistics/` | Aligned inputs, primary nine and exploratory 33 comparisons, GEE and portable reproduction |
| `05_Analysis/Error_Analysis/` | Final 118 coded cases, 30 independent double-coded cases, consensus and codebook |
| `05_Analysis/Dependency_Audits/` | Original split leakage audit and evidence |
| `06_Grouped_Sensitivity/` | Saved grouped indices, results, checks and DoRA OFF runner |
| `07_Figures/` | CSV plot inputs, source, five vector/PDF/600-dpi figures and editable diagrams |
| `audit_assets/` | Two compact Pan research adapters for functional reload checks |
| `verification/` | Current CPU analysis evidence and historical Lambda reports |
| `provenance/` | Version/source records and clearly separated original archive |

Mean fold Macro-F1 is not pooled out-of-fold Macro-F1. Descriptive best observed
configurations are not the post hoc configurations selected for primary tests.
Primary McNemar tests assess correctness with global Bonferroni across nine;
exploratory tests use Holm across 33. Bootstrap intervals are individual unadjusted
95% intervals conditional on predictions and evaluated instances. GEE concerns
correctness, not Macro-F1. These analyses do not capture retraining/seed variation
or fully account for overlapping CV training sets and unavailable source metadata.

Only the current `04_PEFT/outputs`, final statistics and final qualitative artifacts
are authoritative for revised results. The checksum-pinned historical release ZIP
is retained so original split/audit scripts can run; its old Sparse ON predictions
and old qualitative tables are provenance, not current paper results. Historical
reports retain original absolute paths as evidence; current documented commands
resolve inputs relative to the package and use explicit output folders.

## Tables, figures and rights

`TABLE_FIGURE_MAP.md` maps the revised manuscript to supplied evidence. Original
classification metric exports and measured timing summaries remain in their
experiment folders. Timing is retained as measured and cannot be regenerated
without rerunning the experiments. Manuscript narrative and bibliography tables
are editorial synthesis, not outputs fabricated by analysis scripts.

Figures are numbered by first manuscript appearance: 1 protocol, 2 alignment,
3 performance plus prompt sensitivity, 4 efficiency, 5 paired bootstrap. No numbers
were changed to accommodate numbering. Optional Word assembly additionally requires
`python-docx`; editable SVG, draw.io and PDF assets are already included.

Datasets and external resources retain their original rights. See `LICENSE` and
`THIRD_PARTY_NOTICES.md`. Dataset release identifiers/source metadata not retained
by the original benchmark files cannot be inferred; exact supplied bytes are
identified by checksums. Keyword construction needs the external dependencies
Gensim, spaCy and `en_core_web_sm`; final fixed keywords are supplied, so training
and stored-result analysis do not require keyword regeneration.

## Citation and version identity

The concept DOI `10.5281/zenodo.22936965` links the versions of this project.
Use the specific-version DOI displayed by Zenodo for the version downloaded.
The earlier DOI `10.5281/zenodo.24129407` identifies version 1.0.3 and must not be
used as the specific-version identifier for these 1.0.4 files. `CITATION.cff`
records the authors and current software version.

Explicit main fold source-row indices are supplied in `04_PEFT/split_indices/`. They were reconstructed from the archived algorithm and checked against all 120 current test exports; `python run.py split-indices --output ../split_indices` regenerates them. These are distinguished from indices saved during training.

The historical `fold*_train_oversampled.csv` exports are legacy diagnostics made
before the internal validation split and are not used for parameter updates.
The actual training exports are `fold*_train_actual_after_val_split.csv`.
The engine excludes validation first and then oversamples; the supplied explicit
source-row indices distinguish outer training, actual training, validation,
held-out test and actual oversampled training rows.
