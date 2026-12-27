# A Unified Evaluation Protocol for Cross-Paradigm Mobile App Review Classification

## Status and scope

This is a **pre-submission reviewer-audit candidate**, assembled from the completed
experiments. It is not yet the final Zenodo release. The corrected Sparse ON
predictions are authoritative for those six evaluations. Statistical comparisons,
qualitative samples, manuscript tables, and figures that depend on the replaced
predictions must still be updated before publication. Superseded Sparse ON results
and old analysis workbooks are deliberately absent from this candidate.

There is one documented entry point, `run.py`. The PEFT training source is
`04_PEFT/code/Experiment_3_PEFT_FineTuning.py`; it is byte-identical to the source
executed for the six corrected evaluations. Its accompanying attention module is
`04_PEFT/code/sparse_attention_fixed.py`. No historical repair script is required
to run these files. Python helper modules are implementation dependencies, not
separate experiments that a reviewer must manually combine.

## Requirements and installation

The recorded corrected execution used Python **3.12.3**, an NVIDIA A100-SXM4-40GB,
PyTorch **2.14.0+cu130**, Transformers **5.17.0**, PEFT **0.20.0**, Accelerate
**1.15.0**, and bitsandbytes **0.51.0**. `requirements.txt` is generated from that
execution environment. Exact installed distribution versions are retained under
`provenance/`. A CUDA-compatible Linux runtime and an adequate NVIDIA driver are
required for the GPU checks. The 8B model is loaded in NF4 with BF16 computation.
Other hardware/driver combinations have not been verified by this audit.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py environment
```

If the recorded CUDA-specific PyTorch wheel is not available from the configured
package index, use the appropriate official PyTorch CUDA wheel source; do not
silently substitute a different major version and describe it as the recorded
environment. The fresh-folder check on the original Lambda machine may reuse
its existing verified Python environment. That checks package portability across
directories, not an independent clean installation or a different platform.

Access to `meta-llama/Meta-Llama-3-8B-Instruct` requires an authorized Hugging Face
account and acceptance of its access conditions. Authenticate locally with
`hf auth login`, or supply `HF_TOKEN` privately through the process environment.
Model/tokenizer revision:
`8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`. Base weights are downloaded through
Hugging Face or reused from its cache; they are not redistributed in this ZIP.
Credentials are never included. No API key is needed for the PEFT reviewer audit.

## Quick reviewer audit

Extract the ZIP into a **new directory**. Run these commands from the extracted
package root. Outputs must be new directories; existing directories are never
overwritten.

```bash
python run.py verify
python run.py metrics --output ../uep_metrics_audit
python -u run.py reviewer-audit --gpu --output ../uep_reviewer_audit
```

The last command:

1. Checks packaged file hashes, dataset sizes, exact training-code identity, and
   the installed core versions.
2. Independently recomputes Macro-F1, Weighted-F1, and accuracy from all 120
   packaged PEFT fold prediction sets, and checks the corrected aggregates.
3. Runs the attention-mask unit tests on CPU, including causality, padding,
   keyword metadata, numerical gradients, and no-keyword fallback.
4. Executes the **actual PEFT training script** for LoRA and DoRA with diagnostic
   runtime limits: fold one, eight real training cases, four internal validation
   cases, two optimizer steps, and no warmup. It checks sparse-mask activation,
   metric exports, checkpoint saving, exact adapter/head reloading, and matching
   classifications after reload. The released training file is not rewritten;
   only the fold loop and Trainer runtime limits are bounded in the diagnostic
   process. Diagnostic metrics are not research results.
5. Reloads each packaged Pan fold-one research checkpoint (LoRA and DoRA) and
   compares all 139 test classifications against the packaged stored predictions.

Success ends with `REVIEWER AUDIT PASS` and writes
`REVIEWER_AUDIT_REPORT.json`. Any failed check raises an error. Do not discard a
failed check or relax tolerances without investigating the reason.

This candidate is intended to be tested using the commands above. A bundled
historical report is not a claim that these new package commands have already
passed. Preserve the newly generated report after execution.

The existing `verification/checkpoint_reload_60folds.json` separately records a
successful reload of all sixty corrected research checkpoints, with **14,462
classifications compared and zero differences**. Two representative adapters are
included for a compact reviewer check; all sixty adapters remain in the private
full backup. Reload agreement establishes saved-checkpoint inference consistency,
not reproduction of training from initialization or robustness across seeds.

## Full PEFT experiment

The following command performs **full ten-fold training**, rather than the quick
audit. It can take hours and must be selected explicitly.

```bash
python -u run.py train --dataset pan --method dora --sparse on --output ../pan_dora_full_run
```

Choose `pan`, `f-droid`, or `clap`; `lora` or `dora`; and `on` or `off` explicitly.
The entry point locates packaged datasets relative to itself and writes to the
requested output directory. It does not depend on `/home/ubuntu`, the original
Lambda job folders, or the caller's current working directory. Internal record
identifiers in provenance reports can retain their original absolute paths as
historical information; runtime commands do not use those paths.

Full-training settings are unchanged from the executed corrected source: seed 42,
stratified ten-fold CV, stratified internal validation of 10% of each outer training
partition, then training-only oversampling; rank 8, alpha 16, dropout 0.05; learning
rate 5e-5; three epochs; train/evaluation batches 4/16; maximum length 256; weight
decay 0.01; 10% warmup; early-stopping patience two. Predetermined keyword sets are
in the training source and the keyword-generation materials are retained.

Sparse attention uses a **dense additive mask**, not an optimized sparse kernel.
It preserves causality and padding constraints, combines keyword global positions
with the original local-band definition (`band_width=32`, radius 16 before causal
intersection), and falls back to native causal attention when no keyword is found.
No computational speedup or memory saving follows merely from masking.

The corrected Sparse ON runs and historical Sparse OFF runs have separate
provenance. The new code can execute either switch setting, but this audit does
not assert that a new full Sparse OFF training run has been repeated, nor that
all observed ON/OFF differences isolate sparsity from every execution difference.

## Zero-shot and prompting sources

The original source scripts, prompt materials, and stored inference outputs are
retained in `02_Zero_Shot/` and `03_Prompting/`. One entry point can dispatch them:

```bash
python run.py inference --dataset f-droid --model distilbert-base-uncased --output ../fdroid_embedding_run
python run.py inference --dataset clap --model meta-llama-3-8b-instruct --few-shot --output ../clap_prompt_run
```

The switches `--few-shot`, `--persona`, and `--cot` are explicit and default to OFF.
Original prompt text and model logic are not rewritten. Additional dependencies
for embedding and API experiments are listed in `requirements-inference.txt`.
These optional inference/API branches are outside the present GPU audit; do not
describe them as independently re-executed by the PEFT check. GPT-4o requires
`OPENAI_API_KEY` and incurs provider charges. The historical `gpt-4o` alias was
not snapshot-pinned, so provider-side future reproduction is limited.

## Data, outputs, and analysis boundaries

- `01_Datasets/`: the three original released dataset files; Pan contains 1,390
  sentence-level classification instances, not necessarily independent reviews.
- `04_PEFT/outputs/`: six historical Sparse OFF evaluations and six corrected
  Sparse ON evaluations. Every configuration retains per-fold and pooled results.
- `audit_assets/`: two real Pan fold-one checkpoints and their training,
  validation, test partitions, and stored predictions for the quick audit.
- `06_Grouped_Sensitivity/`: the separate DoRA Sparse OFF grouped evaluation,
  saved split indices, results, and original grouped-evaluation source scripts.
  These scripts retain their documented CLI options; they are not invoked by the
  primary PEFT training command or by the short reviewer audit.
- `provenance/`: executed environment, source identity, hashes, and completion
  records; absolute paths here are historical records.
- `verification/`: earlier successful reload report and execution logs.

Reported fold-mean Macro-F1 and pooled out-of-fold Macro-F1 are distinct and are
recomputed separately. The grouped evaluation is a sensitivity analysis and must
not be substituted cell-by-cell into the original record-level results table.
Grouped results do not establish independence of unavailable application or
source-review metadata. A final public release must include revised statistical
scripts/results and qualitative artifacts aligned to the corrected predictions;
that scientific update is outside this package-operability audit.

Dataset and external resource rights remain with their respective holders. See
`LICENSE` and `THIRD_PARTY_NOTICES.md`. The package's license does not override
LLaMA access conditions or third-party dataset/resource licenses.

