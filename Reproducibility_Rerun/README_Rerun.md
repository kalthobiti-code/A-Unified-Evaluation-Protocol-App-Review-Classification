# Independent Re-Run Validation (Run 2)

This folder contains a **single independent re-execution** of five representative configurations, one per family/paradigm, to assess execution consistency under the reported protocol. This check uses the same local seed and does not assess robustness to seed variation.

## Method

The local checks follow the experimental code and fixed hyperparameters, with seed 42. For PEFT, the model was retrained from scratch. For API-based models (GPT-4o), calls used the same `gpt-4o` alias (no dated snapshot was pinned).

## Configurations Re-Run (5 total)

| # | Paradigm             | Configuration                     | Dataset  |
|---|----------------------|-----------------------------------|----------|
| 1 | Exp1 — Embedding     | DistilBERT-base-uncased           | F-Droid  |
| 2 | Exp1 — NLI           | RoBERTa-large-MNLI                | F-Droid  |
| 3 | Exp1 — LLM           | GPT-4o (zero-shot)                | Pan      |
| 4 | Exp2 — Prompting     | GPT-4o + CoT + Few-Shot           | CLAP     |
| 5 | Exp3 — PEFT          | DoRA + Compound Sparse Attention  | F-Droid  |

## Results (see paper Table 19)

| # | Config              | Run 1 MF1 | Run 2 MF1 | Δ MF1  |
|---|---------------------|-----------|-----------|--------|
| 1 | DistilBERT / F-Droid| 0.6777    | 0.6777    | 0.0000 |
| 2 | RoBERTa-MNLI / F-Droid | 0.6471 | 0.6471    | 0.0000 |
| 3 | GPT-4o / Pan        | 0.7044    | 0.7044    | 0.0000 |
| 4 | GPT-4o+CoT+FS / CLAP| 0.7675    | 0.7731    | +0.0056|
| 5 | DoRA+Sparse / F-Droid | 0.9117  | 0.9117    | 0.0000 |

**Maximum observed absolute deviation in Macro-F1 = 0.0056** (GPT-4o + CoT + FS on CLAP). Because the `gpt-4o` alias was used without a dated snapshot, exact long-term reproduction of the API-based results cannot be guaranteed; the observed difference should not be attributed to a specific cause from this re-execution alone.

## Access Dates

- **Zero-Shot (local models):** 16 Sep 2026
- **GPT-4o (Pan ZS):** 16 Sep 2026
- **GPT-4o (CLAP CoT+FS):** 16 Sep 2026
- **PEFT (DoRA + Sparse ON, F-Droid):** 27 Oct 2026, as recorded in `logs/rerun_dora_fdroid.log`. The log timestamps do not specify a time zone.

## Environment records

The experiments used the following Lambda Labs hardware and software environment, documented in `rerun_metadata.txt` on 16 September 2026:

- **Hardware:** NVIDIA A100-SXM4-40GB, Driver 580.105.08
- **Software:** Python 3.10.12, torch 2.14.0+cu130, transformers 5.17.0, peft 0.20.0, accelerate 1.15.0, CUDA 13.0

The PEFT experiments were conducted in October using the same hardware and software environment, with no changes.

## Included PEFT artifacts

The PEFT output folder includes fold files and exported predictions and metrics. Trained model weights and training checkpoints are not included in this distribution. The exported results support verification of the reported metrics; generating predictions from the base model requires running the training code.

The `train_oversampled` CSV files in the fold archive are legacy exports created before the validation split. They do not represent the final training subsets used by the training code, which separates validation data before oversampling the remaining training data.

## PEFT evidence and locations

- Output folder: `results/finetune_outputs_dora_sparse-ON_f-droid/`
- Execution log: `logs/rerun_dora_fdroid.log`
- The log records all ten completed folds, starting at 2026-10-27 09:31:00.538 and ending with summary export at 2026-10-27 11:46:09.330 (time zone unspecified).
- The model resource URLs identify commit `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` for Meta-Llama-3-8B-Instruct.
- The arithmetic means of the four-decimal fold scores printed in the log are 0.911650 for Macro-F1 and 0.913890 for Weighted-F1, consistent with the reported 0.9117 and 0.9139. Full-precision comparisons should use the exported fold workbooks; rounded log scores alone cannot establish exact full-precision equality.
- Split diagnostics distinguish original source rows from identical review texts: the log reports no shared source rows between training and validation, while identical texts from different original rows can occur across splits. These diagnostics do not establish text-disjoint evaluation.

This folder documents the reproducibility check reported in Table 19. It does not establish multi-seed robustness or identify the cause of API output variation.
