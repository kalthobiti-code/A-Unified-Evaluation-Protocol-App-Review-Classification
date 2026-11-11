"""
second_coder_sample.py

Draws a stratified random subsample of coded error instances for independent
re-coding by a second coder. Writes two separate workbooks so that the file
shared with the second coder does not contain the primary coder's assignments.

Input:
    INPUT_FILE : workbook produced by applying `error_code.py` to the prediction
                 files and completing manual coding. It must contain one sheet
                 per dataset-paradigm condition (named exactly as in GROUP_SHEETS
                 below) with columns:
                 id, text, true_label, predicted_label, paradigm, configuration,
                 coding_order, Error_Category
                 where Error_Category contains one of {C1, C2, C3, C4, C5}.

Outputs (two files):
    TEMPLATE_FILE -- blank template. Sheets:
                       Coder2_Sample  (no Error_Category; Coder2_Code column
                                       empty for all 34 rows)
                       Codebook
    MASTER_FILE   -- internal only, kept by the primary coder. Sheets:
                       Master    (retains Error_Category and Source_Sheet)
                       Codebook

Procedure (deterministic, seed 42):
    1. Concatenate all nine condition sheets into one pool.
    2. Shuffle the nine stratum names with numpy.random.default_rng(42).
    3. Allocate TARGET_N // 9 instances to each stratum, plus one extra to
       the first (TARGET_N % 9) strata in the shuffled order.
    4. Draw instances within each stratum using the same rng.choice
       (rng state continues across strata).
    5. Shuffle the final sample and assign running IDs C2_01..C2_<TARGET_N>.

Reproducibility:
    All randomness is driven by one seeded numpy.random.default_rng(42).
    Running this script twice on the same INPUT_FILE yields the same sample.

Library versions used:
    python   3.12
    pandas   2.2.x
    numpy    2.0.x
    openpyxl 3.1.x
"""

import pandas as pd
import numpy as np

INPUT_FILE    = "Error_Coding_Complete_135.xlsx"
TEMPLATE_FILE = "SECOND_CODER_34_TEMPLATE.xlsx"
MASTER_FILE   = "Master_34_Internal.xlsx"

SEED = 42
TARGET_N = 34  # ~25% of 135 (O'Connor & Joffe, 2020)

GROUP_SHEETS = [
    "03_F-Droid_Zero-Shot",
    "04_F-Droid_Prompting",
    "09_F-Droid_PEFT",
    "05_CLAP_Zero-Shot",
    "06_CLAP_Prompting",
    "10_CLAP_PEFT",
    "07_Pan_Zero-Shot",
    "08_Pan_Prompting",
    "11_Pan_PEFT",
]

rng = np.random.default_rng(SEED)

all_rows = []

for sheet in GROUP_SHEETS:
    df = pd.read_excel(INPUT_FILE, sheet_name=sheet)

    coded = df[
        df["Error_Category"].notna() &
        df["Error_Category"].astype(str).str.startswith("C")
    ].copy()

    coded["Source_Sheet"] = sheet
    all_rows.append(coded)

combined = pd.concat(all_rows, ignore_index=True)

print("Total coded cases available:", len(combined))

strata = GROUP_SHEETS.copy()
rng.shuffle(strata)

base_n    = TARGET_N // len(strata)
remainder = TARGET_N %  len(strata)

sampled_parts = []

for i, stratum in enumerate(strata):
    g = combined[combined["Source_Sheet"] == stratum].copy()

    n_take = base_n + (1 if i < remainder else 0)

    selected_idx = rng.choice(
        g.index.to_numpy(),
        size=n_take,
        replace=False,
    )

    sampled_parts.append(combined.loc[selected_idx].copy())

sample = pd.concat(sampled_parts, ignore_index=True)

sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)

sample.insert(
    0,
    "Coder2_ID",
    [f"C2_{i+1:02d}" for i in range(len(sample))],
)

# MASTER (internal): retains Error_Category and Source_Sheet.
master = sample.copy()

# TEMPLATE: drop primary code and internal provenance.
# Coder2_Code column is empty for all 34 rows.
template = sample.drop(
    columns=[c for c in ["Error_Category", "Source_Sheet"] if c in sample.columns]
).copy()
template["Coder2_Code"] = ""

codebook = pd.read_excel(INPUT_FILE, sheet_name="01_Codebook")

with pd.ExcelWriter(TEMPLATE_FILE, engine="openpyxl") as writer:
    template.to_excel(writer, sheet_name="Coder2_Sample", index=False)
    codebook.to_excel(writer, sheet_name="Codebook", index=False)

with pd.ExcelWriter(MASTER_FILE, engine="openpyxl") as writer:
    master.to_excel(writer, sheet_name="Master", index=False)
    codebook.to_excel(writer, sheet_name="Codebook", index=False)

print("\nSample distribution:")
print(master["Source_Sheet"].value_counts().sort_index())

print("\nTotal sampled:", len(master))
print(f"\nDONE -> {TEMPLATE_FILE}")
print(f"DONE -> {MASTER_FILE}")
