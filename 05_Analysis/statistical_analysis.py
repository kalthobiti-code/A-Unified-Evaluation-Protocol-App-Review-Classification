"""
Updated statistical analysis (post-PEFT-rerun, 2026-10-24).
Matching: (text, true_label, occurrence_index), no deduplication.
Specs confirmed from previous session notes.
"""
import numpy as np, pandas as pd, warnings
from scipy import stats
from sklearn.metrics import f1_score
warnings.filterwarnings("ignore")

SEED = 42
DS = [("f-droid","F-Droid"), ("clap","CLAP"), ("pan","Pan")]
PRE_ZS = "meta-llama-3-8b-instruct"
PRE_FS = "meta-llama-3-8b-instruct"

def _occ(df, tc, lc):
    df = df.copy()
    if df.isna().any().any():
        raise ValueError("Missing text, true label, or prediction; alignment stopped.")
    df["_occ"] = df.groupby([tc, lc]).cumcount()
    return df

def load_zs(d):
    x = pd.read_excel(f"RESULT_{d}_{PRE_ZS}_zeroshot.xlsx", sheet_name="Predictions")
    x = x[["text","gold","Predicted"]].rename(columns={"gold":"true_label","Predicted":"pred_zs"})
    return _occ(x, "text", "true_label")

def load_pr(d):
    x = pd.read_excel(f"RESULT_{d}_{PRE_FS}_fewshot.xlsx", sheet_name="Predictions")
    x = x[["text","gold","Predicted"]].rename(columns={"gold":"true_label","Predicted":"pred_pr"})
    return _occ(x, "text", "true_label")

def load_pf(d):
    x = pd.read_excel(f"all_folds_predictions{d}.xlsx")
    x = x[["text","true_label","pred_label"]].rename(columns={"pred_label":"pred_pf"})
    return _occ(x, "text", "true_label")

def align(d):
    k = ["text","true_label","_occ"]
    zs, pr, pf = load_zs(d), load_pr(d), load_pf(d)
    expected = {"f-droid": 2841, "clap": 3000, "pan": 1390}[d]
    for name, frame in [("Zero-Shot", zs), ("Prompting", pr), ("PEFT", pf)]:
        if len(frame) != expected:
            raise ValueError(f"{d}: {name} has {len(frame)} rows; expected {expected}.")
        if frame.duplicated(k).any():
            raise ValueError(f"{d}: non-unique alignment keys in {name}.")
    # Occurrence indices must refer to the same duplicate order in ZS and prompting.
    if not zs[["text", "true_label"]].equals(pr[["text", "true_label"]]):
        raise ValueError(f"{d}: Zero-Shot/Prompting row order or gold labels differ.")
    # PEFT is fold-ordered. Ambiguous duplicate pairings are safe only when its
    # predictions are identical within each repeated (text, true_label) group.
    if (pf.groupby(["text", "true_label"])["pred_pf"].nunique() > 1).any():
        raise ValueError(f"{d}: PEFT duplicate predictions differ; stable instance IDs required.")
    m = zs.merge(pr, on=k, how="outer", validate="one_to_one", indicator=True, sort=False)
    if not m["_merge"].eq("both").all():
        raise ValueError(f"{d}: unmatched Zero-Shot/Prompting text or gold labels.")
    m = m.drop(columns="_merge").merge(
        pf, on=k, how="outer", validate="one_to_one", indicator=True, sort=False)
    if not m["_merge"].eq("both").all() or len(m) != expected:
        raise ValueError(f"{d}: incomplete PEFT alignment or mismatched gold labels.")
    # Restore the original left-merge order so bootstrap draws remain unchanged.
    m = zs[k].merge(m.drop(columns="_merge"), on=k, how="left",
                    validate="one_to_one", sort=False)
    m = m[list(zs.columns) + ["pred_pr", "pred_pf"]]
    print(f"{d}: {len(m)}/{expected} matched; no records discarded.")
    return m

def mcnemar(x, y, g):
    cx = (x==g).values; cy = (y==g).values
    b = int((cx & ~cy).sum()); c = int((~cx & cy).sum()); n = b+c
    if n==0: return b,c,1.0
    if n<25: p = stats.binomtest(min(b,c), n, 0.5).pvalue
    else: p = stats.chi2.sf((abs(b-c)-1)**2/n, 1)
    return b, c, p

rowsC, rowsD, long_rows = [], [], []
total = 0

for d, dl in DS:
    m = align(d); total += len(m); g = m["true_label"]
    n = len(m)
    # Fresh RNG per dataset; same draw indices across the three comparisons
    rng = np.random.default_rng(SEED)
    B = 2000
    B_idx = rng.integers(0, n, (B, n))
    gv = g.values
    preds = {"pred_zs": m["pred_zs"].values,
             "pred_pr": m["pred_pr"].values,
             "pred_pf": m["pred_pf"].values}

    pairs = [("Zero-Shot vs Prompting","pred_zs","pred_pr"),
             ("Prompting vs PEFT","pred_pr","pred_pf"),
             ("Zero-Shot vs PEFT","pred_zs","pred_pf")]

    for nm, c1, c2 in pairs:
        # McNemar
        b, c, p = mcnemar(m[c1], m[c2], g)
        rowsC.append({"Dataset":dl, "Comparison":nm, "b":b, "c":c, "p-value":p})
        # Bootstrap: diff = macroF1(c2) - macroF1(c1), using SAME B_idx for this dataset
        a = preds[c2]; b_ = preds[c1]
        diffs = np.empty(B)
        for i in range(B):
            ii = B_idx[i]
            diffs[i] = (f1_score(gv[ii], a[ii], average="macro", zero_division=0)
                        - f1_score(gv[ii], b_[ii], average="macro", zero_division=0))
        obs = (f1_score(gv, a, average="macro", zero_division=0)
               - f1_score(gv, b_, average="macro", zero_division=0))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rowsD.append({"Dataset":dl, "Comparison":nm,
                      "Macro-F1 difference":round(obs,4),
                      "95% CI lower":round(lo,4), "95% CI upper":round(hi,4),
                      "Excludes zero":"Yes" if lo*hi>0 else "No"})

    for i in range(n):
        inst = f"{dl}_{i}"; gi = g.iloc[i]
        for para, col in [("ZeroShot","pred_zs"),("Prompting","pred_pr"),("PEFT","pred_pf")]:
            long_rows.append({"instance":inst, "dset":dl, "paradigm":para,
                              "correct": int(m[col].iloc[i] == gi)})

print(f"Total matched instances: {total}")
print(f"Total observations: {total*3}")

tbl_mcnemar = pd.DataFrame(rowsC)
tbl_mcnemar["Bonferroni (global, k=9)"] = ["Significant" if p<0.05/9 else "Not significant" for p in tbl_mcnemar["p-value"]]
tbl_mcnemar["p-value"] = tbl_mcnemar["p-value"].map(lambda x: "< 1e-300" if x<1e-300 else ("%.3e"%x if x<0.001 else "%.4f"%x))
tbl_boot = pd.DataFrame(rowsD)

print("\n=== Table 20: McNemar ==="); print(tbl_mcnemar.to_string())
print("\n=== Table 21: Bootstrap ==="); print(tbl_boot.to_string())

# -------- GEE --------
import statsmodels.api as sm
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from patsy import dmatrices

long_df = pd.DataFrame(long_rows)
long_df["paradigm"] = pd.Categorical(long_df["paradigm"], categories=["ZeroShot","Prompting","PEFT"])
long_df["dset"] = pd.Categorical(long_df["dset"], categories=["F-Droid","CLAP","Pan"])

formula = "correct ~ C(paradigm, Treatment(reference='ZeroShot')) * C(dset, Treatment(reference='F-Droid'))"
y, X = dmatrices(formula, data=long_df, return_type="dataframe")
groups = long_df["instance"]
res = GEE(y, X, groups=groups, family=Binomial(), cov_struct=Exchangeable()).fit()
print("\n=== Table 22: GEE ===")
print(res.summary())

interaction = [c for c in X.columns if ":" in c]
R = np.zeros((len(interaction), len(X.columns)))
for i, t in enumerate(interaction):
    R[i, list(X.columns).index(t)] = 1
w = res.wald_test(R)
print(f"\nWald test on interaction terms: {w}")
