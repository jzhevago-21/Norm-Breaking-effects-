"""Step 4e: inter-coder agreement and AUC against the gold-standard (Juliana's) coding.

Usage: python -I 14_coding_agreement.py <validation_dir> <gold.xlsx|csv> [<gold_topup.xlsx|csv>]
Gold = Juliana's coding; second coder = claude_coding/codes.csv.
AUCs use design weights (each decile weighted to 10% of speeches, whatever the number coded in it),
with 95% bootstrap intervals. Writes validation_results.md.
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, cohen_kappa_score

def read(p):
    d = pd.read_excel(p) if p.endswith("xlsx") else pd.read_csv(p)
    d = d.rename(columns={"norm_breaking (1/0)": "gold", "confident (1/0)": "gold_conf"})
    return d[["id", "gold", "gold_conf"]]

def boot(y, s, w, n=2000, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            out.append(roc_auc_score(y[i], s[i], sample_weight=w[i]))
    return np.percentile(out, [2.5, 97.5])

def main(vdir, *gold_paths):
    g = pd.concat([read(p) for p in gold_paths])
    g = g[g.gold.isin([0, 1, "0", "1"])].astype({"gold": int})
    c = pd.read_csv(os.path.join(vdir, "claude_coding", "codes.csv"))
    keys = [pd.read_csv(os.path.join(vdir, f)) for f in ["coding_key_DO_NOT_OPEN_BEFORE_CODING.csv",
                                                         "coding_key_topup_DO_NOT_OPEN_BEFORE_CODING.csv"]
            if os.path.exists(os.path.join(vdir, f))]
    k = pd.concat(keys)
    m = g.merge(c, on="id").merge(k, left_on="id", right_on="code_id")
    # Design weights: every adjusted-score decile is 10% of speeches, so weight each coded
    # speech by 1 / (number coded in its decile). Works for the full 400 and any subset.
    m["w"] = 1.0 / m.groupby("decile").id.transform("count")
    kappa = cohen_kappa_score(m.gold, m.code)
    agree = (m.gold == m.code).mean()
    L = ["# Validation results: hand-coding", "",
         f"{len(m)} speeches coded by both coders. Gold standard: Juliana. Second coder: Claude (blind).", "",
         f"- Norm-breaking share: Juliana {m.gold.mean():.1%}, Claude {m.code.mean():.1%} (unweighted).",
         f"- Agreement {agree:.1%}; Cohen's kappa {kappa:.2f}.",
         f"- Both say norm-breaking: {((m.gold == 1) & (m.code == 1)).sum()}; only Juliana: "
         f"{((m.gold == 1) & (m.code == 0)).sum()}; only Claude: {((m.gold == 0) & (m.code == 1)).sum()}.", "",
         "## AUC (design-weighted, 95% bootstrap interval)", "", "| Score | vs Juliana | vs Claude |", "|---|---|---|"]
    for s, lab in [("score_adj", "Role-adjusted (headline)"), ("score", "Raw"), ("score_rel", "Debate-relative")]:
        a = roc_auc_score(m.gold, m[s], sample_weight=m.w); ci = boot(m.gold.values, m[s].values, m.w.values)
        b = roc_auc_score(m.code, m[s], sample_weight=m.w)
        L.append(f"| {lab} | {a:.2f} ({ci[0]:.2f} to {ci[1]:.2f}) | {b:.2f} |")
    L += ["", "## Share coded norm-breaking by decile of the adjusted score (Juliana)", "",
          "| Decile | Speeches | Norm-breaking |", "|---|---|---|"]
    for d, x in m.groupby("decile"):
        L.append(f"| {d} | {len(x)} | {x.gold.mean():.0%} |")
    dis = m[m.gold != m.code][["id", "gold", "code", "element"]]
    dis.to_csv(os.path.join(vdir, "coder_disagreements.csv"), index=False)
    open(os.path.join(vdir, "validation_results.md"), "w").write("\n".join(L))
    print("\n".join(L))

if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:])
