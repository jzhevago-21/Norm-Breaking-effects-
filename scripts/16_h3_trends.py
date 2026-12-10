"""Step 5 (H3): did norm-breaking rise over the Parliament, and is it clustered among MPs?

Usage: python -I 16_h3_trends.py <scores_dir> <out_dir>
- Trend: mean role-adjusted speech score by half-year, overall and by party (Con, Lab, SNP), with a
  linear trend (speech-level OLS on years since Dec 2019, MP-clustered SEs), excluding the first
  half-year (Queen's Speech and Brexit debates) as a check.
- Clustering: share of top-5% speeches made by the 10% of MPs who make most of them, compared with
  a permutation baseline that shuffles speeches across MPs within role group; and the share of
  speech-score variance that lies between MPs (ICC from a random-intercept model).
"""
import sys, os
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

def main(sdir, out):
    os.makedirs(out, exist_ok=True)
    s = pd.read_parquet(os.path.join(sdir, "speech_scores.parquet"))
    s["t"] = (pd.to_datetime(s.date) - pd.Timestamp("2019-12-17")).dt.days / 365.25
    s["party3"] = s.party_at.where(s.party_at.isin(["Con", "Lab", "SNP"]), "Other")
    hy = s.groupby("half_year").score_adj.agg(["mean", "size"]).round(3)
    hyp = s.pivot_table(index="half_year", columns="party3", values="score_adj", aggfunc="mean").round(3)
    tr = smf.ols("score_adj ~ t", data=s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.person_id)[0]})
    s2 = s[s.date >= "2020-01-01"]
    tr2 = smf.ols("score_adj ~ t", data=s2).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s2.person_id)[0]})
    rawtr = smf.ols("score ~ t", data=s2).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s2.person_id)[0]})

    thr = s.score_adj.quantile(0.95)
    s["top"] = s.score_adj > thr
    def top10_share(d):
        c = d.groupby("person_id").top.sum().sort_values(ascending=False)
        k = max(1, int(round(len(c) * 0.10)))
        return c.head(k).sum() / c.sum()
    obs = top10_share(s)
    rng = np.random.default_rng(0); perm = []
    for _ in range(200):
        p = s[["person_id", "role_group", "top"]].copy()
        p["top"] = p.groupby("role_group").top.transform(lambda x: rng.permutation(x.values))
        perm.append(top10_share(p))
    mixed = smf.mixedlm("score_adj ~ 1", s.sample(60000, random_state=0), groups="person_id").fit()
    icc = mixed.cov_re.iloc[0, 0] / (mixed.cov_re.iloc[0, 0] + mixed.scale)

    L = ["# H3: trend and clustering", "",
         f"- Linear trend in role-adjusted speech score: {tr.params['t']:+.3f} SD per year (SE {tr.bse['t']:.3f}). "
         f"From Jan 2020: {tr2.params['t']:+.3f} (SE {tr2.bse['t']:.3f}). Raw score from Jan 2020: {rawtr.params['t']:+.3f} (SE {rawtr.bse['t']:.3f}).",
         f"- Clustering: the 10% of MPs with the most top-5% speeches made {obs:.0%} of them. "
         f"If speeches were shuffled across MPs in the same role, that figure would be {np.mean(perm):.0%} "
         f"(range {np.min(perm):.0%} to {np.max(perm):.0%}).",
         f"- Share of speech-score variance between MPs (ICC): {icc:.2f}.", "",
         "## Mean role-adjusted score by half-year", "", "| Half-year | All | Con | Lab | SNP | Speeches |", "|---|---|---|---|---|---|"]
    for h in hy.index:
        L.append(f"| {h} | {hy.at[h, 'mean']:+.3f} | {hyp.at[h, 'Con']:+.3f} | {hyp.at[h, 'Lab']:+.3f} | {hyp.at[h, 'SNP']:+.3f} | {hy.at[h, 'size']:,} |")
    open(os.path.join(out, "h3_results.md"), "w").write("\n".join(L))
    hyp.join(hy).to_csv(os.path.join(out, "h3_halfyear.csv"))
    print("\n".join(L))

if __name__ == "__main__":
    main(*sys.argv[1:3])
