"""Step 5: electoral test.

Usage: python -I 15_electoral_models.py <step1_dir> <scores_dir> <election_results_dir> <out_dir>
H1  delta_share ~ NormScore(z) + party FE + region FE + notional 2019 majority + Leave + 2019 Brexit Party share
    + frontbench share + government share + log words spoken.   (OLS, HC1 robust SEs)
    Sample: MPs elected in 2019 who stood again in 2024 for the same party, not chairs, GB seats
    (no Leave estimate in NI), 30+ scored speeches. NormScore standardised within the sample.
H2  adds NormScore x Leave (centred) and, separately, NormScore x 2019 Brexit Party share.
Standing down: logit of stood_down on NormScore + party FE + 2019 majority (old seat) + frontbench/government share
    + log words, among MPs elected 2019 still in the House at dissolution.
Robustness: raw score + role controls, debate-relative score, ALC institutions score, Conservatives only,
    Labour only, backbench-only score, 100+ speeches, within-MP change (late minus early), no seat controls.
The 2024 Reform vote is deliberately NOT a control (it may be a channel of the effect).
"""
import sys, os
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

def z(x):
    return (x - x.mean()) / x.std()

def main(step1, sdir, edir, out):
    os.makedirs(out, exist_ok=True)
    e = pd.read_parquet(os.path.join(step1, "electoral.parquet"))
    m = pd.read_parquet(os.path.join(sdir, "mp_scores.parquet"))
    cols = ["person_id", "n_speeches", "n_words", "norm_score", "norm_score_adj", "norm_score_rel",
            "norm_score_backbench", "n_backbench_speeches", "norm_change", "alc_pooled", "uses_pooled"]
    d = e.merge(m[cols], on="person_id", how="left")
    a = pd.read_csv(os.path.join(edir, "ge2019_actual_results_candidacies.csv"))
    w = a[a["Candidate result position"] == 1].copy()
    w["maj19_actual"] = w["Majority"] / w["Election valid vote count"] * 100
    w["mnis_id"] = w["Candidate MNIS ID"].astype("Int64").astype(str)
    d = d.merge(w[["mnis_id", "maj19_actual"]], on="mnis_id", how="left")
    d["log_words"] = np.log(d.n_words)
    d["party"] = d.party_first

    s = d[d.in_h1_sample & d.leave.notna() & (d.n_speeches >= 30)].copy()
    s = s[s.party.isin(s.party.value_counts()[lambda x: x >= 2].index)]
    for c in ["norm_score_adj", "norm_score", "norm_score_rel", "alc_pooled", "norm_score_backbench", "norm_change"]:
        s[c + "_z"] = z(s[c])
    s["leave_c"] = s.leave - s.leave.mean()
    s["brexit_c"] = s.n19_Brexit - s.n19_Brexit.mean()
    ctrl = "C(party) + C(region) + n19_majority + leave + n19_Brexit + frontbench_share + government_share + log_words"
    fits = {}
    def fit(name, f, data):
        r = smf.ols(f, data=data).fit(cov_type="HC1")
        fits[name] = r
        return r
    fit("H1 headline", f"delta_share ~ norm_score_adj_z + {ctrl}", s)
    fit("H1 no seat controls", "delta_share ~ norm_score_adj_z + C(party) + C(region)", s)
    fit("H2 x Leave", f"delta_share ~ norm_score_adj_z * leave_c + {ctrl}", s)
    fit("H2 x Brexit Party 2019", f"delta_share ~ norm_score_adj_z * brexit_c + {ctrl}", s)
    fit("R raw score", f"delta_share ~ norm_score_z + {ctrl}", s)
    fit("R debate-relative", f"delta_share ~ norm_score_rel_z + {ctrl}", s)
    sa = s[s.alc_pooled.notna()]
    fit("R ALC institutions", f"delta_share ~ alc_pooled_z + {ctrl}", sa)
    fit("R both measures", f"delta_share ~ norm_score_adj_z + alc_pooled_z + {ctrl}", sa)
    c_ctrl = ctrl.replace("C(party) + ", "")
    fit("R Conservatives only", f"delta_share ~ norm_score_adj_z + {c_ctrl}", s[s.party == "Con"])
    fit("R Labour only", f"delta_share ~ norm_score_adj_z + {c_ctrl}", s[s.party == "Lab"])
    sb = s[s.n_backbench_speeches >= 30]
    fit("R backbench-only score", f"delta_share ~ norm_score_backbench_z + {ctrl}", sb)
    fit("R 100+ speeches", f"delta_share ~ norm_score_adj_z + {ctrl}", s[s.n_speeches >= 100])
    fit("R within-MP change", f"delta_share ~ norm_change_z + norm_score_adj_z + {ctrl}", s[s.norm_change.notna()])
    fit("R Con x Leave", f"delta_share ~ norm_score_adj_z * leave_c + {c_ctrl}", s[s.party == "Con"])

    # standing down
    sd = d[d.elected_2019 & ~d.chair & (d.end_reason == "dissolution") & (d.n_speeches >= 30)].copy()
    sd = sd[sd.party.isin(["Con", "Lab", "SNP", "LD"])]
    sd["norm_score_adj_z"] = z(sd.norm_score_adj)
    sd["stood_down_i"] = sd.stood_down.astype(int)
    logit = smf.logit("stood_down_i ~ norm_score_adj_z + C(party) + maj19_actual + frontbench_share + government_share + log_words",
                      data=sd).fit(disp=0, cov_type="HC1", method="bfgs", maxiter=2000)
    logit_con = smf.logit("stood_down_i ~ norm_score_adj_z + maj19_actual + frontbench_share + government_share + log_words",
                          data=sd[sd.party == "Con"]).fit(disp=0, cov_type="HC1", method="bfgs", maxiter=2000)

    rows = []
    for name, r in fits.items():
        for term in [t for t in r.params.index if "norm" in t or "alc" in t]:
            rows.append(dict(model=name, term=term, coef=r.params[term], se=r.bse[term], p=r.pvalues[term], n=int(r.nobs),
                             r2=r.rsquared))
    for name, r in [("Stood down (logit)", logit), ("Stood down, Con only (logit)", logit_con)]:
        rows.append(dict(model=name, term="norm_score_adj_z", coef=r.params["norm_score_adj_z"], se=r.bse["norm_score_adj_z"],
                         p=r.pvalues["norm_score_adj_z"], n=int(r.nobs), r2=r.prsquared))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "model_results.csv"), index=False)
    with open(os.path.join(out, "model_summaries.txt"), "w") as f:
        for name, r in list(fits.items()) + [("Stood down (logit)", logit), ("Stood down, Con only", logit_con)]:
            f.write(f"===== {name} =====\n{r.summary()}\n\n")
    s.to_parquet(os.path.join(out, "h1_sample.parquet"), index=False)
    sd.to_parquet(os.path.join(out, "standdown_sample.parquet"), index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print("H1 sample by party:", s.party.value_counts().to_dict(), "| stand-down sample:", len(sd), "stood down:", sd.stood_down_i.sum())
    print("SD of delta_share within party:", s.groupby("party").delta_share.std().round(1).to_dict())

if __name__ == "__main__":
    main(*sys.argv[1:5])
