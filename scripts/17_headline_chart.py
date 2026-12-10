"""Step 5: headline chart, the norm-breaking coefficient across specifications.

Usage: python -I 17_headline_chart.py <results_dir>
"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = [("H1 headline", "norm_score_adj_z", "Headline: role-adjusted score"),
        ("H1 no seat controls", "norm_score_adj_z", "No seat controls"),
        ("R raw score", "norm_score_z", "Raw score"),
        ("R debate-relative", "norm_score_rel_z", "Debate-relative score"),
        ("R backbench-only score", "norm_score_backbench_z", "Backbench speeches only"),
        ("R ALC institutions", "alc_pooled_z", "Institution-use (ALC) score"),
        ("R Conservatives only", "norm_score_adj_z", "Conservatives only"),
        ("R Labour only", "norm_score_adj_z", "Labour only"),
        ("R within-MP change", "norm_change_z", "Rise in score over Parliament")]

def main(rdir):
    r = pd.read_csv(os.path.join(rdir, "model_results.csv"))
    d = pd.DataFrame([dict(label=lab, n=int(x.n), coef=x.coef, lo=x.coef - 1.96 * x.se, hi=x.coef + 1.96 * x.se)
                      for m, t, lab in ROWS for x in r[(r.model == m) & (r.term == t)].itertuples()])
    ink, ink2, blue, grid = "#191919", "#666666", "#257de0", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    y = list(range(len(d)))[::-1]
    ax.axvline(0, color=ink2, lw=1)
    for yi, row in zip(y, d.itertuples()):
        ax.plot([row.lo, row.hi], [yi, yi], color=blue, lw=2, solid_capstyle="round")
        ax.plot(row.coef, yi, "o", ms=6.5, color=blue, mec="white", mew=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{l}  (n={n})" for l, n in zip(d.label, d.n)], fontsize=8, color=ink)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlabel("Change in 2024 vote share (percentage points) per 1 SD higher score", fontsize=8, color=ink)
    ax.tick_params(axis="x", labelsize=8, colors=ink2); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=grid, lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    fig.suptitle("Norm-breaking score and 2024 vote-share change, within party", x=0.02, ha="left", fontsize=10.5,
                 color=ink, fontweight="bold")
    fig.text(0.02, 0.9, "Point estimate and 95% interval. Unless noted: OLS with party and region fixed effects, seat and role controls, robust SEs.",
             fontsize=7, color=ink2, ha="left")
    fig.text(0.02, 0.015, "Provisional: hand-coding validation pending. Sample: 2019 MPs re-standing for the same party, GB seats.",
             fontsize=6.5, color=ink2, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(os.path.join(rdir, "headline_chart.png"), facecolor="white")
    d.round(3).to_csv(os.path.join(rdir, "headline_chart_data.csv"), index=False)

if __name__ == "__main__":
    main(sys.argv[1])
