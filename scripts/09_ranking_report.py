"""Step 3d: MP ranking report for the sense check.

Usage: python -I 09_ranking_report.py <scores_dir> <speeches.parquet> <out_md>
"""
import sys
import pandas as pd

def main(sdir, sp_path, out):
    m = pd.read_parquet(f"{sdir}/mp_scores.parquet")
    m = m[m.n_speeches >= 30]
    s = pd.read_parquet(f"{sdir}/speech_scores.parquet")
    txt = pd.read_parquet(sp_path, columns=["speech_id", "text"]).set_index("speech_id").text
    L = ["# MP ranking check (step 3)", "",
         f"{len(m)} MPs with 30+ scored speeches. Scores are z-scores (mean 0, SD 1 across MPs).", "",
         "- **Adjusted** = norm-breaking score after removing the average for the speaker's role on the day "
         "(minister, shadow, government backbench, opposition backbench). This is the proposed headline.",
         "- **Raw** = score before that adjustment. Ministers score far lower than opposition MPs on the raw score.",
         "- **ALC** = how far the MP's use of Speaker, Parliament, judges, civil service and Electoral Commission "
         "(pooled) points towards the norm-breaking end, z-scored. Blank when the MP used them fewer than 10 times.", ""]
    rg = s.groupby("role_group").score.mean().round(2)
    L += ["Average raw speech score by role: " + ", ".join(f"{k.replace('_', ' ')} {v:+.2f}" for k, v in rg.items()), ""]
    cols = {"name": "MP", "n_speeches": "Speeches", "norm_score_adj_z": "Adjusted", "norm_score_z": "Raw",
            "alc_pooled": "ALC"}
    def table(x):
        x = x[list(cols)].rename(columns=cols).round(2)
        out = ["| " + " | ".join(x.columns) + " |", "|" + "---|" * len(x.columns)]
        for r in x.itertuples(index=False):
            out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
        return out
    for p, nm in [("Con", "Conservative"), ("Lab", "Labour"), ("SNP", "SNP"), ("LD", "Liberal Democrat")]:
        x = m[m.party_first == p].sort_values("norm_score_adj", ascending=False)
        k = 15 if len(x) > 40 else 5
        L += [f"## {nm} ({len(x)} MPs)", "", f"**Highest {k}**", ""] + table(x.head(k)) + \
             ["", f"**Lowest {min(k, 8)}**", ""] + table(x.tail(min(k, 8))) + [""]
    L += ["## Party averages (adjusted)", ""]
    pa = m.groupby("party_first").agg(MPs=("name", "size"), adjusted=("norm_score_adj_z", "mean"),
                                       raw=("norm_score_z", "mean")).round(2).sort_values("adjusted")
    L += ["| Party | MPs | Adjusted | Raw |", "|---|---|---|---|"] + \
         [f"| {i} | {r.MPs} | {r.adjusted} | {r.raw} |" for i, r in pa.iterrows()] + [""]
    L += ["## Over time (mean adjusted speech score by half-year)", ""]
    L += ["| Half-year | Score |", "|---|---|"] + \
         [f"| {k} | {v:+.3f} |" for k, v in s.groupby("half_year").score_adj.mean().items()] + [""]
    top = s.sort_values("score", ascending=False).head(8)
    L += ["## Eight highest-scoring speeches (first 400 characters)", ""]
    nm = m.set_index("person_id").name
    for r in top.itertuples():
        L += [f"**{nm.get(r.person_id, r.person_id)}**, {r.date}, {r.major_heading} (score {r.score:.2f})", "",
              "> " + txt[r.speech_id][:400].replace("\n", " ") + "…", ""]
    open(out, "w").write("\n".join(L))

if __name__ == "__main__":
    main(*sys.argv[1:4])
