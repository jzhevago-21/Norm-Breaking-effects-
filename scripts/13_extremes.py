"""Step 4d: the 20 highest and 20 lowest scoring speeches (role-adjusted), for reading.

Usage: python -I 13_extremes.py <scores_dir> <speeches.parquet> <step1_dir> <out_md>
Only speeches of 40+ words, so the list is not just one-line interjections.
"""
import sys, os
import pandas as pd

def main(sdir, sp_path, step1, out):
    s = pd.read_parquet(os.path.join(sdir, "speech_scores.parquet"))
    s = s[s.n_words >= 40]
    txt = pd.read_parquet(sp_path, columns=["speech_id", "text"]).set_index("speech_id").text
    nm = pd.read_parquet(os.path.join(step1, "mps.parquet")).set_index("person_id").name
    L = ["# Extremes: 20 highest and 20 lowest role-adjusted speeches (40+ words)", ""]
    for title, d in [("Highest", s.nlargest(20, "score_adj")), ("Lowest", s.nsmallest(20, "score_adj"))]:
        L += [f"## {title}", ""]
        for r in d.itertuples():
            L += [f"**{nm.get(r.person_id)}** ({r.party_at}, {r.role}), {r.date}, *{r.major_heading}*, "
                  f"adjusted {r.score_adj:.2f}", "", "> " + txt[r.speech_id][:600].replace("\n", " ") +
                  ("…" if len(txt[r.speech_id]) > 600 else ""), ""]
    open(out, "w").write("\n".join(L))
    top = s.nlargest(200, "score_adj")
    print("top-200 by role:", top.role.value_counts().to_dict(), "| party:", top.party_at.value_counts().head(5).to_dict())
    print("top-200 debate headings:", top.major_heading.value_counts().head(8).to_dict())

if __name__ == "__main__":
    main(*sys.argv[1:5])
