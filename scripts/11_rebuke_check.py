"""Step 4b: do speeches the Chair rebuked score near the top?

Usage: python -I 11_rebuke_check.py <step1_dir> <scores_dir> <out_dir>
A rebuke = a Speaker or Deputy Speaker intervention that opens with "Order" and asks a Member
to withdraw, to moderate their language, or not to accuse/impute. The rebuked speech is the
nearest preceding speech by an MP on the same day. Reports its score percentiles.
"""
import sys, os, re
import pandas as pd

PAT = re.compile(r"withdraw|unparliamentary|temperate|moderate (?:his|her|their|your|our) language|"
                 r"language|accus|imput|not (?:use|say) that|misled|mislead|lie\b|liar|dishonest", re.I)

def main(step1, sdir, out):
    r = pd.read_parquet(os.path.join(step1, "speeches_raw.parquet"))
    m = pd.read_parquet(os.path.join(step1, "mps.parquet"))
    chairs = set(m[m.chair].person_id)
    r = r.sort_values(["date", "order"]).reset_index(drop=True)
    is_rebuke = r.person_id.isin(chairs) & r.text.str.match(r"\s*Order") & r.text.str.contains(PAT) & (r.n_words < 150) \
        & ~r.text.str.contains(r"withdrawn|Sign Language|withdraw (?:his|her|the|their) amendment|withdraw the motion", case=False)
    s = pd.read_parquet(os.path.join(sdir, "speech_scores.parquet"))
    for c in ["score", "score_adj", "score_rel"]:
        s[c + "_pct"] = s[c].rank(pct=True) * 100
    s = s.set_index("speech_id")
    rows = []
    for i in r.index[is_rebuke]:
        j = i - 1
        while j >= 0 and r.at[j, "date"] == r.at[i, "date"] and r.at[j, "person_id"] in chairs:
            j -= 1
        if j < 0 or r.at[j, "date"] != r.at[i, "date"]:
            continue
        sid = r.at[j, "speech_id"]
        rows.append(dict(rebuke_id=r.at[i, "speech_id"], date=r.at[i, "date"], rebuke=r.at[i, "text"][:300],
                         speech_id=sid, scored=sid in s.index,
                         **({k: s.at[sid, k] for k in ["score_pct", "score_adj_pct", "score_rel_pct", "n_words"]} if sid in s.index else {})))
    d = pd.DataFrame(rows).drop_duplicates("speech_id")
    d.to_csv(os.path.join(out, "rebuke_check.csv"), index=False)
    sc = d[d.scored]
    print(f"{len(d)} rebukes found, {len(sc)} rebuked speeches scored (others are under 20 words)")
    for c in ["score_pct", "score_adj_pct", "score_rel_pct"]:
        print(f"{c}: median percentile {sc[c].median():.0f}, share in top quarter {(sc[c] > 75).mean():.0%}, top tenth {(sc[c] > 90).mean():.0%}")

if __name__ == "__main__":
    main(*sys.argv[1:4])
