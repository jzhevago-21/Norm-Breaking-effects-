"""Step 3c: build the norm-breaking axis and score speeches, MPs and institution use.

Usage: python -I 08_scores.py <seeds.json> <step1_dir> <speeches.parquet> <w2v_dir> <vec_dir> <alc_dir> <out_dir>
Axis (Kozlowski, Taddy & Evans 2019): mean unit vector of the norm-breaking seeds minus that of
the conventional seeds, built separately in each of the five runs.
Speech score: cosine of the SIF speech vector with the axis, averaged over runs, then
standardised over all scored speeches. Speeches under 20 words or with < 10 in-vocabulary
tokens are not scored. Debate-relative score: speech score minus the mean of its debate
(same day, same major heading). MP score: mean speech score weighted by speech length.
ALC score: cosine of each MP's institution embedding with the axis, averaged over runs,
standardised within institution, for MP x institution cells with 10+ uses.
"""
import sys, os, glob, json
import numpy as np, pandas as pd
from gensim.models import KeyedVectors

MIN_TOK = 10
MIN_USES = 10

def axis(kv, conv, norm):
    u = lambda w: kv[w] / np.linalg.norm(kv[w])
    a = np.mean([u(w) for w in norm if w in kv], 0) - np.mean([u(w) for w in conv if w in kv], 0)
    return a / np.linalg.norm(a)

def wmean(g, col, w="n_words"):
    return np.average(g[col], weights=g[w])

def main(seeds, step1, sp_path, wdir, vdir, adir, out):
    os.makedirs(out, exist_ok=True)
    S = json.load(open(seeds)); conv, norm = S["conventional"], S["norm_breaking"]
    runs = sorted(os.path.basename(f).replace(".kv", "") for f in glob.glob(os.path.join(wdir, "w2v_seed*.kv")))
    axes = {r: axis(KeyedVectors.load(os.path.join(wdir, r + ".kv")), conv, norm) for r in runs}
    missing = [w for w in conv + norm if w not in KeyedVectors.load(os.path.join(wdir, runs[0] + ".kv"))]
    if missing:
        print("seeds not in vocabulary (ignored):", missing)

    d = pd.read_parquet(sp_path, columns=["speech_id", "date", "person_id", "major_heading", "minor_heading",
                                          "n_words", "short", "oral_q"])
    ntok = np.load(os.path.join(vdir, "n_in_vocab.npy"))
    raw = []
    for r in runs:
        X = np.load(os.path.join(vdir, f"{r}_speechvec.npy")).astype(np.float32)
        nrm = np.linalg.norm(X, axis=1); nrm[nrm == 0] = 1
        raw.append((X @ axes[r]) / nrm)
    raw = np.array(raw)
    d["score_raw"] = raw.mean(0)
    d["score_run_sd"] = raw.std(0)
    d["scored"] = ~d.short & (ntok >= MIN_TOK)
    s = d[d.scored].copy()
    mu, sd = s.score_raw.mean(), s.score_raw.std()
    s["score"] = (s.score_raw - mu) / sd
    # role at the date of each speech: minister / shadow (opposition frontbench) / backbench,
    # and whether the speaker's party is in government. Ministers thank and reassure; opposition
    # attacks, so raw scores partly measure role. score_adj removes the role-group mean.
    roles = pd.read_parquet(os.path.join(step1, "roles.parquet"))
    fb = roles[roles.frontbench]
    spells = pd.read_parquet(os.path.join(step1, "mp_spells.parquet"))
    s["role"] = "backbench"
    for kind, lab in [("opposition", "shadow"), ("government", "minister")]:
        r = fb[fb.kind == kind][["person_id", "start", "end"]]
        m = s[["speech_id", "person_id", "date"]].merge(r, on="person_id")
        ids = m[(m.date >= m.start) & (m.date <= m.end)].speech_id.unique()
        s.loc[s.speech_id.isin(ids), "role"] = lab
    m = s[["speech_id", "person_id", "date"]].merge(spells[["person_id", "start", "end", "party"]], on="person_id")
    party_at = m[(m.date >= m.start) & (m.date <= m.end)].drop_duplicates("speech_id").set_index("speech_id").party
    s["party_at"] = s.speech_id.map(party_at).fillna("Ind")
    s["gov_party"] = s.party_at == "Con"
    s["role_group"] = s.role + np.where(s.gov_party, "_gov", "_opp")
    s["score_adj"] = s.score - s.groupby("role_group").score.transform("mean")
    print(s.groupby("role_group").score.agg(["mean", "size"]).round(3).to_string())
    s["debate"] = s.date + " | " + s.major_heading
    s["score_rel"] = s.score - s.groupby("debate").score.transform("mean")
    s["n_in_debate"] = s.groupby("debate").score.transform("size")
    s["year"] = s.date.str[:4]
    s["half_year"] = s.date.str[:4] + np.where(s.date.str[5:7] <= "06", "H1", "H2")
    s.to_parquet(os.path.join(out, "speech_scores.parquet"), index=False)
    # agreement between runs at speech level
    rc = np.corrcoef(raw[:, d.scored.values])
    print(f"speech scores, run-to-run r: {rc[np.triu_indices(len(runs), 1)].min():.3f} to {rc[np.triu_indices(len(runs), 1)].max():.3f}")

    mps = pd.read_parquet(os.path.join(step1, "mps.parquet"))
    g = s.groupby("person_id")
    mp = pd.DataFrame({"n_speeches": g.size(), "n_words": g.n_words.sum(),
                       "norm_score": g.apply(wmean, "score"), "norm_score_rel": g.apply(wmean, "score_rel"),
                       "norm_score_adj": g.apply(wmean, "score_adj"),
                       "norm_score_backbench": s[s.role == "backbench"].groupby("person_id").apply(wmean, "score"),
                       "n_backbench_speeches": s[s.role == "backbench"].groupby("person_id").size(),
                       "norm_score_unweighted": g.score.mean(),
                       "share_top5pct": g.score.apply(lambda x: (x > s.score.quantile(.95)).mean())}).reset_index()
    # first vs second half of the Parliament (for within-MP change)
    early = s[s.date < "2022-03-01"].groupby("person_id").apply(wmean, "score_adj").rename("norm_score_early")
    late = s[s.date >= "2022-03-01"].groupby("person_id").apply(wmean, "score_adj").rename("norm_score_late")
    mp = mp.merge(early, on="person_id", how="left").merge(late, on="person_id", how="left")
    mp["norm_change"] = mp.norm_score_late - mp.norm_score_early
    mpy = s.groupby(["person_id", "year"]).apply(lambda x: pd.Series({"score": wmean(x, "score"), "score_adj": wmean(x, "score_adj"), "n": len(x)})).reset_index()
    mpy.to_parquet(os.path.join(out, "mp_year_scores.parquet"), index=False)

    # ALC institution scores
    meta = pd.read_parquet(os.path.join(adir, "alc_index.parquet"))
    al = []
    for r in runs:
        X = np.load(os.path.join(adir, f"alc_{r}.npy"))
        al.append((X @ axes[r]) / np.linalg.norm(X, axis=1))
    meta["alc_raw"] = np.mean(al, 0)
    # pooled institutions: ALC is linear in the mean context, so the pooled embedding is the
    # use-weighted mean of the per-institution embeddings
    CORE = ["speaker", "parliament", "judges", "civil_service", "electoral_commission"]
    al_p = []
    pm = meta[(meta.year == "all") & meta.institution.isin(CORE)]
    for r in runs:
        X = np.load(os.path.join(adir, f"alc_{r}.npy"))[pm.index]
        P = pd.DataFrame(X * pm.n_uses.values[:, None]).groupby(pm.person_id.values).sum()
        P = P.values / pm.groupby("person_id").n_uses.sum().reindex(P.index).values[:, None]
        al_p.append((P @ axes[r]) / np.linalg.norm(P, axis=1))
    pooled = pd.DataFrame({"person_id": sorted(pm.person_id.unique()), "institution": "pooled", "year": "all",
                           "n_uses": pm.groupby("person_id").n_uses.sum().sort_index().values,
                           "alc_raw": np.mean(al_p, 0), "alc_run_sd": np.std(al_p, 0)})
    meta = pd.concat([meta.assign(alc_run_sd=np.std(al, 0)), pooled], ignore_index=True)
    a = meta[(meta.year == "all") & (meta.n_uses >= MIN_USES)].copy()
    a["alc_z"] = a.groupby("institution").alc_raw.transform(lambda x: (x - x.mean()) / x.std())
    meta.to_parquet(os.path.join(out, "alc_scores_long.parquet"), index=False)
    wide = a.pivot(index="person_id", columns="institution", values="alc_z").add_prefix("alc_")
    nus = a.pivot(index="person_id", columns="institution", values="n_uses").add_prefix("uses_")
    core = [c for c in ["alc_speaker", "alc_parliament", "alc_judges", "alc_civil_service", "alc_electoral_commission"] if c in wide]
    wide["alc_institutions_mean"] = wide[core].mean(1)
    wide["alc_n_institutions"] = wide[core].notna().sum(1)
    mp = mp.merge(wide.reset_index(), on="person_id", how="left").merge(nus.reset_index(), on="person_id", how="left")

    mp = mps.merge(mp, on="person_id", how="right")
    for c in ["norm_score", "norm_score_adj", "norm_score_rel"]:
        mp[c + "_z"] = (mp[c] - mp[c].mean()) / mp[c].std()
    mp.to_parquet(os.path.join(out, "mp_scores.parquet"), index=False)
    mp.drop(columns=[c for c in mp.columns if c.startswith("uses_")]).to_csv(os.path.join(out, "mp_scores.csv"), index=False)
    print(f"{len(s):,} speeches scored; {len(mp)} MPs; ALC cells with {MIN_USES}+ uses:",
          a.institution.value_counts().to_dict())
    print("corr(norm_score, alc_institutions_mean) =", round(mp.norm_score.corr(mp.alc_institutions_mean), 3))
    print("corr(norm_score, norm_score_rel) =", round(mp.norm_score.corr(mp.norm_score_rel), 3))

if __name__ == "__main__":
    main(*sys.argv[1:8])
