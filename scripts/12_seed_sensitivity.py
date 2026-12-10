"""Step 4c: seed sensitivity.

Usage: python -I 12_seed_sensitivity.py <seeds.json> <w2v_dir> <vec_dir> <scores_dir> <out_dir>
Rebuilds the axis (a) leaving out one seed at a time and (b) from a second, independently chosen
seed list, then recomputes role-adjusted MP scores and correlates them with the main scores.
"""
import sys, os, glob, json
import numpy as np, pandas as pd
from gensim.models import KeyedVectors

ALT = {"conventional": ["appreciate", "kind_words", "pay_tribute", "sincerely", "collaborative", "respectful",
                        "helpful", "cordial", "gracious", "fair_minded"],
       "norm_breaking": ["deceit", "deceived", "dishonesty", "hypocritical", "shameless", "arrogance",
                         "spineless", "sleaze", "disgraceful", "mislead"]}

def main(seeds, wdir, vdir, sdir, out):
    S = json.load(open(seeds))
    runs = sorted(os.path.basename(f).replace(".kv", "") for f in glob.glob(os.path.join(wdir, "w2v_seed*.kv")))
    kvs = {r: KeyedVectors.load(os.path.join(wdir, r + ".kv")) for r in runs}
    X = {}
    for r in runs:
        A = np.load(os.path.join(vdir, f"{r}_speechvec.npy")).astype(np.float32)
        n = np.linalg.norm(A, axis=1); n[n == 0] = 1
        X[r] = A / n[:, None]
    idx = pd.read_parquet(os.path.join(vdir, "speech_index.parquet"))
    sc = pd.read_parquet(os.path.join(sdir, "speech_scores.parquet"), columns=["speech_id", "person_id", "n_words", "role_group", "score_adj"])
    pos = pd.Series(np.arange(len(idx)), index=idx.speech_id)[sc.speech_id].values

    def mp_scores(conv, norm):
        raw = []
        for r in runs:
            kv = kvs[r]; u = lambda w: kv[w] / np.linalg.norm(kv[w])
            a = np.mean([u(w) for w in norm if w in kv], 0) - np.mean([u(w) for w in conv if w in kv], 0)
            raw.append(X[r][pos] @ (a / np.linalg.norm(a)))
        z = np.mean(raw, 0); z = (z - z.mean()) / z.std()
        d = sc[["person_id", "n_words", "role_group"]].assign(s=z)
        d["s"] = d.s - d.groupby("role_group").s.transform("mean")
        d["w"] = d.s * d.n_words
        g = d.groupby("person_id")
        return g.w.sum() / g.n_words.sum(), g.size()

    base, n = mp_scores(S["conventional"], S["norm_breaking"])
    keep = n[n >= 30].index
    rows = []
    for pole in ["conventional", "norm_breaking"]:
        for w in S[pole]:
            c = [x for x in S["conventional"] if not (pole == "conventional" and x == w)]
            k = [x for x in S["norm_breaking"] if not (pole == "norm_breaking" and x == w)]
            v, _ = mp_scores(c, k)
            rows.append(dict(variant=f"drop {w}", pole=pole, r=base[keep].corr(v[keep]),
                             rank_r=base[keep].rank().corr(v[keep].rank())))
    missing = [w for w in ALT["conventional"] + ALT["norm_breaking"] if w not in kvs[runs[0]]]
    v, _ = mp_scores(ALT["conventional"], ALT["norm_breaking"])
    rows.append(dict(variant="second seed list", pole="both", r=base[keep].corr(v[keep]),
                     rank_r=base[keep].rank().corr(v[keep].rank())))
    res = pd.DataFrame(rows).round(3)
    res.to_csv(os.path.join(out, "seed_sensitivity.csv"), index=False)
    print(res.to_string(index=False))
    print("second list words missing from vocabulary:", missing)
    top = set(base[keep].nlargest(50).index); top2 = set(v[keep].nlargest(50).index)
    print("overlap of top-50 MPs, main vs second list:", len(top & top2))

if __name__ == "__main__":
    main(*sys.argv[1:6])
