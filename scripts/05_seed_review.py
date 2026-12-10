"""Step 2c: seed-word review across the five word2vec runs.

Usage: python -I 05_seed_review.py <w2v_dir> <corpus_sentences.txt> <out_dir>
Writes seed_review.md (and CSVs): per-seed frequency and consensus top-10 neighbours,
neighbour stability across runs, run-to-run agreement, words nearest each pole of the
draft axis, and candidate extra seeds.
"""
import sys, os, glob, itertools, collections
import numpy as np, pandas as pd
from gensim.models import KeyedVectors

CONV = ["honourable", "respectfully", "grateful", "commend", "constructive", "courtesy"]
NORM = ["liar", "disgrace", "betrayal", "rigged", "stitch_up", "cowardly", "establishment"]
# alternatives screened the same way, for swapping in
CAND_NORM = ["dishonest", "dishonesty", "hypocrite", "hypocrisy", "deliberately_misled", "misled", "lying", "lies",
             "lied", "shameless", "shameful", "disgraceful", "contempt", "corrupt", "corruption", "cronyism",
             "so_called", "kangaroo_court", "sham", "cover_up", "betrayed", "arrogance", "rule_breaking", "peddling"]
CAND_CONV = ["courteous", "courteously", "appreciate", "utmost_respect", "sincerely", "collegiate", "thoughtful",
             "kind_words", "constructively", "pay_tribute", "graciously", "cordial"]

def unit(m):
    return m / np.linalg.norm(m, axis=1, keepdims=True)

def main(wdir, sents, out):
    os.makedirs(out, exist_ok=True)
    kvs = [KeyedVectors.load(f) for f in sorted(glob.glob(os.path.join(wdir, "w2v_seed*.kv")))]
    vocab = [w for w in kvs[0].index_to_key if all(w in k.key_to_index for k in kvs)]
    freq = collections.Counter()
    with open(sents) as f:
        for line in f:
            freq.update(line.split())
    mats = [unit(k[vocab]) for k in kvs]
    idx = {w: i for i, w in enumerate(vocab)}
    common = [w for w in vocab[:20000] if freq[w] >= 50]

    def consensus_nn(word, n=10):
        sims = np.mean([m @ m[idx[word]] for m in mats], axis=0)
        order = np.argsort(-sims)
        return [(vocab[i], round(float(sims[i]), 3)) for i in order[1:n + 1]]

    def run_nn(m, word, n=10):
        s = m @ m[idx[word]]
        return set(vocab[i] for i in np.argsort(-s)[1:n + 1])

    def stability(word):
        sets = [run_nn(m, word) for m in mats]
        if len(sets) < 2:
            return float("nan")
        return np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)])

    # run-to-run agreement on 500 frequent words
    rng = np.random.default_rng(0)
    sample = rng.choice([w for w in vocab[:5000] if freq[w] >= 200], 500, replace=False)
    agree = np.mean([stability(w) for w in sample]) if len(mats) > 1 else float("nan")

    rows = []
    for pole, seeds in [("conventional", CONV), ("norm-breaking", NORM),
                        ("cand. conventional", CAND_CONV), ("cand. norm-breaking", CAND_NORM)]:
        for s in seeds:
            if s not in idx:
                rows.append(dict(pole=pole, seed=s, freq=freq[s], in_vocab=False, stability=np.nan, neighbours=""))
                continue
            rows.append(dict(pole=pole, seed=s, freq=freq[s], in_vocab=True, stability=round(stability(s), 2),
                             neighbours=", ".join(w for w, _ in consensus_nn(s))))
    seeds = pd.DataFrame(rows)
    seeds.to_csv(os.path.join(out, "seed_neighbours.csv"), index=False)

    # draft axis per run, then agreement of word projections across runs
    proj = []
    for m in mats:
        c = [m[idx[s]] for s in CONV if s in idx]; n = [m[idx[s]] for s in NORM if s in idx]
        ax = np.mean(n, axis=0) - np.mean(c, axis=0); ax /= np.linalg.norm(ax)
        proj.append(m @ ax)
    proj = np.array(proj)
    ci = [idx[w] for w in common]
    cors = [1.0] if len(mats) < 2 else [np.corrcoef(proj[a][ci], proj[b][ci])[0, 1] for a, b in itertools.combinations(range(len(mats)), 2)]
    mean_proj = pd.Series(proj.mean(0), index=vocab)[common]
    top_norm = mean_proj.sort_values(ascending=False).head(40)
    top_conv = mean_proj.sort_values().head(40)
    mean_proj.rename("axis_projection").to_csv(os.path.join(out, "word_axis_projection.csv"))

    # candidate extra seeds: frequent words nearest each pole centroid, not already seeds
    def centroid_nn(ws, n=25):
        sims = np.mean([m @ (np.mean([m[idx[w]] for w in ws if w in idx], 0)) for m in mats], axis=0)
        return [vocab[i] for i in np.argsort(-sims) if vocab[i] not in ws and freq[vocab[i]] >= 50][:n]

    L = []
    L += ["# Seed-word review (step 2)", "",
          f"Five word2vec skip-gram runs (300d, window 6, min count 10), vocabulary {len(vocab):,} words.", "",
          f"**Run-to-run agreement.** Across 500 frequent words, the top-10 neighbours overlap by "
          f"{agree:.2f} on average (Jaccard, 1 = identical). Word positions on the draft axis correlate at "
          f"r = {min(cors):.3f} to {max(cors):.3f} between runs.", "",
          "## Seeds and their nearest neighbours", "",
          "Neighbours are averaged over the five runs. Stability is the mean Jaccard overlap of each run's top 10.", "",
          "| Pole | Seed | Count | Stability | Ten nearest words |", "|---|---|---|---|---|"]
    for r in seeds.itertuples():
        nb = r.neighbours if r.in_vocab else "_not in vocabulary (too rare)_"
        st = "" if pd.isna(r.stability) else f"{r.stability:.2f}"
        L.append(f"| {r.pole} | {r.seed} | {r.freq:,} | {st} | {nb} |")
    L += ["", "## Words at each end of the draft axis", "",
          "Frequent words (50+ uses) with the highest and lowest average projection.", "",
          "**Norm-breaking end:** " + ", ".join(top_norm.index), "",
          "**Conventional end:** " + ", ".join(top_conv.index), "",
          "## Candidate extra seeds", "",
          "Nearest frequent words to each pole's centroid, for swapping in or adding.", "",
          "**Norm-breaking:** " + ", ".join(centroid_nn(NORM)), "",
          "**Conventional:** " + ", ".join(centroid_nn(CONV)), ""]
    open(os.path.join(out, "seed_review.md"), "w").write("\n".join(L))
    print("\n".join(L))

if __name__ == "__main__":
    main(*sys.argv[1:4])
