"""Step 3b: à la carte (ALC) embeddings for institution words, per MP.

Usage: python -I 07_alc_prep.py <speeches.parquet> <w2v_dir> <out_dir>
Following Khodak et al. (2018) and Rodriguez, Spirling & Stewart (2023):
 1. For every vocabulary word, average the vectors of the 6 words either side of each use
    (u_w), averaged over all uses.
 2. Learn a linear transform A so that A u_w ~ v_w (least squares, weighted by log count,
    words used 50+ times). A undoes the "common direction" that context averages share.
 3. For each MP x institution (and MP x institution x year), average the context vectors of
    their uses and apply A. That is the MP's own embedding of the institution word.
The context counts are stored once (sparse), so the transform and MP vectors are rebuilt for
each of the five runs cheaply. Outputs: alc_<run>.parquet with one row per MP x institution
(x year, or year = "all"), the 300-d vector, and the number of uses.
"""
import sys, os, glob
import numpy as np, pandas as pd
from scipy import sparse
from gensim.models import KeyedVectors

WIN = 6
MIN_COUNT_A = 50
TARGETS = {  # institution -> tokens that count as a use
    "speaker": ["speaker", "deputy_speaker"],
    "parliament": ["parliament", "parliamentarians"],
    "judges": ["judges", "judiciary", "supreme_court"],
    "civil_service": ["civil_service", "civil_servants", "civil_servant"],
    "electoral_commission": ["electoral_commission"],
    "bbc": ["bbc"],
}

def main(sp_path, wdir, out):
    os.makedirs(out, exist_ok=True)
    kv0 = KeyedVectors.load(sorted(glob.glob(os.path.join(wdir, "w2v_seed*.kv")))[0])
    k2i = kv0.key_to_index; nv = len(k2i)
    tok2inst = {t: inst for inst, ts in TARGETS.items() for t in ts}
    d = pd.read_parquet(sp_path, columns=["speech_id", "person_id", "date", "tokens"])
    d["year"] = d.date.str[:4]

    rows_c, cols_c, vals_c = [], [], []          # word x context-word weights (all words)
    counts = np.zeros(nv)
    keys, krows, kcols, kvals = {}, [], [], []   # (mp, inst, year) x context-word weights
    C = sparse.csr_matrix((nv, nv))
    nbuf = 0
    for n, (pid, yr, toks) in enumerate(zip(d.person_id, d.year, d.tokens)):
        toks = [t for t in toks.split() if t in k2i]
        L = len(toks)
        if L >= 2:
            ids = np.array([k2i[t] for t in toks])
            pos = np.arange(L)
            ctxlen = np.minimum(L, pos + WIN + 1) - np.maximum(0, pos - WIN) - 1
            for o in range(-WIN, WIN + 1):
                if o == 0:
                    continue
                i = pos[(pos + o >= 0) & (pos + o < L)]
                rows_c.append(ids[i]); cols_c.append(ids[i + o]); vals_c.append(1.0 / ctxlen[i])
                nbuf += len(i)
            counts += np.bincount(ids, minlength=nv)
            for i, t in enumerate(toks):
                inst = tok2inst.get(t)
                if inst is None:
                    continue
                lo, hi = max(0, i - WIN), min(L, i + WIN + 1)
                ctx = np.concatenate([ids[lo:i], ids[i + 1:hi]])
                for key in ((pid, inst, yr), (pid, inst, "all")):
                    r = keys.setdefault(key, len(keys))
                    krows.append(np.full(len(ctx), r)); kcols.append(ctx); kvals.append(np.full(len(ctx), 1.0 / len(ctx)))
        if nbuf > 50_000_000 or n == len(d) - 1:
            C = C + sparse.csr_matrix((np.concatenate(vals_c), (np.concatenate(rows_c), np.concatenate(cols_c))), shape=(nv, nv))
            rows_c, cols_c, vals_c, nbuf = [], [], [], 0
        if n % 20000 == 0:
            print(n, flush=True)
    K = sparse.csr_matrix((np.concatenate(kvals), (np.concatenate(krows), np.concatenate(kcols))), shape=(len(keys), nv))
    meta = pd.DataFrame(list(keys.keys()), columns=["person_id", "institution", "year"])
    # number of uses = sum of weights per row (each use contributes weights summing to 1)
    meta["n_uses"] = np.asarray(K.sum(1)).ravel().round().astype(int)
    sparse.save_npz(os.path.join(out, "cooc_all.npz"), C)
    sparse.save_npz(os.path.join(out, "cooc_targets.npz"), K)
    np.save(os.path.join(out, "word_counts.npy"), counts)
    meta.to_parquet(os.path.join(out, "alc_index.parquet"), index=False)

    keep = counts >= MIN_COUNT_A
    for f in sorted(glob.glob(os.path.join(wdir, "w2v_seed*.kv"))):
        kv = KeyedVectors.load(f); V = kv.vectors.astype(np.float64)
        U = (C @ V) / np.maximum(counts, 1)[:, None]          # average context vector per word
        sw = np.sqrt(np.log(counts[keep]))[:, None]
        At, *_ = np.linalg.lstsq(U[keep] * sw, V[keep] * sw, rcond=None)   # V ~ U @ At
        Ut = (K @ V) / np.maximum(meta.n_uses.values, 1)[:, None]
        X = Ut @ At
        name = os.path.basename(f).replace(".kv", "")
        np.save(os.path.join(out, f"alc_{name}.npy"), X.astype(np.float32))
        np.save(os.path.join(out, f"A_{name}.npy"), At)
        # sanity: ALC of the pooled corpus use of each target vs its word2vec vector
        for inst, ts in TARGETS.items():
            t = ts[0]; u = U[k2i[t]] @ At; v = V[k2i[t]]
            print(name, inst, "cos(ALC, w2v) =", round(float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)), 3))
    print(meta.groupby("institution").apply(lambda g: (g[(g.year == "all")].n_uses >= 10).sum()).rename("MPs with 10+ uses"))

if __name__ == "__main__":
    main(*sys.argv[1:4])
