"""Step 3a: SIF-weighted speech vectors for each word2vec run (independent of seed choice).

Usage: python -I 06_speech_vectors.py <speeches.parquet> <w2v_dir> <sentences.txt> <out_dir>
Each speech vector is the average of its word vectors weighted a/(a + p(w)), a = 1e-3
(Arora et al. 2017 "smooth inverse frequency"), so rare words count more. Stored as float16
arrays (one per run) aligned with speech_index.parquet.
"""
import sys, os, glob, collections
import numpy as np, pandas as pd
from gensim.models import KeyedVectors

A = 1e-3

def main(sp_path, wdir, sents, out):
    os.makedirs(out, exist_ok=True)
    d = pd.read_parquet(sp_path, columns=["speech_id", "tokens"])
    freq = collections.Counter()
    with open(sents) as f:
        for line in f:
            freq.update(line.split())
    total = sum(freq.values())
    d[["speech_id"]].to_parquet(os.path.join(out, "speech_index.parquet"), index=False)
    for f in sorted(glob.glob(os.path.join(wdir, "w2v_seed*.kv"))):
        kv = KeyedVectors.load(f)
        V = kv.vectors / np.linalg.norm(kv.vectors, axis=1, keepdims=True)
        w = np.array([A / (A + freq[t] / total) for t in kv.index_to_key], dtype=np.float32)
        k2i = kv.key_to_index
        X = np.zeros((len(d), V.shape[1]), dtype=np.float32)
        ntok = np.zeros(len(d), dtype=np.int32)
        for i, toks in enumerate(d.tokens):
            ids = [k2i[t] for t in toks.split() if t in k2i]
            if ids:
                ids = np.array(ids)
                X[i] = (w[ids, None] * V[ids]).sum(0) / w[ids].sum()
                ntok[i] = len(ids)
        name = os.path.basename(f).replace(".kv", "")
        np.save(os.path.join(out, f"{name}_speechvec.npy"), X.astype(np.float16))
        print(name, "done", flush=True)
    np.save(os.path.join(out, "n_in_vocab.npy"), ntok)

if __name__ == "__main__":
    main(*sys.argv[1:5])
