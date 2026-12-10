"""Step 2b: train five word2vec skip-gram models on the Hansard corpus.

Usage: python -I 04_train_w2v.py <corpus_dir> <out_dir> [seeds...]
300 dimensions, window 6, min_count 10, 5 epochs, negative sampling. One model per seed.
"""
import sys, os, time, logging
from gensim.models import Word2Vec

def main(corpus, out, seeds):
    os.makedirs(out, exist_ok=True)
    for s in seeds:
        path = os.path.join(out, f"w2v_seed{s}.kv")
        if os.path.exists(path):
            print("exists", path); continue
        t = time.time()
        m = Word2Vec(corpus_file=os.path.join(corpus, "sentences.txt"), vector_size=300, window=6,
                     min_count=10, sg=1, negative=10, sample=1e-4, epochs=5, workers=os.cpu_count(), seed=s)
        m.wv.save(path)
        print(f"seed {s}: vocab {len(m.wv):,}, {time.time()-t:.0f}s", flush=True)

if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[3:]] or [1, 2, 3, 4, 5]
    main(sys.argv[1], sys.argv[2], seeds)
