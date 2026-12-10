"""Step 2a: clean the speech corpus and join common phrases.

Usage: python -I 03_corpus.py <step1_dir> <out_dir>
- Keeps speeches by MPs in the 2019-24 Parliament, drops the Speaker and the three
  Deputy Speakers (procedural chair speech is kept separately for the rebuke check).
- Lowercases, turns hyphenated words into one token (stitch-up -> stitch_up), drops numbers.
- Learns two passes of collocations with gensim Phrases (so civil service -> civil_service,
  electoral commission -> electoral_commission, right hon -> right_hon).
Outputs: speeches.parquet (one row per speech with phrased tokens), chair_speeches.parquet,
         sentences.txt (one sentence per line, for word2vec corpus_file), phrases.pkl.
Short interjections are kept in the training corpus but flagged (short=True) so scoring can drop them.
"""
import sys, os, re
import pandas as pd
from gensim.models.phrases import Phrases, ENGLISH_CONNECTOR_WORDS

SHORT = 20  # words; below this a speech is an interjection for scoring purposes
TOK = re.compile(r"[a-z]+(?:[-'][a-z]+)*")
SENT = re.compile(r"(?<=[.!?;:])\s+|\n")

def tokens(s):
    s = s.lower().replace("’", "'").replace("‘", "'").replace("—", " ").replace("–", " ")
    out = []
    for t in TOK.findall(s):
        if t.endswith("'s"):
            t = t[:-2]
        t = t.replace("-", "_").replace("'", "")
        if t:
            out.append(t)
    return out

def main(step1, out):
    os.makedirs(out, exist_ok=True)
    d = pd.read_parquet(os.path.join(step1, "speeches_raw.parquet"))
    mps = pd.read_parquet(os.path.join(step1, "mps.parquet"))
    # a few speeches carry a duplicate person id; match them back by speaker name
    name2pid = dict(zip(mps.name, mps.person_id))
    name2pid.update({"Robert Alexander Courts": name2pid.get("Robert Courts"),
                     "Jack Edgar Brereton": name2pid.get("Jack Brereton"),
                     "Tan Dhesi": name2pid.get("Tan Dhesi")})
    bad = ~d.person_id.isin(mps.person_id)
    d.loc[bad, "person_id"] = d.loc[bad, "speakername"].map(name2pid)
    print(f"re-matched {bad.sum()} speeches, {d.person_id.isna().sum()} still unmatched")
    d = d[d.person_id.notna()]
    chairs = set(mps.loc[mps.chair, "person_id"])
    d[d.person_id.isin(chairs)].drop(columns=[]).to_parquet(os.path.join(out, "chair_speeches.parquet"), index=False)
    d = d[~d.person_id.isin(chairs) & (d.n_words > 0)].copy()

    sents = [[tokens(s) for s in SENT.split(t)] for t in d.text]
    flat = [s for ss in sents for s in ss if len(s) > 1]
    bi = Phrases(flat, min_count=20, threshold=10, connector_words=ENGLISH_CONNECTOR_WORDS)
    bi_f = bi.freeze()
    tri = Phrases(bi_f[flat], min_count=20, threshold=10, connector_words=ENGLISH_CONNECTOR_WORDS).freeze()
    phr = lambda s: tri[bi_f[s]]
    sents = [[phr(s) for s in ss if s] for ss in sents]
    with open(os.path.join(out, "sentences.txt"), "w") as f:
        for ss in sents:
            for s in ss:
                if len(s) > 1:
                    f.write(" ".join(s) + "\n")
    d["tokens"] = [" ".join(t for s in ss for t in s) for ss in sents]
    d["short"] = d.n_words < SHORT
    d.drop(columns=["file"]).to_parquet(os.path.join(out, "speeches.parquet"), index=False)
    pd.to_pickle((bi_f, tri), os.path.join(out, "phrases.pkl"))
    ntok = sum(len(s) for ss in sents for s in ss)
    print(f"{len(d):,} speeches by {d.person_id.nunique()} MPs, {ntok:,} tokens, "
          f"{d.short.sum():,} short (<{SHORT} words)")
    vocab = pd.Series([t for ss in sents for s in ss for t in s if "_" in t]).value_counts()
    vocab.head(300).to_csv(os.path.join(out, "top_phrases.csv"))
    for w in ["civil_service", "electoral_commission", "stitch_up", "right_hon", "so_called",
              "supreme_court", "deep_state", "the_establishment", "mr_speaker"]:
        print(w, int(vocab.get(w, 0)))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
