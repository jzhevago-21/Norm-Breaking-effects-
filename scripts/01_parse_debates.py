"""Step 1a: parse TheyWorkForYou Commons debate XML into a speeches table.

Usage: python -I 01_parse_debates.py <debates_dir> <out_parquet>
Keeps only files whose root has latest="yes" (one per sitting day) and days up to
dissolution (30 May 2024). One row per <speech> with a speaker; procedural
"nospeaker" items are dropped. Headings are carried down to each speech.
"""
import sys, re, glob, os
from lxml import etree
import pandas as pd

DISSOLUTION = "2024-05-30"
START = "2019-12-17"

def text_of(el):
    paras = []
    for p in el.iter("p"):
        t = " ".join("".join(p.itertext()).split())
        if t:
            paras.append(t)
    return "\n".join(paras)

def parse_file(path):
    parser = etree.XMLParser(resolve_entities=True, load_dtd=True, no_network=True, recover=True)
    root = etree.parse(path, parser).getroot()
    if root.get("latest") != "yes":
        return None
    m = re.search(r"debates(\d{4}-\d{2}-\d{2})", os.path.basename(path))
    date = m.group(1)
    if not (START <= date <= DISSOLUTION):
        return []
    rows, major, minor, order = [], "", "", 0
    for el in root:
        tag = el.tag
        if tag == "major-heading":
            major = " ".join("".join(el.itertext()).split()); minor = ""
        elif tag == "minor-heading":
            minor = " ".join("".join(el.itertext()).split())
        elif tag == "speech":
            if el.get("nospeaker") == "true":
                continue
            pid = el.get("person_id") or ""
            txt = text_of(el)
            rows.append(dict(
                speech_id=el.get("id"), date=date, order=order,
                person_id=pid.rsplit("/", 1)[-1] if pid else "",
                speakername=el.get("speakername") or "",
                major_heading=major, minor_heading=minor,
                oral_q=bool(el.get("oral-qnum")),
                text=txt, n_words=len(txt.split()),
                file=os.path.basename(path)))
            order += 1
    return rows

def main(ddir, out):
    rows, kept = [], 0
    for f in sorted(glob.glob(os.path.join(ddir, "debates*.xml"))):
        r = parse_file(f)
        if r is None:
            continue
        if r:
            kept += 1
        rows.extend(r)
    df = pd.DataFrame(rows)
    assert df.date.groupby(df.file).nunique().max() == 1
    assert df.groupby("date").file.nunique().max() == 1, "more than one latest file per day"
    df.to_parquet(out, index=False)
    print(f"{kept} sitting days, {len(df):,} speeches, {df.n_words.sum():,} words, "
          f"{(df.person_id=='').sum():,} without person_id")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
