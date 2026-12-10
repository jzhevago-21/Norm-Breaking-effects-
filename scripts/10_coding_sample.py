"""Step 4a: draw the hand-coding sample.

Usage: python -I 10_coding_sample.py <scores_dir> <speeches.parquet> <step1_dir> <out_dir>
300 speeches, 30 from each decile of the role-adjusted speech score, limited to speeches of
20-400 words so they can be read in full. Shuffled, and the coder sheet shows no score,
speaker or party (blind). The key linking coding ids to speeches and scores is a separate file.
"""
import sys, os
import numpy as np, pandas as pd

N_PER_DECILE, SEED = 30, 20261210

def main(sdir, sp_path, step1, out):
    os.makedirs(out, exist_ok=True)
    s = pd.read_parquet(os.path.join(sdir, "speech_scores.parquet"))
    s["decile"] = pd.qcut(s.score_adj, 10, labels=False) + 1
    pool = s[(s.n_words >= 20) & (s.n_words <= 400)]
    smp = pool.groupby("decile").sample(N_PER_DECILE, random_state=SEED)
    smp = smp.sample(frac=1, random_state=SEED).reset_index(drop=True)
    smp["code_id"] = [f"S{i:03d}" for i in range(1, len(smp) + 1)]
    txt = pd.read_parquet(sp_path, columns=["speech_id", "text"])
    smp = smp.merge(txt, on="speech_id")
    mps = pd.read_parquet(os.path.join(step1, "mps.parquet"))[["person_id", "name"]]
    key = smp.merge(mps, on="person_id", how="left")[["code_id", "speech_id", "date", "person_id", "name", "party_at",
                                                    "role", "n_words", "score", "score_adj", "score_rel", "decile"]]
    key.to_csv(os.path.join(out, "coding_key_DO_NOT_OPEN_BEFORE_CODING.csv"), index=False)
    sheet = smp[["code_id", "date", "major_heading", "minor_heading", "text"]].copy()
    sheet.columns = ["id", "date", "debate", "subheading", "speech"]
    sheet["norm_breaking (1/0)"] = ""
    sheet["confident (1/0)"] = ""
    sheet["which element (A/B/C/D)"] = ""
    sheet["notes"] = ""
    sheet.to_csv(os.path.join(out, "coding_sheet.csv"), index=False)
    with pd.ExcelWriter(os.path.join(out, "coding_sheet.xlsx"), engine="openpyxl") as xw:
        sheet.to_excel(xw, index=False, sheet_name="coding")
        ws = xw.sheets["coding"]
        from openpyxl.styles import Alignment, Font
        widths = {"A": 7, "B": 11, "C": 28, "D": 24, "E": 100, "F": 14, "G": 12, "H": 14, "I": 30}
        for col, w in widths.items():
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        for c in ws[1]:
            c.font = Font(bold=True)
        ws.freeze_panes = "B2"
    print(len(sheet), "speeches;", key.groupby("decile").size().to_dict(), "; roles:", key.role.value_counts().to_dict())

if __name__ == "__main__":
    main(*sys.argv[1:5])
