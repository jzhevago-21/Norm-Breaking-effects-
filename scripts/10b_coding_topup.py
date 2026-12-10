"""Step 4a (top-up): 100 more speeches from the top two deciles of the role-adjusted score.

Usage: python -I 10b_coding_topup.py <scores_dir> <speeches.parquet> <step1_dir> <validation_dir>
Excludes speeches already in the first sample. Ids continue from S301. Same blind layout.
For AUC, weight these by the inverse of their sampling rate (or report them separately).
"""
import sys, os
import pandas as pd

SEED = 20261211

def main(sdir, sp_path, step1, vdir):
    s = pd.read_parquet(os.path.join(sdir, "speech_scores.parquet"))
    s["decile"] = pd.qcut(s.score_adj, 10, labels=False) + 1
    first = pd.read_csv(os.path.join(vdir, "coding_key_DO_NOT_OPEN_BEFORE_CODING.csv"))
    pool = s[(s.n_words >= 20) & (s.n_words <= 400) & s.decile.isin([9, 10]) & ~s.speech_id.isin(first.speech_id)]
    smp = pool.groupby("decile").sample(50, random_state=SEED).sample(frac=1, random_state=SEED).reset_index(drop=True)
    smp["code_id"] = [f"S{i:03d}" for i in range(301, 301 + len(smp))]
    smp = smp.merge(pd.read_parquet(sp_path, columns=["speech_id", "text"]), on="speech_id")
    mps = pd.read_parquet(os.path.join(step1, "mps.parquet"))[["person_id", "name"]]
    key = smp.merge(mps, on="person_id", how="left")[["code_id", "speech_id", "date", "person_id", "name", "party_at",
                                                    "role", "n_words", "score", "score_adj", "score_rel", "decile"]]
    key.to_csv(os.path.join(vdir, "coding_key_topup_DO_NOT_OPEN_BEFORE_CODING.csv"), index=False)
    sheet = smp[["code_id", "date", "major_heading", "minor_heading", "text"]].copy()
    sheet.columns = ["id", "date", "debate", "subheading", "speech"]
    for c in ["norm_breaking (1/0)", "confident (1/0)", "which element (A/B/C/D)", "notes"]:
        sheet[c] = ""
    sheet.to_csv(os.path.join(vdir, "coding_sheet_topup.csv"), index=False)
    from openpyxl.styles import Alignment, Font
    with pd.ExcelWriter(os.path.join(vdir, "coding_sheet_topup.xlsx"), engine="openpyxl") as xw:
        sheet.to_excel(xw, index=False, sheet_name="coding")
        ws = xw.sheets["coding"]
        for col, w in {"A": 7, "B": 11, "C": 28, "D": 24, "E": 100, "F": 14, "G": 12, "H": 14, "I": 30}.items():
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        for c in ws[1]:
            c.font = Font(bold=True)
        ws.freeze_panes = "B2"
    print(len(sheet), "top-up speeches")

if __name__ == "__main__":
    main(*sys.argv[1:5])
