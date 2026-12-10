"""Step 1c: add Hanretty Leave estimates (2024 boundaries) from the BES 2024 results file.

Usage: python -I 02b_add_leave.py <BES .sav> <step1_dir>
Adds `leave` (Hanretty estimated 2016 Leave %, 2024 boundaries) to seats2024 and electoral.
The BES file covers Great Britain only, so Northern Ireland seats have no estimate.
Also cross-checks the notional 2019 Brexit Party share against the BES notional figure.
"""
import sys, os
import pandas as pd

def main(sav, step1):
    b = pd.read_spss(sav)[["ONSConstID", "HanrettyLeave", "Brexit19"]]
    b.columns = ["seat", "leave", "bes_brexit19"]
    for nm in ["seats2024", "electoral"]:
        p = os.path.join(step1, f"{nm}.parquet")
        d = pd.read_parquet(p).drop(columns=["leave"], errors="ignore")
        key = "seat" if nm == "seats2024" else "seat2024"
        d = d.merge(b[["seat", "leave"]].rename(columns={"seat": key}), on=key, how="left")
        d.to_parquet(p, index=False)
        print(nm, "rows", len(d), "missing leave", d.leave.isna().sum())
    s = pd.read_parquet(os.path.join(step1, "seats2024.parquet")).merge(b, on="seat")
    print("Brexit Party 2019 share, ours vs BES: r =", round(s.n19_Brexit.corr(s.bes_brexit19.astype(float)), 4))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
