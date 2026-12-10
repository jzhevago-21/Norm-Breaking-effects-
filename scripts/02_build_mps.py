"""Step 1b: build the MP tables and link 2019 MPs to their 2024 seats.

Usage: python -I 02_build_mps.py <raw_meta_dir> <election_results_dir> <out_dir>
Inputs: people.json and ministers-2010.json from mysociety/parlparse (TheyWorkForYou),
        Commons Library candidacies CSVs (2024 results, 2019 notional on 2024 boundaries).
Outputs (parquet in out_dir):
  mp_spells   one row per Commons membership spell overlapping 12 Dec 2019 - 30 May 2024
  roles       government / opposition frontbench posts overlapping the Parliament
  mps         one row per MP: identity, 2019 party & seat, exit, role summary, chair flag
  seats2024   one row per 2024 seat: region, notional 2019 shares (incl. Brexit Party), 2024 shares
  electoral   one row per MP elected Dec 2019: 2024 candidacy, outcome, sample flags
"""
import sys, json, os
import pandas as pd
import numpy as np

P_START, P_END = "2019-12-12", "2024-05-30"
# The Speaker and the three elected Deputy Speakers (Chairman / First / Second Deputy Chairman
# of Ways and Means). A plain "Deputy Speaker" post (Roger Gale, Dec 2022) was a temporary
# stand-in and he kept speaking as a backbencher, so it is not treated as a chair.
CHAIR_ROLES = ("Speaker of the House of Commons", "Deputy Speaker and Chairman of Ways and Means",
               "Deputy Speaker (First Deputy Chairman", "Deputy Speaker (Second Deputy Chairman")

PARTY_MAP = {  # TWFY party ids -> analysis party
    "conservative": "Con", "labour": "Lab", "labourco-operative": "Lab",
    "scottish-national-party": "SNP", "liberal-democrat": "LD", "dup": "DUP",
    "sinn-fein": "SF", "plaid-cymru": "PC", "social-democratic-and-labour-party": "SDLP",
    "alliance": "APNI", "green": "Green", "independent": "Ind", "alba": "Alba",
    "reform": "Reform", "speaker": "Speaker", "workers-party": "Workers",
}
RESULT_PARTY_MAP = {  # Commons Library main party abbreviation -> analysis party
    "Con": "Con", "Lab": "Lab", "SNP": "SNP", "LD": "LD", "DUP": "DUP", "SF": "SF",
    "PC": "PC", "SDLP": "SDLP", "APNI": "APNI", "Green": "Green", "RUK": "Reform",
    "BRX": "Reform",  # Brexit Party renamed Reform UK in Jan 2021
}

def short(pid):
    return pid.rsplit("/", 1)[-1] if isinstance(pid, str) else pid

def main(meta, eres, out):
    people = json.load(open(os.path.join(meta, "people.json")))
    posts = {p["id"]: p for p in people["posts"]}
    commons_posts = {k for k, p in posts.items() if p.get("organization_id") == "house-of-commons"}

    # --- membership spells
    sp = []
    for m in people["memberships"]:
        if m.get("post_id") not in commons_posts:
            continue
        s, e = m.get("start_date", ""), m.get("end_date", "9999-12-31")
        if e < P_START or s > P_END:
            continue
        sp.append(dict(person_id=short(m["person_id"]), start=s, end=e,
                       start_reason=m.get("start_reason"), end_reason=m.get("end_reason"),
                       party_twfy=m.get("on_behalf_of_id"),
                       party=PARTY_MAP.get(m.get("on_behalf_of_id"), m.get("on_behalf_of_id")),
                       constituency=posts[m["post_id"]]["area"]["name"]))
    spells = pd.DataFrame(sp).sort_values(["person_id", "start"])

    # --- names and MNIS ids
    pers = {}
    for p in people["persons"]:
        pid = short(p["id"])
        ids = {i["scheme"]: i["identifier"] for i in p.get("identifiers", [])}
        # Main name in force at dissolution (people later ennobled get a Lords name entry)
        mains = [n for n in p.get("other_names", []) if n.get("note") == "Main"
                 and n.get("start_date", "0") <= P_END and n.get("end_date", "9999") >= P_END and n.get("family_name")]
        mains = mains or [n for n in p.get("other_names", []) if n.get("note") == "Main" and n.get("family_name")]
        nm = mains[-1] if mains else {}
        pers[pid] = dict(name=f"{nm.get('given_name','')} {nm.get('family_name', nm.get('surname',''))}".strip(),
                         mnis_id=ids.get("datadotparl_id"))

    # --- frontbench roles
    mins = json.load(open(os.path.join(meta, "ministers-2010.json")))["memberships"]
    rl = []
    for m in mins:
        src = m.get("source", "")
        if src not in ("datadotparl/governmentpost", "datadotparl/oppositionpost", "datadotparl/parliamentarypost"):
            continue
        s, e = m.get("start_date", ""), m.get("end_date", "9999-12-31")
        if e < P_START or s > P_END:
            continue
        role = m.get("role", "") or ""
        kind = {"datadotparl/governmentpost": "government", "datadotparl/oppositionpost": "opposition",
                "datadotparl/parliamentarypost": "parliamentary"}[src]
        if kind == "opposition" and ("Lords" in role or "Lord " in role):
            continue
        rl.append(dict(person_id=short(m["person_id"]), kind=kind, role=role, start=s, end=e))
    roles = pd.DataFrame(rl)
    # PPSs and party chairs are not frontbench; parliamentary posts kept only for chair detection
    roles["frontbench"] = roles.kind.isin(["government", "opposition"]) & ~roles.role.str.contains(
        "Parliamentary Private Secretary|Trade Envoy", case=False, regex=True)
    roles["chair"] = (roles.kind == "parliamentary") & roles.role.str.startswith(CHAIR_ROLES)
    roles = roles[roles.person_id.isin(spells.person_id)]

    # --- per MP summary
    def overlap_days(df):
        s = pd.to_datetime(df.start.clip(lower=P_START)); e = pd.to_datetime(df.end.clip(upper=P_END))
        return (e - s).dt.days.clip(lower=0)
    spells["days"] = overlap_days(spells)
    fb = roles[roles.frontbench].copy(); fb["days"] = overlap_days(fb)
    fb_days = fb.groupby("person_id").days.sum()  # overlapping posts may double count; capped below
    gov_days = fb[fb.kind == "government"].groupby("person_id").days.sum()
    first = spells.groupby("person_id").first()
    last = spells.groupby("person_id").last()
    mps = pd.DataFrame(index=spells.person_id.unique())
    mps.index.name = "person_id"
    mps["name"] = [pers.get(i, {}).get("name") for i in mps.index]
    mps["mnis_id"] = [pers.get(i, {}).get("mnis_id") for i in mps.index]
    mps["party_first"] = first.party
    mps["party_last"] = last.party
    mps["parties"] = spells.groupby("person_id").party.agg(lambda s: "|".join(dict.fromkeys(s)))
    mps["constituency"] = first.constituency
    mps["start"] = first.start; mps["start_reason"] = first.start_reason
    mps["end"] = last.end; mps["end_reason"] = last.end_reason
    mps["elected_2019"] = (first.start <= "2019-12-13") & (first.start_reason.isin(["general_election", None]) | (first.start < P_START))
    mps["days_in_parl"] = spells.groupby("person_id").days.sum()
    mps["frontbench_share"] = (fb_days.reindex(mps.index).fillna(0) / mps.days_in_parl).clip(upper=1)
    mps["government_share"] = (gov_days.reindex(mps.index).fillna(0) / mps.days_in_parl).clip(upper=1)
    mps["ever_frontbench"] = mps.frontbench_share > 0
    mps["ever_minister"] = mps.government_share > 0
    mps["chair"] = mps.index.isin(roles[roles.chair].person_id)
    mps = mps.reset_index()

    # --- 2024 seats
    rd = pd.read_csv(os.path.join(eres, "ge2024_results_candidacies.csv"))
    nd = pd.read_csv(os.path.join(eres, "ge2019_notional_2024_boundaries_candidacies.csv"))
    for d in (rd, nd):
        d["party"] = d["Main party abbreviation"].map(RESULT_PARTY_MAP).fillna(d["Main party abbreviation"])
        d["seat"] = d["Constituency geographic code"]
        d["share"] = d["Candidate vote share"] * 100
    seats = rd.groupby("seat").agg(seat_name=("Constituency name", "first"), country=("Country name", "first"),
                                   region=("English region name", "first")).reset_index()
    seats["region"] = seats.region.fillna("").replace("", np.nan).fillna(seats.country)
    nshare = nd.pivot_table(index="seat", columns="party", values="share", aggfunc="sum").fillna(0)
    nshare = nshare[[c for c in ["Con", "Lab", "LD", "SNP", "Green", "Reform", "PC"] if c in nshare]]
    nshare.columns = [f"n19_{c}" for c in nshare.columns]
    nshare = nshare.rename(columns={"n19_Reform": "n19_Brexit"})
    srt = nd.sort_values(["seat", "share"], ascending=[True, False]).groupby("seat")
    nmaj = srt.share.apply(lambda s: s.iloc[0] - s.iloc[1]).rename("n19_majority")
    nwin = srt.party.first().rename("n19_winner")
    seats = seats.merge(nshare, left_on="seat", right_index=True, how="left") \
                 .merge(nmaj, left_on="seat", right_index=True).merge(nwin, left_on="seat", right_index=True)
    r24 = rd.pivot_table(index="seat", columns="party", values="share", aggfunc="sum").fillna(0)
    r24 = r24[["Con", "Lab", "LD", "Reform", "Green"]]; r24.columns = [f"r24_{c}" for c in r24.columns]
    seats = seats.merge(r24, left_on="seat", right_index=True, how="left")

    # --- electoral linkage for MPs elected in Dec 2019
    rd["mnis_id"] = rd["Candidate MNIS ID"].astype("Int64").astype(str)
    cand = rd[rd["Candidate MNIS ID"].notna()][["mnis_id", "seat", "party", "share",
                                               "Candidate result position", "Candidate is standing as Commons Speaker"]]
    cand.columns = ["mnis_id", "seat2024", "party2024", "share2024", "position2024", "speaker2024"]
    el = mps[mps.elected_2019].merge(cand, on="mnis_id", how="left")
    el = el.merge(seats[["seat", "seat_name", "region", "n19_majority", "n19_winner", "n19_Brexit"]],
                  left_on="seat2024", right_on="seat", how="left").drop(columns="seat")
    nlong = nd[["seat", "party", "share"]].groupby(["seat", "party"]).share.sum().rename("notional2019_party_share")
    el = el.merge(nlong, left_on=["seat2024", "party2024"], right_index=True, how="left")
    el["stood_2024"] = el.seat2024.notna()
    el["same_party"] = el.party2024 == el.party_first
    el["delta_share"] = el.share2024 - el.notional2019_party_share
    el["won_2024"] = el.position2024 == 1
    el["in_h1_sample"] = el.stood_2024 & el.same_party & ~el.chair & el.delta_share.notna() & (el.end_reason == "dissolution")
    el["stood_down"] = ~el.stood_2024 & (el.end_reason == "dissolution")

    os.makedirs(out, exist_ok=True)
    for nm, d in [("mp_spells", spells), ("roles", roles), ("mps", mps), ("seats2024", seats), ("electoral", el)]:
        d.to_parquet(os.path.join(out, f"{nm}.parquet"), index=False)
    print(f"MPs in Parliament: {len(mps)}; elected Dec 2019: {mps.elected_2019.sum()}; chairs: {mps.chair.sum()}")
    print(f"Elected 2019 and stood 2024: {el.stood_2024.sum()}, same party: {(el.stood_2024 & el.same_party).sum()}, "
          f"H1 sample: {el.in_h1_sample.sum()}; stood down at dissolution: {el.stood_down.sum()}")
    print(el[el.in_h1_sample].party_first.value_counts().to_string())

if __name__ == "__main__":
    main(*sys.argv[1:4])
