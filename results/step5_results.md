# Step 5: electoral test

Scripts: 15_electoral_models.py, 16_h3_trends.py, 17_headline_chart.py. Full regression output: model_summaries.txt.

## H1: did norm-breakers gain relative to party colleagues? No detectable reward.
- Sample: 465 MPs elected in 2019 who stood again in 2024 for the same party in a GB seat, with 30+ scored speeches (Con 262, Lab 157, SNP 33, LD 11, PC 2).
- Headline: a 1 SD higher role-adjusted score goes with **+0.06 points** of 2024 vote-share change (robust SE 0.28, 95% CI −0.48 to +0.61). Party and region fixed effects; controls for notional 2019 majority, Leave, 2019 Brexit Party share, frontbench and ministerial time, and words spoken.
- That rules out a reward or penalty larger than about half a point per SD. Within-party SDs of vote-share change are 7 points (Con) and 11 (Lab), so any effect is small next to seat-level swings.
- Without seat controls the estimate is −0.78 (p = 0.07). Norm-breakers sat in seats where their party fell further anyway, and the Leave and majority controls absorb that.
- Robustness: no specification comes near significance. Raw score +0.05, debate-relative +0.11, backbench-only −0.61, Conservatives only −0.06, Labour only −0.26, 100+ speeches +0.08. Within-MP change (did MPs whose score rose gain more?) −0.07.
- The institution-use (ALC) score is the most positive at +0.43 (SE 0.37, n = 404), still not significant.

## H2: bigger reward in Leave / Brexit Party seats? No.
- Score × Leave: +0.013 points per SD per Leave point (SE 0.022). Score × 2019 Brexit Party share: +0.004 (SE 0.053). Conservatives only, × Leave: −0.034 (SE 0.035).

## Standing down
- Among 590 MPs elected in 2019 and still in the House at dissolution (118 stood down), the score does not predict standing down (logit −0.04 per SD, SE 0.11; Conservatives only +0.14, SE 0.15). So selection into the re-standing sample does not appear to be driven by style.

## H3: rise and clustering. Partly supported.
- The role-adjusted score rose by about **0.04 SD a year** (SE 0.008). Most of that is the rebound from the low, consensual first half of 2020 (Covid). From 2022 the level is broadly flat. The SNP is consistently highest.
- Clustering: the 10% of MPs with the most top-5% speeches made **47%** of them, against 34% if speeches were shuffled across MPs in the same role. 11% of speech-score variance lies between MPs.

## Not done / caveats
- Validated against Juliana's coding of 57 speeches: AUC 0.78, kappa 0.66 with Claude (validation/validation_results.md).
- NI MPs are excluded (no Leave estimate). PC has only 2 MPs. The 2024 Reform vote is deliberately not a control.
