# Does norm-breaking pay? Commons speech and the 2024 UK election

**Author:** Juliana Zhevago ([jzhevago@gmail.com](mailto:jzhevago@gmail.com))

Code written with Claude Code (AI-assisted); research design, seed selection and hand-coding by the author.

This project asks whether MPs whose speech broke Commons norms in the 2019–24 Parliament did better at the 2024 general election than colleagues in the same party.

It builds a word-embedding measure of norm-breaking language from every Commons speech made between December 2019 and May 2024, 235,000 speeches in all. It validates the measure against hand-coded speeches and Speaker rebukes, then tests it against constituency results.

**Finding: there was no electoral reward and no penalty.** Within party, a one-SD higher norm-breaking score goes with +0.06 points of 2024 vote-share change (95% CI −0.48 to +0.61, 465 MPs). That rules out an effect larger than about half a point. There is no larger reward in Leave-voting seats or in seats with a high 2019 Brexit Party vote. Norm-breaking language rose slightly over the Parliament and was concentrated among a minority of MPs.

![Estimated vote-share reward for norm-breaking, by model](results/headline_chart.png)

## Hypotheses

| | Hypothesis | Result |
|---|---|---|
| H1 | Higher scorers gained vote share relative to same-party colleagues (2024 vs notional 2019, on 2024 boundaries) | Not supported: +0.06 pts per SD (SE 0.28) |
| H2 | The reward is larger in high-Leave and high-Brexit-Party seats | Not supported: × Leave +0.013 (SE 0.022); × Brexit Party +0.004 (SE 0.053) |
| H3 | Norm-breaking rose and clustered over the Parliament | Partly: +0.04 SD a year, mostly a post-Covid rebound. The top 10% of MPs made 47% of top-5% speeches, against 34% by chance |
| Selection | Style predicted standing down in 2024 | No: logit −0.04 per SD (SE 0.11, n = 590) |

## Method

1. **Corpus.** TheyWorkForYou Commons debates XML (latest version of each sitting day, 17 Dec 2019 to dissolution on 30 May 2024). Speakers are matched to MPs, roles and seats from mySociety's parlparse. The Speaker and Deputy Speakers are excluded. Common phrases are joined with gensim `Phrases`.
2. **Embeddings.** Five word2vec skip-gram models (300 dimensions, window 6, 5 random seeds).
3. **Norm-breaking axis.** Following Kozlowski, Taddy and Evans (2019), the axis is the mean of 10 norm-breaking seed vectors minus the mean of 10 conventional ones. The norm-breaking seeds are *liar, lied, misled, dishonest, hypocrisy, betrayal, disgrace, contempt, cover-up, sham*. The conventional seeds are *honourable, respectfully, grateful, commend, constructive, courtesy, courteous, collegiate, thoughtful, constructively*. Seeds were screened by their nearest neighbours.
4. **Scores.** Each speech's SIF-weighted mean vector is projected onto the axis and averaged over the five models (run-to-run r = 0.99). Raw scores mostly reflect government vs opposition role, so the headline score subtracts the mean for the speaker's role: minister, shadow minister, government backbencher or opposition backbencher.
5. **Institutions.** À la carte embeddings (Khodak et al. 2018; Rodriguez, Spirling and Stewart 2023) record how each MP talks about the Speaker, Parliament, judges, the civil service, the Electoral Commission and the BBC.
6. **Electoral models.** OLS of the change in vote share on the score. Models include party and region fixed effects and control for notional 2019 majority, Leave share (Hanretty), 2019 Brexit Party share, frontbench time and words spoken. Standard errors are robust (HC1). The 2024 Reform vote is deliberately not controlled for.

## Validation

| Check | Result |
|---|---|
| Hand-coded speeches, author (57 speeches) | AUC 0.78 (95% interval 0.55 to 0.98, wide because the sample is small) |
| Speeches coded by a second coder (Claude, an AI model; 400 stratified speeches) | AUC 0.75; agreement with the author 91%, Cohen's κ 0.66, on the 57 speeches both coded |
| Speeches rebuked by the Chair (78) | Median at the 77th percentile; 54% in the top quarter |
| Leave-one-seed-out / a different seed list | MP scores r ≥ 0.996 / r = 0.976 |

The score measures how combative a speech is. It does not classify rule breaches: even in the top decile, fewer than half of speeches break a norm by the codebook. The codebook, coding sheets and reports are in [`validation/`](validation/).

## Repository layout

| Path | Contents |
|---|---|
| `scripts/01–02b` | Parse debates; build MP, role, seat and electoral tables; add Leave estimates |
| `scripts/03–05` | Clean the corpus, join phrases, train word2vec, review seed neighbours |
| `scripts/06–09` | Speech vectors, ALC embeddings, scores, ranking report (`seeds.json` holds the seeds) |
| `scripts/10–14` | Validation: coding samples, Speaker-rebuke check, seed sensitivity, extremes, inter-coder agreement |
| `scripts/15–17` | Electoral models, H3 trends, headline chart |
| `results/` | Model estimates, full regression output, H3 tables, chart |
| `validation/` | Codebook, coding sheets, codes, validation reports |
| `dashboard/` | MP-level scores (CSV) and the interactive dashboard page |

## Reproduce

The raw data is not in the repository. It comes from these sources:

- Commons debates: TheyWorkForYou, `theyworkforyou.com/pwdata/scrapedxml/debates/`
- MPs and roles: [mysociety/parlparse](https://github.com/mysociety/parlparse) `members/people.json`, `members/ministers-2010.json`
- Election results (2024, and notional 2019 on 2024 boundaries): House of Commons Library, `electionresults.parliament.uk`
- Leave estimates: British Election Study 2024 constituency results file

```bash
pip install -r requirements.txt      # Python 3.13
bash run_all.sh /path/to/hansard     # about an hour on 4 cores, mostly word2vec
```

Each script's docstring gives its usage. Run the scripts with `python -I`.

## References

- Kozlowski, A. C., Taddy, M. and Evans, J. A. (2019). The geometry of culture. *American Sociological Review* 84(5).
- Khodak, M. et al. (2018). A la carte embedding. *ACL*.
- Rodriguez, P. L., Spirling, A. and Stewart, B. M. (2023). Embedding regression. *American Political Science Review* 117(4).
- Arora, S., Liang, Y. and Ma, T. (2017). A simple but tough-to-beat baseline for sentence embeddings. *ICLR*.
