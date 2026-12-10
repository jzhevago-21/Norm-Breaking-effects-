# Validation, interim results (step 4)

Your hand-coding is still to come; it is the gold standard. Everything below uses checks that don't need it, plus my own blind coding as a preview.

## My blind coding (second coder)
- I coded the 300-speech sheet blind, before opening the key. 13 of 300 speeches (4%) were norm-breaking. Element A (attacks on honesty or good faith) was the main one. I was confident on 92% of calls.
- How well the scores separate my 13 positives from the rest (AUC): raw **0.82**, role-adjusted **0.75**, debate-relative 0.71.
- The positives sit high in the range: 11 of 13 fall in the top four tenths of the adjusted score, and none in the bottom two tenths.
- With only 13 positives the AUC is imprecise: the 95% bootstrap interval for the adjusted score is 0.62 to 0.85.

## Top-up sample (S301 to S400, top two tenths)
- I coded the 100 extra speeches blind too, and 10 of them were norm-breaking. Across all 400 speeches with design weights, the AUC is 0.75 for the adjusted score and 0.82 for the raw score, unchanged.
- Even in the top fifth, only about 1 speech in 10 breaks a norm by the codebook. The score ranks speeches by how combative they are. It is not a classifier: most high scorers are harsh but stay within the rules.
- The raw score separates better than the adjusted one because opposition MPs really do break norms more often. Removing the role average takes some true signal out with the confound. For the within-party test I'd keep the adjusted score as the headline and report the raw score with a ministerial-role control as a robustness check.

## Speaker rebukes
- 92 Chair interventions open with "Order" and ask a Member to withdraw, moderate their language or stop accusing someone. 78 of the rebuked speeches are long enough to score.
- Rebuked speeches sit at the 83rd percentile of the raw score (median) and the 77th of the adjusted score. 54% are in the top quarter on the adjusted score and 33% in the top tenth. A random speech would be in the top quarter 25% of the time.

## Seed sensitivity
- Leaving out any one of the 20 seeds: MP scores correlate at r ≥ 0.996 with the main scores.
- A second, independently chosen list of 20 seeds (deceit, hypocritical, sleaze, spineless, … vs appreciate, kind_words, pay_tribute, …) gives r = 0.976. 39 of the top 50 MPs are the same.

## Reading the extremes (extremes.md)
- The lowest-scoring speeches are what you'd expect: consensual Bill debates, tributes and thanks.
- **Weakness:** the highest-scoring speeches include many accusations aimed at foreign states and companies, not at opponents or institutions. Examples are the Kremlin, Beijing and Post Office executives. 12 of the top 200 come from Foreign Office questions, often from ministers. The axis picks up accusatory language whatever its target.
- I tested a fix that discounts speeches whose targets are mostly foreign states, regimes or companies. It did not improve the AUC on the 400 coded speeches (0.75 before, 0.75 after), because those speeches are rare outside the very top. I've left the headline unchanged and will recheck once your coding is in.
