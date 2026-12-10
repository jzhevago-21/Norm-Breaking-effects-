# Codebook: norm-breaking speech (one page)

**Task.** Read each speech in full and decide whether it breaks Commons norms of courtesy and institutional deference. Code from the text alone. Do not look up the speaker. Code 1 if at least one element below is clearly present, otherwise 0.

## Norm-breaking (code 1)

**A. Attacks on an opponent's honesty or good faith.** The speech says or clearly implies that an identifiable MP, minister, party or the Government is lying, deliberately misleading, corrupt, hypocritical or acting in bad faith.
- *"The Prime Minister lied to this House."* *"This is a Government of liars and law-breakers."* *"Sheer hypocrisy from the party opposite."*

**B. Delegitimising Parliament, the Speaker or the House's procedures.** The speech treats the House, the Chair, a vote or a procedure as illegitimate, rigged or a sham, or openly shows contempt for them.
- *"This sham of a debate."* *"The Speaker has been captured."* *"Parliament is trying to thwart the people."*

**C. Casting neutral institutions as enemies.** Courts and judges, the civil service, the Electoral Commission, the BBC, regulators or independent experts are portrayed as partisan, hostile or illegitimate, not merely mistaken.
- *"Activist lawyers and lefty judges."* *"The so-called independent Electoral Commission."* *"The blob in Whitehall is sabotaging Brexit."*

**D. Personal abuse.** Insults, mockery or unparliamentary language aimed at a person rather than their argument.
- *"The Minister is a coward."* *"A disgrace of a man."*

## Not norm-breaking on its own (code 0)

- Strong disagreement or harsh criticism of a policy, record or outcome. *"This Government have failed our NHS."* *"A shameful decision that will push families into poverty."*
- Anger at outside actors: foreign governments, companies, criminals, the Post Office. *"The Kremlin's lies."* This only counts when the target is a UK opponent or one of the institutions in B or C.
- Calling for a resignation or inquiry, unless it comes with an element above.
- Ordinary partisan jibes and humour that keep to parliamentary courtesy.

## Columns

- **norm_breaking (1/0)**: your code.
- **confident (1/0)**: 1 if the call is clear, 0 if it is borderline.
- **which element (A/B/C/D)**: for a 1, the main element, or several such as "A,C".
- **notes**: optional.

Leave the key file closed until all 300 are coded.
