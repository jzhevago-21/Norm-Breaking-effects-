#!/usr/bin/env bash
# Rebuild everything from the raw inputs. Usage: bash run_all.sh <hansard_dir>
# <hansard_dir> holds debates/, election_results/ and bes/ (see data/README in the note).
set -euo pipefail
H=${1:-../hansard}
S=scripts; D=data; W=work
mkdir -p $W $D/step1 $D/step2 $D/step3 models validation results
python -I $S/01_parse_debates.py $H/debates $D/step1/speeches_raw.parquet
python -I $S/02_build_mps.py $D/raw_meta $H/election_results $D/step1
python -I $S/02b_add_leave.py $H/bes/BES-2024-General-Election-results-file-v1.0.sav $D/step1
python -I $S/03_corpus.py $D/step1 $W/corpus                      # sentences.txt + phrased speeches
python -I $S/04_train_w2v.py $W/corpus models 1 2 3 4 5           # ~7 min per run on 4 cores
python -I $S/05_seed_review.py models $W/corpus/sentences.txt $D/step2/seed_review
python -I $S/06_speech_vectors.py $W/corpus/speeches.parquet models $W/corpus/sentences.txt $D/step3/vec
python -I $S/07_alc_prep.py $W/corpus/speeches.parquet models $D/step3/alc
python -I $S/08_scores.py $S/seeds.json $D/step1 $W/corpus/speeches.parquet models $D/step3/vec $D/step3/alc $D/step3/scores
python -I $S/09_ranking_report.py $D/step3/scores $W/corpus/speeches.parquet $D/step3/scores/ranking_check.md
# 10_coding_sample.py / 10b_coding_topup.py draw the hand-coding samples (already drawn; rerunning redraws them)
python -I $S/11_rebuke_check.py $D/step1 $D/step3/scores validation
python -I $S/12_seed_sensitivity.py $S/seeds.json models $D/step3/vec $D/step3/scores validation
python -I $S/13_extremes.py $D/step3/scores $W/corpus/speeches.parquet $D/step1 validation/extremes.md
# python -I $S/14_coding_agreement.py validation <juliana_coding.xlsx> <juliana_topup.xlsx>
python -I $S/15_electoral_models.py $D/step1 $D/step3/scores $H/election_results results
python -I $S/16_h3_trends.py $D/step3/scores results
python -I $S/17_headline_chart.py results
