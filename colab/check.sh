#!/bin/bash
# After race.sh STAGE=setup: near-tie check of saved answers, then every engine part on held-out prompts 48-71.
cd "$(dirname "$0")/.." || exit 1
set -o pipefail; FAILED=0
P=/tmp/venv/bin/python; HEAD=/tmp/heads/head_1.5b.pt; OUT=bench/results/tree_fast_heldout.csv
$P -m bench.ties --texts bench/results/suite_texts.jsonl --skip ${SKIP:-240} --engine tree 2>&1 | grep -v Sliding | tail -14 || FAILED=1
echo "TIES DONE"
C="$P -m tree.compare --head $HEAD --threshold 0.02 --budgets 8 --max-depth 3 --first-prompt 48 --num-prompts 24 --out $OUT"
V="--draft-vocab checkpoints/draft_vocab.pt --draft-vocab-size 32768"
$C --routes plain adaptive fast-plain fast >/tmp/o1.txt 2>&1 || { tail -3 /tmp/o1.txt; FAILED=1; }
$C --routes fast fast-kernel $V >/tmp/o2.txt 2>&1 || { tail -3 /tmp/o2.txt; FAILED=1; }
cut -d, -f6-9,12- $OUT
echo "HELDOUT DONE"
exit $FAILED
