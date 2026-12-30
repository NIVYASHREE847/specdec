#!/bin/bash
# Tune the fast tree engine, then race it against plain vLLM. For a Colab T4:
#   !rm -rf specdec; git clone -q --single-branch -b phases-3-8 https://github.com/NIVYASHREE847/specdec.git; bash specdec/colab/race.sh
# STAGE=setup, tune or race runs only one part. TREE="..." sets the raced tree. SIZE=3B uses the 3B model.
cd "$(dirname "$0")/.." || exit 1
set -o pipefail; FAILED=0  # a failed Python command must not look like success
P=/tmp/venv/bin/python; SIZE=${SIZE:-1.5B}; M=Qwen/Qwen2.5-$SIZE-Instruct; V=checkpoints/draft_vocab.pt; H=head_${SIZE,,}.pt; HEAD=/tmp/heads/$H
nvidia-smi --query-gpu=name --format=csv,noheader
if [ ! -x $P ]; then
  pip install -q uv && uv venv -q --seed --python 3.11 /tmp/venv
  uv pip install -q --python $P -r requirements-gpu.lock.txt && uv pip uninstall -q --python $P hf-xet
fi
if [ ! -f $HEAD ]; then
  rm -rf /tmp/heads; git clone -q --single-branch -b draft-heads https://github.com/NIVYASHREE847/specdec.git /tmp/heads
  (cd /tmp/heads && cat $H.part* > $H && grep " .*$H" SHA256SUMS | sha256sum -c) || exit 1
fi
$P -m common.fetch $M 2>&1 | tail -1 || exit 1
[ -f $V ] || $P -m draft_head.vocab --target $M --out $V 2>&1 | grep -E "cover|saved|Error" || exit 1
C="$P -m tree.compare --head $HEAD --threshold 0.02 --draft-vocab $V"
short() { grep -oE "'(method|attention|budget|max_depth|draft_vocab|tau|tokens_s|identical_outputs)': [^,}]*|Error.*" | sed "s/'//g" | paste -sd' ' | sed 's/ method/\nmethod/g'; }
[ "$STAGE" = setup ] && exit 0
if [ "$STAGE" != race ]; then
  T="$C --routes fast-kernel --first-prompt 40 --num-prompts 8 --out bench/results/tree_fast_tuning3.csv"
  for d in 3 4 6; do $T --draft-vocab-size 8192 --budgets 8 15 --max-depth $d 2>&1 | short || FAILED=1; done
  $T --draft-vocab-size 16384 --budgets 8 15 --max-depth 4 2>&1 | short || FAILED=1
  echo "TUNING DONE"
fi
if [ "$STAGE" != tune ]; then
  TREE=${TREE:---budget 8 --max-depth 3 --draft-vocab-size 32768 --attention kernel}
  $P -m bench.suite --model $M --engines vllm-plain tree vllm-plain --head $HEAD --tree-args="$TREE --draft-vocab $V" 2>&1 | grep -E "identical|Error|error" || FAILED=1
  echo "RACE DONE"
fi
exit $FAILED
