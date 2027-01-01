#!/bin/bash
# routellm_repro_levelA_01Jan.sh -- v1.0 DRAFT 2027-01-01 (for Jonathan's line-by-line validation)
# Reproduction of RouteLLM on THEIR data, level A: their RELEASED routers (matrix factorization, SW ranking) on their
# benchmarks with their stored answers of GPT-4 and Mixtral. Their method, their parameters, nothing tuned.
# Our four datasets and RightRoute are not involved. The two ablation queues on the lab are not touched.
# No GPU is used (the GPU is hidden from these commands). Only our own folders are written:
#   /mnt/hdd/jonathan/routellm-env             a separate Python environment (their package needs numpy below 2;
#                                              our slr-env has numpy 2.2.6 and is NOT changed)
#   /mnt/hdd/jonathan/ext/RouteLLM             their repository at commit 0b64fda (their package stores its router
#                                              scores inside this folder: routellm/evals/<benchmark>/cache.npy)
#   /mnt/hdd/jonathan/runs/routellm/repro_levelA   our logs and results
# What is sent outside: each benchmark prompt (their public benchmark text, not our data) goes to OpenAI for one
# embedding per router, with the key Jonathan stored in ~/.openai_env. Downloads: their released router and training
# data from Hugging Face.
# MODES (one argument, plus the benchmark for eval):
#   check                 reads and prints only: folders, key file, Hugging Face access to the five items, disk, cores
#   install               creates the environment, clones their repository at the registered commit, installs it
#   eval mt-bench|mmlu|gsm8k   runs THEIR evaluation command for the two routers, then our measures script
set -u
ENV=/mnt/hdd/jonathan/routellm-env
SRC=/mnt/hdd/jonathan/ext/RouteLLM
OUT=/mnt/hdd/jonathan/runs/routellm/repro_levelA
COMMIT=0b64fda
HERE="$(cd "$(dirname "$0")" && pwd)"
METRICS="$HERE/routellm_repro_metrics_01Jan.py"
PAR=8                      # cores for SW ranking (the lab has 28; each worker holds the training embeddings in memory)
MODE="${1:-}"
export CUDA_VISIBLE_DEVICES=""

case "$MODE" in
check)
  echo "CHECK | nothing is created or changed in this mode"
  for d in "$ENV" "$SRC" "$OUT"; do [ -e "$d" ] && echo "FOLDER | $d exists" || echo "FOLDER | $d does not exist yet"; done
  [ -f ~/.openai_env ] && echo "KEY | ~/.openai_env present, mode $(stat -c %a ~/.openai_env)" || echo "KEY | ~/.openai_env MISSING"
  echo "HUGGING FACE (200 = reachable without a login):"
  echo "   model   routellm/mf_gpt4_augmented: $(curl -s -o /dev/null -w '%{http_code}' -m 15 https://huggingface.co/api/models/routellm/mf_gpt4_augmented)"
  for ds in routellm/gpt4_judge_battles routellm/arena_battles_embeddings routellm/gpt4_judge_battles_embeddings lmsys/lmsys-arena-human-preference-55k; do
    echo "   dataset $ds: $(curl -s -o /dev/null -w '%{http_code}' -m 15 https://huggingface.co/api/datasets/$ds)"
  done
  echo "GITHUB | their repository HEAD: $(git ls-remote https://github.com/lm-sys/RouteLLM.git HEAD 2>/dev/null | cut -c1-7) (registered $COMMIT)"
  echo "DISK | $(df -h /mnt/hdd | tail -1)"
  echo "CORES | $(nproc), load $(cut -d' ' -f1-3 /proc/loadavg) | this script would use $PAR for SW ranking"
  echo "MEASURES SCRIPT | $(sha256sum "$METRICS" | cut -c1-12)"
  ;;
install)
  [ -e "$ENV" ] && { echo "REFUSING: $ENV exists already"; exit 1; }
  [ -e "$SRC" ] && { echo "REFUSING: $SRC exists already"; exit 1; }
  mkdir -p "$(dirname "$SRC")" "$OUT" || exit 1
  git clone -q https://github.com/lm-sys/RouteLLM.git "$SRC" || exit 1
  git -C "$SRC" checkout -q "$COMMIT" || exit 1
  echo "CLONE | $(git -C "$SRC" log --oneline | head -1)"
  python3 -m venv "$ENV" || exit 1
  "$ENV/bin/python3" -m pip install -q --upgrade pip || exit 1
  "$ENV/bin/python3" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu || exit 1     # CPU build: no GPU is used
  "$ENV/bin/python3" -m pip install -q -e "$SRC" || exit 1                                                  # their package with its own requirements (numpy below 2)
  "$ENV/bin/python3" -m pip install -q matplotlib pandarallel tiktoken psutil || exit 1                     # what their evaluation imports (their "eval" extra without sglang, which only regenerates model answers)
  "$ENV/bin/python3" -m pip list 2>/dev/null | grep -iE "^(numpy|pandas|torch|scikit-learn|datasets|transformers|openai|litellm|pandarallel|routellm) "
  "$ENV/bin/python3" -c "import routellm.evals.evaluate, routellm.evals.benchmarks; print('IMPORT | their evaluation module loads')" || exit 1
  "$ENV/bin/python3" "$METRICS" --selftest || exit 1
  echo "INSTALL done | nothing has been evaluated yet"
  ;;
eval)
  B="${2:-}"
  case "$B" in mt-bench|mmlu|gsm8k) ;; *) echo "say: eval mt-bench | eval mmlu | eval gsm8k"; exit 1;; esac
  [ -x "$ENV/bin/python3" ] && [ -d "$SRC" ] || { echo "REFUSING: run the install mode first"; exit 1; }
  [ "$(git -C "$SRC" rev-parse --short=7 HEAD)" = "$COMMIT" ] || { echo "REFUSING: their repository is not at $COMMIT"; exit 1; }
  [ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ] || { echo "REFUSING: a file of their repository was changed"; exit 1; }
  [ -f ~/.openai_env ] || { echo "REFUSING: ~/.openai_env missing"; exit 1; }
  D="$OUT/$(echo "$B" | tr - _)"; LOG="$D/their_evaluate.log"
  [ -e "$LOG" ] && { echo "REFUSING: $LOG exists already"; exit 1; }
  mkdir -p "$D" || exit 1
  set -a; . ~/.openai_env; set +a
  echo "START $(date '+%F %T') | $B | routers mf sw_ranking | their command, their config.example.yaml | $PAR cores"
  T0=$(date +%s)
  ( cd "$SRC" && "$ENV/bin/python3" -m routellm.evals.evaluate --routers mf sw_ranking --benchmark "$B" --config config.example.yaml --parallel "$PAR" --output "$D" ) > "$LOG" 2>&1
  RC=$?
  echo "END   $(date '+%F %T') | their evaluation command ended with exit code $RC after $(( $(date +%s) - T0 )) seconds | log: $LOG"
  echo "--- the last lines of their log:"; grep -v "it/s\]\|s/it\]" "$LOG" | tail -12
  echo "--- our measures from their stored scores:"
  ( cd "$SRC" && "$ENV/bin/python3" "$METRICS" "$B" "$D" ) 2>&1 | grep -v -i "warning"
  ;;
*) echo "say: check | install | eval mt-bench | eval mmlu | eval gsm8k"; exit 1;;
esac
