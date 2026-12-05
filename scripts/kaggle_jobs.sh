#!/usr/bin/env bash
# One entry point per Kaggle session.  Usage (from the repo root, in a Kaggle cell):
#
#   !bash scripts/kaggle_jobs.sh setup          # once per session
#   !bash scripts/kaggle_jobs.sh pilot          # ~30 min: measures step time, prints N_SCI / N_TOOL
#
# Schedule for 3 accounts (A, B, C); see docs/reproduction_plan.md §5:
#   B, now     : base                    (7B Base evals + teacher accuracy, ~2.5 h; needs no N)
#   A, evening : pilot, then e1_sdft     (7B SDFT Science, ~10 h)
#   C, evening : e2_sdft                 (7B SDFT Tool Use, ~10 h; after the pilot numbers)
#   B, evening : e1_sft ; e2_sft         (7B SFT, both tasks, ~7 h; after base finishes)
#   A, day 2   : eval_sdft e1            (~2-3 h)
#   C, day 2   : eval_sdft e2            (~2 h)
#   B, day 2   : e3_small                (1.5B + 3B Science, ~9 h)
# Current plan (2 accounts; docs/huong_dan_tai_khoan_A.md, docs/huong_dan_nguoi_2.md):
#   A night : e1_sdft            B night : night2 (GPU0 e2_sdft | GPU1 SFT x2 + E3 3B)
#   A day 2 : day2_a (SDFT Science eval)   B day 2 : day2_b (SDFT Tool + SFT x2 + Base evals)
#   B night 2 (optional): M_E3=Qwen/Qwen2.5-1.5B-Instruct e3_small
#   B re-run (20/11, after the night2 CUDA OOM): night3 (GPU0 e2_sdft from scratch | GPU1 rest of E3 3B)
#
# Pilot on Kaggle T4 (19/11): 50.6 s/example Science, 33.4 s/example Tool Use -> N_SCI=352, N_TOOL=528.
# Sub-sample sizes come from the pilot: N = 10 h * 3600 / (2 epochs * seconds per example).
# Override them without editing the file, e.g.  N_SCI=1400 bash scripts/kaggle_jobs.sh e1_sdft
# Run long jobs with "Save Version -> Save & Run All" so they continue with the browser closed
# and /kaggle/working (checkpoints, eval json) is kept as the notebook output.
# Every job is resumable: if a session dies, re-run the same command (SDFT saves every 10 steps).
set -euo pipefail

N_SCI=${N_SCI:-352}         # Science training subset (same for SFT and SDFT)
N_TOOL=${N_TOOL:-528}       # Tool Use training subset
BS=${BS:-16}                 # batch 16 keeps the step count of full data at batch 32
SEED=${SEED:-42}
M7=${M7:-Qwen/Qwen2.5-7B-Instruct}
M3=${M3:-Qwen/Qwen2.5-3B-Instruct}
M15=${M15:-Qwen/Qwen2.5-1.5B-Instruct}
CK=${CK:-/kaggle/working/checkpoints}
EV=${EV:-/kaggle/working/eval_results}
Q=(--quant_bits "${QUANT:-4}")  # training: 4-bit NF4 on one 16 GB T4; QUANT=16 on A100 / CPU smoke tests
QE=(--quant_bits "${QUANT_EVAL:-16}")  # evaluation: fp16, model split over both T4s (bnb 4-bit decoding is slow)
TRAIN_GPUS=${TRAIN_GPUS:-0}
EVAL_GPUS=${EVAL_GPUS:-0,1}
LIMIT=${LIMIT:-0.25}         # fraction of each lm-eval benchmark (T4 time budget)
# HumanEval: the chat variant. Plain `humaneval` + --apply_chat_template scored 0/41 for the 7B base
# (21/11): the chat reply is not a raw continuation of the prompt, so no completion compiles.
export WANDB_PROJECT=${WANDB_PROJECT:-sdft-continual-learning}
# Team Hugging Face mirror of the authors' data (scripts/mirror_official_data.py).
# Empty -> fall back to the official GitHub repo pinned to the same commit (identical files).
HF_DATASET_DEFAULT="Baokin/sdft-official-data"
export SDFT_HF_DATASET=${SDFT_HF_DATASET:-$HF_DATASET_DEFAULT}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

short() { basename "$1"; }
# Wait for two background jobs; on failure print the end of the job's log (traceback) right away.
wait_both() {  # pid0 log0 pid1 log1
  wait "$1" || { echo "!!! GPU0 job exited with an error, see $2" | tee -a "$EV/FAILED.txt"; tail -n 40 "$2"; }
  wait "$3" || { echo "!!! GPU1 job exited with an error or timed out, see $4" | tee -a "$EV/FAILED.txt"; tail -n 40 "$4"; }
  tail -n 5 "$2" "$4"
}
# Run a step; on failure log it and continue, so one broken evaluation does not stop a long job.
try() { "$@" || echo "!!! FAILED (exit $?): $*" | tee -a "$EV/FAILED.txt"; }

train_sdft() {  # model task n extra...
  local m=$1 t=$2 n=$3; shift 3
  CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python src/sdft_trainer.py --model_name "$m" --task "$t" --max_train "$n" --batch_size "$BS" \
    --gen_batch_size "${GEN_BS:-8}" --seed "$SEED" --max_hours "${MAX_HOURS:-11}" --output_dir "$CK" "${Q[@]}" \
    ${MAX_NEW:+--max_new_tokens "$MAX_NEW"} "$@"
}
train_sft() {   # model task n extra...
  local m=$1 t=$2 n=$3; shift 3
  CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python src/sft_baseline.py --model_name "$m" --task "$t" --max_train "$n" --batch_size "$BS" \
    --seed "$SEED" --output_dir "$CK" "${Q[@]}" "$@"
}
eval_new() {    # model task method split [checkpoint] [extra...]
  local m=$1 t=$2 meth=$3 split=$4 ck=${5:-}; shift 4; [ $# -gt 0 ] && shift
  CUDA_VISIBLE_DEVICES=$EVAL_GPUS python src/evaluate.py --model_name "$m" --task "$t" --method "$meth" --split "$split" \
    ${ck:+--checkpoint_dir "$ck"} --seed "$SEED" --output_dir "$EV" "${QE[@]}" ${EVAL_MAX:+--max_examples "$EVAL_MAX"} \
    ${EVAL_BS:+--batch_size "$EVAL_BS"} ${MAX_NEW:+--max_new_tokens "$MAX_NEW"} "$@"
}
eval_prior() {  # model name [checkpoint]
  local m=$1 name=$2 ck=${3:-}
  local margs="pretrained=$m,dtype=float16,parallelize=True"
  [ "${QUANT_EVAL:-16}" = 4 ] && margs="pretrained=$m,load_in_4bit=True,dtype=float16"
  CUDA_VISIBLE_DEVICES=$EVAL_GPUS HF_ALLOW_CODE_EVAL=1 lm_eval --model hf \
    --model_args "$margs${ck:+,peft=$ck}" \
    --tasks "${PRIOR_TASKS:-hellaswag,truthfulqa_mc2,mmlu,ifeval,winogrande,humaneval_instruct}" \
    --apply_chat_template --confirm_run_unsafe_code --batch_size auto --limit "$LIMIT" \
    --wandb_args "project=$WANDB_PROJECT,name=prior-$name,job_type=eval-prior" \
    --output_path "$EV/prior/$name"
}
# Pick the epoch with the best validation accuracy, then evaluate it on test.
best_epoch_eval() {  # model task method run_dir
  local m=$1 t=$2 meth=$3 dir=$4 best="" bestacc=-1
  local eps=("$dir"/epoch*)
  if [ "${#eps[@]}" -eq 1 ]; then   # one epoch (SFT, or SDFT stopped early): nothing to select
    best=${eps[0]}; bestacc=n/a
  else
  for e in "${eps[@]}"; do
    eval_new "$m" "$t" "$meth" val "$e" --run_name "val-$(short "$dir")-$(short "$e")"
    acc=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['metrics']['acc'])" \
          "$EV/val-$(short "$dir")-$(short "$e").json")
    if python -c "import sys;sys.exit(0 if float(sys.argv[1])>float(sys.argv[2]) else 1)" "$acc" "$bestacc"; then
      best=$e; bestacc=$acc
    fi
  done
  fi
  echo "best checkpoint: $best (val acc $bestacc)"
  echo "$best" > "$EV/best-$(short "$dir").txt"   # read by day2_b's prior-capability pass
  eval_new "$m" "$t" "$meth" test "$best" --run_name "test-$(short "$dir")-$(short "$best")"
  [ -n "${SKIP_PRIOR:-}" ] || try eval_prior "$m" "$(short "$dir")" "$best"
}

# ------------------------------- Lab 2 helpers -------------------------------
# Critique experiments on Qwen2.5-3B Science (docs/huong_dan_lab2.md). Same data subset, seed, LoRA,
# 4-bit training and schedule as the Lab 1 3B runs (SDFT: lr schedule of 2 epochs, stopped after epoch 1,
# as the Lab 1 3B SDFT run), so every Lab 2 run differs from its Lab 1 twin in one knob only.
# Runs are tagged "lab2" on W&B and named "lab2-...".
L2CK=${L2CK:-$CK/lab2}
skip_done() { [ -f "$EV/$1.json" ] || try "${@:2}"; }   # skip an evaluation whose json already exists
noise_sfx() { [ "$1" = 0 ] && echo "" || echo "_noise$1"; }   # matches the Python f"{p:g}" naming
# One training run on one GPU, then its test evaluation (and prior capabilities if PRIOR=1). Resumable:
# a finished epoch1 adapter or an existing result json is skipped, an interrupted SDFT run resumes.
lab2_run() {  # gpu method(sdft|sft) kl(forward|reverse) noise(0|0.5|1)
  local gpu=$1 meth=$2 kl=$3 p=$4 d
  if [ "$meth" = sdft ]; then
    d="$L2CK/sdft_science_$(short $M3)_n${N_SCI}_ema0.01_${kl}$(noise_sfx "$p")_s${SEED}"
    [ -d "$d/epoch1" ] || MAX_HOURS=${MAX_HOURS:-8} TRAIN_GPUS=$gpu CK=$L2CK train_sdft "$M3" science "$N_SCI" --kl_mode "$kl" --demo_noise "$p" \
      --log_both_kl --stop_after_epoch 1 --lab lab2 --run_name "lab2-$(short "$d")"
  else
    d="$L2CK/sft_science_$(short $M3)_n${N_SCI}$(noise_sfx "$p")_s${SEED}"
    [ -d "$d/epoch1" ] || TRAIN_GPUS=$gpu CK=$L2CK train_sft "$M3" science "$N_SCI" --demo_noise "$p" \
      --lab lab2 --run_name "lab2-$(short "$d")"
  fi
  [ -d "$d/epoch1" ] || { echo "!!! $(short "$d") has no epoch1 yet (time budget?): re-run this job to resume" | tee -a "$EV/FAILED.txt"; return 0; }
  local n="lab2-test-$(short "$d")-epoch1"
  EVAL_GPUS=$gpu skip_done "$n" eval_new "$M3" science "$meth" test "$d/epoch1" --lab lab2 --run_name "$n"
  if [ "${PRIOR:-0}" = 1 ]; then
    compgen -G "$EV/prior/lab2-$(short "$d")/*/results_*.json" > /dev/null \
      || EVAL_GPUS=$gpu try eval_prior "$M3" "lab2-$(short "$d")" "$d/epoch1"
  fi
}
# Two chains of lab2_run in parallel, one per T4, each with a hard timeout so the session ends (and its
# output is saved) before Kaggle's 12 h limit. A chain is a list of method:kl:noise items, run in order.
lab2_two_gpus() {  # "items for GPU 0" "items for GPU 1"    e.g.  "sdft:forward:0 sft:forward:0" "sdft:reverse:0"
  export EVAL_BS=${EVAL_BS:-48}   # batch 16 took ~2.7 h per 3B test evaluation on one T4 (Lab 1 log)
  python -c "from huggingface_hub import snapshot_download as d; d('$M3')"   # download once, no race
  local me gpu cmds items pids=() item
  me=$(readlink -f "$0")
  for gpu in 0 1; do
    cmds=""
    if [ "$gpu" = 0 ]; then items=$1; else items=$2; fi
    for item in $items; do
      cmds+="bash '$me' lab2_one $gpu ${item//:/ }; "
    done
    ${TIMEOUT_BIN:-timeout} "${CHAIN_SECONDS:-40000}" bash -c "$cmds" > "$EV/lab2_gpu$gpu.log" 2>&1 &
    pids+=($!)
    echo "GPU$gpu (pid $!): $cmds"
  done
  wait_both "${pids[0]}" "$EV/lab2_gpu0.log" "${pids[1]}" "$EV/lab2_gpu1.log"
}
# ----------------------------- end Lab 2 helpers -----------------------------

mkdir -p "$EV"
job=${1:?job name}
case "$job" in
  setup)
    pip install -q "transformers==4.57.1" "peft==0.17.1" "datasets==4.3.0" "bitsandbytes>=0.44" \
      "lm-eval[ifeval]>=0.4.8" wandb accelerate
    python -c "import torch;print(torch.__version__, torch.cuda.get_device_name(0))" ;;
  pilot)
    # 3 optimizer steps (8 prompts each) of 7B SDFT per task; step 1 is warm-up and ignored.
    mkdir -p "$EV"
    for t in science tool_use; do
      BS=8 CK="$CK/pilot" train_sdft "$M7" "$t" 24 --epochs 1 --save_every 0 \
        --run_name "pilot-sdft-7b-$t" --tags pilot 2>&1 | tee "$EV/pilot_$t.log"
    done
    python - "$EV" <<'PY'
import re, sys, math
full = {"science": 2540, "tool_use": 3844}          # official train minus the 5 % validation split
for task, var in (("science", "N_SCI"), ("tool_use", "N_TOOL")):
    steps = [float(g) + float(t) for g, t in re.findall(r"gen=(\d+)s train=(\d+)s", open(f"{sys.argv[1]}/pilot_{task}.log").read())]
    sec = sum(steps[1:]) / max(1, len(steps[1:])) / 8          # seconds per training example
    n = min(full[task], int(10 * 3600 / (2 * sec)) // 16 * 16)
    print(f"{task}: {sec:.1f} s/example -> 2 epochs of full data = {2 * full[task] * sec / 3600:.1f} h ; use {var}={n}")
PY
    ;;
  e1_sdft)      train_sdft "$M7" science "$N_SCI" ;;
  e2_sdft)      train_sdft "$M7" tool_use "$N_TOOL" ;;
  e2_sdft_e1)   train_sdft "$M7" tool_use "$N_TOOL" --stop_after_epoch 1 ;;   # used by tool_b2
  base)
    # Base model: new-task accuracy (test), teacher accuracy with the demonstration in context
    # (val, paper Section 3.2), and prior capabilities. Independent of N_SCI / N_TOOL.
    try eval_new "$M7" science base test "" --run_name "test-base-7b-science"
    try eval_new "$M7" tool_use base test "" --run_name "test-base-7b-tool"
    try eval_new "$M7" science base val "" --with_demo --run_name "teacher-$(short $M7)-science"
    try eval_new "$M7" tool_use base val "" --with_demo --run_name "teacher-$(short $M7)-tool"
    [ -n "${SKIP_PRIOR:-}" ] || try eval_prior "$M7" base-7b ;;
  e1_sft_train) train_sft "$M7" science "$N_SCI" ;;
  e2_sft_train) train_sft "$M7" tool_use "$N_TOOL" ;;
  eval_sft)
    case "${2:?e1 or e2}" in
      e1) best_epoch_eval "$M7" science sft "$CK/sft_science_$(short $M7)_n${N_SCI}_s${SEED}" ;;
      e2) best_epoch_eval "$M7" tool_use sft "$CK/sft_tool_use_$(short $M7)_n${N_TOOL}_s${SEED}" ;;
    esac ;;
  night2)
    # Two accounts only: one session, two independent jobs, one per T4.
    #   GPU 0: 7B SDFT Tool Use.   GPU 1: 7B SFT (both tasks, training only), then E3 with 3B.
    # Everything must finish before Kaggle's 12 h limit, so GPU 1 gets a hard timeout.
    python -c "from huggingface_hub import snapshot_download as d; d('$M7')"   # download once, no race
    me=$(readlink -f "$0")
    MAX_HOURS=${MAX_HOURS:-10.5} TRAIN_GPUS=0 bash "$me" e2_sdft > "$EV/gpu0_e2_sdft.log" 2>&1 &
    p0=$!
    ${TIMEOUT_BIN:-timeout} "${GPU1_SECONDS:-39000}" bash -c "
      TRAIN_GPUS=1 EVAL_GPUS=1 bash '$me' e1_sft_train
      TRAIN_GPUS=1 EVAL_GPUS=1 bash '$me' e2_sft_train
      TRAIN_GPUS=1 EVAL_GPUS=1 MAX_HOURS=6 M_E3='$M3' bash '$me' e3_small" > "$EV/gpu1_chain.log" 2>&1 &
    p1=$!
    echo "started: GPU0 pid $p0 (e2_sdft), GPU1 pid $p1 (SFT + E3); logs in $EV/gpu*.log"
    wait_both "$p0" "$EV/gpu0_e2_sdft.log" "$p1" "$EV/gpu1_chain.log" ;;
  night3)
    # Re-run of 7B SDFT Tool Use after the CUDA OOM of night2 (fixed in sdft_trainer.py), plus the
    # unfinished part of E3 (3B) on the otherwise idle GPU 1. Needs the night2 checkpoints copied
    # to $CK first (3B SFT adapter). Resumes by itself if $CK already holds a resume checkpoint.
    python -c "from huggingface_hub import snapshot_download as d; d('$M7'); d('$M3')"
    me=$(readlink -f "$0")
    MAX_HOURS=${MAX_HOURS:-10.5} TRAIN_GPUS=0 bash "$me" e2_sdft > "$EV/gpu0_e2_sdft.log" 2>&1 &
    p0=$!
    ${TIMEOUT_BIN:-timeout} "${GPU1_SECONDS:-39000}" bash -c "
      TRAIN_GPUS=1 EVAL_GPUS=1 MAX_HOURS=6 M_E3='$M3' bash '$me' e3_rest" > "$EV/gpu1_e3_rest.log" 2>&1 &
    p1=$!
    echo "started: GPU0 pid $p0 (e2_sdft), GPU1 pid $p1 (E3 rest); logs in $EV/gpu*.log"
    wait_both "$p0" "$EV/gpu0_e2_sdft.log" "$p1" "$EV/gpu1_e3_rest.log" ;;
  e3_rest)
    # E3 after base / teacher / SFT training are done: SDFT training first (checkpoint is the
    # expensive part), then the two test evaluations. Skips evaluations whose json exists.
    for m in ${M_E3:-"$M3"}; do
      sd="$CK/sdft_science_$(short $m)_n${N_SCI}_ema0.01_forward_s${SEED}"
      [ -f "$sd/DONE" ] || try train_sdft "$m" science "$N_SCI"
      for d in "$CK/sft_science_$(short $m)_n${N_SCI}_s${SEED}/epoch1" "$sd/epoch2"; do
        meth=sft; case "$d" in *sdft_*) meth=sdft ;; esac
        r="test-$(short "$(dirname "$d")")-$(short "$d")"
        [ -f "$EV/$r.json" ] || try eval_new "$m" science "$meth" test "$d" --run_name "$r"
      done
    done ;;
  check_data)
    # HF mirror must be byte-identical (after formatting) to the pinned GitHub copy.
    python - <<'PY2'
import os, sys
sys.path.insert(0, "src")
from data_loader import get_dataset
repo = os.environ.get("SDFT_HF_DATASET")
if not repo:
    sys.exit("SDFT_HF_DATASET is empty: set HF_DATASET_DEFAULT in scripts/kaggle_jobs.sh")
ok = True
for task in ("science", "tool_use"):
    hf = get_dataset(task, source="hf", hf_dataset=repo)
    gh = get_dataset(task, source="github")
    for name, a, b in zip(("train", "val", "test"), hf, gh):
        same = a == b
        ok &= same
        print(f"{task:9s} {name:5s} hf={len(a):5d} github={len(b):5d} identical={same}")
print("DATA OK" if ok else "DATA MISMATCH")
sys.exit(0 if ok else 1)
PY2
    ;;
  day2_a)       # Kin, 20/11 morning (~1.5-2 h): only the SDFT Science evaluation, to save Kin's quota
    try best_epoch_eval "$M7" science sdft "$CK/sdft_science_$(short $M7)_n${N_SCI}_ema0.01_forward_s${SEED}" ;;
  day2_b)       # second person: SDFT Tool, SFT x2, Base. New-task accuracy for all four first (the
    # main tables), prior capabilities afterwards, so a quota cut only loses the least important part.
    export EVAL_BS=${EVAL_BS:-48}   # 3x the default batch: T4 decoding is overhead-bound; OOM halves it
    runs=("tool_use sdft $CK/sdft_tool_use_$(short $M7)_n${N_TOOL}_ema0.01_forward_s${SEED}"
          "science sft $CK/sft_science_$(short $M7)_n${N_SCI}_s${SEED}"
          "tool_use sft $CK/sft_tool_use_$(short $M7)_n${N_TOOL}_s${SEED}")
    for r in "${runs[@]}"; do set -- $r; SKIP_PRIOR=1 try best_epoch_eval "$M7" "$1" "$2" "$3"; done
    SKIP_PRIOR=1 bash "$(readlink -f "$0")" base
    [ -n "${SKIP_PRIOR:-}" ] && exit 0
    try eval_prior "$M7" base-7b
    for r in "${runs[@]}"; do set -- $r
      f="$EV/best-$(short "$3").txt"; if [ -f "$f" ]; then try eval_prior "$M7" "$(short "$3")" "$(cat "$f")"; fi
    done ;;
  final_b)
    # Last GPU session of account B (21/11), after 7B SDFT Tool Use hit CUDA OOM twice (rollout
    # generation at step 16/33, no epoch saved). Evaluations only, most important first; the
    # notebook wraps this in `timeout` below the remaining quota so outputs are always saved.
    export EVAL_BS=${EVAL_BS:-48}
    sft_s="$CK/sft_science_$(short $M7)_n${N_SCI}_s${SEED}/epoch1"
    sft_t="$CK/sft_tool_use_$(short $M7)_n${N_TOOL}_s${SEED}/epoch1"
    sd3="$CK/sdft_science_$(short $M3)_n${N_SCI}_ema0.01_forward_s${SEED}/epoch1"
    done_or() { [ -f "$EV/$1.json" ] || try "${@:2}"; }   # skip evaluations that already exist
    done_or "test-$(short "$(dirname "$sft_s")")-epoch1" eval_new "$M7" science sft test "$sft_s" --run_name "test-$(short "$(dirname "$sft_s")")-epoch1"
    done_or test-base-7b-science eval_new "$M7" science base test "" --run_name test-base-7b-science
    done_or "test-$(short "$(dirname "$sft_t")")-epoch1" eval_new "$M7" tool_use sft test "$sft_t" --run_name "test-$(short "$(dirname "$sft_t")")-epoch1"
    done_or test-base-7b-tool eval_new "$M7" tool_use base test "" --run_name test-base-7b-tool
    try eval_prior "$M7" base-7b
    try eval_prior "$M7" "$(short "$(dirname "$sft_s")")" "$sft_s"
    done_or "test-$(short "$(dirname "$sd3")")-epoch1" env EVAL_GPUS=0 bash "$(readlink -f "$0")" eval_one "$M3" science sdft test "$sd3" --run_name "test-$(short "$(dirname "$sd3")")-epoch1"
    done_or "teacher-$(short $M7)-science" eval_new "$M7" science base val "" --with_demo --run_name "teacher-$(short $M7)-science"
    try eval_prior "$M7" "$(short "$(dirname "$sft_t")")" "$sft_t"
    done_or "teacher-$(short $M7)-tool" eval_new "$M7" tool_use base val "" --with_demo --run_name "teacher-$(short $M7)-tool" ;;
  tool_b2)
    # 21/11, after the weekly quota reset: finish epoch 1 of 7B SDFT Tool Use from the step-10 resume
    # checkpoint (GPU 0; rollouts in groups of GEN_BS=4, halved again on CUDA OOM; same 16 prompts per
    # optimizer step and lr schedule as before), while GPU 1 runs the single-GPU leftover. Then the
    # epoch-1 test evaluation on both GPUs, then its prior capabilities.
    me=$(readlink -f "$0")
    sd_t="$CK/sdft_tool_use_$(short $M7)_n${N_TOOL}_ema0.01_forward_s${SEED}"
    sd3="$CK/sdft_science_$(short $M3)_n${N_SCI}_ema0.01_forward_s${SEED}/epoch1"
    python -c "from huggingface_hub import snapshot_download as d; d('$M7')"
    GEN_BS=${GEN_BS:-4} MAX_HOURS=${MAX_HOURS:-8.5} TRAIN_GPUS=0 bash "$me" e2_sdft_e1 > "$EV/gpu0_tool_b2.log" 2>&1 &
    p0=$!
    if [ ! -f "$EV/test-$(short "$(dirname "$sd3")")-epoch1.json" ] && [ -d "$sd3" ]; then
      EVAL_GPUS=1 bash "$me" eval_one "$M3" science sdft test "$sd3" --run_name "test-$(short "$(dirname "$sd3")")-epoch1" \
        > "$EV/gpu1_sdft3b.log" 2>&1 || echo "!!! FAILED: 3B SDFT test, see $EV/gpu1_sdft3b.log" | tee -a "$EV/FAILED.txt"
    fi
    wait "$p0" || { echo "!!! FAILED: SDFT Tool training, see $EV/gpu0_tool_b2.log" | tee -a "$EV/FAILED.txt"; tail -n 40 "$EV/gpu0_tool_b2.log"; }
    tail -n 5 "$EV/gpu0_tool_b2.log"
    if [ -d "$sd_t/epoch1" ]; then
      try eval_new "$M7" tool_use sdft test "$sd_t/epoch1" --run_name "test-$(short "$sd_t")-epoch1"
      try eval_prior "$M7" "$(short "$sd_t")" "$sd_t/epoch1"
    fi ;;
  prior_rest)
    # 21/11: prior capabilities (and 7B teacher accuracy) that no earlier session finished, most
    # important first: 7B SDFT Science (account A's epoch 2, selected on val), then whatever is missing.
    has_prior() { compgen -G "$EV/prior/$1/*/results_*.json" > /dev/null || compgen -G "$EV/prior/$1/results_*.json" > /dev/null; }
    sd_s="$CK/sdft_science_$(short $M7)_n${N_SCI}_ema0.01_forward_s${SEED}/epoch2"
    sft_s="$CK/sft_science_$(short $M7)_n${N_SCI}_s${SEED}/epoch1"
    sft_t="$CK/sft_tool_use_$(short $M7)_n${N_TOOL}_s${SEED}/epoch1"
    has_prior "$(short "$(dirname "$sd_s")")" || try eval_prior "$M7" "$(short "$(dirname "$sd_s")")" "$sd_s"
    has_prior base-7b || try eval_prior "$M7" base-7b
    has_prior base-7b-humaneval || PRIOR_TASKS=humaneval_instruct try eval_prior "$M7" base-7b-humaneval   # base-7b ran plain humaneval
    has_prior "$(short "$(dirname "$sft_s")")" || try eval_prior "$M7" "$(short "$(dirname "$sft_s")")" "$sft_s"
    [ -f "$EV/teacher-$(short $M7)-science.json" ] || try eval_new "$M7" science base val "" --with_demo --run_name "teacher-$(short $M7)-science"
    has_prior "$(short "$(dirname "$sft_t")")" || try eval_prior "$M7" "$(short "$(dirname "$sft_t")")" "$sft_t"
    [ -f "$EV/teacher-$(short $M7)-tool.json" ] || try eval_new "$M7" tool_use base val "" --with_demo --run_name "teacher-$(short $M7)-tool" ;;
  tool_eval)
    # 21/11 evening catch-up: the epoch-1 SDFT Tool Use test and prior evaluations that tool_b2 did not
    # reach before its timeout (each one is skipped if its result is already in the inputs).
    sd_t="$CK/sdft_tool_use_$(short $M7)_n${N_TOOL}_ema0.01_forward_s${SEED}"
    [ -d "$sd_t/epoch1" ] || { echo "!!! no $sd_t/epoch1 in the inputs" | tee -a "$EV/FAILED.txt"; exit 1; }
    [ -f "$EV/test-$(short "$sd_t")-epoch1.json" ] || try eval_new "$M7" tool_use sdft test "$sd_t/epoch1" --run_name "test-$(short "$sd_t")-epoch1"
    compgen -G "$EV/prior/$(short "$sd_t")/*/results_*.json" > /dev/null || compgen -G "$EV/prior/$(short "$sd_t")/results_*.json" > /dev/null \
      || try eval_prior "$M7" "$(short "$sd_t")" "$sd_t/epoch1" ;;
  sft_sci_2ep)
    # 21/11 evening: SFT Science 7B with the same 2-epoch budget as SDFT (the main SFT run has 1 epoch), in a
    # separate folder; best epoch on val (as for SDFT), then the test set. Results go to their own run names.
    d="$CK/sft2ep"; r="$d/sft_science_$(short $M7)_n${N_SCI}_s${SEED}"
    python -c "from huggingface_hub import snapshot_download as s; s('$M7')"
    CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python src/sft_baseline.py --model_name "$M7" --task science --max_train "$N_SCI" \
      --batch_size "$BS" --seed "$SEED" --output_dir "$d" --epochs 2 "${Q[@]}"
    best=""; bestacc=-1
    for e in 1 2; do
      [ -d "$r/epoch$e" ] || continue
      try eval_new "$M7" science sft val "$r/epoch$e" --run_name "val-sft2ep-science-7b-epoch$e"
      acc=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['metrics']['acc'])" "$EV/val-sft2ep-science-7b-epoch$e.json" 2>/dev/null || echo -1)
      python -c "import sys;sys.exit(0 if float(sys.argv[1])>float(sys.argv[2]) else 1)" "$acc" "$bestacc" && { best=$e; bestacc=$acc; }
    done
    echo "SFT 2-epoch: best epoch on val = $best ($bestacc)"
    [ -n "$best" ] && try eval_new "$M7" science sft test "$r/epoch$best" --run_name "test-sft2ep-science-7b-epoch$best" ;;
  eval_one) shift; eval_new "$@" ;;   # one evaluation with the current EVAL_GPUS (used by final_b)
  e1_sft)
    train_sft "$M7" science "$N_SCI"
    best_epoch_eval "$M7" science sft "$CK/sft_science_$(short $M7)_n${N_SCI}_s${SEED}" ;;
  e2_sft)
    train_sft "$M7" tool_use "$N_TOOL"
    best_epoch_eval "$M7" tool_use sft "$CK/sft_tool_use_$(short $M7)_n${N_TOOL}_s${SEED}" ;;
  eval_sdft)
    case "${2:?e1 or e2}" in
      e1) best_epoch_eval "$M7" science sdft "$CK/sdft_science_$(short $M7)_n${N_SCI}_ema0.01_forward_s${SEED}" ;;
      e2) best_epoch_eval "$M7" tool_use sdft "$CK/sdft_tool_use_$(short $M7)_n${N_TOOL}_ema0.01_forward_s${SEED}" ;;
    esac ;;
  e3_small)
    # New-task accuracy only (prior capabilities are not needed for the scaling figure).
    for m in ${M_E3:-"$M15" "$M3"}; do
      try eval_new "$m" science base test "" --run_name "test-base-$(short $m)-science"
      try eval_new "$m" science base val "" --with_demo --run_name "teacher-$(short $m)-science"
      try train_sft "$m" science "$N_SCI"
      d="$CK/sft_science_$(short $m)_n${N_SCI}_s${SEED}"
      try eval_new "$m" science sft test "$d/epoch1" --run_name "test-$(short "$d")-epoch1"
      try train_sdft "$m" science "$N_SCI"
      d="$CK/sdft_science_$(short $m)_n${N_SCI}_ema0.01_forward_s${SEED}"
      try eval_new "$m" science sdft test "$d/epoch2" --run_name "test-$(short "$d")-epoch2"
    done ;;
  # ------------------------------- Lab 2 jobs (docs/huong_dan_lab2.md) -------------------------------
  lab2_one) shift; lab2_run "$@" ;;   # gpu method kl noise: one run + its evaluations (used by the chains)
  lab2_smoke)
    # ~20 min end-to-end check of the Lab 2 code path before the long sessions: tiny reverse-KL SDFT with
    # half of the demonstrations corrupted, the both-KL logging, the noisy teacher and the test evaluation.
    python -c "from huggingface_hub import snapshot_download as d; d('$M3')"
    BS=8 GEN_BS=8 MAX_NEW=128 CK="$CK/lab2_smoke" train_sdft "$M3" science 16 --epochs 1 --save_every 0 \
      --kl_mode reverse --demo_noise 0.5 --log_both_kl --lab lab2-smoke --run_name lab2-smoke-sdft
    EVAL_MAX=8 MAX_NEW=128 eval_new "$M3" science base val "" --with_demo --demo_noise 1 --lab lab2-smoke \
      --run_name lab2-smoke-teacher
    EVAL_MAX=8 MAX_NEW=128 eval_new "$M3" science sdft test \
      "$CK/lab2_smoke/sdft_science_$(short $M3)_n16_ema0.01_reverse_noise0.5_s${SEED}/epoch1" --lab lab2-smoke \
      --run_name lab2-smoke-test
    grep -h '"acc' "$EV"/lab2-smoke-*.json | head -n 8 ;;
  lab2_teacher)
    # E5a (inference only, ~1.5 h on 2 T4): teacher accuracy on val with p = 0 / 0.5 / 1 of the demonstrations
    # swapped for another question's. Tests the "optimality" condition of the In-Context Assumption (Sec. 3.2).
    # TEACHER_MODELS="3B" keeps only the 3B teacher (~45 min) when the GPU quota is short.
    tm="$M3 $M7"; [ "${TEACHER_MODELS:-}" = 3B ] && tm="$M3"
    export EVAL_BS=${EVAL_BS:-48}
    for m in $tm; do
      for p in 0 0.5 1; do
        n="lab2-teacher-$(short $m)-science-noise$p"
        skip_done "$n" eval_new "$m" science base val "" --with_demo --demo_noise "$p" --lab lab2 --run_name "$n"
      done
    done ;;
  lab2_e4)
    # E4 (Limitation 1, theory vs practice): SDFT trained with the forward KL of the paper's results vs the
    # reverse KL its Sec. 3.1 proof is about; both runs log both KL directions. Plus SFT for the same budget.
    export PRIOR=1; lab2_two_gpus "sdft:forward:0 sft:forward:0" "sdft:reverse:0" ;;
  lab2_e5)
    # E5b (Limitation 2, In-Context Assumption): SDFT and SFT when half / all of the demonstrations belong to
    # another question. p = 0 comes from lab2_e4.
    lab2_two_gpus "sdft:forward:1 sft:forward:1" "sdft:forward:0.5 sft:forward:0.5" ;;
  lab2_pair)
    # Short-quota variant: any two chains of method:kl:noise items, one per GPU, without prior
    # capabilities unless PRIOR=1. Example (Limitation 1 only, ~4 h):
    #   bash scripts/kaggle_jobs.sh lab2_pair "sdft:forward:0" "sdft:reverse:0"
    export PRIOR=${PRIOR:-0}; lab2_two_gpus "${2:?items for GPU 0}" "${3:?items for GPU 1}" ;;
  *) echo "unknown job: $job"; exit 1 ;;
esac
