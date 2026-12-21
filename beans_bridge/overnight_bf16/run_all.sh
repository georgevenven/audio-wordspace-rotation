#!/usr/bin/env bash
set -euo pipefail

DIR="/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/overnight_bf16"
LOCK="/tmp/beans_bridge_gpu.lock"
PY="/home/george-vengrovski/anaconda3/envs/tweetybert/bin/python"

cd "$DIR"
mkdir -p phase1 phase2 logs

echo "=== [$(date -u +%FT%TZ)] STEP 0: Prep 35-word TTS Capacity HuBERT Acoustics ==="
flock "$LOCK" "$PY" prep_tts_capacity.py

echo "=== [$(date -u +%FT%TZ)] PHASE 1: Four Classic bf16 Models (Runs 1, 3, 4) ==="
PHASE1_MODELS=(
  "qwen25_7b|Qwen/Qwen2.5-7B-Instruct|16"
  "llama31_8b|NousResearch/Meta-Llama-3.1-8B-Instruct|16"
  "mistral_7b|mistralai/Mistral-7B-Instruct-v0.3|16"
  "gemma2_9b|unsloth/gemma-2-9b-it|8"
)

for entry in "${PHASE1_MODELS[@]}"; do
  IFS='|' read -r tag model bs <<< "$entry"
  echo "--- [$(date -u +%FT%TZ)] Phase 1: $tag ($model, bs=$bs) ---"
  flock "$LOCK" "$PY" run_phase1_model.py --tag "$tag" --model "$model" --batch-size "$bs"
  rm -rf "$DIR/_hf_cache"
  df -h "$DIR" | tail -n 1
done

echo "=== [$(date -u +%FT%TZ)] PHASE 2: Scaling Law (0.5B->7B) & Base vs. Instruct (Run 2) ==="
PHASE2_MODELS=(
  "qwen25_05b_it|Qwen/Qwen2.5-0.5B-Instruct|32|0"
  "qwen25_15b_it|Qwen/Qwen2.5-1.5B-Instruct|32|0"
  "qwen25_3b_it|Qwen/Qwen2.5-3B-Instruct|16|0"
  "qwen25_7b_base|Qwen/Qwen2.5-7B|16|1"
  "llama31_8b_base|NousResearch/Meta-Llama-3.1-8B|16|1"
)

for entry in "${PHASE2_MODELS[@]}"; do
  IFS='|' read -r tag model bs is_base <<< "$entry"
  echo "--- [$(date -u +%FT%TZ)] Phase 2: $tag ($model, bs=$bs, base=$is_base) ---"
  if [ "$is_base" = "1" ]; then
    flock "$LOCK" "$PY" run_phase2_model.py --tag "$tag" --model "$model" --batch-size "$bs" --is-base
  else
    flock "$LOCK" "$PY" run_phase2_model.py --tag "$tag" --model "$model" --batch-size "$bs"
  fi
  rm -rf "$DIR/_hf_cache"
  df -h "$DIR" | tail -n 1
done

echo "=== [$(date -u +%FT%TZ)] FINAL AGGREGATION & CLEANUP ==="
"$PY" aggregate_report.py
rm -rf "$DIR/_hf_cache"
echo "=== [$(date -u +%FT%TZ)] ALL DONE ==="
df -h "$DIR"
