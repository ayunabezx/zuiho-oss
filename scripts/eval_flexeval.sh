#!/usr/bin/env bash
# Official flexeval v0.18.3 zero-contamination evaluation script for ZUIHO models.
set -euo pipefail

MODEL_PATH="${1:?Usage: bash scripts/eval_flexeval.sh <MODEL_PATH_OR_HF_REPO>}"
OUT_DIR="${2:-./eval_results}"

mkdir -p "${OUT_DIR}"

echo "[1/2] Evaluating XWinograd-JA (959 items, FP32, 0-shot)..."
flexeval_lm \
  --language_model HuggingFaceLM \
  --language_model.model "${MODEL_PATH}" \
  --language_model.model_kwargs '{"trust_remote_code": true, "torch_dtype": "float32"}' \
  --language_model.tokenizer_kwargs '{"trust_remote_code": true}' \
  --eval_setup xwinograd_ja \
  --eval_setup.batch_size 8 \
  --save_dir "${OUT_DIR}/xwinograd_ja"

echo "[2/2] Evaluating JCommonsenseQA (1,119 items, FP32, 0-shot)..."
flexeval_lm \
  --language_model HuggingFaceLM \
  --language_model.model "${MODEL_PATH}" \
  --language_model.model_kwargs '{"trust_remote_code": true, "torch_dtype": "float32"}' \
  --language_model.tokenizer_kwargs '{"trust_remote_code": true}' \
  --eval_setup jcommonsenseqa_mc \
  --eval_setup.batch_size 8 \
  --save_dir "${OUT_DIR}/jcommonsenseqa_mc"

echo "Done! Results saved under ${OUT_DIR}"
