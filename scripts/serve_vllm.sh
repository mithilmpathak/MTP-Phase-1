#!/usr/bin/env bash
# Start an OpenAI-compatible server. Flags below are for Kaggle "GPU T4 x2" and Qwen3-8B (AWQ 4-bit).
# T4 has no bf16, hence --dtype half. If vLLM complains about a flag, check `vllm serve --help`
# for your installed version (flag names change between releases).
vllm serve Qwen/Qwen3-8B-AWQ \
  --port 8000 \
  --tensor-parallel-size 2 \
  --dtype half \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 128 \
  --enable-prefix-caching
