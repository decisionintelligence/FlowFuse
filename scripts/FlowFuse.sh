#!/usr/bin/env bash
# Full-coverage FlowFuse reproduction using auto windows and mean raw-NLL.
set -euo pipefail

HYPER_PARAMS='{"window_size":50,"stride":1,"k":24,"analyze_periods":true,"num_flows":4,"coupling_num_layers":2,"use_adaptive_fusion":false}'
GPUS="${GPUS:-0}"
NUM_WORKERS="${NUM_WORKERS:-1}"
TIMEOUT="${TIMEOUT:-60000}"

run_report() {
  local report_type="$1"
  local config_path="$2"
  python ./scripts/run_benchmark.py \
    --config-path "$config_path" \
    --model-name "flowfuse.FlowFuse" \
    --model-hyper-params "$HYPER_PARAMS" \
    --gpus "$GPUS" \
    --num-workers "$NUM_WORKERS" \
    --timeout "$TIMEOUT" \
    --seed 42 \
    --save-path "$report_type/FlowFuse"
}

run_report score unfixed_detect_score_multi_config.json
run_report label unfixed_detect_label_multi_config.json
run_report score unfixed_detect_score_config.json
run_report label unfixed_detect_label_config.json
