#!/usr/bin/env bash
# Auto + raw-NLL reproduction for NASA-SMAP-new (true).
# Protocol: E=4, Lc=2, adaptive fusion disabled, seed 42, automatic windows.
set -euo pipefail

DATASET_NAME='NASA-SMAP-new'
IF_UNI='true'
SLUG='nasa_smap'
EXPECTED_SERIES=35
META="${FLOWFUSE_META:-dataset/anomaly_detect/DETECT_META.csv}"
GPUS="${GPUS:-0}"
NUM_WORKERS="${NUM_WORKERS:-1}"
TIMEOUT="${TIMEOUT:-60000}"
HYPER_PARAMS='{"window_size":50,"stride":1,"k":24,"analyze_periods":true,"num_flows":4,"coupling_num_layers":2,"use_adaptive_fusion":false}'
SCORE_CONFIG='unfixed_detect_score_config.json'
LABEL_CONFIG='unfixed_detect_label_config.json'

# Resolve series from metadata rather than passing a dataset name to --data-set-name.
# Abort before training if the metadata is missing or its coverage differs.
SERIES=()
SERIES_TEXT="$(python3 - "$META" "$DATASET_NAME" "$IF_UNI" "$EXPECTED_SERIES" <<'PY'
import csv
import sys
from pathlib import Path

metadata, dataset_name, if_uni, expected = sys.argv[1:]
path = Path(metadata)
if not path.is_file():
    raise SystemExit(f"metadata file not found: {path}")
wanted_uni = if_uni.lower() in {"true", "1", "yes"}
with path.open(newline="") as handle:
    files = [
        row["file_name"]
        for row in csv.DictReader(handle)
        if row["dataset_name"] == dataset_name
        and (row["if_univariate"].strip().upper() in {"TRUE", "1", "YES"}) == wanted_uni
    ]
if len(files) != int(expected):
    raise SystemExit(
        f"coverage mismatch for {dataset_name} ({'uni' if wanted_uni else 'multi'}): "
        f"expected {expected}, found {len(files)} in {path}"
    )
print("\n".join(files))
PY
)"
while IFS= read -r file_name; do
  SERIES+=("$file_name")
done <<< "$SERIES_TEXT"

if [[ "${#SERIES[@]}" -ne "$EXPECTED_SERIES" ]]; then
  echo "refusing to run: expected $EXPECTED_SERIES series, got ${#SERIES[@]}" >&2
  exit 1
fi

run_report() {
  local report_type="$1"
  local config_path="$2"
  echo "[$SLUG] $report_type: ${#SERIES[@]} series, auto + raw-NLL"
  python ./scripts/run_benchmark.py \
    --config-path "$config_path" \
    --data-name-list "${SERIES[@]}" \
    --model-name "flowfuse.FlowFuse" \
    --model-hyper-params "$HYPER_PARAMS" \
    --gpus "$GPUS" \
    --num-workers "$NUM_WORKERS" \
    --timeout "$TIMEOUT" \
    --seed 42 \
    --save-path "$report_type/flowfuse/$SLUG"
}

# Run sequentially to keep score and label artifacts isolated and avoid GPU overcommit.
run_report score "$SCORE_CONFIG"
run_report label "$LABEL_CONFIG"
