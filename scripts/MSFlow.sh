python ./scripts/run_benchmark.py --config-path "unfixed_detect_score_multi_config.json" --model-name "flowfuse.FlowFuse"  --model-hyper-params '{}' --gpus 0 --num-workers 1 --timeout 60000 --save-path "score/FlowFuse" &

python ./scripts/run_benchmark.py --config-path "unfixed_detect_score_multi_config.json" --model-name "flowfuse.FlowFuse"  --model-hyper-params '{}' --gpus 0 --num-workers 1 --timeout 60000 --save-path "label/FlowFuse" &

python ./scripts/run_benchmark.py --config-path "unfixed_detect_score_config.json" --model-name "flowfuse.FlowFuse"  --model-hyper-params '{}' --gpus 0 --num-workers 1 --timeout 60000 --save-path "score/FlowFuse" &

python ./scripts/run_benchmark.py --config-path "unfixed_detect_score_config.json" --model-name "flowfuse.FlowFuse"  --model-hyper-params '{}' --gpus 0 --num-workers 1 --timeout 60000 --save-path "label/FlowFuse" &

