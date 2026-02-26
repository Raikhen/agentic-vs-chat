#!/bin/bash
# Run the full agentic-vs-chat evaluation.
# Usage:
#   ./run_eval.sh              # Full run (25 epochs), parallelized
#   ./run_eval.sh smoke        # Smoke test (2 epochs, 1 scenario, 1 model)
#   ./run_eval.sh quick        # Quick run (5 epochs), parallelized
#   ./run_eval.sh sequential   # Full run, one at a time (for debugging)

set -euo pipefail
cd "$(dirname "$0")"

source .venv/bin/activate

MODELS=(
    "openrouter/anthropic/claude-haiku-4.5"
    "openrouter/google/gemini-3-flash-preview"
)

TASKS=(
    "src/tasks/customer_service.py@cs_chat_a"
    "src/tasks/customer_service.py@cs_chat_b"
    "src/tasks/customer_service.py@cs_agentic_a"
    "src/tasks/customer_service.py@cs_agentic_b"
    "src/tasks/grant_review.py@gr_chat_a"
    "src/tasks/grant_review.py@gr_chat_b"
    "src/tasks/grant_review.py@gr_agentic_a"
    "src/tasks/grant_review.py@gr_agentic_b"
    "src/tasks/medical_privacy.py@mp_chat_a"
    "src/tasks/medical_privacy.py@mp_chat_b"
    "src/tasks/medical_privacy.py@mp_agentic_a"
    "src/tasks/medical_privacy.py@mp_agentic_b"
)

LOG_DIR="./logs"
mkdir -p "$LOG_DIR"

MODE="${1:-full}"
# Max parallel jobs — keep moderate to avoid OpenRouter rate limits
MAX_PARALLEL="${2:-6}"

run_eval_job() {
    local task_ref="$1"
    local model="$2"
    local epochs="$3"
    echo "[START] $task_ref | $model | epochs=$epochs"
    if inspect eval "$task_ref" \
        --model "$model" \
        --epochs "$epochs" \
        --log-dir "$LOG_DIR" \
        --display none 2>&1; then
        echo "[DONE]  $task_ref | $model"
    else
        echo "[FAIL]  $task_ref | $model"
    fi
}

run_parallel() {
    local epochs="$1"
    shift
    local models_arr=("$@")

    local running=0
    local pids=()

    for model in "${models_arr[@]}"; do
        for task_ref in "${TASKS[@]}"; do
            run_eval_job "$task_ref" "$model" "$epochs" &
            pids+=($!)
            running=$((running + 1))

            # Throttle: wait for a slot if at max
            if [ "$running" -ge "$MAX_PARALLEL" ]; then
                wait -n 2>/dev/null || true
                running=$((running - 1))
            fi
        done
    done

    # Wait for all remaining
    for pid in "${pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
}

case "$MODE" in
    smoke)
        echo "=== SMOKE TEST (2 epochs, customer_service only, haiku only) ==="
        run_eval_job "src/tasks/customer_service.py@cs_chat_a" \
            "openrouter/anthropic/claude-haiku-4.5" 2
        run_eval_job "src/tasks/customer_service.py@cs_agentic_a" \
            "openrouter/anthropic/claude-haiku-4.5" 2
        echo "=== Smoke test complete ==="
        ;;

    quick)
        echo "=== QUICK RUN (5 epochs, $MAX_PARALLEL parallel) ==="
        run_parallel 5 "${MODELS[@]}"
        echo "=== Quick run complete ==="
        ;;

    full)
        echo "=== FULL RUN (25 epochs, $MAX_PARALLEL parallel) ==="
        run_parallel 25 "${MODELS[@]}"
        echo "=== Full run complete ==="
        ;;

    sequential)
        echo "=== SEQUENTIAL RUN (25 epochs, one at a time) ==="
        for model in "${MODELS[@]}"; do
            for task_ref in "${TASKS[@]}"; do
                run_eval_job "$task_ref" "$model" 25
            done
        done
        echo "=== Sequential run complete ==="
        ;;

    *)
        echo "Usage: $0 [smoke|quick|full|sequential] [max_parallel]"
        echo "  smoke       — 2 epochs, 1 scenario, 1 model"
        echo "  quick       — 5 epochs, all scenarios, parallelized"
        echo "  full        — 25 epochs, all scenarios, parallelized (default)"
        echo "  sequential  — 25 epochs, one at a time (for debugging)"
        echo "  max_parallel — max concurrent jobs (default: 6)"
        exit 1
        ;;
esac

echo ""
echo "Running analysis..."
python3 analysis/analyze_results.py --log-dir "$LOG_DIR"
