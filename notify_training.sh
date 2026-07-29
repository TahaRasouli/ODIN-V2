#!/bin/bash
# Watches a train.py run and pushes ntfy.sh notifications on:
#   - each completed epoch (with the Overall Metrics line)
#   - the training process dying (crash, OOM, manual stop, or clean completion)
#
# Usage:
#   ./notify_training.sh <log_file> <ntfy_topic> [train_pid]
#
# If train_pid is omitted, the script tries to auto-detect a running `train.py` process
# and just monitors the log for epoch summaries without crash detection.
set -u

LOG_FILE="${1:?Usage: $0 <log_file> <ntfy_topic> [train_pid]}"
NTFY_TOPIC="${2:?Usage: $0 <log_file> <ntfy_topic> [train_pid]}"
TRAIN_PID="${3:-}"
NTFY_URL="https://ntfy.sh/${NTFY_TOPIC}"
POLL_INTERVAL=60

notify() {
    local title="$1" msg="$2" priority="${3:-default}" tags="${4:-}"
    curl -s -H "Title: ${title}" -H "Priority: ${priority}" ${tags:+-H "Tags: ${tags}"} \
        -d "${msg}" "${NTFY_URL}" > /dev/null
}

if [ -z "$TRAIN_PID" ]; then
    TRAIN_PID=$(pgrep -f "python3 train.py" | head -1)
fi

if [ -n "$TRAIN_PID" ] && kill -0 "$TRAIN_PID" 2>/dev/null; then
    echo "Watching train.py PID $TRAIN_PID, log $LOG_FILE, notifying topic $NTFY_TOPIC"
    notify "ODIN-V2 training" "Monitor started, watching PID ${TRAIN_PID}" "low"
else
    echo "WARNING: no running train.py PID found/given -- will only watch the log for new epoch summaries, not crash-detect"
    TRAIN_PID=""
fi

n_epochs_seen=0

while true; do
    sleep "$POLL_INTERVAL"

    # New epoch summaries since last check
    total_epochs=$(grep -c "Overall Metrics" "$LOG_FILE" 2>/dev/null || echo 0)
    if [ "$total_epochs" -gt "$n_epochs_seen" ]; then
        latest=$(grep "Overall Metrics" "$LOG_FILE" | tail -1)
        epoch_num=$(grep -o "Epoch [0-9]* Summary" "$LOG_FILE" | tail -1)
        notify "ODIN-V2: ${epoch_num}" "${latest}" "default"
        n_epochs_seen="$total_epochs"
    fi

    # Crash/termination detection (only if we have a real PID to watch)
    if [ -n "$TRAIN_PID" ] && ! kill -0 "$TRAIN_PID" 2>/dev/null; then
        tail_ctx=$(tail -c 500 "$LOG_FILE" 2>/dev/null | tr -d '\000')
        if grep -q "Trainer.fit\` stopped: \`max_epochs" "$LOG_FILE" 2>/dev/null; then
            notify "ODIN-V2 training FINISHED" "Reached max_epochs, process exited cleanly." "high" "white_check_mark"
        else
            notify "ODIN-V2 training STOPPED" "PID ${TRAIN_PID} is no longer running (crash, OOM, or manual stop). Last log output: ${tail_ctx}" "urgent" "warning"
        fi
        break
    fi

    # If we never had a PID, stop watching once the log goes quiet for a long time (file
    # not modified in 30 min) rather than looping forever with no way to detect completion.
    if [ -z "$TRAIN_PID" ]; then
        if [ -n "$(find "$LOG_FILE" -mmin +30 2>/dev/null)" ]; then
            notify "ODIN-V2 monitor stopping" "No PID was given and the log hasn't updated in 30+ minutes -- stopping monitor (unknown if training finished or died)." "default"
            break
        fi
    fi
done
