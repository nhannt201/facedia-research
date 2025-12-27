#!/usr/bin/env bash
# Monitor training log and GPU periodically.
# Usage: ./scripts/monitor_training.sh --log training/yolov8m_safe50.log --interval 600

set -euo pipefail
INTERVAL=600
LINES=20
SEARCH_LINES=500
LOG=training/yolov8m_safe50.log
MONLOG=training/monitor_yolov8m_safe50.log
ALERTS=training/monitor_alerts.txt
PATTERN='nan|NaN|inf|Inf|Invalid|Invalid SOS|corrupt|Terminated|Traceback|RuntimeError' 

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --log) LOG="$2"; shift 2;;
    --interval) INTERVAL="$2"; shift 2;;
    --lines) LINES="$2"; shift 2;;
    --search-lines) SEARCH_LINES="$2"; shift 2;;
    *) shift;;
  esac
done

mkdir -p "$(dirname "$MONLOG")"

echo "Starting monitor for $LOG (interval=${INTERVAL}s) at $(date --iso-8601=seconds)" >> "$MONLOG"

while true; do
  ts=$(date --iso-8601=seconds)
  echo "\n=== $ts ===" >> "$MONLOG"
  if [[ -f "$LOG" ]]; then
    tail -n "$LINES" "$LOG" >> "$MONLOG" 2>&1 || echo "tail failed" >> "$MONLOG"
  else
    echo "Log $LOG not found" >> "$MONLOG"
  fi
  echo "--- GPU snapshot ---" >> "$MONLOG"
  nvidia-smi >> "$MONLOG" 2>&1 || echo "nvidia-smi not available" >> "$MONLOG"

  # check for problem patterns in recent logs
  if [[ -f "$LOG" ]] && tail -n "$SEARCH_LINES" "$LOG" | grep -Eiq "$PATTERN"; then
    echo "$ts ALERT: pattern detected in $LOG" >> "$MONLOG"
    tail -n "$SEARCH_LINES" "$LOG" | grep -E -n "$PATTERN" >> "$MONLOG" || true
    echo "$ts" >> "$ALERTS"
  fi

  sleep "$INTERVAL"
done
