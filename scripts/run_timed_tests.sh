#!/bin/bash
# Run every timed test with and without the fixes. Needs about 1.5 hours with
# nothing else running. If a test crashes, it continues from its last saved trial.
#
#     scripts/run_timed_tests.sh [folder of recordings]
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
recordings=${1:-data/recordings}

run() {
  name=$1
  shift
  if [ -f "results/$name/summary.json" ]; then
    echo "$name is already done, delete results/$name to run it again"
    return
  fi
  for attempt in 1 2 3 4 5; do
    caffeinate -i uv run "$@" --out "results/$name" >> "logs/$name.log" 2>&1
    code=$?
    [ $code -eq 0 ] && break
    if [ $code -eq 3 ]; then # the results looked wrong, so don't spend more time on them
      echo "$name $(grep STOPPED "logs/$name.log" | tail -1)"
      exit 3
    fi
    echo "$name crashed on attempt $attempt, continuing"
    pkill -9 -f "llama-omni-server.*--port 9062" # an engine left behind would block the next one
    sleep 2
  done
  echo "$name finished at $(date +%H:%M)"
}

run interruptions_fixed scripts/interruptions.py --fixes
run reply_delay_fixed scripts/reply_delay.py --fixes
if [ -d "$recordings" ]; then
  run interruptions_voice scripts/interruptions.py --speech "$recordings" --languages en --repeat 4
  run interruptions_voice_fixed scripts/interruptions.py --speech "$recordings" --languages en --repeat 4 --fixes
  run reply_delay_voice_fixed scripts/reply_delay.py --speech "$recordings" --languages en --repeat 3 --fixes
fi
