#!/bin/bash
# Run every timed test with and without the fixes. Finished parts are skipped.
# Needs about 200 minutes with nothing else running, or 100 if one half is done.
#
# It starts with a few conversations and stops if they don't look right. If a test
# crashes it continues from its last saved trial, and if results stop making sense
# it ends with code 3. Finished parts are skipped, so it is safe to start again.
#
#     scripts/run_timed_tests.sh [folder of recordings]
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
recordings=${1:-data/recordings}
voice=(--speech "$recordings" --languages en)
export HF_HUB_OFFLINE=1

# keep_trying <name> <command...>: run until it succeeds, unless the results look wrong
keep_trying() {
  name=$1
  shift
  for attempt in 1 2 3 4 5; do
    caffeinate -i uv run "$@" >> "logs/$name.log" 2>&1
    code=$?
    if [ $code -eq 0 ]; then
      echo "$name finished at $(date +%H:%M)"
      return
    fi
    if [ $code -eq 3 ]; then
      echo "$name $(grep STOPPED "logs/$name.log" | tail -1)"
      exit 3
    fi
    echo "$name crashed on attempt $attempt, continuing"
    pkill -9 -f "llama-omni-server.*--port 9062" # an engine left behind would block the next one
    sleep 2
  done
  echo "$name STOPPED: it crashed 5 times"
  exit 3
}

run() {
  if [ -f "results/$1/summary.json" ]; then
    echo "$1 is already done, delete results/$1 to run it again"
  else
    keep_trying "$1" "${@:2}" --out "results/$1"
  fi
}

rm -rf logs/check
keep_trying check_reply scripts/reply_delay.py --fixes --listen-for 20 --questions 5 --sample 9 --out logs/check/reply
keep_trying check_stop scripts/interruptions.py --fixes "${voice[@]}" --repeat 4 --sample 6 --out logs/check/stop
keep_trying check_ready scripts/check_ready.py logs/check/reply logs/check/stop

run interruptions_fixed scripts/interruptions.py --fixes
run interruptions_voice_fixed scripts/interruptions.py --fixes "${voice[@]}" --repeat 4
run reply_delay_fixed scripts/reply_delay.py --fixes --listen-for 20
run reply_delay_voice_fixed scripts/reply_delay.py --fixes --listen-for 20 "${voice[@]}" --repeat 3
run interruptions scripts/interruptions.py
run interruptions_voice scripts/interruptions.py "${voice[@]}" --repeat 4
run reply_delay scripts/reply_delay.py --listen-for 20
run reply_delay_voice scripts/reply_delay.py --listen-for 20 "${voice[@]}" --repeat 3
