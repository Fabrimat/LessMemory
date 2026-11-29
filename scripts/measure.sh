#!/usr/bin/env bash
# Measure LessMemory's resource use in an isolated temp setup.
#
#   scripts/measure.sh [path/to/lessmemory] [notes] [searches]
#
# Reports resting RSS, thread count and context switches over an idle window,
# then peak and settled RSS after a burst of writes and searches. Text search
# only unless EMBED=1 (which also starts the on-demand embedding worker).
set -euo pipefail

BIN=${1:-target/release/lessmemory}
NOTES=${2:-500}
SEARCHES=${3:-300}
IDLE=${IDLE:-30}
PORT=${PORT:-18765}
EMBED=${EMBED:-0}

BIN=$(realpath "$BIN")
WORK=$(mktemp -d)
trap 'kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; rm -rf "$WORK"' EXIT

mkdir -p "$WORK/notes"
cat > "$WORK/config.toml" <<EOF
default_project = "main"
data_dir = "$WORK/data"
[projects]
main = "$WORK/notes"
[server]
bind = "127.0.0.1:$PORT"
[embed]
enabled = $([ "$EMBED" = 1 ] && echo true || echo false)
idle_timeout_secs = 10
EOF

"$BIN" --config "$WORK/config.toml" serve 2>"$WORK/server.log" &
PID=$!
for _ in $(seq 50); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 0.1; done

field() { awk -v k="$1:" '$1==k {print $2}' "/proc/$PID/status"; }
rss_mb() { echo "scale=1; $(field VmRSS) / 1024" | bc; }
hwm_mb() { echo "scale=1; $(field VmHWM) / 1024" | bc; }
ctx() { cat /proc/$PID/task/*/status 2>/dev/null | awk '/ctxt_switches:/ {n += $2} END {print n + 0}'; }
ticks() { awk '{print $14 + $15}' "/proc/$PID/stat"; }

call() {
  curl -sf "http://127.0.0.1:$PORT/mcp" -H 'content-type: application/json' \
    -d "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"$1\",\"arguments\":$2}}" >/dev/null
}

sleep 2
c0=$(ctx); t0=$(ticks)
sleep "$IDLE"
c1=$(ctx); t1=$(ticks)
echo "idle:    rss=$(rss_mb) MB  threads=$(field Threads)  ctx_switches/${IDLE}s=$((c1 - c0))  cpu_ticks/${IDLE}s=$((t1 - t0))"

words=(alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango)
start=$(date +%s.%N)
for i in $(seq "$NOTES"); do
  w1=${words[$((i % 20))]}; w2=${words[$(((i * 7) % 20))]}
  body="## Context\\n- [decision] Use $w1 together with $w2 for case $i #ops\\n- relates_to [[Note $((i / 2))]]\\n\\n$(printf 'Some longer prose about %s and %s. ' $w1 $w2 $w1 $w2 $w1 $w2)"
  call write "{\"title\":\"Note $i\",\"folder\":\"bench/$((i % 10))\",\"content\":\"$body\",\"tags\":[\"$w1\"]}"
done
mid=$(date +%s.%N)
for i in $(seq "$SEARCHES"); do
  call search "{\"query\":\"${words[$((i % 20))]} ${words[$(((i * 3) % 20))]}\"}"
done
end=$(date +%s.%N)
echo "load:    peak_rss=$(hwm_mb) MB  rss_now=$(rss_mb) MB  writes=${NOTES} in $(echo "$mid - $start" | bc)s  searches=${SEARCHES} in $(echo "$end - $mid" | bc)s"

sleep 25  # housekeeping waits 15s of quiet, then checkpoints and trims the heap
c0=$(ctx)
sleep "$IDLE"
c1=$(ctx)
echo "settled: rss=$(rss_mb) MB  threads=$(field Threads)  ctx_switches/${IDLE}s=$((c1 - c0))"
echo "disk:    index=$(du -sh "$WORK/data" | cut -f1)  notes=$(du -sh "$WORK/notes" | cut -f1)"
