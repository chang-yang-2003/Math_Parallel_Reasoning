#!/usr/bin/env bash
# Snapshot key metrics from five_rounds training log and write a markdown report.
# Usage: analyze_five_rounds.sh <pipeline_log> <out_dir>
set -uo pipefail

LOG="${1:?log path required}"
OUT="${2:?out dir required}"
mkdir -p "$OUT"
STAMP="$(date +%Y%m%d_%H%M%S)"
REPORT="$OUT/${STAMP}.md"
LATEST="$OUT/latest.md"

{
  echo "# five_rounds snapshot @ $(date)"
  echo ""
  echo "Log: \`$LOG\`"
  echo ""

  echo "## Latest pipeline events"
  echo '```'
  grep -aE 'Round [0-9]+ completed|Running:|Wrote .* results|Patched lora_alpha|Saved round artifacts|FIVE_EXIT|Traceback|Error|OOM' "$LOG" 2>/dev/null | tail -10
  echo '```'
  echo ""

  echo "## Latest GRPO step"
  LAST_STEP="$(grep -aoE 'step:[0-9]+ -' "$LOG" | tail -1)"
  echo "- $LAST_STEP"
  LAST_METRICS="$(grep -aoE 'step:[0-9]+ -.*timing_s/step:[^ ]+' "$LOG" | tail -1)"
  if [[ -n "$LAST_METRICS" ]]; then
    echo '```'
    echo "$LAST_METRICS" | tr ' ' '\n' | grep -E 'step:|critic/score/|actor/grad_norm:|actor/loss:|actor/kl_loss:|training/global_step|timing_s/step|timing_s/update_actor|timing_s/gen|perf/throughput'
    echo '```'
  fi
  echo ""

  echo "## Round completion timeline"
  echo '```'
  grep -aE 'Round [0-9]+ completed' "$LOG" 2>/dev/null | tail -10
  echo '```'
  echo ""

  echo "## Per-round summary files (if present)"
  for d in /root/autodl-tmp/PR_SFT_F/outputs/round_*/; do
    [[ -d "$d" ]] || continue
    n=$(basename "$d")
    s="${d}round_summary.json"
    if [[ -f "$s" ]]; then
      echo "- **$n**: $(cat "$s" | tr -d '\n' | head -c 200)..."
    else
      echo "- $n: (in progress, no summary yet)"
    fi
  done
  echo ""

  echo "## Latest round hard_check stats"
  LATEST_HC="$(ls -t /root/autodl-tmp/PR_SFT_F/outputs/round_*/runtime/planner_hard_checks.jsonl 2>/dev/null | head -1)"
  if [[ -n "$LATEST_HC" ]]; then
    echo "- file: \`$LATEST_HC\`"
    TOTAL=$(wc -l < "$LATEST_HC")
    FATAL=$(grep -c '"fatal": 1' "$LATEST_HC" 2>/dev/null || echo 0)
    echo "- total=$TOTAL  fatal=$FATAL"
  else
    echo "- no hard_checks written yet"
  fi
  echo ""

  echo "## Latest solver summary_source distribution"
  LATEST_BR="$(ls -t /root/autodl-tmp/PR_SFT_F/outputs/round_*/runtime/branch_results.jsonl 2>/dev/null | head -1)"
  if [[ -n "$LATEST_BR" ]]; then
    echo "- file: \`$LATEST_BR\`"
    echo '```'
    python3 - <<PY 2>/dev/null || echo "(python analysis failed)"
import json
from collections import Counter
rows = []
with open("$LATEST_BR") as f:
    for line in f:
        try: rows.append(json.loads(line))
        except Exception: pass
ss = Counter(r.get("summary_source") for r in rows)
at = Counter(r.get("solver_attempts") for r in rows)
print(f"total branches: {len(rows)}")
print(f"summary_source: {dict(ss)}")
print(f"solver_attempts: {dict(at)}")
if rows:
    lens = sorted(len(r.get("branch_summary") or "") for r in rows)
    flens = sorted(len(r.get("branch_output_text") or "") for r in rows)
    def q(a): return f"min={a[0]} med={a[len(a)//2]} max={a[-1]}"
    print(f"summary_len: {q(lens)}")
    print(f"full_output_len: {q(flens)}")
    tot_s = sum(lens); tot_f = sum(flens)
    if tot_f: print(f"compression: {tot_s/tot_f:.2%}")
PY
    echo '```'
  else
    echo "- no branch_results written yet"
  fi
  echo ""

  echo "## Disk usage"
  df -h /root/autodl-tmp / 2>/dev/null | awk 'NR==1||/md0|overlay/'
  echo ""
  echo "## outputs/round_* sizes"
  du -sh /root/autodl-tmp/PR_SFT_F/outputs/round_*/ 2>/dev/null | head
  echo ""
  echo "## GPU"
  echo '```'
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null
  echo '```'
  echo ""

  echo "## tmux sessions"
  echo '```'
  tmux ls 2>/dev/null || echo "no tmux"
  echo '```'
  echo ""

  echo "## Recent errors (non-benign)"
  echo '```'
  grep -aE 'Traceback|^Error|RuntimeError|OutOfMemory|HTTP 4|HTTP 5|Killed' "$LOG" 2>/dev/null \
    | grep -v 'DataLoader.*killed' \
    | grep -v 'Exception ignored' \
    | tail -5
  echo '```'
} > "$REPORT"

# maintain latest.md pointer
ln -sf "$REPORT" "$LATEST"
echo "wrote $REPORT"
