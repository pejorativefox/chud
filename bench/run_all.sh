#!/usr/bin/env bash
# Full benchmark campaign in priority order (GPU). Results append to
# ~/.cache/chud-bench/results.jsonl; finished runs are skipped on restart.
set -uo pipefail
cd "$(dirname "$0")/.."
H="python3 bench/history.py"

$H history --profiles iq2-128k --reps 1 --yes
$H history --profiles exl3-256k exl3-128k --reps 1 --yes
$H history --profiles iq2-256k iq3-256k --reps 1 --yes
$H report
