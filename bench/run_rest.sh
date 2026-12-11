#!/usr/bin/env bash
# Milestone commits for the remaining profiles, 2 repeats each (best of 2 in the report).
# Commits that only touch docs, profilers, the dashboard, server code, or features
# that were off by default are left out; their neighbours carry the same speed.
set -uo pipefail
cd "$(dirname "$0")/.."
H="python3 bench/history.py"
MILESTONES="fa07913 9e1873c 97f7810 5a11623 a037abc b7c8ca5 92f431d e4fe6fd f0bfb34 1b73af3 09adc88
            12a2389 961cb95 fa581cf 9cdc880 c8b740c 6c43215 6270e5b 71a6110 2c56f13 67b1e4d d7fc4cd"

# the four pre-MTP commits failed on --mtp in the first pass; rerun them without it
$H history --profiles iq2-128k --commits 2b128c5 0091e7b b18ed9a 2f00a96 --reps 1 --yes
$H history --profiles exl3-256k exl3-128k iq2-256k iq3-256k --commits $MILESTONES --reps 2 --yes
$H report
