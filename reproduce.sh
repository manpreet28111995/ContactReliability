#!/usr/bin/env bash
# Run from the repository root. Overwrites results/ and writes figures/.
set -euo pipefail
python code/run_experiments.py config.json
python code/stats_tests.py results
python code/diagnostics.py config.json
python code/make_figures.py results figures
