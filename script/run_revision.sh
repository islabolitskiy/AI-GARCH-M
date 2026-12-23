#!/bin/sh
set -e
cd "$(dirname "$0")"
gcc -O3 -shared -fPIC -o libcore.so core.c -lm
mkdir -p results
# The original panel bootstrap for GARCH did not retain the coefficient signs.
python3 10_panel_bootstrap.py garch 499
python3 12_downside.py 999
python3 12_downside.py 999 gjr_first gjr_asym gjr_both
python3 13_reversal.py
python3 14_checks.py
python3 09_tables.py
python3 15_tables.py
python3 17_reversal_checks.py
python3 18_joint_reversal.py
python3 19_joint_table.py
python3 16_verify.py
