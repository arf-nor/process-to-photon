#!/usr/bin/env bash
# Cross-sections for Fig. 2 (calibrated SiO2, 120 ML, L = 96). About 20 min on 2 cores.
# Run from the repository root after `make kmc`.
set -e
mkdir -p kmc/pruns
P="-L 96 -H 700 -ml 120 -snaps 24 -E0 0.4 -Eb 0.3 -ntr 5 -pext 1.0 -seed 11 -slice 1"
kmc/kmc $P -T 323                          -out kmc/pruns/eb50   > kmc/pruns/eb50.txt   &
kmc/kmc $P -T 523                          -out kmc/pruns/eb250  > kmc/pruns/eb250.txt
wait
kmc/kmc $P -T 323 -Eion 300 -ionratio 0.2  -out kmc/pruns/iad    > kmc/pruns/iad.txt    &
kmc/kmc $P -T 323 -thdep 30 -phidep -1     -out kmc/pruns/obl30  > kmc/pruns/obl30.txt
wait
kmc/kmc $P -T 323 -thdep 60 -phidep 0      -out kmc/pruns/obl60  > kmc/pruns/obl60.txt
echo "done: python3 paper/fig_kmc.py"
