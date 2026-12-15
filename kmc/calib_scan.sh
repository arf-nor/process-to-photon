#!/bin/bash
# args: Eb list via env; prints Eb E0 T rho sigma seconds
for Eb in $EBS; do for E0 in $E0S; do for T in 323 523; do
 s=$(date +%s.%N)
 r=$(timeout 90 ./kmc -L 64 -H 300 -ml 30 -snaps 1 -T $T -E0 $E0 -Eb $Eb -ntr 5 -seed 3 -out runs/cs_$$ | tail -1)
 echo "$Eb $E0 $T ${r:-TIMEOUT} $(echo "$(date +%s.%N)-$s"|bc)"
done; done; done
