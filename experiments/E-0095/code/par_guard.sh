#!/bin/bash
# par_guard.sh: lane A (full.sh pid 608423) and lane B (pid 610986) must not run their second models (now on GPUs 0 / 7).
# SIGSTOP each full.sh now (its running child keeps going; the stopped shell cannot start the next cell); when the child
# python of the last cell it must finish (A: q35_4b awqclipstd, B: q3_4b awqonly) has exited, SIGKILL the stopped shell.
stop(){ kill -STOP $1; }
A=608423; B=610986; PA=648992; PB=651008
kill -STOP $A $B
while kill -0 $PA 2>/dev/null || kill -0 $PB 2>/dev/null; do
  kill -0 $PA 2>/dev/null || { [ -z "$da" ] && { kill -9 $A; da=1; echo "A stopped $(date +%s)"; }; }
  kill -0 $PB 2>/dev/null || { [ -z "$db" ] && { kill -9 $B; db=1; echo "B stopped $(date +%s)"; }; }
  sleep 5
done
[ -z "$da" ] && { kill -9 $A; echo "A stopped $(date +%s)"; }
[ -z "$db" ] && { kill -9 $B; echo "B stopped $(date +%s)"; }
