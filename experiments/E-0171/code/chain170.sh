#!/bin/bash
# chain170.sh GPU : wait for the GPU to show < 100 MiB, start within 60 s, then run the stage scripts listed in stages/queue.txt one after the other while HOLDING the GPU (a tiny CUDA process between stages);
# stops when stages/release exists (or a stage line "RELEASE"), writes the release line.  Inside aqrl_main.
G=$1; X=/SSD/actquant_rloop/E-0171; cd $X; mkdir -p stages out; touch stages/queue.txt; : > stages/done.txt
while true; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] && break; sleep 5; done
echo "$(date -u +%FT%T) got GPU $G" >> out/chain.log
while true; do
  [ -f stages/release ] && break
  nxt=$(grep -vxFf stages/done.txt stages/queue.txt | head -1)
  if [ -z "$nxt" ]; then CUDA_VISIBLE_DEVICES=$G python3 -c "
import torch,time; torch.zeros(1).cuda(); time.sleep(4)" ; continue; fi
  echo "$(date -u +%FT%T) stage $nxt" >> out/chain.log
  CUDA_VISIBLE_DEVICES=$G bash stages/$nxt > out/stage_$nxt.log 2>&1; echo "$nxt" >> stages/done.txt
  echo "$(date -u +%FT%T) end $nxt rc=$?" >> out/chain.log
done
echo "$(date -u +%FT%T) released GPU $G" >> out/chain.log
