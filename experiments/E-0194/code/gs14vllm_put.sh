#!/bin/bash
# copies the vLLM environment to gs14 memory (/dev/shm/aqrl_vllm; ours, remove after step 306) and the 653 items
F=/login2-data/leesangjun/.ssh/origin.conf; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; S="ssh -F $F gs02-gs14"
$S -n 'mkdir -p /dev/shm/aqrl_vllm'; tar cf - -C $D/venvs vllm | $S 'tar xf - -C /dev/shm/aqrl_vllm'; tar cf - -C $D E-0194/tasks306/items.json | $S 'tar xf - -C /SSD/actquant_rloop/e185/assets'
$S -n 'du -sh /dev/shm/aqrl_vllm; ls /SSD/actquant_rloop/e185/assets/models/q35_4b_w4awqclipstd_bf16'; echo PUT_DONE $(date)
