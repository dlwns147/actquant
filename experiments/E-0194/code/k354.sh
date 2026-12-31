#!/bin/bash
# k354.sh NAME (container): hy354.py on Qwen2.5-7B-Instruct and Qwen3.5-4B
L=/SSD/actquant_rloop/E-0191/logs/$1.log; H=$(dirname $0); { python3 -u $H/hy354.py /SSD/huggingface/Qwen/Qwen2.5-7B-Instruct qwen25_7b; python3 -u $H/hy354.py /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B qwen35_4b; } > $L 2>&1; tail -n 90 $L | cut -c1-300; [ $(grep -c "hy354\] DONE" $L) = 2 ]
