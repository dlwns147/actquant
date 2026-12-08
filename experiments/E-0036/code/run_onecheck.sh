#!/bin/bash
# E-0036 one-item check (1 doc, layers 0 17 35, parity), from the rloop root
cd /home1/leesangjun/SJ/actquant/rloop
/usr/bin/python3 -m rloop --root /home1/leesangjun/SJ/actquant/rloop job --exp E-0036 -- bash /home1/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_noise_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_noise_onecheck.npz"
