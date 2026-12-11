#!/bin/bash
# E-0036 full run: 16 docs, all 36 layers, parity at (2-bit, depth 32) and (3-bit, depth 64) on doc 0
cd /login2-data/leesangjun/SJ/actquant/rloop
/usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0036 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_noise_probe.py --n_doc 16 --parity --out save/rloop/T18_noise.npz"
