"""Write code/launch_full.sh: every eligible config on bundles 0-128 (s0le gate budgets and FP16: 32-128, reusing the gate's 0-32)."""
import json
m = json.load(open('results/manifest.json'))
GATE = {('s0le', '4.548'), ('s0le', '5.155'), ('s0le', '5.762')}
PIP = 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl'
J = '/usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0032 --'
lines = ['#!/bin/bash', 'cd /login2-data/leesangjun/SJ/actquant/rloop']
def job(args): lines.append(f'nohup setsid {J} bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "{PIP} && python3 -u tests/rloop/t17_passage_order.py {args} --seed 95 --out experiments/E-0032/results/full" > /dev/null 2>&1 &')
job('--arm fp16 --budget fp16 --start 32 --end 128')
for e in m['eligible']:
    if (e['arm'], e['budget']) in GATE and e['dir'].endswith('_s0le'): job(f"--arm s0le --budget {e['budget']} --start 32 --end 128")
    else: job(f"--arm {e['arm']} --budget {e['budget']} --dir {e['dir']} --idx {e['idx']} --start 0 --end 128")
open('code/launch_full.sh', 'w').write('\n'.join(lines) + '\n'); print(len(lines) - 2, 'jobs')
