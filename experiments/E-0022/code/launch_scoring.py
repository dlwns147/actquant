"""E-0022: launch scoring jobs (detached, through the job command), 3 configurations per job, skipping configurations whose output is complete.
    python3 code/launch_scoring.py p1        # knap7, knap13 + 40 band draws on P1 (results/p1) + the determinism repeat (results/p1_rep)
    python3 code/launch_scoring.py p2        # nominees (results/analysis/nominees.json) + their knapsacks on P2 (results/p2)
    add --dry to only print."""
import json, os, subprocess, sys
EXP = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022'; RES = EXP + '/results'; CRES = '/NAS/SJ/actquant/rloop/experiments/E-0022/results'
SEARCH = '/login2-data/leesangjun/SJ/actquant/search'; ROOT = '/login2-data/leesangjun/SJ/actquant/rloop'
KN = SEARCH + '/save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv'
phase = sys.argv[1]; dry = '--dry' in sys.argv
N_ITEMS = {'p1': sum(1 for _ in open(RES + '/panel/panel_items.jsonl')), 'p2': sum(1 for _ in open(RES + '/panel2/panel_items.jsonl'))}
import csv
def knap(i): return dict(name=f'knap{i}', arch=json.loads(next(r for r in csv.DictReader(open(KN)) if r['idx'] == str(i))['arch_json']))
def draws(b): return [dict(name=d['name'], arch=d['arch']) for d in json.load(open(f'{RES}/draws/draws_band_{b}.json'))['draws']]
def complete(sub, name, n):
    f = f'{RES}/{sub}/{name}.jsonl'; return os.path.isfile(f) and sum(1 for _ in open(f)) == n
jobs = []
if phase == 'p1':
    cfgs = [knap(7), knap(13)] + draws('5.155') + draws('5.762')
    todo = [c for c in cfgs if not complete('p1', c['name'], N_ITEMS['p1'])]
    jobs += [('p1', 'panel', todo[i:i + 3]) for i in range(0, len(todo), 3)]
    rep = draws('5.155')[0]
    if not complete('p1_rep', rep['name'], N_ITEMS['p1']): jobs.append(('p1_rep', 'panel', [rep]))
elif phase == 'p2':
    nom = json.load(open(RES + '/analysis/nominees.json'))
    allc = {c['name']: c for c in draws('5.155') + draws('5.762')}
    cfgs = [knap(int(k[4:])) for k in nom['knapsacks']] + [allc[n] for n in nom['nominees']]
    todo = [c for c in cfgs if not complete('p2', c['name'], N_ITEMS['p2'])]
    jobs += [('p2', 'panel2', todo[i:i + 3]) for i in range(0, len(todo), 3)]
os.makedirs(RES + '/cfgs', exist_ok=True)
GPU = ['--gpus', '1', '--slurm=--partition=A100-80GB', '--slurm=--qos=add_hpgpu', '--slurm=--exclude=n65,n84,n49,n80,n60']
PIP = ('export LONGBENCH_MAXLEN=16384 && pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl '
       '/NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl')
for j, (sub, panel, cs) in enumerate(jobs):
    tag = f'{sub}_' + '_'.join(c['name'] for c in cs); cf = f'{RES}/cfgs/{tag}.json'; json.dump(cs, open(cf, 'w'))
    m = 100   # ranks < 100 per task = the whole panel
    cmd = (f'{PIP} && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs {CRES}/cfgs/{tag}.json '
           f'--panel {CRES}/{panel}/panel_items.jsonl --m {m} --out {CRES}/{sub}')
    argv = ['/usr/bin/python3', '-m', 'rloop', '--root', ROOT, 'job', '--exp', 'E-0022', '--name', tag[:60]] + GPU + ['--', 'bash', '/login2-data/leesangjun/sbatch/actquant/cpu_job.sh', cmd]
    print(tag, len(cs), flush=True)
    if not dry:
        subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print(f'{len(jobs)} jobs', '(dry)' if dry else 'launched')
