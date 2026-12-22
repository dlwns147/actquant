"""mkspecsr.py [--t 3072] [--parts 1] PLAN...: specs/r_PLAN_I.json, I < parts, from the EX + RSR rows of specs/x_PLAN.json (mkspecsx.py): per text EX, NONE, ST, KV, BOTH (90 rows / parts; EX is in the batch of its text).
--parts 3 = batches of <= 35 rows: with E93_MF=36, the row limit of run190x.sh, EX and NONE can repeat the x_PLAN rows exactly (results depend on the batch size through the GEMMs).
--smoke PLAN: specs/r_smoke_0.json, first text, t 64, 256 tokens, plus the COPY row. repo root or the container cwd"""
import sys, json, os
A = next(p for p in ('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/specs/', '/SSD/actquant_rloop/E-0190/specs/') if os.path.isdir(p)); V = sys.argv[1:]


def opt(n, d):
    if n not in V: return d
    i = V.index(n); v = int(V[i + 1]); del V[i:i + 2]; return v


def make(plan, t, n_end, arms, texts=None):
    R = {(r['meta']['text'], r['meta']['arm']): r for r in json.load(open(A + f'x_{plan}.json'))['rows']}; T = list(dict.fromkeys(k[0] for k in R))[:texts]; G = []
    for x in T:
        ex, rs = R[x, 'EX'], R[x, 'RSR']; assert ex['prompt_ids'] == rs['prompt_ids'] and ex['hist'] == rs['hist'] and rs['klref'] == ex['rid'] and len(ex['hist']) >= n_end and rs['sched'] == [[1, ['rsr']]] and 1 < t < n_end - 16
        row = lambda b, arm, rid, sched: dict(b, rid=rid, hist=b['hist'][:n_end], n_end=n_end, sched=sched, meta=dict(b['meta'], arm=arm)); g = [row(ex, 'EX', ex['rid'], ex['sched']), row(rs, 'NONE', f'{x}_r_NONE', rs['sched'])]
        G.append(g + [row(rs, a, f'{x}_r_{a}', rs['sched'] + [[t, [f'restore:{a}:{ex["rid"]}:{x}_r_NONE']]]) for a in arms])
    return G


def dump(name, plan, G): rows = [r for g in G for r in g]; json.dump(dict(plan=plan, rows=rows), open(A + name, 'w')); print(name, len(rows), 'rows')


if __name__ == '__main__':
    t, parts = opt('--t', 3072), opt('--parts', 1)
    if '--smoke' in V: V.remove('--smoke'); dump('r_smoke_0.json', V[0], make(V[0], 64, 256, ('ST', 'KV', 'BOTH', 'COPY'), 1)); sys.exit()
    for p in V:
        G = make(p, t, 6144, ('ST', 'KV', 'BOTH')); assert len(G) == 18; k = -(-18 // parts)
        for i in range(parts): dump(f'r_{p}_{i}.json', p, G[i * k:(i + 1) * k])
        for f in os.listdir(A):
            if f.startswith(f'r_{p}_') and f[len(f'r_{p}_'):-5].isdigit() and int(f[len(f'r_{p}_'):-5]) >= parts: os.remove(A + f)
