"""quick look at a br184 output: per row, tokens equal to the history after t_b (first mismatch), forced-window stats (mean log p(hist token), mean KL to ref, max log p(</think>))."""
import json, sys, numpy as np
P = {h['hid']: h for h in json.load(open('/SSD/actquant_rloop/E-0184/results/panel184.json'))}
rows = [json.loads(l) for l in open(sys.argv[1])]
byr = {r['rid']: r for r in rows}
for r in rows:
    h = P[r['meta']['hid']]['hist']; t = r['t_b']; g = r['gen']
    fm = next((i for i in range(t, min(len(g), len(h))) if g[i] != h[i]), None)
    st = np.array(r['st']) if r['st'] else np.zeros((0, 5)); o = t - r['stat_from']
    w = st[o:]
    print(f"{r['rid']:14s} {r['kind']} {r['after']:6s} {','.join(r['actions'])[:28]:28s} n={len(g):5d} stop={int(r['stopped'])} first_mismatch={fm} "
          f"lp_tok={w[:,0].mean():.3f} kl={w[:,4].mean():.4f} kl1={w[0,4] if len(w) else 0:.4f} maxlpTE={w[:,1].max():.2f} ent={w[:,3].mean():.3f}")
for a, b in [(x['rid'], x['rid'][:-1] + 'b') for x in rows if x['rid'].endswith('Oa')]:
    A, B = byr[a], byr[b]; print('twins', a, 'gen equal', A['gen'] == B['gen'], 'stats equal', A['st'] == B['st'])
