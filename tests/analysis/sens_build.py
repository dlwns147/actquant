# LOCAL SENSITIVITY AT THE OPERATING POINT (PROJECT.md 11-18 21:xx): 12 memory-neutral weight moves around our pick, 2 budgets x 2 models.
import json, csv, os, sys, types, copy, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); os.chdir('/home1/leesangjun/SJ/actquant/search'); sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
ATT = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj']; MLP = ['mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
for m, cf_, idxs in [('Qwen3-8B', 'qwen3', [3, 6]), ('Llama-3.1-8B-Instruct', 'llama', [1, 5])]:
    cfg = json.load(open(f'config/{cf_}.json'))[m]; SH = cfg['linear_shape']; N = {k: SH[k][0] * SH[k][1] for k in SH}
    mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
    S0 = list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv')))
    rows = []
    for si in idxs:
        s = json.loads(S0[si]['arch_json']); w0 = s['q']['w']; L = len(w0['mlp.up_proj']); th = [list(range(0, L // 3)), list(range(L // 3, 2 * L // 3)), list(range(2 * L // 3, L))]
        rng = np.random.default_rng(si); m0 = mem(s)
        def bump(w, mod, layers, d, n):   # change n eligible (mod, layer) entries by d, return count done
            el = [l for l in layers if 2 <= w[mod][l] + d <= 4]; rng.shuffle(el); done = el[:n]
            for l in done: w[mod][l] += d
            return len(done)
        moves = []
        for gname, G in (('attn', ATT), ('mlp', MLP)):      # depth moves: +1 in third t, -1 in the other thirds, per projection (memory-neutral)
            for t in range(3):
                a = copy.deepcopy(s); w = a['q']['w']; other = [l for k in range(3) if k != t for l in th[k]]
                for mod in G:
                    n = bump(w, mod, th[t], +1, 2); bump(w, mod, other, -1, n)
                moves.append((f'{gname}_up_{"EML"[t]}', a))
        for t in range(3):                                   # attention <-> MLP exchange inside third t
            for direction in ('mlp2attn', 'attn2mlp'):
                a = copy.deepcopy(s); w = a['q']['w']; d = 1 if direction == 'mlp2attn' else -1
                k = bump(w, 'mlp.up_proj', th[t], -d, 2)     # one MLP entry = N[mlp]/N[q] q/o entries
                need = k * N['mlp.up_proj']; got = 0
                for mod in ('self_attn.q_proj', 'self_attn.o_proj') * 8:
                    if got + N[mod] > need: break
                    got += N[mod] * bump(w, mod, th[t], d, 1)
                moves.append((f'{direction}_{"EML"[t]}', a))
        for nm, a in moves:
            rows.append((S0[si]['budget'], si, nm, a, mem(a) - m0))
    d = f'save/awq_table/2611182100_{m}_{T}_sens'; os.makedirs(d, exist_ok=True)
    with open(d + '/archs.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['idx', 'arch_json', 'budget', 's0_idx', 'move', 'dmem_gib'])
        for i, (b, si, nm, a, dm) in enumerate(rows): wr.writerow([i, json.dumps(a), b, si, nm, f'{dm:+.4f}'])
    print(m, len(rows), 'rows; |dmem| max', max(abs(r[4]) for r in rows).__round__(4), [(r[2], round(r[4], 3)) for r in rows[:12]])
