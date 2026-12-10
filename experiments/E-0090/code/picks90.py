"""E-0090 phase B picks: python picks90.py <calib.json> <dest dir>. Tiers and payloads by finalize90.payload (E-0084 formula, batch 1, peak
length p + 32768, p = longest prompt of the 200 items). T_3 = uniform KV3 payload; T_2.5 = midpoint of uniform KV2 and KV3 payloads.
Per tier (at or under it; slack reported; a pick equal to another arm -> 'same as <arm>'; no feasible distinct pick -> 'infeasible'):
 1 sens  KVTuner-style proxy: halves (layer, K|V) ranked by calibration sensitivity dJ at 2 bits (largest first, ties: layer, K before V);
         start all at 2 bits; in rank order each half gets the highest bits in {4, 3} that keeps the total at or under the tier.
 2 mix   E-0084's rule scaled: KV4 (K and V) on the last m full-attention layers (E-0084 protected the last two, 27 and 31), KV2 elsewhere;
         m = the largest count at or under the tier.
 3 prog  E-0078 schedule: KV4 for the first s generated tokens, then everything re-quantized to KV2; s = the largest multiple of 32 with
         max(KV4(p+s), KV2(p+L)) at or under the tier; s >= L -> equals uniform KV4 (reused); s <= 0 -> infeasible.
 4 knap  multiple-choice knapsack over the 16 halves, bits {2, 3, 4}, minimizing the sum of single-change dJ (dJ(4) = 0) at or under the
         tier (exact DP over payload in units of the per-half 1-bit increment, which is the same for every half).
Writes <dest>/<arm>.json (hybrid90 --spec) and <dest>/picks.json ({arms, tiers, p, table})."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finalize90 as F
CAP = 32768; TOL = 1e-9


def main():
    calib, dest = sys.argv[1], sys.argv[2]; os.makedirs(dest, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ['M4B']); g = F.geom(); att = g['att']
    its = json.load(open(os.environ['E90'] + '/results/items/items.json'))
    p = max(len(tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True)).input_ids) for x in its)
    S = p + CAP; hb = lambda b: F.half_bytes(b, S, g)
    U = lambda b: {i: b for i in att}; pay = lambda k, v: sum(hb(k[i]) + hb(v[i]) for i in att)
    uni = {b: pay(U(b), U(b)) for b in (4, 3, 2)}; tiers = {'T_3': uni[3], 'T_2.5': (uni[3] + uni[2]) / 2}
    cal = json.load(open(calib)); dJ = {(r['layer'], r['half'], r['bits']): r['dJ'] for r in cal['single']}
    halves = [(l, h) for l in att for h in ('k', 'v')]; assert all((l, h, b) in dJ for l, h in halves for b in (2, 3)), 'calibration incomplete'
    unit = hb(3) - hb(2); assert abs((hb(4) - hb(3)) - unit) < 1e-6
    ref = {'kv4': (U(4), U(4), None), 'kv3': (U(3), U(3), None), 'kv2': (U(2), U(2), None)}
    arms, table = {}, []
    for t, T in tiers.items():
        lim = T * (1 + TOL); tag = t.replace('T_', '').replace('.', '')
        # 1 sens
        rank = sorted(halves, key=lambda x: (-dJ[x[0], x[1], 2], x[0], x[1])); bits = {x: 2 for x in halves}
        for x in rank:
            for b in (4, 3):
                tr = dict(bits); tr[x] = b
                if sum(hb(v) for v in tr.values()) <= lim: bits = tr; break
        c1 = ({l: bits[l, 'k'] for l in att}, {l: bits[l, 'v'] for l in att}, None)
        # 2 mix
        m = max(k for k in range(len(att) + 1) if pay({i: (4 if i in att[len(att) - k:] else 2) for i in att}, {i: (4 if i in att[len(att) - k:] else 2) for i in att}) <= lim)
        mk = {i: (4 if i in att[len(att) - m:] else 2) for i in att}; c2 = (mk, dict(mk), None)
        # 3 prog
        s = max([s for s in range(0, CAP + 32, 32) if max(F.payload(dict(k=U(4), v=U(4)), p, g, L=s), F.payload(dict(k=U(2), v=U(2)), p, g, L=CAP)) <= lim] or [-1])
        c3 = 'infeasible' if s <= 0 else ('same as kv4' if s >= CAP else (U(4), U(4), dict(s=s, lo=2)))
        # 4 knap: DP over cost units above all-2
        Bu = int((lim - pay(U(2), U(2))) / unit + 1e-6); best = {0: (0.0, {})}
        for x in halves:
            nb = {}
            for c, (v, asg) in best.items():
                for b in (2, 3, 4):
                    c2_ = c + (b - 2)
                    if c2_ > Bu: continue
                    val = v + (0.0 if b == 4 else dJ[x[0], x[1], b])
                    if c2_ not in nb or val < nb[c2_][0] - 1e-15: nb[c2_] = (val, dict(asg, **{f'{x[0]}{x[1]}': b}))
            best = nb
        v4, asg = min(best.values(), key=lambda z: z[0]); c4 = ({l: asg[f'{l}k'] for l in att}, {l: asg[f'{l}v'] for l in att}, None)
        for name, c in ((f'sens{tag}', c1), (f'mix{tag}', c2), (f'prog{tag}', c3), (f'knap{tag}', c4)):
            if isinstance(c, str): arms[name] = dict(tier=t, status=c); table.append(dict(arm=name, tier=t, status=c)); continue
            k, v, prog = c; P = F.payload(dict(k=k, v=v, prog=prog), p, g)
            same = next((o for o, (ok, ov, op) in list(ref.items()) if ok == k and ov == v and op == prog), None)
            row = dict(arm=name, tier=t, k=k, v=v, prog=prog, payload_kib_tok=P / S / 1024, tier_kib_tok=T / S / 1024, slack_kib_tok=(T - P) / S / 1024, slack_bytes=T - P,
                       mean_bits=(sum(k.values()) + sum(v.values())) / (2 * len(att)), sum_dJ=sum(dJ[l, h, b] for l, h, b in [(l, 'k', k[l]) for l in att] + [(l, 'v', v[l]) for l in att] if b < 4),
                       status='same as ' + same if same else 'run'); assert P <= lim, row
            table.append(row); arms[name] = dict(row)
            if not same:
                ref[name] = (k, v, prog); json.dump(dict(name=name, k=k, v=v, prog=prog, tier=t), open(f'{dest}/{name}.json', 'w'))
    out = dict(p=p, S=S, tiers={t: T / S / 1024 for t, T in tiers.items()}, tiers_bytes=tiers, uniform_bytes=uni, arms=arms, calib=calib, J_base=cal['base']['J'],
               J_uniform={b: cal.get(f'uniform{b}', {}).get('J') for b in (3, 2)})
    json.dump(out, open(f'{dest}/picks.json', 'w'), indent=1, default=str)
    for r in table: print(json.dumps(r, default=str))
    print('p', p, 'tiers KiB/token', out['tiers'])


if __name__ == '__main__': main()
