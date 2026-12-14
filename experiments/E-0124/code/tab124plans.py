"""E-0124 p1 step 1: table of the joint plans (dedup) with the byte check against the sched121 / bytes116 ledger. usage: python tab124plans.py joint124.json out.md (cwd code dir on PYTHONPATH)"""
import json, sys
import sched121, bytes116 as BY
D = 128; QUEUE_PER_HEAD = 8 * (D + D + 8)
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
J = json.load(open(sys.argv[1]))['plans']; model = json.load(open('reservation.json'))['model']; SCR, CONV, FP32 = 2162688, 1179648, 50331648
rows = []; uniq = {}
for k, r in J.items():
    if not r.get('M'): continue
    if r.get('sig_dup_of'): uniq[r['sig_dup_of']].append(k); continue
    uniq[k] = [k]
out = ['| key | M | L(used) | KV B/tok | KV hist 2/3/4 b | K / V mean | KV MB | state kind | state MB | heads 2/4/6/8 b | fp16 | fp32 | low-bit(<16) | total MB | ledger check | same plan as |', '|' + '---|' * 16]
for k, same in uniq.items():
    r = J[k]; M = r['M']; Lu = r['L_used']; W = r['W']
    kvb = BY.Ledger(model).RING + BY.up(Lu) * sched121.plan_tok(W)
    if r['state_kind'] == 'fp32': sb = FP32 + CONV; sh = {}; fixed = sb
    else:
        sh = {int(b): n for b, n in r['state_hist'].items()}; nh = sum(sh.values()); assert nh == 768
        sb = sum(hb(b) * n for b, n in sh.items()) + nh * QUEUE_PER_HEAD + 4 * 24 + SCR + CONV   # names: 24 layers x 4 B (plan118 counters)
        fixed = r['state_plan_bytes'] + SCR + CONV
    S = sched121.Sched(model, 'static', 'PK', M * 1e6, W=W, fixed=fixed)
    ok = (kvb == r['kv_bytes']) and S.kvL(Lu) + S.fixed + sched121.QRING + sched121.STAGE <= M * 1e6
    out.append(f"| {k} | {M} | {r['L']}({Lu}) | {sched121.plan_tok(W)} | {r['kv_hist']['2']}/{r['kv_hist']['3']}/{r['kv_hist']['4']} | {r['K_mean']:.2f} / {r['V_mean']:.2f} | {kvb / 1e6:.2f} | {r['state_kind']} | {r['state_bytes'] / 1e6:.2f} | "
               + (f"{sh.get(2,0)}/{sh.get(4,0)}/{sh.get(6,0)}/{sh.get(8,0)} | {sh.get(16,0)} | {sh.get(32,0)} | {sum(n for b, n in sh.items() if b < 16)}" if sh else "- | 0 | 768 | 0")
               + f" | {r['total'] / 1e6:.2f} | {'OK' if ok else 'FAIL'} | {', '.join(x for x in same if x != k)} |")
open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print('\n'.join(out)); print(len(uniq), 'distinct of', len(J))
