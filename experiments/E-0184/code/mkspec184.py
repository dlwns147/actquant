"""E-0184 spec builder for br184.py. Arms (rows of one group = one history x one branch point t_b, all forced along the history to t_b):
 Q history (a1, strata QL/QO/QF), rescue direction:
   R0 Q row, no action                           (quantised control)
   R1 F row (fp32 prefill + fp32 state on the same tokens; KV/conv from the fp32 forward)   (full restoration at t_b, sustained = positive control / ceiling)
   R2 Q row, f32_from R1                         (state-only restoration, sustained fp32; KV/conv keep the quantised past)
   R3 Q row, f32_from R1 + reencode              (state-only restoration once, re-quantised at once and thereafter)
   R5 Q row, stopq                               (stop quantising from t_b; past state error kept)
 F history (a2, stratum FH), harm direction:
   H0 F row (control)   H1 Q row (full quantised forward on the same tokens)   H2 F row, q_from H1 (state-only harm, quantised thereafter)
   H5 F row, reencode (quantise own exact state once and thereafter: future quantisation only)   H4 F row, eff_from H1 (quantised state value once, fp32 thereafter)
 Each arm: one 'forced' row (keeps forcing the history W tokens; KL to R1f / H0f) + K free rows (seeds s_k common to all arms of the group).
 exp0=True adds two Q (or F) rows with the ORIGINAL run's RNG seed (identical twins): reproduction + determinism.
usage: python mkspec184.py PANEL OUT.json --groups h00:1,h01:2 [--K 3] [--W 512] [--L 1024] [--fullcap] [--exp0] [--only R0,R1]"""
import json, argparse
ARMS_Q = dict(R0=('Q', []), R1=('F', []), R2=('Q', ['f32_from:{g}R1f']), R3=('Q', ['f32_from:{g}R1f', 'reencode']), R5=('Q', ['stopq']))
ARMS_F = dict(H0=('F', []), H1=('Q', []), H2=('F', ['q_from:{g}H1f']), H5=('F', ['reencode']), H4=('F', ['eff_from:{g}H1f']))


def rows_for(h, pi, K, W, L, fullcap, exp0, only=None, free_seed0=184000):
    t = h['points'][pi]; g = f"{h['hid']}p{pi}_"; Q = h['stratum'] != 'FH'
    arms = ARMS_Q if Q else ARMS_F; ref = 'R1f' if Q else 'H0f'
    base = dict(group=g[:-1], prompt_ids=h['prompt_ids'], hist=h['hist'], t_b=t, meta=dict(hid=h['hid'], point=pi, stratum=h['stratum'], task=h['task']))
    out = []
    for a, (kind, acts) in arms.items():
        if only and a not in only and a + 'f' != ref and not (a == 'H1' and not Q): continue
        A = [x.format(g=g) for x in acts]
        out.append(dict(base, rid=g + a + 'f', kind=kind, actions=A, after='forced', seed=free_seed0, n_end=min(t + W, len(h['hist'])), klref=g + ref, meta=dict(base['meta'], arm=a, row='forced')))
        for k in range(K):
            ne = 16384 if (fullcap and k == 0) else t + L
            out.append(dict(base, rid=g + a + f's{k}', kind=kind, actions=A, after='free', seed=free_seed0 + 1000 * pi + k, n_end=ne, meta=dict(base['meta'], arm=a, row='free', k=k, full=ne == 16384)))
    if exp0:
        for tw in ('a', 'b'):
            out.append(dict(base, rid=g + 'O' + tw, kind='Q' if Q else 'F', actions=[], after='free', seed=h['seed_orig'], n_end=min(t + L, 16384), meta=dict(base['meta'], arm='orig', row='exp0', twin=tw)))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('panel'); p.add_argument('out'); p.add_argument('--groups', required=True)
    p.add_argument('--K', type=int, default=3); p.add_argument('--W', type=int, default=512); p.add_argument('--L', type=int, default=1024)
    p.add_argument('--fullcap', action='store_true'); p.add_argument('--exp0', action='store_true'); p.add_argument('--only', default='')
    a = p.parse_args(); P = {h['hid']: h for h in json.load(open(a.panel))}; rows = []
    only = a.only.split(',') if a.only else None
    for gp in a.groups.split(','):
        hid, pi = gp.split(':'); h = P[hid]
        rows += rows_for(h, int(pi), a.K, a.W, a.L, a.fullcap and h['fullcap'], a.exp0, only)
    json.dump(dict(rows=rows), open(a.out, 'w')); print(len(rows), 'rows ->', a.out)
