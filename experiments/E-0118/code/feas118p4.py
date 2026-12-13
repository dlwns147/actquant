"""E-0118 p4 fact (1): long-input feasibility on the sched118 / bytes116 ledger (no GPU).
For each arm (PK, SPK = S-9, S20, S30, ALL16), cap M in {128, 160, 256, 384} MB (10^6 B) and RULER length 8K / 16K / 32K (the E-0106 instances'
own input lengths n_in, + the task's RULER output budget cap):
  - T (16->8 / 8->4 / 4->2) of sched118.Sched(arm, M) (= the KV schedule the runner uses), widths at the prompt end (L = P) and at the last
    token (L = P + cap), i.e. the widths a row reaches;
  - protected fallback (p1-p3 rule, prompt never evicted): B_b(P) of sched118 (ledger at the compaction step with the whole prompt kept);
    B_b < 128 -> the prompt + 128-token window do not fit at 2 bits -> protected rule INFEASIBLE;
  - prompt protection OFF (p4 rule, vllm118L): one total budget N = Sched.Bb(0) (the same ledger with P = 0: every token outside the recent
    128-token window is a candidate). A compaction happens at any decode step whose compact length c >= N + 128 and cuts c -> N. The runner
    prefills the whole prompt in one forward (as E-0106 / p1-p3; chunked prefill is off), so the first compaction is at the first decode step
    with c = P (classic SnapKV: obs = the last 32 prompt queries). With cap <= 128 = the window, every evicted token is a prompt token;
    evicted = sum over rounds of (c - N), exact (deterministic rule). Cell INFEASIBLE when N < 256 (nothing beyond the window fits).
  - ledger peak: no eviction -> max over L in [P, P + cap] of KV(width(L), L) + fixed + QRING (+ STAGE at a crossing); with eviction ->
    Ledger.evict(2, 0, N) (the streaming steady state; the one-shot prefill's transient full prompt is the harness's, not counted, as the
    harness's bf16 blocks are not counted in p1-p3).
usage: python feas118p4.py reservation.json items_dir out.json"""
import json, sys
import sched118 as SC

ARMS = ['PK', 'SPK', 'S20', 'S30', 'ALL16']
MS = [128, 160, 256, 384]
LENS = ['8k', '16k', '32k']
TASKS = ['ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2']


def traj(S, N, P, cap):
    """unprotected rule over one row's trajectory -> evicted tokens, rounds, peak."""
    c = P; ev = 0; rounds = 0; first = None; peak = 0
    crosses = set(t + 1 for t in S.T)
    for step in range(cap):
        if c >= N + SC.WIN:
            assert cap <= SC.WIN and S.width(N) == 2, (S.arm, S.M, P, N, S.T)
            ev += c - N; rounds += 1; first = step if first is None else first; c = N
            peak = max(peak, S.evict_total(0, N))
        else:
            peak = max(peak, S.kvL(c + 1) + S.fixed + SC.QRING + (SC.STAGE if (c + 1) in crosses else 0))
        c += 1
    return dict(evicted=ev, rounds=rounds, first_step=first, peak=peak)


def main(res, items, out):
    model = json.load(open(res))['model']
    rows = {}
    for L in LENS:
        its = []
        for t in TASKS:
            for x in json.load(open(f'{items}/{t}@{L}.json')): its.append((t, int(x['n_in']), int(x['cap'])))
        rows[L] = its
    J = dict(doc=__doc__.split('usage:')[0], cells=[])
    for M in MS:
        for arm in ARMS:
            S = SC.Sched(model, arm, M * 1e6); N = S.Bb(0)
            for L in LENS:
                its = rows[L]; Ps = [p for _, p, _ in its]
                prot = [S.Bb(p) for p in Ps]
                tr = [traj(S, N, p, cap) for _, p, cap in its]
                w_in = sorted({S.width(p) for p in Ps}); w_out = sorted({S.width(p + cap) for _, p, cap in its})
                evs = [r['evicted'] for r in tr]; nev = sum(e > 0 for e in evs)
                per_task = {}
                for (t, p, cap), r in zip(its, tr):
                    d = per_task.setdefault(t, dict(n=0, n_evict=0, ev_sum=0, ev_max=0, frac_max=0.0))
                    d['n'] += 1; d['n_evict'] += r['evicted'] > 0; d['ev_sum'] += r['evicted']; d['ev_max'] = max(d['ev_max'], r['evicted'])
                    d['frac_max'] = max(d['frac_max'], r['evicted'] / p)
                J['cells'].append(dict(M=M, arm=arm, L=L, fixed=S.fixed, kv_budget=S.B, T=S.T, N=N, tokens_at_2b=S.info()['tokens_at_2b'],
                                       P_range=[min(Ps), max(Ps)], width_prompt_end=w_in, width_last=w_out,
                                       prot_Bb_min=min(prot), prot_infeasible=sum(b < 128 for b in prot),
                                       unprot_infeasible=N < 256, rows_evicting=nev, n=len(its), evicted_mean=sum(evs) / len(evs),
                                       evicted_max=max(evs), evicted_frac_max=max(r['evicted'] / p for r, p in zip(tr, Ps)),
                                       peak_max=max(r['peak'] for r in tr), over_M=sum(r['peak'] > S.M for r in tr), per_task=per_task))
    json.dump(J, open(out, 'w'), indent=1)
    print('| M | arm | len | T (16>8/8>4/4>2) | N (unprot. budget) | width @P | width @end | protected: B_b min / rows infeasible | rows evicting | prompt tokens evicted mean / max (max %) | ledger peak max | over M |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for c in J['cells']:
        print(f"| {c['M']} | {c['arm']} | {c['L']} | {' / '.join(f'{t:,}' for t in c['T'])} | {c['N']:,}{' INFEASIBLE' if c['unprot_infeasible'] else ''} | "
              f"{','.join(map(str, c['width_prompt_end']))} | {','.join(map(str, c['width_last']))} | {c['prot_Bb_min']:,} / {c['prot_infeasible']} | "
              f"{c['rows_evicting']}/{c['n']} | {c['evicted_mean']:,.0f} / {c['evicted_max']:,} ({100 * c['evicted_frac_max']:.0f}%) | {c['peak_max']:,} | {c['over_M']} |")


if __name__ == '__main__':
    main(*sys.argv[1:4])
