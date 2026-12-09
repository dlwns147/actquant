"""E-0060 smoke check (after code/finalize.py results/smoke results/smoke/raw): logit sanity on the smoke items of the E-0022 configs.
Registered sanity "FP16 gold log-prob of 4 stored items within 0.1 nats" cannot run as written on local data (no stored FP16 logits,
no stored gold log-prob; E-0022 rows store the first generated token's top-20 logits). Executed instead (deviation, report.md): for each
E-0022 smoke item, log-softmax over the stored top-20 set of the stored top-1 token, A100 vs gs15 (both stacks renormalised over the ids
present in both top-20 sets), tolerance 0.1 nats; plus top-1 id equality and raw top-1 logit difference.
    python3 smoke_check.py results/smoke"""
import json, math, sys
D = sys.argv[1]; rows = [json.loads(x) for x in open(f'{D}/outputs.jsonl')]; res = []
for r in rows:
    if 'top20_ids_a100' not in r: continue
    si, sl, gi, gl = r['top20_ids_a100'], r['top20_logits_a100'], r['top20_ids_gs15'], r['top20_logits_gs15']
    def lp(ids, lg, t):
        m = max(lg); z = m + math.log(sum(math.exp(v - m) for v in lg)); return lg[ids.index(t)] - z
    sh = [i for i in si if i in gi]   # ids in both top-20 sets; both stacks renormalised over the same set
    a = lp(sh, [sl[si.index(i)] for i in sh], si[0]) if si[0] in gi else None
    g = lp(sh, [gl[gi.index(i)] for i in sh], si[0]) if si[0] in gi else None
    res.append(dict(cfg=r['cfg'], task=r['task'], cluster=r['cluster'][:60], top1_id_a100=si[0], top1_id_gs15=gi[0], top1_equal=si[0] == gi[0],
                    logit_top1_a100=sl[0], logit_top1_gs15=gl[gi.index(si[0])] if si[0] in gi else None,
                    n_shared=len(sh), lp_top20norm_a100=a, lp_top20norm_gs15=g, abs_diff_nats=None if g is None else abs(a - g),
                    within_0p1=(g is not None and abs(a - g) <= 0.1), text_identical=r['text_identical'], genids_identical=r.get('genids_identical'),
                    score_a100=r['score_a100'], score_gs15=r['score_gs15']))
out = dict(tolerance_nats=0.1, items=res, pass_=bool(res) and all(x['within_0p1'] and x['top1_equal'] for x in res))
json.dump(out, open(f'{D}/logit_sanity.json', 'w'), indent=1); print(json.dumps(out, indent=1)); sys.exit(0 if out['pass_'] else 1)
