"""E-0060 output analysis (after finalize): per task x config, the discordant items (score differs A100 vs gs15) and the divergence
types of all items, from results/outputs.jsonl. Types (E-0022 configs, gen_ids stored):
  identical          gen_ids equal
  same_parsed        gen_ids differ, parsed answer equal (divergence after the answer or in the stop token)
  first_token        top-1 first token differs (divergence at position 0)
  later_in_answer    divergence at position >= 1 and parsed answer differs
FP16 rows: identical text / differs. Also: A100 first-token top-1/top-2 margin of discordant vs other items, the position of the first
divergent token, and 3 quoted examples per discordant cell. Writes results/analysis.json; prints a compact summary.
    python3 analyze.py <results dir>"""
import collections, json, statistics, sys
D = sys.argv[1]; R = [json.loads(x) for x in open(f'{D}/outputs.jsonl')]
def typ(r):
    if 'genids_identical' not in r: return 'identical' if r['text_identical'] else 'text_differs'
    if r['genids_identical']: return 'identical'
    if r['first_divergent_pos'] == 0: return 'first_token'
    if str(r['parsed_a100']).strip() == str(r['parsed_gs15']).strip(): return 'same_parsed'
    return 'later_in_answer'
G = collections.defaultdict(list)
for r in R: r['type'] = typ(r); G[(r['task'], r['cfg'])].append(r)
OUT = {}
for (t, c), rs in sorted(G.items()):
    disc = [r for r in rs if r['score_a100'] != r['score_gs15']]
    ty = collections.Counter(r['type'] for r in rs); tyd = collections.Counter(r['type'] for r in disc)
    o = dict(n=len(rs), n_discordant=len(disc), a100_only=sum(r['score_a100'] > r['score_gs15'] for r in disc),
             gs15_only=sum(r['score_gs15'] > r['score_a100'] for r in disc), types_all=dict(ty), types_discordant=dict(tyd))
    if 'margin_a100' in rs[0]:
        md = [r['margin_a100'] for r in disc]; mo = [r['margin_a100'] for r in rs if r not in disc]
        o.update(margin_a100_median_discordant=statistics.median(md) if md else None, margin_a100_median_other=statistics.median(mo),
                 share_margin_below_1_discordant=(sum(m < 1 for m in md) / len(md)) if md else None,
                 share_margin_below_1_other=sum(m < 1 for m in mo) / len(mo),
                 first_div_pos_median=statistics.median([r['first_divergent_pos'] for r in rs if r['first_divergent_pos'] is not None] or [0]),
                 ntok_mean_a100=statistics.mean(r['ntok_a100'] for r in rs), ntok_mean_gs15=statistics.mean(r['ntok_gs15'] for r in rs),
                 dlogit_top1_median_abs=statistics.median([abs(r['dlogit_top1']) for r in rs if r['dlogit_top1'] is not None]))
    o['examples'] = [dict(cluster=r['cluster'][:70], answer=str(r['answer'])[:80], score_a100=r['score_a100'], score_gs15=r['score_gs15'], type=r['type'],
                          out_a100=r['output_a100'][:120], out_gs15=r['output_gs15'][:120], parsed_a100=str(r['parsed_a100'])[:60], parsed_gs15=str(r['parsed_gs15'])[:60],
                          first_div=r.get('first_divergent_pos'), margin_a100=r.get('margin_a100'), margin_gs15=r.get('margin_gs15'),
                          top1_a100=r.get('top1_a100'), top1_gs15=r.get('top1_gs15')) for r in disc[:3]]
    OUT[f'{t}|{c}'] = o
# pooled over the 4 E-0022 configs
P = {}
for t in sorted({r['task'] for r in R if r['cfg'] != 'fp16'}):
    rs = [r for r in R if r['task'] == t and r['cfg'] != 'fp16']; disc = [r for r in rs if r['score_a100'] != r['score_gs15']]
    md = [r['margin_a100'] for r in disc]; mo = [r['margin_a100'] for r in rs if r not in disc]
    P[t] = dict(n=len(rs), n_discordant=len(disc), types_all=dict(collections.Counter(r['type'] for r in rs)),
                types_discordant=dict(collections.Counter(r['type'] for r in disc)),
                margin_a100_median_discordant=statistics.median(md) if md else None, margin_a100_median_other=statistics.median(mo),
                share_margin_below_1_discordant=(sum(m < 1 for m in md) / len(md)) if md else None, share_margin_below_1_other=sum(m < 1 for m in mo) / len(mo))
json.dump(dict(cells=OUT, pooled=P), open(f'{D}/analysis.json', 'w'), indent=1)
for k, o in OUT.items():
    print(k, json.dumps({x: o[x] for x in o if x != 'examples'}))
print('POOLED'); [print(t, json.dumps(v)) for t, v in P.items()]
