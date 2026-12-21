"""E-0184 Exp 3 scorer (gs15 container, CPU): reads br184q output rows (jsonl) on STDIN, writes one scored row per free row to STDOUT:
retained = row stopped (not capped) AND tasks99.zebra_score(text after the last </think>, gold)['parsed']; also value, closed (</think> in the row).
gold from results/panelq184.json. usage: cat out/q3B_00.jsonl | python score_q184.py JOB > scored.jsonl"""
import json, sys
X = '/SSD/actquant_rloop/work/rloop/experiments'; sys.path.insert(0, X + '/E-0099/code'); sys.path[1:1] = [X + '/E-0087/code', X + '/E-0074/code', X + '/E-0068/code']
import tasks99
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); TE = tok.convert_tokens_to_ids('</think>')
PAN = {h['hid']: h for h in json.load(open('/SSD/actquant_rloop/E-0184/results/panelq184.json'))}; job = sys.argv[1]
for l in sys.stdin:
    r = json.loads(l); m = r['meta']
    if m['row'] != 'free': continue
    g = r['gen']; text = tok.decode(g, skip_special_tokens=False); ans = text.split('</think>')[-1]
    zs = tasks99.zebra_score(ans, PAN[m['hid']]['gold']) if r['stopped'] else dict(value=0.0, parsed=False)
    print(json.dumps(dict(job=job, rid=r['rid'], hid=m['hid'], stratum=m['stratum'], point=m['point'], arm=m['arm'], k=m['k'], n=len(g), t_b=r['t_b'],
                          stopped=r['stopped'], closed=TE in g[r['t_b'] - 1:], parsed=bool(zs.get('parsed')), value=float(zs.get('value', 0.0)),
                          retained=bool(r['stopped'] and zs.get('parsed')))))
