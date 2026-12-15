"""E-0132 p5 scorer: ZebraLogic cell accuracy / exact (tasks99.zebra_score on the text after </think>, capped rows scored as is). usage: score_p5.py rows.jsonl --out pu.jsonl"""
import sys, json, argparse
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0099/code')
import tasks99
ap = argparse.ArgumentParser(); ap.add_argument('f'); ap.add_argument('--out', required=True); a = ap.parse_args()
n = 0
with open(a.out, 'w') as o:
    for l in open(a.f):
        r = json.loads(l); s = tasks99.zebra_score(r['text'].split('</think>')[-1], r['gold'])
        o.write(json.dumps(dict(id=r['id'], k=r['k'], arm=r['arm'], M=r['M'], cell_acc=s['cell_acc'], exact=s['value'], parsed=s['parsed'], n_gen=r['n_gen'], hit_cap=r['hit_cap'], n_in=r['n_in'], Bb=(r.get('sim') or {}).get('Bb'), ledger_peak=(r.get('sim') or {}).get('peak'), evict_rounds=(r.get('sim') or {}).get('rounds'), subject=r['subject'])) + '\n'); n += 1
print('scored', n)
