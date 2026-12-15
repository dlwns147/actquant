"""Trim pm files to outputs rows (no gen_ids; text head 200 + tail 300 chars) joined with pu value. usage: outputs137.py <out.jsonl> <dir> <tag>..."""
import json, sys
out, d, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(out, 'w') as fo:
    for t in tags:
        val = {(r['id'], r['k']): r['value'] for r in map(json.loads, open(f'{d}/pu_{t}.jsonl'))}
        for l in open(f'{d}/{t}_pm.jsonl'):
            r = json.loads(l); tx = r.get('text', '')
            fo.write(json.dumps(dict(tag=t, arm=r['arm'], id=r['id'], k=r['k'], bin=None, n_in=r['n_in'], n_gen=r['n_gen'], hit_cap=r['hit_cap'], finish=r.get('finish'), value=val.get((r['id'], r['k'])), gold=r.get('gold'), text_head=tx[:200], text_tail=tx[-300:])) + '\n')
