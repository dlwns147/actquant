"""E-0182 F3: matched structured prefixes. For each of the 40 struct prompts whose HX1017 generation (truth-a) closed </think> and wrote a ```json block: prefix = generated text up to the opening quote of the first JSON key.
required token = first token of that key (a requested key; items whose first key is not requested are dropped), decoy = first token of a fixed decoy key never requested (chosen to differ from required token).
The prefix is TEACHER-FORCED through the engine decode path (state written/encoded step by step under the plan's quad codec); probe = log p(required) - log p(decoy) at the next position. usage: mkf3_182.py OUT.json"""
import sys, json, re
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
T = '/SSD/actquant_rloop/E-0182/truth'; items = {x['id']: x for x in json.load(open(f'{T}/items_a.json'))}
DECOY = ['status_code', 'confidence_score', 'notes_text', 'record_count', 'error_message', 'timestamp_utc', 'unit_label']
out = []; drop = {'noexit': 0, 'nojson': 0, 'firstkey_not_requested': 0, 'tokenization': 0}
for l in open(f'{T}/out_a/HX1017_a.jsonl'):
    r = json.loads(l); it = items[r['id']]
    if it['kind'] != 'struct': continue
    t = r['text']
    if '</think>' not in t: drop['noexit'] += 1; continue
    m = list(re.finditer(r'```json\s*\{\s*"', t))
    if not m: drop['nojson'] += 1; continue
    m = m[-1]; pre = t[:m.end()]; k = re.match(r'[^"]*', t[m.end():]).group(0)
    if k not in it['required_keys']: drop['firstkey_not_requested'] += 1; continue
    ip = tok(pre, add_special_tokens=False).input_ids; ik = tok(pre + k, add_special_tokens=False).input_ids
    if ik[:len(ip)] != ip: drop['tokenization'] += 1; continue
    req = ik[len(ip)]; dec = None
    for d in DECOY[it['idx'] % len(DECOY):] + DECOY:
        idd = tok(pre + d, add_special_tokens=False).input_ids
        if idd[:len(ip)] == ip and idd[len(ip)] != req: dec = idd[len(ip)]; break
    if dec is None: drop['tokenization'] += 1; continue
    out.append(dict(id=it['id'], idx=it['idx'], user=it['user'], forced=ip, req=req, dec=dec, req_key=k, prefix_tokens=len(ip)))
json.dump(out, open(sys.argv[1], 'w')); print(len(out), 'prefixes; dropped', drop, 'mean prefix tokens', sum(x['prefix_tokens'] for x in out) / max(len(out), 1))
