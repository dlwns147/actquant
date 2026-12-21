"""E-0184 Exp 3 panel: ZebraLogic format-loss histories of E-0183 (B2T under quad, 6,997,856 B; HX1017 same bytes).
Format loss item = B2T row finished (no cap) WITHOUT a parsed solution object while HX1017's row on the same item (same seed) parsed.
Retained control item = B2T finished AND parsed. Per item: prompt_ids (chat template of the manifest 'user', thinking on; length asserted = stored n_in),
B2T history gen_ids, te = index of </think> in it (None if absent), points: p0 = 1, pA = te - 64, pB = te + 1 (only if te).
usage (container): mkq184.py OUT.json [--n_loss 32] [--n_keep 8] [--seed 184]"""
import json, random, argparse
from transformers import AutoTokenizer
p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--n_loss', type=int, default=32); p.add_argument('--n_keep', type=int, default=8); p.add_argument('--seed', type=int, default=184)
a = p.parse_args(); S = '/SSD/actquant_rloop/E-0183/score/'
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); TE = tok.convert_tokens_to_ids('</think>')
man = {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0169/p3/items_final/ZEBRA_MANIFEST169.json'))}
def load(pl): return {json.loads(l)['id']: json.loads(l) for l in open(S + f'{pl}_zebra546.jsonl')}, {json.loads(l)['id']: json.loads(l) for l in open(S + f'pu_{pl}_zebra546.jsonl')}
GB, SB = load('B2T'); GH, SH = load('HX1017')
loss = sorted(i for i in SB if not SB[i]['hit_cap'] and not SB[i]['parsed'] and SH[i]['parsed'])
keep = sorted(i for i in SB if not SB[i]['hit_cap'] and SB[i]['parsed'])
lost_any = sorted(i for i in SB if not SB[i]['hit_cap'] and not SB[i]['parsed'])
rng = random.Random(a.seed); L = rng.sample(loss, min(a.n_loss, len(loss))); K = rng.sample(keep, min(a.n_keep, len(keep)))
out = []
for kind, ids in (('loss', L), ('keep', K)):
    for i in ids:
        g = GB[i]['gen_ids']; x = man[i]
        pid = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        assert len(pid) == GB[i]['n_in'], (i, len(pid), GB[i]['n_in'])
        te = g.index(TE) if TE in g else None
        pts = dict(p0=1) | (dict(pA=max(2, te - 64), pB=te + 1) if te is not None else {})
        out.append(dict(hid=f'z{len(out):02d}', kind=kind, id=i, idx=GB[i]['idx'], seed_orig=GB[i]['seed'], prompt_ids=pid, hist=g, n_gen=len(g), te=te, points=pts,
                        gold=GB[i]['gold'], b2t=SB[i], hx=SH[i], stratum='Z' + kind[0].upper(), task='zebra'))
json.dump(out, open(a.out, 'w'))
print(dict(n546=len(SB), finished_unparsed=len(lost_any), loss=len(loss), keep=len(keep), sel_loss=len(L), sel_keep=len(K), te_missing=sum(o['te'] is None for o in out),
           te_med=sorted(o['te'] or -1 for o in out)[len(out) // 2], n_gen_med=sorted(o['n_gen'] for o in out)[len(out) // 2]))
