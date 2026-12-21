"""E-0187 stage-2 spec builder (CPU, in the container: tokenizer). Rows in br185 / gen187 format; the two arms get IDENTICAL row lists (same rid,
prompt ids, seed, cap, order), one arm per job, so pairs are (rid, arm HX) vs (rid, arm Q9).
  mkspecs187s2.py gate OUTDIR        2 prompts for the parity + allocation gate (E-0180 poc math200[0] and zebra150[0]: dev items, never scored here)
  mkspecs187s2.py s2 OUTDIR [--per-job 88] [--sets fresh,devfill]
                                     results/items_stage2.json (frozen) -> s2_NN.json (rows interleaved math/zebra so every job has both tasks),
                                     cap 16,384, seed = 162001 + dataset idx (run170 / E-0185 dev convention), meta: item, idx, task, gold, label
                                     (fresh | devfill = development evidence), plan HX1017; manifest with sha256 per job.
Prompt = mkspecs185.ids_of: chat template on x['user'] with enable_thinking=True, q35_4b_w4awqclipstd_bf16 tokenizer."""
import json, os, sys, hashlib, argparse
sys.path.insert(0, '/SSD/actquant_rloop/E-0185/code')
ITEMS = '/SSD/actquant_rloop/E-0187/results/items_stage2.json'      # copy of rloop experiments/E-0187/results/items_stage2.json (sha256 in the manifest)
TOKP = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'
CAP = 16384; SEED0 = 162001


def ids_of(tok, x):
    return tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids


def row(rid, ids, seed, meta):
    return dict(rid=rid, group=rid, prompt_ids=ids, hist=[], kind='Q', t_b=1, actions=[], sched=[], after='free', seed=seed, n_end=CAP, klref=None, meta=meta)


def gate(a, tok):
    M_ = json.load(open('/SSD/actquant_rloop/E-0180/poc/math200.json')); Z_ = json.load(open('/SSD/actquant_rloop/E-0180/poc/zebra150.json'))
    rows = []
    for x, task in ((M_[0], 'math'), (Z_[0], 'zebra')):
        rows.append(row(f"g{task[0]}{int(x['idx'])}", ids_of(tok, x), SEED0 + int(x['idx']), dict(item=x['id'], idx=int(x['idx']), task=task, gold=x['gold'], label='gate', plan='HX1017')))
    os.makedirs(a.outdir, exist_ok=True); fn = f'{a.outdir}/gate2.json'; json.dump(dict(rows=rows, plan='HX1017'), open(fn, 'w'))
    print(fn, [(r['rid'], len(r['prompt_ids'])) for r in rows], hashlib.sha256(open(fn, 'rb').read()).hexdigest()[:16])


def s2(a, tok):
    I = json.load(open(ITEMS)); sets = a.sets.split(',')
    mi = [(x, 'math', lab) for lab in sets for x in I[f'{lab}_math']]; zi = [(x, 'zebra', lab) for lab in sets for x in I[f'{lab}_zebra']]
    order = []
    while mi or zi:                                       # interleave so every job has both tasks (as mkspecs185.dev)
        for L_, k in ((mi, 4), (zi, 3)):
            order += L_[:k]; del L_[:k]
    rows = []; seen = set()
    for x, task, lab in order:
        rid = f"s2{task[0]}{int(x['idx'])}"; assert rid not in seen, rid; seen.add(rid)
        rows.append(row(rid, ids_of(tok, x), SEED0 + int(x['idx']), dict(item=x['id'], idx=int(x['idx']), task=task, gold=x['gold'], label=lab, plan='HX1017',
                                                                    bin=x.get('bin'), level=x.get('level'), subject=x.get('subject'))))
    os.makedirs(a.outdir, exist_ok=True); man = []
    for i in range(0, len(rows), a.per_job):
        part = rows[i:i + a.per_job]; nm = f's2_{i // a.per_job:02d}'; fn = f'{a.outdir}/{nm}.json'
        json.dump(dict(rows=part, plan='HX1017'), open(fn, 'w'))
        man.append(dict(job=nm, rows=len(part), math=sum(r['meta']['task'] == 'math' for r in part), zebra=sum(r['meta']['task'] == 'zebra' for r in part),
                        sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest()))
    json.dump(dict(items=ITEMS, items_sha256=hashlib.sha256(open(ITEMS, 'rb').read()).hexdigest(), sets=sets, per_job=a.per_job, n_rows=len(rows),
                   n_math=sum(r['meta']['task'] == 'math' for r in rows), n_zebra=sum(r['meta']['task'] == 'zebra' for r in rows),
                   by_label={lab: sum(r['meta']['label'] == lab for r in rows) for lab in sets}, cap=CAP, seed_rule='162001 + idx', jobs=man),
              open(f'{a.outdir}/s2_manifest.json', 'w'), indent=1)
    print('s2', len(rows), 'rows', len(man), 'jobs', [(m['job'], m['rows']) for m in man])


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('outdir'); p.add_argument('--per-job', type=int, default=88); p.add_argument('--sets', default='fresh,devfill')
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKP)
    dict(gate=gate, s2=s2)[a.cmd](a, tok)
