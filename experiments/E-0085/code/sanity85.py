"""Sanity: the engine and the E-0062 generate path vs 10 stored E-0062 outputs of knap7 (E-0062 stored no W4 + KV4 arm; knap7 is the
stored arm with mixed bits, mixed groups and ThinK). E-0062's prompt code is exec'd from score62.py (read-only)."""
import os, sys, json; sys.path.insert(0, os.getcwd())
E62 = '/SSD/actquant_rloop/work/rloop/experiments/E-0062'
sys.argv = ['score62.py', '--cfgs', f'{E62}/results/inputs/cfgs.json', '--only', 'knap7', '--panel_dir', '/SSD/actquant_rloop/E-0062', '--m', '2', '--no_j', '--run_id', 'x',
            '--out', sys.argv[1], '--tasks', 'json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77']
exec(open(f'{E62}/code/score62.py').read().split('# ---- J (E-0051')[0])
import engine85 as G
stored = {(r['task'], r['cluster']): r for r in map(json.loads, open('/SSD/actquant_rloop/E-0062/raw/knap7.jsonl'))}
mod = ev.sample(CFGS[0]['arch']); eos = list(mod.generation_config.eos_token_id); res = []; prom = []
with torch.no_grad():
    for task, cl, item, sha in ITEMS:
        data, tn, gen, stop_nl, metric = DATA[task]; e = UH._tokenize(dict(item), data, tok, L, gen).to('cuda'); st = stored[(task, cl)]
        out = mod.generate(**e, max_new_tokens=gen, do_sample=False, num_beams=1, temperature=1.0, eos_token_id=eos + (nl if stop_nl else []), pad_token_id=tok.pad_token_id)
        hf = out[0, e.input_ids.size(1):].tolist(); ids = e.input_ids[0].tolist()
        res.append(dict(task=task, hash_ok=hashlib.sha256(e.input_ids.cpu().numpy().tobytes()).hexdigest() == st['input_sha256'], n=len(ids), hf_eq_stored=hf == st['gen_ids'], stored=st['gen_ids'], stored_top=st['top20_logits'][0]))
        prom.append((ids, gen, tuple(eos + (nl if stop_nl else []))))
ev.awq_tm.master = None; torch.cuda.empty_cache(); eng = G.Engine(mod); eng.alloc(4, 16384 + 256)
by = {}
for i, p in enumerate(prom): by.setdefault(p[1:], []).append(i)
for (gen, st), idx in by.items():
    def od(it, r): res[it['idx']].update(engine=r['gen_ids'], first_margin=r['first_margin'], margins=r['margins'])
    eng.run([dict(ids=prom[i][0], idx=i) for i in idx], gen, True, 0, od, stops=st)
for r in res:
    r['engine_eq_stored'] = r['engine'] == r['stored']
    if not r['engine_eq_stored']:
        k = next((k for k, (x, y) in enumerate(zip(r['engine'], r['stored'])) if x != y), None); r['diverge_at'] = k; r['margin_at_divergence'] = r['margins'][k] if k is not None else None
    r['stored_text'] = tok.decode(r.pop('stored')); r['engine_text'] = tok.decode(r.pop('engine')); r.pop('margins')
out = dict(n=len(res), hash_ok=sum(r['hash_ok'] for r in res), hf_path_equal=sum(r['hf_eq_stored'] for r in res), engine_equal=sum(r['engine_eq_stored'] for r in res), rows=res)
json.dump(out, open(f"{os.environ['E85']}/results/smoke/sanity.json", 'w'), indent=1); print(json.dumps(out, indent=1))
