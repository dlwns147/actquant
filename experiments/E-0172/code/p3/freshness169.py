"""E-0169 p3: freshness audit of the three fresh manifests, one script (aqrl_main). usage: python freshness169.py <p3_dir> <items_dir> <out.json>
Checks (ids AND normalised prompts / documents):
 MATH   : ids not in the used universe (used169.json = E-0162 recount U_ids + every id in the files of E-0163..E-0169 outside this call's fresh outputs: scored rows, smoke, throughput, calibration, item files);
          normalised problem text not equal to the text of any used pool item, E-0168 manifest / smoke / tp files, E-0163 smoke files, E-0169 p1 smoke and p2 calibration prompts (ds169).
 Zebra  : ids not in used; normalised puzzle text not equal to any of the 1,000 public puzzles nor any prompt text of the E-0168 / E-0163 / E-0169 p1,p2 item files; the 546 are pairwise distinct.
 RULER  : ids and doc hashes not in E-0168 RULER manifest / smoke / tp files, E-0108 production rows, E-0099 hybrid items; message-text hashes not equal to any of them.
 and the three manifests are pairwise disjoint from each other and from the E-0168 manifests."""
import json, sys, re, glob, hashlib, os, collections
P, ID, OUT = sys.argv[1:4]; X = '/SSD/actquant_rloop'
U = set(json.load(open(f'{P}/lock/used169.json'))); norm = lambda s: re.sub(r'\s+', ' ', str(s).strip().lower()); h = lambda s: hashlib.sha256(norm(s).encode()).hexdigest()
M = json.load(open(f'{ID}/MATH_MANIFEST169.json')); Z = json.load(open(f'{ID}/ZEBRA_MANIFEST169.json')); R = json.load(open(f'{ID}/RULER_MANIFEST169.json'))
res = dict(n=dict(math=len(M), zebra=len(Z), ruler=len(R)))
# prior prompt texts
prior_user = {}; prior_msgs = {}; prior_docs = set(); prior_ids = set()
def add_items(f, tag):
    try: d = json.load(open(f))
    except Exception: return
    if isinstance(d, dict): d = d.get('items') or d.get('math') or []
    if not isinstance(d, list): return
    for x in d:
        if not isinstance(x, dict): continue
        if 'id' in x: prior_ids.add(x['id'])
        if x.get('user'): prior_user.setdefault(h(x['user']), (x.get('id'), tag))
        if x.get('messages'): prior_msgs.setdefault(h(json.dumps(x['messages'])), (x.get('id'), tag))
        if x.get('doc'): prior_docs.add(x['doc'])
files = glob.glob(f'{X}/E-0168/items/*.json') + glob.glob(f'{X}/E-0163/smoke/*.json') + glob.glob(f'{X}/E-0163/results/*.json') + glob.glob(f'{X}/E-0169/p1/*.json') + glob.glob(f'{X}/E-0169/p2/prompts512.json') + [f'{X}/E-0118/items/pilot118.json', f'{X}/E-0118/items/pilot118_frozen.json'] + glob.glob(f'{X}/E-0118/items/ids505.json')
for f in files: add_items(f, f.replace(X + '/', ''))
for f in glob.glob(f'{X}/E-0169/p1/**/*.json', recursive=True) + glob.glob(f'{X}/E-0169/p2/**/*prompts*.json', recursive=True): add_items(f, f.replace(X + '/', ''))
pool = json.load(open(f'{X}/E-0120/items/pool120.json')); pooli = {x['id']: x for x in pool}
for i in U:
    if i in pooli: prior_user.setdefault(h(pooli[i]['user']), (i, 'used pool item'))
for f in glob.glob(f'{X}/E-0108/prod/*/A0.jsonl'):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('doc'): prior_docs.add(r['doc'])
        if r.get('id'): prior_ids.add(r['id'])
for f in glob.glob(f'{X}/E-0099/items/hybrid/ru_*.json'):
    try:
        for x in json.load(open(f)):
            prior_docs.add(x.get('doc')); prior_ids.add(x.get('id'))
            if x.get('messages'): prior_msgs.setdefault(h(json.dumps(x['messages'])), (x.get('id'), 'E-0099'))
    except Exception: pass
PUB = json.load(open(f'{P}/zebra/public.json')); pubn = {h(p['puzzle']) for p in PUB}
res['prior_counts'] = dict(user_texts=len(prior_user), message_texts=len(prior_msgs), docs=len(prior_docs), ids=len(prior_ids), used_ids=len(U))
# MATH
res['math'] = dict(id_in_used=sorted(x['id'] for x in M if x['id'] in U), text_in_prior=[x['id'] for x in M if h(x['user']) in prior_user], dup_ids=len(M) - len({x['id'] for x in M}), dup_text=len(M) - len({h(x['user']) for x in M}))
# Zebra
zp = [h(x['user'].split('# Puzzle to Solve')[1].split('# Instruction')[0]) for x in Z]
res['zebra'] = dict(id_in_used=[x['id'] for x in Z if x['id'] in U], prompt_text_in_prior=[x['id'] for x in Z if h(x['user']) in prior_user], puzzle_in_public=sum(1 for t in zp if t in pubn), dup_ids=len(Z) - len({x['id'] for x in Z}), dup_puzzles=len(Z) - len(set(zp)))
# RULER
res['ruler'] = dict(id_in_used_or_prior=[x['id'] for x in R if x['id'] in U or x['id'] in prior_ids], doc_in_prior=[x['id'] for x in R if x['doc'] in prior_docs], messages_in_prior=[x['id'] for x in R if h(json.dumps(x['messages'])) in prior_msgs],
                    dup_ids=len(R) - len({x['id'] for x in R}), dup_docs=len(R) - len({x['doc'] for x in R}), cells=dict(collections.Counter(x['id'].split('|')[0] + '@' + x['id'].split('|')[1] for x in R)))
# cross: manifests vs E-0168 manifests
m168 = {x['id'] for x in json.load(open(f'{X}/E-0168/items/MATH_MANIFEST.json'))}; z168 = {x['id'] for x in json.load(open(f'{X}/E-0168/items/ZEBRA_MANIFEST.json'))}; r168 = {x['id'] for x in json.load(open(f'{X}/E-0168/items/RULER_MANIFEST.json'))}
res['vs_E0168_manifests'] = dict(math=len({x['id'] for x in M} & m168), zebra=len({x['id'] for x in Z} & z168), ruler=len({x['id'] for x in R} & r168))
ok = not (res['math']['id_in_used'] or res['math']['text_in_prior'] or res['math']['dup_ids'] or res['math']['dup_text'] or res['zebra']['id_in_used'] or res['zebra']['prompt_text_in_prior'] or res['zebra']['puzzle_in_public'] or res['zebra']['dup_ids'] or res['zebra']['dup_puzzles']
         or res['ruler']['id_in_used_or_prior'] or res['ruler']['doc_in_prior'] or res['ruler']['messages_in_prior'] or res['ruler']['dup_ids'] or res['ruler']['dup_docs'] or any(res['vs_E0168_manifests'].values()))
res['all_fresh'] = ok; json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps({k: (v if k in ('all_fresh', 'n', 'prior_counts', 'vs_E0168_manifests') else {a: (len(b) if isinstance(b, list) else b) for a, b in v.items()}) for k, v in res.items()}, indent=1))
