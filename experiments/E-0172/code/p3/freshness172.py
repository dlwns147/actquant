"""E-0172 p1: freshness audit of the two new manifests (MATH, ZebraLogic) and the 512 calibration prompts against every item/manifest/prompt file of E-0132..E-0172 (gs15 /SSD/actquant_rloop),
by id and by normalised text, plus the used-id universe (used172.json) and the public ZebraLogic puzzles. usage (aqrl_main): python3 freshness172.py <out.json>   (no RULER set: user G-99)"""
import json, sys, re, glob, hashlib, os, collections
X = '/SSD/actquant_rloop'; E = f'{X}/E-0172'; OUT = sys.argv[1]
norm = lambda s: re.sub(r'\s+', ' ', str(s).strip().lower()); h = lambda s: hashlib.sha256(norm(s).encode()).hexdigest()
U = set(json.load(open(f'{E}/lock/used172.json')))
M = json.load(open(f'{E}/lock/MATH_MANIFEST172.json')); Z = json.load(open(f'{E}/zebra/ZEBRA_MANIFEST172.json')); C = json.load(open(f'{E}/p1cal/prompts512_172.json'))
prior_user = {}; prior_ids = set(); files = []
pats = ['E-013[2-9]', 'E-014*', 'E-015*', 'E-016*', 'E-017[01]']
for p in pats:
    for pat in ('*item*.json', '*manifest*.json', '*MANIFEST*.json', '*prompts*.json', '*sets*.json', '*items*/*.json', 'items*/**/*.json', '*/*item*.json', '*/*/*item*.json', '*/*/*MANIFEST*.json', '*/*/*manifest*.json', '*/*/*/*MANIFEST*.json', '*/*/*/*manifest*.json', '*/*/*/*item*.json', '*/*/*prompts*.json', '*/*prompts*.json', 'p*/data/*items*.json'):
        files += glob.glob(f'{X}/{p}/{pat}', recursive=True)
files += glob.glob(f'{X}/E-0169/p3/items_final/*.json') + glob.glob(f'{X}/E-0169/p3/zebra/ZEBRA_MANIFEST169.json') + glob.glob(f'{X}/E-0169/p2/items/*.json') + glob.glob(f'{X}/E-0118/items/*.json')
files = sorted({f for f in files if os.path.getsize(f) < 1.5e8 and '/E-0172/' not in f and '/screen118' not in f and 'screen' not in os.path.basename(f) and 'strata118' not in f})
def add(d, tag):
    if isinstance(d, dict): d = d.get('items') or d.get('math') or d.get('math_A') or d.get('traces') or list(d.values())
    if not isinstance(d, list): return
    for x in d:
        if not isinstance(x, dict): continue
        if 'id' in x: prior_ids.add(x['id'])
        for k in ('user', 'puzzle', 'problem'):
            if isinstance(x.get(k), str): prior_user.setdefault(h(x[k]), (x.get('id'), tag))
for f in files:
    try: add(json.load(open(f)), f.replace(X + '/', ''))
    except Exception: pass
pool = {x['id']: x for x in json.load(open(f'{X}/E-0120/items/pool120.json'))}   # the MATH pool is a listing, not a use: only the texts of ids in the used universe count (as E-0169 p3)
for i in U:
    if i in pool: prior_user.setdefault(h(pool[i]['user']), (i, 'used pool item'))
# public puzzles
PUB = json.load(open(f'{E}/zebra/public.json')); pubn = {h(p['puzzle']) for p in PUB}
res = dict(n=dict(math=len(M), zebra=len(Z), calib=len(C)), files_read=len(files), prior_counts=dict(user_texts=len(prior_user), ids=len(prior_ids), used_ids=len(U)))
sets162 = json.load(open(f'{X}/E-0163/sets162.json')); listed = {x['id'] for k, v in sets162.items() if isinstance(v, list) for x in v if isinstance(x, dict) and 'id' in x}
zp = [h(x['user'].split('# Puzzle to Solve')[1].split('# Instruction')[0]) for x in Z]
m169 = {x['id'] for x in json.load(open(f'{X}/E-0169/p3/items_final/MATH_MANIFEST169.json'))}; z169 = {x['id'] for x in json.load(open(f'{X}/E-0169/p3/items_final/ZEBRA_MANIFEST169.json'))}
z169t = {h(x['user']) for x in json.load(open(f'{X}/E-0169/p3/items_final/ZEBRA_MANIFEST169.json'))}
p169 = {x['src_row'] for x in json.load(open(f'{X}/E-0169/p2/prompts512.json'))}
res['math'] = dict(id_in_used=[x['id'] for x in M if x['id'] in U], id_in_prior_files=[x['id'] for x in M if x['id'] in prior_ids], text_in_prior=[x['id'] for x in M if h(x['user']) in prior_user], dup_ids=len(M) - len({x['id'] for x in M}), dup_text=len(M) - len({h(x['user']) for x in M}), in_E0169_manifest=len({x['id'] for x in M} & m169), in_sets162_listing_info_only=len({x['id'] for x in M} & listed))
res['zebra'] = dict(id_in_used=[x['id'] for x in Z if x['id'] in U], id_in_prior_files=[x['id'] for x in Z if x['id'] in prior_ids], prompt_text_in_prior=[x['id'] for x in Z if h(x['user']) in prior_user], puzzle_in_public=sum(t in pubn for t in zp), puzzle_text_in_prior=sum(t in prior_user for t in zp),
                    dup_ids=len(Z) - len({x['id'] for x in Z}), dup_puzzles=len(Z) - len(set(zp)), in_E0169_manifest=len({x['id'] for x in Z} & z169), same_prompt_as_E0169=sum(h(x['user']) in z169t for x in Z))
mt = {h(x['user']) for x in M}; zt = {h(x['user']) for x in Z}
res['calib'] = dict(id_in_used=[x['id'] for x in C if x['id'] in U], src_row_in_E0169_prompts512=sum(x['src_row'] in p169 for x in C), text_in_prior=[x['id'] for x in C if h(x['user']) in prior_user], text_in_new_manifests=sum(h(x['user']) in mt or h(x['user']) in zt for x in C),
                    dup_ids=len(C) - len({x['id'] for x in C}), dup_text=len(C) - len({h(x['user']) for x in C}))
res['ok_checks'] = {}
ok = not (res['math']['id_in_used'] or res['math']['id_in_prior_files'] or res['math']['text_in_prior'] or res['math']['dup_ids'] or res['math']['dup_text'] or res['math']['in_E0169_manifest']
          or res['zebra']['id_in_used'] or res['zebra']['id_in_prior_files'] or res['zebra']['prompt_text_in_prior'] or res['zebra']['puzzle_in_public'] or res['zebra']['puzzle_text_in_prior'] or res['zebra']['dup_ids'] or res['zebra']['dup_puzzles'] or res['zebra']['in_E0169_manifest'] or res['zebra']['same_prompt_as_E0169']
          or res['calib']['id_in_used'] or res['calib']['src_row_in_E0169_prompts512'] or res['calib']['text_in_prior'] or res['calib']['text_in_new_manifests'] or res['calib']['dup_ids'] or res['calib']['dup_text'])
res['all_fresh'] = ok; json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps({k: (v if k in ('all_fresh', 'n', 'prior_counts', 'files_read') else {a: (len(b) if isinstance(b, list) else b) for a, b in v.items()}) for k, v in res.items()}, indent=1))
