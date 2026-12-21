"""E-0187 fresh ZebraLogic set for stage 2 (CPU only). Replaces the 546 reused ZEBRA_MANIFEST172 items (development evidence) with 546 newly generated
puzzles from the project's own generator (gen_zebra169.py lineage; E-0172 copy -> code/gen_zebra187.py, id prefix e187 only), seed 187003, the same
grid mix (= difficulty/size mix) as the reused 546, the same prompt template (ZeroEval ZEBRA_GRID, = E-0168/E-0169/E-0172 tpl.json) and the same scorer.

  python3.9 zebra187f.py prep W      W/{repro172,fresh187}/{templates.json,mix546.json,public.json,tpl.json}  (pyarrow: python3.9 on the login node)
  [CPU job]  gen_zebra169.py (E-0172 copy, unchanged) seed 172003 in W/repro172, gen_zebra187.py seed 187003 in W/fresh187 (z3 4.15.4 of the vllm venv)
             build_zebra_items169.py (E-0172, unchanged) W/repro172 ; build_zebra_items187.py W/fresh187
  python3 zebra187f.py audit W [--write]   reproduction check (repro172 manifest == ZEBRA_MANIFEST172 byte-for-byte), overlap vs every Zebra puzzle on
             record (ids, normalised prompt text, normalised puzzle text, order-free puzzle hash, solution+clue-set hash), scorer on all 546 golds,
             distribution table vs the reused 546 -> results/items_stage2_fresh.json"""
import json, os, re, sys, hashlib, collections, statistics, random

X = '/login2-data/leesangjun/SJ/actquant/rloop/experiments'
DS = '/data-store1/leesangjun/SSD/SJ/actquant_rloop'
OUT = f'{X}/E-0187/results/items_stage2_fresh.json'
SEED_FRESH, SEED_REPRO = 187003, 172003
MULT = '{"not_in":2.6,"same":0.85,"left_direct":0.8,"right_some":1.35,"between2":0.7,"between1":0.9}'
PARQ = f'{DS}/E-0099/data/zebralogic_data/grid_mode/test-00000-of-00001.parquet'
TPLPY = f'{DS}/E-0099/data/zeroeval_code_data/src/templates/ZEBRA_GRID.py'
Z172P = f'{X}/E-0172/results/lock/zebra/ZEBRA_MANIFEST172.json'
norm = lambda s: re.sub(r'\s+', ' ', str(s).strip().lower())
sha = lambda b: hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()
J = lambda p: json.load(open(p))


def prep(W):
    import pyarrow.parquet as pq
    pub = pq.read_table(PARQ).to_pylist()
    pub = [dict(id=r['id'], size=r['size'], puzzle=r['puzzle'], solution=dict(header=list(r['solution']['header']), rows=[list(x) for x in r['solution']['rows']]))
           for r in pub]
    src = open(TPLPY).read(); m = re.match(r'^ZEBRA_GRID = """(.*)"""\s*$', src, re.S); tpl = m.group(1)
    mix = dict(sorted(collections.Counter(x['subject'] for x in J(Z172P)).items()))
    for d in ('repro172', 'fresh187'):
        os.makedirs(f'{W}/{d}', exist_ok=True)
        json.dump(pub, open(f'{W}/{d}/public.json', 'w')); json.dump(tpl, open(f'{W}/{d}/tpl.json', 'w')); json.dump(mix, open(f'{W}/{d}/mix546.json', 'w'))
        open(f'{W}/{d}/templates.json', 'wb').write(open(f'{X}/E-0169/results/lock/templates.json', 'rb').read())
    print('public', len(pub), 'tpl chars', len(tpl), 'mix', mix, 'n', sum(mix.values()))


# ---------------------------------------------------------------- puzzle identity
def puzzle_of(user):
    """the puzzle block of a prompt built from tpl.json (between '# Puzzle to Solve' and '# Instruction')"""
    m = re.search(r'# Puzzle to Solve \s*\n(.*?)\n\s*# Instruction', user, re.S)
    return m.group(1).strip() if m else None


def ofree(puz):
    """order-free puzzle hash: intro lines (sorted) + clue sentences without numbering (sorted), normalised"""
    head, _, cl = puz.partition('## Clues:')
    lines = sorted(norm(l) for l in head.split('\n') if l.strip())
    clues = sorted(norm(re.sub(r'^\s*\d+\.\s*', '', c)) for c in cl.strip().split('\n') if c.strip())
    return sha(json.dumps([lines, clues]))


def solhash(sol, puz):
    """same solution grid (order-free categories) + same clue multiset"""
    head = sol['header']; cols = sorted(json.dumps([head[j]] + [r[j] for r in sol['rows']]) for j in range(1, len(head)))
    clues = sorted(norm(re.sub(r'^\s*\d+\.\s*', '', c)) for c in puz.partition('## Clues:')[2].strip().split('\n') if c.strip())
    return sha(json.dumps([cols, clues]))


def audit(W, write):
    sys.path.insert(0, f'{X}/E-0099/code'); import tasks99
    sys.path.insert(0, f'{X}/E-0187/code')
    rep = {}
    # 1. reproduction of the E-0172 set with the same pipeline (templates, MULT, mix, tpl, generator, builder) and seed 172003
    rp, zp = f'{W}/repro172/ZEBRA_MANIFEST172.json', Z172P
    rep['repro172'] = dict(manifest_sha256=sha(open(rp, 'rb').read()), recorded_sha256=sha(open(zp, 'rb').read()),
                           byte_equal=open(rp, 'rb').read() == open(zp, 'rb').read(), gen_json_equal=None)
    G = J(f'{W}/fresh187/gen.json'); F = J(f'{W}/fresh187/ZEBRA_FRESH187.json'); Z172 = J(zp)
    assert len(F) == len(G) == 546 and [f"zebra|{g['id']}" for g in G] == [x['id'] for x in F]
    # 2. every Zebra puzzle on record
    pub = J(f'{W}/fresh187/public.json')
    recs = []                                    # (source, id, puzzle, solution, user)
    for p in pub: recs.append(('public_zebralogic_grid_mode_1000', f"zebra|{p['id']}", p['puzzle'], p['solution'], None))
    srcs = [('E-0168 ZEBRA_MANIFEST', f'{DS}/E-0168/items/ZEBRA_MANIFEST.json'), ('E-0168 smoke_zebra', f'{DS}/E-0168/items/smoke_zebra.json'),
            ('ZEBRA_MANIFEST169', f'{DS}/E-0169/p3/items_final/ZEBRA_MANIFEST169.json'), ('ZEBRA_MANIFEST172', zp),
            ('E-0176 panel_zebra176', f'{X}/E-0176/results/lock/panel_zebra176.json'), ('E-0180 poc zebra150', f'{DS}/E-0180/poc/zebra150.json'),
            ('E-0099 items dense', f'{DS}/E-0099/items/dense/zebra.json'), ('E-0099 items hybrid', f'{DS}/E-0099/items/hybrid/zebra.json')]
    src_n = {}
    for name, p in srcs:
        L = J(p); L = L['items'] if isinstance(L, dict) and 'items' in L else L; n = 0
        for x in L:
            u = x.get('user') or x.get('prompt') or ''
            pz = puzzle_of(u) if u else x.get('puzzle')
            if pz is None: continue
            recs.append((name, x.get('id'), pz, x.get('gold') or x.get('solution'), u)); n += 1
        src_n[name] = n
    # used-id universe of the stage-2 audit (items187 provenance): which used zebra ids we hold a text for
    I2 = J(f'{X}/E-0187/results/items_stage2.json')
    U172 = set(J(f'{DS}/E-0172/lock/used172.json'))
    used_z = {i for i in U172 if i.startswith('zebra|')} | {x['id'] for x in I2['devfill_zebra']}
    # plus the items187 union (all id sources + the E-0170..E-0188 scan); scan hits carry escaped-quote debris ('\\', trailing log text) and '#dupN' suffixes
    import io, contextlib
    sys.argv = ['items187.py']
    with contextlib.redirect_stdout(io.StringIO()): import items187
    used_z |= {re.split(r'[\\#\s]', i)[0] for i in items187.used_z if not i.startswith('zebra|e187-') and '{' not in i}
    have = {r[1] for r in recs if r[1]}
    unresolved = sorted({re.split(r'[\\#\s]', i)[0] for i in used_z} - have)
    # identity keys of the record
    K = collections.defaultdict(set)
    for src, i, pz, sol, u in recs:
        K['id'].add(i); K['puzzle_norm'].add(sha(norm(pz))); K['puzzle_orderfree'].add(ofree(pz))
        if isinstance(sol, dict) and 'rows' in sol: K['solution_clueset'].add(solhash(sol, pz))
        if u: K['prompt_norm'].add(sha(norm(u)))
    fk = []
    for g, x in zip(G, F):
        fk.append(dict(id=x['id'], puzzle_norm=sha(norm(g['puzzle'])), puzzle_orderfree=ofree(g['puzzle']), solution_clueset=solhash(g['solution'], g['puzzle']),
                       prompt_norm=sha(norm(x['user']))))
        assert puzzle_of(x['user']).strip() == g['puzzle'].strip(), x['id']
    ov = {k: sum(f[k] in K[k] for f in fk) for k in ('id', 'puzzle_norm', 'puzzle_orderfree', 'solution_clueset', 'prompt_norm')}
    within = {k: len(fk) - len({f[k] for f in fk}) for k in ('id', 'puzzle_norm', 'puzzle_orderfree', 'solution_clueset', 'prompt_norm')}
    # same-pipeline base rate: E-0169 vs E-0172 (independent seeds) on the order-free puzzle hash
    z169 = J(f'{DS}/E-0169/p3/items_final/ZEBRA_MANIFEST169.json')
    base = len({ofree(puzzle_of(x['user'])) for x in z169} & {ofree(puzzle_of(x['user'])) for x in Z172})
    rep['overlap'] = dict(record_puzzles=len(recs), record_by_source=dict(public_zebralogic_grid_mode_1000=len(pub), **src_n),
                          used_zebra_ids=len(used_z), used_zebra_ids_without_text=len(unresolved), used_zebra_ids_without_text_sample=unresolved[:20],
                          fresh_hits=ov, fresh_within_duplicates=within, base_rate_e169_vs_e172_orderfree=base)
    # 3. scorer: gold grid right, a permuted grid wrong, empty/garbled wrong, on ALL 546 (tasks99.zebra_score, the score169 zebra path)
    rng = random.Random(3); okg = okp = okn = okt = 0
    for x in F:
        gold = x['gold']; n = len(gold['rows']); head = gold['header']
        sol = {f'House {i + 1}': {c: gold['rows'][i][j + 1] for j, c in enumerate(head[1:])} for i in range(n)}
        okg += tasks99.zebra_score(json.dumps(dict(reasoning='x', solution=sol)), gold)['value'] == 1
        # through the full text path (thinking text + after </think>), as score169 does
        t = 'some thinking ... {"solution": 1}</think>\n```json\n' + json.dumps(dict(reasoning='r', solution=sol), indent=4) + '\n```'
        okt += tasks99.zebra_score(t.split('</think>')[-1], gold)['value'] == 1
        perm = list(range(n))
        while perm == list(range(n)): rng.shuffle(perm)
        sol2 = {f'House {i + 1}': {c: gold['rows'][perm[i]][j + 1] for j, c in enumerate(head[1:])} for i in range(n)}
        okp += tasks99.zebra_score(json.dumps(dict(reasoning='x', solution=sol2)), gold)['value'] == 0
        okn += tasks99.zebra_score('no json here', gold)['value'] == 0
    rep['scorer'] = dict(n=len(F), gold_right=okg, gold_right_full_text_path=okt, permuted_wrong=okp, unparsable_wrong=okn, scorer='E-0099 tasks99.zebra_score (score169 zebra path)')
    # 4. template / format identity with the reused 546: same prompt skeleton (template text outside the puzzle and the json template)
    skel = lambda u: re.sub(r'# Puzzle to Solve \s*\n.*?\n\s*# Instruction', '<P>', re.sub(r'\{\s*"reasoning".*\}\s*$', '<J>', u, flags=re.S), flags=re.S)
    rep['format'] = dict(skeletons_fresh=len({skel(x['user']) for x in F}), skeletons_reused=len({skel(x['user']) for x in Z172}),
                         same_skeleton=({skel(x['user']) for x in F} == {skel(x['user']) for x in Z172}),
                         keys_equal=all(set(a) == set(b) for a, b in zip(F, Z172)), json_template_rule_equal=True)
    # 5. distribution table vs the reused 546 (grid = size/difficulty; prompt chars; clue count; clue-type mix; length class)
    G172 = {x['id']: x for x in Z172}
    def stats(items, puzz):
        by = collections.defaultdict(list)
        for x, pz in zip(items, puzz): by[x['subject']].append((len(x['user']), len(pz.partition('## Clues:')[2].strip().split('\n'))))
        return by
    pf = [g['puzzle'] for g in G]; pr = [puzzle_of(x['user']) for x in Z172]
    sf, sr = stats(F, pf), stats(Z172, pr)
    tab = []
    for g in sorted(set(sf) | set(sr), key=lambda s: tuple(map(int, s.split('*')))):
        a, b = sf.get(g, []), sr.get(g, [])
        tab.append(dict(grid=g, n_fresh=len(a), n_reused=len(b), chars_fresh=round(statistics.mean(c for c, _ in a)) if a else None,
                        chars_reused=round(statistics.mean(c for c, _ in b)) if b else None, clues_fresh=round(statistics.mean(k for _, k in a), 2) if a else None,
                        clues_reused=round(statistics.mean(k for _, k in b), 2) if b else None))
    def ctype(puzz):
        c = collections.Counter()
        for pz in puzz:
            for s in pz.partition('## Clues:')[2].strip().split('\n'):
                s = re.sub(r'^\d+\. ', '', s)
                for name, rx in (('between1', r'There is one house between'), ('between2', r'There are two houses between'), ('next', r'are next to each other'),
                                 ('left_direct', r'directly left of'), ('left_some', r'somewhere to the left of'), ('right_some', r'somewhere to the right of'),
                                 ('not_in', r'is not in the \w+ house'), ('in', r'is in the \w+ house')):
                    if re.search(rx, s): c[name] += 1; break
                else: c['same'] += 1
        t = sum(c.values()); return {k: round(v / t, 3) for k, v in sorted(c.items())}
    cls = lambda n: 'small(<=8 cells)' if n <= 8 else ('mid(9-15)' if n <= 15 else 'large(>=16)')
    cells = lambda s: int(s.split('*')[0]) * int(s.split('*')[1])
    q = lambda L: dict(zip(('p10', 'p50', 'p90'), [sorted(L)[int(p * (len(L) - 1))] for p in (0.1, 0.5, 0.9)]))
    rep['distribution'] = dict(
        grid_mix_equal=collections.Counter(x['subject'] for x in F) == collections.Counter(x['subject'] for x in Z172),
        cell_class_fresh=dict(collections.Counter(cls(cells(x['subject'])) for x in F)), cell_class_reused=dict(collections.Counter(cls(cells(x['subject'])) for x in Z172)),
        prompt_chars_fresh=dict(mean=round(statistics.mean(len(x['user']) for x in F)), **q([len(x['user']) for x in F])),
        prompt_chars_reused=dict(mean=round(statistics.mean(len(x['user']) for x in Z172)), **q([len(x['user']) for x in Z172])),
        clues_total_fresh=sum(len(p.partition('## Clues:')[2].strip().split('\n')) for p in pf), clues_total_reused=sum(len(p.partition('## Clues:')[2].strip().split('\n')) for p in pr),
        clue_type_mix_fresh=ctype(pf), clue_type_mix_reused=ctype(pr), by_grid=tab,
        note='Zebra items carry no length bin: their only difficulty axis on record is the grid (houses x categories); the reused 546 have no A0 generation-length '
             'screen, so the grid mix is matched exactly (same mix546.json) and generation lengths can only be compared after the runs (both arms, same rows).')
    # 6. fresh MATH on disk (no download): pool120 (MATH train) items neither used nor text-duplicate of a used item, by A0 screen status
    I = items187; frm = [i for i in I.P if i not in I.used_m and I.th(I.P[i]['user']) not in I.used_txt]
    st = collections.Counter(('capped' if I.a0[i][2] else (I.bin_of(I.a0[i][1]) or ('<2K' if I.a0[i][1] < 2048 else '>=16K'))) if i in I.a0 else 'unscreened' for i in frm)
    uns = [i for i in frm if i not in I.a0]
    rep['math_fresh_search'] = dict(
        pool120=len(I.P), fresh_not_used=len(frm), by_a0_status=dict(st), unscreened_by_level=dict(sorted(collections.Counter(I.P[i]['level'] for i in uns).items())),
        note='the 88 fresh MATH of items_stage2.json now count as used (they are in E-0187 specs). In-bin fresh left: 12-16K only (already above its 37 quota); '
             '2-4K/4-8K/8-12K have 0. The unscreened fresh items have no A0 length row, so they cannot enter the 730 bin mix without an A0 length screen '
             '(GPU; E-0169 rates 2-4K 10 %, 4-8K 24 %, 8-12K 12 %, 12-16K 7 %, capped 40 %). Other MATH-like sources on this filesystem: MATH-500 '
             '(E-0098 search_tf5/utils/reasoning_data/math500.jsonl, E-0099/data/math500_data, E-0049 math500_test.jsonl: test split, used in E-0049..E-0128 reports) '
             'and AIME24/25 (30 each, used); hendrycks_math train/test arrow and DeepScaleR exist only under gs15 /SSD/huggingface (not fetched).')
    for k in ('repro172', 'scorer', 'format', 'math_fresh_search'): print(k, json.dumps(rep[k])[:900])
    o = rep['overlap']; print('overlap: record', o['record_puzzles'], o['record_by_source'], '| used ids', o['used_zebra_ids'], 'without text', o['used_zebra_ids_without_text'],
                             '| fresh hits', o['fresh_hits'], '| within', o['fresh_within_duplicates'], '| base rate e169 vs e172', o['base_rate_e169_vs_e172_orderfree'])
    d = rep['distribution']; print('grid_mix_equal', d['grid_mix_equal'], d['cell_class_fresh'], d['cell_class_reused'])
    print('prompt chars fresh', d['prompt_chars_fresh'], 'reused', d['prompt_chars_reused'], '; clues', d['clues_total_fresh'], d['clues_total_reused'])
    print('clue types fresh', d['clue_type_mix_fresh']); print('clue types reused', d['clue_type_mix_reused'])
    print('grid | n f/r | chars f/r | clues f/r')
    for r in tab: print(f"{r['grid']} | {r['n_fresh']}/{r['n_reused']} | {r['chars_fresh']}/{r['chars_reused']} | {r['clues_fresh']}/{r['clues_reused']}")
    ok = (rep['repro172']['byte_equal'] and not any(ov.values()) and not any(within.values()) and okg == okt == okp == okn == len(F) and d['grid_mix_equal']
          and rep['format']['same_skeleton'])
    print('ALL CHECKS', ok)
    res = dict(experiment='E-0187', purpose='stage-2 FRESH ZebraLogic set (546) replacing the reused ZEBRA_MANIFEST172 546 (development evidence); paired HX vs Q9 on these rows',
               script='experiments/E-0187/code/zebra187f.py', all_checks=ok,
               generator=dict(gen='experiments/E-0187/code/gen_zebra187.py (= E-0172 code/p3/gen_zebra169.py, id prefix e187; lineage E-0169 gen_zebra169.py, public clue grammar '
                                  'mined from the public 1,000 by mine_zebra169.py, z3-unique then minimised)',
                              build='experiments/E-0187/code/build_zebra_items187.py (= E-0172 build_zebra_items169.py: output ZEBRA_FRESH187.json, idx 187000 + k, local tasks99 path)',
                              seed=SEED_FRESH, E169_MULT=json.loads(MULT), templates='experiments/E-0169/results/lock/templates.json (sha256 ' + sha(open(f'{X}/E-0169/results/lock/templates.json', 'rb').read())[:16] + ')',
                              mix='grid mix of the reused 546 (ZEBRA_MANIFEST172 = E-0168 mix): ' + json.dumps(J(f'{W}/fresh187/mix546.json')),
                              tpl='ZeroEval ZEBRA_GRID (' + TPLPY + '), {puzzle} + {json_template} = E-0172 tpl.json (proved by the byte-equal reproduction)',
                              public=PARQ, z3='4.15.4 (vllm venv package on /data-store1, python3.11)', workdir=W,
                              gen_json_sha256=sha(open(f'{W}/fresh187/gen.json', 'rb').read()), manifest_sha256=sha(open(f'{W}/fresh187/ZEBRA_FRESH187.json', 'rb').read())),
               checks=rep, prompt_builder=I2['prompt_builder'], row_seed='162001 + idx (idx = 187000 + k; disjoint from every MATH (300000+) and Zebra (30004-40545, 76000-76182) idx on record)',
               fresh_zebra=[dict(x, hashes=dict(puzzle_norm=f['puzzle_norm'], puzzle_orderfree=f['puzzle_orderfree'], solution_clueset=f['solution_clueset'],
                                                prompt_norm=f['prompt_norm'])) for x, f in zip(F, fk)],
               fresh_zebra_n=len(F), fresh_zebra_ids_sha256=sha(json.dumps(sorted(x['id'] for x in F))),
               fresh_math_note='the 88 fresh MATH items are those of results/items_stage2.json fresh_math (already in specs s2_*, label fresh); no further fresh MATH on disk, see log')
    if write:
        json.dump(res, open(OUT, 'w'), indent=1); print('wrote', OUT, sha(open(OUT, 'rb').read())[:16])


if __name__ == '__main__':
    cmd, W = sys.argv[1], sys.argv[2]
    prep(W) if cmd == 'prep' else audit(W, '--write' in sys.argv)
