"""E-0106 shared definitions: arms, cells, item files, official scorers (E-0099 tasks99 / post299 helmet / lcb99), loop flag, bytes per sequence.
Container paths (cwd = search_tf5 or anywhere); data = E-0099 assets (read only). Items written by items106.py under results/raw/items (gitignored)."""
import hashlib, json, os, re, sys
X = '/SSD/actquant_rloop/work/rloop/experiments'; E = f'{X}/E-0106'; RAW = f'{E}/results/raw'; ITEMS = f'{RAW}/items'
E99I = '/SSD/actquant_rloop/E-0099/items/hybrid'; E99P = f'{X}/E-0099/results/probes'
HEL = '/SSD/actquant_rloop/E-0099/data/helmet_data'
for p in (f'{X}/E-0099/code', f'{HEL}/pylib', f'{HEL}/repo'):
    if p not in sys.path: sys.path.append(p)

# arm -> (KV label of gen98.kv_specs / engine98i.build, kv_pick, state codec)
ARMS = {'A0': ('U16', None, None), 'K4': ('U4', None, None), 'K3': ('U3', None, None), 'K2': ('U2', None, None),
        'S5': ('U4', None, 'S2_GGA_PW'), 'K3S5': ('U3', None, 'S2_GGA_PW'), 'K2S5': ('U2', None, 'S2_GGA_PW')}
STEPS = [('A0', 'K4'), ('K4', 'K3'), ('K3', 'K2'), ('K4', 'S5'), ('K3', 'K3S5'), ('K2', 'K2S5'), ('S5', 'K3S5'), ('K3S5', 'K2S5')]

LO = ['lcb', 'zebra', 'countdown_8k', 'travel_8k']                                  # long output (bin = generated length)
RU = ['ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2']; RU_L = [8192, 16384, 32768, 65536]; RU_N = 50
HE = ['he_nq', 'he_triviaqa', 'he_hotpotqa', 'he_popqa', 'he_msmarco', 'he_trec_coarse', 'he_trec_fine', 'he_banking77', 'he_clinic150', 'he_infbench_qa', 'he_infbench_mc']
HE_L = [16384, 32768, 65536]
N_MAX = 100
k = lambda L: f'{L // 1024}k'
CELLS = LO + [f'{t}@{k(L)}' for t in RU for L in RU_L] + [f'{t}@{k(L)}' for t in HE for L in HE_L] + ['lbv2']
GROUPS = dict(lo=LO, ruler=[c for c in CELLS if c.startswith('ru_')], helmet=[c for c in CELLS if c.startswith('he_')], lbv2=['lbv2'])
task_of = lambda cell: cell.split('@')[0]
len_of = lambda cell: int(re.match(r'\d+', cell.split('@')[1]).group()) * 1024 if '@' in cell else None


def item_file(cell, smoke=False): return f'{ITEMS}/{"smoke/" if smoke else ""}{cell}.json'


def seed_of(item_id):
    """per-item sampling seed, the same in every arm (paired)."""
    return int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) % 1_000_000_007


# ---------------------------------------------------------------------------------------------- scorers
_HU = None


def HU():
    global _HU
    if _HU is None:
        import utils as U   # HELMET repo utils.py
        _HU = U
    return _HU


def helmet(task, x, text):
    """= E-0099 post299.helmet (HELMET post_process / metric per task; InfBench-MC empty-output guard of exec_3)."""
    U = HU(); t = task[3:]; a = x['gold']
    if x['meta']['group'] in ('rag', 'icl', 'rerank'): text = text.split('\n')[0]
    if t == 'msmarco':
        r = U.calculate_retrieval_metrics(results={x['qid']: U.parse_rankings(text)}, qrels={x['qid']: {c[0]: int(c[1]) for c in x['qrel']}}, k_values=[10])
        r = {kk: v for d in (r if isinstance(r, tuple) else [r]) for kk, v in d.items()}; return dict(value=float(r['NDCG@10']))
    if x['meta']['group'] == 'icl':
        p = U.parse_output(text, 'label:'); return dict(value=float(U.calculate_metrics(p, a)['exact_match']), parsed=p is not None)
    if t == 'infbench_mc':
        if not text.strip(): return dict(value=0.0, parsed=False)
        def ok(c): return bool(U.calculate_metrics(c, a)['exact_match']) and (U.normalize_answer(c) != '' or c.strip().lower() == a[0].lower())
        p = U.parse_output(text)
        return dict(value=float(ok(text) or (p is not None and ok(p)) or a[1].lower() in text.lower()), parsed=p is not None)
    m = U.calculate_metrics(text, a); p = U.parse_output(text)
    if p is not None: m = {kk: max(v, U.calculate_metrics(p, a)[kk]) for kk, v in m.items()}
    return dict(value=float(m['rougeL_f1' if t == 'infbench_qa' else 'substring_exact_match']))


def score(cell, x, text, answer_text=None):
    """official per-item score; lcb -> None (scored by lcb99.py in the sandbox job, score106.py lcb)."""
    import tasks99 as T
    t = task_of(cell)
    if t == 'lcb': return None
    if t.startswith('he_'): return helmet(t, x, text)
    if t == 'lbv2':
        s = T.score('lbv2', x, answer_text or ''); s['parsed'] = s.get('pred') is not None; return s
    s = T.score(t, x, text)
    return s


def gold_text(cell, x):
    """a text the official scorer must give full marks (gold test)."""
    t = task_of(cell); g = x['gold']
    if t == 'zebra':
        head, rows = g['header'], g['rows']
        return '</think>' + json.dumps(dict(reasoning='', solution={f'House {i + 1}': {head[j]: r[j] for j in range(1, len(head))} for i, r in enumerate(rows)}))
    if t in ('countdown_8k', 'travel_8k'): return g
    if t == 'lbv2': return f'The correct answer is ({g})'
    if t.startswith('ru_'): return ' '.join(g)
    if t == 'he_msmarco': return ' ' + g
    if t == 'he_infbench_mc': return g[1] if isinstance(g, list) else g
    if t in ('he_trec_coarse', 'he_trec_fine', 'he_banking77', 'he_clinic150'):
        a = g if isinstance(g, str) else g[0]
        while isinstance(a, list): a = a[0]
        return f'label: {a}'
    a = g if isinstance(g, str) else g[0]
    while isinstance(a, list): a = a[0]
    return a


# ---------------------------------------------------------------------------------------------- signals
def loop_flag(gen, tail=2048, pmax=512, thr=0.95):
    """the last `tail` tokens repeat with some period p <= pmax at >= thr of positions (degenerate loop)."""
    if len(gen) < tail: return False
    import numpy as np
    a = np.asarray(gen[-tail:])
    for p in range(1, pmax + 1):
        if (a[p:] == a[:-p]).mean() >= thr: return True
    return False


def summ(v):
    if not v: return None
    import numpy as np
    a = np.asarray(v, dtype=float)
    return dict(mean=round(float(a.mean()), 3), p05=round(float(np.quantile(a, 0.05)), 3), min=round(float(a.min()), 3), lt1=round(float((a < 1).mean()), 4))


def kv_bytes(eng, n):
    """bytes of one sequence's KV at length n on this engine (all attention layers): packed codes + bf16 max / min per group of G (P.G, =
    E98_KVG on engine98j) for the completed groups t = ((n - G) // G) * G (KIVI residual rule), bf16 for the rest (n - t, the ring); U16: bf16 n."""
    import packed98 as P
    G = P.G; t = ((n - G) // G) * G if n > G else 0; tot = 0
    for i in eng.att:
        (wk, wv, _), = P.stages_of(eng.probe[i], max(n, 1))[0][:1]
        if wk == 16 and wv == 16: tot += 2 * eng.nkv * n * eng.hd * 2; continue
        tot += eng.nkv * (P.part_bytes(wk, t, eng.hd) + P.part_bytes(wv, t, eng.hd)) + 2 * eng.nkv * (n - t) * eng.hd * 2
    return tot


def state_bytes_fp32(model):
    """recurrent state of every GDN layer, fp32 [H, 128, 128] (conv states are the same in every arm and are not counted)."""
    import state98f as SF
    return sum(SF._nh(m) * SF.KD * SF.VD * 4 for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet'))
