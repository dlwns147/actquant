"""Dry run of search.py --niche_noise (2026-11-04): no model, no evaluation. Builds the Search object of an existing stage-1 run
(its results.txt args) with a stub evaluator, fits the run's surrogate on its archive and calls _next_niche once; reports the band,
the feasible pool, the picks' novelty / predicted band excess / cost, and the time, next to the plain _next picks.
    python tests/dry_niche.py <search dir> <iteration> "<a,b>"      (cpu_job.sh: inside the image)"""
import ast, json, os, sys, time, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import search as S

D, IT, NZ = sys.argv[1], int(sys.argv[2]), sys.argv[3]
class _Ev:
    def __init__(self, *a, **k): pass
S.LlamaEvaluator = _Ev
src = open(S.__file__).read(); blk = src[src.index('    parser = argparse.ArgumentParser()'):src.index('    cfgs = parser.parse_args()')]
ns = {'argparse': S.argparse, '_kvrot_args': S._kvrot_args}; exec('\n'.join(l[4:] for l in blk.split('\n')), ns)
args = vars(ns['parser'].parse_args([]))
for line in open(f'{D}/results.txt'):
    if ': ' not in line or line.startswith('Total time'): continue
    k, v = line.rstrip('\n').split(': ', 1)
    if k not in args: continue
    try: args[k] = ast.literal_eval(v)
    except (ValueError, SyntaxError): args[k] = v
args.pop('keep_last_prefill', None); args.update(niche_noise=NZ, resume=None, save='/tmp/dry_niche')
acc = types.SimpleNamespace(print=print, is_main_process=True, wait_for_everyone=lambda: None)
config = json.load(open(args['config']))[args['model_name']]
eng = S.Search(config=config, accelerator=acc, device_map=None, kwargs=dict(args))
A = json.load(open(f'{D}/iter_{IT}.stats'))['archive']
t0 = time.time(); pred, _ = eng._fit_predictor(A, device='cpu'); print(f'surrogate fit {time.time() - t0:.1f} s', flush=True)
a0, b0 = map(float, NZ.replace(',', ' ').split())
j = np.array([x[1] for x in A]); c = np.array([x[2] for x in A]); o = np.argsort(c, kind='stable'); cs, fr = c[o], np.minimum.accumulate(j[o])
front = lambda q: fr[np.clip(np.searchsorted(cs, q, 'right') - 1, 0, len(cs) - 1)]
from utils.func import get_net_info
frozen = {n.split('.', 1)[1].split('.')[0] for n in eng.search_space.pass_module['w']}
gkey = {'mlp': 'attn_wbits', 'self_attn': 'mlp_wbits'}.get(next(iter(frozen)), '') if eng.comp_obj[0] == 'wbits' and len(frozen) == 1 else ''
sub = np.linspace(0, len(A) - 1, 64).astype(int)
k1, k0 = np.polyfit(c[sub], [get_net_info(A[i][0], config, eng.group_size, n_token=eng.n_token, attn_sink=eng.attn_sink)[gkey] for i in sub], 1) if gkey else (1.0, 0.0)
sdd = lambda q: np.exp(a0 + b0 * (k0 + k1 * np.asarray(q)))
X = eng._encode_archive(A, eng.search_space.encode, '_enc_cache'); band = np.log(j) - np.log(front(c)) <= 1.96 * sdd(c)
print(f'group cost key {gkey or "stored"} = {k0:+.4f} + {k1:.4f} x stored', flush=True)
def _plain(a, p, k):
    eng.niche_noise = ''
    try: return eng._next(a, p, k)
    finally: eng.niche_noise = NZ
for name, fn in (('niche', eng._next_niche), ('plain', _plain)):
    t0 = time.time()
    try:
        cand, cp = fn(A, pred, eng.n_iter)
    except Exception as ex:
        print(f'{name}: {type(ex).__name__} {ex}', flush=True); continue
    E = np.array([eng.search_space.encode(x) for x in cand])
    cc = np.array([get_net_info(x, config, eng.group_size, n_token=eng.n_token, attn_sink=eng.attn_sink)[eng.comp_obj[0]] for x in cand])
    nov = (E[:, None, :] != X[band][None]).sum(2).min(1); ex_ = (np.log(cp[:, 0]) - np.log(front(cc))) / (1.96 * sdd(cc))
    print(f'{name}: {len(cand)} picks in {time.time() - t0:.0f} s | novelty to the band (slots) median {np.median(nov):.0f} [{nov.min()}, {nov.max()}] | '
          f'predicted band excess median {np.median(ex_):+.2f} (<= 1 in band) | cost {cc.min():.2f}-{cc.max():.2f}; band {int(band.sum())} / {len(A)}', flush=True)
