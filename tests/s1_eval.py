"""Evaluate configs through search.py's own evaluation path (2026-11-05): builds the Search object of an existing stage-1 run from its
results.txt args (real evaluator, the run's protocol, background and GPU kind) and calls Search._evaluate on the configs of a stats
file, so the values are on the stage-1 archive's scale by construction (the rescore path disagreed with the archive at 8K).
    python tests/s1_eval.py <search dir> <stats with archive> <out json> [first n | comma list of archive indices]"""
import ast, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import search as S
D, ST, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; SEL = sys.argv[4] if len(sys.argv) > 4 else ''
src = open(S.__file__).read(); blk = src[src.index('    parser = argparse.ArgumentParser()'):src.index('    cfgs = parser.parse_args()')]
ns = {'argparse': S.argparse, '_kvrot_args': S._kvrot_args}; exec('\n'.join(l[4:] for l in blk.split('\n')), ns)
args = vars(ns['parser'].parse_args([]))
for line in open(f'{D}/results.txt'):
    if ': ' not in line or line.startswith('Total time'): continue
    k, v = line.rstrip('\n').split(': ', 1)
    if k not in args: continue
    try: args[k] = ast.literal_eval(v)
    except (ValueError, SyntaxError): args[k] = v
keep = True; args.pop('keep_last_prefill', None)   # every stage-1 search since 10-30 ran with KEEP_LAST_PREFILL=1
if keep:
    import utils.eval as _ue; _ue.KEEP_LAST_PREFILL = True
args.update(resume=None, save='/tmp/s1_eval', iterations=0, gpu_id='0')
import types
S.set_seed(args['seed']); S._kvrot_setup(types.SimpleNamespace(**args))
config = json.load(open(args['config']))[args['model_name']]
acc, dm = S.init_accelerator(args['gpu_id'], config)
eng = S.Search(config=config, accelerator=acc, device_map=dm, kwargs=dict(args))
A = json.load(open(ST))['archive']
U = [int(x) for x in SEL.split(',')] if ',' in SEL else list(range(int(SEL) if SEL else len(A)))
m, c = eng._evaluate([A[u][0] for u in U], acc)
json.dump([dict(u=u, j=float(x), stored=float(A[u][1])) for u, x in zip(U, m)], open(OUT, 'w'), indent=1)
for u, x in zip(U, m): print(f'[s1_eval] u {u}: J {x:.5f} (stored {A[u][1]:.5f})', flush=True)
