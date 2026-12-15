"""E-0126 runner: run98u's main on engine98y (arms126 rows set the state plan first; re-exec at a smaller MF re-executes THIS file, as run98x).
usage: python run126.py --row <arm> --out <dir> --items f1[,f2..] [--n N] [--cap 16384] [--window SEC] [--no-rows] [--name n]"""
import os, sys, runpy
os.environ.setdefault('E93_MF', '512')
row = sys.argv[sys.argv.index('--row') + 1]
import arms126; arms126.pre(row)
import engine98y                              # noqa: F401  (first)
arms126.add()
if os.environ.get('E126_SEED'): import sampler; sampler.SEED_BASE = int(os.environ['E126_SEED'])   # p11: engine seed = E126_SEED + idx (vLLM run125: 64000 + idx + k)
_ME = os.path.abspath(__file__); _U = os.path.join(os.environ.get('E98C') or os.path.join(os.environ['E98'], 'code'), 'run98u.py')   # gs15: E98C = e98u_code; _execv = os.execv


_execv = os.execv


def _execv_y(path, args):
    return _execv(path, [(_ME if (isinstance(a, str) and os.path.abspath(a) == _U) else a) for a in args])


os.execv = _execv_y
runpy.run_path(_U, run_name='__main__')
