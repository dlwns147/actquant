"""E-0098 exec_22 runner: run98u on engine98x (engine98x imported first; then run98u's main, same args, same re-exec at the largest MF
that fits). Rows / timing records carry e98i.e98u.x = engine98x INFO (the engine field still reads p98u-packed-<arm>).
exec_22 fix: runpy sets sys.argv[0] to run98u.py, so run98u's re-exec (os.execv with sys.argv) restarted run98u = engine98u (the first
x22 S5 bench, MF 416, ran engine98u). os.execv is wrapped to re-exec this file instead.
usage: python run98x.py --row <arm> --out <dir> --items f1[,f2..] [--n N] [--cap 16384] [--window SEC] [--no-rows]"""
import os, sys, runpy
os.environ.setdefault('E93_MF', '512')
import engine98x                              # noqa: F401  (first)
_ME = os.path.abspath(__file__); _U = os.path.join(os.path.dirname(_ME), 'run98u.py'); _execv = os.execv


def _execv_x(path, args):
    return _execv(path, [(_ME if (isinstance(a, str) and os.path.abspath(a) == _U) else a) for a in args])


os.execv = _execv_x
runpy.run_path(_U, run_name='__main__')
