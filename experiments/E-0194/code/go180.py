"""go180.py SCRIPT ARGS (step 180): runs SCRIPT as __main__, unchanged; with E180_FUSE=1 state180.on() is called at the end of kern158.install() (every driver with a gate per head calls it: state158.py, state159b.py), so coded writes take the two kernels of kern180.py. Without it nothing is changed. A driver that never calls kern158.install() keeps the old kernels; the last line says how many writes were launched how"""
import os, sys, atexit
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
if os.environ.get('E180_FUSE') == '1':
    import kern158 as _K; _i = _K.install
    def _install(): _i(); import state180 as Z; Z.on(); print('[k180] coded writes: kern180.py, two launches a width class', flush=True)
    _K.install = _install
    def _end(): Z = sys.modules.get('state180'); print('[k180] writes launched by python (the graph replays them):', Z.N if Z else 'none, old kernels', flush=True)
    atexit.register(_end)
sys.argv = sys.argv[1:]; __file__ = os.path.join(D, sys.argv[0]); exec(compile(open(__file__).read(), __file__, 'exec'), globals())
