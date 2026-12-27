"""go181.py SCRIPT ARGS: go180.py with its hook in a closure. SCRIPT is executed in these same globals and one of ours sets _i to a number: go180's hook then failed with "'int' object is not callable" (r2820, r2821)"""
import os, sys
def _hook():
    import atexit, kern158 as K
    old = K.install
    def install():
        old(); import state180 as Z; Z.on(); print('[k180] coded writes: kern180.py, two launches a width class', flush=True)
    def end(): Z = sys.modules.get('state180'); print('[k180] writes launched by python (the graph replays them):', Z.N if Z else 'none, old kernels', flush=True)
    K.install = install; atexit.register(end)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get('E180_FUSE') == '1': _hook()
sys.argv = sys.argv[1:]; __file__ = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[0]); exec(compile(open(__file__).read(), __file__, 'exec'), globals())
