"""go183.py SCRIPT ARGS (step 183; replaces go181.py): SCRIPT runs as __main__, unchanged; with E180_FUSE=1 state183.on() is called at the end of kern158.install() (joint179, joint179w: before state158 / state179 name their step) and, for a driver that never calls it (joint179p), at the first cmp191k.m0. The last line counts what python launched (the graph replays it); 'none' = old kernels. Without E180_FUSE nothing is changed"""
import os, sys
def _hook():
    import atexit, kern158 as K, cmp191k as K9
    old, m0 = K.install, K9.m0; said = []
    def on():
        import state183 as Z; Z.on()
        if not said: said.append(1); print('[k183] coded writes: kern183.py, two launches a width class and store', flush=True)
    def install(): old(); on()
    def first(*a, **k): on(); return K9.m0(*a, **k)
    first._orig = m0; K.install = install; K9.m0 = first
    def end(): Z = sys.modules.get('state183'); print('[k183] launched by python:', Z.N if Z else 'none, old kernels', flush=True)
    atexit.register(end)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get('E180_FUSE') == '1': _hook()
sys.argv = sys.argv[1:]; __file__ = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[0]); exec(compile(open(__file__).read(), __file__, 'exec'), globals())
