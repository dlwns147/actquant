"""chk183.py DRIVER SPEC (CPU container, run as: E180_FUSE=1 python go183.py chk183.py joint179w s179w): the driver's own text in __main__ up to the first call of the engine, as refill179k.py leaves it; then: is the new write in place, was the driver's loss taken"""
import os,sys,json
_drv183,_s=sys.argv[1:3];_f=f'/SSD/actquant_rloop/E-0191/specs/{_s}.json';_r=json.load(open(_f));os.environ.update(E93_MF=str(len(_r['rows'])));sys.argv=[_drv183+'.py','--spec',_f,'--out','/tmp/chk183']
import importlib
_t,__file__=importlib.import_module(_drv183).text();__name__='drv183';exec(compile(_t,_drv183,'exec'),globals())
class _Done(Exception): pass
def _bm(): BN.install();raise _Done
BN.main=_bm
try: main();raise SystemExit('the engine was never called')
except _Done: pass
import cmp191k as _k9183
_st183=sys.modules.get('state183')
if _drv183=='joint179p': assert _st183 is None and hasattr(_k9183.m0,'_orig'),'not the waiting hook';_k9183.m0.__closure__;print('[chk183] joint179p: the hook waits at the first cmp191k.m0; step in use',BN.ls126.step_ls.__module__,BN.ls126.step_ls.__name__)
else: _mod183=sys.modules[S158.__name__];assert _st183 and _mod183.step183 is getattr(_mod183,'step159' if _drv183=='joint179w' else 'step158') and _st183.N.get('loss_in_kernel')==1 and xl_layer(0,None,None) is None and _k9183.m0 is _st183.m0;print('[chk183]',_drv183,'step183 in place, loss taken')
print('[chk183]',_drv183,'PASS')
