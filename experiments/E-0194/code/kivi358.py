"""kivi358.py (= kivi355.py on kp358) SCRIPT ARGS (step 355): SCRIPT with the PROMPT RUN EXACT, KV and STATE, and coded once at its end, as KIVI, the user's KIVICache, GGA+PW and the model itself do. kp358/win179.py for win179, kp358/chunk169.py for chunk169; nothing else changes.
Env G353 as kivi353.py. KX355=old: the rule of all runs before 12-31 (positive control of the gate). GATE355=DIR: the first 3 prompts' K, V, attention output, exact and coded state are kept there for gate355.py.
All names live in class K355, since the text run below fills this module's globals (kivi353.py's guard died of that)"""
import os,sys
class K355:
    import atexit,importlib.util as iu
    h=os.path.dirname(os.path.abspath(__file__));m={};n=[0];c=dict(ids=None,k=-1,o={})
    @classmethod
    def load(k,name,f):
        assert name not in sys.modules,name;s=k.iu.spec_from_file_location(name,f);m=k.iu.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);k.m[name]=m
    @classmethod
    def seeA(k,what,i,*a):
        import torch;c=k.c
        if what=='A':
            ids,K,V,o=a
            c['ids']=list(ids)
            if c['k']<3: c['o'][f'A{i}']=(K.detach().float().cpu(),V.detach().float().cpu(),o[:,-1:].detach().float().cpu())
    @classmethod
    def seeS(k,what,l,x,y):
        if l in k.c.setdefault('s',{}) or k.c['k']<0: k.put();k.c.update(k=k.c['k']+1,o={})      # the first recurrent layer of the next prompt
        k.c['s'][l]=(x.detach().float().cpu(),y.detach().float().cpu())
    @classmethod
    def seeC(k,x,y,r,w,first):
        import torch;z=k.c.setdefault('codes',[])
        if len(z)<64 and x.shape[1]>=256: z.append((x.detach().float().cpu(),y.detach().float().cpu(),r,w,first));torch.save(z,os.path.join(os.environ['GATE355'],'codes.pt'))
    @classmethod
    def put(k):
        import torch;c=k.c
        if 0<=c['k']<3: torch.save(dict(ids=c['ids'],o=c['o'],s=c.get('s',{})),os.path.join(os.environ['GATE355'],f'p{c["k"]}.pt'))
        c['s']={}
    @classmethod
    def end(k):
        a=getattr(k.m['win179'].S,'kp353',0) if 'win179' in k.m else 0;c=k.m['chunk169'].CK if 'chunk169' in k.m else {};print(f"[k355] prompt attention passes on exact K and V: {a}; state pieces carried on exact: {c.get('exact355',0)}, coded at a prompt's end: {c.get('ends355',0)}",flush=True)
        if os.environ.get('GATE355'): k.put()
sys.path.insert(0,K355.h)
if os.environ.get('KX355')!='old':
    K355.load('chunk169',os.path.join(K355.h,'kp358','chunk169.py'));K355.load('win179',os.path.join(K355.h,'kp358','win179.py'))
    if os.environ.get('GATE355'): K355.m['win179'].S.see355=K355.seeA;K355.m['win179'].S.seeC=K355.seeC;K355.m['chunk169'].CK['see355']=K355.seeS
os.environ['RF_SAVE']='';K355.atexit.register(K355.end)
K355.g=os.environ.get('G353');sys.argv=([os.path.join(K355.h,K355.g)] if K355.g else [])+sys.argv[1:];K355.f=sys.argv[0] if K355.g else os.path.join(K355.h,sys.argv[0]);sys.argv[0]=K355.f;__file__=K355.f;exec(compile(open(K355.f).read(),K355.f,'exec'),globals())
