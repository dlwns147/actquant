"""read146o.py (host or container; python3; no torch) = read146n.py for peak146o.py. Names: o146ARM = spec s146ARM, o46aARM / o46bARM = specs bd46aARM / bd46bARM. Where OUT.p146.json is not there (the report died or the run was cut) it is made here from OUT.raw146.json, with peak146n.py's own report function
  check NAME.. | NAME.. as read146n.py; the table ends with the heads of the largest conversion error and their content"""
import json,sys,os,types,numpy as np
C_=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,C_)
def finish(h):
    """raw -> p146.json, p146n.npz"""
    w=json.load(open(h+'.raw146.json'));t=open(C_+'/peak146n.py').read();n=dict(__name__='x',__file__=C_+'/peak146n.py');exec(t[:t.index("if __name__!='__main__'")],n);t=n['NEW'];bad=list(w['bad']);end=w['end']
    Z=types.SimpleNamespace(S=w['S'],nm={k:v for k,v in w['nm']},gd=w['gd'],L=types.SimpleNamespace(sx=w['sx']),end=end,p=w['plen'],M=w['M'],had=w['had'],bad=bad);g=dict(Z=Z,np=np,BLK=w['blk'],KEEP=w['keep'],cu=w['gpu']!='cpu',hist=lambda on:None);exec(t[t.index('def report(out):'):],g)
    print(f"[read146o] {os.path.basename(h)}: finished from the raw records, stage '{w['stage']}'"+('' if w['stage']=='reads' else ': the reads at the end were NOT compared'),flush=True);r=g['report'](h)
    if w['last']!=end-1: bad.append(('steps',w['last'],end))
    for k,(c,o) in w['checks'].items():
        if c!=o and 'limits' not in k: bad.append((k,c-o))
    q={k:w[k] for k in('rid','group','own','j','both','M','plen','end','sx','log','base','prompt','fixed','events','checks','read_rel','unit','gpu','torch')};q.update(n=r,bad=[str(b) for b in bad],from_raw=w['stage']);json.dump(q,open(h+'.p146.json','w'));return q
def heads(h):
    if not os.path.exists(h+'.raw146.json'): return
    w=json.load(open(h+'.raw146.json'))
    if not w['err']: return
    e,c,b=(np.array(w[k]) for k in('err','content','bits'));m=np.median(c,1,keepdims=True);print(f'conversion error by head: median {np.median(e):.4f}, over 1 in {int((e>1).sum())} of {e.size}; largest:')
    for k in np.argsort(-e.ravel())[:6]: l,a=divmod(int(k),32);print(f'   layer {l} head {a}: {e[l,a]:.4g}, {b[l,0,a]} to {b[l,1,a]} bit, squared content {c[l,a]:.3g} = {c[l,a]/m[l,0]:.1e} of the layer\'s median head')
def text():
    s=open(C_+'/read146n.py').read()
    for a,b in(("h=K.E+n+'.jsonl';return","h=K.E+n+'.jsonl';os.path.exists(h+'.p146.json') or finish(h);return"),("        W={}\n","        heads(K.E+n+'.jsonl');W={}\n")): assert s.count(a)==1,a;s=s.replace(a,b)
    return s
if __name__=='__main__': exec(compile(text(),'read146o(read146n.py)','exec'),globals())
