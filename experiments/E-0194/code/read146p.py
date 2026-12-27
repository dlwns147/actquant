"""read146p.py (host or container; python3; no torch) = read146o.py for peak146p.py. Names: p146ARM = spec s146ARM, p46aARM / p46bARM = specs bd46aARM / bd46bARM. The table also tells the working memory of the step with the conversion apart, by layer
  check NAME.. | NAME..   as read146o.py"""
import os,sys
C_=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,C_)
from read146o import finish,heads,text
def conv(q,z):
    if not q['sx']: return
    n,w=z['n'],z['work'];i=int((n==q['sx']-1).argmax());o=w[1:].copy();o[i-1]=0;e=[(v['work'],v['layer']) for v in q['events'] if v['kind']=='state layer to the end plan'];k=int(o.argmax())+1;v=[a/1e6 for a,_ in e]
    print(f"conversion at {q['sx']}: working memory of that step {w[i]/1e6:.3f} MB; most of any other step {w[k]/1e6:.3f} at {int(n[k])}; by layer 0 to {len(v)-1}:",' '.join(f'{a:.1f}' for a in v))
if __name__=='__main__':
    s=text();a="        heads(K.E+n+'.jsonl');W={}\n";assert s.count(a)==1;exec(compile(s.replace(a,"        conv(q,z)\n"+a),'read146p(read146o.py)','exec'),globals())
