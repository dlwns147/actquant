"""cpu146o.py: CPU test of peak146o.py = cpu146n.py's, and the stand-in for the engine now ENDS THE ROW as br185.fin does (items None, lens 0, done popped) before finish() runs: what r1926 died of and cpu146.py did not do"""
import os
def go(Mo):
    s=open(os.path.join(Mo.CODE,'cpu146.py')).read();a="e.step(sl,None,1);it['_gen'].append(0)\n"
    for a,b in((" and cnt[0] and cnt[1]"," and not cnt[0] and cnt[1]==2*(x['n_end']-1),(done,cnt)"),(a,a+"        sl.items[0]=None;sl.lens[0]=0;sl.done.pop(0,None)      # br185.fin\n"),
        ("k=mk146.check(q","kd and [__import__('shutil').copy(out+e,f'{kd}/{Mo.CPS}.jsonl'+e) for e in('.p146n.npz','.raw146.json') if os.path.exists(out+e)];k=mk146.check(q")): assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
    n=dict(__name__='cpu146');exec(compile(s,'cpu146.py','exec'),n);n['go'](Mo)
