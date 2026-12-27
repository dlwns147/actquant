"""cpu146n.py: CPU test of peak146n.py = cpu146.py's (text read at run time), with every read from the packed tensors; between steps the allocator is stood in for by all tensors gc sees. P146N_PLANT=dense: a decoded copy that grows is kept, and must be seen"""
import os
def go(Mo):
    s=open(os.path.join(Mo.CODE,'cpu146.py')).read()
    for a,b in((" and cnt[0] and cnt[1]"," and not cnt[0] and cnt[1]==2*(x['n_end']-1),(done,cnt)"),): assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
    a="k=mk146.check(q";assert s.count(a)==1;s=s.replace(a,"kd and __import__('shutil').copy(out+'.p146n.npz',f'{kd}/{Mo.CPS}.jsonl.p146n.npz');"+a)
    n=dict(__name__='cpu146');exec(compile(s,'cpu146.py','exec'),n);n['go'](Mo)
