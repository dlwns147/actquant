"""mk168g.py end | grade | check ...: mk168.py (not edited, its jobs are queued) for grading: a text of K8 is cut at its own last token that fits (n_end), not at the class's; and the end rule e35_d68*"""
import sys,mk168 as Q,mk144 as Z
s0="s=open(os.path.join(HERE,f)).read()"
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        import numpy as np;bad=0
        for n in v:
            try: print(n,'ledger = formula PASS',Q.check(dict(np.load(Q.E+n[n[0]=='b':]+'.jsonl.j107.npz').items()),Q.rd(n)))
            except (AssertionError,FileNotFoundError) as e: print(n,'FAIL',e);bad=1
        sys.exit(bad)
    import inspect;Z.check=Z.M.check=Q.check
    s=inspect.getsource(getattr(Z,w)).replace('d44','d68').replace('mk144.py','mk168g.py').replace('run144.sh','run168e.sh')
    if w=='grade':
        assert s.count(s0)==1;s=s.replace(s0,s0+";k=\"len(r[g]['gen'])==L)\";assert s.count(k)==1;s=s.replace(k,\"len(r[g]['gen'])==X[g]['n_end'])\")")
    ns=dict(vars(Z));ns.update(head=Q.head,check=Q.check);exec(s,ns);ns[w](*v)
