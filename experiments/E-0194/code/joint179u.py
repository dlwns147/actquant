"""joint179u.py (step 179, arm 2611.38968): "its allocation, common KV code and window": the state quantizer of joint166u.py as it is (uniform state width, rounded once a token, spec uni = {b, kv, ef}; prompt in full precision, its last state rounded once), KV by win179.py like every other arm (rotated KIVI min / max, last tokens exact, window charged).
From joint166u.py's text only the state's part is taken; left out: its own KV rounding (no rotation, zero point, every token from its own step on). So no zero points in KV: 1,024 B of ends a head and block as in the other arms. Ledger: state |S| b / 8 + 393,216 + WIN + blocks at kv bit.
meta.j = SPs, x = 1, kvw = uni.kv (default 2), sched [[1, ['exact']]]. Runs through refill179.py --driver joint179u"""
import os,hashlib
def text():
    import joint166u as U,win179;F=os.path.join(U.DH_,'joint138.py');s=open(F).read();assert hashlib.md5(s.encode()).hexdigest()==U.H138;E=U.EXTRA
    for a,b in(("def kvr(x):","def levels(x):"),("    a=torch.arange(N,device=dev);p=torch.tensor(","    U.seen|=")): assert E.count(a)==1==E.count(b);i=E.index(a);E=E[:i]+E[E.index(b,i):]
    a="U.look+=1;l=levels(x[live[0]])";assert E.count(a)==1;D='# ---------------------------------------------------------------- driver\n'
    for a,b in(("J.nst+=1;return st(sl,toks,m)","J.nst+=1;uni_round(sl,eng);return st(sl,toks,m)"),(D,E+D),("any(ex) and print(f'[j107] OVER THE CAP","0 and print(f'[j107] OVER THE CAP"),("([r for r in i if J.ex[r]])","([])"),("real=[int(m)-LS+XB if e else int(m) for m,e in zip(mx,J.ex)]","real=mx"),
        ("BN.EI.MF==len(rows) and ","BN.EI.MF==len(rows) and set(UN)=={'b','kv','ef'} and all(x['meta']['j']=='SPs' and x['meta'].get('x')==1 and x['meta'].get('kvw',2)==UN['kv'] for x in rows) and "),("def finish(out):\n","def finish(out):\n    print(f'[j166u] {UN}: state {US} B, levels of the stored state counted {U.look} times',flush=True)\n")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return win179.adapt(s,False),F
