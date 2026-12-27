"""joint179w.py (step 179): joint179.py with a PATH of widths for single state heads, 8 > 6 > 4 > 3 > 2 bit, each step at its own token = joint164m.py's driver (middle stores) with state179.py in place of state159b.py and the window of win179.py. Nothing is edited.
WHAT joint179.py LACKS  it has two stores, U8 (constants U8a) and A2 (A2), so a head can make one step. A path needs, per width: a store of that width in all heads, its write constants a, b, c a head (V178cw{w}_cmp.npz), its loss x a write, and a ledger that takes a head at any width
SPEC head  joint179's + "mid": [["V178w6","V178cw6"],["V178w4","V178cw4"],["V178w3","V178cw3"],["V178w2","V178cw2"]], "cells": "cells178.npz", "drop": [widths that failed]
TABLE      {"m": [[w, [head, ..]], ..], "l": [KV units as joint179]}; "s" (heads to the A2 store) still works, also in one table with m, but a head never moves again after it. A head moves at most once a token, only down, only to a width of the menu
LOSS       a head at 8 bit or in the A2 store has A2F's x as today; at 6, 4, 3, 2 bit the x of V178cw{w}; both from the first decoded token to the row's own </think>
Runs through refill179w.py --driver joint179w. OUT.s159.npz in place of OUT.s158.npz (state159b.py)"""
def unitrow(D164,WIN,held,Row,CB,wid,use):
    """joint164m's unit row with the new bytes; every width of the menu below the head's present one is allowed"""
    U=D164.unitrow(Row,CB[0],CB[1],WIN)
    class UnitW(U):
        def __init__(s,nb,M,p,tab):
            s.st={int(n):{k:e[k] for k in('m','s') if k in e} for n,e in tab};s.hw={};s.path=[];assert all(set(e)<={'s','l','m'} for _,e in tab);U.__init__(s,nb,M,p,[[n,{k:v for k,v in e.items() if k=='l'}] for n,e in tab])
        def now(s): return s.sb+WIN+held(len(s.b),s.u)
        def act(s,n):
            U.act(s,n);e=s.st.pop(n,{});s.cv=[(list(g),int(w)) for w,g in e.get('m',[])]+[(list(g),None) for g in e.get('s',[])];seen=set()
            for g,w in s.cv:
                for x in g:
                    k=s.hw.get(x,0);h=8 if k==0 else wid[k-2] if k>1 else 0;to=1 if w is None else 2+wid.index(w);assert 0<=x<768 and x not in seen and k!=1,('a head moves once a token and never after the A2 store',n,x);seen.add(x);assert CB[to][x]<=CB[k][x] and (w is None or (w<h and use[to-2][x])),('not a width this head may go to',n,x,w,h)
                    s.hw[x]=to;s.sb+=CB[to][x]-CB[k][x];s.path.append((n,x,w))
                    if to==1: s.at[x]=n
            s.ncv+=len(s.cv)
            if s.x and len(s.at)==768: s.x=False;s.sx=n
        def where(s): return [[s.hw.get(32*q+h,0) for h in range(32)] for q in range(24)]
    return UnitW
def text():
    import joint164m,win179;s,F=joint164m.text()
    for a,b in(("state159b as S158,joint164m as D158","state179 as S158,joint179w as D158"),("S158.install(len(rows),SPEC.get('mid',[]));","S158.menu(SPEC);S158.install(len(rows),SPEC.get('mid',[]));"),
        ("_c[0]=D164.both(D158.tabrow(*_a),D158.unitrow(*_a))","_c[0]=D158.unitrow(D164,W9.WIN,W9.held,Row,_a[1],_a[4],_a[5])"),
        # x by store: 0 first and 1 A2 = A2F of the row, 2 .. = that store's own (every row of these specs has A2F: xl_install)
        ("torch.tensor(XL.X[:,j,h],device=x.device)[:,None]","(torch.tensor(XL.X[:,j,h],device=x.device)[:,None] if k<2 else float(S158.X.xl[k-2][j,h]))"),
        ("mx=torch.tensor([1. if a<2 else 1+float(S158.X.M[a-2].F[z][0][S158.X.M[a-2].L[z].heads[h][2]+200]) for h,a in enumerate(k)],device=y.device).double()","mx=torch.tensor([float(XL.X[r,z,h] if a<2 else S158.X.xl[a-2][z,h]) for h,a in enumerate(k)],device=y.device).double()"),
        ("w=(1+torch.tensor(XL.X[r,z],device=y.device).double()*bool(XL.on[r]))*mx;","w=1+mx*bool(XL.on[r]);")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return win179.adapt(s,False),F
