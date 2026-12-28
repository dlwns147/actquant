"""mk234.py (container, gs14): step 234, CANDIDATE PRICES WITHOUT A LABEL, all from one paired replay (refill234.py). Texts: whole given texts of arm hR (nothing lowered, calibration items, first of an item that closed and ended by itself within 12,288 new tokens), puzzles (the 61 of step 229) and maths. Heads lowered at 2,048 as in the forks
A group = 11 rows: R (the reference), N (R once more: the floor), cuts A W G Q P V D F C. Spec q179c50V_i<k>, k = 1..7 puzzles, 8 maths; mf = whole groups
CANDIDATES, sum over the text, tokens after the cut (c169): DS = sum max(0, dsur) (lead, Fable); RK = sum KL(q||p) (Gemini); CX = sum p^2 log(p/q)+^2 (Codex); OP = sum max(0, log(p2 / pq)) (Opus); FK = sum KL(p||q) (the plain rival); SO = sum s_out (lead, new: mass the sampler now gives to tokens the uncut sampler never writes)
FROZEN before any output, on the 61 puzzles, against the known loss of right puzzles with closing required (forks: A +, G -, W -1 [and -16 to -22 on long ones], Q -24.5, P -36.5, V -41.5, D, F, C larger or equal):
 PASS = min(Q,P,V,D,F,C) >= 2 x max(A,G) AND W between max(A,G) and min(Q,..) AND, over the tokens from the closing quote of the reasoning on, W >= 2 x G. A candidate that passes goes to the fresh formats (kill numbers there); of several the one with the widest gap in units of its own text-to-text error; no pick by accuracy
Forecast (lead, 12-28 23:1x): DS, RK, SO pass; CX passes; FK fails at W between (it counts changes among open choices). Gap of SO the widest"""
import json,sys
SP='/SSD/actquant_rloop/E-0191/specs/';B='/SSD/actquant_rloop/E-0194/b/';TE=248069;rd=lambda n:json.load(open(SP+n+'.json'))
g={'zebra':{},'math':{}};KP=int(sys.argv[1]) if len(sys.argv)>1 else 0
for s in '12':
    for l in open(B+f'q179c50V_hR{s}.jsonl'):
        x=json.loads(l);q=x['gen']
        if x['stopped'] and TE in q and 2560<len(q)<=12288: g['math' if x['meta']['task']=='math' else 'zebra'].setdefault(x['group'],q)
print({k:len(v) for k,v in g.items()})
S={a:rd(f'q179c50V_h{a}1') for a in 'RAWGQPVDFC'};by={a:{x['group']:x for x in d['rows']} for a,d in S.items()};h0={k:v for k,v in S['R'].items() if k not in('rows','mf')}
for a,d in S.items(): assert {k:v for k,v in d.items() if k not in('rows','mf')}==h0,a
V={a:S[a]['rows'][0]['meta']['tab'][0][1]['v'] for a in S if a!='R'};print({a:[(v[0],len(v[2])) for v in V[a]] for a in V})
def rows(q,h,n):
    x0=by['A'].get(q) or by['R'][q];p=len(x0['prompt_ids']);N=len(h);t0=by['A'][q]['meta']['tab'][0][0];last=(p+N-1)//128*128;R=[];assert last>t0
    for a in 'RNAWGQPVDFC':
        m=dict(x0['meta']);E={} if a in 'RN' else {t0:{'v':V[a]}};E.setdefault(last,{})['l']=[['K',0,0,3]];m.update(tab=[[k,E[k]] for k in sorted(E)],last=p+N,arm='s234'+a,by='step 234',ref=int(a=='R'),len0=N+n/1000);m.pop('len1',0);m.pop('len2',0)
        R.append(dict(x0,rid=f'{q}_234{a}#1',hist=h,t_b=N,n_end=N,meta=m))
    return R
Z=sorted(g['zebra'].items(),key=lambda t:-len(t[1]));M=sorted(g['math'].items(),key=lambda t:-len(t[1]))
P=[Z[i::7] for i in range(7)]+[M[::max(1,len(M)//9)][:9]]
for k,T in enumerate(P,1):
    T=T if not KP else sorted(T,key=lambda t:len(t[1]))[:KP]
    R=[r for n,(q,h) in enumerate(T) for r in rows(q,h,n)];nm=f'q179c50V_i{k}' if not KP else 'q179c50V_i0';json.dump(dict(h0,mf=min(len(R),99),rows=R),open(SP+nm+'.json','w'));print(nm,len(T),len(R),sum(r['n_end'] for r in R),max(r['n_end'] for r in R),flush=True)
    if KP: break
