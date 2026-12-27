"""forks164.py (host, torch free): step 164, forks on the 32 fixed texts of f161 (same halves, same two event times: forks158.design() with A2) that lower KV units (one KV head's K or V) and state heads by joint164.py. One event a row; then the row runs to 8,192 cached tokens. Sets = sets164.json (agent of the price: single units measure only the floor of 1.6 to 2 nats that every change pays once)
  spec      f164_NN: a text = R, F8 (A2's ten 8-bit heads coded again: frees nothing, the floor), 8 rows with half the layers (role K | V, cheap | dear, width 3 | 2; split a for even, b for odd text numbers), state sets A, B, C (cheapest per byte), and A + dear K at 2, dear K + dear V at 2. 3 texts a part
  heads     f164h_NN, once sets164.json has 'head': a text = R, F8, 8 rows with 2 heads of every layer (cheap | dear); 5 texts a part
  meta.fork = {role, h, t, set, u: [[name, width], ..], freed, freed_block}: units164.json"""
import json,os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk164 as M4,as161
F=as161.load('forks158');MK,L,FAR,UB4,UN=M4.MK,M4.MK.L,M4.FAR,M4.UB4,M4.UN;S=json.load(open(os.path.join(HERE,'sets164.json')));E8=[x for x in range(768) if M4.M8.W2[x]==8]
def rows(x,role,h,k,head):
    p=len(x['prompt_ids']);n=F.event(p,h);kv=lambda a,z,w:[(u,w) for u in S['head' if head else 'layer'][a][z]];s='ab'[k%2];q=[('F8',[],E8)]
    q+=[(f'{a}.{z}.{w}',kv(a,z,w),[]) for a in(('Kh','Vh') if head else ('K'+s,'V'+s)) for z in('cheap','dear') for w in(3,2)]
    if not head: A,B=S['state']['A'],S['state']['B'];q+=[('A',[],A),('B',[],B),('C',[],S['state']['C']),('A+K',kv('K'+s,'dear',2),A),('K+V',kv('K'+s,'dear',2)+kv('V'+s,'dear',2),[])]
    r=MK.row(x,'R',L,FAR);r['meta']['fork']=dict(role=role,h=h,t=n,set='R',u=[],freed=0,freed_block=0);o=[r]
    for nm,U,H in q:
        e={};assert len({u for u,_ in U})==len(U) and len(set(H))==len(H) and all(len(U)==16*(1+(nm=='K+V')) for _ in U)
        if H: e['s']=[sorted(H)]
        if U: e['l']=[M4.ev(UN.index(u),w) for u,w in U]
        d=sum(UB4[4][UN.index(u)]-UB4[w][UN.index(u)] for u,w in U);f=d*M4.blk(n)+sum(M4.FREE[v] for v in H);y=M4.M8.tab(x,nm.replace('+','_'),{n:e},L,FAR);y['meta']['fork']=dict(role=role,h=h,t=n,set=nm,u=[[u,w] for u,w in U]+([['F8',0]] if nm=='F8' else [[f'h{v}',0] for v in H]),freed=f,freed_block=d)
        W=M4.walk({n:e},p,L);R=M4.walk({},p,L);assert R[n-1][1]==W[n-1][1] and all(R[m][1]-W[m][1]==f+d*(M4.blk(m)-M4.blk(n)) for m in(n,n+1,n+500,L));o.append(y)
    return o
def make(head):
    Z=sorted(F.design(),key=lambda z:len(z[0]['prompt_ids']));g=5 if head else 3;nm='f164h' if head else 'f164';tk=n=0
    P=[Z[i:i+g] for i in range(0,32,g)]
    for i,q in enumerate(P):
        r=[y for z in q for y in rows(*z,head)]
        assert len(r)<=50 and len({y['rid'] for y in r})==len(r);MK.put(f'{nm}_{i:02d}',r);n+=len(r);tk+=sum(y['n_end'] for y in r)
    print(f'{len(P)} parts, {n} rows, {tk:,} tokens; at the .24 to .25 GPU-h of a 50-row part of f161 on an L40S at most {len(P)*.25:.2f} GPU-h')
if __name__=='__main__': assert sys.argv[1]=='spec' or 'head' in S and all(S['head'].get(a) for a in('Kh','Vh')),'no head lists yet';make(sys.argv[1]=='heads')
