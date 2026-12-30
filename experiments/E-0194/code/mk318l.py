"""mk318l.py main | cnt [--dry] (host; step 318, round i18, Codex's arm): L = G UNCHANGED (its table, its saved text) until G's next block does not fit; from the plan standing there the search of Q goes on (same prices pair_price.npz, same hull rule: bits never rise, slots rise only with a fall of bits; at least one slot; KV units still above 2 bit in the same queue), so L ends at the same floor as Q
 Differs from Codex's words: bits may fall too, not slots only (heads stand at 6, 4, 3 bit when G stops; slots only would stop earlier than Q and compare unequal reach).
 Rows: only those G did not end (main), all (cnt). Forced text = G's own saved tokens, up to its end; then free, same sampler; so L - G has no sampling noise: a row G ended is G's row.
 main: q179ka1L, ka2L from q179ka1G, ka2G + b/*.jsonl; cnt: q179kd1L from q179kd1G. --dry: needs no output of G, rows without their text: tables, reach and the outside ledger only
FROZEN (plan.md, 12-31 00:2x, before any output): MAIN L - G >= +3.0 of whole right, interval above 0 (room about +4.4). COUNTERS L or Q keeps the format if arm - G >= +1.5 right lines (of 720), interval above 0, AND the lines written past G's last line are right at >= .50 of the uncompressed rate on the same lines; both upper ends < 1.5: retired for content. TIMING Q - L lower end > 0 on the counters: joint search credited; else L"""
import json,os,sys,numpy as np,sched179 as S,sched317 as S7,mk179 as K9,mk300f as F,mk317e as E7
from verify179 import grid
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/'
import inspect
src=inspect.getsource(S7.hull);a='def hull(da,db,oa,ob,ps):';b='c=(A.index(TOP),Bn.index(TOP));o=[(TOP,TOP)]';assert src.count(a)==1 and src.count(b)==1
ns=dict(S7.__dict__);exec(src.replace(a,'def hull2(da,db,oa,ob,ps,st):').replace(b,'c=(A.index(st[0]),Bn.index(st[1]));o=[st]'),ns);hull2=ns['hull2']
def late(M,p,T,d,kv,m,E0,e0,ps=(1,2,3)):
    """S7.solve carried on from the plan of events E0 after its last held token e0"""
    st=[19]*768;cut=np.zeros(128,bool)
    for n,k,h,v in E0:
        if k=='s': st[h]=4*v[0]+v[1]
        else: cut[h+64*(3-v)]=1
    H=[hull2(d[2*i],d[2*i+1],m[2*i],m[2*i+1],ps,(st[2*i],st[2*i+1])) for i in range(384)];q=np.zeros(384,int);r=np.full(384,np.inf);f=np.zeros(384);dm=lambda i,x:d[2*i].flat[x[0]]+d[2*i+1].flat[x[1]]
    def upd(i):
        r[i]=np.inf
        if q[i]+1<len(H[i]): x,y=H[i][q[i]:q[i]+2];f[i]=S7.PB[x]-S7.PB[y];r[i]=max(dm(i,y)-dm(i,x),0)/f[i]
    for i in range(384): upd(i)
    D=kv.T.ravel();s=float(S.UB)-384*S7.PB[19,19]+sum(int(S7.PB[st[2*i],st[2*i+1]]) for i in range(384));E=list(E0)
    for n in grid(p,p+T):
        if n<=e0: continue
        b=n//128
        while s+S.WIN+b*(S.B4-(S.SV*cut).sum())>M:
            a=~cut;a[64:]&=cut[:64];x=np.where(a,D/(S.SV*b),np.inf);j=int(x.argmin());i=int(r.argmin())
            if x[j]==r[i]==np.inf: return [e for e in E if e[0]<n],n-1
            if r[i]<=x[j]:
                o,w=H[i][q[i]:q[i]+2];E+=[(n,'s',2*i+z,divmod(w[z],4)) for z in(0,1) if w[z]!=o[z]];s-=f[i];q[i]+=1;upd(i)
            else: cut[j]=1;E.append((n,'k',j%64,3-j//64))
    return E,p+T
def make(nm,every,dry,O7):
    D=E7.load(nm);G={} if dry and not os.path.exists(B+nm+'.jsonl') else {q['rid']:q for q in map(json.loads,open(B+nm+'.jsonl'))};R=[];reach=[];memo={};skip=0
    for x in D['rows']:
        m=x['meta'];p,T,M=len(x['prompt_ids']),x['n_end'],m['M'];g=G.get(x['rid']);assert g or dry
        if g and g['stopped'] or g and len(g['gen'])>=T: skip+=1;assert not every or g is None,('the counters ended by themselves',x['rid']);continue
        if (M,p,T) not in memo:
            st,kv,sha=F.new_prices(os.path.join(E7.HERE,'..','fill_price.npz'));assert sha==m['price'];E0,e0=O7.fixed8(M,p,T,st,kv,sha);assert E7.table(E0,p+T)==m['tab']
            E1,e1=late(M,p,T,O7.d,O7.kv,O7.menu,E0,e0);S7.ledger(E1,p,e1,M);t=E7.table(E1,p+T);assert t[:len(m['tab'])]==m['tab'] or e1==e0,'G\'s part has changed';E7.check(t,p,p+T,M,e1);_,eq=O7.new(M,p,T);memo[M,p,T]=(t,e0,e1,eq)
        t,e0,e1,eq=memo[M,p,T];reach.append((e0-p,e1-p,eq-p));tag=m['arm'][1:];assert x['rid'].count(tag)==1 and tag.endswith('G');h=g['gen'] if g else [];assert len(h)<=e1-p+1
        R.append(dict(x,rid=x['rid'].replace(tag,tag[:-1]+'L'),hist=h,t_b=max(1,len(h)),meta=dict(m,tab=t,arm=m['arm'][:-1]+'L',by='step 318: G to its end, then the search of Q',price=O7.sha,gend=e0-p)))
    z=np.array(reach);print(f'{nm[:-1]}L: {len(R)} rows, {skip} ended by G; new tokens held, median G {np.median(z[:,0]):.0f}, L {np.median(z[:,1]):.0f}, Q {np.median(z[:,2]):.0f}');E7.dump(E7.path(nm[:-1]+'L'),dict(D,rows=R),dry)
if __name__=='__main__':
    dry='--dry' in sys.argv;O7=E7.Orders(os.path.join(E7.HERE,'..','pair_price.npz'),True)
    for n in dict(main=('q179ka1G','q179ka2G'),cnt=('q179kd1G',))[sys.argv[1]]: make(n,sys.argv[1]=='cnt',dry,O7)
