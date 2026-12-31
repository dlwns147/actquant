"""mk385.py (host): step 385, round i30. WHICH of the two differences between our price's plan (Op) and GGA+PW's (Og) loses the 6.2 points at 8K .50?
ARMS   Os = Op, but the slow heads of layers 5 to 23 (own half life >= 64 tokens, feat217.npz) stand at every token at the widths Og gives them; Oe = Op, but all 160 heads of layers 0 to 4 do. All other heads go down in OUR order until the state holds no more bytes than Op's. KV cuts, tokens of the cuts, caps, prompts, seeds, state code = Op's
NOT a method: heads named by layer and half life, a cause test only
mk385.py show | write -> q179u50O{s,e}{0,1}.json"""
import json,sys,numpy as np,mk179 as K9,sched179 as S,mkw322 as W,verify179 as V
H=np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/feat217.npz')['half'];LY=np.arange(768)//32
SET={'s':(H>=64)&(LY>4),'e':LY<5};by=lambda v:sum(K9.c(int(x)) for x in v)
x,src=S.load(S.O+'p179h_k1');assert src['sha']=='faa03ceb927642cb';st,_=S.prices(x,np.arange(32));m=S.menu('cells_all.npz',[]);HU=[S.hull(st[h],m[h]) for h in range(768)]
def order(F):
    q=np.zeros(768,int);v=lambda h:(st[h,HU[h][q[h]][1]]-st[h,HU[h][q[h]][0]])/(S.B[HU[h][q[h]][0]]-S.B[HU[h][q[h]][1]]) if q[h]<len(HU[h]) else np.inf
    r=np.array([v(h) if F[h] else np.inf for h in range(768)]);O=[]
    while np.isfinite(r).any(): h=int(r.argmin());a,b=HU[h][q[h]];O.append((h,S.W[a],S.W[b]));q[h]+=1;r[h]=v(h)
    return O
def cross(op,og,M):
    """Op's and Og's tables, M = heads that follow Og -> table"""
    O=order(~M);a,b,w=(np.full(768,8) for _ in range(3));ev={}
    for k,t in((0,op),(1,og)):
        for n,e in t: ev.setdefault(n,[{},{}])[k]=e
    T=[];i=0;short=0;d=[]
    for n in sorted(ev):
        for v,hs in ev[n][0].get('m',[]): a[hs]=v
        for v,hs in ev[n][1].get('m',[]): b[hs]=v
        z=w.copy();z[M]=b[M];have=by(z);lim=by(a)
        while have>lim and i<len(O): h,p,c=O[i];i+=1;assert z[h]==p;have+=K9.c(c)-K9.c(p);z[h]=c
        short=max(short,have-lim);assert (z<=w).all();x={};ch=np.where(z!=w)[0]
        if len(ch): x['m']=[[u,[int(h) for h in ch if z[h]==u]] for u in(6,4,3,2) if (z[ch]==u).any()]
        l=ev[n][0].get('l');assert l==ev[n][1].get('l')
        if l is not None: x['l']=l
        if x: T.append([n,x])
        w=z;d.append((n,float((w!=a).mean()),float((w!=b).mean())))
    return T,short,d
if __name__=='__main__':
    for k in '01':
        A,B=(json.load(open(f'{K9.SP}/q179u50{a}{k}.json')) for a in('Op','Og'))
        for s in 'se':
            R=[];memo={};bad=0;D=[]
            for x,y in zip(A['rows'],B['rows']):
                assert x['rid']==y['rid'].replace('79u50Og','79u50Op');u=x['meta'];p,L=len(x['prompt_ids']),x['n_end'];q=json.dumps(u['tab'])+f'|{p}|{L}|{u["M"]}'
                if q not in memo:
                    t,sh,d=cross(u['tab'],y['meta']['tab'],SET[s]);a,w=(V.walk(c,p,p+L,u['M'],False,False) for c in(u['tab'],t));assert max(w)==max(a),(x['rid'],max(a),max(w));assert all(w[n][0]<=a[n][0]+max(sh,0) and w[n][2]==a[n][2] for n in a);memo[q]=t;bad=max(bad,sh);D.append((np.mean([e[1] for e in d]),np.mean([e[2] for e in d])))
                z=json.loads(json.dumps(x));z['rid']=x['rid'].replace('79u50Op','79u50O'+s);z['meta'].update(tab=memo[q],arm='d79u50O'+s,label='step385',by='step 385: '+('slow heads of layers 5-23' if s=='s' else 'layers 0-4')+' at the widths of GGA+PW order, the rest in our order');R.append(z)
            print(s,k,int(SET[s].sum()),'heads follow Og;',len(R),'rows',len(memo),'tables; most bytes above Op',bad,'; share of heads unlike Op, Og %.2f %.2f'%tuple(np.mean(D,0)))
            if 'write' in sys.argv: json.dump(dict({a:v for a,v in A.items() if a!='rows'},rows=R),open(f'{K9.SP}/q179u50O{s}{k}.json','x'))
