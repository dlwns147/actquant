"""mainR164.py: main run of step 164, arm R = arm G of main164.py (imported, not edited) with another price and nothing else changed: when the cap is reached, the unit with the least damage a byte freed at the present token count goes down
PRICE R, NO fitted constant (coh169b.py, A['R']): damage a token = 1/4096 max(I, S); I = sum over writes of the squared effects, S = squared signed sum over writes, each the mean over the 32 texts of p164h and its three times, the larger of the two MEANS is taken; KV unit: kv_I and kv_S1. k = 1 at every delay (refit164 model 'one'). Reinforcement of successive errors is counted, cancellation is not
  price        -> priceR164.npz (refit164.npz is not touched)
  plans CLASS  -> plan164_priceR_CLASS.json: greedy (= R), G (arm G's own schedule, refit164.npz model mem, damage under price R), SL state last, JKu order of JK by unit, KVO all heads at the last width from the prompt's end, KV alone gives way, fixed4224, fixed8192; and how the order of R differs from that of G
  go CLASS     specs bd64<class>R_NN by main164.go     queues mk162c.py, split / end / grade gr164.sh, reader readmain164.py CLASS R"""
import os,sys,json,hashlib,statistics
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);OUT=os.path.join(HERE,'priceR164.npz')
def price():
    import numpy as np,coh169b as H;st,kv=H.A['R'];P=H.Q.load();assert np.allclose(H.A['I'][0],P['a_st']) and np.allclose(H.A['I'][1],P['a_kv']) and (P['K_one']==1).all() and (H.w==P['width']).all();assert (st>=P['a_st']*(1-1e-6)).all() and (kv>=P['a_kv']*(1-1e-6)).all() and not st[H.w==8].any();assert not os.path.exists(OUT),'on file';np.savez(OUT,a_st=st,a_kv=kv,band=P['band'],width=P['width'],K_one=P['K_one'],src='p164h, max(I, S), no constant')
    r=st[H.w<8]/P['a_st'][H.w<8];b=P['band'][H.w<8];print('sums of squares = refit164.npz PASS; price R over I, sum over heads by memory',{n:round(float(st[(H.w<8)&(P['band']==i)].sum()/P['a_st'][(H.w<8)&(P['band']==i)].sum()),3) for i,n in enumerate(('fast','middle','slow'))},'median head',{n:round(float(np.median(r[b==i])),3) for i,n in enumerate(('fast','middle','slow'))},'KV 4>3, 3>2',(kv.sum(0)/P['a_kv'].sum(0)).round(3).tolist())
def plans(c):
    import numpy as np,main164 as M,solve164r as S,solve164 as S4;from scipy.stats import spearmanr;PR,PG=S.RF.load(OUT),S.RF.load();o=[];G=M.groups(c);D=[]
    for k,v in sorted(G.items()):
        p=statistics.median_low(sorted(v));C,w,cap,H=S.case(PR,M.CL[c][0],p,'one');g,*_=S.case(PG,M.CL[c][0],p,'mem');assert cap==k[2] and (g.x==C.x).all() and (g.n==C.n).all();rt=lambda n:S.ratio(C,int(np.argmin(abs(C.n-n))));q=rt(4224);u=q/q.max()
        t=dict(greedy=S4.greedy(C),G=S4.greedy(g),SL=S4.last(C)[0],JKu=S4.greedy(C,u+np.r_[np.full(C.S,2.),np.zeros(64),np.full(64,4.)]),KVO=S4.kvonly(C)[0],fixed4224=S4.greedy(C,q),fixed8192=S4.greedy(C,rt(8192)));T={n:C.table(x) for n,x in t.items()}
        old=next(x for x in json.load(open(M.R+f'plan164r_{c}.json'))['plans'] if x['key']==list(k));assert json.dumps(old['tab']['greedy'])==json.dumps(T['G']),'G is not the G on file'
        for n in T: assert (S4.walk(T[n],p,p+H,w)[0]<=cap).all(),n
        tok=lambda x:np.append(C.n,p+H)[x]-p;a,b=tok(t['greedy']),tok(t['G']);s=slice(0,C.S);z=lambda y,x:float(spearmanr(y,x)[0]);df=abs(a-b);bd=PR['band'][C.x];D.append((len(v),z(a[s],b[s]),z(a[C.S:],b[C.S:]),z(a,b),float((df[s]>1000).mean()),float((df[C.S:]>1000).mean()),float(np.median(df[s])),*[float((a-b)[s][bd==i].mean()) for i in range(3)]));o.append(dict(key=list(k),n=len(v),p=p,cap=cap,tab=T,cost={n:C.cost(x) for n,x in t.items()},parts=C.cost(t['greedy'],True)))
        if len(v)==max(map(len,G.values())): e=lambda x:[int(np.sort(x)[i]) for i in(0,len(x)//2)]+[int(x[x<H].max())];big=f"prompt {p}: first, median, last lowering: heads {e(a[s])}, K 4>3 {e(a[C.S:C.S+32])}, V 4>3 {e(a[C.S+32:C.S+64])}, K 3>2 {e(a[C.S+64:C.S+96])}, V 3>2 {e(a[C.S+96:])}; heads never lowered {int((t['greedy'][s]==C.K).sum())} of {C.S}"
    f=M.R+f'plan164_priceR_{c}.json';json.dump(dict(price=hashlib.sha256(open(OUT,'rb').read()).hexdigest()[:16],file=OUT,model='one',plans=o),open(f+'.new','w'),default=float);os.replace(f+'.new',f);W=np.array([d[0] for d in D]);assert W.sum()==400;m={n:sum(x['n']*x['cost'][n] for x in o)/400 for n in o[0]['cost']};y=(W[:,None]*np.array([d[1:] for d in D])).sum(0)/400
    print(M.CL[c][0],len(o),'classes of prompts; damage under price R, nats a text, mean of the 400 rows:',{n:round(v,2) for n,v in m.items()},'; over R, %:',{n:round(100*(v/m['greedy']-1),1) for n,v in m.items()});print('   R against G, times of lowering: rank correlation heads %.3f, KV cuts %.3f, all %.3f; moved by over 1,000 tokens: heads %.1f %%, KV cuts %.1f %%; median move of a head %.0f tokens; mean move (R - G) fast %+.0f, middle %+.0f, slow %+.0f'%(*y[:3],100*y[3],100*y[4],*y[5:]));print('  ',big)
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='price': price()
    elif w=='plans': plans(v[0])
    elif w=='go': import main164 as M;M.go(v[0],[['R','greedy']],M.R,kind='_priceR')
    else: sys.exit(__doc__)
