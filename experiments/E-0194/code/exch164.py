"""exch164.py [--dir B] [--no-heads] | count | test DIR (host, numpy): step 164, THE FROZEN TEST on the 16 withheld texts of f164 (layer sets, state sets, unions) and f164h (head sets). FROZEN 12-27 before any f164 output. Prices: price164.npz (fit texts; run `price164.py fit` after the forks are in)
DAMAGE of a row = sum over the tokens after its event of S KL(R || row), MINUS the same of row F8 of its text (F8 re-codes heads without lowering any: the floor every change pays once). A contrast = two rows of one text, one role (K or V), one width, equal bytes: dear set against cheap set, 16 units each
GATES (as amended after p86: inside K and inside V only)
  LAYER  half the layers against the other half: 16 texts x (K, V) x (3, 2 bit) = 64 contrasts. ORDERED if the price names the dearer row in > 60 % with the lower end of the 95 % interval above 50 % (10,000 draws of texts inside each event time)
  HEAD   the two dear heads of every layer against the two cheap: 64 contrasts, same rule
  what follows: HEAD ordered -> unit = one head. HEAD not, LAYER ordered -> unit = a layer's K or V (4 heads together). Neither -> K and V each as one unit. K and V told apart beside it, no verdict
RIVALS, same contrasts, paired: 'fixed' = for LAYERS step 103's price at s = 2,048; for HEADS (amended after p87) p164h's price of every head at s = 1,152 alone (`count` prints where it differs from the score, before any fork of heads is run; no difference = the fixed head order is the score's order inside a memory and nothing is claimed about time inside a memory); 'PM-KVQ' = first-order |Q(x) - x| |dL / dx| by layer, E-0098 results/sens/sens.json (taylor; our port, codec with groups of 32: not the deployed one). The new score is kept over 'fixed' only if its share is higher with the interval of the difference above 0; where both name the same row in every contrast they cannot be told apart and the FIXED RANKING IS THE SCORE
STATE AGAINST KV  (amended 12-27 20:38 after partner p87, before any f164 damage was read) set C = the 450 heads cheapest per byte, damage per byte freed on average (weight S), against the KV in TWO parts, each with its own verdict, 4 contrasts a text (K, V x cheap, dear), 64 in all:
  FIRST CUT   the rows 4 > 3.        SECOND CUT ALONE   (row at 2 bit - row at 3 bit of the same set and text) over (its bytes - those of the 3-bit row); forecast = price of the 3 > 2 step alone. F8 cancels in this difference (both rows carry it), so this side does not rest on the floor; C's side still has F8 taken off
  each PASSES if the price is right in > 60 %, lower end above 50 %, AND beats STATE LAST (KV always cheaper; V BEFORE K BEFORE STATE says the same here) with the interval above 0. The cumulative 4 > 2 rows and the sets A and B are told, no verdict. A part that fails: at that cut the time of the state is not decided by the price; if it is the second, C on a 3-bit background is to be measured
EXPONENT  B over A, damage of means: plain sum says 1.0 (their prices are equal), sum of roots 3.2. PLAIN if the interval leaves out 3.2 and the ratio is nearer 1 in log; ROOT if it leaves out 1 and is nearer 3.2; else OPEN and plain is kept (it is what the maths gives)
ADDITIVITY  A+K, K+V: damage of the union over the sum of its parts (all minus F8): ADDS if the interval lies inside .8 to 1.25; else told
PRICE SOURCE OF THE VERDICT = what is whole on file at the first reading (step 103 by layer if p164h has not all 32 texts); a later reading with p164h is told beside it and does not replace the verdict
Limits: the 16 texts are withheld fork measurements, not unseen texts (step 103's prices are means over all 32). Fixed texts, not accuracy"""
import os,sys,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import price164 as P4
F,PR=P4.F,P4.PR;ci=lambda v:np.nanpercentile(v,(2.5,97.5));KV=[f'{a}.{z}.{w}' for a in('K','V') for w in(3,2) for z in('cheap','dear')]
def taylor():
    t=json.load(open(os.path.join(HERE,'..','..','E-0098','results','sens','sens.json')))['taylor'];o=np.zeros((64,2))
    for i in range(64): r='KV'[i//32];q=t[str(i%32//4)];o[i]=(q['3'][r]-q['4'][r])/4,(q['2'][r]-q['3'][r])/4
    return o
def old():
    O=F.D+'E-0191/out/f/p103_KIVI_s';k=np.mean([np.concatenate([np.load(O+f'{s}_{p}.npz')['kv_I'][:,0] for p in P4.PARTS]) for s in(0,1)],0).sum(-1).mean(0);return np.repeat(k.transpose(1,0,2)[:,:,None]/4,4,2).reshape(64,5)[:,[1,0]]
HF=None      # test: a head ranking put in by hand
def early(full=True):
    """[64, (4>3, 3>2)] p164h at s = 1,152 alone, mean of the texts on file"""
    if HF is not None: return HF
    assert not full or P4.whole(),'p164h is not complete: no fixed head ranking yet';k,_=p164h();return k[:,0].mean(0)
def p164h():
    """per text [text, s, 64, (4>3, 3>2, 4>2 at once)], 1/2 I / 2,048"""
    z=[np.load(f) for f in(F.D+f'E-0191/out/f/p164h_s0_{p}.npz' for p in P4.PARTS) if os.path.exists(f)];k=np.concatenate([x['kv_I'] for x in z]).sum(-1)/2/2048;assert z[0]['s'].tolist()==[1152,4224,6144];return k.transpose(0,1,3,2,4,5).reshape(len(k),3,64,5)[...,[1,0,2]],z[0]['s']
def count():
    """no fork output is looked at: only prices"""
    k,s=p164h();print(f'p164h: {len(k)} of 32 texts. Score = mean over s {s.tolist()}; rival = s 1,152 alone; head sets from s = 4,224, 4 > 2 (rank164.py --final)');m,e,t=k.mean((0,1)),k[:,0].mean(0),k[:,1].mean(0);L=lambda v:v.reshape(2,8,4);sets=np.argsort(L(t[:,2]),2,kind='stable');n=0
    for r in(0,1):
        for w,g in((3,lambda v:v[:,0]),(2,lambda v:v[:,0]+v[:,1])):
            y=[np.take_along_axis(L(g(v)),sets,2)[r] for v in(m,e)];d=[v[:,2:].sum()/v[:,:2].sum() for v in y];n+=(d[0]>1)!=(d[1]>1);print(f"  {'KV'[r]} to {w} bit: dear two heads of every layer over the cheap two: score {d[0]:.2f}, 1,152 alone {d[1]:.2f}: {'DIFFERENT side' if (d[0]>1)!=(d[1]>1) else 'same side'}")
    print(f'  HEAD CONTRASTS OF f164h ON WHICH THE TWO DIFFER: {16*n} of 64 (a price is one number a unit, so a cell counts for all 16 texts)')
    for nm,g in(('4 > 3',lambda v:v[:,0]),('3 > 2 alone',lambda v:v[:,1]),('4 > 2',lambda v:v[:,0]+v[:,1])):
        a,b=(np.argsort(L(g(v)),2,kind='stable') for v in(m,e));q=[(f"{'KV'[r]}{l}",sorted(a[r,l,2:].tolist()),sorted(b[r,l,2:].tolist())) for r in(0,1) for l in range(8) if set(a[r,l,2:])!=set(b[r,l,2:])];top=[f"{'KV'[r]}{l}" for r in(0,1) for l in range(8) if a[r,l,3]!=b[r,l,3]];rk=lambda v:np.argsort(np.argsort(v));sp=[np.corrcoef(rk(g(m)[c]),rk(g(e)[c]))[0,1] for c in(slice(0,32),slice(32,64))]
        cost=[max([L(g(m))[r,l][x].sum()/L(g(m))[r,l][y].sum() for r in(0,1) for l in range(8) for x,y in [(a[r,l,2:],b[r,l,2:])]])];print(f'  {nm}: the two dear heads differ in {len(q)} of 16 layers x roles {q}; dearest head differs in {len(top)} {top}; Spearman over the 32 units K {sp[0]:.3f}, V {sp[1]:.3f}; largest price ratio of the two choices {cost[0]:.2f}')
def table(B,P,pre):
    """per text: h, damage {set: nats}, freed bytes {set}, price {score: {set}}; set names without the split letter"""
    S=PR.surv(H=8192,scale=12288);T=P4.forks(B,'test',(pre,));assert len(T)==16;O_,Y=early() if 'h_' in pre else old(),taylor();o=[]
    for g,h,n,p,d,_ in T:
        A=P4.Price(P,p,S);G=A.G(n);w=S[np.arange(n,n+len(d['R'][1]))-(p-1)];ast,akv=A.a('a_st',n),A.a('a_kv',n);fl=(w*d['F8'][1]).sum();e=dict(h=h,g=g,D={},B={},F=fl,price={},fixed={},pm={})
        for s,(m,v) in d.items():
            if s in('R','F8'): continue
            q=s if s in('A','B','C') or '+' in s else s[0]+s[2:];q={'A+K':'A+K','K+V':'K+V'}.get(s,q);blocks=np.array([F.blk(x) for x in range(n+1,n+1+len(w))]);a,b=P4.vec(m['u'],ast,akv);e['D'][q]=(w*v).sum()-fl;e['B'][q]=((m['freed']+m['freed_block']*(blocks-F.blk(n)))*w).sum()/w.sum();e['price'][q]=a*G[0]+b*G[1];e['fixed'][q]=P4.vec(m['u'],ast,O_)[1];e['pm'][q]=P4.vec(m['u'],ast,Y)[1]
        o.append(e)
    return o
def draws(T,nb,seed=164):
    h=np.array([t['h'] for t in T]);r=np.random.default_rng(seed);W=np.zeros((nb+1,len(T)));W[0]=1
    for t in(0,1): q=np.nonzero(h==t)[0];W[1:,q]=r.multinomial(len(q),np.ones(len(q))/len(q),nb)
    return W/len(T)
def right(T,s):
    """[text, (K3, K2, V3, V2)]: 1 right, 0 wrong, .5 no opinion"""
    f=lambda t,r,w:.5 if abs(t[s][f'{r}.dear.{w}']-t[s][f'{r}.cheap.{w}'])<=1e-9*abs(t[s][f'{r}.dear.{w}']) else float((t[s][f'{r}.dear.{w}']>t[s][f'{r}.cheap.{w}'])==(t['D'][f'{r}.dear.{w}']>t['D'][f'{r}.cheap.{w}']));return np.array([[f(t,r,w) for r in 'KV' for w in(3,2)] for t in T])
def order(T,what,nb):
    W=draws(T,nb);R={s:right(T,s) for s in('price','fixed','pm')};m={s:W@v.mean(1) for s,v in R.items()};t=lambda v:f'{100*v[0]:.0f} % [{100*ci(v[1:])[0]:.0f}, {100*ci(v[1:])[1]:.0f}]';ok=bool(m['price'][0]>.6 and ci(m['price'][1:])[0]>.5);d=m['price']-m['fixed'];same=all(np.sign(x['price'][f'{r}.dear.{w}']-x['price'][f'{r}.cheap.{w}'])==np.sign(x['fixed'][f'{r}.dear.{w}']-x['fixed'][f'{r}.cheap.{w}']) for x in T for r in 'KV' for w in(3,2))
    print(f'{what}: share right, 64 contrasts: price {t(m["price"])} | fixed ranking of step 103 {t(m["fixed"])} | PM-KVQ sensitivity {t(m["pm"])}; K alone {t(W@R["price"][:,:2].mean(1))}, V alone {t(W@R["price"][:,2:].mean(1))}')
    for i,(r,w) in enumerate([(r,w) for r in 'KV' for w in(3,2)]): a,b=(np.array([x['D'][f'{r}.{z}.{w}'] for x in T]) for z in('dear','cheap'));c,e=(np.mean([x['price'][f'{r}.{z}.{w}'] for x in T]) for z in('dear','cheap'));q=(W@(a-b));print(f'   {r} to {w} bit: dear {a.mean():.3f}, cheap {b.mean():.3f} nats above the floor, difference {q[0]:.3f} [{ci(q[1:])[0]:.3f}, {ci(q[1:])[1]:.3f}], forecast {c-e:.3f}')
    keep='cannot be told apart (same row named in every contrast)' if same else 'price better' if ci(d[1:])[0]>0 else 'not better';print(f'  FROZEN READING, {what}: {"ORDERED" if ok else "NOT ORDERED"}; price against the fixed ranking: {100*d[0]:+.0f} [{100*ci(d[1:])[0]:+.0f}, {100*ci(d[1:])[1]:+.0f}] points, {keep}');return ok,(not same and ci(d[1:])[0]>0)
def read(B,f=P4.OUT,heads=True,nb=10000):
    P=P4.load(f);assert str(P['kv_from'])=='f164','run price164.py fit first: the KV constant is still borrowed';T=table(B,P,'f164_');W=draws(T,nb);res={};fl=np.array([t['F'] for t in T]);print(f'floor (F8), nats a text: mean {fl.mean():.2f}, range {fl.min():.2f} to {fl.max():.2f}');res['layer']=order(T,'LAYERS',nb);res['head']=order(table(B,P,'f164h_'),'HEADS inside a layer',nb) if heads else (None,None)
    g=lambda v:f'{100*v[0]:.0f} % [{100*ci(v[1:])[0]:.0f}, {100*ci(v[1:])[1]:.0f}]';RZ=[(r,z) for r in 'KV' for z in('cheap','dear')]
    def part(what,pick,verdict):
        """pick(t, field, r, z) -> KV side of a field; C cheaper or dearer per byte than each of the 4"""
        R,L,cs=[],[],[]
        for t in T:
            y=[];l=[]
            for r,z in RZ: m=t['D']['C']/t['B']['C']>pick(t,'D',r,z)/pick(t,'B',r,z);f=t['price']['C']/t['B']['C']>pick(t,'price',r,z)/pick(t,'B',r,z);y.append(m==f);l.append(m)
            R.append(np.mean(y));L.append(np.mean(l));cs.append([y,l])
        p,l=W@np.array(R),W@np.array(L);d=p-l;ok=bool(p[0]>.6 and ci(p[1:])[0]>.5 and ci(d[1:])[0]>0);c=np.array(cs,float).mean(0);print(f"  {what}, 64 contrasts: price right {g(p)} | state last (= V before K before state) {g(l)}; price minus state last {100*d[0]:+.0f} [{100*ci(d[1:])[0]:+.0f}, {100*ci(d[1:])[1]:+.0f}] points; state cheaper in {g(1-l)}");mb=lambda k:np.mean([k(t) for t in T])*1e6
        print('     nats a MB, measured (forecast): C '+f"{mb(lambda t:t['D']['C']/t['B']['C']):.3f} ({mb(lambda t:t['price']['C']/t['B']['C']):.3f}); "+'; '.join(f"{r} {z} {mb(lambda t:pick(t,'D',r,z)/pick(t,'B',r,z)):.3f} ({mb(lambda t:pick(t,'price',r,z)/pick(t,'B',r,z)):.3f}), price right {100*c[0,i]:.0f} %" for i,(r,z) in enumerate(RZ)))
        if verdict: print(f"     FROZEN READING, {what}: {'PASS: the price decides whether the state goes before this cut' if ok else 'NOT PASSED'}")
        return ok
    print('STATE (set C) AGAINST KV, per byte freed');res['first']=part('FIRST CUT 4 > 3',lambda t,k,r,z:t[k][f'{r}.{z}.3'],True);res['second']=part('SECOND CUT 3 > 2 ALONE (F8 cancels in it)',lambda t,k,r,z:t[k][f'{r}.{z}.2']-t[k][f'{r}.{z}.3'],True);part('cumulative 4 > 2, told, no verdict',lambda t,k,r,z:t[k][f'{r}.{z}.2'],False)
    vk=[np.mean([t['D'][f'V.{z}.{w}']/t['B'][f'V.{z}.{w}']<t['D'][f'K.{z}.{w}']/t['B'][f'K.{z}.{w}'] for z in('cheap','dear') for w in(3,2)]) for t in T];ab=[np.mean([t['D'][s]/t['B'][s]>t['D'][k]/t['B'][k] for s in 'AB' for k in KV]) for t in T];print(f'  told: V cheaper than K per byte in {g(W@np.array(vk))}; A and B dearer per byte than the KV rows (both rules say 100) in {g(W@np.array(ab))}')
    M=lambda k:W@np.array([t['D'][k] for t in T]);q=M('B')/M('A');l,u=ci(q[1:]);z=json.load(open(HERE+'/sets164.json'))['state']['root'];near=abs(np.log(max(q[0],1e-9)))<abs(np.log(max(q[0],1e-9)/z));res['exp']='PLAIN' if near and not l<=z<=u else 'ROOT' if not near and not l<=1<=u else 'OPEN, plain kept';print(f"EXPONENT: B over A {q[0]:.2f} [{l:.2f}, {u:.2f}]; plain says 1, roots {z:.1f}\n  FROZEN READING: {res['exp']}")
    for k,p in(('A+K',('A','K.dear.2')),('K+V',('K.dear.2','V.dear.2'))): q=M(k)/(M(p[0])+M(p[1]));l,u=ci(q[1:]);res[k]=bool(l>.8 and u<1.25);print(f"ADDITIVITY {k}: {q[0]:.2f} [{l:.2f}, {u:.2f}] of the sum of its parts: {'ADDS' if res[k] else 'not inside .8 to 1.25'}")
    unit='one head' if res['head'][0] else "a layer's K or V" if res['layer'][0] else 'K and V each as one unit';print('UNIT OF THE KV:',unit if heads else f'heads not measured; {unit} or finer');return res
def test(D):
    """row noise .03 = measured on f163m (four groups without a price, sd over mean .029); records made from known prices: the real specs f164_*, head specs made here from random halves"""
    import tempfile;P=P4.load();g=np.random.default_rng(3);R0=F.R;import glob as gl;dd=os.path.join(D,'s/');os.makedirs(dd,exist_ok=True)
    fs=sorted(gl.glob(R0+'f164_[0-9][0-9].json'));assert fs,'no f164 specs'
    for f in fs:
        X=json.load(open(f))
        if not any(x['meta']['fork']['set']=='C' for x in X['rows']):      # specs written before set C
            z=json.load(open(HERE+'/sets164.json'))['state'];X['rows']+=[dict(x,rid=x['rid']+'_C',meta=dict(x['meta'],fork=dict(x['meta']['fork'],set='C',u=[[f'h{i}',0] for i in z['C']],freed=z['bytesC'],freed_block=0))) for x in X['rows'] if x['meta']['fork']['set']=='A']
        json.dump(X,open(dd+os.path.basename(f),'w'))
    for i,f in enumerate(fs):      # head sets: rows of the layer specs with other units
        X=json.load(open(f));o=[]
        for x in X['rows']:
            k=x['meta']['fork'];s=k['set']
            if s[:1] in 'KV' and '+' not in s: k=dict(k,set=s[0]+'h'+s[2:],u=[[f"{s[0]}{l}.{h}",int(s[-1])] for l in range(8) for h in((0,1) if 'cheap' in s else (2,3))])
            elif s not in('R','F8'): continue
            o.append(dict(x,meta=dict(x['meta'],fork=k)))
        json.dump(dict(X,rows=o),open(dd+os.path.basename(f).replace('f164_','f164h_'),'w'))
    F.R=dd;out={};global HF
    for nm,hs,ls,fl,ex in(('ordered',3.,1,1.7,1),('flat inside layers',1.,1,1.7,1),('nothing ordered',1.,0,1.7,1),('roots',3.,1,1.7,.5),('second cut nearly free',3.,1,1.7,1)):
        T=dict(P);k=P['a_kv'].copy().reshape(3,2,8,4,2)
        if not ls: k[:]=k.mean((2,3),keepdims=True)
        k[:,:,:,:2]*=2/(1+hs);k[:,:,:,2:]*=2*hs/(1+hs);T['a_kv']=k.reshape(3,64,2);HF=T['a_kv'][0][np.arange(64)^3] if nm=='ordered' else T['a_kv'][0];T['a_kv']=T['a_kv']*np.array([1,.01]) if nm=='second cut nearly free' else T['a_kv'];S=PR.surv(H=8192,scale=12288)
        for f in sorted(gl.glob(dd+'*.json')):
            X=json.load(open(f))['rows'];n_=max(len(x['prompt_ids'])+x['n_end'] for x in X);kl=np.full((len(X),n_),np.nan)
            for i,x in enumerate(X):
                p=len(x['prompt_ids']);e=p-1+x['n_end'];q=x['meta']['fork'];n=q['t'];kl[i,p-1:e]=0
                if q['set']=='R': continue
                A=P4.Price(T,p,S);a,b=P4.vec(q['u'],T['a_st'].mean(0) if ex==1 else np.sqrt(T['a_st'].mean(0))*.01,T['a_kv'].mean(0));L=e-n;kl[i,n:e]=fl/2048+a*A.pr[0][:L]+b*A.pr[0][:L]*.8;kl[i,n:e]*=np.exp(g.normal(0,.03))
            np.savez(os.path.join(D,os.path.basename(f)[:-5]+'.jsonl.r157.npz'),kl=kl,rids=np.array([x['rid'] for x in X]))
        Z=dict(P4.prices());pz=os.path.join(D,'p.npz');kv=np.repeat(T['a_kv'][None],32,0) if nm not in('nothing ordered','second cut nearly free') else Z['kv'];q=P4.fitkv(D,dict(Z,kv=kv),50);np.savez(pz,**dict(P,a_kv=T['a_kv'] if nm in('ordered','roots') else P['a_kv'] if nm[:3]=='sec' else P['a_kv']*(1+.3*(np.arange(64)[None,:,None]%4)/3 if nm!='ordered' else 1),k_kv=q[0],kv_from='f164'));print(f'--- {nm}: k of the KV put in .8 x state, found over state {np.round(q[0]/P["k_st"],2).tolist()}');out[nm]=read(D,pz,nb=2000)
    F.R=R0;HF=None;assert out['ordered']['first'] and out['ordered']['second'] and not out['roots']['second'] and not out['second cut nearly free']['second'] and out['ordered']['head'][1] and out['ordered']['layer'][0] and out['ordered']['head'][0] and out['ordered']['exp']=='PLAIN' and out['roots']['exp']=='ROOT' and not out['flat inside layers']['head'][0] and not out['nothing ordered']['layer'][0];print('exch164 TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:]
    if v[:1]==['test']: test(v[1])
    elif v[:1]==['count']: count()
    else: read(v[v.index('--dir')+1] if '--dir' in v else PR.D+'b/',heads='--no-heads' not in v)
