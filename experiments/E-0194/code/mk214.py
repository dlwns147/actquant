"""mk214.py [DIR] (host, numpy): step 214 (user 12-28 15:5x), PM-KVQ 4 > 3 > 2 on a FIXED GGA + PW state at mean 4 | 5 | 6 bit = arms A | H | I. Writes wid214.json (-> mkplan214.py) and the specs q179{a,b,c}{50,60}{A,H,I}{0,1}, smoke s179a
PLANS  2610.39931's gradient cost a head and width (the table sched179.py gga() reads: E-0128 p52 calib152.npz), least total cost subject to SUM OF CODE BITS <= 768 x 4 | 5 | 6, the paper's integer constraint (bytes, scales, queue not in it), by exact DP (step 156's dp()). Menu 2, 3, 4, 6, 8, the one of all arms here
       NO FP16 PIVOTS: the paper keeps 32 heads of largest risk at FP16; our state never starts above 8 bit (user), so they are left out here, as in arm G. A difference from the paper, to be told with the arm
       the DP is held against a second one written here (value only) and against the total cost of the bits' own Lagrange bound
SPECS  from arm N's: same items, prompts, seeds, caps M, order, slots, KV side. Other: row name, arm, driver, plan, state bytes (pb = ledger_state = real = meta.state = 96 + sum over heads, write queue in it), pmk.nb = blocks that fit with every layer at 2 bit under the row's cap beside THESE state bytes
       A smaller state leaves more KV blocks, so a layer goes down later and a row holds more tokens than N's; that is the trade the arm tests
SMOKE  s179a from s179n: caps moved by the state's difference, so blocks, lowerings and ends by full memory stay where s179n has them"""
import json,os,sys,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);import ledger214 as L
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';UB=L.UB;W=[2,3,4,6,8];ARM={'A':4,'H':5,'I':6};by=lambda w:96+sum(L.c(int(v)) for v in w)
def plan(B):
    X=os.path.join(HERE,'../..');t=open(X+'/E-0156/code/mkplans156.py').read();g=dict(np=np);exec(t[t.index('D = 128;'):t.index('cal, stepf')],g);Z=np.load(X+'/E-0128/results/p52/calib152.npz');V=[int(v) for v in Z['widths']];c=Z['cost'].astype(float)[:,[V.index(w) for w in W]];assert c.shape==(768,5) and np.isfinite(c).all()
    j=g['dp'](c,W,768*B);w=np.array(W)[j];cost=c[np.arange(768),j].sum();assert w.sum()<=768*B and g['by'](w)==by(w)
    v=np.full(768*B+1,np.inf);v[0]=0
    for r in c: v=np.min([np.concatenate([np.full(b,np.inf),v[:len(v)-b]])+x for b,x in zip(W,r)],0)
    bound=max((c+l*np.array(W)).min(1).sum()-l*768*B for l in np.geomspace(1e-7,1,400));assert abs(v.min()-cost)<=1e-9*cost and bound<=cost*(1+1e-9);return w,cost,bound
def put(n,d,out):
    f=os.path.join(out,n+'.json');t=json.dumps(d)
    if os.path.exists(f) and open(f).read()!=t: sys.exit(f+' is on file with other content: not replaced')
    open(f,'w').write(t)
def arm(n,a,w):
    """arm N's spec n -> arm a's"""
    d=json.load(open(SP+n+'.json'));smoke=n[0]=='s';o,b=('n',a.lower()) if smoke else (n[4:7]+'N',n[4:7]+a);S=by(w);G=f'G79g{ARM[a]}';assert (d['driver'],d['plan'],d['cmp'],d['codec'],d['kvsign'],d['ledger_state'],d['real'])==('joint184','U8','NONE','nearest',1,UB,UB),n;d.update(driver='joint214',plan=G,pb=S,ledger_state=S,real=S)
    for r in d['rows']:
        m=r['meta'];assert r['rid'].count('_79'+o)==1 and m['arm'].endswith('79'+o) and (m['j'],m['plan'],m['res'],m['gate'])==('PMK','U8','NONE',1) and 'state' not in m,r['rid'];r['rid']=r['rid'].replace('_79'+o,'_79'+b);m['arm']=m['arm'][:-1]+b[-1]
        if smoke: m['M']+=S-UB
        nb=L.nbp(m['M'],S);assert nb>=m['pmk']['nb'] and (not smoke or nb==m['pmk']['nb']);m.update(plan=G,state=S,pmk=dict(m['pmk'],nb=nb))
    return d
def holds(d):
    """new tokens a row can hold: the last token before block nb + 1; held against ledger214.walk on the shortest and the longest prompt"""
    f=lambda x:min(len(x['prompt_ids'])+x['n_end'],128*x['meta']['pmk']['nb']+127)-len(x['prompt_ids']);R=sorted(d['rows'],key=lambda x:len(x['prompt_ids']))
    for x in(R[0],R[-1]): assert max(L.walk(x,len(x['prompt_ids'])+x['n_end']))-len(x['prompt_ids'])==f(x),x['rid']
    h=[f(x) for x in d['rows']];return h
def main():
    out=sys.argv[1] if len(sys.argv)>1 else SP;P={}
    for a,B in ARM.items(): w,c,b=plan(B);P[a]=w;print(f'arm {a} = G79g{B}: code bits {w.sum()} of {768*B}, heads a width',{v:int((w==v).sum()) for v in W[::-1]},f'state {by(w):,} B with the queue; cost {c:.5f} (Lagrange bound {b:.5f}; all 8 bit .06707)')
    f=HERE+'/wid214.json';t=json.dumps({f'G79g{ARM[a]}':w.tolist() for a,w in P.items()});assert not os.path.exists(f) or open(f).read()==t,f;open(f,'w').write(t)
    for k in 'abc':
        for r in(50,60):
            for i in(0,1):
                n=f'q179{k}{r}N{i}';hN=holds(json.load(open(SP+n+'.json')))
                for a in ARM: d=arm(n,a,P[a]);put(n.replace('N',a),d,out);h=holds(d);T=d['rows'][0]['n_end'];nb=[x['meta']['pmk']['nb'] for x in d['rows']];print(f"{n.replace('N',a)}: {len(h)} rows, {d['mf']} slots; blocks {min(nb)} to {max(nb)}; new tokens a row can hold {min(h)} to {max(h)} of {T}, {sum(v==T for v in h)} rows hold all (N: {min(hN)} to {max(hN)})")
    d=arm('s179n','A',P['A']);put('s179a',d,out);print('s179a:',len(d['rows']),'rows; can hold',holds(d),'of',[x['n_end'] for x in d['rows']])
if __name__=='__main__': main()
