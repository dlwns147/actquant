"""mk212.py (host): step 212 = main table at caps .70 and .80 (user 12-28 15:2x). Specs q179{a,b,c}{70,80}{X,N,G,S}{0,1}; what is on file (.70 N, G) is only checked. Each spec = the .60 spec of its arm (same items, prompts, seeds, codec, driver) with cap M and what follows from it
X  tables of sched179.py arm Q, cells_all.npz (as mkX195_60.py)     N  pmk.nb from M
G  GGA+PW, ONE KV width: the widest that holds the target length beside an all-2-bit state, the state plan by their DP on the bytes left (.70: KV 2, .80: KV 3)
S  2611.38968: least loss of its own grid (step 173, 60 windows) among KV 4/3/2 x state 8/6/4/3/2, one width each, that fits. Same plan as G: no spec, told
wid212.json: widths of the new plans -> mkplan212.py"""
import json,os,re,argparse,tempfile,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));import sched179 as S,mk179 as K9
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';BL={4:1114112,3:851968,2:589824}
GRID={};D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/'
_r={}
for s in(0,1,2):
    for x in map(json.loads,open(f'{D}g173_{s}.jsonl')): _r.setdefault((x['kv_bits'],x['state_bits']),[]).append(np.mean(x['per_doc_nll']))
GRID={k:float(np.mean(v)-np.mean(_r[16,16])) for k,v in _r.items() if k[0]<16 and k[1] in(8,6,4,3,2)}
by=lambda w:96+sum(K9.c(int(v)) for v in w)
def put(n,d):
    f=SP+n+'.json';t=json.dumps(d);new=not os.path.exists(f);assert new or open(f).read()==t,f+' is on file with other content'
    if new: open(f,'w').write(t)
W={};tmp=tempfile.mkdtemp();old=json.load(open(HERE+'/wid179g.json'))
for r in(.7,.8):
    for k,c in S.CL.items():
        T=S.LIM[k];q=T//128;tag=f'{c}{round(100*r)}';M=S.cap(r,k,0);room=lambda kv:M-S.WIN-q*BL[kv]
        kv=max(b for b in BL if room(b)>=by([2]*768));g=np.asarray(S.gga(room(kv)));ok=[(a,b) for a,b in GRID if room(a)>=by([b]*768)];u=min(ok,key=GRID.get);same=u==(kv,int(g[0])) and len(set(g.tolist()))==1
        print(f'{k} r {r}: cap {M/1e6:.1f} MB; G = KV {kv} bit + state {g.mean():.2f} bit {dict(zip(*[v.tolist() for v in np.unique(g,return_counts=True)]))}, left over {(room(kv)-by(g))/1e6:.2f} MB; S = KV {u[0]} + state {u[1]} (loss +{GRID[u]:.3f}; next {sorted((round(GRID[z],3),z) for z in ok)[1:3]})','= G' if same else '')
        P={'G':(f'G79{tag}',kv,g)};W[f'G79{tag}']=g.tolist()
        if not same: P['S']=(f'G79{tag}s',u[0],np.full(768,u[1]));W[f'G79{tag}s']=[u[1]]*768
        if f'G79{tag}' in old: assert old[f'G79{tag}']==g.tolist(),tag
        S.K9.SP=tmp;S.specs(argparse.Namespace(out=tmp,k=[k],r=[r],arms=['Q'],kv=S.O+'p179h_k1',cells=HERE+'/cells_all.npz',drop=[],floor=0,kvsign=1))
        for i in(0,1):
            Q=json.load(open(f'{tmp}/q179{tag}Q{i}.json'));cell={}
            for a in 'XNGS':
                if a=='S' and 'S' not in P: continue
                src='S' if a=='S' and c in 'ab' else 'G' if a=='S' else a;f=SP+f'q179{tag}{a}{i}.json'
                d=json.load(open(SP+f'q179{c}60{src}{i}.json'));o0=f'_79{c}60{src}';hold=[]
                if a in 'GS': d.update(plan=P[a][0],pb=by(P[a][2]))
                for x,y in zip(d['rows'],Q['rows']):
                    m=x['meta'];p=len(x['prompt_ids']);assert x['rid'].count(o0)==1 and x['rid'].split('_')[0]==y['rid'].split('_')[0] and x['seed']==y['seed'] and x['prompt_ids']==y['prompt_ids'];x['rid']=x['rid'].replace(o0,f'_79{tag}{a}');assert m['arm'].endswith(f'{c}60{src}');m['arm']=m['arm'][:-4]+tag+a;m['M']=S.cap(r,k,p);assert m['M']==y['meta']['M']
                    if a=='X': m['tab']=y['meta']['tab']
                    elif a=='N': m['pmk']=dict(m['pmk'],nb=K9.nbp(m['M']))
                    else: m.update(kvw=P[a][1],plan=d['plan'],state=d['pb'])
                    if a!='X' and len(hold)<40: hold.append(max(K9.walk(x,p+x['n_end']))-p)
                if a in 'NG' and os.path.exists(f):      # on file since 12-28: same rows, caps, blocks, plan
                    z=json.load(open(f));e=[(x['rid'],k_) for x,y in zip(d['rows'],z['rows']) for k_ in set(x['meta'])|set(y['meta']) if x['meta'].get(k_)!=y['meta'].get(k_)];h=[k_ for k_ in set(d)|set(z) if k_!='rows' and d.get(k_)!=z.get(k_)]
                    assert not h and not e and [x['rid'] for x in d['rows']]==[x['rid'] for x in z['rows']],(a,tag,h,e[:4]);w='on file, equal'
                else: put(f'q179{tag}{a}{i}',d);w='written'
                print(f'  q179{tag}{a}{i}',len(d['rows']),w,'| holds',(min(hold),max(hold)) if hold else '-','of',T)
json.dump(W,open(HERE+'/wid212.json','w'))
