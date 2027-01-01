"""read409.py rows [kp|kq|w4] | read (host; step 409, rules in mk409.py; written before any output). rows CELLS -> D/E-0194/b/kor409_<cells>.rows.jsonl for box306.sh -> kor409_<cells>.score.json. read: whatever caps are whole. w4 = step 408's two draws with the KV and state uncompressed (cap 24,576), cut here at the class's target length"""
import json,sys,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';SP=D+'E-0191/specs/'
U={q['id']:q for q in map(json.loads,open(B+'ref306b_T1.jsonl')) if q['level']=='logic'}
def forms(c,t): return {r:next(a for a in r if os.path.exists(f'{SP}q179{c}{t}{a}.json')) for r in('NT','AF','HE','IW')}
def load(c,t,a):
    n=f'q179{c}{t}{a}';P={r['rid']:r for r in json.load(open(SP+n+'.json'))['rows']};o={}
    for q in map(json.loads,open(B+n+'.jsonl')): r=P[q['rid']];assert q['seed']==r['seed'] and q['prompt_ids']==r['prompt_ids'];o[r['meta']['item'],r['meta']['draw']]=(t,q['gen'],bool(q['stopped']),r['n_end'])
    assert len(o)==len(P),n;return o
def w4():
    o={}
    for t in '468':
        for q in map(json.loads,open(B+f'ref408_q179kl{t}X.jsonl')): k=(q['meta']['item'],0 if q['rid'].endswith('+5000000') else 1);assert k not in o;ok=q['stopped'] and len(q['gen'])<=q['lim'];o[k]=(t,q['gen'][:q['lim']],ok,q['lim'])
    assert len(o)==416;return o
def cell(c):
    if c=='w4': return {'W4':w4()}
    V={}
    for t in '468':
        for g,a in {**forms(c,t),'Og':'Og',**({'Oz':'Oz'} if c=='kp' else {})}.items(): V.setdefault(g,{}).update(load(c,t,a))
    assert all(len(v)==416 for v in V.values());return V
if sys.argv[1]=='rows':
    import tokenizers;T=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
    for c in sys.argv[2:]:
        V=cell(c)
        with open(B+f'kor409_{c}.rows.jsonl','x') as f:
            for g,v in V.items():
                for (i,k),(t,q,s,l) in v.items(): f.write(json.dumps(dict(id=f'{g}#{i}#{k}',task='kor',level='logic',gold=U[i]['gold'],text=T.decode(q,skip_special_tokens=False)))+'\n')
        print(c,{g:len(v) for g,v in V.items()})
    sys.exit()
rng=np.random.default_rng(409);S={};L={};I=None
for c in('kp','kq','w4'):
    if not os.path.exists(B+f'kor409_{c}.score.json'): continue
    Q={q['id']:q['value'] for q in json.load(open(B+f'kor409_{c}.score.json'))}
    for g,v in cell(c).items(): S[c,g]={k:(x[2],Q[f'{g}#{k[0]}#{k[1]}']>0 and x[2],len(x[1]),x[3],x[0]) for k,x in v.items()};I=I or sorted({k[0] for k in v})
N={'NT':'PM-KVQ on 8 bit','AF':'on GGA+PW @4','HE':'@5','IW':'@6','Og':'THE METHOD','Oz':'nothing lowered','W4':'W4 alone'};J=rng.integers(len(I),size=(20000,len(I)))
m=lambda s,j:100*np.array([np.mean([s[i,k][j] for k in(0,1)]) for i in I],float)
for (c,g),s in S.items(): e=m(s,0).mean();r=m(s,1).mean();cl=' '.join(f"{n} {100*np.mean([x[1] for x in s.values() if x[4]==t]):.1f}" for t,n in(('4','4K'),('8','8K'),('6','16K')));print({'kp':'.50','kq':'.60','w4':'-'}[c],f'{N[g]:18} right {r:.1f} ended {e:.1f} right among ended {100*r/e:.1f} | {cl} | cut by memory {100*np.mean([not x[0] and x[2]<x[3] for x in s.values()]):.1f}')
# p200: draw 1 carries the seed that chose the items' classes, draw 2 is fresh: told apart
for (c,g),s in S.items(): print('   by draw',c,N[g],{k+1:(round(100*np.mean([s[i,k][1] for i in I]),1),round(100*np.mean([s[i,k][0] for i in I]),1)) for k in(0,1)},'(right, ended)')
def d(a,b,w,p):
    x=m(a,1)-m(b,1);q=x[J].mean(1);k=[z for z in a if a[z][0] and b[z][0]];y={}
    for z in k: y.setdefault(z[0],[]).append(100.*(a[z][1]-b[z][1]))
    f=np.array([np.mean(v) for v in y.values()]);h=f[rng.integers(len(f),size=(20000,len(f)))].mean(1);lo,hi=np.percentile(q,(p,100-p));print(f'  {w}: {x.mean():+.2f} [{lo:.2f}, {hi:.2f}] | ended {(m(a,0)-m(b,0)).mean():+.1f} | both ended ({len(k)}) {f.mean():+.1f} [{np.percentile(h,2.5):.1f}, {np.percentile(h,97.5):.1f}]');return x.mean(),lo,hi
for c in('kp','kq'):
    if (c,'Og') not in S: continue
    G=S[c,'Og'];print('CAP','.50' if c=='kp' else '.60');q=[d(G,S[c,r],'method - '+N[r],.625) for r in('NT','AF','HE','IW')];print('  LEAD over all four (98.75 % each):','SHOWN' if all(z[1]>0 for z in q) else 'NOT SHOWN')
    if ('kp','Oz') in S: x,lo,hi=d(S['kp','Oz'],G,'nothing lowered - method',2.5);print('  ROOM from taking the cuts away (no bound on other allocations, p200):','ROOM' if x>=3 and lo>0 else 'NONE' if hi<3 else 'OPEN')
    if ('w4','W4') in S: d(S['w4','W4'],G,'W4 alone - method',2.5)
if ('w4','W4') in S and ('kp','Oz') in S: d(S['w4','W4'],S['kp','Oz'],'START CODES: W4 alone - nothing lowered',2.5)
