"""score77.py: step 77, frozen reading with the 10:20 correction: RIGHT BY 8,192 = the arm's own text, answer included, complete by 8,192 and the common reader's table right. Host"""
import json,glob,re,numpy as np
from tokenizers import Tokenizer
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');jl=lambda f:map(json.loads,open(f));M=8192;TE=248069;W=(13784,13428)
s=open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/score72.py').read();i=s.index('def cells');n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());exec(s[i:s.index("if sys.argv")])
F=sorted(glob.glob(A+'E-0191/out/f/t77r_*.jsonl'));assert len(F)==8,len(F);H={}
for f in F:
    for r in jl(f): m=r['meta'];z=cells(r,m['t0']);H.setdefault(m['arm'],{})[r['group']]=dict(hand=100.*(bool(z) and all(z)),bad=z is None,closed=100.*m['closed'],set=m['set'],t0=m['t0'])
P=dict(F1u=('E-0194/b/F1u_0[0-7]','E-0194/b/bfz_F1u_0?'),HC=('E-0194/b/HC_0[0-7]','E-0194/b/bfz_HC_0?'),K1=('E-0191/out/f/t77_K1_?',),J1=('E-0191/out/f/t77_J1_?',),DB7u=('E-0194/b/DB7u_0[0-7]',))
for a,ps in P.items():
    for p in ps:
        for f in glob.glob(A+p+'.jsonl'):
            for r in jl(f):
                if r['group'] in H[a]:
                    g=r['gen'];d=H[a][r['group']];d['own']=100.*(TE in g[:M] and bool(r['stopped']) and len(g)<=M);c=cells(r,g.index(TE) if TE in g else 0) if d['own'] else None;d['ownright']=100.*(bool(c) and all(c));h=g[:d['t0']];d['wait']=sum(t in W for t in h)
for r in jl(A+'E-0187/results/rows_EE_zebra.jsonl'):
    if r['id'] in H['EE']: d=H['EE'][r['id']];g=r['gen_ids'];d['own']=100.*(TE in g[:M] and not r['hit_cap'] and len(g)<=M);d['ownright']=np.nan;d['wait']=sum(t in W for t in g[:d['t0']])
for a in H:
    for d in H[a].values(): d['right']=d['hand'] if d['own'] else 0.
I=sorted(H['HC']);assert len(I)==264 and all(set(H[a])==set(I) for a in('F1u','K1','J1'));S=np.array([H['HC'][k]['set'] for k in I]);x=lambda a,e:np.array([H[a][k][e] for k in I],float)
def c(d): j=np.random.default_rng(0).integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t;print('unreadable',{a:sum(d['bad'] for d in H[a].values()) for a in H})
for w,m in(('pooled',S!=''),('dev',S=='dev'),('fresh',S=='fresh')):
    for e in('right','hand','own','closed','ownright'):
        X={a:x(a,e)[m] for a in('F1u','HC','K1','J1')};g,k,j,D=c(X['HC']-X['F1u']),c(X['K1']-X['F1u']),c(X['J1']-X['HC']),c(X['K1']-X['F1u']-X['J1']+X['HC'])
        print('%-7s%-9s'%(w,e),' '.join('%s %.1f'%(a,v.mean()) for a,v in X.items()),'' if w!='dev' else ' '.join('%s %.1f'%(a,np.mean([d[e] for d in H[a].values()])) for a in('EE','DB7u')),'| gap',q(g),'K1-F1u',q(k),'J1-HC',q(j),'Delta',q(D),'K1-HC',q(c(X['K1']-X['HC'])))
        if w=='pooled' and e=='right': R=(g,D)
        if w=='pooled' and e=='own': O=(g,D)
g,D=R;print('Wait per 1,000',{a:round(1000*sum(d['wait'] for d in H[a].values())/sum(d['t0'] for d in H[a].values()),2) for a in H});print('FROZEN:','USEFUL' if g[1]>0 and D[0]>=g[0]/2 and D[1]>0 else 'ONLY CLOSING' if g[1]>0 and O[1][0]>=O[0][0]/2 and O[1][1]>0 and D[0]<g[0]/4 else 'OPEN')
