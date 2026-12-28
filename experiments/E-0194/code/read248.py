"""read248.py = read246.py for the rule without labels (XC thinking, side_246_z<cell>; other texts XC own result):  (host) CELL..: step 246 / 247 by the rules in mk246.py, mk247.py. XR = the answers written again (side_246_y<cell>.json, right = graded right AND ended by itself) on texts whose thinking closed, XW's own result elsewhere; against XW, X, and XF3, XF4 when graded. Items bootstrap (both seeds of an item together), 10,000 draws"""
import json,sys,os,collections,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';side=lambda n:{k:(float(v['right']),v['task'],bool(v['stopped']),v['n']) for k,v in json.load(open(R+f'side_{n}.json'))['rows'].items()}
for c in sys.argv[1:]:
    A={a:side(f'q179{c}{a}') for a in('X','XW','XC','XF3') if os.path.exists(R+f'side_q179{c}{a}.json')};Y={k.split('|')[1]:v for k,v in json.load(open(R+f'side_246_z{c}.json')).items()};W=A['XC'];assert set(Y)<=set(W) and len(W)==400 and all(set(a)==set(W) for a in A.values())
    A['XR']={k:((float(Y[k]['right']),v[1],Y[k]['stopped'],Y[k]['n']) if k in Y else v) for k,v in W.items()};items=sorted({k.split('#')[0] for k in W});G=np.random.default_rng(246).integers(0,len(items),(10000,len(items)));task={k.split('#')[0]:v[1] for k,v in W.items()};tk=np.array([task[i] for i in items])
    m={a:np.array([[v[i+'#1'][0],v[i+'#2'][0]] for i in items]).mean(1)*100 for a,v in A.items()};e={a:np.array([[v[i+'#1'][2],v[i+'#2'][2]] for i in items]).mean(1)*100 for a,v in A.items()}
    print(f'== {c}: {len(Y)} of 400 answers written again');T=sorted(set(tk))
    for a in m: print(f'{a:4} right {m[a].mean():5.1f}',*[f'{t} {m[a][tk==t].mean():5.1f}' for t in T],f'| ended {e[a].mean():5.1f}')
    for b in [a for a in m if a!='XR']:
        o=[]
        for t in ['all']+T:
            w=np.ones(len(items),bool) if t=='all' else tk==t;d=m['XR']-m[b];z=(d*w)[G].sum(1)/w[G].sum(1);o.append(f'{t} {d[w].mean():+.1f} [{np.percentile(z,2.5):.1f}, {np.percentile(z,97.5):.1f}]')
        print(f'XR - {b:4}',' | '.join(o))
    f=collections.Counter((v[1],bool(W[k][0]),bool(A['XR'][k][0])) for k,v in W.items() if k in Y);print('on the texts written again (task, right before, right now):',dict(f))
