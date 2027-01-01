"""read420.py rows | read (host; step 420, rules in mk420.py; written before any output). rows: KOR texts of arm O2 (b/q179kp{4,8,6}O2_413s.jsonl) -> b/kor420.rows.jsonl for box306.sh -> b/kor420.score.json. read: 16K and KOR each, then the three tasks with equal weight (pool409.py's weights): O2 (4K: O3) - PM-KVQ on @5 95 %, the other forms and Og beside"""
import sys,json,os,numpy as np
MODE=sys.argv[1];sys.argv=['x','none'];s=open('read409.py').read();exec(s[:s.index("if sys.argv[1]=='rows'")])
def o2():
    o={}
    for t in '468':
        n=f'q179kp{t}O2';P={r['rid']:r for r in json.load(open(SP+n+'.json'))['rows']};k=0
        for q in map(json.loads,open(B+n+'_413s.jsonl')): r=P[q['rid']];assert q['seed']==r['seed'] and q['prompt_ids']==r['prompt_ids'];k+=1;o[r['meta']['item'],r['meta']['draw']]=(t,q['gen'],bool(q['stopped']),r['n_end'])
        assert k==len(P),(n,k)
    assert len(o)==416;return o
if MODE=='rows':
    import tokenizers;T=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
    with open(B+'kor420.rows.jsonl','x') as f:
        for (i,k),(t,q,e,l) in o2().items(): f.write(json.dumps(dict(id=f'O2#{i}#{k}',task='kor',level='logic',gold=U[i]['gold'],text=T.decode(q,skip_special_tokens=False)))+'\n')
    sys.exit()
g=np.random.default_rng(420);KF=dict(N='NT',A='AF',H='HE',I='IW',Og='Og');NAME=dict(O2='METHOD at the peak of @5',Og='method, ledger cap',N='PM-KVQ on 8 bit',A='on @4',H='on @5',I='on @6')
K=cell('kp');SC={q['id']:q['value']>0 for q in json.load(open(B+'kor409_kp.score.json'))};V={a:(K[KF[a]],KF[a],SC) for a in KF};V['O2']=(o2(),'O2',{q['id']:q['value']>0 for q in json.load(open(B+'kor420.score.json'))})
IK=sorted({k[0] for k in K['Og']});cl=np.array([K['Og'][i,0][0] for i in IK]);ix=g.integers(208,size=(20000,208));bx={};R=lambda c,a:json.load(open(f'{B}results/side_q179{c}50{a}.json'))['rows']
def kor(a,e=0):
    v,n,S=V[a];return 100*np.array([np.mean([v[i,k][2] and (e or S[f'{n}#{i}#{k}']) for k in(0,1)]) for i in IK])
def cellv(c,a,t,key='right'):
    x=R(c,'O3' if (a,c)==('O2','r') else a);z=R(c,'H');assert set(x)==set(z) and len(x)==400;J=sorted({i[:-2] for i in z if t in(None,z[i]['task'])});return 100*np.array([np.mean([x[q+s][key] for s in('#1','#2')]) for q in J])
ci=lambda d,b,p=2.5:'%+.2f [%.2f, %.2f]'%(d,*np.percentile(b,(p,100-p)))
def one(name,f):
    print(name,{NAME[a]:round(float(f(a).mean()),1) for a in NAME})
    for a in('H','N','A','I','Og'): x=f('O2')-f(a);b=x[g.integers(len(x),size=(20000,len(x)))].mean(1);print('   O2 -',NAME[a],ci(x.mean(),b),'(95 %)',ci(x.mean(),b,.625),'(98.75 %)','<- frozen' if a=='H' else '')
one('16K .50',lambda a:cellv('v',a,None));one('   ended',lambda a:cellv('v',a,None,'stopped'));one('KOR logic .50',kor);one('   ended',lambda a:kor(a,1))
for t,n in(('4','4K'),('8','8K'),('6','16K')): print('   KOR class',n,{NAME[a]:round(float(kor(a)[cl==t].mean()),1) for a in NAME})
def arm(a):
    P,Q=[],[]
    for t in('math','zebra'):
        p=[];q=[]
        for c in 'ruv': v=cellv(c,a,t);b=bx.setdefault((c,t),g.integers(len(v),size=(20000,len(v))));p.append(v.mean());q.append(v[b].mean(1))
        P.append(np.mean(p));Q.append(np.mean(q,0))
    k=kor(a);P.append(k.mean());Q.append(k[ix].mean(1));return np.array(P),np.array(Q)
W={a:arm(a) for a in NAME};print('THE TASK SET, .50, equal weight a task (maths, puzzles, KOR):')
for a,(p,q) in W.items(): print(f'  {NAME[a]:26} {p[0]:.1f} {p[1]:.1f} {p[2]:.1f} | mean {p.mean():.1f}'+('' if a=='O2' else ' | O2 - it '+ci(W['O2'][0].mean()-p.mean(),W['O2'][1].mean(0)-q.mean(0))+' (95 %) '+ci(W['O2'][0].mean()-p.mean(),W['O2'][1].mean(0)-q.mean(0),.625)+' (98.75 %)'+(' <- frozen' if a=='H' else '')))
