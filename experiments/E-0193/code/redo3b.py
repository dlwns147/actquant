import sys;sys.path.insert(0,'/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0193/code')
from redo193 import *
F=dict(NOSW='fork_NOSW',BULK='fork_BULK',K='rK',V='rV')
if __name__=='__main__':
    with Pool(4) as P: R=dict(zip(F,P.map(jobf,[D+f'E-0193/out/{f}.jsonl' for f in F.values()])))
    R={a:sorted(x) for a,x in R.items()};G=[x[1] for x in R['NOSW']];tk=np.array([('zebra' if 'z' in str(x[0]).lower()[:3] else 'math') for x in R['NOSW']]);V={a:np.array([x[3] for x in R[a]],float) for a in F}
    S={x['rid']:x['meta']['task'] for x in json.load(open(D+'E-0193/specs/fork.json'))['rows']};tk=np.array([S[x[0]] for x in R['NOSW']])
    for t in('all','math','zebra'):
        I=[i for i in range(len(G)) if t in('all',tk[i])]
        for a in('BULK','K','V'): print(t,a,'redo - NOSW, first 1,024 / 2,048 free tokens',[boot((V[a]-V['NOSW'])[I][:,c],[G[i] for i in I]) for c in(1,2)])
