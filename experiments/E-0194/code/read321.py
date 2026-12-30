"""read321.py 50|60 rows|read (host): step 321 = read306u.py / read310.py with the settled static baselines T (GGA+PW + fixed KV split; at .50, and at .60 16K, also 2611.38968 + PW) and S (2611.38968 + PW, .60 4K and 8K; 16K = T) beside X. read306t.py with the settled rivals N, A, H, I beside X and G. Rule for X - rival, written 12-30 19:4x before any rival output was read: X keeps more CONTENT than a rival only if X - rival among texts both ended is above 0 with its interval; a lead in all texts alone is reach or ending. Uncompressed ref306b_T1. rows: joins q179kl{4,8,6}{X,G}, decodes, writes rows for box306.sh. read: right of all; ended; PRIMARY (read306.py docstring): U - X among texts BOTH ended (KOR's own grader decides, no bracket test: p154), paired, bootstrap 95 %; >= 5 with interval above 0 = shows room for the score. Refuses while a part is missing
 Limit: items enter a class by the uncompressed text's length and only if it ended, which favours U in 'right of all', not in the both-ended comparison"""
import json,sys,numpy as np
CAP=sys.argv.pop(1);Z={'50':'kl','60':'km'}[CAP]
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';S='/login-scratch/claude-9112/s/745504671245/scratchpad/s306/'+Z+'_321.jsonl'
U={q['id']:q for q in map(json.loads,open(B+'ref306b_T1.jsonl')) if q['level']=='logic'};R='XT' if CAP=='50' else 'XTS';A={a:{} for a in R}
for a in R:
    for c in '486':
        n=f'q179{Z}{c}'+('T' if a=='S' and c=='6' else a);P={r['rid']:r for r in json.load(open(D+f'E-0191/specs/{n}.json'))['rows']};k=0
        for q in map(json.loads,open(B+n+'.jsonl')): r=P[q['rid']];assert q['seed']==r['seed'] and q['prompt_ids']==r['prompt_ids'];A[a][r['meta']['item']]=dict(q,lim=r['n_end']);k+=1
        assert k==len(P),n
if sys.argv[1]=='rows':
    import tokenizers;T=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
    with open(S,'w') as f:
        for a in A:
            for i,q in A[a].items(): u=U[i];f.write(json.dumps(dict(id=a+'#'+i,task='kor',level='logic',gold=u['gold'],text=T.decode(q['gen'],skip_special_tokens=False)))+'\n')
    print(sum(map(len,A.values())));sys.exit()
V={q['id']:q['value'] for q in json.load(open(B+Z+'_321.score.json'))};W={q['id']:q['value'] for q in json.load(open(B+'ref306b_T1.score.json'))};rng=np.random.default_rng(306);I=sorted(A['X']);assert all(set(I)==set(A[a]) for a in A)
t={'U':{i:(U[i]['stopped'],W[i]>0,len(U[i]['gen'])) for i in I},**{a:{i:(A[a][i]['stopped'],V[a+'#'+i]>0 and A[a][i]['stopped'],len(A[a][i]['gen'])) for i in I} for a in A}}
for a,v in t.items(): z=np.array([v[i] for i in I],float);print(a,len(I),f'right {100*z[:,1].mean():.1f} ended {100*z[:,0].mean():.1f} right among ended {100*z[z[:,0]>0,1].mean():.1f} tokens {z[:,2].mean():.0f}')
for a,b in[('U',r) for r in R]+[('X',r) for r in R[1:]]:
    for w,J in(('all',I),('both ended',[i for i in I if t[a][i][0] and t[b][i][0]])): d=np.array([100.*(t[a][i][1]-t[b][i][1]) for i in J]);s=d[rng.integers(0,len(d),(10000,len(d)))].mean(1);print(f'{a} - {b} {w} ({len(J)}): {d.mean():+.1f} [{np.percentile(s,2.5):.1f}, {np.percentile(s,97.5):.1f}], one alone right {int((d>0).sum())} / {int((d<0).sum())}')

L={i:('4K' if len(U[i]['gen'])<=4096 else '8K' if len(U[i]['gen'])<=10240 else '16K') for i in I}
for c in('4K','8K','16K'): print(c,{a:round(100*np.mean([t[a][i][1] for i in I if L[i]==c]),1) for a in t},'n',sum(v==c for v in L.values()))
