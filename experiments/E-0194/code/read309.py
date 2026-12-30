"""read309.py [FILE] (host): gate of mk309.py. right share = moves equal to the one shortest solution before the first difference, of all"""
import json,re,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';f=sys.argv[1] if len(sys.argv)>1 else 'ref309_U'
def sol(k,a,b):
    if k==1: return [(1,a,b)]
    c=3-a-b;return sol(k-1,a,c)+[(k,a,b)]+sol(k-1,c,b)
def pre(q):
    S=sol(*q['gold']);M=[tuple(map(int,m)) for m in re.findall(r'\[\s*(\d+)\s*,\s*(\d)\s*,\s*(\d)\s*\]',q['text'])];k=0
    while k<min(len(S),len(M)) and S[k]==M[k]: k+=1
    return 100*k/len(S),k==len(S)==len(M),len(M)
if __name__=='__main__':
    R=[json.loads(l) for l in open(D+f+'.jsonl')]
    for n in sorted({q['gold'][0] for q in R}):
        Q=[q for q in R if q['gold'][0]==n];P=[pre(q) for q in Q];e=100*np.mean([q['stopped'] for q in Q]);p=np.mean([x[0] for x in P]);t=np.median([len(q['gen']) for q in Q])
        print(n,'disks',len(Q),f'ends {e:.0f} right share {p:.1f} whole {100*np.mean([x[1] for x in P]):.0f} median tokens {t:.0f} moves written {np.median([x[2] for x in P]):.0f}','PASS' if e>=85 and 50<=p<=95 and 3000<=t<=16000 else 'fail')
