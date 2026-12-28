"""read227.py (host): step 227. Same given text (nothing-lowered free text, tokens 2,049 to 6,144) under every cut. Loss of a token = log p_gR - log p_arm. FROZEN (mk227.py): TELLS THEM APART if min(V,C,F,D) >= 2 x max(A,W,G) at digits + values, puzzles; the same for all tokens beside it
Beside it (round 7's statistics, on the given token only, full KL is not stored; written before the outputs were in): SQ mean of 1/2 loss^2 (what X's price is); TAIL sum d^2 / sum d of d = 1/2 loss^2 (Fable); LOST mean [p_R - p_arm]+ (Codex, given token in place of the top one); EXP log mean exp(d) (Gemini, d in place of the KL); ENT mean entropy change (Opus)"""
import json,re,os,sys,numpy as np
from tokenizers import Tokenizer
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';import glob
T=Tokenizer.from_file([p for p in(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json','/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3.5-4B/tokenizer.json') if os.path.exists(p)][0])
A=[a for a in 'RAWGQVCFDP' if os.path.exists(B+f'q179c50V_g{a}1.jsonl')];print('arms on file',A);HL='AWG';HM='VCFD'
M={x['rid'].split('_')[0]:x['meta'] for x in json.load(open(D+'E-0191/specs/q179c50V_gR1.json'))['rows']}
R={a:{x['rid'].split('_')[0]:x for x in map(json.loads,open(B+f'q179c50V_g{a}1.jsonl'))} for a in A};K=sorted(R['R'],key=str);assert all(sorted(R[a],key=str)==K for a in A);assert all(R[a][k]['gen'][:6144]==R['R'][k]['gen'][:6144] for a in A for k in K)
print('steps - tokens',{len(R['R'][k]['gen'])-len(R['R'][k]['st']) for k in K},'texts',{t:sum(M[k]['task']==t for k in K) for t in('math','zebra')})
S={a:{k:np.array(R[a][k]['st'],float) for k in K} for a in A};off={k:len(R['R'][k]['gen'])-len(R['R'][k]['st']) for k in K};KD={}
for k in K:
    g=R['R'][k]['gen'];m=M[k];vals=set()
    if m['task']!='math':
        G=m['gold'];G=eval(G) if isinstance(G,str) else G
        for v in {q for r in G['rows'] for q in r[1:]}:
            for w in(' '+v,' '+v.capitalize(),v,v.capitalize(),' '+v.lower()):
                q=T.encode(w,add_special_tokens=False).ids
                if q: vals.add(q[0])
    tk=[T.id_to_token(t) or '' for t in g];KD[k]=np.array([1 if re.fullmatch(r'[ĠH]*\d',t) else 2 if g[i] in vals else 3 if i and 'Ċ' in tk[i-1] else 0 for i,t in enumerate(tk)])
rg=np.random.default_rng(227)
def seg(a,k,i,j): z=S[a][k];o=off[k];return z[i-o:min(j,6144)-o]      # step s holds token s + off
def stat(a,ks,i=2048,j=6144,kinds=None):
    o={n:[] for n in('LOSS','SQ','LOST','ENT','EX','D2','D1')}
    for k in ks:
        x,r=seg(a,k,i,j),seg('R',k,i,j);w=KD[k][i:j]; w=np.ones(len(w),bool) if kinds is None else np.isin(w,kinds);l=(r[:,0]-x[:,0])[w];d=.5*l*l;n=max(1,len(l))
        o['LOSS'].append(l.mean() if len(l) else 0);o['SQ'].append(d.sum()/n);o['LOST'].append(np.maximum(0,np.exp(r[w,0])-np.exp(x[w,0])).sum()/n);o['ENT'].append((x[w,3]-r[w,3]).mean() if len(l) else 0);o['EX'].append(np.exp(np.minimum(d,50)).mean() if len(l) else 1);o['D2'].append((d*d).sum()/n);o['D1'].append(d.sum()/n)
    return {n:np.array(v) for n,v in o.items()}
def val(s,n,b=slice(None)): return np.log(s['EX'][b].mean()) if n=='EXP' else s['D2'][b].mean()/s['D1'][b].mean() if n=='TAIL' else s[n][b].mean()
for t in('zebra','math'):
    ks=[k for k in K if M[k]['task']==t];bt=rg.integers(0,len(ks),(2000,len(ks)))
    for lab,kn in(('digits + values',[1,2]),('digits',[1]),('values',[2]),('line starts',[3]),('other',[0]),('ALL tokens',None)):
        if t=='math' and lab in('values','digits + values'): continue
        st={a:stat(a,ks,kinds=kn) for a in A if a!='R'};print(f'## {t}, {lab}, n texts {len(ks)}, tokens a text {np.mean([np.isin(KD[k][2048:6144],kn).sum() if kn else 4096 for k in ks]):.0f}')
        for n in('LOSS','SQ','TAIL','LOST','EXP','ENT'):
            v={a:val(s,n) for a,s in st.items()};c={a:np.percentile([val(s,n,b) for b in bt],[2.5,97.5]) for a,s in st.items()} if n in('LOSS','ENT') else {};hl=[v[a] for a in HL if a in v];hm=[v[a] for a in HM if a in v]
            print(f'  {n:5}',' | '.join(f'{a} {v[a]:.5f}'+(f' [{c[a][0]:.4f},{c[a][1]:.4f}]' if a in c else '') for a in 'AWGQVCFDP' if a in v),f'|| min harmful / max harmless {min(hm)/max(hl):.2f}' if hl and hm else '')
    for w in range(2048,6144,1024): print('  window',w,'LOSS all',' '.join(f"{a} {val(stat(a,ks,w,w+1024),'LOSS'):+.4f}" for a in A if a!='R'),'ENT',' '.join(f"{a} {val(stat(a,ks,w,w+1024),'ENT'):+.4f}" for a in A if a!='R'))
