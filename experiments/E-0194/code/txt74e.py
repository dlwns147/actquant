"""txt74.py: post hoc, no GPU. How do the texts of step 68 / 69 / 71 arms differ (546 puzzles, thinking up to 4,096 tokens or its close): rate per 1,000 tokens of doubt words, contradictions, restarts, checks; first token at which the thinking says it has a full solution. Paired differences to F1u (K1, C1, C2, HC, FU) and to HC (G1, J1). Container"""
import json,glob,re,numpy as np
from tokenizers import Tokenizer
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';T=Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');TE=248069;rg=np.random.default_rng(0)
A=dict(F1u='E-0194/b/F1u_0[0-7]',K1='E-0191/out/f/t68_K1_[0-3]',C1='E-0191/out/f/t71_C1_[0-3]',C2='E-0191/out/f/t71_C2_[0-3]',HC='E-0194/b/HC_0[0-7]',G1='E-0191/out/f/t71_G1_[0-3]',J1='E-0191/out/f/t69_J1_[0-3]',FU='E-0191/out/f/t66_FU_[0-3]')
P=dict(wait=r'\b[Ww]ait\b',contra=r'[Cc]ontradict|[Ii]nconsisten|[Cc]onflict',error=r'[Mm]istake|[Mm]isread|[Ee]rror\b|\bincorrect',restart=r"[Rr]e-?(?:read|evaluate|examine|check|verify|trace|start)|[Ss]tart over|[Ll]et(?:'s| me) (?:try|redo)",check=r'[Cc]heck|[Vv]erif',case=r'\b[Cc]ase \d|\bIf |[Ss]uppose|[Aa]ssum|[Pp]ossibilit')
S=re.compile(r'[Ff]inal (?:[Ss]olution|[Aa]nswer|[Gg]rid|[Tt]able|[Aa]ssignment|[Cc]heck|[Cc]onfiguration)|[Aa]ll (?:clues|constraints|conditions) (?:are )?(?:satisfied|met|hold)|[Ss]olution (?:found|is|summary)|[Cc]onstruct(?:ing)? (?:the )?(?:JSON|[Oo]utput)');R={}
for a,p in A.items():
    R[a]={}
    for f in sorted(glob.glob(D+p+'.jsonl')):
        for r in map(json.loads,open(f)):
            if r['meta']['task']!='zebra': continue
            g=r['gen'][:4096];c=TE in g;g=g[:g.index(TE)] if c else g;s=T.decode(g);n=len(g);m=S.search(s);t=n*m.start()/len(s) if m else np.nan
            R[a][r['group']]=dict(n=n,closed=100.*c,found=100.*(m is not None),first=t if m else n,after=n-t if m else 0.,h=len(r['meta']['gold']['rows']),**{k:len(re.findall(x,s)) for k,x in P.items()})
    assert len(R[a])==546,(a,len(R[a]))
R['EE']={}
for r in map(json.loads,open(D+'E-0187/results/rows_EE_zebra.jsonl')):
    g=r['gen_ids'][:4096];c=TE in g;g=g[:g.index(TE)] if c else g;q=T.decode(g);n=len(g);m=S.search(q);t=n*m.start()/len(q) if m else np.nan
    R['EE'][r['id']]=dict(n=n,closed=100.*c,found=100.*(m is not None),first=t if m else n,after=n-t if m else 0.,h=0,**{k:len(re.findall(x,q)) for k,x in P.items()})
A=dict(A,EE='');I=sorted(R['F1u']);j=rg.integers(0,546,(4000,546));g=lambda a,k:np.array([R[a][i][k] for i in I],float)
print('arm    '+' '.join('%8s'%k for k in('n','closed','found','first','after',*P)),'(counts per 1,000 tokens)')
for a in A: print('%-6s'%a,' '.join('%8.1f'%(g(a,k).mean()) for k in('n','closed','found','first','after')),' '.join('%8.2f'%(1000*g(a,k).sum()/g(a,'n').sum()) for k in P))
rt=lambda a,k,z:1000*g(a,k)[z].sum(-1)/g(a,'n')[z].sum(-1);al=np.arange(546)
for a,b in(('F1u','EE'),('HC','EE'),('K1','EE'),('K1','F1u'),('C1','F1u'),('C2','F1u'),('HC','F1u'),('FU','F1u'),('J1','HC'),('G1','HC')):
    o=[]
    for k in('n','found','first','after'): d=g(a,k)-g(b,k);o.append('%s %+.0f [%.0f, %.0f]'%(k,d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))))
    for k in P: o.append('%s %+.2f [%.2f, %.2f]'%(k,rt(a,k,al)-rt(b,k,al),*np.percentile(rt(a,k,j)-rt(b,k,j),(2.5,97.5))))
    print(a,'-',b,' | '.join(o))
