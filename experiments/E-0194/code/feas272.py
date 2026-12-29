"""feas272.py (host, no GPU): the token-position ceiling on the counters under X's OWN state schedule (p131): at each written line, how many KV blocks could stay at 4 bit with all others at 2 bit in the bytes X holds, against the number of blocks that hold the 20 live counter values
plus: does the need weight move the state share the same way in both halves of the texts (same texts, need against ones)"""
import json,numpy as np,itertools,sched179 as S,tokenizers,mk268 as K
import price271 as P
D=S.F.D;Z=json.load(open(K.SP+'q179t68A.json'))['rows'];tok=tokenizers.Tokenizer.from_file(K.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
p=len(Z[0]['prompt_ids']);print('prompt',p)
for r in(.5,.6):
    d=json.load(open(K.SP+f'q179t69X{"H" if r==.5 else "K"}.json'));m=d['rows'][0]['meta'];M=m['M'];cur=np.full(768,8);tab={n:e for n,e in m['tab']};x,_=S.load(S.O+'p179h_k1');E,end=S.solve('Q',M,p,12288,*S.prices(x,np.arange(32)),P.m,0);st=float(S.UB);kv=np.full(64,4);ev={};R={}
    for n,k,i,w in E: ev.setdefault(n,[]).append((k,i,w))
    for n in range(p,end+1):
        for k,i,w in ev.get(n,[]):
            if k=='s': st-=S.B[S.W.index(cur[i])]-S.B[S.W.index(w)];cur[i]=w
            else: kv[i]=w
        b=n//128;R[n]=(b,(M-S.WIN-st-b*S.B2)/(S.B4-S.B2),kv.mean())      # blocks that may stay at 4 bit, all else 2 bit
    G=[]
    for i in range(20):
        g=K.gold(*K.gen(i));e=tok.encode(g,add_special_tokens=False);L=[l for l in g.split('\n') if l.strip()];pos=0;line=[]
        G.append((g,e))
    print('cap',r,'blocks held, blocks that may stay at 4 bit, mean KV width of X, at new token:',{t:(R[p+t][0],round(R[p+t][1],1),round(float(R[p+t][2]),2)) for t in range(500,end-p,750)})
print(G[0][0][:300])
a=[]
for q in itertools.combinations(range(8),4):
    q=np.array(q);f=[]
    for z in(P.N,P.O):
        F,_=P.freed(S.prices(z,q),P.capp('counters',.5,3955,7031),3955,12288);F=F[:6285];f.append(F[:,:768].sum()/F.sum())
    a.append(f)
a=np.array(a)*100;print('state share of freed bytes, counters .50, need - ones over the 70 sets of 4 texts: mean %.2f points, above 0 in %d'%((a[:,0]-a[:,1]).mean(),(a[:,0]>a[:,1]).sum()),'| spread of the share between sets',a[:,1].std().round(2))
