import os,sys,json,numpy as np
sys.path.insert(0,'.');sys.argv=['x','d']
import sched179 as S
from mk179 import c
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_h285_';I=json.load(open('../info285.json'))
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_'
x,src=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=np.ones((768,5),bool)
P={}
for k in range(1,9):
    for y in json.load(open(SP+f'r{k}.json'))['rows']: P[y['group']]=len(y['prompt_ids'])
V={}
for k in range(1,9):
    z=np.load(D+f'{k}.jsonl.sx.npz')
    for n in z.files:
        if '_285X' in n: q,a=n[:-2].split('_285X');V.setdefault(a,{})[q]=z[n][:,2].astype(float)
for cl in('N4','N8'):
    for r in(50,60):
        t=f'{cl}_{r}';A=[];LEN=[];pr=[]
        for q,v in V[t].items():
            p=P[q];e_,t0=I[f'{q}_285X{t}#1'];rc=I[f'{q}_285R#1'][1];e_=min(e_,rc,S.LIM[cl],len(v))
            E,e=S.solve('Q',S.cap(r/100,cl,p),p,S.LIM[cl],st,kv,m,0);s=np.full(768,8);b=0;tk=[];fr=[]
            for n,k,i,w in E:
                if k=='s': b+=c(int(s[i]))-c(int(w));s[i]=w
                tk.append(n-p);fr.append(b)
            fr=np.array(fr)/(768*(19008-7488));R=S.rates(E,p,S.LIM[cl],st,kv);tk=np.array(tk);g=np.array([fr[tk<=u][-1] if (tk<=u).any() else 0 for u in range(e_)])
            B=[(g<=1e-9),(g>0)&(g<.25),(g>=.25)&(g<.5),(g>=.5)&(g<.75),(g>=.75)]
            A.append([v[:e_][k].sum() for k in B]);LEN.append([k.sum() for k in B]);pr.append([(R[0][:e_][k].sum(),R[1][:e_][k].sum()) for k in B])
        A,LEN,pr=map(np.array,(A,LEN,pr));print(t,'texts',len(A),'share of tokens',(LEN.sum(0)/LEN.sum()).round(2),'share of measured KL',(A.sum(0)/A.sum()).round(2),'m nats a token',(1e3*A.sum(0)/np.maximum(LEN.sum(0),1)).round(1),'price state',(1e3*pr[...,0].sum(0)/np.maximum(LEN.sum(0),1)).round(1),'KV',(1e3*pr[...,1].sum(0)/np.maximum(LEN.sum(0),1)).round(1),'mean total',A.sum(1).mean().round(1))
