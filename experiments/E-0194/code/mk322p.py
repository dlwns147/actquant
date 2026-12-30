"""mk322p.py (host): i20 (B), (C): REAL gradual queues, Nemotron, the 8 unseen texts of set C at 4,096 tokens (caps .50, .60) and the 8 of the 8K set at 8,192 (.50): rr322p{50,60,8k}_i, plans ../plan322p.json. ALL prices from the SAME files pr322l{A,B} (12 texts, 8 draws)
ARMS exact | J present price | G2 GGA's head cost at J's state bytes | SP stored-path price, one queue | S2 heads by the stored-path price at J's state bytes (the head choice alone, as G2) | SB stored-path price with the basis (rotated or not) of each head and width by the same price | FQ summed over the text before squaring, but the one-shot error of the exact state (FisherQuant's form, 2612.33476; p164, k100) | SR every head rotated, stored-path price of the rotated codec
FROZEN 12-31 06:1x, before any output (plan.md, i20): (B) SP / better of J and G2 <= .90 with interval < 1 on the 8 texts of a setting = the new score there; S2 against G2 told likewise (the choice alone); interval of SP / J holding 1 at all three settings = tie. (C) SB / better of SP and SR <= .95 with interval < 1 = a basis a head, else one basis a model
Forecast (lead): SP / J .85 to .97; SB / SP .5 to .7; SR close to SB on this model"""
import json,numpy as np,sol322c as S
D=S.D;KEY='nemo4b';I=json.load(open(f'../info322_{KEY}.json'));g=S.geo('nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16');NM=[f'pr322lA_{i}' for i in(1,3,5,7)]+[f'pr322lB_{i}' for i in range(4)]
s,k,c=(x.mean(0) for x in S.rates(NM));sp=[];fq=[]
for n in NM:
    z=np.load(D+f'E-0194/b/{n}.jsonl.price.npz')
    for q in z.files:
        if q[:3]=='sp_': x=z[q].astype(float);sp.append(.5*x.sum(-1)**2/(x.shape[-1]*9-9))
        if q[:3]=='st_': x=z[q].astype(float);fq.append(.5*x.sum(-1)**2/(x.shape[-1]*9))
sp=np.mean(sp,0);fq=np.mean(fq,0);assert len(z.files) and sp.shape==(g['L'],g['H'],2,5) and s.shape==sp.shape[:2]+(5,)
bw=sp.argmin(2);mn=sp.min(2);basis=[[l,h,[S.SW[i] for i in range(5) if bw[l,h,i]]] for l in range(g['L']) for h in range(g['H']) if bw[l,h].any()];print('texts x draws',len(sp),'heads x widths better rotated, by width',dict(zip(S.SW,bw.mean((0,1)).round(2))),'sum a token: old',s.sum((0,1)).round(4),'stored',sp[:,:,0].sum((0,1)).round(4),'rotated',sp[:,:,1].sum((0,1)).round(4),'best',mn.sum((0,1)).round(4))
Q=dict(J=S.queue(g,s,k),SP=S.queue(g,sp[:,:,0],k),SB=S.queue(g,mn,k),SR=S.queue(g,sp[:,:,1],k),FQ=S.queue(g,fq,k));QG=S.queue(g,c,0*k);Q2=S.queue(g,sp[:,:,0],0*k);out={}
if __name__=='__main__':
    for tag,src,CAP in(('50','rr322_nemo4b_%d',.5),('60','rr322c60_nemo4b_%d',.6),('8k','rr322t8_nemo4b_%d',.5)):
        for i in range(8):
            z=json.load(open(D+'E-0191/specs/'+src%i+'.json'));x=z['rows'][0];P=len(x['prompt_ids']);T=z['T'];assert len(x['gen'])==T;cap=CAP*S.full(g,P+T);p={a:S.plan(g,q,P,T,cap) for a,q in Q.items()};p['G2']=S.follow(g,QG,p['J']);p['S2']=S.follow(g,Q2,p['J']);assert max(S.check(g,q,P,T,cap) for q in p.values())<=0 and all(q['reach']==T for q in p.values())
            ar=[dict(name='exact')]+[dict(name=a,**{v:p[a][v] for v in('state','kv','ev')},**({'basis':basis} if a=='SB' else {'basis':1} if a=='SR' else {})) for a in('J','G2','SP','S2','SB','SR','FQ')];json.dump(dict(model=z['model'],T=T,arms=ar,rows=[x]),open(D+f'E-0191/specs/rr322p{tag}_{i}.json','x'));out[f'{tag}_{i}']={a:p[a]['end'] for a in p}
            if i in(0,4): print(tag,x['rid'],{a:p[a]['end'] for a in('J','SP','SB','SR')})
    json.dump(out,open('../plan322p.json','x'))
