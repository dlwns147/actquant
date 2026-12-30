"""sol322.py (host): step 322 c, one queue on a hybrid of another family from the prices of hy322.py
geo(DIR)           sizes from config.json
rates(NAME)        price file -> damage a token (KL forecast): state [layer, head, width], KV [att layer, role, head, width] a token and stored block of 128; mean over texts and draws
                   state: half of <L, R>^2 summed over folds / tokens (folds taken as independent); KV: half of (sum over the segments read)^2 summed over blocks / sum of blocks read
queue(..)          every unit starts at 8 (state) / 4 (KV); next = the step (also over several widths) with the least added damage a freed byte; state bytes fixed, KV bytes and KV damage both grow with the tokens, so the order is one list for every cap and length
events(..)         when memory at n tokens passes the cap, steps are taken from the list until it fits; no step left = END
BYTES  state head: codes + fp16 scale a row (2 bit: a group) and a column + its FP8 queue: 8 x (V + 4 scale + 4 decay) + 8 x (N + 4) shared by a group of heads. KV unit: codes + 4 B of min / max a group of 128 (K: a channel; V: a token). Exact window: 128 tokens of K and V in 16 bit"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';H='/data-store1/leesangjun/SSD/huggingface/';SW=(8,6,4,3,2);KW=(4,3,2)
def geo(d):
    c=json.load(open(H+d+'/config.json'));t=c['model_type']
    if t=='nemotron_h': g=dict(L=c['hybrid_override_pattern'].count('M'),H=c['mamba_num_heads'],N=c['ssm_state_size'],V=c['mamba_head_dim'],Gr=c['n_groups'],A=c['hybrid_override_pattern'].count('*'),Hk=c['num_key_value_heads'],D=c['head_dim'])
    elif t=='falcon_h1': g=dict(L=c['num_hidden_layers'],H=c['mamba_n_heads'],N=c['mamba_d_state'],V=c['mamba_d_head'],Gr=c['mamba_n_groups'],A=c['num_hidden_layers'],Hk=c['num_key_value_heads'],D=c.get('head_dim') or c['hidden_size']//c['num_attention_heads'])
    elif t=='granitemoehybrid': A=c['layer_types'].count('attention');g=dict(L=len(c['layer_types'])-A,H=c['mamba_n_heads'],N=c['mamba_d_state'],V=c['mamba_d_head'],Gr=c['mamba_n_groups'],A=A,Hk=c['num_key_value_heads'],D=c['hidden_size']//c['num_attention_heads'])
    N,V,Dk=g['N'],g['V'],g['D'];r=round(V/32);g['sb']={b:N*V*b//8+(N*(r if b==2 else 1)+V)*2+8*(V+8)+8*(N+4)*g['Gr']/g['H'] for b in SW};g['kb']={w:(128*Dk*w//8+Dk*4,128*Dk*w//8+128*4) for w in KW};g['win']=128*Dk*2*2*g['Hk']*g['A'];return g
def full(g,n): return g['L']*g['H']*g['sb'][8]+g['win']+n//128*g['A']*g['Hk']*sum(g['kb'][4])
def rates(*names,texts=None):
    s=[];k=[]
    for n in names:
        z=np.load(D+f'E-0194/b/{n}.jsonl.price.npz')
        for q in z.files:
            if q[:3]!='st_' or texts is not None and int(q.split('_')[1]) not in texts: continue
            x=z[q].astype(float);y=z['kv_'+q[3:]].astype(float);P=int(z['P_'+q.split('_')[1]]);T=x.shape[-1]*9;s.append(.5*(x**2).sum(-1)/T);nb=sum((P+128*i+64)//128*128 for i in range(y.shape[4]))/128*1.;k.append(.5*(y.sum(4)**2).sum(-1)/nb/128)
    return np.array(s),np.array(k)
def queue(g,s,k,fk=1.):
    """s [L, H, 5], k [A, 2, Hk, 3] -> [(ratio, 's' | 'k', unit, width)] in order"""
    o=[]
    def hull(d,b,W,t):                     # d, b by falling width
        i=0;q=0.
        while i<len(W)-1:
            r,j=min(((max(d[j]-d[i],0)/(b[i]-b[j]),-j) for j in range(i+1,len(W))));j=-j;q=max(q,r);o.append((q,*t,W[j]));i=j
    sb=[g['sb'][b] for b in SW]
    for l in range(g['L']):
        for h in range(g['H']): hull(s[l,h],sb,SW,('s',(l,h)))
    for a in range(g['A']):
        for r in(0,1):
            for h in range(g['Hk']): hull(k[a,r,h]*fk,[g['kb'][w][r] for w in KW],KW,('k',(a,r,h)))
    return sorted(o,key=lambda x:x[0])
def events(g,O,P,T,cap,state0=None,kvonly=False,layers=False):
    """-> state widths at the start, KV widths at the start, events [[t, 's' | 'k', .., width]], tokens reached (T = whole)"""
    sw=np.full((g['L'],g['H']),8) if state0 is None else state0.copy();kw=np.full((g['A'],2,g['Hk']),4);O=[o for o in O if not(state0 is not None and o[1]=='s')];i=0;ev=[];S0=None;f=np.vectorize(g['sb'].get);sbt=f(sw).sum()
    kb=lambda:sum(g['kb'][w][r]*(kw[:,r]==w).sum() for r in(0,1) for w in KW)
    for t in range(T+1):
        n=(P+t)//128
        if t and (P+t)%128: continue
        while True:
            if layers:                   # PM-KVQ: every attention layer has its share of what the state leaves; the widest width that fits it
                sh=(cap-g['win']-sbt)/g['A'];w=next((w for w in KW if n*g['Hk']*sum(g['kb'][w])<=sh),None)
                if w is None: return S0,ev,t
                if w!=kw[0,0,0]: ev+=[[t,'k',a,r,h,int(w)] for a in range(g['A']) for r in(0,1) for h in range(g['Hk'])];kw[:]=w
                break
            if sbt+g['win']+n*kb()<=cap: break
            if i==len(O): return S0,ev,t
            _,c,u,w=O[i];i+=1
            if c=='s': sbt+=g['sb'][w]-g['sb'][sw[u]];sw[u]=w;ev.append([t,'s',*u,w])
            else: kw[u]=w;ev.append([t,'k',*u,w])
        if t==0: S0=1
    return S0,ev,T
if __name__=='__main__':
    for d in('nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16','tiiuae/Falcon-H1-Tiny-R-0.6B','tiiuae/Falcon-H1-1.5B-Deep-Instruct','ibm-granite/granite-4.0-h-1b-base'):
        g=geo(d);n=1000+5120;F=full(g,n);s8,s2=(g['L']*g['H']*g['sb'][b] for b in(8,2));k=lambda w:g['A']*g['Hk']*sum(g['kb'][w]);print(d.split('/')[1],{q:g[q] for q in('L','H','N','V','Gr','A','Hk','D')},'MB at 1,000 + 5,120: full %.1f, state 8 / 2 bit %.1f / %.1f, window %.1f, KV 4 / 2 bit %.1f / %.1f'%tuple(x/1e6 for x in(F,s8,s2,g['win'],n//128*k(4),n//128*k(2))),'| tokens at cap .50: 8-bit state + KV 2: %d, all lowest: %d'%(max(0,(.5*F-g['win']-s8)/k(2)*128),(.5*F-g['win']-s2)/k(2)*128))
