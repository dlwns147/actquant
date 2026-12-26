"""probe137.py: step 137 (a), the gate. Who carries an old fact to the answer, the KV cache or the recurrent state? Exact FP32 state, no codec.
Texts of step 136 that ask the VALID slot (128); its word is exchanged for another word (1, 2). Memory is taken at the cut, just before 'Now I need House ...'; the question is then read from mixed memories.
Memory = KV of the 8 attention layers (keys already rotated) | state S of the 24 recurrent layers + their conv carry (last 3 inputs of the 4-wide convolution), carry on the STATE side, also swapped apart.
Rows per text: base, then per word: K (KV from the twin), R (state + carry), B (all), S (state without carry), C (carry only).
modes: check (CPU, tiny random model + made-up data for read) | run OUT.npz [N scenes per gap] (one GPU) | read NPZ (numpy)"""
import sys,os,json,time,numpy as np
import probe136 as Q
ARM=['base']+[a+w for w in '12' for a in 'KRBSC'];NA=len(ARM);SRC=[(0,0,0)]+[t for w in(1,2) for t in((w,0,0),(0,w,w),(w,w,w),(0,w,0),(0,0,w))]  # row of the text's prefixes (base, twin 1, twin 2) that gives KV, S, carry
MO={}
def fw(self,j,x):
    """grad194.fw with a start state and carry, and with the memory after token P kept"""
    import torch,grad194 as G;F=G.F
    B,T,_=x.shape;c=self.conv1d.kernel_size[0]-1;m=self.in_proj_qkv(x).transpose(1,2);z=self.in_proj_z(x);be=self.in_proj_b(x).float().sigmoid();g=(-self.A_log.float().exp()*F.softplus(self.in_proj_a(x).float()+self.dt_bias)).exp();mem,ix=MO.get('mem'),MO.get('ix')
    ca=mem['C'][j][ix[2]] if mem else m.new_zeros(B,m.shape[1],c);P=MO.get('P');keep=MO.get('keep')
    if keep is not None: keep['C'][j]=m[...,P-c:P].clone()
    m=F.silu(F.conv1d(torch.cat([ca,m],2),self.conv1d.weight,None,groups=self.conv_dim)).transpose(1,2);q,k,v=torch.split(m,[self.key_dim,self.key_dim,self.value_dim],-1);rp=self.num_v_heads//self.num_k_heads
    n2=lambda y:G.MQ.l2norm(y.reshape(B,T,-1,self.head_k_dim).float(),dim=-1,eps=1e-6).repeat_interleave(rp,2);f=lambda y:y.transpose(0,1).reshape(T,B*32,*y.shape[3:]).contiguous();q,k,v,g,be=f(n2(q)/self.head_k_dim**.5),f(n2(k)),f(v.reshape(B,T,32,-1).float()),f(g),f(be)
    S=mem['S'][j][ix[1]].flatten(0,1).clone() if mem else q.new_zeros(B*32,q.shape[-1],v.shape[-1]);o=torch.empty_like(v)
    for t in range(T):
        kt,gt=k[t],g[t][:,None];kS=(kt[:,None]@S)[:,0];S.mul_(gt[...,None]).baddbmm_(kt[...,None],(be[t][:,None]*(v[t]-gt*kS))[:,None]);o[t]=(q[t][:,None]@S)[:,0]
        if keep is not None and t==P-1: keep['S'][j]=S.reshape(B,32,*S.shape[1:]).clone()
    o=o.reshape(T,B,32,-1).transpose(0,1);return self.out_proj(self.norm(o.reshape(-1,self.head_v_dim),z.reshape(-1,self.head_v_dim)).reshape(B,T,-1))
def att(mod,q,k,v,mask,dropout=0.,scaling=None,**kw):
    import torch,grad194 as G
    l,sc,r=mod.layer_idx,scaling or q.shape[-1]**-.5,q.shape[1]//k.shape[1];keep,mem=MO.get('keep'),MO.get('mem')
    if keep is not None: keep['K'][l],keep['V'][l]=(y[:,:,:MO['P']].clone() for y in(k,v))
    if mem is None: return G.Att.apply(q,k,v,sc).transpose(1,2).contiguous(),None
    k,v=(torch.cat([mem[n][l][MO['ix'][0]],y],2) for n,y in(('K',k),('V',v)));return G.satt(q,k.repeat_interleave(r,1),v.repeat_interleave(r,1),k.shape[2]-q.shape[2],sc).transpose(1,2).contiguous(),None  # row i sees the memory and suffix tokens 0..i
def go(m,ids,P=None,mem=None,ix=None,start=0,pos=None):
    """log-probabilities after the last token (rows of equal length). P: also return the memory after token P. mem, ix: start from it, at place `start`"""
    import torch,grad194 as G
    MO.clear();keep=dict(S={},C={},K={},V={}) if P else None;MO.update(P=P,keep=keep,mem=mem,ix=ix);I=torch.tensor(ids,device=G.dev);p=torch.arange(I.shape[1],device=G.dev)+(start if pos is None else pos)
    with torch.no_grad(): h=m.model(inputs_embeds=m.model.embed_tokens(I),position_ids=p[None].expand(len(I),-1),use_cache=False).last_hidden_state[:,-1];y=torch.log_softmax(m.lm_head(h).float(),-1)
    MO.clear();return (y,keep) if P else y
def run(out,n,test=False):
    import torch,grad194 as G;from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(Q.A+'models/q35_4b_w4awqclipstd_bf16');enc=lambda s:T(s,add_special_tokens=False).input_ids;X=[t for t in json.load(open(Q.TX)) if t['rep']!=t['ask']];assert len(X)==128;gs=sorted({t['gap'] for t in X});X=[t for g in gs for t in [t for t in X if t['gap']==g][:2*n]]
    for t in X:
        i=t['text'].rindex('\nNow I need House')+1;a=enc(t['text'][:i]);t['P']=len(a);assert t['ids'][:t['P']]==a and T.decode(t['ids'][t['P']:]).startswith('Now I need House') and t['pos'][t['ask']]<t['P']
        ls=[x.split(' = ')[1][:-1] for x in t['text'].split('Let me write the list.\n')[1].split('\n')[:6]];w=[enc(' '+x)[0] for x in ls];ab=[t['ids'][t['pos'][s]] for s in 'AB'];oth=[x for x in w if x not in ab];assert len(oth)==4 and t['old']==t['cur'] and t['cur'] in ab;t['w']=[t['cur'],*t['alt'][t['ask']],*oth]
    grp={}
    for t in X: grp.setdefault((len(t['ids']),t['P']),[]).append(t)
    bat=[v[i:i+8] for k in sorted(grp) for v in [grp[k]] for i in range(0,len(v),8)];G.fw=fw;G.att=att;m=G.load();O=[];t1=time.time();wd=lambda y,tt,r:np.stack([y[i*r:(i+1)*r][:,t['w']].cpu().numpy() for i,t in enumerate(tt)]);am=lambda y,r:y.argmax(-1).reshape(-1,r).cpu().numpy();big=lambda a,b:float((a-b).abs()[b>-12].max());print('texts',len(X),'batches',len(bat),'suffix tokens',sorted({len(t['ids'])-t['P'] for t in X}))
    for i,b in enumerate(bat):
        t0=time.time();ids=[Q.twin(t,r) for t in b for r in('base',t['ask']+'1',t['ask']+'2')];P=b[0]['P'];full,mem=go(m,ids,P=P)
        assert all(ids[3*r+k][P:]==b[r]['ids'][P:] for r in range(len(b)) for k in range(3));ix=torch.tensor([[3*r+s[c] for r in range(len(b)) for s in SRC] for c in range(3)],device=G.dev);su=[t['ids'][P:] for t in b for _ in SRC];y=go(m,su,mem=mem,ix=ix,start=P)
        eq=torch.tensor([r*NA+k for r in range(len(b)) for k in(0,3,8)],device=G.dev);assert ARM[3]=='B1' and ARM[8]=='B2';d=big(y[eq],full)
        if i==0:
            _,m2=go(m,[x[:P] for x in ids],P=P);e=max(float((mem[n][l]-m2[n][l]).abs().max()/mem[n][l].abs().max()) for n in mem for l in mem[n]);L=[l.linear_attn for l in m.model.layers if hasattr(getattr(l,'linear_attn',None),'_o')];assert len(L)==24 and len(mem['K'])==8;F=[l.forward for l in L]
            for l in L: l.forward=l._o
            s=go(m,ids[:1])
            for l,f in zip(L,F): l.forward=f
            s=big(full[:1],s);print(f'check: prefix run alone against memory taken at the cut {e:.1e} (relative) | against the unchanged model {s:.1e}',flush=True);assert e<2e-3 and s<.05
            if test: print('wrong places in the question (start 0) would show as',f'{big(go(m,su,mem=mem,ix=ix,pos=0)[eq],full):.1e}, no memory as {big(go(m,su)[eq],full):.1e}; each swap moves the log-probabilities by',{a:f'{float((y[k::NA]-y[0::NA]).abs().max()):.1e}' for k,a in enumerate(ARM) if a[-1]=='1'})
        rn=lambda n:[float(np.median([((mem[n][l][1::3]-mem[n][l][0::3]).norm()/mem[n][l][0::3].norm()).item() for l in mem[n]]))]
        O.append(dict(lp=wd(y,b,NA),am=am(y,NA),flp=wd(full,b,3),fam=am(full,3),d=np.full(len(b),d),sz=np.repeat([rn('K')+rn('S')+rn('C')],len(b),0)));q=O[-1]
        print(f'batch {i+1}/{len(bat)} texts {len(b)} tokens {len(ids[0])} cut {P} {time.time()-t0:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB | mixed run against uninterrupted {d:.1e} | right {np.mean(q["am"][:,0]==[t["cur"] for t in b]):.2f}',flush=True);assert d<2e-3,'both-from-twin / base differ from the uninterrupted forward'
    Y=sum(bat,[]);np.savez_compressed(out,**{k:np.concatenate([o[k] for o in O]) for k in O[0]},w=np.array([t['w'] for t in Y]),**{k:np.array([t[k] for t in Y]) for k in('scene','gap','rep','ask','cur')});print(f'ok {out} texts {len(Y)} {time.time()-t1:.0f} s')
def read(z,quiet=False):
    say=(lambda *a:None) if quiet else print;lp=z['lp'].astype(float);n=len(lp);w=z['w'];am=z['am'];sc=z['scene'];ix=lambda a,k:ARM.index(a+str(k+1));hit=am[:,0]==w[:,0];rg=np.random.default_rng(0);V={}
    say(f'texts {n}, scenes {len(set(sc.tolist()))} | mixed run against uninterrupted, largest {z["d"].max():.1e}');c1=z['d'].max()<2e-3
    # loss of margin [arm][text, word]: main = log p(own word) - log p(the word it was exchanged for); plan = against the mean of the 4 other, still valid words of the list
    mg=lambda i,k,pl:lp[:,i,0]-(lp[:,i,3:].mean(1) if pl else lp[:,i,1+k]);D=[{a:np.stack([mg(0,k,p)-mg(ix(a,k),k,p) for k in(0,1)],1) for a in 'KRBSC'} for p in(0,1)];I=lambda d:d['B']-d['K']-d['R'];ok=c1
    for g in np.unique(z['gap']):
        t=z['gap']==g;u=np.unique(sc[t]);J=rg.integers(0,len(u),(10000,len(u)));sm=lambda x,s=None:np.array([x[(sc==i)&t&(True if s is None else s)].sum() for i in u]);ci=lambda x:np.percentile(x,[2.5,97.5]);say(f'== gap {g}: {t.sum()} texts, {len(u)} scenes | right without exchange {hit[t].mean():.3f} | relative change of the memory, KV / state / carry (median layer) {np.median(z["sz"][t],0).round(4).tolist()}')
        def share(num,den,s=None):
            a,b=sm(num,s),sm(den,s);r=a[J].sum(1)/b[J].sum(1);return a.sum()/b.sum(),*ci(r)
        d=D[0];say('  loss of margin, nats a text:',*(f'{nm} {d[a][t].mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}] |' for a,nm in(('K','KV only'),('R','state only'),('B','both')) for q in [ci(sm(d[a])[J].sum(1)/(2*sm(np.ones(n))[J].sum(1)))]))
        fl={a:np.mean([am[t,ix(a,k)]==w[t,1+k] for k in(0,1)]) for a in 'KRBSC'};st={a:np.mean([am[t,ix(a,k)]==w[t,0] for k in(0,1)]) for a in 'KRB'};say('  answer becomes the exchanged word: '+', '.join(f'{x} {fl[a]:.3f}' for a,x in zip('KRBSC',('KV','state','both','state without carry','carry')))+' | stays the old word: '+', '.join(f'{x} {st[a]:.3f}' for a,x in zip('KRB',('KV','state','both'))))
        V[int(g)]=share(d['R'],d['B']);bad=not(fl['B']>.5 and d['B'][t].mean()>0);ok=ok and not bad;say('  check: both-exchange flips most answers','FAIL' if bad else 'PASS')
        f=lambda q:f'{100*q[0]:+.2f} % [{100*q[1]:+.2f}, {100*q[2]:+.2f}]';say('  FROZEN share of the change by both: state only',f(V[int(g)]),'| KV only',f(share(d['K'],d['B'])),'| interaction (both - KV - state)',f(share(I(d),d['B'])));say('  told: state without carry',f(share(d['S'],d['B'])),'| carry only',f(share(d['C'],d['B'])),'| state only, word 1',f(share(d['R'][:,0],d['B'][:,0])),'word 2',f(share(d['R'][:,1],d['B'][:,1])),'| texts answered right only',f(share(d['R'],d['B'],hit)))
        e=D[1];say('  told, margin against the other valid words of the list: loss by both %+.3f, state only'%e['B'][t].mean(),f(share(e['R'],e['B'])),'| KV only',f(share(e['K'],e['B'])))
    v='NIL' if all(q[2]<.05 for q in V.values()) else 'GO ON, build (b)';say('FROZEN GATE (upper end of the state share under 5 % at both gaps):',v if ok else f'NO READING, a check failed (the rule alone would say {v})');return v,bool(ok)
def check():
    import torch,grad194 as G;from transformers import AutoConfig,AutoModelForCausalLM as M
    c=AutoConfig.from_pretrained(Q.A+'models/q35_4b_w4awqclipstd_bf16');c=getattr(c,'text_config',c);c.hidden_size=c.intermediate_size=64;c.head_dim=16;c.num_attention_heads=4;c.num_key_value_heads=2;c.linear_key_head_dim=c.linear_value_head_dim=16;torch.manual_seed(0);m0=M.from_config(c,dtype=torch.float32)
    class F: from_pretrained=staticmethod(lambda *a,**k:m0)
    G.AutoModelForCausalLM=F;G.dev='cpu';o='/tmp/tiny137.npz';run(o,2,True);z=dict(np.load(o));assert z['lp'].shape==(8,NA,7);r=read(z,True);print('tiny model through read:',r,'(random weights: no meaning)')
    def fake(st,ks,flip=1.,sd=0):
        rg=np.random.default_rng(sd);n=128;s=np.repeat(np.arange(64),2);lp=np.full((n,NA,7),-9.)+rg.normal(0,.05,(n,NA,7));lp[:,:,0]=-.1;E=rg.normal(12,3,n);am=np.full((n,NA),1)
        for i,a in enumerate(ARM[1:],1): k=int(a[1]);x=dict(K=ks,R=st,B=1.,S=st,C=0.)[a[0]]*E;lp[:,i,0]-=x/2;lp[:,i,k]+=x/2;am[:,i]=np.where((x>8.9)&(rg.random(n)<flip),1+k,1)
        return dict(lp=lp,am=am,w=np.tile(np.arange(1,8),(n,1)),scene=s,gap=np.where(s<32,300,1500),d=np.full(n,1e-5),sz=np.zeros((n,3)))
    for nm,a,w in(('state carries 1 %',(.01,.97),('NIL',True)),('state carries 20 %',(.2,.6),('GO ON, build (b)',True)),('no flips',(.01,.97,.2),('NIL',False))): r=read(fake(*a),nm!='state carries 1 %');print(nm,r,'PASS' if r==w else 'FAIL');assert r==w
    print('check ok')
if __name__=='__main__':
    m=sys.argv[1]
    if m=='run': run(sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 10**6)
    elif m=='read': read(dict(np.load(sys.argv[2])))
    elif m=='check': check()
    else: sys.exit('mode?')
