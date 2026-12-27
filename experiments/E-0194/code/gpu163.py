"""gpu163.py (step 163): GPU unit test of the packed KV store, one card, below 15 min -> last line 'gpu163 PASS' or 'gpu163 FAIL'. Started by run163.sh unit
 1 codec    as cpu163.py codec, on the card: 4 and 3 bit = the BF16 store bit for bit; the signed code at most 4e-3 relative (the card's matrix product may round the last digit otherwise; expected 0)
 2 values   attention of 6 rows with mixed widths, layers 3 and 31, against fp64 on the same codes (2e-5) and against the present BF16 path: 2e-5 where a row has 4 / 3 bit blocks only, at most twice the effect of the last BF16 digit where it has signed blocks (limits: cpu163.verdict)
 3 speed    ms a layer call and peak working memory, packed (rounded, folded) and BF16 path, 50 and 150 rows x 8K, 25 rows x 24K tokens, a third of the blocks at each width. Random codes. Condition: packed not slower than BF16 path x 1.25
 4 lowering ms of one 4 > 3 and one 3 > 2 bit lowering (all 8 layers, K and V), both stores (told, no condition)"""
import os,sys,time,types,numpy as np,torch
torch.set_grad_enabled(False)
import cpu163 as T
dev='cuda';ok=True;t0=time.time();g2=2**30
def line(n,v):
    global ok
    ok&=bool(v);print(f'== {n} {"PASS" if v else "FAIL"} ({time.time()-t0:.0f} s)',flush=True)
def fold(o,S): return all(x[2]<2*x[4]+4e-3 and x[3]<8e-3 and (x[6]>.05 or not S[x[1]]) for x in o)
def tm(f,n=30):
    f();f();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();b=torch.cuda.memory_allocated();s,e=(torch.cuda.Event(enable_timing=True) for _ in 'ab');s.record();[f() for _ in range(n)];e.record();torch.cuda.synchronize();return s.elapsed_time(e)/n,(torch.cuda.max_memory_allocated()-b)/2**20
def clear(*G):
    for g in G: g['J'].ov={};g['J'].sh={}
    torch.cuda.empty_cache()
def values(g0,g1):
    rs=np.random.RandomState(2);S=[[],[4],[3,3],[2],[4,3,2],[int(x) for x in rs.choice([4,3,2],50)]];r=True
    for rnd in '10':
        os.environ['PKV163_ROUND']=rnd;Ly,d,l,gn=T.filled(g0,g1,6,56,dev,S,(260,70,40));o=T.compare(g0,g1,Ly,d,l,gn,dev);v=T.verdict(o,S,f'round {rnd}');r&=v if rnd=='1' else fold(o,S)
    os.environ['PKV163_ROUND']='1';return r
def fill(g1,N,NB,nb,gn):
    """a store of N rows with nb blocks, widths 4, 3, 2 in turn, pages of a row lying apart as in a run; random codes, plain scales"""
    w=[[(4,3,2)[(b+r)%3] for b in range(nb)] for r in range(N)];c=(sum(map(sum,w)),N*nb,sum(x.count(2) for x in w));T.setup(g1,N,NB,dev,c);st=g1['J'].ov;rng=np.random.RandomState(5)
    for b in range(nb):
        for r in rng.permutation(N):
            v=w[r][b];e=st.h[r,b];e[1:1+v]=st._take(0,v);e[5]=st._take(1,1)[0];e[6]=st._take(2,1)[0] if v==2 else 0;e[0]=v
    st.tab.copy_(torch.from_numpy(st.h));wd=torch.zeros(c[1],dtype=torch.long);wd[torch.from_numpy(st.h[:,:nb,5].reshape(-1)).long()]=torch.from_numpy(st.h[:,:nb,0].reshape(-1)).long();z=(wd==2).nonzero()[:,0].to(dev);hf,bf=(lambda x,k,t=t:torch.full((k,),x,dtype=t,device=dev).view(torch.int16) for t in(torch.float16,torch.bfloat16))
    for ro in 'KV':
        st.C[ro].random_(-2**31,2**31-1,generator=gn);st.sg[ro].random_(-2**31,2**31-1,generator=gn);st.S[ro][0]=torch.cat([bf(2.,1024),bf(-2.,1024)]);st.S[ro][0,z]=torch.cat([hf(1.,1024),hf(-1.5,1024)] if ro=='K' else [hf(1.,512),hf(-1.5,512),hf(1.,1024)])
    st.X[:]=hf(1.,512);return st
def speed(g0,g1,cases=((50,8192),(150,8192),(25,24576))):
    T.ATT[:]=[3];r_=True      # one layer is enough for a call
    for N,NT in cases:
        clear(g0,g1);NB=NT//128;nb=NB-1;gn=torch.Generator(device=dev).manual_seed(3);f=lambda *s:torch.randn(*s,generator=gn,device=dev);st=fill(g1,N,NB,nb,gn);p0=torch.cuda.memory_allocated();T.setup(g0,N,NB,dev)
        for y in g0['J'].ov[3]:
            for r in range(N): y[r].view(torch.bfloat16).normal_(generator=gn)
        p1=torch.cuda.memory_allocated();n=4*256*1024*3//8+32768;Lx=types.SimpleNamespace(li=3,nkv=4,D=256,Tcap=1024,wk=f(N,4,256,256).to(torch.bfloat16),wv=f(N,4,256,256).to(torch.bfloat16),ak=torch.zeros(N,n,dtype=torch.uint8,device=dev),av=torch.zeros(N,n,dtype=torch.uint8,device=dev));done=torch.full((N,),nb*128,device=dev);lens=done+190;q=f(N,16,256);meta=torch.tensor([[3,3,1024]]*N,dtype=torch.int32,device=dev);r={}
        for g in(g0,g1): g['J'].a2[:]=done
        for name,g,rd in(('BF16 path',g0,'1'),('packed',g1,'1'),('packed folded',g1,'0')): os.environ['PKV163_ROUND']=rd;r[name]=tm(lambda:g['attend'](q,Lx,meta,done,lens,.0156,NT//1024))
        k=r['packed'][0]/r['BF16 path'][0];r_&=k<1.25;print(f'[speed] {N} rows x {NT} tokens: '+' | '.join(f'{n} {a:.2f} ms a layer, {b:.0f} MiB working' for n,(a,b) in r.items())+f' | packed / BF16 {k:.2f}; stored a layer: packed {st.real()/2**20:.0f}, BF16 {(p1-p0)/2**20:.0f} MiB (8 layers: {st.real()*8/g2:.2f} against {(p1-p0)*8/g2:.2f} GiB)',flush=True);del st,Lx
    os.environ['PKV163_ROUND']='1';T.ATT[:]=list(range(3,32,4));clear(g0,g1);return r_
def lowering(g0,g1):
    for n,g,cap in(('BF16 store',g0,None),('packed',g1,(200,40,20))):
        e=T.setup(g,1,16,dev,cap);gn=torch.Generator(device=dev).manual_seed(4);g['J'].led={0:T.Row0([4]*12)};[g['hput'](0,i,ro,0,T.data(gn,1536,dev),4,False) for ro in 'KV' for i in T.ATT];o=[]
        for w in(3,2): g['hdown'](e,0,0,w,False);torch.cuda.synchronize();t=time.time();[g['hdown'](e,0,b,w,False) for b in range(1,11)];torch.cuda.synchronize();o.append((time.time()-t)*100)
        print(f'[lowering] {n}: a block 4 > 3 bit {o[0]:.1f} ms, 3 > signed 2 bit {o[1]:.1f} ms',flush=True)
if __name__=='__main__':
    print(torch.cuda.get_device_name(),flush=True);v,g0,g1=T.codec(dev);line('codec',v);line('values',values(g0,g1));line('speed',speed(g0,g1));lowering(g0,g1);print(f'gpu163 {"PASS" if ok else "FAIL"} {time.time()-t0:.0f} s',flush=True);sys.exit(not ok)
