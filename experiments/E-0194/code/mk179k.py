"""mk179k.py (step 179, host or container): specs and readings for the packed KV store (run179k.sh)
  forced A       s179A's 16 smoke texts with the tokens the BF16 engine wrote (b/s179A.jsonl) as given text -> spec s179kA: every step of both engines reads the same tokens. Rows 0 and 1 are one text and get the same tokens: their distance is what a slot alone does
  agree A        step records (log-prob of the token, of </think>, of the end token, entropy) of the packed run against the BF16 run, token by token -> PASS when the median distance of the token's log-prob is at most twice the distance between slots 0 and 1 of the packed run itself, or .02 nats
                 .02 and 'twice' were set before any packed run was seen; no claim rests on them
  slots SPEC ..  card memory by number of slots. Pages: mk179.walk (the formula, not the store's own count), the N hungriest rows. The rest from the measured peaks of the BF16 engine without its arenas, 8 and 50 slots: ours 10.36 GiB + .083 a slot, PM-KVQ 10.33 + .075 (s179j / p, q179a60R0 / P0); the other two arms are given ours', not measured. Limit 41 of 44.5 GiB
  speed LOG ..   tokens/s a minute, and at steps 500, 1000 .. from the '[br185]' lines"""
import json,os,re,sys,numpy as np
A='/SSD/actquant_rloop/';SP=A+'E-0191/specs/';B=A+'E-0194/b/';rd=lambda f:[json.loads(l) for l in open(f)]
def forced(a):
    D=json.load(open(SP+f's179{a}.json'));G=rd(B+f's179{a}.jsonl');assert [x['rid'] for x in D['rows']]==[g['rid'] for g in G];g=[x['gen'] for x in G];g[1]=g[0]
    for x,t in zip(D['rows'],g): x.update(hist=t,t_b=len(t),n_end=len(t))
    if a=='p' or a in 'jsuf': D['rows'][1].update(meta=dict(D['rows'][0]['meta']))
    s=json.dumps(D);f=SP+f's179k{a}.json'
    if os.path.exists(f) and open(f).read()!=s: sys.exit(f+' is on file with other content: not replaced')
    open(f,'w').write(s);print(f'[mk179k] s179k{a}: {len(g)} rows, given tokens {[len(t) for t in g]}')
def agree(a):
    P,G=rd(B+f's179k{a}.jsonl'),rd(B+f's179{a}.jsonl');d=[];ok=True
    for i,(p,g) in enumerate(zip(P,G)):
        if i==1: continue
        assert p['gen']==g['gen'],('not the same text',i,len(p['gen']),len(g['gen']));d.append(np.abs(np.array(p['st'])-np.array(g['st'])))
    s=np.abs(np.array(P[0]['st'])-np.array(P[1]['st']));D=np.concatenate(d);q=lambda x,k:[float(v) for v in np.quantile(x[:,k],(.5,.9,.99,1)).round(4)];m,n=np.median(D[:,0]),np.median(s[:,0]);ok=m<=max(2*n,.02);late=np.concatenate([x[-200:] for x in d])
    for k,w in((0,'log-prob of the token'),(1,'of </think>'),(3,'entropy')): print(f'[mk179k] s179k{a}: {w}, distance packed - BF16 engine over {len(D)} forced tokens: median, 90 %, 99 %, largest {q(D,k)}; last 200 tokens of each row {q(late,k)}; two slots of the packed run, one text {q(s,k)}')
    b=np.concatenate([np.array(p['st'])[:,0]-np.array(g['st'])[:,0] for i,(p,g) in enumerate(zip(P,G)) if i!=1]);print(f'[mk179k] s179k{a}: mean signed distance {b.mean():+.5f} nats a token (standard error {b.std()/len(b)**.5:.5f})','PASS' if ok else 'FAIL');sys.exit(not ok)
def speed(*F):
    for f in F:
        o=[(int(a),int(b),float(c)) for a,b,c in re.findall(r'\[br185\] \d+s steps (\d+) live (\d+) [\d.]+ steps/s, last minute ([\d.]+)',open(f).read())];print(f'[mk179k] {os.path.basename(f)}: step, live rows, tokens/s of the last minute:',', '.join(f'{a} {b} {b*c:.0f}' for a,b,c in o))
def slots(*F):
    import mk179 as K
    for f in F:
        D=json.load(open(SP+f+'.json'));d=D['driver'];b=[]
        for x in D['rows']:
            m,p=x['meta'],len(x['prompt_ids'])
            if d=='joint179w': b.append(m['M']-6998368-K.WIN);continue      # upper bound: cap - smallest state - window
            W=K.walk(x,p+x['n_end']);b.append(max((n//128)*((sum(8*w*k for w,k in zip((4,3,2),(c.count(4),c.count(3),c.count(2)))) if m['j']=='PMK' else sum(w*k for w,k in zip((4,3,2),c))) if c else 64*m.get('kvw',2))*4096+(n//128)*65536 for n,(_,c) in W.items()))
        b=sorted(b,reverse=True);a,c=(10.33,.075) if d=='joint179p' else (10.36,.083);g=lambda N:a+c*N+sum(b[:N])/2**30;ok=[N for N in range(1,len(b)+1) if g(N)<=41];print(f'[mk179k] {f} ({d}): KV pages of the largest row {b[0]/2**20:.1f} MiB; GiB at 50, 100, 150, 200 slots {[round(g(min(N,len(b))),1) for N in(50,100,150,200)]}; at most {ok[-1]} of {len(b)} rows under 41 GiB',flush=True)
if __name__=='__main__': globals()[sys.argv[1]](*sys.argv[2:])
