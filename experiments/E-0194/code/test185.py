"""test185.py [all] | dry SPEC.. (T184_PACK=1: text for the packed KV store) | walk SPEC.. (container, CPU): arm Z = joint185.py + refill185.py against arm R = joint179.py. test184.py's harness (read at run time, not edited): real driver text, refill loop, ledger, both state stores, all checks; stub model and layer steps, so both arms see one token history
  loop   test179.py's 12 rows of our arm (state heads and KV units going down one by one, two rows whose memory fills): Z with 3 slots = 12 slots = killed and started again; bytes and widths = mk179.py's formula; and = arm R's own run in tokens, bytes, widths, the token at which every state head and every KV unit goes down
         named: constants in the 8-bit store = U8u_cmp.npz (kap .5), in the A2 store = A2_cmp.npz (kap .5), prompt scale 1, added loss 0 in every head, row and store
  kern   the writes by the SOURCES of the kernels run program by program, layers 0, 11, 23, 3 rows, 7 writes, heads lowered in row 2 before write 5: z = Z's own step (xl_layer + state158.step158); y = one 8-bit store with U8u by cmp191's step, the path on which U8u's law was measured. All heads at 8 bit bit for bit the same; xl_layer leaves both stores bit for bit as they were; the prompt = plain rounding of the unscaled matrix
NOT covered: compiled kernels, captured graph, real prompt pass, memory, the fused write: smokes s179z, s179kz"""
import os,sys,json,subprocess,types
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);F2=os.path.join(HERE,'test184.py');_t=open(F2).read()
def _p(a,b,n=1):
    global _t
    assert _t.count(a)==n,('test184.py has changed',_t.count(a),a);_t=_t.replace(a,b)
_p("'/tmp/test184'","'/tmp/test185'");_p("import refill184 as M;d=S['driver'];","d=S['driver'];M=__import__('refill184' if d=='joint184' else 'refill185');")
_p("r='s179j')[a]","r='s179j',z='s179z',y='s179m')[a]");_p("('kern158',) if a=='r' else ()","('kern158',) if a in 'rz' else ()");_p("    if a=='r':\n        S158,V2=","    if a in 'rz':\n        S158,V2=");_p("if a=='r' and s==4","if a in 'rz' and s==4")
_p("None if a=='r' else C.Z['ph']","None if a in 'rz' else np.ones((24,32)) if a=='y' else C.Z['ph']");_p("    if a=='r': J.ph=","    if a in 'rz': J.ph=");_p("    elif a=='m': XL.acc=","    elif a in 'my': XL.acc=")
_p("['A2F'].astype(np.float32);XL.X=np.stack([X]*m)","['A2F'].astype(np.float32)*(a in 'mr');a=='y' and setu(C);XL.X=np.stack([X]*m)");_p("assert C.NAME=='U8a' and C.CO.any() and X.any()","assert C.NAME==('U8z' if a=='z' else 'U8a') and C.CO.any() and X.any()==(a in 'mr')")
_p("def step(GS,j,*b): g['xl_layer'](j,b[6],b[7]);","def step(GS,j,*b): old=[x['aux'].clone() for x in(b[7],V2.W.d[j])];g['xl_layer'](j,b[6],b[7]);NC.append(all(torch.equal(u,x['aux']) for u,x in zip(old,(b[7],V2.W.d[j]))));")
_p("ph=np.asarray(C.Z['ph']) if a!='n' else None)","ph=np.asarray(C.Z['ph']) if a!='n' else None,nc=NC)")
NC=[]
def setu(C):
    import numpy as np;Z=np.load(C.coef_path('U8u'));C.CO[:]=np.stack([Z[x] for x in('ah','bh','ch')],-1);C.KAP,C.TAU=float(Z['kap']),float(Z['tau'])
_a,_b=__name__,__file__;__name__='test184_part';__file__=F2;exec(compile(_t,F2,'exec'),globals());__name__,__file__=_a,_b
def spec(a,mf): S=spec3('j');S['mf']=mf;a=='j' or (S.update(driver='joint185',cmp='U8z'),[x['meta'].update(res='NONE') for x in S['rows']]);return S
def one(k,f,o):
    import numpy as np,torch;S=json.load(open(f));env(S);sys.argv=['refill185.py','--spec',f,'--out',o,'--no-graph'];M,g=load(S);G[0]=g;stub(g,S['driver'],S['rows'],int(os.environ['E93_MF']),o);g['W9'].S.hook=hook
    try: g['main']()
    except Kill: json.dump(DIG,open(o+'.dig0.json','w'));print('stopped as asked',flush=True);sys.exit(9)
    if os.path.exists(o+'.dig0.json'): z=json.load(open(o+'.dig0.json'));assert all(DIG.get(q,v)==v for q,v in z.items());DIG.update(z)
    if S['cmp']=='U8z':
        C,XL,W=g['C'],g['XL'],g['V2'].W;f=lambda n:(lambda z:np.stack([z[x] for x in('ah','bh','ch')],-1).astype(np.float32))(np.load(C.coef_path(n)));u,a2=f('U8u'),f('A2');n=0
        assert C.NAME=='U8z' and np.array_equal(C.CO,u) and (C.KAP,W.kap)==(.5,.5) and all(np.array_equal(np.asarray(W.co[j].cpu()),a2[j]) for j in range(24)) and (np.asarray(C.Z['ph'])==1).all() and not XL.X.any() and XL.F and all(not x.any() for x in XL.F.values());print(f'[test185] constants in use: 8 bit = U8u_cmp.npz, last widths = A2_cmp.npz, kap {C.KAP} / {W.kap}, prompt scale 1; added loss 0 in all {XL.X.shape[1]*XL.X.shape[2]} heads of {XL.X.shape[0]} slots and in {len(XL.F)} factor tables PASS',flush=True)
    json.dump(DIG,open(o+'.dig.json','w'))
def same185():
    import torch;A,B=(torch.load(f'{W}/k{x}.pt',weights_only=False) for x in 'yz');low=set(range(5,32,3));n=bad=0;raw=lambda t:t.contiguous().view(torch.uint8)
    for s in range(ST):
        for q in LY:
            x,y=A[s,q],B[s,q];assert all(torch.equal(a,b) for a,b in zip(x['inp'],y['inp']))
            for r in range(3):
                for h in range(32):
                    if r==2 and s>=4 and h in low: continue
                    c,a=h*16384,h*256;n+=1;bad+=not(torch.equal(x['codes'][r,c:c+16384],y['codes'][r,c:c+16384]) and torch.equal(raw(x['aux'][r,a:a+256]),raw(y['aux'][r,a:a+256])) and all(torch.equal(raw(x[k][r,:,h]),raw(y[k][r,:,h])) for k in('qp','qps','qv','qvs')) and torch.equal(raw(x['O'].view(3,32,128)[r,h]),raw(y['O'].view(3,32,128)[r,h])))
    pr=sum(not torch.equal(a,b) for u,v in zip(A['pr'],B['pr']) for a,b in zip(u,v));nc=B['nc'];ok=not bad and not pr and len(nc)==ST*len(LY) and all(nc);print(f"[test185] kernels: {n} head-writes at 8 bit, Z's step against one 8-bit store with U8u: {bad} differ in codes, scales, queue or read value; prompt {pr} of {3*len(LY)} differ from no scale at all; both stores untouched by the loss code in {sum(nc)} of {len(nc)} layer-writes:",'PASS' if ok else 'FAIL',flush=True);return ok
def all185():
    import numpy as np,shutil,time;H=__import__('hashlib').sha256(b''.join(open(HERE+'/'+f,'rb').read() for f in('joint185.py','refill185.py','test185.py'))).hexdigest();fail=0
    if not(os.path.exists(W+'/src') and open(W+'/src').read()==H): shutil.rmtree(W,ignore_errors=True);os.makedirs(W);open(W+'/src','w').write(H)
    V_=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');V_.pop('RF_SAVE',None);J=[];R=[]
    [json.dump(spec(a,m),open(f'{W}/{a}_{k}.json','w')) for a,k,m in(('z','a',3),('z','b',12),('j','a',3))]
    def go(k,args,done,want=0,**e): os.path.exists(done) or J.append((k,args,done,want,e))
    go('kz',['kern','z',f'{W}/kz.pt'],f'{W}/kz.pt');go('ky',['kern','y',f'{W}/ky.pt'],f'{W}/ky.pt');r=lambda k,s,o,d,*w,**e:go(k,['one','x',f'{W}/{s}.json',f'{W}/{o}.jsonl'],f'{W}/{o}.jsonl.{d}.json',*w,**e)
    r('z_a','z_a','z_a','dig');r('j_a','j_a','j_a','dig');r('z_b','z_b','z_b','dig');r('z_c0','z_a','z_c','dig0',9,CPU162_KILL='900',RF_SAVE=f'{W}/z_keep');r('z_c1','z_a','z_c','dig',RF_SAVE=f'{W}/z_keep')
    while J or R:
        for j in list(J):
            if len(R)<4 and not(j[0]=='z_c1' and not os.path.exists(f'{W}/z_c.jsonl.dig0.json')): J.remove(j);R.append((subprocess.Popen([sys.executable,'-u',os.path.join(HERE,'test185.py'),*j[1]],stdout=open(f'{W}/{j[0]}.log','w'),stderr=subprocess.STDOUT,env=dict(V_,**j[4])),j))
        for q,j in list(R):
            if q.poll() is not None:
                R.remove((q,j))
                if q.returncode!=j[3]: fail+=1;J[:]=[x for x in J if not(j[0]=='z_c0' and x[0]=='z_c1')];print('[test185] FAIL',j[0],'\n'+'\n'.join(l[:900] for l in open(f'{W}/{j[0]}.log').read().splitlines()[-14:]),flush=True)
        time.sleep(1)
    if fail: print('[test185] FAIL');sys.exit(1)
    K.check(f'{W}/z_a.json',f'{W}/z_a.jsonl')
    for k in 'bc': bad,n,nz,*_=cmp(f'{W}/z_a.json',f'{W}/z_a.jsonl',f'{W}/z_{k}.jsonl');fail+=bool(bad);print(f"[test185] Z: 3 slots = {dict(b='12 slots',c='killed and started again')[k]}, {n} states and caches, {nz} record arrays:",'the same PASS' if not bad else f'FAIL {bad[:8]}',flush=True)
    rd=lambda f:[json.loads(l) for l in open(f)];N=lambda x,s:np.load(f'{W}/{x}_a.jsonl.{s}.npz');p,q=N('j','j107'),N('z','j107');bad=[n for n in p.files if n in('ledger','pw','last','n2','M','maxb','first','plen','sw','state') and not np.array_equal(p[n],q[n],equal_nan=True)]+[('head',) for _ in[0] if not np.array_equal(N('j','s158')['ct'],N('z','s158')['ct'])]+[('unit',) for _ in[0] if not np.array_equal(N('j','u164')['at'],N('z','u164')['at'])]+[(x['rid'],'text') for x,y in zip(rd(f'{W}/j_a.jsonl'),rd(f'{W}/z_a.jsonl')) if x['gen']!=y['gen'] or x['st']!=y['st']]
    ct,at=N('z','s158')['ct'],N('z','u164')['at'];fail+=bool(bad);print(f"[test185] Z against arm R's own run, one token history: bytes, widths, tokens at {int((q['last']-q['plen']).sum())} row-tokens; token of {int((ct>=0).sum())} state-head and {int((at>=0).sum())} KV-unit lowerings:",'the same PASS' if not bad else f'FAIL {bad[:8]}',flush=True)
    a,b=N('j','loss'),N('z','loss');print(f"[test185] added loss in the records: R {sorted(set(a['res'].tolist()))}, Z {sorted(set(b['res'].tolist()))}");fail+=set(b['res'].tolist())!={'NONE'} or set(a['res'].tolist())!={'A2F'}
    fail+=not same185();[print(l[:420]) for l in open(f'{W}/z_a.log').read().splitlines() if l.startswith(('[j149]','[j185]','[test185]')) or 'CHECKS' in l];print('[test185]','FAIL' if fail else 'ALL PASS');sys.exit(bool(fail))
if __name__=='__main__':
    m=sys.argv[1:] or ['all']
    if m[0]=='one': one(*m[1:4])
    elif m[0]=='kern': kern(*m[1:3])
    elif m[0]=='dry1': dry9(m[1])
    elif m[0]=='dry': [subprocess.run([sys.executable,'-u',__file__,'dry1',f],check=True) for f in m[1:]]
    else: all185()
