"""mk143.py (host, no torch): step 143, specs of kl143.py.
Texts: E-0097/calib/fp.jsonl = 48 MATH TRAIN problems (calib48.json: no item of a test set, checked here again against every maths prompt of our panels), thinking written on 12-11 by the original (BF16 weights, BF16 KV, FP32 state, T 1, top-k 20, top-p .95), 43 of them longer than 4,096 tokens;
those still thinking at 4,096 tokens (prompt in), default_rng(143) draws 32. Read to token 4,096, all tokens forced; KL at every position from the first generated token on.
k143_O (original, rows E E2, saves its log-probabilities), k143_{HX,A2u,E32,I7,W32,DB7,D32e} (E P), k143_law (E L). E = W4 exact state in each: the plan 'exact'.
Smoke, 2 other texts to 1,280 tokens, 3 rows a text: s143o, s143r (the original against itself), s143d (W4 values loaded like the original's), s143p (E P E2, plan HX1017), s143l (E L E2)"""
import json,os,glob,zipfile,pickle,io,re,numpy as np
from tokenizers import Tokenizer
from plans143 import P,FILE
H=os.path.dirname(os.path.abspath(__file__));A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b'));C_='/SSD/actquant_rloop/';SD=A+'E-0191/specs/';X=os.path.join(H,'..','..');END=4096;TE=248069;NB=64
def bits(f):
    """widths [24, 32] of a plan file, without torch"""
    z=zipfile.ZipFile(f);r=[n for n in z.namelist() if n.endswith('data.pkl')][0];D=dict(FloatStorage=np.float32,LongStorage=np.int64,IntStorage=np.int32,DoubleStorage=np.float64,ByteStorage=np.uint8,CharStorage=np.int8,ShortStorage=np.int16)
    class U(pickle.Unpickler):
        def find_class(s,m,n):
            if n=='_rebuild_tensor_v2': return lambda st,off,size,stride,*a:np.lib.stride_tricks.as_strided(st[off:],size,[x*st.itemsize for x in stride])
            if n in D: return n
            assert m.split('.')[0] in('numpy','collections','_codecs'),(m,n);return super().find_class(m,n)
        def persistent_load(s,p): return np.frombuffer(z.read(r[:-8]+'data/'+p[2]),D[p[1]])
    q=U(io.BytesIO(z.read(r))).load()['plan'];b=np.stack([np.asarray(q[k][0]) for k in sorted(q)]).astype(int);assert b.shape==(24,32) and set(np.unique(b))<={2,3,4,6,8};return b
size=lambda b:sum(int(w)*2048+256+(1024 if w==2 else 256) for w in b.ravel())+8*264*768+96
PB={p:size(bits(A+f)) for p,f in FILE.items()};assert PB['HX1017']==PB['I7']==6997856,PB
def coef(n): return next(f for f in(A+f'E-0191/out/coef/{n}_cmp.npz',X+f'/E-0191/calls/coef/{n}_cmp.npz') if os.path.exists(f))
for k,v in P.items():      # the match with the accuracy run
    z=np.load(coef(v['cmp']));assert str(z['plan']) in('any',v['plan']),(k,str(z['plan']));t=max(os.path.getmtime(coef(v['cmp'])),os.path.getmtime(A+FILE[v['plan']]));how='exact state, no plan'
    if v['specs']:
        F=sorted(glob.glob(SD+v['specs']+'_0[0-9].json'));assert len(F)>=7,(k,F);n=0
        for f in F:
            d=json.load(open(f));n+=len(d['rows']);assert d['plan']==v['plan'] and d.get('cmp',v['cmp'])==v['cmp'],(k,f,d['plan'],d.get('cmp'))
        s=''
        if 'script' in v: s=open(os.path.join(H,v['script'])).read();i=s.index(v['case']);assert (v['case']!='*H0c*)' and re.search(r'E191_CMP='+v['cmp']+r'\b',s[i:s.index(';;',i)]) and FILE[v['plan']].split('/')[-1] in s[i:s.index(';;',i)]) or v['lin'],(k,s[i:i+120])
        b=[f for f in glob.glob(A+'E-0194/b/'+v['specs'][1:]+'_0[0-9].jsonl')];assert b and n==634,(k,n,len(b));w=min(map(os.path.getmtime,b));assert t<w or k=='law' and os.path.getmtime(A+'E-0191/out/coef/H0c_lin.npz')<w,(k,'plan or constants are newer than the run');how=f'{len(F)} specs, {n} items, plan and constants '+('named in the specs' if 'cmp' in d else 'named in '+v['script'])+', files older than its output'
    print(f'{k:6s} plan {v["plan"]:6s} constants {v["cmp"]:12s} law {v["lin"] or "-":4s} {PB[v["plan"]]} B  natural by 8,192: {v["acc"]} ({v["seeds"]} seed(s), KV {v["kv"]}) | {v["src"]} | match: {how}')
T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I={x['id']:x for x in json.load(open(X+'/E-0097/results/items/calib48.json'))};G=sorted((json.loads(l) for l in open(A+'E-0097/calib/fp.jsonl')),key=lambda r:r['idx']);assert len(G)==48==len(I) and all(r['engine']=='e96-fp' and r['arm']=='fp' for r in G)
for r in G: r['p']=T.encode('<|im_start|>user\n'+I[r['id']]['user'].strip()+'<|im_end|>\n<|im_start|>assistant\n<think>\n',add_special_tokens=False).ids;assert len(r['p'])==r['prompt_len'] and len(r['gen_ids'])==len(r['ents'])==r['n_tokens']
q=lambda s:''.join(s.split());key={q(I[r['id']]['user'].split('\nPlease reason')[0])[:120]:r['id'] for r in G};n=0;done=set()
for f in sorted(f for p in('bHC_0?','bfz_A2u*','bd15AS_0?','bd13PB_0?','bd13FA_0?','bd40*','r104_?') for f in glob.glob(SD+p+'.json')):
    for y in json.load(open(f))['rows']:
        k=tuple(y['prompt_ids'][:60])
        if y['meta'].get('task')=='zebra' or k in done: continue
        done.add(k);n+=1;s=q(T.decode(y['prompt_ids']));assert not any(k in s for k in key),('a benchmark item',f,y['group'])
print('no calibration problem among',n,'maths prompts of the panels')
L=[r for r in G if len(r['p'])+r['n_tokens']>END];K=[r for r in L if TE not in r['gen_ids'][:END-len(r['p'])+1]];pick=sorted(np.random.default_rng(143).choice(len(K),32,False).tolist());Tx=[K[i] for i in pick];rest=[K[i] for i in range(len(K)) if i not in pick]
print('longer than',END,':',len(L),'; still thinking there:',len(K),'; drawn',len(Tx),[r['id'] for r in Tx],'; prompts',min(len(r['p']) for r in Tx),'to',max(len(r['p']) for r in Tx),'; levels',{l:sum(r['level']==l for r in Tx) for l in('Level 3','Level 4','Level 5')})
def spec(n,TX,arms,end,k='exact',weights='w4',**kw):
    v=P[k];o=[]
    for r in TX:
        p=len(r['p']);h=r['gen_ids'][:end-p+1];assert len(h)==end-p+1
        for a in arms: x=a!='P';o.append(dict(rid=f"{r['id']}_{a}",group=r['id'],prompt_ids=r['p'],hist=h,kind='Q',t_b=len(h),actions=[],after='forced',seed=r['idx'],n_end=len(h),klref=None,sched=[[1,['exact' if x else 'rsr']]],meta=dict(j='PMK',arm=a,M=1<<40,pmk=dict(fin=[16]*8,nb=NB),task='math',item=r['id'],**(dict(x=1) if x else {}),**(dict(rec=r['ents'][:end-p+2]) if a=='E' and (n[0]=='s' or n=='k143_O') else {}))))
    pb=PB[v['plan']];json.dump(dict(plan=v['plan'],cmp=v['cmp'],lin=v['lin'],weights=weights,arms=arms,pb=pb,ledger_state=pb,mode='replay',step=143,**kw,rows=o),open(SD+n+'.json','w'));print(n,len(o),'rows',arms,weights,kw)
b=lambda n:C_+f'E-0194/b/{n}.jsonl.ref143.npz';e=['E','E2','E3'];sm=rest[:2];s=1280
spec('k143_O',Tx,e[:2],END,weights='orig',save=1)
for k in P:
    if k!='exact': spec('k143_'+k,Tx,['E','L' if P[k]['lin'] else 'P'],END,k,ref=dict(O=b('k143_O')))
spec('s143o',sm,e,s,weights='orig',save=1);spec('s143r',sm,e,s,weights='orig',ref=dict(O=b('s143o')));spec('s143d',sm,e,s,weights='w4dense',save=1,ref=dict(O=b('s143o')))
spec('s143p',sm,['E','P','E2'],s,'HX',ref=dict(O=b('s143o'),D=b('s143d')));spec('s143l',sm,['E','L','E2'],s,'law',ref=dict(O=b('s143o'),D=b('s143d')))
