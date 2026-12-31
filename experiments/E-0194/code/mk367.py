"""mk367.py [PICK.json [OUTDIR]] | smoke [OUTDIR] (host; step 367): specs of 2611.38968 with ITS OWN state code + PW, from pick367.json: q179{r,u,v}{50,60,70,80}B{0,1} (4K, 8K, 16K; two seeds, 200 rows each). Letter B, since q179r60S0 .. are on file with the GGA code and are not replaced.
Copies of arm G's spec of the same cell (step 361: same items, prompts, seeds, caps, limits, KV code); changed: driver joint367, codec asym, plan G79u<b> (mkplan367.py), KV width, state bytes, names. Each is held against arm X's spec (rows, prompts, seeds, caps) and settings.json; files are only created, all or none
smoke: q179xb{8,6,4,3,2}: the first 4 rows of r80 (4K, cap .80), KV 2 bit, state of that width; needs no pick"""
import json,os,sys
H=os.path.dirname(os.path.abspath(__file__));P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';SM=sys.argv[1:2]==['smoke'];OUT=sys.argv[2] if len(sys.argv)>2 else P;L=lambda n:json.load(open(P+f'q179{n}.json'))
ALL=json.load(open(H+'/../settings.json'))['all'];CL=dict(r='N4',u='N8',v='N16');by=lambda b:96+768*(2048*b+512+2112);D={}
J=None if SM else json.load(open(sys.argv[1] if len(sys.argv)>1 else H+'/pick367.json'))['pick']
def make(cell,s,name,rows=None,p=None):
    p=p or J[CL[cell[0]]][cell[1:]];b,kv=p['state'],p['kv'];assert p['state_bytes']==by(b);d=L(f'{cell}G{s}');X={r['rid'].split('_')[0]:r for r in L(f'{cell}X{s}')['rows']};old='79'+cell+'G'
    assert (d['driver'],d['cmp'],d['codec'],d['kv2'],d['kvsign'])==('joint179f','NONE','nearest',ALL['kv2'],ALL['kvsign']) and len(d['rows'])==200==len(X) and not set(d)&{'uni','ledger_state'}
    d.update(driver='joint367',codec='asym',plan=f'G79u{b}',pb=by(b));d['rows']=d['rows'][:rows]
    for r in d['rows']:
        m,o=r['meta'],X[r['rid'].split('_')[0]];assert r['rid'].count(old)==1 and m['j']=='SPs' and m['res']=='NONE' and (r['prompt_ids'],r['seed'],r['n_end'],m['M'],m['item'])==(o['prompt_ids'],o['seed'],o['n_end'],o['meta']['M'],o['meta']['item']),r['rid']
        assert len(r['prompt_ids'])//128*64*{4:17408,3:13312,2:9216}[kv]+by(b)+4194304<=m['M'],('the prompt does not fit',r['rid'])
        r['rid']=r['rid'].replace(old,'79'+name);m.update(label='step367',arm='d79'+name,plan=d['plan'],kvw=kv,state=d['pb'])
    return d
if SM:
    for b in(8,6,4,3,2): D[f'xb{b}']=make('r80',0,f'xb{b}',4,dict(kv=2,state=b,state_bytes=by(b)))
for c in '' if SM else CL:
    for r in('50','60','70','80'):
        for s in(0,1): D[f'{c}{r}B{s}']=make(c+r,s,f'{c}{r}B')
f={n:f'{OUT}/q179{n}.json' for n in D};e=[x for x in f.values() if os.path.exists(x)];assert not e,('on file already, nothing written',e)
for n,d in D.items(): json.dump(d,open(f[n],'x'))
for n,d in D.items(): print(f'q179{n}: {len(d["rows"])} rows, KV {d["rows"][0]["meta"]["kvw"]}, state {d["plan"][4:]} bit = {d["pb"]} B')
