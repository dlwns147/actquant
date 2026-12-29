"""cmp276.py A.jsonl B.jsonl [tokens]: two runs of one spec, value for value: every row of the text file, every array of every OUT.*.npz (tokens, step records, writes a head and store, conversions and their errors, KV records, ledger, crc32 of all state codes and KV pages at each look of the tap). 'tokens': the texts only (runs of other days). Beside: memory and speed of both. numpy only"""
import sys,os,glob,json,numpy as np
def main(a,b,only=False):
    bad=[];A,B=([json.loads(l) for l in open(f)] for f in(a,b));n=sum(len(x['gen']) for x in A)
    if [x['rid'] for x in A]!=[x['rid'] for x in B]: bad.append('other rows')
    d=[(x['rid'],next((i for i,(p,q) in enumerate(zip(x['gen'],y['gen'])) if p!=q),min(len(x['gen']),len(y['gen'])))) for x,y in zip(A,B) if x['gen']!=y['gen']]
    if d: bad.append((f'{len(d)} of {len(A)} texts differ, first token',d[:6]))
    if not only:
        if not d and A!=B: bad.append(('text file, beside the tokens',sorted({k for x,y in zip(A,B) for k in x if x[k]!=y.get(k)})))
        F=[{f[len(o):] for f in glob.glob(glob.escape(o)+'.*.npz')} for o in(a,b)];m=looks=0
        if F[0]!=F[1] or '.crc276.npz' not in F[0]: bad.append(('files of one run only, or no tap',sorted(F[0]^F[1])))
        for f in sorted(F[0]&F[1]):
            x,y=(np.load(o+f,allow_pickle=True) for o in(a,b))
            if set(x.files)!=set(y.files): bad.append((f,'arrays',sorted(set(x.files)^set(y.files))))
            for k in sorted(set(x.files)&set(y.files)):
                p,q=x[k],y[k];m+=1;ok=p.shape==q.shape and p.dtype==q.dtype and (np.array_equal(p,q,equal_nan=True) if p.dtype.kind in 'fc' else p.tolist()==q.tolist() if p.dtype==object else np.array_equal(p,q))
                if not ok: bad.append((f,k,p.shape,q.shape,int((p!=q).sum()) if p.shape==q.shape and p.dtype!=object else '-'))
            if f=='.crc276.npz': looks=len(x['n'])
        print(f'[cmp276] {m} arrays of {len(F[0]&F[1])} files; {looks} looks x (768 state heads + 64 KV units)')
    for t,o in(('A',a),('B',b)):
        try: i,p=json.load(open(o+'.info.json')),json.load(open(o+'.p163.json'));print(f'[cmp276] {t} {os.path.basename(o)}: before the slice {p["before_slice"]/2**30:.3f}, peak {max(p["peak"],i["peak_gib"]*2**30)/2**30:.3f} GiB, {i["steps"]} steps in {i["wall"]:.0f} s = {i["steps"]/i["wall"]:.2f} a second, {i["MF"]} slots, {i["gpu"]}')
        except (OSError,KeyError) as e: print('[cmp276] no memory record of',o,e)
    print(f'[cmp276] {len(A)} texts, {n} tokens: '+('SAME' if not bad else f'DIFFERENT {bad[:8]}'));return bool(bad)
if __name__=='__main__': sys.exit(main(sys.argv[1],sys.argv[2],sys.argv[3:]==['tokens']))
