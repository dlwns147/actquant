"""read146.py (host; python3) [s146 | a | b ..]: step 146, tables of OUT.p146.json. No score is read or printed.
  1 a block at every width and the state at both plans: ledger, tensors, allocator        2 every arm: the limit, the most the ledger says, the most really stored (requested / allocated), room left
  3 beside the stored bytes: what stays allocated all the time by name; the most working memory by event; the prompt pass apart        4 forced log-probs against the accuracy run on the arm's own part of the text (same model? batch size and kernels differ)"""
import json,os,sys
import mk146 as K
E,R=K.E,K.R;NM=dict(JS='JS state first',JB='JS, both states held',JK='JK KV to 3 bit first',K='K KV only',S='S static 2 bit',P='PM-KVQ');mb=lambda x:f'{x/1e6:.3f}';tot=lambda d:sum(d.values())
def acc(x):
    f=x['meta'].get('srcf')
    if not f: return None
    for l in open(E+(f if f.endswith('.jsonl') else f+'.jsonl')):
        if x['meta']['src'] in l[:400]: r=json.loads(l);assert r['rid']==x['meta']['src'];return r
def one(n):
    x=K.Y.rd(n)['rows'][0];h=E+(n[1:] if n[0]=='b' else n)+'.jsonl';q=json.load(open(h+'.p146.json'));K.check(q,dict(rows=[x]));return x,q,h
def main(which):
    for w in which:
        ns={a:(f's146{a}' if w=='s146' else f'bd46{w}{a}') for a in NM};Q={}
        for a,n in ns.items():
            try: Q[a]=one(n)
            except OSError: print(n,'not there')
        if not Q: continue
        q0=next(iter(Q.values()))[1];print(f"\n=== {w}: text {q0['group']}, prompt {q0['plen']} tokens, read to {q0['end']-1}; {q0['gpu']}, torch {q0['torch']}")
        print('1 a block of 128 tokens, 8 layers, K + V: ledger | tensors | allocated | ledger short by (B)')
        for k,v in q0['widths'].items(): print(f"   {k:18} {v['ledger']:9} {v['tensors']:9} {v['allocated']:9} {v['allocated']-v['ledger']:7}")
        for a,(x,q,h) in Q.items():
            for tag,e in(('before',next(e for e in q['events'] if e['kind']=='stored')),('after',[e for e in q['events'] if e['kind']=='stored'][-1])):
                if tag=='after' and a[0]!='J' or tag=='before' and a not in('JS','K'): continue
                g=lambda d:sum(v for k,v in d.items() if k.startswith('state') or k=='write modes');f=K.UB if e['x'] else K.PB;print(f"   state in {a}, {'8 bit' if e['x'] else 'HX1017':7} {f:9} {g(e['req']):9} {g(e['alloc']):9} {g(e['alloc'])-f:7}")
        print('2 arm: limit | most by ledger | most stored: requested, allocated | limit - allocated (B) | at tokens');mx={}
        for a,(x,q,h) in Q.items():
            s=[e for e in q['events'] if e['kind']=='stored'];e=max(s,key=lambda e:tot(e['alloc']));mx[a]=tot(e['alloc']);print(f"   {NM[a]:22} {q['M']:10} {max(v['ledger'] for v in s):10} {tot(e['req']):10} {tot(e['alloc']):10} {q['M']-tot(e['alloc']):8} {e['n']:6}; short of the ledger at every point by {min(tot(v['alloc'])-v['ledger'] for v in s)} to {max(tot(v['alloc'])-v['ledger'] for v in s)}, requested {min(tot(v['req'])-v['ledger'] for v in s)} to {max(tot(v['req'])-v['ledger'] for v in s)}")
            t=max((e for e in q['events'] if 'before' in e),key=lambda e:max(e['before'],e['after']));m=max(t['before'],t['after']);print(f"   {'':22} most stored inside any event {m} B ({t['kind']} at {t['n']}): {'within' if m<=q['M'] else 'OVER'} the limit by {abs(q['M']-m)}")
            if a=='JB': c=next(e for e in q['events'] if e['kind'].startswith('state: new'));print(f"   {'':22} with both states held: {c['before']+c['work']} B, over the limit by {c['before']+c['work']-q['M']}")
        print('3 beside the stored bytes (MB = 1e6 B): most working memory by kind of event | fixed all the time | peak in all after the prompt')
        for a,(x,q,h) in Q.items():
            W={}
            for e in q['events']:
                if 'work' in e: W[e['kind']]=max(W.get(e['kind'],(0,0)),(e['work'],e['n']))
            p=max(e['peak'] for e in q['events'] if 'peak' in e);print(f"   {NM[a]:22}",', '.join(f'{k} {mb(v)} at {n}' for k,(v,n) in W.items()),'| fixed',', '.join(f'{k} {mb(v)}' for k,v in q['fixed'].items()),'| peak',mb(p));r=q['prompt'];print(f"   {'':22} prompt pass: {r['tokens']} tokens, dense KV {mb(r['dense_kv'])}, peak of the pass {mb(r['forward'])}, with the coding of its blocks {mb(r['with_join'])}")
        print('4 forced log-prob of the arm\'s own tokens, this run - accuracy run: median |d|, 95 %, largest, mean d (nats)')
        for a,(x,q,h) in Q.items():
            r=acc(x)
            if not r: continue
            z=json.loads(open(h).readline());k=x['meta']['own'];assert z['gen'][:k]==r['gen'][:k];i,j=z['st'],r['st'];n=min(len(i),len(j),k-1);d=[u[0]-v[0] for u,v in zip(i[:n],j[:n])];s=sorted(map(abs,d));c=q['sx'];f=lambda v:f'{len(v)} tokens {v[len(v)//2]:.4f} {v[int(.95*len(v))]:.4f} {v[-1]:.3f}' if v else '-';b=0 if not c else min(n,c-q['plen']);print(f"   {NM[a]:22} {f(s)}, mean {sum(d)/max(n,1):+.5f}"+(f'; before the conversion {f(sorted(map(abs,d[:b])))}; after {f(sorted(map(abs,d[b:])))}' if c else ''))
main(sys.argv[1:] or ['a','b'])
