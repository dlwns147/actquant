"""test346.py SPEC (container or host; numpy; step 346): the runs SPEC_o (old), SPEC_c (new, prompts read), SPEC_w (new, prompts from files) of k346t.sh held against each other, everything exactly
 .jsonl      every field of every row: tokens, log-probs of the statistics, stops
 .npz        every array of every file the driver writes: ledger, KV widths and counts at every token (j107), steps of heads (s207), tokens and errors of every cut (s159), writes counted in the graph (loss), folds (s300), unit cuts (u164), prompt encodes (ph), kernels' own sums (cmp, rsr)
 .c346.json  at every step that ends a block and every 64th: 64-bit sums a row over codes, scales, queues, modes, places, ring, counts, phases, KV pages, window, conv state
 log         the lines '[s159] row' and '[j107] row', in their order
Not vacuous: at least 8 rows are cut at one step, state and KV; a run must have both. Then the times of the three (hook346.py's [t346]). 'test346 same' if nothing differs"""
import sys,os,json,re,glob,numpy as np
O=os.environ.get('T346_OUT','/SSD/actquant_rloop/E-0194/b');L=os.environ.get('T346_LOG','/SSD/actquant_rloop/E-0191/logs')
def main(j):
    bad=[];N={m:f'{O}/{j}_{m}.jsonl' for m in 'ocw'};G={m:[json.loads(l) for l in open(f)] for m,f in N.items()};lg={m:open(f'{L}/{j}_{m}.log').read().splitlines() for m in 'ocw'}
    C={m:json.load(open(f+'.c346.json')) for m,f in N.items()};R={m:[l for l in lg[m] if re.match(r'\[(s159|j107)\] row ',l)] for m in 'ocw'};npz=sorted(f[len(N['o']):] for f in glob.glob(N['o']+'.*.npz'));n=dict(tokens=sum(len(r['gen']) for r in G['o']),arrays=0,sums=0,lines=len(R['o']))
    for m,what in(('c','new, prompts read'),('w','new, prompts from files')):
        b=[]
        if len(G[m])!=len(G['o']): b.append('rows')
        for a,c in zip(G['o'],G[m]): b+=[('row',a['rid'],k) for k in {*a,*c} if json.dumps(a.get(k))!=json.dumps(c.get(k))]
        if sorted(f[len(N[m]):] for f in glob.glob(N[m]+'.*.npz'))!=npz: b.append('files')
        for f in npz:
            if not os.path.exists(N[m]+f): continue
            x,y=(np.load(N[k]+f,allow_pickle=True) for k in('o',m))
            for k in sorted({*x.files,*y.files}):
                n['arrays']+=m=='c';ok=k in x.files and k in y.files and x[k].shape==y[k].shape and x[k].dtype==y[k].dtype and (x[k].tobytes()==y[k].tobytes() if x[k].dtype!=object else str(x[k].tolist())==str(y[k].tolist()))
                if not ok and f=='.s207.npz' and k=='steps' and k in y.files: ok=sorted(map(tuple,x[k].tolist()))==sorted(map(tuple,y[k].tolist()))      # order within a step is by layer now
                ok or b.append((f,k))
        s,t=dict(C['o']),dict(C[m])
        if [q[0] for q in C['o']]!=[q[0] for q in C[m]]: b.append('steps of the record')
        for q in [q[0] for q in C['o'] if q[0] in t]:
            for k in {*s[q],*t[q]}: n['sums']+=(m=='c')*len(s[q].get(k,{}));s[q].get(k)==t[q].get(k) or b.append(('stored bytes',k,'step',q,[r for r in s[q].get(k,{}) if s[q][k][r]!=t[q].get(k,{}).get(r)][:4]))
        d=[i for i,(x,y) in enumerate(zip(R['o'],R[m])) if x!=y]
        if d or len(R['o'])!=len(R[m]): b.append(('lines of cuts',len(R['o']),len(R[m]),R['o'][d[0]] if d else '',R[m][d[0]] if d else ''))
        print(f'[test346] {what} against old: {"everything the same" if not b else str(len(b))+" differences, first "+str(b[:6])}');bad+=b
    k=np.load(N['o']+'.s159.npz')['arr'][2:];r,n_=np.nonzero((k>0).any((0,2,3)))[0],{};[n_.setdefault(int(v),set()).add(int(i)) for i in r for v in np.unique(k[:,i][k[:,i]>0])];most=max([len(v) for v in n_.values()] or [0]);w=np.load(N['o']+'.j107.npz')['pw'];kv=int(w[...,1].max()),int(w[...,2].max())
    print(f"[test346] compared a run: {len(G['o'])} rows, {n['tokens']} tokens, {n['arrays']} arrays, {n['sums']} sums over stored bytes in {len(C['o'])} steps, {n['lines']} lines of cuts; most rows cut at one token {most}, KV units at 3 / 2 bit at most {kv}")
    if most<8 or min(kv)==0 or not n['sums']: bad.append('the spec does not test enough')
    T={}
    for m,what in(('o','old'),('c','new, prompts read'),('w','new, prompts from files')):
        q=[l for l in lg[m] if l.startswith('[t346] ')];T[m]=t=json.loads(q[-1][7:]);cc=[l for l in lg[m] if l.startswith('[c346] prompt cache') or l.startswith('[c346] cuts:') or l.startswith('[c346] calls')]
        print(f"[test346] {what}: prompt {t['prompt_s']} s, state cuts {t['state_cuts_s']} s, KV cuts {t['kv_cuts_s']} s, checks {t['checks_s']} s, V token {t['leave_s']} s, steps {t['steps_s']} s, rest {t['rest_s']} s; {t['steps']} steps, {t['steps_per_s']} steps/s (record {t['record_s']} s left out)");[print('   ',l[:400]) for l in cc]
    if T['c']['old'] or T['w']['old'] or not T['o']['old']: bad.append('a run was not the program it should be')
    if not any('hits 18' in l for l in lg['w']): bad.append('the warm run did not take its prompts from the files')
    a,b=T['o'],T['w'];f=lambda k:round(a[k]/max(b[k],1e-3),1);print(f"[test346] old / new: prompt x {f('prompt_s')}, state cuts x {f('state_cuts_s')}, KV cuts x {f('kv_cuts_s')}, all x {f('all_s')}")
    print('test346 same' if not bad else f'test346 DIFFERENT ({len(bad)}): {bad[:6]}');return not bad
if __name__=='__main__': sys.exit(not main(sys.argv[1]))
