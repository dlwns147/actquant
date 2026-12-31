"""cmp365.py SPEC (container or host; numpy; step 365): the runs SPEC_o (old state cuts) and SPEC_n (cut365.py) of t365.sh held against each other, everything exactly
 .jsonl      every field of every row: tokens, log-probs of the statistics, stops
 .npz        every array of every file the driver writes: ledger and widths at every token (j107), tokens and errors of every cut (s159), writes counted in the graph (loss), end by full memory (w179), prompt encodes (ph), kernels' own sums (cmp, rsr)
 .c346.json  at every step that ends a block and every 64th: 64-bit sums a row over codes, scales, queues, modes, places, counts, KV pages, window, conv state (hook346.py)
 log         the lines '[s159]', '[j107] row', '[j149]', in their order
Not vacuous: heads went to 6, 4, 3 and 2 bit, KV units to 3 and 2; cut365.py was at work in _n only, with several rows in an event and full checks. Then the times ([t346]). 'cmp365 same' if nothing differs"""
import sys,os,json,re,glob,numpy as np
O=os.environ.get('T365_OUT','/SSD/actquant_rloop/E-0194/b');L=os.environ.get('T365_LOG','/SSD/actquant_rloop/E-0191/logs')
def main(j):
    bad=[];N={m:f'{O}/{j}_{m}.jsonl' for m in 'on'};G={m:[json.loads(l) for l in open(f)] for m,f in N.items()};lg={m:open(f'{L}/{j}_{m}.log').read().splitlines() for m in 'on'}
    C={m:json.load(open(f+'.c346.json')) for m,f in N.items()};R={m:[l for l in lg[m] if re.match(r'\[(s159|j149)\] |\[j107\] row ',l)] for m in 'on'};npz=sorted(f[len(N['o']):] for f in glob.glob(N['o']+'.*.npz'))
    if len(G['o'])!=len(G['n']): bad.append('rows')
    for a,c in zip(G['o'],G['n']): bad+=[('row',a['rid'],k) for k in {*a,*c} if json.dumps(a.get(k))!=json.dumps(c.get(k))]
    if sorted(f[len(N['n']):] for f in glob.glob(N['n']+'.*.npz'))!=npz: bad.append('files')
    na=ns=0
    for f in npz:
        if not os.path.exists(N['n']+f): continue
        x,y=(np.load(N[m]+f,allow_pickle=True) for m in 'on')
        for k in sorted({*x.files,*y.files}):
            na+=1;ok=k in x.files and k in y.files and x[k].shape==y[k].shape and x[k].dtype==y[k].dtype and (x[k].tobytes()==y[k].tobytes() if x[k].dtype!=object else str(x[k].tolist())==str(y[k].tolist()));ok or bad.append((f,k))
    s,t=dict(C['o']),dict(C['n'])
    if [q[0] for q in C['o']]!=[q[0] for q in C['n']]: bad.append('steps of the record')
    for q in [q for q,_ in C['o'] if q in t]:
        for k in {*s[q],*t[q]}: ns+=len(s[q].get(k,{}));s[q].get(k)==t[q].get(k) or bad.append(('stored bytes',k,'step',q,[r for r in s[q].get(k,{}) if s[q][k][r]!=t[q].get(k,{}).get(r)][:4]))
    d=[i for i,(x,y) in enumerate(zip(R['o'],R['n'])) if x!=y]
    if d or len(R['o'])!=len(R['n']): bad.append(('lines of cuts',len(R['o']),len(R['n']),R['o'][d[0]] if d else '',R['n'][d[0]] if d else ''))
    print(f'[cmp365] new against old: {"everything the same" if not bad else str(len(bad))+" differences, first "+str(bad[:6])}')
    arr=np.load(N['o']+'.s159.npz')['arr'];heads={w:int((arr[2+i]>0).sum()) for i,w in enumerate((6,4,3,2))};pw=np.load(N['o']+'.j107.npz')['pw'];kv=int(pw[...,1].max()),int(pw[...,2].max())
    print(f"[cmp365] compared: {len(G['o'])} rows, {sum(len(r['gen']) for r in G['o'])} tokens, {na} arrays, {ns} sums over stored bytes in {len(C['o'])} steps, {len(R['o'])} lines; heads that arrived at 6 / 4 / 3 / 2 bit {list(heads.values())}; KV units at 3 / 2 bit at most {kv}")
    if min(heads.values())==0 or min(kv)==0 or not ns: bad.append('the spec does not test enough')
    c=[l for l in lg['n'] if l.startswith('[c365] cuts:')];v=re.match(r'\[c365\] cuts: events (\d+), of them with more than one row (\d+); row-events (\d+).*events checked in full (\d+); groups the old way (\d+); cuts not taken (\d+)',c[-1] if c else '')
    if not v or not(int(v[1]) and int(v[2]) and int(v[4])) or int(v[5]) or int(v[6]): bad.append(('the grouped cuts were not at work as wanted',c))
    if any(l.startswith('[c365] cuts:') and not l.startswith('[c365] cuts: events 0,') for l in lg['o']): bad.append('the old run used the grouped cuts')
    T={}
    for m,what in(('o','old'),('n','new')):
        q=[l for l in lg[m] if l.startswith('[t346] ')];T[m]=t=json.loads(q[-1][7:])
        print(f"[cmp365] {what}: state cuts {t['state_cuts_s']} s, KV cuts {t['kv_cuts_s']} s, checks {t['checks_s']} s, V token {t['leave_s']} s, steps {t['steps_s']} s, prompt {t['prompt_s']} s, rest {t['rest_s']} s; {t['steps']} steps, all {t['all_s']} s (record {t['record_s']} s left out)")
    if c: print('   ',c[-1])
    if T['n']['old'] or not T['o']['old']: bad.append('a run was not the program it should be')
    f=lambda k:round(T['o'][k]/max(T['n'][k],1e-3),2);print(f"[cmp365] old / new: state cuts x {f('state_cuts_s')}, all x {f('all_s')}")
    print('cmp365 same' if not bad else f'cmp365 DIFFERENT ({len(bad)}): {bad[:6]}');return not bad
if __name__=='__main__': sys.exit(not main(sys.argv[1]))
