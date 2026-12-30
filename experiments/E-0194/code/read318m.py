"""read318m.py end|grade ARM | read (step 318, main rows 4K .50): read305.py (end rule, grading, reading; imported, not edited) on the arms GF = q179ka1G, ka2G; QF = q179ka1Q, ka2Q; LF = L: q179ka1L, ka2L where G did not end, G's own row where it did (no sampling noise between them). X = q179a50X on file (graded in step 179). Written 12-31 01:1x, before any of these outputs was read
 end rule: a text that stopped inside its thinking gets </think> and writes on under ITS arm's table; for an LF row taken from G that is L's table for the same prompt length (tables depend on it alone). specs e179a50GF (k305e.sh), e179a50QF, LF (k318e.sh)
FROZEN (plan.md 12-31 00:2x): L - G >= +3.0 of whole right with the plain paired 95 % interval above 0 (items resampled, both seeds together). Q - L, Q - G, maths and puzzles, ended, full memory told beside, no word from them"""
import sys,json,numpy as np,read305 as R
G=['q179ka1G','q179ka2G'];P=dict(GF=G,QF=['q179ka1Q','q179ka2Q'],LF=['q179ka1L','q179ka2L']);old=R.parts;R.parts=lambda r,c,a:P[a]+(G if a=='LF' else []) if a in P else old(r,c,a)
base=R.ledger
def ledger(n):
    if n.endswith('G') or n.endswith('GF'): return base(n)
    import subprocess,os;q=subprocess.run([sys.executable,R.HERE+'/verify317.py',n,R.E+n+'.jsonl'],capture_output=True,text=True,env=dict(os.environ,MK179_SPECS=R.SP.rstrip('/')));q.returncode and sys.exit(f'{n}: LEDGER FAIL, not graded: {(q.stdout+q.stderr)[-600:]}')
R.ledger=ledger;both0=R.both
def both(r,c,a):
    if a not in P: return both0(r,c,a)
    o={}
    for n in P[a]:
        v=R.load(n);assert not set(v)&set(o);o|=v
    if a=='LF':
        tab={(len(x['prompt_ids']),x['meta']['M']):x['meta']['tab'] for x,_,_ in o.values()};have={(x['group'],g[-1]) for g,(x,_,_) in o.items()};miss=0
        for n in G:
            for g,(x,q,f) in R.load(n).items():
                if (x['group'],g[-1]) in have: assert not q['stopped'] and len(q['gen'])<x['n_end'];continue
                assert q['stopped'] or len(q['gen'])==x['n_end'],g;k=(len(x['prompt_ids']),x['meta']['M']);miss+=k not in tab;o[g]=(dict(x,meta=dict(x['meta'],tab=tab.get(k,x['meta']['tab']))),q,f)
        print(f'LF: {len(have)} rows of its own, {len(o)-len(have)} are G\'s; {miss} of these keep G\'s table (no L table for their prompt length)')
    assert len(o)==400 and {x['n_end'] for x,_,_ in o.values()}=={5120} and len({(x['group'],g[-1]) for g,(x,_,_) in o.items()})==400,a;return o
R.both=both;R.NAME.update(GF='G fill, 8 slots',QF='Q (bits, slots) one queue',LF='L = G, slots last')
v=sys.argv[1:]
if v[0] in('end','grade'): R.need(R.parts('50','a',v[1]));getattr(R,v[0])('50','a',v[1])
else:
    R.read('50','a',['LF','GF','QF','X'],'LF');S={a:json.load(open(R.RES+f'side_q179a50{a}.json'))['rows'] for a in('LF','GF','QF','X')};J=sorted({i[:-2] for i in S['GF']});W=np.random.default_rng(318).integers(0,200,(10000,200));T=np.array([S['GF'][i+'#1']['task'] for i in J]);print()
    for a,b in(('LF','GF'),('QF','GF'),('QF','LF'),('GF','X'),('LF','X'),('QF','X')):
        d=np.array([50*sum(S[a][i+s]['right']-S[b][i+s]['right'] for s in('#1','#2')) for i in J]);q=np.percentile(d[W].mean(1),[2.5,97.5]);print(f'{a} - {b} right {d.mean():+.1f} [{q[0]:.1f}, {q[1]:.1f}] | maths {d[T=="math"].mean():+.1f} puzzles {d[T=="zebra"].mean():+.1f}')
        if (a,b)==('LF','GF'): print('FROZEN MAIN BAR (L - G >= +3.0, interval above 0):','MET' if d.mean()>=3 and q[0]>0 else 'NOT MET')
