"""read146n.py (host or container; python3; no torch): step 146 repair (peak146n.py). Names: n146ARM = spec s146ARM (smoke), n46aARM / n46bARM = specs bd46aARM / bd46bARM; outputs E-0194/b/NAME.jsonl*
  check NAME..   mk146.py's formula check at every new block; the per-step file: every step there, ledger = the formula at EVERY token, held = ledger, nothing over the cap
  NAME..         the table: verdict by the frozen rule on what lived between steps, working memory, what else lives across steps by name, the reads against the accuracy run's values. No score is read or printed"""
import json,sys,numpy as np
import mk146 as K
spec=lambda n:'s'+n[1:] if n[1]=='1' else 'bd'+n[1:]
def load(n): h=K.E+n+'.jsonl';return json.load(open(h+'.p146.json')),dict(np.load(h+'.p146n.npz').items()),K.Y.rd(spec(n))
def check(n):
    q,z,d=load(n);k=K.check(q,d);x=d['rows'][0];F=K.sim(x,q['end']);p=q['plen'];assert z['n'].tolist()==list(range(p,q['end']-1)),'steps are missing';assert all(int(l)==F[int(t)][1] for t,l in zip(z['n'][1:],z['ledger'][1:])),'the ledger of a step is not the formula';led=z['ledger']-z['early'];assert (z['held']==led).all() and (z['held']<=q['M']).all(),'held';per=z['req']-z['ref'];assert (per[1:]<=q['M']).all(),('over the cap in steps',int((per[1:]>q['M']).sum()));return k,len(z['n'])-1,int((per[1:]!=led[1:]).sum())
if __name__=='__main__':
    v=sys.argv[1:];bad=0
    if v[0]=='check':
        for n in v[1:]:
            try: k,s,u=check(n);print(n,f'formula at {k} new blocks and {s} steps; held = ledger and nothing between steps over the cap PASS; steps in which torch\'s count beyond the constant part is not the ledger: {u}')
            except (AssertionError,OSError) as e: print(n,'FAIL',str(e)[:300]);bad=1
        sys.exit(bad)
    mb=lambda x:f'{x/1e6:.3f}'
    for n in v:
        try: q,z,d=load(n)
        except OSError: print(n,'not there');continue
        r=q['n'];print(f"\n=== {n}: {q['j']}, text {q['group']}, prompt {q['plen']}, read to {q['end']-1}, blocks a read {r['blk']}, coded {q['unit']} layers together; {q['gpu']}");c=q['M'];g=lambda k:f"{r[k]['max']} at {r[k]['n']}"
        print(f"cap {c} | most held {g('held_max')} | most between steps, torch's requested bytes beyond the constant part {g('persistent_max')} | least room {r['room_min']} B | steps {r['steps']}: held != ledger {r['held_ne_ledger']}, torch != ledger {r['persistent_ne_ledger']} {r['persistent_diff']}, over the cap {r['held_over_cap']} / {r['persistent_over_cap']}")
        lo,hi=r['persistent_diff'];bad_=r['held_ne_ledger'] or r['held_over_cap'] or r['persistent_over_cap'] or hi>0;r.get('early_steps') and print(f"first-token rows charged before they are held apart: up to {r['early_max']} B in {r['early_steps']} steps (the ledger is above what is held)");print('between steps:','NOT CLEAN: see the steps above and the names below' if bad_ else 'HOLDS, equal to the ledger at every step' if lo==0 else f'HOLDS, never above the ledger; up to {-lo} B below it (something outside the ledger was given back, see the names)')
        o_=z['req']-z['held'];sx=q['sx'] or q['end'];print('outside the ledger, least to most:',', '.join(f'{w} {int(o_[1:][m].min())} to {int(o_[1:][m].max())}' for w,m in(('before the conversion' if q['sx'] else 'all steps',z['n'][1:]<sx),('after it',z['n'][1:]>sx)) if m.any()),'B; sign table of the 2-bit code, in the base:',r.get('sign_table'),'B')
        i=int(z['work'][1:].argmax())+1;print(f"working memory in a step (allocated, MB = 1e6 B): most {mb(int(z['work'][i]))} at {int(z['n'][i])}, median {mb(int(np.median(z['work'][1:])))}; by tokens",' '.join(f'{a}:{mb(b)}' for a,b in r['work_by_n'][::3]),f"| seconds a step {r['sec'][0]:.3f} at the start, {r['sec'][1]:.3f} at the end")
        W={}
        for e in q['events']:
            if 'work' in e: W[e['kind']]=max(W.get(e['kind'],(0,0)),(e['work'],e['n']))
        print('  by event:',', '.join(f'{k} {mb(a)} at {t}' for k,(a,t) in W.items()))
        for o in r['others']:
            print(f"outside the ledger, across steps: {mb(o['bytes'])} in {o['steps']} steps ({o['first']} to {o['last']})"+(f"; not named, or base freed since (below 0): {o['unnamed']} B" if o.get('unnamed') else ''))
            for k,m,b in (o['blocks'] or [])[:12]: print(f'   {mb(b):>10} in {m:4}: {k[:260]}')
        for k,a in r['reads'].items(): print(f"{k}: {a['differ']} of {a['values']} values differ from the accuracy run's, largest {a['largest']:.4g}, relative norm {a['relative']:.1e}")
