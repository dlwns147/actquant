"""alloc368.py (host, CPU; needs cvxpy + torch, `alloc368.sh`), step 368 item 3: final width a layer by the ORIGINAL allocate_memory_budget (thu-nics/PM-KVQ c8a2bff, allocation.py, imported, not edited), our bytes, and an exact enumeration of 3^8 beside it.
BYTES  theirs: bits x hidden x 2 x max_len / 8. Ours a block of a layer: 32,768 (w + 1/4) = codes + BF16 max, min a group of 128. So the call gets fbit_choices 4.25 3.25 2.25, hidden_size 1024 (4 KV heads x 256), max_len 128 Q: its bytes are then ours exactly, scales in them (theirs leaves scales out)
BUDGET cap - state - exact window - exact first token (room368.room). Theirs leaves window and first token out of the program and lets the arena pay for them; ours are taken off first
SCALE  sensitivities are about 1e-7, HiGHS' absolute gap is 1e-6: asked with them as they are, the solver may stop at any feasible point. They are divided by their mean before the call; the best assignment does not depend on that. main() tells how often the raw call is wrong
solve(sens, B, Q) -> (widths [8], cost, bytes); None: not even 2 bit everywhere fits (the original has no answer there: x.value is None)
main SENS.json: both calls against the enumeration on every (budget, Q) of the main table"""
import glob,importlib.util,itertools,json,os,sys,numpy as np
PQ={4:139264,3:106496,2:73728};W=(4,3,2);ALL=np.array(list(itertools.product(W,repeat=8)));BY=np.vectorize(PQ.get)(ALL).sum(1)
def orig():
    f=next(iter(sorted(glob.glob(f'{r}/E-0194/refs_src/PM-KVQ/PM-KVQ-c8a2bff*/pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py')) for r in('/SSD/actquant_rloop','/data-store1/leesangjun/SSD/SJ/actquant_rloop') if glob.glob(f'{r}/E-0194/refs_src/PM-KVQ/PM-KVQ-c8a2bff*')))[0];s=importlib.util.spec_from_file_location('alloc_orig',f);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m.allocate_memory_budget
def exact(S,B,Q):
    """S {width: [8]} -> best of 3^8; equal cost: more bytes, then the first in order"""
    c=sum(np.array(S[w])[None]*(ALL==w) for w in W).sum(1);ok=Q*BY<=B
    if not ok.any(): return None
    i=min(np.nonzero(ok)[0],key=lambda i:(c[i],-BY[i],i));return ALL[i].tolist(),float(c[i]),int(Q*BY[i])
def ask(f,S,B,Q,scale=True):
    """the original's own function"""
    s=np.mean([S[w] for w in W]) if scale else 1.;K={w+.25:[v/s for v in S[w]] for w in W};bits,arena=f([w+.25 for w in W],K,{w:[0.]*8 for w in K},B/2**20,1024,128*Q);w=[int(b) for b in bits];assert all(round(a*2**20)==Q*PQ[v] for a,v in zip(arena,w)),'the arena is not our bytes';return w
def solve(S,B,Q,f):
    e=exact(S,B,Q)
    if e is None: return None
    w=ask(f,S,B,Q);c=sum(S[v][l] for l,v in enumerate(w));b=Q*sum(PQ[v] for v in w);assert b<=B and c<=e[1]*(1+1e-6),('the original is not at the optimum',w,c,e);return (e[0],e[1],e[2]) if w!=e[0] and c>=e[1]*(1-1e-12) else (w,c,b)
def load(f,pair='paper'):
    """sens368.py's file, or E-0098's sens.json (groups of 32: for tests)"""
    J=json.load(open(f));return {w:[sum(J['taylor'][str(l)][str(w)].values()) for l in range(8)] for w in W} if 'taylor' in J else {w:[J[pair]['K'][str(w)][l]+J[pair]['V'][str(w)][l] for l in range(8)] for w in W}
def main(f,pair='paper'):
    import room368 as R;S=load(f,pair);g=orig();P={}
    for k in 'ruv':
        for r in(50,60,70,80):
            for x in R.rows(k,r):
                for a in 'NAHI': B,Q=R.room(x,R.ST[a])[:2];P.setdefault((B,Q),(k,r,a))
    n=bad=raw=none=worse=0
    for (B,Q),t in P.items():
        e=exact(S,B,Q)
        if e is None: none+=1;continue
        n+=1;w=ask(g,S,B,Q);c=sum(S[v][l] for l,v in enumerate(w));bad+=not(c<=e[1]*(1+1e-9) and Q*sum(PQ[v] for v in w)<=B);w=ask(g,S,B,Q,False);c=sum(S[v][l] for l,v in enumerate(w));raw+=c>e[1]*(1+1e-9);worse=max(worse,c/e[1])
    print(f'[alloc368] {os.path.basename(f)} ({pair}): {len(P)} budgets of the main table, {none} without a solution; original function (sensitivities / mean) = exact enumeration of 3^8 in {n-bad} of {n}; the same call on the raw sensitivities is not at the optimum in {raw} of {n}, cost up to x{worse:.3f}');assert not bad
if __name__=='__main__': main(*sys.argv[1:])
