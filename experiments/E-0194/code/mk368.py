"""mk368.py SENS.json [OUTDIR] | smoke [OUTDIR] (host: bash alloc368.sh mk368.py ..), step 368 item 4: PM-KVQ as published = final width a layer by the original's program (alloc368.py) and an arena a layer. New arms, step 361's texts, prompts, seeds, caps, order, state:
  T = N (8 bit + PW)   F = A (mean 4; B is taken by step 367)   E = H (mean 5)   W = I (mean 6); q179{r,u,v}{50..80}{T,F,E,W}{0,1}
CELLS  those of room368.py that change (32 of 48). In the others not even 2 bit everywhere holds the maximum length, the program has no answer, all layers end at 2 bit = the rows on file
ROW    meta.pmk = {fin: widths, nb: Q}: layer l owns Q blocks at fin[l] bits (their optimal_budget: bits x max_len), Q = (prompt + n_end) // 128. What the program leaves over is not used, as theirs. pair 'paper' (error and gradient of one layer); meta.alloc names the file, its sha, the pair
NO DRIVER CHANGE  joint184 | joint214 take fin and nb a layer already (joint140h.py's Row; pkv179k.py holds a width a unit); only their makers and checkers had [2] * 8. Test: test368.py run
smoke  q368n0, q368h0: 8 short rows of r60N0 | r60H0, present form (run by k361.sh); q368n1, q368h1: the same rows through this maker with room for 2 bit everywhere and no more: same fin, same arenas; q368m, q368k: forced mixed widths under joint184 | joint214. t368.sh runs and compares"""
import json,os,sys,hashlib
import ledger368 as L,room368 as R
SP=R.SP;NEW=dict(N='T',A='F',H='E',I='W');dump=lambda f,d:json.dump(d,open(f,'x'))
def form(x,a,F,Q,b,**al):
    """row x of the present arm a -> final widths F, arenas of Q blocks; b: new letter"""
    m=x['meta'];p=len(x['prompt_ids']);M=m['M'];assert m['j']=='PMK' and m['pmk']['fin']==[2]*8 and L.PQ[4]*(p//128)<=min(L.PQ[f] for f in F)*Q,(x['rid'],'the prompt does not fit at 4 bit')
    if b: o='79'+m['arm'][3:];assert x['rid'].count('_'+o)==1 and o[-1]==a,x['rid'];x['rid']=x['rid'].replace('_'+o,'_'+o[:-1]+b);m['arm']=m['arm'][:-1]+b
    m.update(label='step368',pmk=dict(fin=F,nb=Q),alloc=al);return x
def base(k,r,a,s):
    """the present arm's spec; A H I at .70, .80 are not on file: mk214.arm() on N's, in memory"""
    f=f'{SP}q179{k}{r}{a}{s}.json'
    if os.path.exists(f): return json.load(open(f))
    import mk214 as G;d=G.arm(f'q179{k}{r}N{s}',a,json.load(open(R.H+'/wid214.json'))[f'G79g{G.ARM[a]}']);return d
def main(sens,out=SP):
    import alloc368 as A;f=A.orig();S=A.load(sens);J=json.load(open(sens));al=dict(by='allocate_memory_budget c8a2bff',sens=os.path.basename(sens),sha=hashlib.sha256(open(sens,'rb').read()).hexdigest()[:16],pair='paper');memo={};n=0
    if 'taylor' in J and os.path.realpath(out)==os.path.realpath(SP): sys.exit('E-0098 sensitivities (groups of 32) are for tests: not into the live folder')
    print('[mk368] sensitivity, K + V x 1e7 a layer: '+'; '.join(f'{w} bit '+' '.join(f'{v*1e7:.2f}' for v in S[w]) for w in(4,3,2)))
    for k in 'ruv':
        for r in(50,60,70,80):
            for a in 'NAHI':
                c={};D=[]
                for s in '01':
                    d=base(k,r,a,s)
                    for x in d['rows']:
                        B,Q=R.room(x,R.ST[a])[:2]
                        if (B,Q) not in memo: memo[B,Q]=A.solve(S,B,Q,f)
                        z=memo[B,Q]
                        if z is None: d=None;break
                        F=z[0];nb0=x['meta']['pmk']['nb'];form(x,a,F,Q,NEW[a],**al);p=len(x['prompt_ids']);M=x['meta']['M'];b=R.ST[a]+L.WIN+L.T1+Q*sum(L.PQ[w] for w in F);assert b<=M and b==M-B+z[2] and x['meta'].get('state',L.UB)==R.ST[a],x['rid']      # all arenas full = the most the row can ever hold
                        q=c.setdefault(tuple(F),[0,0,None]);q[0]+=1;q[1]=max(q[1],b/M)
                        if q[2]: continue
                        W=L.walk(x,p+x['n_end']);assert max(W)==p+x['n_end'] and max(v for v,_ in W.values())<=b,x['rid'];q[2]=[nb0,Q,[[next((n for n in W if n>=128 and W[n][1][l]<=w),0) for w in(3,2)] for l in range(8)]]
                    if d is None: break
                    D.append((s,d))
                if not D: print(f'[mk368] {R.CL[k]} .{r} {a}: no solution at 2 bit everywhere: the row on file stands');continue
                assert len(D)==2 and sum(q[0] for q in c.values())==400
                for s,d in D: dump(f'{out}/q179{k}{r}{NEW[a]}{s}.json',d);n+=1
                print(f'[mk368] {R.CL[k]} .{r} {a} -> {NEW[a]}: '+' | '.join(f"{q[0]} rows end at {''.join(map(str,F))} (layers 0 to 7), arenas {q[2][1]} blocks (present form {q[2][0]}), state + window + arenas {q[1]:.3f} of the cap, first such row: 3 bit from token {[v[0] for v in q[2][2]]}, 2 bit from {[v[1] for v in q[2][2]]} (0: never)" for F,q in c.items()))
    print(f'[mk368] {n} specs, {len(memo)} budgets')
def smoke(out=SP):
    import alloc368 as A;f=A.orig();S={4:[1.]*8,3:[2.]*8,2:[4.]*8};FF=[[2,3,2,4,2,3,2,2],[3,3,2,2,4,3,3,2],[2]*7+[3],[4,3,3,3,3,3,4,3],[2,2,3,2,2,2,2,4],[4]*8,[3]*8,[3,2,2,2,2,2,2,2]]
    for t,u,a in(('n','m','N'),('h','k','H')):
        d=json.load(open(f'{SP}q179r60{a}0.json'));X=sorted(d['rows'],key=lambda x:(len(x['prompt_ids']),x['rid']));X=[X[round(i*(len(X)-1)/7)] for i in range(8)]
        for i,x in enumerate(X):
            x['n_end']=1200+100*(i%3);m=x['meta'];Q=(len(x['prompt_ids'])+x['n_end'])//128;m.update(M=R.ST[a]+L.WIN+L.T1+8*Q*L.PQ[2]+1000,last=len(x['prompt_ids'])+x['n_end'],label='smoke368');m['pmk']=dict(fin=[2]*8,nb=L.nbp(m['M'],R.ST[a]))
        d.update(rows=X,mf=8);j=json.dumps(d);dump(f'{out}/q368{t}0.json',d);d=json.loads(j)
        for x,o in zip(d['rows'],json.loads(j)['rows']): B,Q=R.room(x,R.ST[a])[:2];F=A.solve(S,B,Q,f)[0];form(x,a,F,Q,None,by='smoke');assert x['meta']['pmk']==o['meta']['pmk'],(F,Q,o['meta']['pmk'])
        dump(f'{out}/q368{t}1.json',d);d=json.loads(j)
        for i,x in enumerate(d['rows']): F=FF[i];Q=max((len(x['prompt_ids'])+x['n_end'])//128-2*(i==4),-(-(len(x['prompt_ids'])//128)*L.PQ[4]//L.PQ[min(F)]));x['meta']['M']=R.ST[a]+L.WIN+L.T1+Q*sum(L.PQ[w] for w in F);form(x,a,F,Q,None,by='forced, smoke')
        dump(f'{out}/q368{u}.json',d);print(f'[mk368] q368{t}0, q368{t}1, q368{u}: 8 rows each, prompts',[len(x['prompt_ids']) for x in d['rows']])
if __name__=='__main__': v=sys.argv[1:];smoke(*v[1:]) if v[0]=='smoke' else main(*v)
