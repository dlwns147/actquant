"""pair169.py (host): step 169, THE TEST OF OUR OWN PART OF THE SCORE on 16 fresh texts (those of f164f; prices come from 32 other texts). Two sets of 90 state heads (sel169.py, pair169.json): the same widths, the same bytes freed, the same sum over writes of squared effects (what GGA+PW 2610.39931 adds up: 4.90 and 4.91 nats); in X the rounding errors of successive writes push the same way, in Y they do not.
ROWS     4 a text, event prompt + 1,024, then to 8,192 tokens: R | F8 | X | Y. 4 parts of 16, about .35 GPU-h
FORECAST X over Y above F8: published kind of price 1.00; ours (R = max of sum of squares and squared sum) 1.5 to 1.7 (held-out halves 1.52, 1.60; in sample 1.67)
VERDICT  damage above F8, sum over the 2,048 tokens priced, texts resampled 10,000 times, 95 %: PASS if the ratio X / Y has its lower end above 1; KILL if its upper end is below 1.25; else OPEN. Told beside it: measured / forecast of X and Y under each price, texts with X > Y, the whole 7k tokens
LIMITS   fixed texts, one model, damage and not accuracy. A pass credits counting reinforcement in the ORDER of heads; not the choice of last widths
  spec | read [DIR]"""
import os,sys,json,glob,time,hashlib,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import fresh164 as FR
F,PR,P4=FR.F,FR.PR,FR.P4;S=json.load(open(os.path.join(HERE,'pair169.json')));RULE=os.path.join(HERE,'..','pair169_rule.txt')
def spec():
    import mk164 as M4;MK,L_,FAR=M4.MK,M4.MK.L,M4.FAR;W2=M4.M8.W2;E8=[x for x in range(768) if W2[x]==8];assert not glob.glob(PR.D+'b/f169_*'),'output on file';assert not set(S['X'])&set(S['Y']);fr={k:sum(M4.FREE[v] for v in S[k]) for k in S};assert fr['X']==fr['Y'],fr
    T,_=FR.texts();O=[]
    for x,_ in sorted(T,key=lambda t:len(t[0]['prompt_ids'])):
        p=len(x['prompt_ids']);n=F.event(p,0);r=MK.row(x,'R',L_,FAR);r['meta']['fork']=dict(role='fresh',h=0,t=n,set='R',u=[],freed=0,freed_block=0);O.append(r)
        for nm,H in(('F8',E8),('X',S['X']),('Y',S['Y'])): y=M4.M8.tab(x,nm,{n:dict(s=[sorted(H)])},L_,FAR);y['meta']['fork']=dict(role='fresh',h=0,t=n,set=nm,u=[['F8',0]] if nm=='F8' else [[f'h{q}',0] for q in H],freed=0 if nm=='F8' else fr[nm],freed_block=0);O.append(y)
    for i in range(4): r=O[16*i:16*i+16];assert len({y['rid'] for y in r})==16;MK.put(f'f169_{i:02d}',r)
    q=[os.path.join(HERE,k) for k in('pair169.py','pair169.json','sel169.py','coh169b.py')]+sorted(glob.glob(F.R+'f169_*.json'));open(RULE,'w').write(f"FROZEN {time.strftime('%F %T')}, no f169 output on file\n{__doc__}\n"+'\n'.join(hashlib.sha256(open(f,'rb').read()).hexdigest()+'  '+f for f in q)+'\n');print('16 texts, 64 rows, 4 parts; bytes freed a set',fr)
def read(B=None):
    import coh169b as H;T=P4.forks(B or PR.D+'b/','fresh',('f169_',));assert len(T)==16;A={w:np.array([(d[w][1]-d['F8'][1])[:2048].sum() for _,_,_,_,d,_ in T]) for w in 'XY'};Z={w:np.array([(d[w][1]-d['F8'][1]).sum() for _,_,_,_,d,_ in T]) for w in 'XY'};f8=np.array([d['F8'][1][:2048].sum() for _,_,_,_,d,_ in T])
    ix=np.random.default_rng(169).integers(0,16,(10000,16));q=lambda a,b:(a.mean()/b.mean(),*np.percentile(a[ix].mean(1)/b[ix].mean(1),(2.5,97.5)));r=q(A['X'],A['Y']);print('X / Y over 2,048 tokens %.2f [%.2f, %.2f]'%r,'PASS' if r[1]>1 else 'KILL' if r[2]<1.25 else 'OPEN','| X > Y in',int((A['X']>A['Y']).sum()),'of 16 texts | whole text %.2f [%.2f, %.2f]'%q(Z['X'],Z['Y']),'| floor F8 %.2f nats'%f8.mean())
    I,Q=2048*H.m(H.I),2048*H.m(H.S2)
    for w in 'XY':
        h=S[w];c={'squares':I[h].sum(),'squared sum':Q[h].sum(),'ours (max)':np.maximum(I,Q)[h].sum()};print(w,'measured %.2f nats; over forecast'%A[w].mean(),{k:'%.2f [%.2f, %.2f]'%(A[w].mean()/v,*np.percentile(A[w][ix].mean(1)/v,(2.5,97.5))) for k,v in c.items()})
if __name__=='__main__': spec() if sys.argv[1]=='spec' else read(*sys.argv[2:])
