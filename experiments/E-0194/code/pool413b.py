"""pool413b.py = pool413.py with p203's two corrections: each text brings its OWN cap (meta.M of its spec, not the class minimum), and the ledger charges (p+n)//128 blocks; demand read at the END of each 128-token interval (the block boundary), argument `start` = at its beginning. (host, review 0101-2145, owed 92; 0 GPU-h): does a memory pool shared by 100 texts leave a choice to a score? Saved lengths of W4 alone (step 408), exact ledger bytes of a text with nothing lowered (state 8 bit, KV 4) and everything lowered (2, 2); a text's depth x in 0..1 moves it linearly between, never back; new KV blocks come at its depth.
READING FROZEN before output: EXPOSURE = mean depth over all written tokens. No pressure (exposure under .05 with equal sharing) or oracle / equal above .8 = no room for a score there; else room in exposure only, NOT in answers (lengths are held, lowering may change them).
own: each text its own cap | equal: one pool, all texts lowered together | oracle: the text with the fewest tokens still to write a byte freed goes first. BATCH: 100 texts start together, no refill. SERVE: a finished text is replaced at once"""
import json,sys,numpy as np
END=0 if 'start' in sys.argv else 1;SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';S8,S2=768*19008,768*7488;W=4194304;K4,K2=1114112,589824;T=128
def run(L,P,MM,cap,pol,mode,g,N=100):
    q=list(g.permutation(len(L)));A=[];tot=exp=0.;cut=done=0;press=ticks=0;warm=3*N if mode=='serve' else 0;seen=0
    def new():
        i=q.pop();return [P[i],0,L[i],0.,cap*MM[i]]
    A=[new() for _ in range(N)]
    C0=sum(x[4] for x in A)   # a batch keeps its whole pool when texts end; a server holds the caps of the texts it has
    while A and (mode=='batch' or len(q)>0):
        a=np.array(A);b=(a[:,0]+np.minimum(a[:,1]+T*END,a[:,2]))//T;f=S8+W+b*K4;s=f-(S2+W+b*K2);x=a[:,3].copy();rem=np.maximum(a[:,2]-a[:,1],1);cp=a[:,4];C=C0 if mode=='batch' else cp.sum();dead=np.zeros(len(a),bool)
        if pol=='own':
            need=np.clip((f-cp)/s,0,None);dead=need>1;x=np.maximum(x,np.minimum(need,1))
        else:
            while (f-s)[~dead].sum()>C: z=np.where(~dead)[0];dead[z[np.argmax((f-s)[z])]]=True
            v=~dead;over=(f-x*s)[v].sum()-C
            if over>0:
                if pol=='equal':
                    lo,hi=0.,1.
                    for _ in range(40):
                        m=(lo+hi)/2;lo,hi=(m,hi) if (f-np.maximum(x,m)*s)[v].sum()>C else (lo,m)
                    x=np.maximum(x,hi)
                else:
                    for j in np.argsort(np.where(v,rem/s,np.inf)):
                        if over<=0 or not v[j]: break
                        d=min((1-x[j])*s[j],over);x[j]+=d/s[j];over-=d
        press+=(x>a[:,3]+1e-9).any();ticks+=1;st=np.minimum(T,rem)*~dead;tot+=st.sum();exp+=(st*x).sum();R=[]
        for j,r in enumerate(a):
            if dead[j]: cut+=1;done+=1
            elif r[1]+T>=r[2]: done+=1
            else: R.append([r[0],r[1]+T,r[2],x[j],r[4]]);continue
            if mode=='serve' and q: R.append(new())
        A=R
    return exp/tot,100*cut/done,100*press/ticks
for c,n in(('r','4K'),('u','8K'),('v','16K')):
    R=json.load(open(B+f'side408_{c}.json'))['rows'].values();L=np.array([x['n'] for x in R]);P=np.array([x['p'] for x in R]);RR=json.load(open(B+f'side408_{c}.json'))['rows'];cm={};[cm.__setitem__((q['group'],len(q['prompt_ids'])),q['meta']['M']) for z in '01' for q in json.load(open(SP+f'q179{c}50Og{z}.json'))['rows']];MM=np.array([float(cm[k.split('#')[0],x['p']]) for k,x in RR.items()]);print('caps MB mean',round(MM.mean()/1e6,2),'min',MM.min()/1e6);end=[x['stopped'] for x in R];print(f'{n}: W4 lengths median {np.median(L):.0f}, 10 to 90 % {np.percentile(L,10):.0f} to {np.percentile(L,90):.0f}, run to the end unfinished {100-100*np.mean(end):.0f} %')
    for mode in('batch','serve'):
        for r in(.6,.5,.4,.3):
            o={}
            for pol in('own','equal','oracle'):
                g=np.random.default_rng(413);y=np.array([run(L,P,MM,r/.5,pol,mode,g) for _ in range(5)]);o[pol]=y.mean(0)
            print(f"  {mode} cap .{int(r*10)}0 | exposure own {o['own'][0]:.2f} equal {o['equal'][0]:.3f} oracle {o['oracle'][0]:.3f} ratio {o['oracle'][0]/max(o['equal'][0],1e-9):.2f} | cut by memory % own {o['own'][1]:.0f} equal {o['equal'][1]:.0f} oracle {o['oracle'][1]:.0f} | ticks with new cuts, equal {o['equal'][2]:.0f} %")
