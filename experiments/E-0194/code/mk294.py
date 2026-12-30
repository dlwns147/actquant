"""mk294.py ROUND PRICES.npz [run] (host; step 294): real gradual queues replayed on calibration texts (r104_0, r104_1, arm E, order of the price runs), N4 .50, given tokens. PRICES.npz: names [Q], st [Q, 768, 5] (widths 2 3 4 6 8), kv [Q, 64, 2] (to 3, to 2; from 4), sets [Q] (which half of the texts a queue goes to: -1 both), lo, hi (texts). One spec a text: the reference + its queues -> E-0191/specs/q179c50V_h285_ROUND_i.json, info in ../info294_ROUND.json"""
import sys,json,os;A_=sys.argv[1:];sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np
M,S=L.M,L.S;SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
def texts():
    o={}
    for s in('r104_0','r104_1'):
        for x in json.load(open(SP+s+'.json'))['rows']:
            if x['meta'].get('arm')=='E': o.setdefault(x['group'],x)
    return sorted(o.values(),key=lambda x:(len(x['prompt_ids'])+len(x['hist']),x['rid']))
def events(st,kv,p):
    """loop294.queue as steps (n, 's'|'k', unit, width) for a prompt of p tokens"""
    L.PR,L.CAP=p,S.cap(.5,'N4',p);q,e=L.queue(st,kv);E=[];s,k=np.full(768,4),np.full(64,4)
    for n in sorted(q):
        a,b=q[n];E+=[(n,'s',int(i),L.W[a[i]]) for i in np.flatnonzero(a!=s)]+[(n,'k',int(i),int(b[i])) for i in np.flatnonzero(b!=k)];s,k=a,b
    return E,e
def main():
    tag,f=A_[:2];z=np.load(f);T=texts()[int(z['lo']):int(z['hi'])];J=json.load(open(SP+'q179c50V_h285_p1.json'));h={a:b for a,b in J.items() if a not in('rows','mf')};tm=next(y for y in J['rows'] if y['meta']['ref']);info={};nq=0
    for i,x in enumerate(T):
        p=len(x['prompt_ids']);O=[];end=None
        for a,(E,e) in [('R',([],None))]+[(str(z['names'][q]),events(z['st'][q],z['kv'][q],p)) for q in range(len(z['names'])) if z['sets'][q] in(-1,i%2)]:
            if end is None: _,e0=events(*L.xtab(),p);end=(e0-p)//128*128;last=(p+end-1)//128*128;R=dict(x,**{k:v for k,v in tm.items() if k not in x})
            t=M.tab([w for w in E if w[0]<=last],last)
            if not any('l' in v for v in t.values()): t.setdefault(last,{})['l']=[['K',0,0,3]]
            rid=f"{x['group']}_294{a}#1";info[rid]=[int(p),int(end),[[int(n),q,u,int(w)] for n,q,u,w in E if n<=last]]
            O.append(dict(R,rid=rid,hist=x['hist'][:end],t_b=end,n_end=end,sched=tm['sched'],kind=tm['kind'],after=tm['after'],actions=[],meta=dict(tm['meta'],tab=[[k,t[k]] for k in sorted(t)],last=p+end,arm='s294'+a,by='step 294',by285='ledger',ref=int(a=='R'),len0=end+len(O)/1000,item=x['meta']['item'],task=x['meta']['task'])))
        nq+=len(O);print(tag,i,x['group'],p,'end',end,'rows',len(O),flush=True) if i<2 else 0
        if 'run' in A_:   # one on file must be the same rows (an interrupted writer is resumed, never overwritten)
            f_=SP+f'q179c50V_h285_{tag}_{i}.json';D_=json.loads(json.dumps(dict(h,by='ledger',mf=len(O),rows=O)))
            if os.path.exists(f_): assert json.load(open(f_))==D_,f_
            else: json.dump(D_,open(f_,'x'))
    print('rows',nq);'run' in A_ and json.dump(info,open(f'../info294_{tag}.json','x'))
if __name__=="__main__": main()
