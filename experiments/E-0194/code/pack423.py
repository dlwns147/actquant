"""pack423.py OUT (host; step 423): token ids of the saved texts of the screening, small: one npz an arm: rid, p (prompt length), n (new tokens), ids (prompt + new, joined). Answers and grades are not packed."""
import json,os,sys,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/'
ARMS=[f'{c}{a}{s}' for c,A in(('u50','Og Op Oh Oy Of H A Oz Ol Ot'),('v50','Og Op Oh Oy'),('r50','Og Op Ol Ot'),('c50','X V'),('a50','X T')) for a in A.split() for s in(0,1)]+sys.argv[2:]
if __name__=='__main__':
    O=sys.argv[1];os.makedirs(O,exist_ok=True);N=0
    for n in ARMS:
        R=[];P=[];L=[];I=[]
        for l in open(f'{B}q179{n}.jsonl'):
            d=json.loads(l);assert len(d['st'])==len(d['gen'])-1 and d['stat_from']==0,d['rid']
            R.append(d['rid']);P.append(len(d['prompt_ids']));L.append(len(d['gen']));I+=d['prompt_ids']+d['gen']
        assert len(set(R))==len(R);np.savez_compressed(f'{O}/{n}.npz',rid=np.array(R),p=np.array(P),n=np.array(L),ids=np.array(I,np.int32));N+=len(I);print(n,len(R),len(I),flush=True)
    print('tokens',N)
