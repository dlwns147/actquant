"""mk306s.py TASK.. (host): step 306 stage 2 (rule: read306.py docstring, amended 12-30 17:5x): X (= XM of mk305: prices, menu, codec, one queue) at .50 on the items of a task that passed stage 1; one sample, the item's own seed; compared with the uncompressed answer of the same item
 limit by the item's uncompressed length n, as the main classes: n <= 4,096 -> 5,120 (N4), <= 10,240 -> 12,288 (N8), <= 20,480 -> 24,576 (N16); longer or not ended: left out (told). Cap = .50 of the memory with nothing lowered at prompt + limit
 writes specs q179k<l>C{X,G}.json (l = logic; C = 4, 8, 6 for the limits 5,120, 12,288, 24,576; names k194.sh takes) (fill + prices under fill, cap - 3,840 B) (C = 4, 8, 16), rows sorted by prompt"""
import json,sys,collections,mk268 as M,sched179 as S,mk179 as K9,mk300f as F,mk304 as A
from verify179 import walk
SP=A.SP
def main():
    X=[json.loads(l) for l in open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/ref306b_T1.jsonl')];X=[dict(x,task=x['level']) for x in X];st,kv,_=F.old_prices();m=S.menu(A.H+'/cells_all.npz',[]);J=lambda t:json.loads(json.dumps(t));B=json.load(open(SP+'q179t69XM.json'));b0=B['rows'][0];memo={};memo={}
    for task in sys.argv[1:]:
        o=collections.defaultdict(list);out=0
        for x in sorted((x for x in X if x['task']==task),key=lambda x:len(x['prompt_ids'])):
            n=len(x['gen']);k=next(((k,L) for k,u,L in((4,4096,5120),(8,10240,12288),(16,20480,24576)) if n<=u),None)
            if k is None or not x['stopped']: out+=1;continue
            k,L=k;p=len(x['prompt_ids']);c=int(.5*(K9.UB+K9.WIN+((p+L)//128)*K9.kvb(1,[4]*64)))
            if (p,c) not in memo: e,end=S.solve('Q',c,p,L,st,kv,m,0);t=J(S.table(e,'Q'));walk(J(t),p,p+L,c,every=False);memo[p,c]=t
            r=J(b0);g=x['id'].replace('|','_');r.update(prompt_ids=x['prompt_ids'],group=g,rid=g+'_306X',seed=x['seed'],n_end=L);r['meta'].update(item=x['id'],idx=len(o[k]),task=task,label='step306',arm='d306X',last=p+L,len0=n,M=c,tab=memo[p,c]);o[k].append(r)
        for k,R in o.items():
            with open(f'{SP}q179k{task[0]}{k%10}X.json','x') as f: json.dump(dict({q:v for q,v in B.items() if q!='rows'},mf=50,rows=R),f)
            n,d=F.make(f'q179k{task[0]}{k%10}X',f'q179k{task[0]}{k%10}G','306X','306G','../fill_price.npz','step306')
            with open(SP+n+'.json','x') as f: json.dump(d,f)
            print(task,k,len(R),'rows; prompt',len(R[0]['prompt_ids']),len(R[-1]['prompt_ids']),'left out',out)
if __name__=='__main__': main()
