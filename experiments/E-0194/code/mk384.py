"""mk384.py (host): arm Og (step 383: our joint queue, heads by GGA+PW's published cost, everything else Op's) at the cells it was not run in: 4K .50 and 4K, 8K, 16K .60, so that the main table holds ONE method. Code = mk383.py but the cells. Rule: read as step 376 (each PM-KVQ form with its program, simultaneous); Op - Og told beside; no new claim for our price from these"""
import json,sys,numpy as np,mkw322 as W,mk179 as K9,verify179 as V
O=W.gga_queue();by=lambda v:sum(K9.c(int(x)) for x in v)
def follow(tab):
    g,w,i,T=np.full(768,8),np.full(768,8),0,[];bg=bw=by(g)
    for n,e in tab:
        assert set(e)<={'m','l'}
        for v,hs in e.get('m',[]):
            for h in hs: assert v<g[h];bg+=K9.c(v)-K9.c(int(g[h]));g[h]=v
        new={}
        while bw>bg: h,a,b=O[i];i+=1;assert w[h]==a;bw+=K9.c(b)-K9.c(a);w[h]=b;new[h]=b
        x={}
        if new: x['m']=[[u,sorted(int(h) for h,v in new.items() if v==u)] for u in(6,4,3,2) if u in new.values()]
        if 'l' in e: x['l']=e['l']
        if x: T.append([n,x])
    return T,W.differ(g,w)
for c in('r50','r60','u60','v60'):
    for k in '01':
        D=json.load(open(f'{K9.SP}/q179{c}Op{k}.json'));R=[];memo={}
        for x in D['rows']:
            m=x['meta'];p,L=len(x['prompt_ids']),x['n_end'];q=json.dumps(m['tab'])+f'|{p}|{L}|{m["M"]}'
            if q not in memo:
                T,d=follow(m['tab']);a,w=(V.walk(t,p,p+L,m['M'],False,False) for t in(m['tab'],T));assert max(w)==max(a) and all(w[n][0]<=a[n][0] and w[n][2]==a[n][2] for n in a),(x['rid'],max(a),max(w));memo[q]=T,d,max(a[n][0]-w[n][0] for n in a)
            assert x['rid'].count('79'+c+'Op')==1;y=json.loads(json.dumps(x));y['rid']=x['rid'].replace('79'+c+'Op','79'+c+'Og');y['meta'].update(tab=memo[q][0],arm='d79'+c+'Og',label='step384',by="step 383: Op's KV cuts and state bytes, heads in GGA+PW's own order",price='calib152');R.append(y)
        print(c+k,len(R),'rows',len(memo),'tables; freed bytes at other heads %.1f %%; at most %d bytes below Op'%(100*np.mean([d for _,d,_ in memo.values()]),max(z for *_,z in memo.values())))
        if 'show' not in sys.argv: json.dump(dict({a:v for a,v in D.items() if a!='rows'},rows=R),open(f'{K9.SP}/q179{c}Og{k}.json','x'))
