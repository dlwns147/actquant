"""mkw330.py (host): step 330 (review 1231-0945 D2): does the head choice alone show in ANSWERS? Qwen3.5-4B, the 100 new counter texts of step 318, cap .50, one sample, same seeds.
q179kw1G = q179kd1G token for token (fill rule, schedule, KV cuts, state bytes), only WHICH state head goes down next is taken from GGA+PW's own head cost (mkw322.gga_queue, follow). The letter G in the name is what k306f.sh asks for; the arm is W.
FROZEN 12-31 09:5x before output (readw330.py; right lines of 720, paired by text, bootstrap): W - G <= -1.5 with the interval below 0 = our stored-path head price shows in answers; >= +1.5 with the interval above 0 = KL on given texts is no sufficient verdict for head choice; else head order at this scale is worth under about 1.5 points here (upper and lower ends told). Common reach told beside.
Room: shuffled heads cost 20 to 39 points in step 269 b; uncompressed - G +5.9 on all lines, +3.8 [1.3, 6.7] on common lines. Forecast (lead): -1 to -2; a tie is the likelier outcome"""
import json,sys,numpy as np,mkw322 as W,mk179 as K9,verify317 as V7
D=json.load(open(f'{K9.SP}/q179kd1G.json'));O=W.gga_queue();R=[];memo={};d=[];mx=-10**9
for x in D['rows']:
    m=x['meta'];p,L=len(x['prompt_ids']),x['n_end'];k=json.dumps(m['tab'])+str(p)
    if k not in memo:
        T,tr=W.follow(m['tab'],O);a,w=(V7.walk(t,W.K0,p,p+L,2**40,False,every=True) for t in(m['tab'],T));c=[n for n in a if n in w]
        assert len(c)==len(a)==len(w) and all(w[n][0]<=a[n][0] and w[n][2]==a[n][2] for n in c),'bytes or KV differ';assert [(n,e['l']) for n,e in T if 'l' in e]==[(n,e['l']) for n,e in m['tab'] if 'l' in e]
        memo[k]=T,W.differ(tr[-1][1],tr[-1][2]),{n:w[n][0] for n in w},{n:a[n][0] for n in a}
    T,q,w,a=memo[k];d.append(q);r=max((n for n in a if a[n]<=m['M']),default=0);rw=max((n for n in w if w[n]<=m['M']),default=0);assert rw>=r;mx=max(mx,rw-r)
    y=json.loads(json.dumps(x).replace('79kd1G','79kw1G'));y['meta'].update(tab=T,by="step 330: G's schedule and KV cuts, state heads in GGA+PW's own order (calib152.npz)",price='calib152',label='step330');R.append(y)
print(len(R),'rows,',len(memo),'tables; head-steps unlike G at the end %.1f %% of freed bytes; W reaches at most %d tokens further'%(100*np.mean(d),mx))
if 'show' not in sys.argv: json.dump(dict({k:v for k,v in D.items() if k!='rows'},rows=R),open(f'{K9.SP}/q179kw1G.json','x'));print('written')
