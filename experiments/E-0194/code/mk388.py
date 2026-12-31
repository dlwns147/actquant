"""mk388.py [write] (host): step 388 (owed 70, p186; round i30's adoption of GGA+PW's head order): DOES THAT ORDER KEEP CONTENT, or does it only end texts sooner? Arm Og on the 100 interleaved counter texts of step 372 (own diagnostic, length set by the task), .50 and .60: q179kr{1,6}Og = q179kr{1,6}Op with the state heads in GGA+PW's order (mk383.follow), all else the same. Op on file: 45.4 / 46.9 lines right
WHY NOW: step 387: on given texts GGA's order costs 1.70 [1.57, 1.95] of our KL on the code that is run, 2.12 in the last quarter, while it gives 3.75 more right answers, all by finishing
FROZEN 01-01 05:2x before output: right % of the 720 lines and of the lines both wrote, texts resampled, 95 %. Og - Op with upper end below 0 and point <= -1.9 at .50 = the published order LOSES content: its gain on the main tasks is finishing alone, the choice of i30 is opened again with all models. Lower end above -1.9 = no content loss that matters: it stays. Else told as open. .60 told beside. Forecast (lead): -1 to -4 at .50"""
import json,sys,numpy as np,mk179 as K9,mkw322 as W,verify179 as V
src=open('mk383.py').read();ns=dict(np=np,K9=K9,W=W,O=W.gga_queue(),by=lambda v:sum(K9.c(int(x)) for x in v));exec(src[src.index('def follow('):src.index("for c in('u50'")],ns)
for c in '16':
    D=json.load(open(f'{K9.SP}/q179kr{c}Op.json'));memo={};R=[]
    for x in D['rows']:
        m=x['meta'];p,L=len(x['prompt_ids']),x['n_end'];q=json.dumps(m['tab'])+f'{p}|{L}|{m["M"]}'
        if q not in memo:
            T,d=ns['follow'](m['tab']);a,w=(V.walk(t,p,p+L,m['M'],False,False) for t in(m['tab'],T));assert max(a)==max(w) and all(w[n][0]<=a[n][0] and w[n][2]==a[n][2] for n in a);memo[q]=T;print(c,'reach',max(a)-p,'at most',max(a[n][0]-w[n][0] for n in a),'bytes below Op')
        y=json.loads(json.dumps(x));y['rid']=x['rid'].replace(f'79kr{c}Op',f'79kr{c}Og');assert y['rid']!=x['rid'];y['meta'].update(tab=memo[q],arm=f'd79kr{c}Og',label='step388');R.append(y)
    if 'write' in sys.argv: json.dump(dict({a:v for a,v in D.items() if a!='rows'},rows=R),open(f'{K9.SP}/q179kr{c}Og.json','x'))
