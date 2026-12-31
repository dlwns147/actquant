"""mk386.py (host): step 386, round i30 (Claude's question, his form changed: GGA+PW's Eq. 8 is a normalised weight, 128 to 3,421 times our nats a token by head and width, so it has no common unit with a KV price; the rate between the two memories is what OUR price gives). DOES THE EXCHANGE RATE BETWEEN STATE AND KV EARN ANSWERS?
ARMS   Og (on file) = when state and when KV goes down is set by our two prices in one queue; which state head = GGA+PW's cost. Oq = the same with every KV price x .25 (KV goes down sooner, state stays high longer); Oh = x 4 (state sooner). Same cap, menu, floor, state code, reach, prompts, seeds. Controls of our own rule, no baselines
GATE   with factor 1 the solver must give back Op's own table in every row, else nothing is written
mk386.py CELL .. [write]   CELL u50 v50 -> q179{cell}O{q,h}{0,1}.json"""
import json,sys,numpy as np,mk179 as K9,sched179 as S,mkw322 as W,verify179 as V
src=open('mk383.py').read();ns=dict(np=np,K9=K9,W=W,O=W.gga_queue(),by=lambda v:sum(K9.c(int(x)) for x in v));exec(src[src.index('def follow('):src.index("for c in('u50'")],ns);follow=ns['follow']
x,s_=S.load(S.O+'p179h_k1');assert s_['sha']=='faa03ceb927642cb';st,kv=S.prices(x,np.arange(32));m=S.menu('cells_all.npz',[]);T_={'u':12288,'v':24576,'r':5120};J=lambda t:json.loads(json.dumps(t))
def norm(t): return [[n,{k:sorted(map(str,v)) for k,v in e.items()}] for n,e in t]
if __name__=='__main__':
    for c in [a for a in sys.argv[1:] if a!='write']:
        memo={};G={}
        for k in '01':
            D=json.load(open(f'{K9.SP}/q179{c}Op{k}.json'));R={'q':[],'h':[]}
            for y in D['rows']:
                u=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];q=(p,L,u['M'])
                if q not in memo:
                    assert L==T_[c[0]];t=J(S.table(S.solve('Q',u['M'],p,L,st,kv,m,0)[0],'Q'));assert norm(t)==norm(u['tab']),('factor 1 is not Op',y['rid'],len(t),len(u['tab']))
                    memo[q]={};a=V.walk(t,p,p+L,u['M'],False,False)
                    for n,f in(('q',.25),('h',4.)):
                        e=J(S.table(S.solve('Q',u['M'],p,L,st,kv*f,m,0)[0],'Q'));z,_=follow(e);w=V.walk(z,p,p+L,u['M'],False,False);assert max(w)==max(a),(y['rid'],n,max(a),max(w));memo[q][n]=z
                        G.setdefault(n,[]).append((np.mean([w[i][1]/a[i][1] for i in a if i>p+L/2]),e[0][0]-p,next((i-p for i,b in e if b.get('m')),-1),max(w)-p))
                for n in 'qh': z=J(y);assert z['rid'].count('79'+c+'Op')==1;z['rid']=z['rid'].replace('79'+c+'Op','79'+c+'O'+n);z['meta'].update(tab=memo[q][n],arm='d79'+c+'O'+n,label='step386',by='step 386: one queue with KV prices x '+dict(q='.25',h='4')[n]+', state heads in GGA+PW order');R[n].append(z)
            for n in 'qh':
                if 'write' in sys.argv: json.dump(dict({a:v for a,v in D.items() if a!='rows'},rows=R[n]),open(f'{K9.SP}/q179{c}O{n}{k}.json','x'))
        for n in 'qh': print(c,'O'+n,len(R[n]),'rows a part;',len(memo),'tables; state bytes / Op over the second half %.3f, first cut %d, first state cut %d, reach %d (means, new tokens)'%tuple(np.mean(G[n],0)))
