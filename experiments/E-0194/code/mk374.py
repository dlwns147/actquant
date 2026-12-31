"""mk374.py [show] (host): step 374 (owed 51), H1R 8,192, .50, the 8 texts of step 363 (c), STOCHASTIC rounding of the state's matrix code in every arm; real gradual queues, hy372.py.
SS   step 363's best arm: one queue on our stochastic stored-path prices (again, as a check of hy372.py on hy363.py's numbers)
DS   SS's own bytes, KV cuts and width counts at every moment, heads handed out by OUR price | CS the same counts handed out by GGA's cost taken under stochastic rounding (step 334's rule) | GS SS's state bytes and KV cuts, heads and counts by GGA's cost
DS+ CS+ = the same arms again: other rows of the batch, other draws
FROZEN 12-31 23:0x before any output. KL summed to the shortest reach, 8 texts, bootstrap over texts, a pair of repeats = the mean of both:
 0 program: SS here / SS of step 363 within [.80, 1.25] pooled, else nothing is read (hy372.py missed two bars of its test on ONE token of one text, BF16 near a tie)
 1 HEAD ORDER: DS / CS <= .90 with the 95 % interval below 1 = our price is credited with the choice of heads on H1R; above .90 but below 1 = a size, told; else not credited there. The repeats' own ratios DS+ / DS, CS+ / CS are the floor of chance and stand beside
KL on given texts, no answers. Forecast (lead): DS / CS .75 to .85 (step 363 with the mixed code: .775)"""
import sys,json
_s=open('mk363q.py').read();_a=sys.argv[1:];sys.argv=['mk363q.py','show'];exec(compile(_s[:_s.index("out={};PA=")],'mk363q.py','exec'),globals());out={}
for i in range(8):
    J=json.load(open(D+f'E-0191/specs/rq328_h1r7_a50_{i}.json'));r=J['rows'][0];t=r['rid'];P=len(r['prompt_ids']);T=J['T'];cap=.5*S.full(g,P+T);ss=S.plan(g,Q['SS'],P,T,cap);p=dict(SS=ss,DS=swap(ss,s_),CS=swap(ss,cs),GS=S.follow(g,S.queue(g,cs,0*k),ss));o=json.load(open(D+f'E-0191/specs/rq363q_h1r7_a{i}.json'));m=next(a for a in o['arms'] if a['name']=='SS');assert o['rows']==J['rows'] and all(json.loads(json.dumps(ss[v]))==m[v] for v in('state','kv','ev')),'SS is not step 363\'s'
    assert T==8192 and all(S.check(g,q,P,T,cap)<=0 for q in p.values()),t;out[t]={a:q['reach'] for a,q in p.items()};w=lambda q:{(l,h):b for l,h,b in q['state']}|{(e[2],e[3]):e[4] for e in q['ev'] if e[1]=='s'};x,y,z=(w(p[a]) for a in('SS','DS','CS'));print(i,t,P,out[t],'heads whose last width differs: DS / CS',sum(y[u]!=z[u] for u in y),'SS / DS',sum(x[u]!=y[u] for u in y),'of',len(y))
    if not _a: json.dump(dict(model=J['model'],T=T,arms=[dict(name='exact')]+[dict(name=a+e,**{v:p[a][v] for v in('state','kv','ev')},basis=1) for a,e in(('SS',''),('DS',''),('CS',''),('GS',''),('DS','+'),('CS','+'))],rows=J['rows']),open(D+f'E-0191/specs/rq374_{i}.json','x'))
if not _a: json.dump(out,open('../plan374.json','x'))
