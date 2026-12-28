"""key231b.py (host): the ended, graded-wrong puzzles with a right grid: WHAT exactly fails the grader? calibration forks hW and main cells of XW"""
import json,re,numpy as np,collections
exec(open('fmt228.py').read().split('for c,r in')[0])
def why(t,gd):
    b=t[t.find('{'):t.rfind('}')+1];want=set(gd['header'][1:]);H={'House %s'%r[0] for r in gd['rows']};j=t.find('solution"');K=[k for k in re.findall(r'"([^"\n]*)"\s*:',t[j-1:])];bad=[k for k in K if k not in want|H|{'solution','reasoning'}]
    try: json.loads(b);p='parses'
    except Exception as q: p=type(q).__name__+':'+str(q).split(':')[0]
    return p,len(bad),bad[:3]
def show(rows,name):
    C=collections.Counter();n=0
    for g,gd in rows:
        gd=eval(gd) if isinstance(gd,str) else gd;q=kind(g,gd)
        if q not in('grid right, keys broken','no answer'): continue
        t=T.decode(g[g.index(248069):],skip_special_tokens=False) if 248069 in g else '';p,b,l=why(t,gd);C[q,p if q=='no answer' or not b else 'keys','bad keys' if b else 'keys fine']+=1;n+=1
        if n<=12: print('  ',q,'|',p,'|',b,l,'|',repr(t[max(0,t.find('solution"')-60):][:170]) if q!='no answer' else repr(t[-230:]))
    print(name);[print('    ',v,k) for k,v in C.most_common()]
G=json.load(open(B+'results/side_cal_hWhV.json'));R=[]
for s in '12':
    for l in open(B+f'q179c50V_hW{s}.jsonl'):
        x=json.loads(l);y=G[f"hW{s}|{x['rid'].split('_')[0]}"]
        if x['meta']['task']!='math' and x['stopped'] and not y['right']: R.append((x['gen'],x['meta']['gold']))
show(R,'hW calibration')
for c,r in(('b','60'),('c','50')):
    S=json.load(open(B+f'results/side_q179{c}{r}XW.json'))['rows'];R=[]
    for z in '01':
        p=f'q179{c}{r}XW{z}';E={x['rid']:x for x in json.load(open(A+'E-0191/specs/'+p+'.json'))['rows']}
        for l in open(B+p+'.jsonl'):
            x=json.loads(l);e=E[x['rid']];i=e['group']+'#'+x['rid'][-1]
            if S[i]['task']!='math' and S[i]['stopped'] and not S[i]['right'] and not S[i]['rule']: R.append((x['gen'],e['meta']['gold']))
    show(R,f'XW {c}{r}')
