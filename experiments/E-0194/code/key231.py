"""key231.py (host): calibration fork W: ended puzzles with a right grid under broken keys. Where does the first broken key token stand, how sure was the model there (log p, entropy), had the thinking written the same broken form before?"""
import json,re,numpy as np,collections
exec(open('fmt228.py').read().split('for c,r in')[0]);n=0;C=collections.Counter()
for s in '12':
    for l in open(B+f'q179c50V_hW{s}.jsonl'):
        x=json.loads(l);g=x['gen'];m=x['meta']
        if m['task']=='math' or not x['stopped'] or 248069 not in g or kind(g,m['gold'])!='grid right, keys broken': continue
        gd=m['gold'];gd=eval(gd) if isinstance(gd,str) else gd;want=set(gd['header'][1:])|{'House %s'%r[0] for r in gd['rows']}|{'solution','reasoning'}
        c=g.index(248069);ids=g[c+1:];t=T.decode(ids,skip_special_tokens=False);j=t.find('solution"');off=[len(T.decode(ids[:i+1],skip_special_tokens=False)) for i in range(len(ids))]
        bad=[k for k in re.finditer(r'"([^"\n]*)"\s*:',t[j-1:]) if k.group(1) not in want]
        if not bad: C['keys fine, other']+=1;print('OTHER',repr(t[j-1:j+260]));continue
        k=bad[0];p=j-1+k.start();i=next(i for i,o in enumerate(off) if o>p);st=np.array(x['st'],float);z=st[-(len(g)):] if len(st)>=len(g) else np.vstack([np.full((len(g)-len(st),st.shape[1]),np.nan),st]);w=z[c+1+i:c+1+i+4]
        th=T.decode(g[:c],skip_special_tokens=False);C['broken '+repr(k.group(1))]+=1;n+=1
        if n<=14: print(repr(t[max(j-1,p-40):p+30]),'| tokens',[T.id_to_token(q) for q in ids[i:i+4]],'log p',np.round(w[:,0],2),'entropy',np.round(w[:,3],2),'| same form in the thinking',th.count('"'+k.group(1)+'"'),'right form there',sum(th.count('"'+q+'"') for q in want),'| number of broken',len(bad),'of',len(re.findall(r'"([^"\n]*)"\s*:',t[j-1:])))
print(C)
