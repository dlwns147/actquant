"""part375.py SPEC (container): before a resumed run: lines of couples without their closing 'couple' line go to SPEC.jsonl.part<n>, so that all branches of a couple come from one batch"""
import json,os,sys
p=f'/SSD/actquant_rloop/E-0194/b/{sys.argv[1]}.jsonl'
if os.path.exists(p):
    L=[l for l in open(p) if l.endswith('\n')];Q=[json.loads(l) for l in L];full={(q['id'],q['couple']) for q in Q if q.get('kind')=='couple'};bad=[q.get('couple',-1)>=0 and (q['id'],q['couple']) not in full for q in Q];print('part375:',len(full),'couples whole,',sum(bad),'branches of unfinished ones set aside',flush=True)
    if any(bad):
        n=0
        while os.path.exists(f'{p}.part{n}'): n+=1
        open(f'{p}.part{n}','x').writelines(l for l,b in zip(L,bad) if b);open(p+'.new','w').writelines(l for l,b in zip(L,bad) if not b);os.replace(p+'.new',p)
