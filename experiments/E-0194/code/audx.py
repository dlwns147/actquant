"""audx.py (host): does X itself lose puzzles in the ANSWER (review D1)? benchmark grade of X's texts that closed their thinking and ended"""
import json,fail248 as f
R=f.R
for c in('b50','b60','c50','c60'):
    for a in('X','XW','XC','XE'):
        try: s=json.load(open(R+f'q179{c}{a}.json'))['rows'];v=f.load(f'q179{c}{a}')
        except FileNotFoundError: continue
        for t in('zebra','math'):
            q=[k for k in s if s[k]['task']==t and v[k]['close'] is not None and v[k]['stop']];print(c,a,t,'closed and ended',len(q),'wrong',sum(not s[k]['right'] for k in q),'= %.1f %%'%(100*sum(not s[k]['right'] for k in q)/max(1,len(q))))
