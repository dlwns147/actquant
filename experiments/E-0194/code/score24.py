"""score24.py ARM.. (container, CPU): N16 maths and puzzles scored with the class's own limit, 24,576 tokens. score169.py passes 16,384 to finalize87.score, so every maths text that ended later was counted wrong (found 12-27 10:0x; N4, N8 and the 8K panels lie under 16,384: not touched).
rows_ARM_{math,zebra}.jsonl -> pu24_ARM_{math,zebra}.jsonl; asserts that only maths texts longer than 16,384 change. The old pu_ files stay"""
import json,sys,os,re
L=24576;E='/SSD/actquant_rloop/E-0194/b/results/';A='/SSD/actquant_rloop/E-0169/p3/score169.py';s=open(A).read();a='F.score(r, 16384, tok)';assert s.count(a)==1;s=s.replace(a,f'F.score(r, {L}, tok)')
for n in sys.argv[1:]:
    for t in('math','zebra'):
        f,o,p=(E+f'{q}_{n}_{t}.jsonl' for q in('rows','pu24','pu'));sys.argv=['x',f,'--task',t,'--out',o];exec(compile(s,'score169 at 24576','exec'),{'__name__':'__main__'})
        x,y=({r['id']:r for r in map(json.loads,open(q))} for q in(o,p));assert set(x)==set(y);c=[i for i in x if x[i]['value']!=y[i]['value']];assert all(t=='math' and x[i]['n_gen']>16384 and x[i]['value']>y[i]['value'] for i in c),c;print(n,t,len(x),'texts, scores changed',len(c),', all of them maths that ended after 16,384 tokens')
