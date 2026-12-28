"""open230.py (host, p112): N16 .50 puzzles right under X that XW did not end: is the whole right grid on the page of the thinking (tok226's claim reader), where, loops (repeated 12-word pieces)? Beside: all puzzles of X and XW"""
import json,numpy as np,re
s=open('tok226.py').read().replace("A='/SSD/actquant_rloop/'","A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'").split("if __name__")[0];exec(s)
F={a:json.load(open(B+f'results/side_q179c50{a}.json'))['rows'] for a in('X','XW')};O={}
for a in F:
    for z in '01':
        n=f'q179c50{a}{z}';E={x['rid']:x for x in json.load(open(A+'E-0191/specs/'+n+'.json'))['rows']}
        for l in open(B+n+'.jsonl'):
            x=json.loads(l);e=E[x['rid']];i=e['group']+'#'+x['rid'][-1]
            if F[a][i]['task']=='math': continue
            y=dict(x,t_b=0,meta=e['meta'],group=e['group'],st=x.get('st') or [[0,0,0,0]]);O[a,i]=(F[a][i],one((n,y,None)))
I=sorted({i for _,i in O});g=lambda a,J:'n %d | whole right grid on the page %d, at token median %s | closed %d | repeated pieces mean %.2f, above .5 in %d'%(len(J),sum(O[a,i][1]['grid'] is not None for i in J),np.median([O[a,i][1]['grid'] for i in J if O[a,i][1]['grid'] is not None] or [-1]),sum(O[a,i][1]['close'] is not None for i in J),np.mean([O[a,i][1]['rep'] or 0 for i in J]),sum((O[a,i][1]['rep'] or 0)>.5 for i in J))
for a in F: print(a,'all',g(a,I))
J=[i for i in I if O['X',i][0]['right'] and not O['XW',i][0]['right'] and not O['XW',i][0]['stopped']];print('lost by not ending: under XW',g('XW',J));print('   the same under X',g('X',J))
J=[i for i in I if not O['X',i][0]['stopped']];print('not ended under X:',g('X',J))
