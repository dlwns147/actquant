"""mk361.py (host): step 361 = rules (3) and 'main tables' dynamic rows' of mk355.py: the MAIN table (maths + puzzles, 400 texts a cell) measured again with the prompt run exact (KV and state) and coded once at its end (k361.sh). Specs = copies with new names only: class a > r, b > u, c > v (4K, 8K, 16K); same texts, seeds, caps, tables.
 static G at .50 .60 .70 .80, three lengths (N4 .60 = r60G is on file) | dynamic X, N, A, H, I: N4 .50 first, then .60, then N8, N16 (.70 .80: X and N only, as before) | S follows step 356's picks (mk361s.py)
FROZEN 12-31 17:5x before output: these rows REPLACE the old ones whatever they say; a cell's lead is told with its simultaneous interval against all rivals of the cell; no cell is told from a mix of old and new rows. Test pair for the runner: q179xs1 / xf1 = 3 rows of a50X0 without / with the fast path, must be the same."""
import json,os
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';M=dict(a='r',b='u',c='v');n=0
def cp(a,b,rows=None):
    J=json.load(open(P+f'q179{a}.json'));k=len(b)-2 if b[0]!='x' else 3
    for r in J['rows']: assert r['rid'].count('79'+a[:4])==1,r['rid'];r['rid']=r['rid'].replace('79'+a[:4],'79'+b[:4]);r['meta'].update(label='step361',arm='d79'+b[:4])
    if rows: J['rows']=J['rows'][:rows]
    json.dump(J,open(P+f'q179{b}.json','x'))
if __name__=='__main__':
    for c in 'abc':
        for r in '5678':
            for x in 'GXNAHI':
                for s in '01':
                    f=f'{c}{r}0{x}{s}'
                    if os.path.exists(P+f'q179{f}.json') and not os.path.exists(P+f'q179{M[c]}{f[1:]}.json'): cp(f,M[c]+f[1:]);n+=1
    cp('a50X0','xs1',3);cp('a50X0','xf1',3);print(n,'specs')
