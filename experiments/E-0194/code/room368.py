"""room368.py [OUT] (host, python3, no packages), step 368 item 1: what PM-KVQ's integer program (2505.18610) could change in arms N A H I. No sensitivity needed: only how many of the 8 attention layers have ROOM to end at 3 or 4 bit.
Rows of the specs on file (N's at .70, .80 for A H I too: same cap M, other state). Every number from bytes, a row at a time:
  budget   M - state (with its write queue) - exact window 4,194,304 - exact first token 32,768
  Q        blocks of 128 at the maximum length (prompt + n_end) // 128 (the paper's max_len; what mk214.holds asks for)
  need2    Q x 8 x 73,728 = every layer at 2 bit there. budget < need2: the program has NO solution, no width can be raised, the text ends when all is at 2 bit and full (user's rule)
  n3 | n4  most layers that can end at 3 | at 4 bit, the others at 2: (budget - need2) // (Q x 32,768 | 65,536)
  nb       blocks the present arm sizes its 8 equal arenas for (budget // 589,824); the original's arenas are Q blocks at the final width, so nb > Q = the present arm lowers later than the original
CELL: 'widths' = some row can end above 2 bit; 'arena only' = no row can, but nb > Q in some; 'none' = no row holds the length at 2 bit or nb = Q: the original gives what we have"""
import json,os,sys
H=os.path.dirname(os.path.abspath(__file__));SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
PQ={4:139264,3:106496,2:73728};WIN,T1=4194304,32768;c=lambda w:2048*w+2624 if w>2 else 7488
W=json.load(open(H+'/wid214.json'));ST=dict(N=96+768*c(8),**{a:96+sum(map(c,W[g])) for a,g in(('A','G79g4'),('H','G79g5'),('I','G79g6'))});CL={'r':'4K','u':'8K','v':'16K'}
def room(x,S):
    """(budget, Q, n3, n4, nb) of a row; n3 = -1: not even 2 bit everywhere reaches the maximum length"""
    B=x['meta']['M']-S-WIN-T1;Q=(len(x['prompt_ids'])+x['n_end'])//128;d=B-Q*8*PQ[2];return B,Q,*((min(8,d//(Q*(PQ[w]-PQ[2]))) if d>=0 else -1) for w in(3,4)),B//(8*PQ[2])
def rows(k,r): return [x for s in '01' for x in json.load(open(f'{SP}q179{k}{r}N{s}.json'))['rows']]
def main(out):
    L=['step 368 item 1. '+__doc__.split('\n')[0].split('step 368 item 1: ')[1],f'state bytes: '+', '.join(f'{a} {v:,}' for a,v in ST.items())+'; 400 rows a cell; MB = 1e6 B; bits = budget as mean KV bits a value at the maximum length, scales in it (all at 2 bit = 2.25, 3 bit = 3.25, 4 bit = 4.25)','rows a count: number of rows (of 400) in which that many layers have room','',f'{"class":5} {"cap":3} {"arm":3} | {"budget MB":>13} | {"need, all 2 bit":>15} | {"bits":>9} | {"most layers at 3 bit: rows":28} | {"most layers at 4 bit: rows":26} | {"nb - Q":>8} | changes'];ch={}
    for k in 'ruv':
        for r in(50,60,70,80):
            X=rows(k,r)
            for a in 'NAHI':
                if os.path.exists(f'{SP}q179{k}{r}{a}0.json'): Y=json.load(open(f'{SP}q179{k}{r}{a}0.json'))['rows'];assert [(y['meta']['M'],y['prompt_ids'],y['n_end']) for y in Y]==[(x['meta']['M'],x['prompt_ids'],x['n_end']) for x in X[:200]] and all(y['meta']['pmk']==dict(fin=[2]*8,nb=room(y,ST[a])[4]) for y in Y),(k,r,a)
                R=[room(x,ST[a]) for x in X];t=lambda i:' '.join(f'{v if v>=0 else "short"}:{sum(q[i]==v for q in R)}' for v in sorted({q[i] for q in R}));f=lambda v,s=1e6,d=2:f'{min(v)/s:.{d}f}..{max(v)/s:.{d}f}'
                e='widths' if max(q[2] for q in R)>0 else 'arena only' if any(q[4]>q[1]>0 and q[2]>=0 for q in R) else 'none';ch[k,r,a]=e
                L.append(f'{CL[k]:5} .{r} {a:3} | {f([q[0] for q in R]):>13} | {f([q[1]*8*PQ[2] for q in R]):>15} | {f([q[0]*8/(q[1]*128*8*2048) for q in R],1):>9} | {t(2):28} | {t(3):26} | {min(q[4]-q[1] for q in R):>3}..{max(q[4]-q[1] for q in R):<3} | {e}')
            L.append('')
    n=lambda e,rs=(50,60,70,80):[f'{CL[k]} .{r} {a}' for (k,r,a),v in ch.items() if v==e and r in rs];bad=[z for z in n('widths',(50,60))]
    L+=["RECORD 'no effect at .50 and .60 (nothing could end at 3 bit)': "+('holds in every cell' if not bad else f'WRONG in {len(bad)} of 24 cells: '+', '.join(bad)),f"  arenas alone differ at .50, .60: {', '.join(n('arena only',(50,60))) or 'no cell'}",f"widths can change, all caps ({len(n('widths'))} of 48): "+', '.join(n('widths')),f"arena only ({len(n('arena only'))}): "+(', '.join(n('arena only')) or '-'),f"no change ({len(n('none'))}): "+', '.join(n('none'))]
    print('\n'.join(L));open(out,'x').write('\n'.join(L)+'\n')
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else H+'/../room368.txt')
