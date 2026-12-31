"""split361.py LEAD ARM.. RATIO CLASS (host): right answers of LEAD - ARM split by finishing (p176): pairs = item and seed; "newly finished" = only one side ends its text"""
import json,sys
R,c=sys.argv[-2:];D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';L=lambda a:json.load(open(D+f'side_q179{c}{R}{a}.json' if len(a)==1 else D+f'side_{a}.json'))['rows']
def split(x,y,t):
    k=[q for q in x if q in y];n=len(k);r=lambda d,q:d[q]['right']>.5;e=lambda d,q:bool(d[q]['stopped']);s=lambda f:sum(1 for q in k if f(q))
    print(f"{t}: {n} pairs, right {100*s(lambda q:r(x,q))/n:.1f} / {100*s(lambda q:r(y,q))/n:.1f}, ended {100*s(lambda q:e(x,q))/n:.1f} / {100*s(lambda q:e(y,q))/n:.1f}; won / lost where only one side ends {s(lambda q:e(x,q)!=e(y,q) and r(x,q)>r(y,q))} / {s(lambda q:e(x,q)!=e(y,q) and r(x,q)<r(y,q))}; where both end {s(lambda q:e(x,q) and e(y,q) and r(x,q)>r(y,q))} / {s(lambda q:e(x,q) and e(y,q) and r(x,q)<r(y,q))}; neither ends {s(lambda q:not e(x,q) and not e(y,q) and r(x,q)>r(y,q))} / {s(lambda q:not e(x,q) and not e(y,q) and r(x,q)<r(y,q))}")
if __name__=='__main__':
    a=sys.argv[1:-2]
    for b in a[1:]: split(L(a[0]),L(b),f'{a[0]} - {b}')
