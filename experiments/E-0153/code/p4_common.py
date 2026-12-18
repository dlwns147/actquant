"""p4 shared loader: verifies results/p3_lock.json sha (same serialization as p3_lock.py), builds cell groups and per-pair item-level differences."""
import json, hashlib, itertools, collections, numpy as np
from scipy.stats import spearmanr, rankdata
def load():
    L=json.load(open('results/p3_lock.json')); h=L.pop('sha256_of_body_without_this_field')
    assert hashlib.sha256(json.dumps(L,sort_keys=True).encode()).hexdigest()==h,'lock changed'
    return L,h
def split(k): return k.rsplit('|',1)
class D: pass
def build():
    L,h=load(); d=D(); d.L=L; d.sha=h; d.ITEMS=L['items']; d.ii={x:i for i,x in enumerate(d.ITEMS)}
    d.pl=L['plans']; d.pairs=L['pairs_7MB']; d.pp=sorted({x for p in d.pairs for x in p})
    d.cells={p:d.pl[p]['cells'] for p in d.pp}; d.cs={p:set(d.cells[p]) for p in d.pp}
    d.name={p:d.pl[p]['name'] for p in d.pp}
    sc=json.load(open('results/p1_scores.json'))['plans']; d.score={p:sc[p] for p in d.pp}
    sig=collections.defaultdict(set)
    for p in d.pp:
        for c in d.cs[p]: sig[c].add(p)
    d.sig=sig
    cnt=collections.Counter(len(v) for v in sig.values()); assert cnt=={2:960,8:480,21:480},cnt
    d.C21=sorted(c for c,v in sig.items() if len(v)==21); d.U21=sorted(set.intersection(*[d.cs[p] and {p} for p in d.pp]) if False else next(iter(v for v in sig.values() if len(v)==21)))
    d.C8=sorted(c for c,v in sig.items() if len(v)==8)
    d.U8=sorted(next(iter(v for v in sig.values() if len(v)==8)))
    d.eq8built=lambda p: d.pl[p]['builder_class'] in ('Eq8-2K','Eq8-other-corpus')
    return d
def item_means(cellsA,cellsB,keys,ii,n=120):
    """per-item mean of (A-B) over keys (both have them) -> array n with nan"""
    s=np.zeros(n); c=np.zeros(n)
    for k in keys:
        a=split(k)[0]; i=ii[a]; s[i]+=cellsA[k]-cellsB[k]; c[i]+=1
    with np.errstate(invalid='ignore',divide='ignore'): return np.where(c>0,s/np.maximum(c,1),np.nan)
def dmean(m): return np.nanmean(m)*100
