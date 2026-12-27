"""readmain164.py CLASS (a N4 | b N8 | c N16) [R] | test : host, numpy. Main run of step 164: arm G (d64<class>G), or with R arm R (price max(I, S), no constant; mainR164.py) in its place, same words, against every arm on file, paired over the 200 items (2 seeds each), items resampled 10,000 times, 95 %. Written before any output of G
Right = graded right AND ended by itself under the limit (N16: at 24,576 tokens, pu24_ files only). Nothing about scores is printed before ALL 400 rows of G are graded; a rival with missing rows is named as missing and not read
WORDS (frozen, for G - rival, all but JC): BETTER = interval above 0 | WORSE = below 0 | NOT BETTER THAN +3 = upper end below 3 | OPEN. JC = ceiling, 7.6 MB over the cap: told, no word
SAME in all pairs: items, seeds, caps, weights, KV codes, 8-bit start of the state where the state moves. DIFFERENT, so no single factor gets the credit of a pair unless it is alone here:
  JKA (N8)       schedule and KV unit (JK: whole blocks oldest first, state once for all heads; G: one head's K or V, single state heads); last widths A2 and extra loss the same
  JK             the same + last widths HX1017 and no extra loss A2F
  K, P, SG, PG   state at its last width from the first token (K: HX1017; P: PM-KVQ; SG: GGA+PW with 2-bit KV; PG: PM-KVQ on that state) | K8: state 8 bit for ever, KV alone gives way, text ends where nothing fits
  slots          G runs with refill (200 rows a queue), the others in fixed batches of the same number of slots: other last digits, not another method"""
import json,os,sys,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
ARMS=dict(a=dict(G='d64aG',JK='d44aJK',K='d40aK',K8='d68aK8',P='d40aP'),b=dict(G='d64bG',JKA='d49bJA',JK='d44bJK',K='d40bK',K8='d68bK8',P='d40bP',JC='d50bJC'),c=dict(G='d64cG',JK='d44cJK',K='d40cK',K8='d68cK8',P='d40cP',SG='d66cSG',PG='d66cPG',JC='d50cJC'))
def load(n,c):
    """{group#seed: (right, ended, tokens, task)} or the reason why not"""
    o={}
    for t in('math','zebra'):
        f=f"{R}{'pu24_' if c=='c' else 'pu_'}{n}_{t}.jsonl"
        if not os.path.exists(f): return None,f'no file {os.path.basename(f)}'
        for l in open(f):
            y=json.loads(l)
            if y['id'] in o: return None,f'{n}: a row twice'
            o[y['id']]=(float(y['value']>0 and not y['hit_cap']),float(not y['hit_cap']),y['n_gen'],t)
    return (o,'') if len(o)==400 else (None,f'{n}: {len(o)} of 400 rows graded')
def read(c,arms,lead='G'):
    V={};miss=[]
    for a,n in arms.items():
        v,e=load(n,c)
        if v is None and a==lead: sys.exit(f'{e}. Nothing is read')
        if v is None: miss.append(f'{a} ({e})')
        else: V[a]=v
    K=sorted(V[lead]);assert all(sorted(v)==K for v in V.values()),'other items';I=sorted({k.rsplit('#',1)[0] for k in K});assert len(I)==200 and all(f'{i}#{s}' in V[lead] for i in I for s in '12');T=np.array([V[lead][i+'#1'][3] for i in I]);W=np.random.default_rng(164).integers(0,200,(10000,200))
    m=lambda a,j:np.array([(V[a][i+'#1'][j]+V[a][i+'#2'][j])/2 for i in I])*(1 if j==2 else 100);S={None:np.ones(200,bool),'math':T=='math','zebra':T=='zebra'};miss and print('NOT READ:','; '.join(miss))
    def ci(d,s=None):
        k=S[s];w=k[W];x=(np.where(k,d,0)[W]).sum(1)/np.maximum(w.sum(1),1);return d[k].mean(),*np.percentile(x,(2.5,97.5))
    p=lambda v:f'{v[0]:+.1f} [{v[1]:.1f}, {v[2]:.1f}]';N={'math':'maths','zebra':'puzzles'}
    for a in V: r,e,t=(m(a,j) for j in range(3));print(f'{a:4} right {r.mean():.1f} ended {e.mean():.1f} mean tokens {t.mean():.0f} | '+' | '.join(f'{N[s]} ({int(S[s].sum())} items) right {r[S[s]].mean():.1f} ended {e[S[s]].mean():.1f}' for s in N)+' | right by seed '+' / '.join(f"{np.mean([V[a][i+'#'+s][0] for i in I])*100:.1f}" for s in '12'))
    for a in V:
        if a==lead: continue
        d=m(lead,0)-m(a,0);q=ci(d);w='ceiling, no word' if a=='JC' else 'BETTER' if q[1]>0 else 'WORSE' if q[2]<0 else 'NOT BETTER THAN +3' if q[2]<3 else 'OPEN'
        print(f'{lead} - {a:4} right {p(q)} {w} | ended {p(ci(m(lead,1)-m(a,1)))} | '+' | '.join(f'{N[s]} {p(ci(d,s))}' for s in N)+f" | right in one arm only {sum(V[lead][k][0]>V[a][k][0] for k in K)} / {sum(V[lead][k][0]<V[a][k][0] for k in K)}")
    return V
def test():
    """on arms that were read long ago; the lead role is only for the code"""
    v=read('c',dict(JK='d44cJK',K='d40cK',P='d40cP',X='d64cQ'),'JK');r=lambda a:sum(x[0] for x in v[a].values())/4;assert [round(r(a),1) for a in('JK','K','P')]==[86.2,72.0,64.5],[r(a) for a in v];v=read('b',dict(JKA='d49bJA',K='d40bK'),'JKA');assert round(sum(x[0] for x in v['JKA'].values())/4,1)==89.8
    try: read('b',dict(G='d64bQ',K='d40bK'));raise AssertionError('read without G')
    except SystemExit as e: print('G missing ->',e)
    print('readmain164 TEST PASS: 86.2, 72.0, 64.5, 89.8 as on record; a missing rival is named, a missing G stops it')
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['test']: test()
    elif len(a)==1 and a[0] in ARMS: read(a[0],ARMS[a[0]])
    elif len(a)==2 and a[0] in ARMS and a[1]=='R': read(a[0],{'R':f'd64{a[0]}R',**{k:v for k,v in ARMS[a[0]].items() if k!='G'}},'R')
    else: sys.exit(__doc__)
