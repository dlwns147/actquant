import json,collections,random,statistics as st,sys
R=[json.loads(l) for l in open(sys.argv[1])]
R=[r for r in R if r['set']=='pm' and r['arm'] in ('PK','LS','LSP_pm','K3S5','K2')]
A=['PK','LS','LSP_pm','K3S5','K2']
V=collections.defaultdict(dict); L=collections.defaultdict(list); C=collections.defaultdict(dict)
for r in R: V[r['id']][(r['arm'],r['k'])]=r['value']; C[r['id']][(r['arm'],r['k'])]=r['hit_cap']
import glob
A0=collections.defaultdict(list)
for f in glob.glob(sys.argv[2]+'/A0_s*_pm.jsonl'):
  for l in open(f):
    try: x=json.loads(l)
    except: continue
    A0[x['id']].append(x['n_gen'])
ids=[i for i in V if len(V[i])==15 and A0.get(i)]
L={i:A0[i] for i in ids}; print('items',len(ids))
m=lambda a,ks=(0,1,2),I=ids: st.mean(V[i][(a,k)] for i in I for k in ks)
for a in A: print(a, round(m(a),4), 'cap', round(st.mean(C[i][(a,k)] for i in ids for k in range(3)),3))
naive=st.mean(max(st.mean(V[i][(a,k)] for k in range(3)) for a in A) for i in ids); print('naive per-item max (biased)',round(naive,4))
def crossfit(I):
  tot=[];pk=[]
  for h in range(3):
    tr=[k for k in range(3) if k!=h]
    for i in I:
      best=max(A,key=lambda a:(st.mean(V[i][(a,k)] for k in tr), a=='PK'))
      tot.append(V[i][(best,h)]); pk.append(V[i][('PK',h)])
  return st.mean(tot)-st.mean(pk)
def boot(f,B=300):
  rng=random.Random(0); xs=[]
  for _ in range(B): xs.append(f([rng.choice(ids) for _ in ids]))
  xs.sort(); return xs[int(.025*B)],xs[int(.975*B)]
print('crossfit per-item oracle - PK', round(crossfit(ids),4), boot(crossfit,200))
# length-informed oracle: quartiles by PK mean length; arm per bin chosen on seeds tr, eval held out
qs=sorted(st.mean(L[i]) for i in ids); cut=[qs[len(qs)*j//4] for j in (1,2,3)]
b=lambda i: sum(st.mean(L[i])>=c for c in cut)
def lenor(I):
  tot=[];pk=[]
  for h in range(3):
    tr=[k for k in range(3) if k!=h]
    for q in range(4):
      J=[i for i in I if b(i)==q]
      if not J: continue
      best=max(A,key=lambda a:(st.mean(V[i][(a,k)] for i in J for k in tr),a=='PK'))
      tot+= [V[i][(best,h)] for i in J]; pk+=[V[i][('PK',h)] for i in J]
  return st.mean(tot)-st.mean(pk)
print('cuts',cut)
for q in range(4):
  J=[i for i in ids if b(i)==q]; print('Q',q,len(J),{a:round(m(a,I=J),3) for a in A})
print('length-bin oracle - PK', round(lenor(ids),4), boot(lenor,200))
