"""attr174.py: attribution of arm R's lead at N4 (step 174). Arms in ONE driver, same items, seeds, caps, units (one state head, one KV head's K or V), last widths A2, law A2F, 50 slots; ONLY THE SCHEDULE differs:
  R  least damage a byte by our score | H  hand order (KV to 3, state, KV to 2; inside a stage by the same price) | O  KV only: every state head at its last width from the end of the prompt
FROZEN before any output of H, O (items resampled 10,000 times, 95 %): R - O above 0 = lowering state and KV together beats KV only at the same widths and law (acceptance b, N4, ledger). R - H above 0 = the ORDER by our score is credited; interval holds 0 = R's lead over JK (+5.0) is not the order's: said so, credit goes to units / widths / law together (H - JK). Nothing printed unless all 400 rows of an arm are graded"""
import readmain164 as Q,numpy as np
Q.ARMS['a'].update(R='d64aR',H='d64aH',O='d64aO');A={k:Q.load(Q.ARMS['a'][k],'a')[0] for k in('R','H','O','JK','K')}
for k,v in A.items(): assert isinstance(v,dict) and len(v)==400,(k,v if isinstance(v,str) else len(v))
G=sorted({i.split('#')[0] for i in A['R']});W=np.random.default_rng(1).integers(0,len(G),(10000,len(G)));v=lambda k:100*np.array([np.mean([A[k][i][0] for i in A[k] if i.split('#')[0]==g]) for g in G])
V={k:v(k) for k in A};[print(k,round(V[k].mean(),1),'mean tokens',round(np.mean([x[2] for x in A[k].values()]))) for k in V]
for a,b in(('R','O'),('R','H'),('H','JK'),('H','O'),('O','K')): d=V[a]-V[b];print(f'{a} - {b} {d.mean():+.1f} [{np.percentile(d[W].mean(1),2.5):.1f}, {np.percentile(d[W].mean(1),97.5):.1f}]')
