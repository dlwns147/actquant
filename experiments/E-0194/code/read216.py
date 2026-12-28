"""read216.py: step 216, the ORIGINAL's own whole texts given under the real .50 N16 schedules. FROZEN before any output
d(a) = mean over a text of log p_a(token) - log p_R(token), nats a token, thinking part only (up to </think>); positive = nearer to the original than R (8-bit state, queue 8, KV 4 bit, never lowered). Items resampled, 20,000
PRIMARY V - X (our price forecast V nearer by 15 to 24 %; its answers were 8.2 points worse at N16):  V - X below 0 with its interval = THE PRICE'S SHORTCUT is wrong (the full replay does not agree with the price);  above 0 with its interval = THE TARGET is wrong (nearer to the original in likelihood, yet fewer right answers);  else OPEN
SECOND Q0 - R, the same words for the 8-bit part alone (before any cut)
TOLD beside: by task; windows 0-4K, 4K-first cut (10.5K), after it; log p of </think> where the original closed, and the sum of p(</think>) before that place; T, O against X"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';N=dict(R='q179c50V_oR',X='q179c50X_o',O='q179c50O_o',V='q179c50V_o',Q0='q179c50V_oq',T='q179a50T_o');TE=248069
R={a:{x['rid'].split('_')[0]:x for x in map(json.loads,open(D+n+'.jsonl'))} for a,n in N.items()};K=sorted(R['R']);assert len(K)==64 and all(sorted(R[a])==K for a in N)
S={a:{k:np.array(R[a][k]['st'],float) for k in K} for a in N};E={k:R['R'][k]['gen'].index(TE)-1 for k in K};TK={x['rid'].split('_')[0]:x['meta']['task'] for x in json.load(open(D[:-9]+'E-0191/specs/q179c50V_oR.json'))['rows']}  # step i holds token i + 1 (17:1x, found on reading: the first print had the place one late)
g=np.random.default_rng(0)
def f(v): v=np.asarray(v);b=v[g.integers(0,len(v),(20000,len(v)))].mean(1);return f'{v.mean():+.5f} [{np.quantile(b,.025):+.5f}, {np.quantile(b,.975):+.5f}]'
P=(('V','X'),('Q0','R'),('X','R'),('V','R'),('O','X'),('T','X'))
d=lambda a,b,k,i,j:(S[a][k][i:min(j,E[k]),0]-S[b][k][i:min(j,E[k]),0]).mean()
print('alignment check: given tokens = steps + 1?',{(len(R['R'][k]['gen'])-len(S['R'][k])) for k in K})
for a,b in P:
    print(f'{a} - {b}: thinking',f([d(a,b,k,0,1<<30) for k in K]),'|',' | '.join(f'{t} '+f([d(a,b,k,0,1<<30) for k in K if TK[k]==t]) for t in('math','zebra')))
    print('     ',' | '.join(f'{n} '+f([d(a,b,k,i,j) for k in K if E[k]>i+64]) for n,i,j in(('0-4K',0,4096),('4-10.5K',4096,10500),('11.4K on',11400,1<<30))))
    print('      log p(</think>) at its place',f([S[a][k][E[k],1]-S[b][k][E[k],1] for k in K]),'| sum of p(</think>) before it',f([np.exp(S[a][k][:E[k],1]).sum()-np.exp(S[b][k][:E[k],1]).sum() for k in K]))
