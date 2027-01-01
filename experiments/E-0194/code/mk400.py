"""mk400.py [write] (host): step 400 (round i34): is there ROOM for any choice of what is lowered, and is a FALLING state needed once the rival also lowers KV only when needed? Falcon-H1R-7B, counters, everything as mk398.py (100 texts, seeds, 80 slots, state coded once in 9 writes and one KV code in all arms, prompt 7,476 + 14,336 tokens, cap .50)
 Z0  nothing lowered: every state head 8 bit + PW, KV 4 bit to the end, NO cap (above it by design: a ceiling row, no rival)
 F4 F6 F8  state FIXED at GGA+PW's mean 4, 6 bit or plain 8 bit from the first token, KV one unit at a time by our price when the next token does not fit (F5 on file): KV-only lowering on demand, the strongest form of CHARTER D1 (b)
FROZEN 2027-01-01 before output; right % of 720 lines, texts resampled, 95 %
 ROOM: Z0 - G2 upper end < 1.9 = the method's cuts cost less than M, so no score, order or search over the same widths can earn answers here (Qwen: -0.1, +1.0 [-0.2, 2.3]): that lever is closed on both families. >= 1.9 above 0 = score work goes on, on Falcon. Else open
 JOINT: G2 - each of F4 F5 F6 F8 (98.75 %): >= 1.9 over the best with its interval above 0 = letting the state fall earns answers beyond KV-only on demand. Upper end < 1.9 against one of them = the falling state is not needed on this task. Beside it the same inside each one's own reach (texts of G2 cut there): gain only beyond it = reach
Forecast (lead): Z0 - G2 +2, G2 - F4 +1"""
import json,sys,numpy as np;AV,sys.argv=sys.argv,sys.argv[:1];import mk398 as M
S,g,T=M.S,M.g,M.T;D=M.D+'E-0191/specs/';B=json.load(open(D+'an398_G2.json'));st=dict(M.st)
for a in('Z0','F4','F6','F8'):
    mm={};R=[]
    for x in B['rows']:
        P=len(x['prompt_ids'])
        if P not in mm:
            cap=S.full(g,P+T)*1.01 if a=='Z0' else x['cap'];p=S.plan(g,M.QS,P,T,cap,st['8' if a=='Z0' else a[1]]);assert S.check(g,p,P,T,cap)<=0;mm[P]=(cap,{u:p[u] for u in('state','kv','ev','reach')})
            assert a!='Z0' or (not p['ev'] and p['reach']==T and all(e[3]==4 for e in p['kv']) and all(e[2]==8 for e in p['state']))
        R.append(dict(x,cap=mm[P][0],plan=mm[P][1]))
    p=mm[P][1];print(a,len(R),'reach',p['reach'],'KV cuts',len(p['ev']),'first at',p['ev'][0][0] if p['ev'] else None,'mean state bits %.2f'%np.mean([e[2] for e in p['state']]))
    if 'write' in AV: json.dump(dict(B,rows=R),open(D+f'an400_{a}.json','x'))
