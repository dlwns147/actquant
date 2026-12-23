"""mk194c.py: step 1c. The forced texts of step 1 (g_EX, g_LUa) with the answer box opened at once after </think> (as step 1b), 64 tokens: no truncation, no room to reason"""
import json
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop'
s=json.load(open(f'{B}/E-0193/specs/b_F3.json'))['rows'][0]['hist'];s=s[len(s)-s[::-1].index(248069)+1:];print('opened box tokens',s)
for a in('EX','LUa'):
    J=json.load(open(f'{B}/E-0191/specs/g_{a}.json'))
    for x in J['rows']: assert x['hist'][-2:]==[248069,271] and x['t_b']==len(x['hist']) and not x['actions'],(x['rid'],x['hist'][-3:],x['t_b'],len(x['hist']));x['hist']=x['hist']+s;x['t_b']=len(x['hist']);x['n_end']=x['t_b']+64
    json.dump(J,open(f'{B}/E-0191/specs/gb_{a}.json','w'));print(a,len(J['rows']),J['rows'][0]['sched'],J['rows'][0]['t_b'],[k for k in J['rows'][0]])
