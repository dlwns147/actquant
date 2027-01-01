"""mk399d.py [write] (host; step 399 d, round i33): THE METHOD with its state coded ONCE IN 9 WRITES. Arm Of = arm Og's own tables, tokens, caps, prompts, seeds, 100 slots, plain codec (nearest, no dither, no correction), prompt exact; the write rule is the only difference (program: k399d.sh; its 'each' rows must give Og's tokens, smoke s399d)
Cells: counters .50, .60 (kr1, kr6); 8K .60, 8K .50, 4K .50 (u60, u50, r50; 200 items x 2 seeds), where the older bundle lost -4.5, -3.5, -6.2
FROZEN 2027-01-01 before output; items resampled, 95 %. Once-in-9 coding is PUBLISHED (PACE 2610.29545, LeapQuant 2609.38166, ReplaySSM 2610.13778): a base, never the claim
 CONTENT: counters Of - Og >= 1.9 above 0, and above 0 on lines both wrote, at a cap
 SAFE: the three main cells pooled, Of - Og: lower end > -3; puzzles pooled told beside
 ADOPT as the method's state code: CONTENT at one cap or more, and SAFE. NOT ADOPTED: puzzles pooled <= -3 with the upper end < 0, or counters upper end < 1.9 at both caps. Else open, told so, no more samples
 told beside: ended, right among both ended, where puzzles fall behind (before the first cut or after). Until the rivals carry the same rule (question 4) no gain of Of is credited to allocation
Forecast (lead): counters +2.5 / +2.5; main pooled -1, puzzles -4"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';G=json.load(open(P+'q179kd1G.json'))
def conv(cell,k=''):
    D=json.load(open(f'{P}q179{cell}Og{k}.json'));assert D['driver']=='joint371' and D['cmp']=='U8o';D.update(driver='joint300',k0=G['k0'])
    for y in D['rows']:
        m=y['meta'];assert y['rid'].count('79'+cell+'Og')==1 and all(set(e)<={'m','l'} for _,e in m['tab']);y['rid']=y['rid'].replace('79'+cell+'Og','79'+cell+'Of')
        m.update(tab=[[n,{**({'v':[[w,8,h] for w,h in e['m']]} if 'm' in e else {}),**({'l':e['l']} if 'l' in e else {})}] for n,e in m['tab']],wr='fill',phase='fold',arm='d79'+cell+'Of',label='step399d',by='step 399 d: Og, state coded once in 9 writes')
    return D
if __name__=='__main__':
    S={f'q179{c}Of{k}':conv(c,k) for c,K in(('kr1',('',)),('kr6',('',)),('u60','01'),('u50','01'),('r50','01')) for k in K}
    d=conv('kr1');R=json.loads(json.dumps(d['rows'][:4]))
    for i,(y,n) in enumerate(zip(R,(3000,2600,2800,3000))):
        y['n_end']=n;y['meta']['last']=len(y['prompt_ids'])+n;y['meta'].pop('len0',None)
        if i<2: y['meta']['wr']='each'
    S['s399d']=dict(d,rows=R,mf=4)
    for n,s in S.items():
        print(n,len(s['rows']),s['rows'][0]['rid'],len(s['rows'][0]['meta']['tab']));'write' in sys.argv and json.dump(s,open(P+n+'.json','x'))
