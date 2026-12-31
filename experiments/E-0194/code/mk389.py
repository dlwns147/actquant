"""mk389.py [write] (host): step 389: IS Og's 62.0 AT 8K .50 A LUCKY DRAW? Steps 383, 385, 386 all compare with the SAME two samples of Og; the five other arms there stand at 52.8 to 57.0, so one lucky draw of Og would make every one of those gaps at once. Arm Ov = Og, table for table, with new sampling seeds (seed + 5,000,000), same 200 items x 2: q179u50Ov{0,1}
FROZEN 01-01 05:3x before output. (1) Og told from now on as the mean of the four samples. (2) 'our exchange rate earns answers' is kept only if it holds WITHOUT the old 8K sample: Ov - Oq and Ov - Oh at 8K together with Og - Oq and Og - Oh at 16K (step 386, r5118 on; Og there is another draw): pooled point >= 3 and 95 % interval above 0, for each of the two. One of the two only = told as one-sided. (3) step 383 read again the same way: Ov - Op at 8K with Og - Op at 16K; interval holding 0 = the published head cost is told as no worse than ours, not as better (simpler, still taken)
Forecast (lead): Ov 58 to 60"""
import json,sys,mk179 as K9
for k in '01':
    D=json.load(open(f'{K9.SP}/q179u50Og{k}.json'))
    for x in D['rows']:
        assert x['rid'].count('79u50Og')==1;x['rid']=x['rid'].replace('79u50Og','79u50Ov');x['seed']=int(x['seed'])+5000000;x['meta'].update(arm='d79u50Ov',label='step389')
    print(k,len(D['rows']),D['rows'][0]['rid'],D['rows'][0]['seed'],len({x['seed'] for x in D['rows']}))
    if 'write' in sys.argv: json.dump(D,open(f'{K9.SP}/q179u50Ov{k}.json','x'))
