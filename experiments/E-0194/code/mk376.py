"""mk376.py (host): step 376 (owed 57, p180): MAIN TABLE, arm Op = arm X's cuts, widths, tokens, caps, prompts, seeds on the PM-KVQ rivals' own state code (joint371: nearest, PW, every write; no dither, no read-shaped rounding, no write correction). q179{r,u}{50,60}Op{0,1} from q179{r,u}{50,60}X{0,1}; k371.sh; graded by ga376.sh
FROZEN 12-31 23:4x before any output, read by g376.py with lead Op against N,A,H,I (at .60 against the new forms T,F,E,W where step 368 has them): the lead of the main table is credited to ALLOCATION in a cell only where Op itself passes that cell's rule (every simultaneous lower end above 0). X - Op told with its interval = size of our state code in answers; if its interval holds 0 in all four cells and the pooled one too, the dither, the read-shaped rounding and the write correction leave the method (simpler, same answers).
Forecast (lead): X - Op +1 to +4 a cell; Op passes both .50 cells, neither .60 cell"""
import json,joint371
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for c in('r50','u50','r60','u60'):
    for k in '01':
        a,b=f'{c}X',f'{c}Op';J=json.load(open(P+f'q179{a}{k}.json'));assert J['driver']=='joint187' and J['cmp']=='U8z' and J['mid']==[[f'V178w{w}',f'U{w}z'] for w in(6,4,3,2)];J.update(driver='joint371',cmp='U8o',mid=joint371.MID)
        for r in J['rows']: assert r['rid'].count('79'+a)==1,r['rid'];r['rid']=r['rid'].replace('79'+a,'79'+b);r['meta'].update(label='step376',arm='d79'+b)
        json.dump(J,open(P+f'q179{b}{k}.json','x'));print(b+k,len(J['rows']),J['rows'][0]['rid'])
