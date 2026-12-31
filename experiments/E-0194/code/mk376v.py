"""mk376v.py (host): step 376 goes on. Its frozen rule was met 01-01 02:20 (X - Op holds 0 in all four cells: -2.5, +4.75, 0.0, -0.5; pooled +0.44 [-2.31, 3.12], pool376.py): dither, read-shaped rounding and write correction LEAVE the method; the method's state code is the rivals' plain one (nearest, PW, every write). So arm Op is OUR METHOD's row in the main table and is measured in the cells it lacks, 16K .50 and .60 first, then .70 / .80. Read by g376.py, lead Op, rivals N,A,H,I at .50, T,F,E,W (or N,F,H,I where the program changes nothing) and B elsewhere; lead told only with every simultaneous lower end above 0. X's rows stay on file as the ablation.
Forecast (lead), before output: 16K .50 Op 60, passes all four; 16K .60 no lead over the 5-bit form"""
import json,joint371
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for c in('v50','v60','r70','u70','v70','r80','u80','v80'):
    for k in '01':
        a,b=f'{c}X',f'{c}Op';J=json.load(open(P+f'q179{a}{k}.json'));assert J['driver']=='joint187' and J['cmp']=='U8z' and J['mid']==[[f'V178w{w}',f'U{w}z'] for w in(6,4,3,2)];J.update(driver='joint371',cmp='U8o',mid=joint371.MID)
        for r in J['rows']: assert r['rid'].count('79'+a)==1,r['rid'];r['rid']=r['rid'].replace('79'+a,'79'+b);r['meta'].update(label='step376',arm='d79'+b)
        json.dump(J,open(P+f'q179{b}{k}.json','x'));print(b+k,len(J['rows']),J['rows'][0]['rid'])
