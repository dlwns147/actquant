"""mk138h.py (host) KK...: step 138, a part of 45-46 rows does not fit a 44 GB L40S while prompts are read: halves a / b (every second row), the same in every arm: bd38ARM_KKa, bd38ARM_KKb. ARMS from argv[1] (letters)"""
import json,sys
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a in sys.argv[1]:
    for k in sys.argv[2:]:
        d=json.load(open(S+f'bd38{a}_{k}.json'));r=d['rows'];n=0
        for h,i in(('a',0),('b',1)): json.dump(dict(d,rows=r[i::2]),open(S+f'bd38{a}_{k}{h}.json','w'));n+=len(r[i::2])
        assert n==len(r)
