"""read423k.py (step 423, BESIDE the frozen verdict, asked by p207; written 01-02 03:08 before any pair was read): D, Dc, E of read423c.py on KOR-Bench logic at .50, the three length classes pooled by their texts. Answers (step 409): Og - H +2.9 [-1.9, 7.9] (not shown), Og - A +5.8 [0.7, 11.1]."""
import numpy as np,read423c as R
for B,a in(('H',2.9),('A',5.8)):
    for n in('Og',B):
        R.MEM['kp'+n]={(c,)+k:v for c in('kp4','kp8','kp6') for k,v in R.arm(c+n).items()}
        for v in R.MEM['kp'+n].values(): v['task']='kor'
    R.show(f'KOR Og - {B}',('kp',),'Og',B,a,(None,))
