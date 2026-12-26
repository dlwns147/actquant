"""step 5 reading: usage rd5.py QTOPICS_OUT OUT TOK [FR]"""
import os
here = os.path.dirname(os.path.abspath(__file__)); src = open(here + '/rd195.py').read(); s = src[src.index('import json'):src.index("print('\\n== step 1')")]; a = "for p in ('a_[0-9][0-9]',"; assert s.count(a) == 1; exec(s.replace(a, a + " 's32_?',"))
print('== step 5')
show('STATE FP32 until the cut: mean(T) - mean(R)', lambda a, b, c, d: (a + b - c - d) / 2, 'T1', 'T2', 'R1', 'R2'); show('  T1 - R1', lambda a, b: a - b, 'T1', 'R1'); show('  T2 - R2', lambda a, b: a - b, 'T2', 'R2')
show('REST OF THE PATH: Z2 - mean(T)', lambda z, a, b: z - (a + b) / 2, 'Z2', 'T1', 'T2'); show('mean(Z2, Z3, old Z) - mean(T)', lambda z, y, o, a, b: (z + y + o) / 3 - (a + b) / 2, 'Z2', 'Z3', 'oldZ', 'T1', 'T2'); show('RESTART Z2 - mean(R)', lambda z, a, b: z - (a + b) / 2, 'Z2', 'R1', 'R2')
print('END')
