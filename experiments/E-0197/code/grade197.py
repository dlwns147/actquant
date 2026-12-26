"""grade197.py ARM (container): natural texts and forced answers graded by step 115's own text (score106.py's grade block, final194.grade), only paths and names replaced -> E-0197/out/results"""
import os, sys, types
H = os.path.dirname(os.path.abspath(__file__)); L = os.path.join(H, '..', '..', 'E-0194', 'code'); sys.path.append(L)
def rep(s, P):
    for a, b in P: assert a in s, a; s = s.replace(a, b)
    return s
f = types.ModuleType('final194'); exec(rep(open(L + '/final194.py').read(), [("{B}/E-0194/b", "{B}/E-0197/out"), ("yield json.loads(l[:i]+l[e:])", "r=json.loads(l[:i]+l[e:]);yield from ([] if '#pad' in r['rid'] else [r])")]), f.__dict__); sys.modules['final194'] = f
s = open(L + '/score106.py').read(); s = s[:s.index("if cmd=='check':")] + s[s.index("if cmd=='grade':"):s.index("assert cmd=='read',__doc__")]
s = rep(s, [("if os.path.exists(p+'E-0194/b/results')", "if os.path.exists(p+'E-0197/out/results')"), ("od=A+'E-0194/b/results/'", "od=A+'E-0197/out/results/'"), ("ORD=('ST','SP','KO','JS','JP','PO','JA','KF')", "ORD=('PF','PE','AL')"), ("E-0191/specs/d106_{a}_*", "E-0197/specs/f_{a}_[0-9]*"), ("f'd6{a}_{k:02d}'", "f'{a}_{k:02d}'"), ("range(8)", "range(7)"), ("([f'e35_d6{a}'] if os.path.exists(A+f'E-0191/specs/e35_d6{a}.json') else [])", "e35"), ("[f'e35_d6{a}'] if f'e35_d6{a}' in need else []", "e35"), ("sp=sorted(", "e35=sorted(os.path.basename(f)[:-5] for f in glob.glob(A+f'E-0197/specs/e35_{a}_[0-9]*.json'));sp=sorted("), ("need=[", "need=[] if a=='AL' else ["), ("    grade('d6'+a", "    a=='AL' or grade('d6'+a"), ("for k,x in S.items():", "for k,x in S.items():\n                if '#pad' in k: continue"), ("E-0194/b/{", "E-0197/out/{"), ("grade('d6'+a", "grade(a"), (",634)", ",410)"), ("d106_forced", "forced_{0}".format(sys.argv[1])), ("d106", "f_")])
assert 'E-0191' not in s and 'E-0194/b' not in s; sys.argv = ['grade', 'grade', sys.argv[1]]; exec(s, {'__name__': 'm', '__file__': __file__})
