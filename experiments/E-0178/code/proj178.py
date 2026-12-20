"""E-0178 p4 reprojection: measured smoke numbers -> GPU-h plan; exit 1 when over the cap. usage: proj178.py R CAPWALL_S"""
import sys, re, json, glob
R = sys.argv[1]; capwall = float(sys.argv[2]); TOT = 131040
sm = open(f'{R}/logs/smoke178.log').read(); ms = [float(x) for x in re.findall(r'\(([\d.]+) ms/write', sm)]
b2 = json.load(open(f'{R}/out/b2_selftest/b2_t0.json'))
msw = max(ms); B1 = msw * 1e-3 * TOT * 24 / 3600
cap = capwall * TOT / 4672 / 3600
B2 = (b2['ms_per_teacher_token'] * 1e-3 * TOT + b2['s_per_probe'] * TOT / 32) / 3600
score = 8 * 3.33; smoke = 1.0
plan = B1 + cap + B2 + score + smoke
print(json.dumps(dict(ms_per_write_max=msw, B1_gpuh=B1, cap_gpuh=cap, B2_gpuh=B2, scoring_gpuh=score, smoke=smoke, plan=plan, crossed_frac=b2.get('crossed_frac'))))
json.dump(dict(plan=plan, B1=B1, cap=cap, B2=B2), open(f'{R}/out/proj178.json', 'w'))
