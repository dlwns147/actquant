"""adds to used196.json the ids of the project's own lists of USED items that used196.py left out as 'listings' (used169, used172, strata118, sets162, class162). usage add196.py IN OUT DS"""
import json, re, sys, subprocess
A = re.compile(r'mathtrain\|[a-z_&]+\|\d+'); V = json.load(open(sys.argv[1])); u = set(V['used']); n0 = len(u); fs = []
for d in ('E-0118', 'E-0162', 'E-0163', 'E-0169', 'E-0172'): fs += subprocess.run(['find', f'{sys.argv[3]}/{d}', f'/login2-data/leesangjun/SJ/actquant/rloop/experiments/{d}', '-regex', r'.*/\(used169\|used172\|strata118\|sets162\|class162_items\)\.json'], capture_output=True, text=True).stdout.split()
for f in fs: u |= set(A.findall(open(f).read()))
P = V['pool']; json.dump(dict(used=sorted(u), text={i: P[i] for i in u if i in P}, pool=P), open(sys.argv[2], 'w')); print('used lists', len(fs), 'ids', n0, '->', len(u)); assert len(fs) >= 4
