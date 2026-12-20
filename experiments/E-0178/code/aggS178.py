"""aggregate B2 per-trace S -> {"S":[24]} (mean over traces). usage: aggS178.py OUTJSON DIR k1,k2,..."""
import sys, json, numpy as np
o, d, ks = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
S = np.mean([json.load(open(f'{d}/b2_t{k}.json'))['S'] for k in ks], 0); json.dump(dict(S=S.tolist(), traces=ks), open(o, 'w'))
