"""bound of the missing first-token penalty: usage tv.py OUT"""
import json, glob, sys
F = {}; [F.update(json.load(open(f))) for f in glob.glob(sys.argv[1] + '/z_?.tmp.first.json')]; F = {k: v for k, v in F.items() if k[:2] == 'Z2'}
t = [sum(abs(a.get(i, 0) - b.get(i, 0)) for i in set(a) | set(b)) / 2 for a, b in F.values()]; print(len(t), 'texts; TV mean', sum(t) / len(t), '| bound on 256 texts, points', 100 * sum(t) / 256)
