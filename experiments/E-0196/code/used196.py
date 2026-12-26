"""ids of MATH train problems seen in ANY json / jsonl of this project (E-0194's freshmath194_v1.py scan, rerun today), pure pool listings left out. usage used196.py OUT"""
import json, re, os, sys, multiprocessing as mp
RX = '/login2-data/leesangjun/SJ/actquant/rloop/experiments'; DS = '/data-store1/leesangjun/SSD/SJ/actquant_rloop'
PO = json.load(open(f'{RX}/E-0120/results/gs15/items/pool120.json')); P = {x['id'] for x in PO}; BI = {str(x['idx']): x['id'] for x in PO}
A = re.compile(rb'mathtrain\|[a-z_&]+\|\d+'); B = re.compile(rb'"(?:idx|index)": ?"?(3\d{5})\b|\b(?:s2)?m(3\d{5})\b')
def walk(r): return [os.path.join(a, f) for a, _, fs in os.walk(r) for f in fs if f.endswith(('.json', '.jsonl')) and not os.path.islink(os.path.join(a, f))]
def scan(p):
    s = set(); t = b''
    try:
        with open(p, 'rb') as h:
            while 1:
                b = h.read(1 << 24)
                if not b: break
                b = t + b; s |= {x.decode() for x in A.findall(b)} | {BI[y] for x in B.findall(b) for y in ((x[0] or x[1]).decode(),) if y in BI}; t = b[-200:]
    except OSError as e: return p, None
    return p, s
if __name__ == '__main__':
    with mp.Pool(16) as q:
        R = [f'{r0}/{e}' for r0 in (RX, DS) for e in sorted(os.listdir(r0)) if e.startswith('E-') and e != 'E-0196' and os.path.isdir(f'{r0}/{e}')]; fs = [f for l in q.imap_unordered(walk, R) for f in l]; print(len(fs), 'files', flush=True); used = set(); skip = []; bad = []
        for p, s in q.imap_unordered(scan, fs, chunksize=8):
            if s is None: bad.append(p)
            elif re.search('pool|LEFT', os.path.basename(p)) or len(s) > 1500: skip.append((p.split('/')[-1], len(s)))
            else: used |= s
    print('pool', len(P), 'used', len(used), 'of the pool', len(used & P), '| listings left out', skip, '| unreadable', len(bad)); T = {x['id']: x['user'] for x in PO}
    json.dump(dict(used=sorted(used), text={i: T[i] for i in used if i in T}, pool={i: T[i] for i in T}), open(sys.argv[1], 'w')); print('USED DONE')
