"""E-0128 p1 lookup128: (M, L, B) -> the archive point with min f1 s.t. total <= M / B, total = f3 + RING + up128(L) f2 + QRING + STAGE (enc128 ledger = plan124's).
usage: python3 lookup128.py <archive dir | iter json> [--res reservation.json] [--M 96,128,160,192] [--L 4096,8192,16384] [--B 1]
as module: pick(points, M_mb, L, B) -> dict or None"""
import argparse, glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E


def load(path):
    f = path if path.endswith('.json') else max(glob.glob(f'{path}/iter_*.json'), key=lambda p: int(re.findall(r'iter_(\d+)', p)[0]))
    return json.load(open(f)), f


def total(p, L): return p['f3'] + E.RING + E.up(L) * p['f2'] + E.QRING + E.STAGE


def pick(points, M_mb, L, B=1):
    cap = M_mb * 1e6 / B
    ok = [p for p in points if p.get('f1') is not None and total(p, L) <= cap]
    if not ok: return None
    p = min(ok, key=lambda q: q['f1']); kv = E.RING + E.up(L) * p['f2']
    return dict(p, total=total(p, L), kv_bytes=kv, state_bytes=p['f3'], fixed=E.QRING + E.STAGE, slack=cap - total(p, L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('archive'); ap.add_argument('--res', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reservation.json'))
    ap.add_argument('--M', default='96,128,160,192'); ap.add_argument('--L', default='4096,8192,16384'); ap.add_argument('--B', default='1')
    a = ap.parse_args(); E.set_ring(a.res); d, f = load(a.archive); pts = d['points']
    print(f'archive {f}: {len(pts)} measured points, {len(d["front"])} on the front, hv {d["hv"]:.5f}')
    print('| M MB | L | B | f1 (last512 JSD x1e3) | KV MB | state MB | fixed MB | total MB | KV avg bits (K / V) | state widths (fp32/16/8/6/4/2 groups of 96) | pid |'); print('|' + '---|' * 11)
    for B in map(int, a.B.split(',')):
        for M in map(float, a.M.split(',')):
            for L in map(int, a.L.split(',')):
                r = pick(pts, M, L, B)
                if r is None: print(f'| {M:g} | {L} | {B} | infeasible | | | | | | | |'); continue
                x = r['x']; kb = [E.KVB[v] for v in x[0:16:2]]; vb = [E.KVB[v] for v in x[1:16:2]]; h = [int(sum(1 for v in x[16:] if v == i)) for i in range(6)]
                print(f"| {M:g} | {L} | {B} | {r['f1'] * 1e3:.4f} | {r['kv_bytes'] / 1e6:.2f} | {r['state_bytes'] / 1e6:.2f} | {r['fixed'] / 1e6:.2f} | {r['total'] / 1e6:.2f} | {sum(kb) / 8:.2f} / {sum(vb) / 8:.2f} | {'/'.join(map(str, h))} | {r['pid']} |")
