"""E-0098 exec_16 throughput bench: fixed MATH workload (E-0090 items + E-0097 new200 + E-0100 short200, first 512 distinct ids,
cap 16,384, E-0100 sampling and seeds), 20-minute window (run98t --window 1200 --no-rows), one GPU per arm.
  python bench98t.py cmds <out_dir>        print the run98t command per (engine, arm) (launch each with x16.sh run <rid> <gpu> "<cmd>")
  python bench98t.py table <out_dir>       tok/s table from <out_dir>/*/timing_*.jsonl vs the D-087 targets
engines: t = engine98t (E93_MF 512, all E98T switches on); j = engine98j kernels and host path (E98T=0) at MF 128 (production slice
size), same scheduler / pool / Tmax, i.e. the engine98j reference on the same workload."""
import glob, json, os, sys

ITEMS = ','.join(['/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json',
                  '/SSD/actquant_rloop/work/rloop/experiments/E-0097/results/items/new200.json', '/SSD/actquant_rloop/E-0100/short200.json'])
ARMS = ['R', 'K2', 'S5', 'K2S5']                     # K4, K2, S5 (U4 + GGA+PW), K2S5
TARGET = dict(R=10000, K2=10000, K=10000, S5=5000, K2S5=5000)


def cmds(out, window=1200):
    r = []
    for eng in ('t', 'j'):
        env = 'E93_MF=512' if eng == 't' else 'E98T=0 E93_MF=128'
        for a in ARMS:
            r.append((f'{eng}-{a}', f'{env} python $E98C/run98t.py --row {a} --name {a} --out {out}/{eng} --items {ITEMS} --n 512 --cap 16384 --window {window} --no-rows'))
    return r


def table(out):
    rows = []
    for f in sorted(glob.glob(f'{out}/*/timing_*.jsonl')):
        eng = os.path.basename(os.path.dirname(f))
        for l in open(f):
            d = json.loads(l)
            rows.append((eng, d['arm'], d['B'], d['MF'], round(d['wall']), d['tok'], round(d['tok_per_s']), TARGET.get(d['arm']), round(d['peak_gib'], 1),
                         d.get('prefill_n'), round(d.get('prefill_s', 0)), d.get('stopped_by_window')))
    print('| engine | arm | B | MF | wall s | tokens | tok/s | target | peak GiB | prefills | prefill s | window stop |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for x in rows: print('| ' + ' | '.join(str(v) for v in x) + ' |')


if __name__ == '__main__':
    if sys.argv[1] == 'cmds':
        for rid, c in cmds(sys.argv[2]): print(rid, '\t', c)
    else: table(sys.argv[2])
