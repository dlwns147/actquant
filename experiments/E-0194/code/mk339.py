"""mk339.py [dry] (host; step 339): the damage of the starting codes inside one engine. From q179ku8G (C8; not changed): the same 100 items, prompts, seeds 3180000 + i, stop at 10,881 new tokens, dummy table
(never reached), with a row's state and KV coded or exact:
   q179kvC8  state 8 bit fill, KV 4 bit (= q179ku8G)          q179kvZ4  state FP32 exact, KV 4 bit
   q179kvE8  state 8 bit fill, KV BF16 exact                  q179kvEE  state FP32 exact, KV BF16 exact
 meta.x (+ sched exact, wr 'each') = exact state (exact300.py); meta.xkv = exact KV (xkv339.py); 'ledger_state' as the driver asks of exact rows. 34 slots in all four (the same batches)
 smoke: s339 = 8 rows, two of each kind, mixed, 4 slots (slots change kind), 300 to 700 new tokens; s339o = s339c = two C8 rows in 2 slots (old program / new program: same tokens)
A spec on file is never written over"""
import json, sys

P = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
KINDS = dict(EE=(True, True), E8=(False, True), Z4=(True, False), C8=(False, False))      # exact state, exact KV
SLOTS = 34


def row(x, k, n=None):
    """x = a row of q179ku8G; -> the same row as kind k"""
    es, ek = KINDS[k]
    m = dict(x['meta'])
    assert m['wr'] == 'fill' and m['tab'] == [[20480, {'l': [['V', 0, 1, 3]]}]] and x['sched'] == [[1, ['rsr']]] and not m.get('x')
    m.update(arm='d79kv' + k, label='step339', by=f'step 339: state {"FP32 exact" if es else "8 bit fill"}, KV {"BF16 exact" if ek else "4 bit"}; no cut')
    y = dict(x, rid=x['rid'].replace('79ku8G', '79kv' + k), meta=m)
    assert y['rid'] != x['rid']
    if es:
        m.update(x=True, exact=1, wr='each')
        y['sched'] = [[1, ['exact']]]
    if ek:
        m['xkv'] = True
    if n is not None:
        y['n_end'] = n
        m['last'] = len(x['prompt_ids']) + n
        del m['len0']      # the order of the spec
    assert m['last'] < 20480
    return y


def specs(D):
    X = D['rows']
    head = dict({q: v for q, v in D.items() if q != 'rows'}, ledger_state=D['pb'])
    out = {f'q179kv{k}': dict(head, mf=SLOTS, rows=[row(x, k) for x in X]) for k in KINDS}
    order = ('EE', 'E8', 'Z4', 'C8', 'C8', 'Z4', 'E8', 'EE')
    ends = (320, 400, 480, 560, 600, 360, 700, 440)
    out['s339'] = dict(head, mf=4, rows=[row(x, k, n) for x, k, n in zip(X, order, ends)])
    two = [row(x, 'C8', n) for x, n in zip(X[:2], (400, 400))]
    out['s339o'] = dict(head, mf=2, rows=two)
    out['s339c'] = dict(head, mf=2, rows=two)
    return out


if __name__ == '__main__':
    D = json.load(open(P + 'q179ku8G.json'))
    for n, s in specs(D).items():
        if sys.argv[1:] != ['dry']:
            json.dump(s, open(P + n + '.json', 'x'))
        print(n, len(s['rows']), 'rows,', s['mf'], 'slots, exact state / KV rows', sum(bool(x['meta'].get('x')) for x in s['rows']), sum(bool(x['meta'].get('xkv')) for x in s['rows']))
