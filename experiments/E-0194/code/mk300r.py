"""mk300r.py (host, numpy; step 300): specs of the KV-only rivals with the state written by FILL (joint300n.py / joint300h.py, run by k300r.sh). A spec on file is never written over.
 q179t69FNH | FNK  from q179t69NH | NK (PM-KVQ 4 > 3 > 2, plain 8-bit state), q179t69FHH | FHK from q179t69HH | HK (GGA + PW mean 5): same items, prompts, seeds, sampler, plan, ladder
                   only: cap M lower by 3,840 B (charged as ours), blocks nb = those that fit under it beside the same state bytes, meta.wr = 'fill'
 s300rn | rh       smoke (8 rows in 8 slots, 640 to 900 new tokens, a cap of 60 blocks so that layers go down during generation) under fill, and s300rnv | rhv = the same rows on the present path (joint184 / joint214)
--dry writes nothing"""
import json, sys, ledger214 as L, mk179 as K9

CNT = 768 * (1 + 4)
ARMS = dict(n=('joint184', 'joint300n', 'N'), h=('joint214', 'joint300h', 'H'))
DRY = '--dry' in sys.argv


def read(n):
    return json.load(open(f'{K9.SP}/{n}.json'))


def state_of(m):
    return m.get('state', L.UB)


def write(name, d):
    f = f'{K9.SP}/{name}.json'
    import os
    if os.path.exists(f):
        assert json.load(open(f)) == d, (f, 'is on file with other content: not written')
        return print(f, 'is on file, the same')
    if not DRY:
        json.dump(d, open(f, 'x'))
    print(f, 'dry' if DRY else 'written')


def main():
    for a, (old, new, t) in ARMS.items():
        for c in 'HK':
            D = read(f'q179t69{t}{c}')
            assert D['driver'] == old and D['codec'] == 'nearest', D['driver']
            rows = []
            for x in D['rows']:
                m = x['meta']
                st = state_of(m)
                assert m['j'] == 'PMK' and st == D['ledger_state'] and L.nbp(m['M'], st) == m['pmk']['nb'] and f'79t69{t}{c}' in x['rid'], x['rid']
                M = m['M'] - CNT
                me = dict(m, M=M, pmk=dict(m['pmk'], nb=L.nbp(M, st)), wr='fill', label='step300', arm=m['arm'].replace(f'79t69{t}{c}', f'79t69F{t}{c}'), by='step 300: rival with fill')
                rid = x['rid'].replace(f'79t69{t}{c}', f'79t69F{t}{c}')
                assert me['arm'] != m['arm'] and rid != x['rid']
                rows.append(dict(x, rid=rid, meta=me))
            nb = [r['meta']['pmk']['nb'] for r in rows]
            same = sum(r['meta']['pmk']['nb'] == x['meta']['pmk']['nb'] for r, x in zip(rows, D['rows']))
            print(f'q179t69F{t}{c}: {len(rows)} rows, {D["mf"]} slots, cap = the source\'s minus {CNT} B, blocks {min(nb)} to {max(nb)} (as the source in {same} rows)')
            write(f'q179t69F{t}{c}', dict({k: v for k, v in D.items() if k != 'rows'}, driver=new, rows=rows))
        # smoke
        D = read(f'q179t69{t}H')
        rows = []
        for i, x in enumerate(D['rows'][:8]):
            m = x['meta']
            p, n_end, st = len(x['prompt_ids']), [900, 700, 640, 800][i % 4], state_of(m)
            nb = 60
            M = st + L.WIN + L.T1 + nb * 8 * L.PQ[2]
            assert L.nbp(M, st) == nb
            me = dict(m, M=M, pmk=dict(m['pmk'], nb=nb), label='step300', by='step 300 smoke of the rivals', len0=1000 - i)
            if 'last' in me:
                me['last'] = p + n_end
            rows.append(dict(x, n_end=n_end, meta=me))
        head = {k: v for k, v in D.items() if k != 'rows'}
        W = [L.walk(x, len(x['prompt_ids']) + x['n_end']) for x in rows]
        first, end = W[0][len(rows[0]['prompt_ids']) + 1][1], W[0][max(W[0])][1]
        assert first != end, ('no layer goes down during generation', first, end)
        print(f's300r{a}: {len(rows)} rows, prompt {len(rows[0]["prompt_ids"])}, KV bits a layer at the first new token {first}, at the end {end}')
        write(f's300r{a}', dict(head, driver=new, mf=8, rows=[dict(r, meta=dict(r['meta'], wr='fill')) for r in rows]))
        write(f's300r{a}v', dict(head, mf=8, rows=rows))


if __name__ == '__main__':
    main()
