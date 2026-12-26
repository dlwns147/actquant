"""chk3.py K..: H3 batches: every stored block 3 bit, ledger = formula"""
import sys, json, numpy as np, mk198 as K
for k in sys.argv[1:]:
    q = np.load(K.O + f'H3_{k}.jsonl.j107.npz'); led, n2 = q['ledger'], q['n2l']
    for r, x in enumerate(json.load(open(K.S + f'H3_{k}.json'))['rows']): n = np.arange(len(x['prompt_ids']) + 1, int(q['last'][r]) + 1); assert (n2[r][:, n] == 0).all() and (led[r, n] == K.PB + K.WIN + np.maximum(0, (n - 128) // 128) * K.B3).all(), x['rid']
    print('H3', k, 'PASS')
