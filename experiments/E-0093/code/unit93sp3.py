"""E-0093 step 12 unit check (CPU or GPU): the 3-bit bit-plane layout of engine93sp3 holds exactly the codes of the 10-per-word layout
(engine93x pack_words, engine93sp2). Random codes 0..7 for K blocks (8, dk, 128) and V tokens (T, 8, dv) at every kept width used,
packed both ways and unpacked: codes bitwise equal to the input; word counts as kvlayout.words.  python unit93sp3.py [cpu|cuda] <out.json>"""
import json, sys
import torch
import engine93sp3 as SP3, kvlayout as KL
from engine93x import pack_words
dev = sys.argv[1]; g = torch.Generator(device=dev).manual_seed(93); res = []
for d in (128, 112, 96, 80, 64, 48, 32, 16):
    for b in (2, 3, 4, 8):
        qk = torch.randint(0, 1 << b, (2, 8, d, 128), generator=g, device=dev, dtype=torch.int32)
        qv = torch.randint(0, 1 << b, (64, 8, d), generator=g, device=dev, dtype=torch.int32)
        wk3, wv3 = SP3.packc(qk, b, 128), SP3.packc(qv, b, d)
        wk2, wv2 = pack_words(qk, b, -(-128 // (32 // b))), pack_words(qv, b, -(-d // (32 // b)))
        r = dict(d=d, b=b, k_words_sp3=wk3.shape[-1], k_words_sp2=wk2.shape[-1], v_words_sp3=wv3.shape[-1], v_words_sp2=wv2.shape[-1],
                 k_codes_equal=bool(torch.equal(SP3.unpackc(wk3, b, 128), qk) and torch.equal(SP3.unpack_words(wk2, b, 128), qk)),
                 v_codes_equal=bool(torch.equal(SP3.unpackc(wv3, b, d), qv) and torch.equal(SP3.unpack_words(wv2, b, d), qv)),
                 words_match_kvlayout=wk3.shape[-1] == KL.words(128, b) and wv3.shape[-1] == KL.words(d, b) and wk2.shape[-1] == KL.words(128, b, 'sp2') and wv2.shape[-1] == KL.words(d, b, 'sp2'))
        res.append(r)
ok = all(r['k_codes_equal'] and r['v_codes_equal'] and r['words_match_kvlayout'] for r in res)
json.dump(dict(device=dev, all_ok=ok, per=res), open(sys.argv[2], 'w'), indent=1)
print('unit93sp3', dev, 'all_ok', ok, [(r['d'], r['b'], r['k_words_sp3'], r['v_words_sp3']) for r in res if r['b'] == 3])
