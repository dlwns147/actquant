"""E-0117 byte ledger for the simultaneous demotion actions, on the E-0116 Ledger conventions (bytes116.Ledger, imported unchanged; model
constants = E-0111 reservation.json 'model': per_tok[b] = codes + fp16 scale/min per g128 group, fp32_state = 24 GDN layers x 32 heads x 128 x 128 x 4).
Actions (one candidate = state head h + one K block set S of one attention layer):
  state head fp32 -> int8 : codes 128 x 128 x 4 B -> 128 x 128 x 1 B; codec metadata = fp16 scale + fp16 min per v column (group = the 128 k entries)
  K block b -> b-1 (x3)   : one 128-token K group of one layer, 4 kv heads x 256 channels; codes drop 1 bit per value; the per-channel fp16
                            scale + min of the group stays (one pair per channel per group at any width) -> metadata change 0.
usage: python bytes117.py <reservation.json> <out.json>"""
import json, sys
from bytes116 import Ledger, NL, NKV, D

NGDN, HV, DK, DV = 24, 32, 128, 128


def state_head(L):
    fp32 = L.fixed - 1179648                       # ledger fp32 state (conv state excluded)
    per_head = fp32 // (NGDN * HV)
    assert per_head == DK * DV * 4
    codes_int8 = DK * DV * 1
    meta = DV * 2 * 2
    return dict(fp32=per_head, int8_codes=codes_int8, meta_added=meta, raw_returned=per_head - codes_int8, net_returned=per_head - codes_int8 - meta)


def k_block(L, b):
    # per-token K+V bytes of all layers at width b, from the ledger, minus scales -> codes per token per layer per K
    scale = NL * NKV * D * 4 // 128 + NL * NKV * 4 * (D // 128)
    if b in L.PT and (b - 1) in L.PT:
        dcodes_tok = (L.PT[b] - L.PT[b - 1]) // (NL * 2)  # K only, one layer, 1 bit less
        assert L.PT[b] - scale == NL * NKV * D * 2 * b // 8
    else:
        dcodes_tok = NKV * D // 8
    assert dcodes_tok == NKV * D // 8
    return dict(per_block_raw=128 * dcodes_tok, meta_change=0, src='ledger per_tok difference' if (b - 1) in L.PT else 'formula (b-1 not in ledger)')


def candidate(L, b, nblk=3):
    s = state_head(L); k = k_block(L, b)
    raw = s['raw_returned'] + nblk * k['per_block_raw']
    return dict(base_bits=b, state=s, k=k, raw_codes_returned=raw, net_returned=raw - s['meta_added'], target=98304, raw_matches=raw == 98304)


if __name__ == '__main__':
    L = Ledger(json.load(open(sys.argv[1]))['model'])
    J = {f'KV{b}': candidate(L, b) for b in (3, 2)}
    J['conventions'] = __doc__.split('usage:')[0]
    json.dump(J, open(sys.argv[2], 'w'), indent=1)
    for b in (3, 2): print(f'KV{b}', json.dumps(J[f'KV{b}']))
