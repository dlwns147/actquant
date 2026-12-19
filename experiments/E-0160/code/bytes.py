"""E-0160 p1 step 4: what a packed store holds, from the array sizes of the repaired code, beside the papers' formulas. 768 heads (24 GDN layers x 32), d_k = d_v = 128, 16,384 values per head.
STEP: plan_STEP579 widths; arrays of fq125 / the repository fit: codes b bits, fp16 row factors r [d_k] (2-bit: [d_k, d_v/32]) and column factors c [d_v], fp16 pivots, PW queue (fq125 _queue arrays:
uint8 P [M, d_k], uint8 V [M, d_v], fp32 scale per vector, M = 8) kept for EVERY head (E-0128 formula, pivots not exempt) and 96 B per model for counters.
PACE-4/8: lo head: 4-bit codes, per (group of 32 key rows, value column) a scale and a 4-bit integer zero point; hi head (8 per layer): 8-bit codes, 8-bit zero point; scale dtype fp32 / fp16 / bf16;
INT8 write buffer d_P = 8: per buffered token one k (shared by 2 value heads), one v, per rounded vector a 16-bit scale, 32 bits g / beta (schedule.buffer_bits_per_value, buffer 'kv')."""
import torch, json
D = 128; VAL = D * D; NH = 768
d = torch.load('/SSD/actquant_rloop/E-0156/planfiles/plan_STEP579.pt'); keys = sorted(d['plan'])
bits = torch.cat([d['plan'][k][0] for k in keys]).tolist(); assert len(bits) == NH
from collections import Counter; cnt = Counter(bits)
def hb(b):
    if b == 16: return 2 * VAL
    return b * VAL // 8 + 2 * D + (2 * VAL // 32 if b == 2 else 2 * D)      # codes + fp16 r (2 bit: r per 32 value columns) + fp16 c
body = sum(hb(b) for b in bits); M = 8; queue_head = M * D + M * D + 2 * M * 4; qtot = queue_head * NH; side = 96
step = dict(widths=dict(cnt), codes_and_side_B=body, pw_queue_B_per_head=queue_head, pw_queue_B=qtot, counters_B=side, total_B=body + qtot + side, bits_per_value=(body + qtot + side) * 8 / (NH * VAL),
            paper_value_bits_per_value=5.790, no_queue_B=body, no_queue_bits_per_value=body * 8 / (NH * VAL))
def pace(scale_bytes, zp_lo_bits=4, zp_hi_bits=8, buf_scale_bits=16):
    groups = (D // 32) * D                                        # per head: 4 groups of 32 key rows x 128 value columns = 512
    lo_b = 4 * VAL / 8 + groups * (scale_bytes + zp_lo_bits / 8); hi_b = 8 * VAL / 8 + groups * (scale_bytes + zp_hi_bits / 8)
    n_hi = 24 * 8; n_lo = NH - n_hi
    per_tok = 8 * D / 2 + 8 * D + 32 + buf_scale_bits * 2                       # bits per buffered token (k shared by 2 value heads) incl. 32 bit gate / beta and the two scales
    buf_bits = per_tok * 8                                                    # d_P = 8 tokens, per value head
    buf_B = buf_bits / 8 * NH
    tot = n_lo * lo_b + n_hi * hi_b + buf_B
    return dict(lo_head_B=lo_b, hi_head_B=hi_b, payload_side_B=n_lo * lo_b + n_hi * hi_b, buffer_B=buf_B, total_B=tot, bits_per_value=tot * 8 / (NH * VAL),
                payload_side_bits_per_value=(n_lo * lo_b + n_hi * hi_b) * 8 / (NH * VAL))
out = dict(STEP579_plan_PW=step, PACE_scale_fp32=pace(4), PACE_scale_fp16=pace(2), PACE_scale_bf16=pace(2),
           notes=dict(cap_6_44_B=10129244, p3_PACE_priced_B=10125312, STEP_cap_B=9108064))
# scales: does a 6.4375 / 6.9375 cap exist for the Eq. 8 DP at the same bytes?  The DP plan files list its bytes.
for tag in ('DP579', 'DP644', 'GGA579', 'GGA644'):
    try:
        dd = torch.load(f'/SSD/actquant_rloop/E-0156/planfiles/plan_{tag}.pt' if tag.endswith('579') else f'/SSD/actquant_rloop/E-0156/planfiles_p3/plan_{tag}.pt'); kk = sorted(dd['plan']); bb = torch.cat([dd['plan'][k][0] for k in kk]).tolist()
        t = sum(hb(b) if b != 3 else 3 * VAL // 8 + 2 * D + 2 * D for b in bb) + qtot + side
        out[f'{tag}_E0128_formula'] = dict(B=t, bits_per_value=t * 8 / (NH * VAL), widths=dict(Counter(bb)))
    except Exception as e: out[f'{tag}_E0128_formula'] = repr(e)
caps = {k: int(round(b * NH * VAL / 8)) for k, b in dict(b5_79=5.79, b6_4375=6.4375, b6_9375=6.9375).items()}
out['caps_B'] = caps
json.dump(out, open('/SSD/actquant_rloop/E-0160/results/bytes.json', 'w'), indent=1); print(json.dumps(out, indent=1))
