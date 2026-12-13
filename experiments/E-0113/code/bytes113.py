"""E-0113 byte audit (independent of the runner: formulas only, no GPU).
Per-sequence peak of an eviction arm (fp32 state, KV KIVI g128 at b bits, decode eviction), Qwen3.5-4B (8 attention layers x 4 KV heads x
head 256; 24 GDN layers x 32 heads x 128 x 128):
  prompt + retained KV : the compact cache holds c = P + B_b + 128 tokens at its peak (prompt P, never evicted; B_b retained decoded tokens incl.
                         the 128-token recent window; + the 128-token eviction buffer filled between two scoring rounds). For b < 16 every token
                         is counted coded (payload 2048 b bytes + K scales 256 + V scales 256 = 2048 b + 512 bytes per token over 8 layers) PLUS
                         the engine's 256-token bf16 ring (8 MiB) = engine98x's measured slice formula (mem111.json U2/U3/U4 slope + intercept);
                         b = 16: c x 32768.
  fp32 state 50,331,648 + conv state 1,179,648 (mem111.json).
  score workspace      : bf16 observation-query ring OBS x 16 q-heads x 256 x 2 bytes x 8 layers (persistent) + per scoring round (one layer at
                         a time, transient): fp32 logits 16 x OBS x c x 4 + kv-head scores 4 x c x 4 (+ R-KV: normalized keys 4 x c x 256 x 4
                         is avoided by the closed-form mean similarity; counted 4 x 256 x 4 + 4 x c x 4) + top-k indices 4 x B_b x 8.
Budget: PK's accounted peak R = 144,834,880 (E-0111 results/reservation_pm.json math.R) = KV U2 arena at T 18,432 + fp32 state + conv.
B_b(b, P) = the largest retained count with peak <= R (the runner applies it per sequence from its own P); BreadthKV's equivalent fp16 budget
B = 160 + (B_b - 160) (b + 0.5) / 16 is reported alongside.
usage: python bytes113.py <reservation_pm.json> <mem111.json> <out bytes.json>"""
import json, sys

NL, NKV, D, HQ = 8, 4, 256, 16
TOK_BF16 = NL * NKV * D * 2 * 2                  # K + V bytes per token, all attention layers, bf16 = 32768
RING = 256 * TOK_BF16                            # engine98x bf16 ring (intercept of the measured slice)
WIN, BUF, OBS = 128, 128, 32


def tok_bytes(b): return TOK_BF16 if b == 16 else NL * NKV * D * 2 * b // 8 + NL * NKV * D * 4 // 128 + NL * NKV * 4 * (D // 128)


def kv_bytes(b, c): return c * tok_bytes(b) + (0 if b == 16 else RING)


def ws_bytes(c, Bb, scorer):
    ring = OBS * HQ * D * 2 * NL
    tr = HQ * OBS * c * 4 + NKV * c * 4 + NKV * Bb * 8
    if scorer == 'rkv': tr += NKV * D * 4 + NKV * c * 4
    return ring + tr


def peak(b, P, Bb, scorer, fixed):
    c = P + Bb + BUF
    return dict(kv=kv_bytes(b, c), ws=ws_bytes(c, Bb, scorer), fixed=fixed, total=kv_bytes(b, c) + ws_bytes(c, Bb, scorer) + fixed, c=c)


def solve(b, P, scorer, R, fixed):
    lo, hi = 0, 1 << 20
    while lo < hi:
        m = (lo + hi + 1) // 2
        if peak(b, P, m, scorer, fixed)['total'] <= R: lo = m
        else: hi = m - 1
    return lo


if __name__ == '__main__':
    res, mem, out = sys.argv[1:4]
    R = json.load(open(res))['math']['R']
    M = json.load(open(mem))
    st, conv = M['fp32_state']['bytes'], M['conv_state_bf16']
    fixed = st + conv
    # cross-check the codec formula against the engine's measured slices (U2 / U3 / U4)
    chk = {}
    for b in (2, 3, 4):
        for T, v in M['kv'][f'U{b}'].items():
            chk[f'U{b}@{T}'] = dict(formula=kv_bytes(b, int(T)), measured=v['slice_per_row'], diff=v['slice_per_row'] - kv_bytes(b, int(T)))
    PS = [128, 256, 512, 1024, 1536, 2048]
    arms = {}
    for scorer in ('snap', 'rkv'):
        for b in (2, 3, 4, 8, 16):
            rows = {}
            for P in PS:
                Bb = solve(b, P, scorer, R, fixed)
                pk = peak(b, P, Bb, scorer, fixed)
                rows[str(P)] = dict(B_b=Bb, B_fp16_equiv=round(160 + (Bb - 160) * (b + 0.5) / 16, 1), peak=pk['total'], slack=R - pk['total'],
                                    kv=pk['kv'], ws=pk['ws'], c_peak=pk['c'], over=pk['total'] > R)
            arms[f'{scorer}_b{b}'] = rows
    J = dict(R=R, fixed=dict(fp32_state=st, conv_state=conv), consts=dict(tok_bytes={b: tok_bytes(b) for b in (2, 3, 4, 8, 16)}, ring=RING, win=WIN, buf=BUF, obs=OBS),
             formula='peak(b,P,B_b) = kv(b, P+B_b+128) + ws + fixed; kv(b,c) = c*tok_bytes(b) + (b<16)*ring', codec_check=chk, arms=arms,
             note='runner (run113 --Bb audit) uses B_b(b, P) per sequence from this file (exact P; P in the table only for reading)')
    json.dump(J, open(out, 'w'), indent=1)
    for k, v in arms.items(): print(k, {P: (r['B_b'], r['B_fp16_equiv'], r['slack']) for P, r in v.items()})
    print('codec check max |diff|', max(abs(v['diff']) for v in chk.values()))
