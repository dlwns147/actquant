"""E-0093 step 12: stored KV bytes per token, exactly as the packed engines store them (rule (a): codes at the kept width), for the
search side. Packed region only (codes + bf16 scale + bf16 min per group); the raw sink / ring buffers are a fixed per-row cost
(raw_per_row below), not per token.

  kv_bytes_per_token(cfg, layout='sp3')   cfg: dict with per-layer lists kb, vb (bits), kg, vg (group sizes), kp, vp (ThinK pruning
                                          dims) and think (bool)  (the format of engine93sp.set_arch_kv / the '[acc] cfg' log line)
  layout 'sp3': engine93sp3 (3-bit bit planes: K 12 words per 128 tokens, V ceil(Dv/16) + ceil(Dv/32) words)
  layout 'sp2': engine93sp2 (3-bit 10 codes per int32: K 13 words per 128 tokens, V ceil(Dv/10) words)
  formula_per_token(cfg): search_tf5 utils/func.py compute_memory _q_mem (d * b / 8 + d / g * 4 per head, kept width d)
Per layer and kv head (8 heads), Dk = 128 - kp, Dv = 128 - vp when think:
  K: Dk * (words(128, kb) * 4 / 128 + 4 / kg)       (per-channel groups of kg tokens; scale + min bf16 = 4 B per group)
  V: words(Dv, vb) * 4 + ceil(Dv / vg) * 4          (per-token groups of vg channels, the last one partial)
  python kvlayout.py <log with '[acc] cfg <name> {json}' lines> ...   -> per cfg: sp2 / sp3 / formula bytes and ratios"""
import json, sys

R, SINK, NKV = 128, 16, 8


def words(d, b, layout='sp3'):
    if b == 3 and layout == 'sp3': return -(-d // 16) + -(-d // 32)
    return -(-d // (32 // b))


def layer_bytes(kb, vb, kg, vg, dk, dv, layout='sp3'):
    k = dk * (words(128, kb, layout) * 4 / 128 + 4 / kg)
    v = words(dv, vb, layout) * 4 + -(-dv // vg) * 4
    return NKV * k, NKV * v


def widths(cfg):
    th = cfg.get('think', True)
    return [128 - (p if th else 0) for p in cfg['kp']], [128 - (p if th else 0) for p in cfg['vp']]


def kv_bytes_per_token(cfg, layout='sp3', detail=False):
    dk, dv = widths(cfg); per = [layer_bytes(*x, layout=layout) for x in zip(cfg['kb'], cfg['vb'], cfg['kg'], cfg['vg'], dk, dv)]
    tot = sum(k + v for k, v in per)
    return (tot, per) if detail else tot


def formula_per_token(cfg):
    dk, dv = widths(cfg); q = lambda d, b, g: d * b / 8 + d / g * 4
    return sum(NKV * (q(a, kb, kg) + q(b, vb, vg)) for a, b, kb, vb, kg, vg in zip(dk, dv, cfg['kb'], cfg['vb'], cfg['kg'], cfg['vg']))


def raw_per_row(nl=36):
    """bf16 sink / ring buffers per row (engine93x alloc): K sink R + K ring R + V sink 16 + V ring 2R tokens, 128 channels."""
    return nl * NKV * 128 * 2 * (R + R + 16 + 2 * R)


def breakdown(cfg):
    """bytes per token above the formula, by cause, for the given layout."""
    dk, dv = widths(cfg); out = {}
    for lay in ('sp2', 'sp3'):
        kpad = vpad = vgrp = 0.
        for kb, vb, kg, vg, a, b in zip(cfg['kb'], cfg['vb'], cfg['kg'], cfg['vg'], dk, dv):
            kpad += NKV * a * (words(128, kb, lay) * 4 / 128 - kb / 8); vpad += NKV * (words(b, vb, lay) * 4 - b * vb / 8)
            vgrp += NKV * (-(-b // vg) * 4 - b / vg * 4)
        out[lay] = dict(k_word_padding=kpad, v_word_padding=vpad, v_partial_groups=vgrp)
    return out


if __name__ == '__main__':
    for f in sys.argv[1:]:
        for ln in open(f):
            if not ln.startswith('[acc] cfg '): continue
            name, js = ln[10:].split(' ', 1); K = json.loads(js); fo = formula_per_token(K)
            s2, s3 = kv_bytes_per_token(K, 'sp2'), kv_bytes_per_token(K, 'sp3')
            print(name, json.dumps(dict(sp2=s2, sp3=s3, formula=fo, sp2_over_formula=round(s2 / fo, 5), sp3_over_formula=round(s3 / fo, 5),
                                        breakdown=breakdown(K), raw_per_row=raw_per_row(len(K['kb'])))))
