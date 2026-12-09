"""E-0058 byte exchange (prereg "Arms: prodW_aff(L)", "Bytes", "Equal spend"), computed BEFORE any generation.

Writes results/exchange.json and results/row_ranking.jsonl (every producer row, ranked answer-free by its relative RTN
error ||W - Q(W)|| / ||W||, largest first; ties by layer then row). No prompt, no answer, no generation is used.

Byte model (resident bytes; scale / zero-point stored as fp16 each):
- k8 increment (per request, scales with slots): attention keys of every full-attention layer, KIVI with G = R = 32:
  tokens [0, floor((T - R) / G) * G) are quantized per channel in groups of G tokens (one fp16 scale + one fp16 min
  per channel and group, the same count at 2 and 8 bits), the last R..R+G-1 tokens stay BF16 (the same in both).
  increment = n_att * n_kv_heads * head_dim * T_q * (8 - 2) / 8 bytes per slot (scales cancel; both totals reported).
- prodW row increment (shared weight, counted once): a W4 g128 row costs in/2 bytes + (in/128) * (2 + 2) bytes of
  scale / min; the BF16 row costs 2 * in bytes; increment = BF16 - W4 bytes.
- prodW_aff(L): the n = min(inventory, floor(k8_inc(L) / row_inc)) top-ranked rows (whole rows only).
  TESTABLE(L): |realized - k8_inc(L)| <= one row increment; SATURATED(L): full prodW < k8_inc(L) - one row.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common58 import (KV_G, KV_R, LTAG, W_GROUP, WeightArms, layer_kinds, load_model, log, producer_rows,  # noqa: E402
                      row_relerr)

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(E, "results")
RATES = {8192: 1, 32768: 8}  # (slots, length) exchange rates of the prereg: (1 slot, 8K), (8 slots, 32K)

model, tok, impl = load_model()
cfg = getattr(model.config, "text_config", None) or model.config
kinds = layer_kinds(model)
ATT = [i for i, k in kinds.items() if k == "attention"]
REC = [i for i, k in kinds.items() if k == "recurrent"]
n_att, hkv, hd, hid = len(ATT), cfg.num_key_value_heads, cfg.head_dim, cfg.hidden_size
prod = producer_rows(model)
wa = WeightArms(model)
for name in prod:
    assert wa.fp[name].shape[1] == hid, (name, wa.fp[name].shape)


def k_bytes(T, slots, bits):
    tq = ((T - KV_R) // KV_G) * KV_G if T > KV_R else 0
    ch = n_att * hkv * hd
    data = ch * tq * bits / 8
    scales = ch * (tq // KV_G) * 4
    resid = ch * (T - tq) * 2
    return dict(T=T, T_quantized=tq, slots=slots, bits=bits, data=int(data * slots), scales=int(scales * slots),
                bf16_residual=int(resid * slots), total=int((data + scales + resid) * slots))


row_w4 = hid // 2 + (hid // W_GROUP) * 4
row_bf16 = 2 * hid
row_inc = row_bf16 - row_w4
inv_rows = sum(prod.values())
inv_bytes = inv_rows * row_inc

errs = row_relerr(wa, prod)
order = {n: k for k, n in enumerate(prod)}
errs.sort(key=lambda x: (-x[0], order[x[1]], x[2]))
rank_path = os.path.join(R, "row_ranking.jsonl")
with open(rank_path, "w") as f:
    for k, (e, n, r) in enumerate(errs):
        f.write(json.dumps(dict(rank=k, name=n, row=r, part=("q" if r < prod[n] // 2 else "k"), relerr=round(e, 7))) + "\n")
rank_sha = hashlib.sha256(open(rank_path, "rb").read()).hexdigest()

per_len, aff_rows = {}, {}
for L, slots in RATES.items():
    k2, k8 = k_bytes(L, slots, 2), k_bytes(L, slots, 8)
    inc = k8["total"] - k2["total"]
    n_aff = min(inv_rows, inc // row_inc)
    realized = n_aff * row_inc
    sel = errs[:n_aff]
    aff_rows[LTAG[L]] = [[n, r] for _, n, r in sel]
    by_layer = {}
    for _, n, r in sel:
        d = by_layer.setdefault(n, {"q": 0, "k": 0})
        d["q" if r < prod[n] // 2 else "k"] += 1
    per_len[LTAG[L]] = dict(
        rate=f"{slots} slot(s) x {L} tokens", k_bytes_2bit=k2, k_bytes_8bit=k8, k8_increment_bytes=inc,
        prodW_full_increment_bytes=inv_bytes, prodW_rows_affordable=n_aff, frac_prodW_rows_affordable=n_aff / inv_rows,
        k8_increment_in_rows=inc / row_inc, prodW_aff_realized_increment_bytes=realized,
        gap_bytes=inc - realized, testable=abs(inc - realized) <= row_inc, saturated=inv_bytes < inc - row_inc,
        min_relerr_selected=(sel[-1][0] if sel else None), rows_by_layer=by_layer)
ex = dict(
    model="/SSD/huggingface/Qwen/Qwen3.5-2B", n_attention_layers=n_att, attention_layers=ATT, n_kv_heads=hkv,
    head_dim=hd, hidden=hid, n_gdn_layers=len(REC), kivi=dict(G=KV_G, R=KV_R, base_bits=[2, 4], k8_bits=[8, 4]),
    weight_quant=dict(bits=4, group=W_GROUP, rtn="asymmetric min-max (hybridq.fq_asym)"),
    producer_inventory=dict(rows_per_layer=prod, total_rows=inv_rows, row_bytes_w4=row_w4, row_bytes_bf16=row_bf16,
                            row_increment_bytes=row_inc, full_prodW_increment_bytes=inv_bytes),
    ranking=dict(file="results/row_ranking.jsonl", sha256=rank_sha, rule="relative RTN error ||W-Q(W)||/||W|| per row, "
                 "largest first; ties by layer order then row", top10=[[round(e, 6), n, r] for e, n, r in errs[:10]],
                 relerr_quantiles={q: round(errs[int(q * (len(errs) - 1))][0], 6) for q in (0.0, 0.01, 0.1, 0.5, 0.9, 1.0)}),
    per_length=per_len, prodW_aff_rows=aff_rows)
json.dump(ex, open(os.path.join(R, "exchange.json"), "w"))
ex_sha = hashlib.sha256(open(os.path.join(R, "exchange.json"), "rb").read()).hexdigest()
open(os.path.join(R, "exchange.sha256"), "w").write(ex_sha + "  exchange.json\n")
log("exchange", ex_sha, json.dumps({k: {x: v[x] for x in ("k8_increment_bytes", "prodW_rows_affordable",
                                                           "prodW_aff_realized_increment_bytes", "testable", "saturated")}
                                     for k, v in per_len.items()}))
