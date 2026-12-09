"""E-0068 endpoint 4: resident bytes per arm and total memory at seqlen 16K / 32K / 64K / 128K x batch 1 / 16
(knowledge/hybrid_memory_model.md method: weights once + per sequence KV (grows with T) + GDN state + conv state).

Every stored byte is counted:
  weights  decoder linears: BF16 (a0, a1) or b-bit codes + fp16 scale + fp16 zero per group of 128 (AWQ+GPTQ g128);
           everything else BF16 (embedding = tied LM head, norms, conv1d weights, A_log, dt_bias, GDN gates
           in_proj_a / in_proj_b). The vision tower and the MTP head are not loaded for text generation: excluded.
  KV       8 attention layers x 2 x kv_heads x head_dim per token. BF16: 2 B. HybridQuant KV4 g128: 0.5 B + 4 B per 128
           values (fp16 scale + zero). KIVI (G = R = 32): tokens in complete groups before the last R: b/8 B + 4 B per
           32 values; the rest (residual window + incomplete group) BF16.
  state    24 GDN layers x 32 heads x 128 x 128. FP32: 4 B. S8 g128: 1 B + 6 B per 128 (fp32 scale + int16 zero,
           E-0064's packed format) + the error-feedback residual as implemented (fp32, 4 B per value: HybridQuant /
           e61.Sess61 keep it in fp32). PACE-4/8: statequant.report resident bits per value (payload incl. scales +
           decode buffer) from the a4 run's calibration.
  conv     24 GDN layers x conv_dim x (kernel - 1) BF16.
Basis per component: "packed-measured" = the format's size checked equal to arms.bitpack of real tensors in
sanity68 (test 6); runtime tensors are fake-quantized (dequantized values in BF16), so resident bytes of the run itself
are the formula; PACE = statequant.report formula. Not measured: activation workspace, allocator slack, logits."""
import json
import os

KV_G = KV_R = 32
W_G = 128
CFG = dict(n_att=8, n_rec=24, kv_heads=4, head_dim=256, s_heads=32, dk=128, dv=128, conv_dim=2 * 16 * 128 + 32 * 128,
           conv_k=4)
SEQ = (16384, 32768, 65536, 131072)
BATCH = (1, 16)


def w_bytes_per_value(b):
    return 2.0 if b >= 16 else b / 8 + 4 / W_G


def kv_bytes_layer(arm, kv_heads, head_dim, T):
    """Bytes of one attention layer's K and V for one sequence of T tokens."""
    per_tok = 2 * kv_heads * head_dim
    if arm["kv"] == "bf16":
        return per_tok * T * 2
    if arm["kv"] == "hq":
        return per_tok * T * (arm["kvb"] / 8 + 4 / 128)
    nq = ((T - KV_R) // KV_G) * KV_G if T > KV_R else 0
    return per_tok * (nq * (arm["kvb"] / 8 + 4 / KV_G) + (T - nq) * 2)


def state_bytes_per_value(state, ef=True, pace_bits=None):
    if state == "fp32":
        return 4.0
    if state in ("s8ef", "s8ef_hq"):
        return 1 + 6 / 128 + (4.0 if ef else 0.0)
    if state == "pace48":
        return pace_bits / 8
    raise ValueError(state)


def param_counts(index_json):
    """Decoder-linear shapes and the other text parameters from the checkpoint index + safetensors headers."""
    import struct
    d = os.path.dirname(index_json)
    shapes = {}
    for fn in sorted(set(json.load(open(index_json))["weight_map"].values())):
        with open(os.path.join(d, fn), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                shapes[k] = v["shape"]
    text = {k: s for k, s in shapes.items() if "visual" not in k and "mtp" not in k}
    names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z",
             "out_proj")
    lin = {k: s for k, s in text.items() if ".layers." in k and k.endswith(tuple(n + ".weight" for n in names))
           and len(s) == 2}
    n_all = sum(_prod(s) for s in text.values())
    n_lin = sum(_prod(s) for s in lin.values())
    return dict(n_lin=n_lin, n_other=n_all - n_lin, n_lin_tensors=len(lin), lin_groups_ok=all(s[1] % W_G == 0 for s in lin.values()))


def _prod(s):
    p = 1
    for x in s:
        p *= x
    return p


def table(arms, pc, pace_bits):
    c = CFG
    nS = c["n_rec"] * c["s_heads"] * c["dk"] * c["dv"]
    conv = c["n_rec"] * c["conv_dim"] * (c["conv_k"] - 1) * 2
    rows = []
    for name, arm in arms.items():
        wl = pc["n_lin"] * w_bytes_per_value(arm["w"])
        wo = pc["n_other"] * 2
        sb = nS * state_bytes_per_value(arm["state"], pace_bits=pace_bits)
        for T in SEQ:
            kv1 = c["n_att"] * kv_bytes_layer(arm, c["kv_heads"], c["head_dim"], T)
            for B in BATCH:
                tot = wl + wo + B * (kv1 + sb + conv)
                rows.append(dict(arm=name, seqlen=T, batch=B, weights_linear=wl, weights_other=wo, kv=B * kv1,
                                 state=B * sb, conv=B * conv, total=tot, total_GiB=tot / 2 ** 30,
                                 basis={"weights": "formula (format packed-checked)" if arm["w"] < 16 else "bf16",
                                        "kv": "formula (format packed-checked)" if arm["kv"] == "kivi" else
                                        ("formula" if arm["kv"] == "hq" else "bf16"),
                                        "state": {"fp32": "fp32", "s8ef": "formula (S8 packed-checked) + fp32 EF residual",
                                                  "s8ef_hq": "formula (S8 packed-checked) + fp32 EF residual",
                                                  "pace48": "statequant.report formula"}[arm["state"]]}))
    per_seq = {name: dict(state_bytes=nS * state_bytes_per_value(arm["state"], pace_bits=pace_bits),
                          state_bits_per_value=8 * state_bytes_per_value(arm["state"], pace_bits=pace_bits),
                          kv_bytes_per_token=c["n_att"] * kv_bytes_layer(arm, c["kv_heads"], c["head_dim"], 131072) / 131072,
                          weights_bytes=pc["n_lin"] * w_bytes_per_value(arm["w"]) + pc["n_other"] * 2)
               for name, arm in arms.items()}
    return rows, per_seq


if __name__ == "__main__":
    import argparse
    import arms68 as R
    ap = argparse.ArgumentParser()
    ap.add_argument("--pace_info", required=True, help="an a4 *.info.json (pace_report.resident_bits_per_value)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pb = float(json.load(open(a.pace_info))["pace_report"]["resident_bits_per_value"])
    pc = param_counts(os.path.join(os.environ["M4B"], "model.safetensors.index.json"))
    rows, per_seq = table(R.ARMS, pc, pb)
    json.dump(dict(params=pc, pace_resident_bits=pb, per_arm=per_seq, rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps(pc), pb)
    for r in rows:
        if r["batch"] in (1, 16) and r["seqlen"] in (16384, 131072):
            print(r["arm"], r["seqlen"], r["batch"], round(r["total_GiB"], 2))
