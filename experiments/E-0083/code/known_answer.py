"""Known-answer contrast: synthetic cell of 50 items; KV16 right on 40, KV4 on 35 (subset), KV2 on 25 (subset). Expected
KV16-KV4 = +0.100, KV4-KV2 = +0.200, KV16-KV2 = +0.300, label USABLE; need(KV4-KV2) = ceil((1.96*sd/.04)^2), sd = sqrt(.2*.8*50/49)."""
import analyze83 as Z
R = [dict(id=str(i), arm=a, prefill="whole", score=float(i < k), cap=0, n_gen=5, margin=1., mean_lp=-.1, text=str(i < k), top5_ids=[1], sec_prefill=1, sec_decode=1, peak_gib=1, n_ctx=9) for i in range(50) for a, k in (("KV16", 40), ("KV4", 35), ("KV2", 25))]
o = Z.cell(R)[0]; print({k: round(v[0], 3) for k, v in o["diff"].items()}, o["label"], o["need"])
assert [round(o["diff"][k][0], 3) for k in ("KV16-KV4", "KV4-KV2", "KV16-KV2")] == [.1, .2, .3] and o["label"] == "USABLE" and o["need"]["KV4-KV2"] == 392
