"""Setup check (b): on one WikiText window, the K/V codes used by the OP-Eq8 forward (kvk3.code_kv) are bit-equal to the decode path run step by step
(vllm121._kvq_mix: prompt prefill, then one decode row per token position, qmax 7) and to the torch reference vllm111.fq_reference; and the mask rule
matches which keys the decode path has coded at each query position. usage: check_kv.py <model>"""
import os, sys
sys.path.append('/SSD/actquant_rloop/E-0128/code125'); os.environ['E111_LSTAR'] = '0'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as MQ
from datasets import load_dataset
import kvk3, vllm111 as V, vllm121 as V121

tok = AutoTokenizer.from_pretrained(sys.argv[1])
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
s = int(torch.randint(0, len(ids) - 2048, (32,), generator=torch.Generator().manual_seed(0))[0])
model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
kvk3.install(MQ)
cap = {}
orig = kvk3.code_kv
def grab(K, Vv):
    out = orig(K, Vv); cap[len(cap)] = (K.clone(), Vv.clone(), out[0].clone(), out[1].clone()); return out
kvk3.code_kv = grab
with torch.no_grad():
    model(input_ids=ids[s:s + 2048][None].cuda(), use_cache=False)
assert len(cap) == 8, len(cap)

def step(Kc, Vc, s0, e, mode):
    """one kernel call covering positions [s0, e) of the single request."""
    dev = Kc.device; T, nkv, D = Kc.shape
    bt = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    t = lambda *x: torch.tensor(list(x), dtype=torch.int32, device=dev)
    V121._kvq_mix[(1, nkv)](Kc[None], Vc[None], bt, t(0, e - s0), t(e), t(1), bt.stride(0), T, Kc.numel(), Kc.stride(0), Kc.stride(1), Vc.numel(), Vc.stride(0), Vc.stride(1),
                            torch.zeros(3, dtype=torch.int64, device=dev), torch.full((nkv, 2), 7.0, device=dev), MODE=mode, G=128, D=D, num_warps=8, enable_fp_fusion=False)

res = []
for l, (K, Vv, Kq, Vq) in cap.items():
    T = K.shape[0]
    for P in (100, 700):                                                     # two prompt lengths
        Kc, Vc = K.clone(), Vv.clone()
        step(Kc, Vc, 0, P, 1)
        bad = 0
        for p in range(P, T):                                               # decode: query at position p (seq_len p + 1, ql = 1)
            # the kernel's decode rule reads s = e - ql = p
            step(Kc, Vc, p, p + 1, 0)
            n = max(0, (p - 128) // 128) * 128
            if p % 128 in (0, 1, 127):
                changed = (Kc != K).any(-1).any(-1)
                if p >= P + 128:
                    bad += int(changed[n:].any()) + int((not torch.equal(Kc[:n], Kq[:n])) or (not torch.equal(Vc[:n], Vq[:n])))
        n = max(0, (T - 1 - 128) // 128) * 128
        r = dict(layer=l, P=P, n_coded=n, K_equal=torch.equal(Kc[:n], Kq[:n]), V_equal=torch.equal(Vc[:n], Vq[:n]),
                 rest_untouched=torch.equal(Kc[n:], K[n:]) and torch.equal(Vc[n:], Vv[n:]), bad_positions=bad)
        res.append(r)
    nk = 14 * 128
    rk = V.fq_reference(K[:nk].transpose(0, 1), 3, True).transpose(0, 1)    # [nkv, T, D] per channel over 128 tokens
    rv = V.fq_reference(Vv[:nk].transpose(0, 1), 3, False).transpose(0, 1)
    res[-1].update(torch_ref_K_mismatch=float((rk != Kq[:nk]).float().mean()), torch_ref_V_mismatch=float((rv != Vq[:nk]).float().mean()),
                   torch_ref_K_maxabs=float((rk.float() - Kq[:nk].float()).abs().max()), torch_ref_V_maxabs=float((rv.float() - Vq[:nk].float()).abs().max()))
for r in res: print(r)
print('ALL_EQUAL', all(r['K_equal'] and r['V_equal'] and r['rest_untouched'] and r['bad_positions'] == 0 for r in res))
