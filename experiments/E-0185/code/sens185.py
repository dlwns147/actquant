"""E-0185 Exp 0 output-sensitivity pass (HF model, bf16 weights = the deployed W4 AWQ dequantised, FP state, torch chunk fallback).
For each history (prompt_ids + gen of an e0gen row), G_s = d/do_s sum_{t >= s} log p_t(y_t), y_t ~ p_t (the model's own distribution at
T = 1, S independent draws), o_s = the GDN core output of every linear layer at sequence position s (the input of linear_attn.norm, i.e. the
quantity the engine reads as o = S^T q). One forward, S backwards (retain_graph). The Fisher weight of a read perturbation c at s is
mean_S (G_s . c)^2 (hook185 probe 'oraclew').
Alignment with br185/hook185: at hook step n (= len(gen) so far) the input token is gen[n-1] at sequence position P + n - 1. G is stored for
n = n0 .. len(gen) - 1, i.e. positions P + n0 - 1 .. P + len(gen) - 2, as G16 [S, T, NL, H, V] fp16 = G / sc[layer] with sc [NL] fp32.
usage: sens185.py --inp out/e0gen_00.jsonl [...] --outdir sens --n0 128 --S 2 [--rids a,b]"""
import argparse, json, os, sys, time, hashlib
import numpy as np, torch

MP = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'


def gdn_modules(model):
    mods = [m for _, m in model.named_modules() if type(m).__name__ == 'Qwen3_5GatedDeltaNet']
    mods = sorted(mods, key=lambda m: m.layer_idx)
    return mods


def main():
    p = argparse.ArgumentParser(); p.add_argument('--inp', nargs='+', required=True); p.add_argument('--outdir', required=True)
    p.add_argument('--n0', type=int, default=128); p.add_argument('--S', type=int, default=2); p.add_argument('--rids', default='')
    p.add_argument('--model', default=MP); p.add_argument('--max', type=int, default=0)
    a = p.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    from transformers import AutoModelForImageTextToText, AutoConfig
    t0 = time.time()
    try:
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda')
    except Exception:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda')
    model.eval(); [q.requires_grad_(False) for q in model.parameters()]
    mods = gdn_modules(model); NL = len(mods); H = mods[0].num_v_heads; V = mods[0].head_v_dim
    assert NL == 24 and H == 32 and V == 128, (NL, H, V)
    print(f'[sens185] model {time.time() - t0:.0f}s, {NL} GDN layers', flush=True)
    rows = [json.loads(l) for f in a.inp for l in open(f)]
    want = set(a.rids.split(',')) if a.rids else None
    rows = [r for r in rows if want is None or r['rid'] in want]
    if a.max: rows = rows[:a.max]
    st = {}

    def mk(j):
        def pre(mod, args):
            x = args[0]; return (x + st['d'][j].to(x.dtype),) + tuple(args[1:])
        return pre
    hs = [m.norm.register_forward_pre_hook(mk(j)) for j, m in enumerate(mods)]
    for r in rows:
        fn = f"{a.outdir}/sens_{r['rid']}.npz"
        if os.path.exists(fn): print('[sens185] exists', fn); continue
        ids = list(r['prompt_ids']) + list(r['gen']); P = len(r['prompt_ids']); Lg = len(r['gen'])
        L = P + Lg - 1; lo = P + a.n0 - 1; T = Lg - a.n0
        assert T > 0, (r['rid'], Lg)
        x = torch.tensor(ids[:L], device='cuda')[None]
        st['d'] = [torch.zeros(L * H, V, device='cuda', dtype=torch.float32, requires_grad=True) for _ in range(NL)]
        t1 = time.time()
        with torch.enable_grad():
            out = model(input_ids=x, use_cache=False, logits_to_keep=L - lo)
            lg = out.logits[0].float()                          # [L - lo, vocab]: positions lo .. L-1
            assert lg.shape[0] == L - lo
            lsm = torch.log_softmax(lg, -1)
            g = torch.Generator(device='cuda'); g.manual_seed(int(hashlib.sha256(r['rid'].encode()).hexdigest()[:8], 16))
            G = np.zeros((a.S, T, NL, H, V), np.float32)
            for s in range(a.S):
                y = torch.multinomial(lsm.detach().exp(), 1, generator=g)[:, 0]
                loss = lsm.gather(1, y[:, None]).sum()
                gr = torch.autograd.grad(loss, st['d'], retain_graph=s < a.S - 1)
                for j in range(NL): G[s, :, j] = gr[j].view(L, H, V)[lo:lo + T].cpu().numpy()
        sc = np.abs(G).max((0, 1, 3, 4)).astype(np.float32) + 1e-30
        G16 = (G / sc[None, None, :, None, None]).astype(np.float16)
        np.savez(fn, G16=G16, sc=sc, n0=a.n0, P=P, rid=r['rid'], ids_sha=hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest())
        print(f"[sens185] {r['rid']} L {L} T {T} {time.time() - t1:.1f}s |G| rms/layer {np.sqrt((G ** 2).mean((0, 1, 3, 4))).round(5).tolist()[:4]}...", flush=True)
        del out, lg, lsm, G, G16; torch.cuda.empty_cache()
    for h in hs: h.remove()


if __name__ == '__main__':
    main()
