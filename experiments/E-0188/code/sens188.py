"""E-0188 sens188: L_or bases (H2 oracle) = top-8 eigenvectors per (layer, value head) of the value-side Fisher sum_{n in window} mean_S G_n G_n^T,
G_n = d/do_n sum_{t >= n} log p_t(y_t), y_t ~ p_t (S = 2 draws; E-0185 sens185 arithmetic: HF model, bf16 = the deployed W4 AWQ dequantised,
FP state, o = the GDN core output = norm input = the engine's o = S^T q), on the SAME forced window of each eval history.
Alignment (sens185): hook step n reads token gen[n-1] at position P + n - 1; window n = t_b .. t_b + W - 1.
usage: sens188.py --spec specs/evT_c001.json ... --outdir cal --S 2      (one R0 row per spec gives prompt / hist / t_b / W)"""
import argparse, json, os, time, hashlib, torch, numpy as np
import sens185 as S5


def main():
    p = argparse.ArgumentParser(); p.add_argument('--spec', nargs='+', required=True); p.add_argument('--outdir', required=True); p.add_argument('--S', type=int, default=2)
    p.add_argument('--model', default=S5.MP)
    a = p.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda'); model.eval()
    [x.requires_grad_(False) for x in model.parameters()]
    mods = S5.gdn_modules(model); NL = len(mods); H = mods[0].num_v_heads; V = mods[0].head_v_dim
    st = {}
    def mk(j):
        def pre(mod, args): x = args[0]; return (x + st['d'][j].to(x.dtype),) + tuple(args[1:])
        return pre
    hs = [m.norm.register_forward_pre_hook(mk(j)) for j, m in enumerate(mods)]
    for sp in a.spec:
        r = [x for x in json.load(open(sp))['rows'] if x['meta']['arm'] == 'R0'][0]; hid = r['meta']['hid']
        fn = f'{a.outdir}/lor_{hid}.pt'
        if os.path.exists(fn): print('[sens188] exists', fn); continue
        t_b, W = r['meta']['t_b'], r['meta']['W']; P = len(r['prompt_ids'])
        ids = list(r['prompt_ids']) + list(r['hist'][:t_b + W]); L = P + t_b + W - 1; lo = P + t_b - 1
        x = torch.tensor(ids[:L], device='cuda')[None]; t1 = time.time()
        st['d'] = [torch.zeros(L * H, V, device='cuda', dtype=torch.float32, requires_grad=True) for _ in range(NL)]
        M = torch.zeros(NL, H, V, V, dtype=torch.float64, device='cuda')
        with torch.enable_grad():
            out = model(input_ids=x, use_cache=False, logits_to_keep=L - lo)
            lsm = torch.log_softmax(out.logits[0].float(), -1); assert lsm.shape[0] == W
            g = torch.Generator(device='cuda'); g.manual_seed(int(hashlib.sha256(hid.encode()).hexdigest()[:8], 16))
            for s in range(a.S):
                y = torch.multinomial(lsm.detach().exp(), 1, generator=g)[:, 0]
                gr = torch.autograd.grad(lsm.gather(1, y[:, None]).sum(), st['d'], retain_graph=s < a.S - 1)
                for j in range(NL):
                    Gj = gr[j].view(L, H, V)[lo:lo + W].double().transpose(0, 1)          # [H, W, V]
                    M[j] += Gj.transpose(-1, -2) @ Gj / a.S
        lam, U = torch.linalg.eigh(M.cpu())
        torch.save(dict(U=U.flip(-1)[..., :8].float(), lam=lam.flip(-1)[..., :8].float(), tr=M.diagonal(dim1=-2, dim2=-1).sum(-1).float().cpu(), hid=hid, t_b=t_b, W=W,
                        ids_sha=hashlib.sha256(np.asarray(ids[:L], np.int64).tobytes()).hexdigest()), fn)
        print(f'[sens188] {hid} L {L} W {W} {time.time() - t1:.1f}s top4 share {float((lam.flip(-1)[..., :4].sum(-1) / lam.sum(-1)).mean()):.3f}', flush=True)
        del out, lsm, M; torch.cuda.empty_cache()
    for h in hs: h.remove()


if __name__ == '__main__': main()
