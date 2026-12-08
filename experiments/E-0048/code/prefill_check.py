"""E-0048 prefill check (brief of exec_2; E-0045 exec_8 side fact: packed prefill with nothing quantized differs from fp at
step 0 by 0.21 / 0.38 logit while fake is bitwise fp). Step-0 logits (prefill, logits_to_keep=1) per arm:
  fp       converted model, no cache
  fake     TF5KIVIFakeCache
  old      TF5KIVIDynamicCache (pre-E-0048 packed cache: update() subtracts the per-layer key mean km IN PLACE and returns the
           centred keys, so the prefill SDPA attends with bf16(k - km))
  new      E-0048 PackedKIVICache (no km centring)
  centred  TF5KIVIFakeCache whose prefill update first does exactly old's `km = k.mean(2).unsqueeze(2); k -= km`
           (isolates the centring: centred == old bitwise would place the whole old-vs-fp step-0 gap in the centring)
Residual R = 128 (prereg) and R = Rbig (> prompt: nothing quantized), config b2_g128_s0_t0, json_kv prompts 2K / 16K seed 0.
  python3 -u prefill_check.py --models llama,qwen3,qwen25 --out <dir>"""
import argparse, gc, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import torch  # noqa: E402
from model.tf5.caches import TF5KIVIFakeCache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--models', default='llama,qwen3,qwen25'); ap.add_argument('--out', required=True)
ap.add_argument('--lengths', default='2048,16384'); ap.add_argument('--cfg', default='b2_g128_s0_t0')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
OUT = open(os.path.join(a.out, 'prefill_check.jsonl'), 'a')
dev = torch.device('cuda:0')


class CentredFake(TF5KIVIFakeCache):
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if len(self) <= layer_idx:  # prefill of this layer: old KIVIDynamicCache.update's centring, verbatim
            km = key_states.mean(dim=2).unsqueeze(2)
            key_states -= km
        return super().update(key_states, value_states, layer_idx, cache_kwargs)


for m in a.models.split(','):
    M, tok, mpath = C.load(m)
    C.convert(M, tok, m)
    info = C.env_info(M)
    for L in [int(x) for x in a.lengths.split(',')]:
        ids, ans = C.json_kv_prompt(tok, L, 0)
        x = torch.tensor([ids], device=dev)
        C.set_cfg(M, a.cfg, 'fake')
        ref = M(x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        for R in (128, 1 << 20):
            lg = {}
            for arm in ('fake', 'old', 'new', 'centred'):
                C.set_cfg(M, a.cfg, 'fake' if arm == 'centred' else arm)
                M.config.kivi_config.residual_length = R
                cache = CentredFake(M.config.kivi_config) if arm == 'centred' else C.make_cache(M, arm)
                lg[arm] = M(x, cache=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
                del cache; gc.collect(); torch.cuda.empty_cache()
            C.KP.uninstall()
            top = int(ref.argmax())
            srt = ref.topk(2).values
            for arm, v in lg.items():
                r = dict(model=m, L=L, R=R if R < (1 << 20) else 'big', arm=arm, max_dlogit_vs_fp=float((v - ref).abs().max()),
                         bitwise_fp=bool(torch.equal(v, ref)), top1_eq_fp=int(v.argmax()) == top,
                         lp_fp_top1=float(torch.log_softmax(v, -1)[top]), fp_lp_top1=float(torch.log_softmax(ref, -1)[top]),
                         fp_margin=float(srt[0] - srt[1]), max_dlogit_vs_old=float((v - lg['old']).abs().max()),
                         bitwise_old=bool(torch.equal(v, lg['old'])), gpu=info['gpu'], attn=info['attn_implementation'],
                         torch=info['torch'], transformers=info['transformers'])
                OUT.write(json.dumps(r) + '\n'); OUT.flush(); print('[prefill] ' + json.dumps(r), flush=True)
    del M; gc.collect(); torch.cuda.empty_cache()
print('[prefill] done', flush=True)
