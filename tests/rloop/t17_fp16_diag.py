"""E-0032 audit fix: why does the Qwen3-8B FP16 reference give NaN logits in float16? Plain HF model (no evaluator, no KV quant), bundle-0 short and long
prompts (map 0, orig), per-decoder-layer max |hidden| and finiteness in float16 vs bfloat16. Also the evaluator FP16 arch in float16 per-layer."""
import json, sys, os, torch, subprocess
sys.argv = [sys.argv[0], '--check-only', '--arm', 'fp16', '--budget', 'fp16', '--one-item']
OUT = '/home1/leesangjun/SJ/actquant/rloop/experiments/E-0032/results/fp16_diag'; os.makedirs(OUT, exist_ok=True)
ns = {}; src = open('tests/rloop/t17_passage_order_v2.py').read(); src = src[:src.index('# known-answer controls')]
ns['__file__'] = os.path.abspath('tests/rloop/t17_passage_order_v2.py'); exec(compile(src, 't17v2', 'exec'), ns)   # manifest, prompt builder, tokenizer only (check-only: no model)
b = ns['bundle'](0); mid, _ = ns['long_mid'](b); b['_mid'] = mid; tok = ns['tok']
P = {L: tok(ns['build'](b, False, 0, L), add_special_tokens=False)['input_ids'] for L in (False, True)}
from transformers import AutoModelForCausalLM
res = {}
for dt in ('float16', 'bfloat16', 'float32'):
  try:
    torch.cuda.reset_peak_memory_stats()
    mod = AutoModelForCausalLM.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B', torch_dtype=getattr(torch, dt), device_map={'': 0}); mod.eval()
    st = []
    hs = [l.register_forward_hook(lambda m, i, o, k=k: st.append((k, float(o[0].float().abs().max()), bool(torch.isfinite(o[0]).all())))) for k, l in enumerate(mod.model.layers)]
    for L in (False, True):
        st.clear()
        with torch.no_grad(): lg = mod(torch.tensor([P[L]], device='cuda'), logits_to_keep=1).logits[0, -1].float()
        first_bad = next((k for k, mx, ok in st if not ok), None)
        res[f'{dt}_{"long" if L else "short"}'] = dict(tokens=len(P[L]), per_layer_max_abs=[round(mx, 1) for _, mx, _ in st], first_nonfinite_layer=first_bad,
                                                       logits_finite=bool(torch.isfinite(lg).all()), AB=[float(lg[ns['tid']['A']]), float(lg[ns['tid']['B']])])
        print(dt, L, 'first_nonfinite_layer', first_bad, 'max', max(mx for _, mx, _ in st), 'finite', res[f'{dt}_{"long" if L else "short"}']['logits_finite'], flush=True)
    for h in hs: h.remove()
    res[dt + '_peak_bytes'] = int(torch.cuda.max_memory_allocated()); del mod; torch.cuda.empty_cache()
  except Exception as e:
    res[dt + '_error'] = repr(e)[:300]; print(dt, 'error', repr(e)[:300], flush=True); mod = None; torch.cuda.empty_cache()
json.dump(res, open(f'{OUT}/diag.json', 'w'), indent=1); print('[diag] done')
