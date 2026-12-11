"""CPU test of the SealKV row of score98 (official sealkv_hf TrellisQuantizer, block-mean path) on the tiny random model: known answers (1) window >= trace length: no sealed block -> equals the rotated fp path (E-0098 chain-fp path) bitwise; (2) sealed blocks present -> differs, dNLL finite;
(3) K4V4 dNLL <= K2V2 dNLL on the same trace is NOT asserted (random model); the value and the Viterbi backend used are recorded. Tiny head_dim 64 -> T = 64 (trellis row length), sink 16, window 32, block 16."""
import os, json, time, torch, transformers as T
from transformers import AutoConfig
import score98 as S8
torch.manual_seed(0); torch.set_num_threads(8)
c = AutoConfig.from_pretrained(os.environ['M4B']); tc = c.text_config
tc.hidden_size = 128; tc.intermediate_size = 256; tc.num_hidden_layers = 8; tc.layer_types = ['linear_attention'] * 3 + ['full_attention'] + ['linear_attention'] * 3 + ['full_attention']
tc.num_attention_heads = 4; tc.num_key_value_heads = 2; tc.head_dim = 64; tc.linear_num_key_heads = 2; tc.linear_num_value_heads = 4; tc.linear_key_head_dim = 32; tc.linear_value_head_dim = 32; tc.vocab_size = 300
m = T.Qwen3_5ForCausalLM(tc).to(torch.bfloat16).eval(); att = [3, 7]
for p in m.parameters(): p.data.normal_(0, 0.08)
L, n = 70, 130; ids = torch.randint(0, 300, (L + n,)).tolist(); res = {}
fpath = S8.lp_pass_cfg(m, ids, L, S8.specs_chain(att, [[16, 2]] * 2, [[10 ** 9]] * 2)); fp = S8.lp_pass_cfg(m, ids, L, {})
nowin = S8.lp_pass_cfg(m, ids, L, {a: dict(kind='seal', K=4, V=4, T=64, sink=16, window=1000, block=16) for a in att}); res['no_sealed_block_eq_rotated_fp_path'] = bool(torch.equal(nowin, fpath))
t0 = time.time(); sl = S8.lp_pass_cfg(m, ids, L, {a: dict(kind='seal', K=4, V=4, T=64, sink=16, window=32, block=16) for a in att}); res['sec_k4v4_tiny'] = time.time() - t0
res['sealed_differs_from_rotated_fp'] = bool((sl != fpath).any()); res['dnll_k4v4'] = float((fp - sl).mean()); res['dnll_finite'] = bool(torch.isfinite(sl).all())
from sealkv import trellis; res['viterbi_backend'] = {str(k): v for k, v in trellis._last_backend.items()}
from sealkv.rotation import matrices
Qz = S8._seal_quantizers(dict(K=4, V=4, T=64), 64); xx = torch.randn(1, 2, 8, 64); Hs, _ = matrices(xx.device, 64, 0); res['quantizer_rotation_eq_matrices_seed0'] = bool(torch.allclose(Qz['K'].rotation.apply(xx), (xx @ Hs), atol=1e-5))
res['ok'] = res['quantizer_rotation_eq_matrices_seed0'] and res['no_sealed_block_eq_rotated_fp_path'] and res['sealed_differs_from_rotated_fp'] and res['dnll_finite']
json.dump(res, open(os.environ['E98'] + '/results/tests/seal98_cpu.json', 'w'), indent=1); print(json.dumps(res, indent=1))
