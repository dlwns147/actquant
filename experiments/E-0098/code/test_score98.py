"""CPU unit test of score98 on a tiny random Qwen3.5-style model (8 layers, attention at 3 and 7). Known answers: (1) specs {} = fp pass; (2) single-layer static spec = E-0097 score97.lp_pass(comp) bitwise; (3) chain with one stage = static; chain [16, ...] = the rotated fp path (differs from the model's sdpa only by the path floor, reported);
(4) chain 4 -> 2 equals static 4 before the switch and differs after; (5) keep all = chain fp path, keep none = static; (6) joint config differs from fp."""
import os, json, sys, torch, transformers as T
from transformers import AutoConfig
import score97 as S, score98 as S8
torch.manual_seed(0)
c = AutoConfig.from_pretrained(os.environ['M4B']); tc = c.text_config
tc.hidden_size = 128; tc.intermediate_size = 256; tc.num_hidden_layers = 8; tc.layer_types = ['linear_attention'] * 3 + ['full_attention'] + ['linear_attention'] * 3 + ['full_attention']
tc.num_attention_heads = 4; tc.num_key_value_heads = 2; tc.head_dim = 64; tc.linear_num_key_heads = 2; tc.linear_num_value_heads = 4; tc.linear_key_head_dim = 32; tc.linear_value_head_dim = 32; tc.vocab_size = 300
m = T.Qwen3_5ForCausalLM(tc).to(torch.bfloat16).eval(); att = [3, 7]
for p in m.parameters(): p.data.normal_(0, 0.08)
L, n = 70, 260; ids = torch.randint(0, 300, (L + n,)).tolist(); res = {}
fp = S.lp_pass(m, ids, L); fp8 = S8.lp_pass_cfg(m, ids, L, {}); res['fp_equal'] = bool(torch.equal(fp, fp8))
for (j, part, w) in ((0, 'K', 2), (1, 'V', 3), (1, 'K', 4)):
    a = S.lp_pass(m, ids, L, comp=(j, part, w), att=att); b = S8.lp_pass_cfg(m, ids, L, {att[j]: dict(kind='static', bk=w if part == 'K' else None, bv=w if part == 'V' else None)})
    res[f'single_{j}{part}{w}_bitwise'] = bool(torch.equal(a, b)); res[f'single_{j}{part}{w}_dnll'] = float((fp - a).mean())
st4 = S8.lp_pass_cfg(m, ids, L, S8.specs_static(att, [4, 4], [4, 4])); st2 = S8.lp_pass_cfg(m, ids, L, S8.specs_static(att, [2, 2], [2, 2]))
ch1 = S8.lp_pass_cfg(m, ids, L, S8.specs_chain(att, [[4]] * 2, [[]] * 2)); res['chain_one_stage_eq_static4'] = bool(torch.equal(ch1, st4))
chfp = S8.lp_pass_cfg(m, ids, L, S8.specs_chain(att, [[16, 2]] * 2, [[10 ** 9]] * 2)); res['path_floor_mean_abs_dlp_vs_sdpa'] = float((chfp - fp).abs().mean())
sw = L + 100; ch = S8.lp_pass_cfg(m, ids, L, S8.specs_chain(att, [[4, 2]] * 2, [[sw]] * 2))
# targets index i is position L-1+i predicted; its attention query position is L-1+i: before the switch (query p < sw) == static 4
k = sw - (L - 1); res['chain_before_switch_eq_static4'] = bool(torch.equal(ch[:k], st4[:k])); res['chain_after_switch_differs_static4'] = bool((ch[k:] != st4[k:]).any()); res['chain_after_switch_differs_static2'] = bool((ch[k:] != st2[k:]).any())
res['dnll_static4'] = float((fp - st4).mean()); res['dnll_static2'] = float((fp - st2).mean()); res['dnll_chain_4_2'] = float((fp - ch).mean())
Tn = L + n; kall = torch.ones(Tn, dtype=torch.bool); knone = torch.zeros(Tn, dtype=torch.bool)
ka = S8.lp_pass_cfg(m, ids, L, {a_: dict(kind='keep', bk=2, bv=2, keep=kall) for a_ in att}); kn = S8.lp_pass_cfg(m, ids, L, {a_: dict(kind='keep', bk=2, bv=2, keep=knone) for a_ in att})
res['keep_all_eq_chain_fp'] = bool(torch.equal(ka, chfp)); res['keep_none_eq_static2'] = bool(torch.equal(kn, st2))
kma = S8.lp_pass_cfg(m, ids, L, {a_: dict(kind='keepma', bk=2, bv=2, kper=0) for a_ in att}); res['keepma_k0_eq_static2'] = bool(torch.equal(kma, st2))
kma8 = S8.lp_pass_cfg(m, ids, L, {a_: dict(kind='keepma', bk=2, bv=2, kper=8) for a_ in att}); res['keepma_k8_differs'] = bool((kma8 != st2).any()); res['dnll_keepma_k8'] = float((fp - kma8).mean()); res['dnll_static2_again'] = float((fp - st2).mean())
res['joint_differs_fp'] = bool((st4 != fp).any()); res['ok'] = all(v for k_, v in res.items() if isinstance(v, bool))
os.makedirs(os.environ['E98'] + '/results/tests', exist_ok=True); json.dump(res, open(os.environ['E98'] + '/results/tests/score98_cpu.json', 'w'), indent=1); print(json.dumps(res, indent=1))
