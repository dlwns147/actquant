"""CPU unit test of sens98 on the tiny random model of test_score98: shapes, finiteness, monotone in width (Taylor 2 >= 4 on average), kvtuner error monotone, ma_curve non-increasing in k, curve[0] >= curve[1];
and the Taylor term is checked against a finite-difference of the loss for one layer / part (known answer: first-order change of the loss when K is replaced by Q(K) equals sum(dK * grad) within 5 %)."""
import os, json, torch, transformers as T
from transformers import AutoConfig
import sens98 as S, score98 as S8
torch.manual_seed(0)
c = AutoConfig.from_pretrained(os.environ['M4B']); tc = c.text_config
tc.hidden_size = 128; tc.intermediate_size = 256; tc.num_hidden_layers = 8; tc.layer_types = ['linear_attention'] * 3 + ['full_attention'] + ['linear_attention'] * 3 + ['full_attention']
tc.num_attention_heads = 4; tc.num_key_value_heads = 2; tc.head_dim = 64; tc.linear_num_key_heads = 2; tc.linear_num_value_heads = 4; tc.linear_key_head_dim = 32; tc.linear_value_head_dim = 32; tc.vocab_size = 300
m = T.Qwen3_5ForCausalLM(tc).to(torch.float32).eval(); att = [3, 7]
for p in m.parameters(): p.data.normal_(0, 0.08); p.requires_grad_(False)
m.model.layers[0].input_layernorm.weight.requires_grad_(True); S._wrap(); S.WIN = 256
ids = torch.randint(0, 300, (256,)).tolist(); res = {}
tay, loss = S.taylor(m, ids, att); res['taylor_finite'] = all(torch.isfinite(torch.tensor(v)).all().item() for j in tay for w in tay[j] for v in [tay[j][w]])
res['taylor_mean_by_width'] = {w: sum(sum(tay[j][w]) for j in tay) / 2 for w in S.WIDTHS}; res['taylor_2_gt_4'] = res['taylor_mean_by_width'][2] > res['taylor_mean_by_width'][4]
kv = S.kvtuner(m, ids, att); res['kvt_mean'] = {f'{p[0]}{p[1]}': sum(e) / len(e) for p, e in kv.items()}; res['kvt_22_gt_44'] = res['kvt_mean']['22'] > res['kvt_mean']['44']
mc = S.ma_curve(m, ids, att, group=64); res['ma_nonincreasing'] = all(mc[i] >= mc[i + 1] - 1e-12 for i in range(8)); res['ma_curve'] = mc
# finite-difference known answer (fp32 model): d loss / d eps of K_layer + eps * dK equals sum(dK * grad_K) of the Taylor pass (central difference, eps = 1e-3)
S._M.update(mode='taylor', store={}, att=set(att)); m.zero_grad(set_to_none=True); loss0 = S._forward(m, ids, None); loss0.backward(); k, gk = S._M['store'][att[0]][1], S._M['store'][att[0]][1].grad.clone(); S._M['mode'] = None
dK = torch.randn_like(k); lin = float((dK * gk).sum()); eps = 1e-3
def lossat(e):
    S._M.update(mode='fd', att=set(att), fd_layer=att[0], fd_eps=e, fd_dK=dK)
    with torch.no_grad(): v_ = float(S._forward(m, ids, None))
    S._M['mode'] = None; return v_
fd = (lossat(eps) - lossat(-eps)) / (2 * eps); res['fd_central'] = fd; res['fd_grad_dot'] = lin; res['fd_rel_err'] = abs(fd - lin) / max(abs(lin), 1e-12); res['fd_ok'] = res['fd_rel_err'] < 0.05
res['ok'] = all(v for k_, v in res.items() if k_ in ('taylor_finite', 'taylor_2_gt_4', 'kvt_22_gt_44', 'ma_nonincreasing', 'fd_ok'))
json.dump(res, open(os.environ['E98'] + '/results/tests/sens98_cpu.json', 'w'), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
