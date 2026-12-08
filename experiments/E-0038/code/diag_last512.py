"""E-0038 fix round 4 diagnostic (exec_8): why does the complete-window pass's last block not reproduce the reference last-512 JSD?
On eval window 1 (reference gs15 last-512 JSD 0.10416533797979355 for dep7), compare:
 T_ref  = reference teacher: ev.model before any sample, logits_to_keep=513, rows [:512]
 T_full = full-length teacher (logits rows [-512:]) from ev.model before sample, and from the deep copy before / after ev.sample
 S_ref  = reference student (prefill 15,872 with logits_to_keep=1, then 512 through the cache), on a fresh model call
 S_after= the same S_ref after one block-0 forward (state carried between calls?)
 JSD old (1e-7 floor) and new (logaddexp) for each pair. Output: results/smoke/diag_last512.json"""
import copy, json, math, os, sys, time
sys.argv = [sys.argv[0], '--endpoints', '/SSD/actquant_rloop/work/rloop/experiments/E-0038/results/rank_v2/endpoints.json', '--out', '/dev/null']
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0038'
src = open(f'{E}/code/objective_tf5.py').read().replace('\nmain()\n', '\n')
exec(compile(src, 'objective_tf5.py', 'exec'))
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import set_seed
def jsd_old(lq, lp):
    q, p = lq.log_softmax(-1), lp.log_softmax(-1); m = (0.5 * (q.exp() + p.exp())).clamp_min(1e-7).log()
    return 0.5 * ((q.exp() * (q - m)).sum(-1) + (p.exp() * (p - m)).sum(-1))
def t_ref(mod, ids):
    x = torch.tensor([ids], device='cuda')
    with torch.no_grad(): return mod(x, use_cache=False, logits_to_keep=ANS + 1).logits[0, :ANS].float().to(torch.bfloat16)
def s_ref(mod, ids):
    x = torch.tensor([ids], device='cuda'); Pn = NTOK - ANS
    with torch.no_grad():
        o1 = mod(x[:, :Pn], attention_mask=torch.ones_like(x[:, :Pn]), use_cache=True, logits_to_keep=1)
        o2 = mod(x[:, Pn:], attention_mask=torch.ones_like(x), past_key_values=o1.past_key_values, use_cache=True)
        return torch.cat([o1.logits[0, -1:], o2.logits[0, :-1]], 0).float()
eps = {e['name']: e for e in json.load(open(f'{E}/results/rank_v2/endpoints.json'))}
ids = json.load(open(f'{E}/results/menu/window_ids.json'))[1:][1]
config = json.load(open('config/qwen3.json'))['Qwen3-8B']; self_test(); enable_kv_rotation(parts='kv'); set_seed(0)
ev = LlamaEvaluator(config, accelerator=Accelerator(), device_map={'': 0}, model_id=MP, method={'w': ['awq_table'], 'kv': ['kivi', 'think']},
                    datasets=[], precomputed_train_loaders={}, precomputed_test_loaders={}, dtype=torch.bfloat16, bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
                    residual_length=128, attn_sink=8, k_quant_scheme='channel', v_quant_scheme='token', awq_table=AWQ)
teacher = copy.deepcopy(ev.model).eval()
Tr = t_ref(ev.model, ids).float(); Tf = fwd_teacher(ev.model, ids)[-ANS:].float(); Tc0 = fwd_teacher(teacher, ids)[-ANS:].float()
mod = ev.sample(eps['dep7']['arch']).eval()
Tc1 = fwd_teacher(teacher, ids)[-ANS:].float(); Tr_c1 = t_ref(teacher, ids).float()
S1 = s_ref(mod, ids)
x = torch.tensor([ids], device='cuda')
with torch.no_grad(): mod(x[:, :CHUNK], attention_mask=torch.ones_like(x[:, :CHUNK]), use_cache=True)
S2 = s_ref(mod, ids)
out = dict(); P_ = lambda k, v: (out.__setitem__(k, v), print(k, v, flush=True))
P_('maxdiff T_full(ev.model) vs T_ref', float((Tf - Tr).abs().max())); P_('maxdiff T_copy_before vs T_ref', float((Tc0 - Tr).abs().max()))
P_('maxdiff T_copy_after_sample vs T_copy_before', float((Tc1 - Tc0).abs().max())); P_('maxdiff T_ref(copy after) vs T_ref', float((Tr_c1 - Tr).abs().max()))
P_('maxdiff S_after_block0 vs S_fresh', float((S2 - S1).abs().max()))
for tn, T in [('T_ref', Tr), ('T_full', Tf), ('T_copy_after', Tc1)]:
    P_(f'jsd_old(S_fresh,{tn})', float(jsd_old(S1, T).mean())); P_(f'jsd_new(S_fresh,{tn})', float(jsd_tok(S1, T).mean()))
P_('reference record window 1', 0.10416533797979355)
json.dump(out, open(f'{E}/results/smoke/diag_last512.json', 'w'), indent=1)
