"""E-0019 (rloop, C-0039 / C-0071 / C-0072): capture the input of lm_head (output of the final RMSNorm) at exactly the positions the
J evaluator scores, on 4,096-token gov_report prose, for FP16 and the archived knapsack / s0le configs.

J protocol (twin/jr4k_plan_Qwen3-8B.json, the archived J): chat:gov_report, n_sample 128, seqlen 4096, min_seqlen 8192, prefill the
first 3584 tokens, then the last 512 tokens in 128-token chunks through the deployed KIVI + ThinK cache (residual 128, sink 8, KV
rotation); JSD over the shifted-loss-mask positions = the prefill's LAST position + the first 511 answer positions.

The probe wraps the unchanged evaluator (utils.eval.eval_loss): a forward hook on model.model.norm keeps the prefill's last row and
every chunk row; utils.eval.LOGIT_CAPTURE / LABEL_CAPTURE / PER_SEQ give the evaluated (masked) logits, targets and per-document J.
Rows are aligned to the mask with utils.eval.get_loss_mask on the same shifted labels.

Per doc set (heldout = J's held-out documents, disjoint from selection; selection = J's 16 search documents):
  reference (all-16 config, twice: FP16-vs-itself known answer), then each arm.
Saved per arm: H (float16, [doc, 512, 4096]), evaluated-logit top-6 ids / values, J_eval (evaluator's per-doc J vs the dense HF
teacher, PER_SEQ), J_eval recomputed from the captured logits, J_ref (JSD vs the FP16 reference pass, the archived ctxfid J), TR
(centred-logit MSE vs the reference pass), full-vocab argmax, gap-reconstruction errors. Reference also: FP16 top-6 ids and the
unique lm_head rows they use (float32).
    python tests/rloop/e0019_probe.py --docset heldout --arms fp16,knap:5.155 --out DIR [--ndoc 1]
"""
import argparse, csv, hashlib, json, math, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('--docset', required=True, choices=['heldout', 'selection'])
ap.add_argument('--arms', required=True, help='comma list; fp16 must come first')
ap.add_argument('--out', required=True)
ap.add_argument('--freeze', required=True, help='frozen_docs.json (written if missing, else asserted)')
ap.add_argument('--ndoc', type=int, default=None, help='smoke: first n documents only')
a = ap.parse_args()
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ['KV_STRIDE_KEEP'] = '1'                      # the cache default since 11-07; ctxfid (archived J) sets it explicitly
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from utils.loss import JSD
import utils.eval as _ue

m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
PLAN = {'selection': '../twin/jr4k_plan_Qwen3-8B.json', 'heldout': '../twin/heldout_plan_Qwen3-8B.json'}[a.docset]
plan = json.load(open(PLAN)); P = plan['protocol']; REF = plan['reference']
DOCS = P['doc_ids']
ARMS = {'knap': (f'save/awq_table/2611101700_{m}_{T_}_finals', {'4.548': '1', '5.155': '7', '5.357': '9', '5.762': '13'}),
        's0le': (f'save/awq_table/2611231600_{m}_{T_}_s0le', {'4.548': '0', '5.155': '3', '5.357': '4', '5.762': '6'})}
arms = a.arms.split(','); assert arms[0] == 'fp16'
def arch_of(name):
    if name == 'fp16': return REF
    w, b = name.split(':'); d, idx = ARMS[w][0], ARMS[w][1][b]
    row = next(r for r in csv.DictReader(open(d + '/archs.csv')) if r['idx'] == idx); assert row['budget'] == b, row['budget']
    return json.loads(row['arch_json'])

self_test(); enable_kv_rotation(parts='kv')
config = json.load(open('config/qwen3.json'))[m]; acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']},
                    seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'], datasets=[P['dataset']], dtype=process_dtype('bfloat16'),
                    bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
                    residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
                    loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16',
                    doc_ids=DOCS)
_ue.KEEP_LAST_PREFILL = True                           # as ctxfid (the archived J); the scored window reads only the prompt's last row
ds, W, S = P['dataset'], P['last_tokens'], P['stride']
docs = list(ev.train_loaders[ds]); assert len(docs) == len(DOCS)

# ---- freeze document ids + token hashes (before any arm pass) ----
fz = dict(docset=a.docset, doc_ids=list(DOCS), sha=[hashlib.sha256(x[0].cpu().numpy().astype(np.int64).tobytes()).hexdigest() for x in docs],
          ntok=[int(x[0].shape[1]) for x in docs])
allfz = json.load(open(a.freeze)) if os.path.exists(a.freeze) else {}
if a.docset in allfz:
    old = allfz[a.docset]; k = len(fz['sha'])
    assert old['doc_ids'][:k] == fz['doc_ids'] and old['sha'][:k] == fz['sha'], 'documents differ from the frozen manifest'
    print(f'[e0019] {a.docset}: {len(docs)} documents match the frozen manifest', flush=True)
else:
    allfz[a.docset] = fz; json.dump(allfz, open(a.freeze, 'w'), indent=1); print(f'[e0019] froze {a.docset}: {fz["doc_ids"]}', flush=True)
assert all(n == P['seqlen'] for n in fz['ntok']), fz['ntok']
nd = len(docs) if a.ndoc is None else a.ndoc
if a.ndoc is not None: _ue.DOC_SUBSET = set(range(nd)); docs = docs[:nd]   # smoke: score only the first n documents

# ---- scored-position mask per document (exactly eval_loss's, on the keep_last-cut labels) ----
prompt_len = P['seqlen'] - W
MASKS = []
for x, am, lab in docs:
    lab_cut = lab.cpu()[:, prompt_len - 1:]                     # keep_last cut (utils.eval)
    MASKS.append(_ue.get_loss_mask(lab_cut[0, 1:].contiguous(), last_tokens=W, device='cpu'))
print(f'[e0019] scored positions per doc: {[int(mk.sum()) for mk in MASKS]}', flush=True)

CAP = []
def hook(mod, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    CAP.append(h[0, -1:].detach().clone() if h.shape[1] > S else h[0].detach().clone())   # prefill: last row; chunks: all rows
jsd = JSD()

def run(name):
    arch = arch_of(name); mod = ev.sample(arch); mod.eval()
    norm = mod.model.norm; hd = norm.register_forward_hook(hook); head = mod.get_output_embeddings()
    CAP.clear(); _ue.LOGIT_CAPTURE = []; _ue.LABEL_CAPTURE = []; _ue.PER_SEQ = []
    t0 = time.time()
    try:
        with torch.no_grad():
            res, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func=P['loss_func'], stride=S, prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        Z, Y, J = _ue.LOGIT_CAPTURE, _ue.LABEL_CAPTURE, list(_ue.PER_SEQ)
    finally:
        hd.remove(); _ue.LOGIT_CAPTURE = None; _ue.LABEL_CAPTURE = None; _ue.PER_SEQ = None
    nch = W // S; assert len(CAP) == nd * (1 + nch), (len(CAP), nd)
    H = []
    for d in range(nd):
        hh = torch.cat(CAP[d * (1 + nch):(d + 1) * (1 + nch)], 0)          # 1 + 512 rows: prefill last, answer positions
        assert hh.shape[0] == 1 + W; hh = hh[:-1][MASKS[d].to(hh.device)]  # shift (drop the last row), then the loss mask
        assert hh.shape[0] == Z[d].shape[0], (hh.shape, Z[d].shape); H.append(hh)
    CAP.clear()
    return dict(H=H, Z=Z, Y=Y, J=J, res=float(list(res.values())[0]), head=head, secs=time.time() - t0)

os.makedirs(a.out, exist_ok=True)
GAP_TOL_ABS = 0.05                                        # fixed before any run: |rebuilt - evaluated| gap <= 2^-8 (|l1| + |lk|) + 0.05
summ = dict(docset=a.docset, doc_ids=list(DOCS[:nd]), arms={}, gap_tol_abs=GAP_TOL_ABS)

torch.set_grad_enabled(False)
ref = run('fp16'); head = ref['head']; Wt = head.weight.detach()                    # [V, 4096] bf16
rep = run('fp16')
# FP16 reference: top-6 of its evaluated logits (full vocabulary)
TOP6 = [torch.topk(z.cuda().float(), 6, -1) for z in ref['Z']]
ids6 = np.stack([t.indices.cpu().numpy() for t in TOP6]); val6 = np.stack([t.values.cpu().numpy() for t in TOP6])
uniq = np.unique(ids6); WR = Wt[torch.tensor(uniq, device=Wt.device)].float().cpu().numpy()
np.savez(f'{a.out}/{a.docset}_fp16_meta.npz', ids6=ids6, val6=val6, uniq=uniq, wrows=WR,
         labels=np.stack([y.numpy() for y in ref['Y']]), doc_ids=np.array(DOCS[:nd]))
REFZ = [z for z in ref['Z']]; REFARG = [z.cuda().float().argmax(-1).cpu() for z in REFZ]

def arm_stats(name, R):
    st = dict(J_eval=[round(x, 8) for x in R['J']], J_eval_mean_res=R['res'], J_eval_recomputed=[], J_eval_recomputed_fp32=[], J_ref=[], TR=[], top1_change=[], outside_top6=[],
              n_changed=[], gap_absmax=[], gap_viol=[], gap_rel_med=[], argmax_agree_rebuilt=[], h_absmax=[], dense_vs_ref_top1=[], secs=R['secs'])
    Hs = np.zeros((nd, W, 4096), np.float16); A1 = np.zeros((nd, W), np.int64)
    for d in range(nd):
        z = R['Z'][d].cuda().float(); zr = REFZ[d].cuda().float(); h = R['H'][d]
        dense = _ue._dense_seq(ev.dense_logits[ds], d, 0, z).float()
        st['J_eval_recomputed'].append(round(float(jsd(R['Z'][d].cuda(), _ue._dense_seq(ev.dense_logits[ds], d, 0, z))), 8))   # native dtype, as eval_loss
        st['J_eval_recomputed_fp32'].append(round(float(jsd(z, dense)), 8))
        lp, lq = zr.log_softmax(-1), z.log_softmax(-1); mm = torch.logsumexp(torch.stack([lp, lq]), 0) - math.log(2.0)
        st['J_ref'].append(round(float((0.5 * ((lp.exp() * (lp - mm)).sum(-1) + (lq.exp() * (lq - mm)).sum(-1))).mean()), 8)); del lp, lq, mm
        dz = z - zr; dz = dz - dz.mean(-1, keepdim=True); st['TR'].append(round(float((dz ** 2).mean()), 8)); del dz
        am = z.argmax(-1).cpu(); A1[d] = am.numpy(); ch = am != REFARG[d]
        in6 = (torch.tensor(ids6[d]) == am[:, None]).any(-1)
        st['top1_change'].append(float(ch.float().mean())); st['n_changed'].append(int(ch.sum()))
        st['outside_top6'].append(int((ch & ~in6).sum()))
        st['dense_vs_ref_top1'].append(float((dense.argmax(-1).cpu() == REFARG[d]).float().mean()))
        # gap reconstruction at FP16's top-6 ids: rebuilt from the captured state vs the evaluated logits
        I = torch.tensor(ids6[d], device=z.device); hf = h.float()
        lr = torch.einsum('pd,pkd->pk', hf, Wt[I].float())                     # rebuilt logits at the 6 ids
        le = z.gather(-1, I)                                                    # evaluated logits at the same ids
        gr, ge = lr[:, :1] - lr[:, 1:], le[:, :1] - le[:, 1:]
        tol = 2 ** -8 * (le[:, :1].abs() + le[:, 1:].abs()) + GAP_TOL_ABS
        st['gap_absmax'].append(float((gr - ge).abs().max())); st['gap_viol'].append(int(((gr - ge).abs() > tol).sum()))
        st['gap_rel_med'].append(float(((gr - ge).abs() / ge.abs().clamp_min(1e-3)).median()))
        full = (hf @ Wt.float().T) if d == 0 else None
        if full is not None: st['argmax_agree_rebuilt'].append(float((full.argmax(-1).cpu() == am).float().mean())); del full
        st['h_absmax'].append(float(h.abs().max())); Hs[d] = h.cpu().float().numpy().astype(np.float16)
        del z, zr, dense
    torch.cuda.empty_cache()
    return st, Hs, A1

for name, R in [('fp16', ref), ('fp16_repeat', rep)]:
    st, Hs, A1 = arm_stats(name, R); summ['arms'][name] = st
    np.savez(f'{a.out}/{a.docset}_{name}.npz', H=Hs, argmax=A1)
    print(f"[e0019] {a.docset} {name}: J_eval {np.mean(st['J_eval']):.6f} J_ref {np.mean(st['J_ref']):.2e} gap viol {sum(st['gap_viol'])} "
          f"absmax {max(st['gap_absmax']):.3f} {st['secs']:.0f}s", flush=True)
H0 = [h.float() for h in ref['H']]
summ['fp16_repeat_max_abs_state_diff'] = float(max((rep['H'][d].float() - H0[d]).abs().max() for d in range(nd)))
del rep
for name in arms[1:]:
    R = run(name); st, Hs, A1 = arm_stats(name, R); summ['arms'][name] = st; del R
    np.savez(f'{a.out}/{a.docset}_{name.replace(":", "_")}.npz', H=Hs, argmax=A1)
    print(f"[e0019] {a.docset} {name}: J_eval {np.mean(st['J_eval']):.6f} (recomp {np.mean(st['J_eval_recomputed']):.6f}) J_ref {np.mean(st['J_ref']):.6f} "
          f"TR {np.mean(st['TR']):.4f} top1chg {np.mean(st['top1_change']):.4f} gap viol {sum(st['gap_viol'])} absmax {max(st['gap_absmax']):.3f} {st['secs']:.0f}s", flush=True)
    json.dump(summ, open(f'{a.out}/{a.docset}_summary.json', 'w'), indent=1)
json.dump(summ, open(f'{a.out}/{a.docset}_summary.json', 'w'), indent=1)
print('[e0019] done', flush=True)
