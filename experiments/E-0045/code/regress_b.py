"""E-0045 (B) regression probe: the same script on the OLD image (torch 2.5.1 / transformers 4.51.3, 4.x path) and the NEW
image (torch 2.11 / transformers 5.26, model/tf5 path), on identical inputs (prep_b.py) from the search_tf5 tree.
Phase F (plain bf16 model A, before any KV conversion): per wiki window (2,048 tokens, 2,047 scored, one no-cache forward) and gov
window (8,192, last 512 scored): top-1 id, log p(top-1), top-2 margin per scored token; json_kv: greedy 64 tokens (output ids, text,
per-step chosen log p and top-1/top-2 margin, first-token top-20).
Phase C (configurations, evaluator path: LlamaEvaluator.sample = AWQ table + KIVI + ThinK + sink 8 + Hadamard rotation; Llama: fp16
weights + KIVI 2-bit / ThinK-64): wiki = stride 512 from 0 (prefill + 3 stride chunks), gov = prefill 7,680 + one 512 answer chunk
(utils/eval prefill_prompt mode); per scored token JSD(FP16 || config) against model A recomputed on the same window, the
config's top-1 id and log p(top-1); json_kv greedy as in F with the KIVI cache.
Writes <out>/F.npz, F_json.jsonl, C_<cfg>.npz, C_<cfg>_json.jsonl, info.json, per_window.jsonl.
  python3 -u regress_b.py --model qwen3 --inputs <dir> --out <dir> [--cfgs all|none|a,b] [--n_wiki 32 --n_gov 16 --n_json 32]"""
import argparse, json, os, subprocess, sys, time
import numpy as np

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, choices=['qwen3', 'llama']); ap.add_argument('--inputs', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--cfgs', default='all')
ap.add_argument('--n_wiki', type=int, default=32); ap.add_argument('--n_gov', type=int, default=16); ap.add_argument('--n_json', type=int, default=32)
ap.add_argument('--skip_fp', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
SEARCH = '/NAS/SJ/actquant/search_tf5'
os.chdir(SEARCH); sys.path.insert(0, SEARCH)
os.environ.setdefault("USE_HUB_KERNELS", "0")  # tf5 from_pretrained kernelize()s by default (hub, offline fails; swaps layers)
import torch, transformers
TF5 = int(transformers.__version__.split('.')[0]) >= 5
if TF5:
    import model.tf5 as MT5  # installs the 4.51.3 sdpa under 'sdpa'
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_grad_enabled(False)
from transformers import AutoTokenizer
from utils.func import get_hfmodel, process_dtype, set_seed

MP = {'qwen3': '/SSD/huggingface/Qwen/Qwen3-8B', 'llama': '/SSD/huggingface/meta-llama/Llama-3.1-8B-Instruct'}
CFGKEY = {'qwen3': ('config/qwen3.json', 'Qwen3-8B'), 'llama': ('config/llama.json', 'Llama-3.1-8B-Instruct')}
dev = torch.device('cuda:0')


def smi():
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return repr(e)


info = dict(model=a.model, tf5=TF5, torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
            nvidia_smi=smi(), host=os.uname().nodename, slurm_job=os.environ.get('SLURM_JOB_ID'), attn=(MT5.ATTN if TF5 else 'sdpa(4.51.3)'),
            kv_stride_keep=os.environ.get('KV_STRIDE_KEEP', '1'))
try:
    import kivi_gemv; info['kivi_gemv'] = kivi_gemv.__file__
except Exception as e:  # noqa: BLE001
    info['kivi_gemv'] = repr(e)[:200]
print('[regress] ' + json.dumps(info), flush=True)

D = torch.load(os.path.join(a.inputs, f'{a.model}.pt'))
WIKI, GOV, JS = D['wiki'][:a.n_wiki], D['gov'][:a.n_gov], D['json'][:a.n_json]
CFGS = json.load(open(os.path.join(a.inputs, 'cfgs.json')))[a.model]
if a.cfgs == 'none':
    CFGS = []
elif a.cfgs != 'all':
    keep = a.cfgs.split(','); CFGS = [c for c in CFGS if c['name'] in keep]
tok = AutoTokenizer.from_pretrained(MP[a.model], use_fast=True)
set_seed(0)
torch.cuda.reset_peak_memory_stats()
A = get_hfmodel(MP[a.model], dtype=torch.bfloat16, device_map={'': 0}); A.eval()
info['fp_attn_implementation'] = A.config._attn_implementation
if TF5:
    info['hub_kernels'] = MT5.hub_kernels_active(A)
EOS = A.generation_config.eos_token_id; EOS = list(EOS) if isinstance(EOS, (list, tuple)) else [EOS]
GOV_ANS = 512


def tok_stats(logits):
    """logits (N, V) -> top-1 id, log p(top-1), top1-top2 logit margin (float32)."""
    lf = logits.float(); lp = torch.log_softmax(lf, -1)
    t2 = torch.topk(lf, 2, -1)
    return t2.indices[:, 0].int(), lp.gather(-1, t2.indices[:, :1])[:, 0], (t2.values[:, 0] - t2.values[:, 1])


def jsd(lp_logits, lq_logits, chunk=512):
    out = []
    for s in range(0, lp_logits.shape[0], chunk):
        lp = torch.log_softmax(lp_logits[s:s + chunk].float(), -1); lq = torch.log_softmax(lq_logits[s:s + chunk].float(), -1)
        m = torch.logaddexp(lp, lq) - np.log(2.0)
        out.append(0.5 * ((lp.exp() * (lp - m)).sum(-1) + (lq.exp() * (lq - m)).sum(-1)))
    return torch.cat(out)


def fp_logits(x, kind):
    x = x.view(1, -1).to(dev)
    if kind == 'wiki':
        return A(x, use_cache=False).logits[0, :-1]
    return A(x, use_cache=False, logits_to_keep=GOV_ANS + 1).logits[0, :-1]


def cfg_logits(M, x, kind):
    x = x.view(1, -1).to(dev)
    if kind == 'wiki':
        outs, cache = [], None
        for s in range(0, x.shape[1], 512):
            o = M(x[:, s:s + 512], past_key_values=cache, use_cache=True); outs.append(o.logits[0]); cache = o.past_key_values
        return torch.cat(outs, 0)[:-1]
    P = x.shape[1] - GOV_ANS
    o1 = M(x[:, :P], use_cache=True, logits_to_keep=1)
    o2 = M(x[:, P:], past_key_values=o1.past_key_values, use_cache=True)
    return torch.cat([o1.logits[0, -1:], o2.logits[0]], 0)[:-1]


def gen_json(M, tag):
    rows = []
    for i, j in enumerate(JS):
        ids = j['ids'].view(1, -1).to(dev); t0 = time.time()
        g = M.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=64, do_sample=False, num_beams=1, temperature=None,
                       top_p=None, top_k=None, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else EOS[0],
                       eos_token_id=EOS, return_dict_in_generate=True, output_logits=True)
        seq = g.sequences[0, ids.shape[1]:]
        L = torch.stack([x[0] for x in g.logits]).float()
        top1, lp1, mg = tok_stats(L)
        lp_chosen = torch.log_softmax(L, -1).gather(-1, seq.view(-1, 1).to(L.device))[:, 0]
        text = tok.decode(seq, skip_special_tokens=True)
        tv, ti = torch.topk(L[0], 20)
        rows.append(dict(cfg=tag, unit=f'json_{i:02d}', depth=j['depth'], n_ctx=int(ids.shape[1]), gen_ids=seq.tolist(), n_gen=int(seq.numel()),
                         text=text, answer=j['answer'], exact=bool(j['answer'] in text), lp_chosen=lp_chosen.tolist(), margin=mg.tolist(),
                         top20_ids=ti.tolist(), top20_logits=tv.tolist(), seconds=time.time() - t0))
        del g, L
    return rows


def save_npz(path, d):
    np.savez_compressed(path, **{k: (v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in d.items()})


PW = open(os.path.join(a.out, 'per_window.jsonl'), 'a')
# ---------------- Phase F ----------------
if not a.skip_fp:
    F = {}
    for kind, X in (('wiki', WIKI), ('gov', GOV)):
        tops, lps, mgs, secs = [], [], [], []
        for w in range(X.shape[0]):
            t0 = time.time(); lg = fp_logits(X[w], kind); t1, l1, m = tok_stats(lg); torch.cuda.synchronize(); secs.append(time.time() - t0)
            tops.append(t1); lps.append(l1); mgs.append(m)
            PW.write(json.dumps(dict(phase='F', cfg='fp16', kind=kind, unit=f'{kind}_{w:02d}', n_scored=int(lg.shape[0]), seconds=secs[-1])) + '\n')
            del lg
        F[f'{kind}_top1'] = torch.stack(tops); F[f'{kind}_lp1'] = torch.stack(lps); F[f'{kind}_margin'] = torch.stack(mgs)
        F[f'{kind}_seconds'] = np.array(secs)
    save_npz(os.path.join(a.out, 'F.npz'), F)
    rows = gen_json(A, 'fp16')
    with open(os.path.join(a.out, 'F_json.jsonl'), 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    info['F_peak_mem_GiB'] = torch.cuda.max_memory_allocated() / 2**30
    info['F_json_exact'] = sum(r['exact'] for r in rows)
    print(f'[regress] F done: json exact {info["F_json_exact"]}/{len(rows)}; {time.time() - T0:.0f}s', flush=True)
    json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1)

# ---------------- Phase C ----------------
if CFGS:
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    cf, key = CFGKEY[a.model]
    config = json.load(open(cf))[key]; self_test(); enable_kv_rotation(parts='kv')
    set_seed(0)
    gs = {'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}
    if a.model == 'qwen3':
        ev = LlamaEvaluator(config, accelerator=Accelerator(), device_map={'': 0}, model_id=MP[a.model], method={'w': ['awq_table'], 'kv': ['kivi', 'think']},
                            n_sample=128, seqlen=2048, min_seqlen=0, datasets=[], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                            group_size=gs, residual_length=128, attn_sink=8, k_quant_scheme='channel', v_quant_scheme='token', loss_func='cross_entropy',
                            awq_table='save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16')
    else:
        ev = LlamaEvaluator(config, accelerator=Accelerator(), device_map={'': 0}, model_id=MP[a.model], method={'w': ['fp16'], 'kv': ['kivi', 'think']},
                            n_sample=128, seqlen=2048, min_seqlen=0, datasets=[], dtype=process_dtype('bfloat16'), bits={'w': [16], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                            group_size=gs, residual_length=128, attn_sink=8, k_quant_scheme='channel', v_quant_scheme='token', loss_func='cross_entropy')
    for c in CFGS:
        t0 = time.time(); torch.cuda.reset_peak_memory_stats(); M = ev.sample(c['arch']); M.eval(); t_build = time.time() - t0
        info.setdefault('C', {})[c['name']] = dict(build_s=t_build, attn_implementation=M.config._attn_implementation,
                                                   kivi=dict(residual=M.config.kivi_config.residual_length, sink=M.config.kivi_config.sink,
                                                             think=M.config.kivi_config.enable_think))
        C = {}
        for kind, X in (('wiki', WIKI), ('gov', GOV)):
            js, tops, lps, secs = [], [], [], []
            for w in range(X.shape[0]):
                t1 = time.time()
                lq = cfg_logits(M, X[w], kind); lp = fp_logits(X[w], kind)
                j = jsd(lp, lq); t, l, _ = tok_stats(lq); torch.cuda.synchronize(); secs.append(time.time() - t1)
                js.append(j); tops.append(t); lps.append(l)
                PW.write(json.dumps(dict(phase='C', cfg=c['name'], kind=kind, unit=f'{kind}_{w:02d}', jsd=float(j.mean()), n_scored=int(j.numel()),
                                         seconds=secs[-1])) + '\n'); PW.flush()
                del lq, lp
            C[f'{kind}_jsd'] = torch.stack(js); C[f'{kind}_top1'] = torch.stack(tops); C[f'{kind}_lp1'] = torch.stack(lps); C[f'{kind}_seconds'] = np.array(secs)
        save_npz(os.path.join(a.out, f'C_{c["name"]}.npz'), C)
        rows = gen_json(M, c['name'])
        with open(os.path.join(a.out, f'C_{c["name"]}_json.jsonl'), 'w') as f:
            for r in rows: f.write(json.dumps(r) + '\n')
        info['C'][c['name']].update(peak_mem_GiB=torch.cuda.max_memory_allocated() / 2**30, json_exact=sum(r['exact'] for r in rows),
                                    wiki_jsd=float(C['wiki_jsd'].mean()), gov_jsd=float(C['gov_jsd'].mean()), seconds=time.time() - t0)
        print(f'[regress] {c["name"]}: ' + json.dumps(info['C'][c['name']]), flush=True)
        json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1)
info['total_s'] = time.time() - T0
json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1)
print('[regress] DONE', flush=True)
