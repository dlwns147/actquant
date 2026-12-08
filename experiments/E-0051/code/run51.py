"""E-0051 runner: one shard = a list of configurations of one model; each configuration runs in BOTH modes (fake =
TF5KIVIFakeCache + SDPA decode; packed = code/packed_ext.PackedCacheX + E-0048 kernels) on the same built model (same
weights, same inputs, same image, same GPU, sdpa prefill in both).
Phases (per configuration):
  sanity  gov window 0: prefill 7,680 tokens in each mode, compare per layer the K / V the decode reads (packed: unpacked
          + dequantised + un-rotated + masked; fake: its cache tensors) and the ThinK keep masks; then 1 decode step logits.
  j       JSD to FP16 (plain model loaded in torch.float16, one no-cache forward): gov 16 x 8,192 and wiki 32 x 2,048,
          last 512 tokens: prefill L - 512, then the 512 tokens in 4 stride-128 chunks through the cache (exec_9, launch_3
          issue 1: the project's eval_loss path; both modes; batches of --jb_gov / --jb_wiki windows). Registered value
          (exec_7, PI decision): the document mean over ALL 512 positions.
          Per token (all 512): JSD (nats), top-1 id, log p(top-1), top-1/top-2 margin of the mode; FP16 top-1.
  json    200 json_kv ~16K prompts, greedy 40 tokens (EOS stop), value parser = text up to the first '"'.
  niah    100 single-needle 32,752-token prompts, greedy 16 tokens, parser = first run of digits.
Writes <out>/<cfg>/: rows.jsonl (one line per item and mode), j_<corpus>.npz (per-token arrays), sanity.json, info.json.
  python3 -u run51.py --model qwen3|llama --cfgs a,b --inputs <dir> --out <dir> [--phases sanity,j,json,niah]
         [--n_gov 16 --n_wiki 32 --n_json 200 --n_niah 100]"""
import argparse, gc, json, math, os, re, subprocess, sys, time, traceback
import numpy as np

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, choices=['qwen3', 'llama']); ap.add_argument('--cfgs', required=True)
ap.add_argument('--inputs', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--phases', default='sanity,j,json,niah')
ap.add_argument('--n_gov', type=int, default=16); ap.add_argument('--n_wiki', type=int, default=32)
ap.add_argument('--n_json', type=int, default=200); ap.add_argument('--n_niah', type=int, default=100)
ap.add_argument('--jb_gov', type=int, default=4); ap.add_argument('--jb_wiki', type=int, default=8)
ap.add_argument('--json_new', type=int, default=40); ap.add_argument('--niah_new', type=int, default=16)
a = ap.parse_args()
a.out, a.inputs = os.path.abspath(a.out), os.path.abspath(a.inputs)  # run51 chdirs to SEARCH below
os.makedirs(a.out, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH = os.environ.get('E51_SEARCH', '/NAS/SJ/actquant/search_tf5')
os.chdir(SEARCH); sys.path.insert(0, SEARCH); sys.path.insert(0, HERE)
os.environ.setdefault("USE_HUB_KERNELS", "0")
import torch, transformers  # noqa: E402
assert int(transformers.__version__.split('.')[0]) >= 5
import model.tf5 as MT5  # noqa: E402  (installs the 4.51.3 sdpa under 'sdpa')
import model.tf5.convert as CV  # noqa: E402
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_grad_enabled(False)
from transformers import AutoTokenizer  # noqa: E402
from utils.func import get_hfmodel, process_dtype, set_seed  # noqa: E402
import packed_ext as PX  # noqa: E402

MP = {'qwen3': '/SSD/huggingface/Qwen/Qwen3-8B', 'llama': '/SSD/huggingface/meta-llama/Llama-3.1-8B-Instruct'}
CFGKEY = {'qwen3': ('config/qwen3.json', 'Qwen3-8B'), 'llama': ('config/llama.json', 'Llama-3.1-8B-Instruct')}
dev = torch.device('cuda:0')
ANS = 512
GiB = 2 ** 30
PH = a.phases.split(',')


def smi():
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return repr(e)


info = dict(model=a.model, args=vars(a), torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)), nvidia_smi=smi(),
            host=os.uname().nodename, gs15_gpus=os.environ.get('GS15_GPUS'), tf5_attn=MT5.ATTN)
print('[run51] ' + json.dumps(info), flush=True)
D = torch.load(os.path.join(a.inputs, f'{a.model}.pt'))
WIKI, GOV, JS, NH = D['wiki'][:a.n_wiki], D['gov'][:a.n_gov], D['json'][:a.n_json], D['niah'][:a.n_niah]
ALL = {c['name']: c for c in json.load(open(os.path.join(a.inputs, 'cfgs.json')))[a.model]}
CFGS = [ALL[n] for n in a.cfgs.split(',')]
tok = AutoTokenizer.from_pretrained(MP[a.model], use_fast=True)
set_seed(0)

# FP16 reference (plain bf16 model; sdpa) -------------------------------------------------------------------------------
A = None
if 'j' in PH:
    A = get_hfmodel(MP[a.model], dtype=torch.float16, device_map={'': 0}, attn_implementation='sdpa', use_kernels=False)
    A.eval()
    assert next(A.parameters()).dtype == torch.float16, next(A.parameters()).dtype
    info['fp_attn_implementation'] = A.config._attn_implementation
    info['fp_dtype'] = str(next(A.parameters()).dtype)

# evaluator model (KIVI + ThinK [+ AWQ table + sink 8 + Hadamard rotation for Qwen3]) --------------------------------------
from accelerate import Accelerator  # noqa: E402
from evaluator import LlamaEvaluator  # noqa: E402
cf, key = CFGKEY[a.model]
config = json.load(open(cf))[key]
if a.model == 'qwen3':
    from model.kv_rotation import enable_kv_rotation, self_test
    self_test(); enable_kv_rotation(parts='kv')
    gs = {'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}
    ev = LlamaEvaluator(config, accelerator=Accelerator(), device_map={'': 0}, model_id=MP[a.model], method={'w': ['awq_table'], 'kv': ['kivi', 'think']},
                        n_sample=128, seqlen=2048, min_seqlen=0, datasets=[], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                        group_size=gs, residual_length=128, attn_sink=8, k_quant_scheme='channel', v_quant_scheme='token', loss_func='cross_entropy',
                        awq_table='save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16')
else:
    gs = {'w': 128, 'k': [[32, 128], [32, 128], [32, 128]], 'v': [[32, 128], [32, 128], [32, 128]]}
    ev = LlamaEvaluator(config, accelerator=Accelerator(), device_map={'': 0}, model_id=MP[a.model], method={'w': ['fp16'], 'kv': ['kivi', 'think']},
                        n_sample=128, seqlen=2048, min_seqlen=0, datasets=[], dtype=process_dtype('bfloat16'), bits={'w': [16], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                        group_size=gs, residual_length=128, attn_sink=0, k_quant_scheme='channel', v_quant_scheme='token', loss_func='cross_entropy')
PX.install()
EOS = tok.eos_token_id
EOSL = set(EOS if isinstance(EOS, (list, tuple)) else [EOS])
gc_eos = getattr(ev.model, 'generation_config', None)
if gc_eos is not None and gc_eos.eos_token_id is not None:
    EOSL |= set(gc_eos.eos_token_id if isinstance(gc_eos.eos_token_id, (list, tuple)) else [gc_eos.eos_token_id])


def set_mode(M, mode):
    M.config.kivi_config.packing = (mode == 'packed')
    M.config.quant_kv_output = False


def new_cache(M):
    return CV.make_kivi_cache(M.config)


def tok_stats(lf):
    lp = torch.log_softmax(lf.float(), -1)
    t2 = torch.topk(lf.float(), 2, -1)
    return t2.indices[..., 0], lp.gather(-1, t2.indices[..., :1])[..., 0], t2.values[..., 0] - t2.values[..., 1], lp


def jsd_lp(lp, lq):
    m = torch.logaddexp(lp, lq) - math.log(2.0)
    return 0.5 * ((lp.exp() * (lp - m)).sum(-1) + (lq.exp() * (lq - m)).sum(-1))


STRIDE = 128  # the project's J: utils/eval.py eval_loss(prefill_prompt=True, last_tokens=512, stride=128)


def mode_logits(M, X):
    """X (b, L) -> (b, 512, V) logits, the project's J path (eval_loss, prefill_prompt + last_tokens 512 + stride 128):
    prefill L - 512 (its last logit kept: predicts token L - 512), then the last 512 tokens pushed through the cache in
    4 chunks of 128 (multi-token stride updates in both modes); logits of the chunks' positions L-512..L-2 predict tokens
    L-511..L-1; the last chunk's final logit (predicting beyond L) is dropped, as eval_loss's shift does. exec_9."""
    L = X.shape[1]
    P = L - ANS
    cache = new_cache(M)
    o = M(X[:, :P], cache=cache, use_cache=True, logits_to_keep=1)
    outs = [o.logits[:, -1:]]
    for s in range(P, L, STRIDE):
        o = M(X[:, s:min(s + STRIDE, L)], cache=cache, use_cache=True)
        outs.append(o.logits)
    ctype = type(cache).__name__
    nst = getattr(cache, 'n_stride_updates', None)
    del cache, o
    lg = torch.cat(outs, 1)[:, :ANS]
    assert lg.shape[1] == ANS, lg.shape
    return lg, f'{ctype}(stride_updates={nst})' if nst is not None else ctype


def phase_j(M, cdir, name):
    rows = []
    for corpus, X, jb in (('gov', GOV, a.jb_gov), ('wiki', WIKI, a.jb_wiki)):
        arr = {}
        for s in range(0, X.shape[0], jb):
            xb = X[s:s + jb].to(dev)
            fl = A(xb, use_cache=False, logits_to_keep=ANS + 1).logits[:, :-1]
            assert fl.shape[1] == ANS, fl.shape
            fp_nonfinite = int((~torch.isfinite(fl)).sum())
            ft1, _, _, flp = tok_stats(fl)
            del fl
            for mode in ('fake', 'packed'):
                set_mode(M, mode)
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
                ql, ctype = mode_logits(M, xb)
                torch.cuda.synchronize(); sec = time.time() - t0; peak = torch.cuda.max_memory_allocated() / GiB
                t1, l1, mg, qlp = tok_stats(ql)
                del ql
                assert qlp.shape[:2] == flp.shape[:2], (qlp.shape, flp.shape)  # aligned: both predict tokens L-512..L-1
                js = torch.stack([jsd_lp(flp[i], qlp[i]) for i in range(xb.shape[0])])
                del qlp
                nan = int((~torch.isfinite(js)).sum()) + fp_nonfinite
                for k, v in (('jsd', js), ('top1', t1), ('lp1', l1), ('margin', mg)):
                    arr.setdefault(f'{mode}_{k}', []).append(v.float().cpu() if k != 'top1' else v.int().cpu())
                for i in range(xb.shape[0]):
                    rows.append(dict(cfg=name, phase='j', corpus=corpus, item=f'{corpus}_{s + i:02d}', mode=mode, cache=ctype,
                                     value=float(js[i].mean()), n_tok=int(js.shape[1]), nan=nan, fp_nonfinite=fp_nonfinite,
                                     top1_agree_fp=float((t1[i] == ft1[i]).float().mean()),
                                     seconds_batch=sec, batch=int(xb.shape[0]), peak_GiB=peak))
                del js, t1, l1, mg
                torch.cuda.empty_cache()
            arr.setdefault('fp_top1', []).append(ft1.int().cpu())
            del flp
            print(f'[run51] {name} j {corpus} {s + xb.shape[0]}/{X.shape[0]} {time.time() - T0:.0f}s', flush=True)
        np.savez_compressed(os.path.join(cdir, f'j_{corpus}.npz'), **{k: torch.cat(v).numpy() for k, v in arr.items()})
    return rows


def greedy(M, ids, n_new):
    x = ids.view(1, -1).to(dev)
    cache = new_cache(M)
    o = M(x, cache=cache, use_cache=True, logits_to_keep=1)
    gen, lps, mgs, top5 = [], [], [], []
    last = o.logits[0, -1].float()
    for s in range(n_new):
        lp = torch.log_softmax(last, -1)
        t5 = torch.topk(last, 5)
        t = int(t5.indices[0])
        gen.append(t); lps.append(float(lp[t])); mgs.append(float(t5.values[0] - t5.values[1]))
        top5.append([[int(i) for i in t5.indices], [round(float(v), 3) for v in t5.values]])
        if t in EOSL or s == n_new - 1:
            break
        o = M(torch.tensor([[t]], device=dev), cache=cache, use_cache=True)
        last = o.logits[0, -1].float()
    ctype = type(cache).__name__
    del cache, o
    return gen, lps, mgs, top5, ctype


def parse_json(text):
    return text.split('"')[0].strip()


def parse_niah(text):
    m = re.search(r'\d+', text)
    return m.group(0) if m else ''


def phase_gen(M, name, kind):
    rows = []
    items, n_new, L = (JS, a.json_new, 16384) if kind == 'json' else (NH, a.niah_new, 32768)
    parse = parse_json if kind == 'json' else parse_niah
    for i, it in enumerate(items):
        assert int(it['ids'].numel()) + n_new <= L, (kind, i, int(it['ids'].numel()), n_new, L)  # registered context budget
        for mode in ('fake', 'packed'):
            set_mode(M, mode)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            gen, lps, mgs, top5, ctype = greedy(M, it['ids'], n_new)
            torch.cuda.synchronize(); sec = time.time() - t0
            text = tok.decode(gen, skip_special_tokens=True)
            pred = parse(text)
            rows.append(dict(cfg=name, phase=kind, item=f'{kind}_{i:03d}', mode=mode, cache=ctype, ctx=L, n_ctx=int(it['ids'].numel()),
                             depth=float(it['depth']), answer=it['answer'], pred=pred, value=float(pred == it['answer']),
                             gen_ids=gen, n_gen=len(gen), text=text, lp_chosen=lps, margin=mgs, top5=top5,
                             nan=int(any(not math.isfinite(x) for x in lps)), seconds=sec,
                             peak_GiB=torch.cuda.max_memory_allocated() / GiB))
            torch.cuda.empty_cache()
        if i % 20 == 0:
            print(f'[run51] {name} {kind} {i + 1}/{len(items)} {time.time() - T0:.0f}s exact fake/packed '
                  f'{sum(r["value"] for r in rows if r["mode"] == "fake")}/{sum(r["value"] for r in rows if r["mode"] == "packed")}', flush=True)
    return rows


def phase_sanity(M, name):
    """Prefill gov window 0 (L - 512 tokens) in each mode; compare the decode's K / V and masks per layer; 1 decode step."""
    x = GOV[:1].to(dev)
    P = x.shape[1] - ANS
    out = {}
    caches = {}
    logit = {}
    for mode in ('fake', 'packed'):
        set_mode(M, mode)
        cache = new_cache(M)
        o = M(x[:, :P], cache=cache, use_cache=True, logits_to_keep=1)
        l0 = o.logits[0, -1].float()
        o = M(x[:, P:P + 1], cache=cache, use_cache=True)
        logit[mode] = (l0, o.logits[0, -1].float())
        caches[mode] = cache
    fk, pk = caches['fake'], caches['packed']
    per = []
    nonfinite = []  # exec_8 (launch_2 issue 3): every nonfinite cache / logit value, by configuration, enters finalize's c4
    worst = dict(k_rel=0.0, v_rel=0.0)
    for li in range(M.config.num_hidden_layers):
        Kp, Vp = pk.dequant_kv(li)
        Kf, Vf = fk.key_states_quant_trans_cache[li], fk.value_states_quant_cache[li]
        rec = dict(layer=li, k_bits=M.config.kivi_config.k_bits[li], v_bits=M.config.kivi_config.v_bits[li],
                   k_group=M.config.kivi_config.k_group_size[li], v_group=M.config.kivi_config.v_group_size[li],
                   k_prune=int(M.config.kivi_config.k_pruning_dim[li] or 0), v_prune=int(M.config.kivi_config.v_pruning_dim[li] or 0),
                   rot_k=bool(pk.rot_k[li]), rot_v=bool(pk.rot_v[li]))
        for nm, A_, B_ in (('k', Kp, Kf), ('v', Vp, Vf)):
            # the fake cache holds the quantised part up to the last flush; the packed cache the same tokens
            if A_ is None or B_ is None:
                rec[nm] = dict(missing=[A_ is None, B_ is None]); continue
            n = min(A_.shape[2], B_.shape[2])
            d = (A_[:, :, :n].float() - B_[:, :, :n].float()).abs()
            rel = float(d.mean() / B_[:, :, :n].float().abs().mean().clamp_min(1e-12))
            nf_p, nf_f = int((~torch.isfinite(A_[:, :, :n].float())).sum()), int((~torch.isfinite(B_[:, :, :n].float())).sum())
            rec[nm] = dict(len_packed=int(A_.shape[2]), len_fake=int(B_.shape[2]), frac_equal=float((d == 0).float().mean()),
                           max_abs=float(d.max()), rel_mean=rel, nonfinite_packed=nf_p, nonfinite_fake=nf_f)
            if nf_p or nf_f or not math.isfinite(rel):  # exec_8: a NaN cache value is recorded (max() would hide it)
                nonfinite.append(dict(cfg=name, layer=li, what=f'{nm}_cache', nonfinite_packed=nf_p, nonfinite_fake=nf_f, rel_mean=rel))
            worst[f'{nm}_rel'] = rel if not math.isfinite(rel) else max(worst[f'{nm}_rel'], rel)
        km_f = fk.key_keep_mask_cache[li] if li < len(fk.key_keep_mask_cache) else None
        km_p = pk.key_keep_mask_cache[li]
        vm_f = fk.value_keep_mask_cache[li] if li < len(fk.value_keep_mask_cache) else None
        vm_p = pk.value_keep_mask_cache[li]
        rec['kmask_equal'] = None if km_f is None and km_p is None else bool(km_f is not None and km_p is not None and torch.equal(km_f, km_p))
        rec['vmask_equal'] = None if vm_f is None and vm_p is None else bool(vm_f is not None and vm_p is not None and torch.equal(vm_f, vm_p))
        per.append(rec)
    for mode in ('fake', 'packed'):
        for step, l_ in zip(('prefill', 'decode1'), logit[mode]):
            nf = int((~torch.isfinite(l_)).sum())
            if nf:
                nonfinite.append(dict(cfg=name, what=f'{step}_logits_{mode}', n=nf))
    d0 = (logit['fake'][0] - logit['packed'][0]).abs().max()
    d1 = (logit['fake'][1] - logit['packed'][1]).abs().max()
    for nm_, v_ in (('prefill_logit_maxabs', float(d0)), ('decode1_logit_maxabs', float(d1))):
        if not math.isfinite(v_):
            nonfinite.append(dict(cfg=name, what=nm_, value=v_))
    out = dict(cfg=name, layers=per, worst=worst, nonfinite=nonfinite, n_nonfinite=len(nonfinite),
               kmask_all_equal=all(r['kmask_equal'] in (None, True) for r in per),
               vmask_all_equal=all(r['vmask_equal'] in (None, True) for r in per),
               prefill_logit_maxabs=float(d0), decode1_logit_maxabs=float(d1),
               decode1_top1_same=bool(int(logit['fake'][1].argmax()) == int(logit['packed'][1].argmax())),
               k_frac_equal_min=min(r['k']['frac_equal'] for r in per if 'frac_equal' in r['k']),
               v_frac_equal_min=min(r['v']['frac_equal'] for r in per if 'frac_equal' in r['v']))
    del caches, fk, pk, logit
    return out


info['C'] = {}
for c in CFGS:
    name = c['name']
    cdir = os.path.join(a.out, name); os.makedirs(cdir, exist_ok=True)
    t0 = time.time()
    M = ev.sample(c['arch']); M.eval()
    kc = M.config.kivi_config
    rec = dict(build_s=time.time() - t0, attn_implementation=M.config._attn_implementation,
               kivi=dict(residual=kc.residual_length, sink=kc.sink, think=kc.enable_think, k_bits=list(kc.k_bits), v_bits=list(kc.v_bits),
                         k_group=list(kc.k_group_size), v_group=list(kc.v_group_size), k_prune=list(kc.k_pruning_dim),
                         v_prune=list(kc.v_pruning_dim)), errors=[])
    info['C'][name] = rec
    rows_f = open(os.path.join(cdir, 'rows.jsonl'), 'a')
    for ph in PH:
        try:
            tp = time.time()
            if ph == 'sanity':
                s = phase_sanity(M, name)
                json.dump(s, open(os.path.join(cdir, 'sanity.json'), 'w'), indent=1)
                rec['sanity'] = {k: v for k, v in s.items() if k != 'layers'}
                print(f'[run51] {name} sanity ' + json.dumps(rec['sanity']), flush=True)
            else:
                rows = phase_j(M, cdir, name) if ph == 'j' else phase_gen(M, name, ph)
                for r in rows:
                    rows_f.write(json.dumps(r) + '\n')
                rows_f.flush()
                for mode in ('fake', 'packed'):
                    rr = [r for r in rows if r['mode'] == mode]
                    rec[f'{ph}_{mode}'] = dict(n=len(rr), mean=float(np.mean([r['value'] for r in rr])) if rr else None,
                                               nan=sum(r['nan'] for r in rr))
            rec[f'{ph}_s'] = time.time() - tp
        except Exception as e:  # noqa: BLE001
            rec['errors'].append(dict(phase=ph, error=repr(e)[:500], tb=traceback.format_exc()[-3000:]))
            print(f'[run51] {name} {ph} ERROR {e!r}\n{traceback.format_exc()}', flush=True)
            gc.collect(); torch.cuda.empty_cache()
        json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1)
    rows_f.close()
    rec['seconds'] = time.time() - t0
    print(f'[run51] {name} done: ' + json.dumps({k: v for k, v in rec.items() if k not in ('kivi',)})[:1500], flush=True)
    json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1)
    gc.collect(); torch.cuda.empty_cache()
info['total_s'] = time.time() - T0
json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1)
n_err = sum(len(r['errors']) for r in info['C'].values())
print(f'[run51] DONE errors={n_err} {info["total_s"]:.0f}s', flush=True)
sys.exit(3 if n_err else 0)
