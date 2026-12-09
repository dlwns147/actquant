"""E-0062 scorer driver (gs15, tf5 tree as cwd). The per-item generation and scoring are tests/rloop/e0013_score2.py's (E-0022's
scorer, --w_method awq --seed 0) line for line: same evaluator construction, ev.sample(arch), utils/helmet._tokenize prompt, greedy
mod.generate (same eos / newline stops, max_new_tokens, pad id), HELMET post_process and metric, first-token top-20 logits,
F.memory bytes. As E-0060 score60.py: utils.helmet.HELMET_DIR -> the HELMET copy and the evaluator's loss loaders emptied
(e0013_score2 never reads them). Added (prereg `Recorded`), read-only on the same logits:
  - per item: gold first-token log-prob and margin (gold logit minus best other) at step 0 and at the first CONTENT step
    (first gold token that is not whitespace; scored only when the generated prefix before it equals the gold prefix, else null
    with reason), over every gold answer (the best one kept); the decision-token margin (top-1 minus top-2 logit of the
    model's own first content token; reported for every task, it is the ICL label decision on icl_*), top-20 at that step;
  - per config: J (JSD to FP16, gov 16 x 8,192 + wiki 32 x 2,048, last 512 tokens, prefill + 4 stride-128 chunks through the
    model's KIVI cache: the project's eval_loss path as E-0051 run51.py phase_j, fake mode only, FP16 = plain fp16 model, sdpa),
    resident bytes (torch.cuda.memory_allocated after the build, minus the FP16 reference model) next to F.memory bytes.
Resumable: rows are appended per item to <out>/<cfg>.jsonl (flushed); a relaunch skips (task, cluster) rows already there and the
J phase when <out>/<cfg>.j.json exists. Work queue: configs are taken in cfgs.json order; a config is claimed by mkdir
<out>/claims/<cfg> (owner.json = run id), so several shards (GPUs) can work one list; launch.sh clears claims whose run id has
an end line in jobs.jsonl.
  python3 -u score62.py --cfgs <cfgs.json> --panel_dir <dir> --m 100 --out <dir> --run_id <id> [--only a,b] [--tasks ...] [--no_j] [--n_gov 16 --n_wiki 32]"""
import argparse, ast, hashlib, json, math, os, random, sys, time
from types import SimpleNamespace
t_start = time.time()
os.environ.setdefault('USE_HUB_KERNELS', '0')
HD = os.environ.get('E0062_HELMET_DIR', '/SSD/actquant_rloop/E-0038/HELMET')
assert os.path.isfile(f'{HD}/data.py'), f'HELMET copy missing at {HD}'
import numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'tests/rloop'))
ap = argparse.ArgumentParser(); ap.add_argument('--cfgs', required=True); ap.add_argument('--panel_dir', required=True)
ap.add_argument('--m', type=int, default=100); ap.add_argument('--out', required=True); ap.add_argument('--run_id', required=True)
ap.add_argument('--only', default=''); ap.add_argument('--no_j', action='store_true'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--n_gov', type=int, default=16); ap.add_argument('--n_wiki', type=int, default=32)
ap.add_argument('--jb_gov', type=int, default=4); ap.add_argument('--jb_wiki', type=int, default=8)
ap.add_argument('--j_inputs', default='/SSD/actquant_rloop/E-0051/nas/actquant/rloop/experiments/E-0051/results/inputs/qwen3.pt')
ap.add_argument('--tasks', nargs='+', default=['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150'])
a = ap.parse_args(); a.out = os.path.abspath(a.out); os.makedirs(f'{a.out}/claims', exist_ok=True)
import utils.helmet as UH
UH.HELMET_DIR = HD
import evaluator as EV
_init = EV.LlamaEvaluator.__init__
def _init_noloaders(self, *x, **kw):
    kw.update(datasets=[], precomputed_train_loaders={}, precomputed_test_loaders={})
    return _init(self, *x, **kw)
EV.LlamaEvaluator.__init__ = _init_noloaders
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype, set_seed, get_hfmodel
import model.tf5.convert as CV
import datasets
from transformers import AutoTokenizer
import e0013_frame as F
# tf5 compatibility shim for the fresh-AWQ build (E-0022's --w_method awq), applied only while run_awq runs: transformers 5
# decoder layers return a tensor where 4.51 returned a 1-tuple, so quant/awq_utils/pre_quant.py:184 `inps = layer(inps, **kw)[0]`
# took sample 0 of the calibration batch and the next layer failed (smoke 12-09: rotary size mismatch 32 vs 128). Inside run_awq
# the Qwen3 decoder layer returns (out,) as in 4.51; everything else (auto_scale / auto_clip already accept tuples) is unchanged.
import quant.awq as QA
from transformers.models.qwen3 import modeling_qwen3 as MQ3
_TUP = [False]; _layer_fwd = MQ3.Qwen3DecoderLayer.forward
def _layer_fwd_shim(self, *x, **kw):
    o = _layer_fwd(self, *x, **kw)
    return (o,) if _TUP[0] and torch.is_tensor(o) else o
MQ3.Qwen3DecoderLayer.forward = _layer_fwd_shim
_run_awq = QA.run_awq
def _run_awq_shim(*x, **kw):
    _TUP[0] = True
    try: return _run_awq(*x, **kw)
    finally: _TUP[0] = False
QA.run_awq = _run_awq_shim
# ---- = e0013_score2.py (w_method awq) ----
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; L = 16384
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
set_seed(a.seed)
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq'], 'kv': ['kivi', 'think']}, n_sample=128,
                    seqlen=2048, min_seqlen=0, datasets=[], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='cross_entropy', last_tokens=None, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
tok = AutoTokenizer.from_pretrained(f'{pth}/{m}', use_fast=True)
fcfg = F.load_cfg()
CFGS = json.load(open(a.cfgs))
if a.only: CFGS = [c for c in CFGS if c['name'] in a.only.split(',')]
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[L]
def load(task, S):
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', '')
    args = SimpleNamespace(max_test_samples=S, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
    df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    return data, name, int(c['generation_max_length']), stop_nl, metric
ITEMS = []; DATA = {}
for task in a.tasks:
    for x in open(f'{a.panel_dir}/panel_{task}.jsonl'):
        r = json.loads(x)
        if r['rank'] < a.m: ITEMS.append((task, r['cluster'], r['item'], r['input_sha256']))
    DATA[task] = load(task, 1)
print(f'[e62] {len(ITEMS)} items, {len(CFGS)} configurations; setup {time.time() - t_start:.0f}s; gpu {torch.cuda.get_device_name(0)}', flush=True)
nl = list({tok.convert_tokens_to_ids(t) for t in ('\n', 'Ċ', 'ĊĊ', '<0x0A>')} - {None, tok.unk_token_id})

def golds(item):
    g = item.get('answer', item.get('answers'))
    if isinstance(g, str) and g[:1] == '[':
        try: g = ast.literal_eval(g)
        except Exception: pass
    g = g if isinstance(g, (list, tuple)) else [g]
    return [str(x) for x in g if str(x).strip()]
def content_pos(ids):
    for j, t in enumerate(ids):
        if tok.decode([t]).strip(): return j
    return None
def lp_margin(z, t):
    lp = torch.log_softmax(z, -1); o = z.clone(); o[t] = -float('inf')
    return float(lp[t]), float(z[t] - o.max()), int(torch.argmax(o))
def signals(logits, gen_ids, item):
    s = {}
    z0 = logits[0][0].float()
    gp = content_pos(gen_ids); s['gen_content_step'] = gp
    if gp is not None and gp < len(logits):
        zc = logits[gp][0].float(); t2 = torch.topk(zc, 20); lpc = torch.log_softmax(zc, -1)
        s.update(decision_token=int(gen_ids[gp]), decision_margin=float(t2.values[0] - t2.values[1]), decision_lp=float(lpc[gen_ids[gp]]),
                 content_top20_ids=t2.indices.tolist(), content_top20_logits=t2.values.tolist())
    best = None
    for g in golds(item):
        ids = tok(' ' + g, add_special_tokens=False).input_ids
        if not ids: continue
        r = dict(gold=g, gold_ids_head=ids[:8])
        r['step0_gold_lp'], r['step0_gold_margin'], _ = lp_margin(z0, ids[0])
        p = content_pos(ids); r['gold_content_pos'] = p
        if p is None: r['content_reason'] = 'gold has no content token'
        elif list(gen_ids[:p]) != list(ids[:p]): r['content_reason'] = 'generated prefix differs from gold prefix'
        elif p >= len(logits): r['content_reason'] = 'generation ended before gold content step'
        else:
            r['gold_lp'], r['gold_margin'], r['best_other_id'] = lp_margin(logits[p][0].float(), ids[p]); r['content_reason'] = 'ok'
        key = (r.get('gold_lp') is not None, r.get('gold_lp', r['step0_gold_lp']))
        if best is None or key > best[0]: best = (key, r)
    if best: s.update(best[1])
    return s

# ---- J (E-0051 run51.py phase_j, fake mode) ----
ANS, STRIDE = 512, 128
A = JD = None
def jsd_lp(lp, lq):
    mm_ = torch.logaddexp(lp, lq) - math.log(2.0)
    return 0.5 * ((lp.exp() * (lp - mm_)).sum(-1) + (lq.exp() * (lq - mm_)).sum(-1))
def model_logits(M, X):
    P = X.shape[1] - ANS; cache = CV.make_kivi_cache(M.config)
    o = M(X[:, :P], cache=cache, use_cache=True, logits_to_keep=1); outs = [o.logits[:, -1:]]
    for s in range(P, X.shape[1], STRIDE):
        o = M(X[:, s:min(s + STRIDE, X.shape[1])], cache=cache, use_cache=True); outs.append(o.logits)
    ctype = type(cache).__name__; del cache, o
    return torch.cat(outs, 1)[:, :ANS], ctype
def phase_j(M, name):
    global A, JD
    if JD is None:
        JD = torch.load(a.j_inputs); JD = dict(gov=JD['gov'][:a.n_gov], wiki=JD['wiki'][:a.n_wiki])
    if A is None:
        A = get_hfmodel(f'{pth}/{m}', dtype=torch.float16, device_map={'': 0}, attn_implementation='sdpa', use_kernels=False); A.eval()
    if hasattr(M.config, 'kivi_config'): M.config.kivi_config.packing = False
    M.config.quant_kv_output = False
    res = dict(cfg=name, per_doc={}, ctype=None)
    for corpus, jb in (('gov', a.jb_gov), ('wiki', a.jb_wiki)):
        X = JD[corpus]; vals = []; agree = []
        for s in range(0, X.shape[0], jb):
            xb = X[s:s + jb].to('cuda:0')
            flp = torch.log_softmax(A(xb, use_cache=False, logits_to_keep=ANS + 1).logits[:, :-1].float(), -1)
            ql, res['ctype'] = model_logits(M, xb); qlp = torch.log_softmax(ql.float(), -1); del ql
            js = torch.stack([jsd_lp(flp[i], qlp[i]) for i in range(xb.shape[0])])
            vals += js.mean(1).tolist(); agree += (flp.argmax(-1) == qlp.argmax(-1)).float().mean(1).tolist()
            del flp, qlp, js; torch.cuda.empty_cache()
        res['per_doc'][corpus] = vals; res[f'J_{corpus}'] = float(np.mean(vals)); res[f'top1_agree_{corpus}'] = float(np.mean(agree))
        res[f'nonfinite_{corpus}'] = int(sum(not math.isfinite(v) for v in vals))
    return res

def claim(name):
    d = f'{a.out}/claims/{name}'
    try: os.mkdir(d)
    except FileExistsError:
        try: own = json.load(open(f'{d}/owner.json'))['run_id']
        except Exception: own = None
        return own == a.run_id
    json.dump(dict(run_id=a.run_id, host=os.uname().nodename, pid=os.getpid(), t=time.time()), open(f'{d}/owner.json', 'w')); return True

with torch.no_grad():
  for cf in CFGS:
    name = cf['name']; fo = f'{a.out}/{name}.jsonl'
    done = set()
    if os.path.exists(fo):
        for x in open(fo):
            try: r = json.loads(x); done.add((r['task'], r['cluster']))
            except Exception: pass
    todo = [it for it in ITEMS if (it[0], it[1]) not in done]
    need_j = not a.no_j and not os.path.exists(f'{a.out}/{name}.j.json')
    if not todo and not need_j: continue
    if not claim(name): print(f'[e62] {name}: claimed by another shard, skip', flush=True); continue
    t0 = time.time(); mod = ev.sample(cf['arch']); t_load = time.time() - t0
    resident = int(sum(p.numel() * p.element_size() for p in mod.parameters()) + sum(b.numel() * b.element_size() for b in mod.buffers()))  # weights as held (fake-quant: bf16)
    eos = mod.generation_config.eos_token_id; eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    mem = F.memory(fcfg, cf['arch']); t1 = time.time(); n_new = 0; bad_hash = 0
    with open(fo, 'a') as fw:
        for task, cl, item, want_sha in todo:
            data, tname, gen, stop_nl, metric = DATA[task]; ti0 = time.time()
            enc = UH._tokenize(dict(item), data, tok, L, gen).to(mod.device)
            out = mod.generate(**enc, max_new_tokens=gen, do_sample=False, num_beams=1, temperature=1.0, eos_token_id=eos + (nl if stop_nl else []),
                               pad_token_id=tok.pad_token_id or eos[0], return_dict_in_generate=True, output_logits=True)
            n_in = enc.input_ids.size(1); seq = out.sequences[0, n_in:]
            text = tok.decode(seq, skip_special_tokens=True)
            o = {'output': data['system_template'].format(**item) + text, 'input_len': n_in, 'output_len': int(seq.numel())}
            mets, others = data['post_process'](o, item)
            z = out.logits[0][0].float(); tv, tix = torch.topk(z, 20)
            sha = hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest(); bad_hash += sha != want_sha
            r = dict(cfg=name, task=task, cluster=cl, score=float(mets[metric]), metric=metric, metrics={k: float(v) for k, v in mets.items()},
                     parsed_output=others.get('parsed_output'), output=text, gen_ids=seq.tolist(), generated_tokens=int(seq.numel()), max_new_tokens=gen,
                     hit_max=bool(seq.numel() >= gen), context_tokens=n_in, answer=item.get('answer', item.get('answers')),
                     top20_ids=tix.tolist(), top20_logits=tv.tolist(), input_sha256=sha, input_sha256_ok=sha == want_sha, memory_bytes=mem,
                     sig=signals(out.logits, seq.tolist(), item), item_s=time.time() - ti0, run_id=a.run_id)
            fw.write(json.dumps(r, default=str) + '\n'); fw.flush(); n_new += 1
            del out, enc
    t_items = time.time() - t1
    jr = None
    if need_j:
        tj = time.time()
        try: jr = phase_j(mod, name); jr['seconds'] = time.time() - tj
        except Exception as e:
            import traceback; jr = dict(cfg=name, error=repr(e), tb=traceback.format_exc()[-2000:]); print(f'[e62] {name} J ERROR {e!r}', flush=True)
        if 'error' not in jr: json.dump(dict(jr, resident_bytes=resident, memory_bytes=mem), open(f'{a.out}/{name}.j.json', 'w'))
        else: json.dump(jr, open(f'{a.out}/{name}.j_error.json', 'w'))
    with open(f'{a.out}/timing.jsonl', 'a') as ft:
        ft.write(json.dumps(dict(cfg=name, run_id=a.run_id, t_sample_s=t_load, t_items_s=t_items, n_new_items=n_new,
                                 s_per_item=t_items / max(n_new, 1), j_s=(jr or {}).get('seconds'), resident_bytes=resident, memory_bytes=mem,
                                 bad_hash=bad_hash, gpu=torch.cuda.get_device_name(0), host=os.uname().nodename)) + '\n')
    sc = [json.loads(x)['score'] for x in open(fo)]
    print(f'[e62] {name}: {len(sc)} rows, mean {np.mean(sc):.4f}; sample {t_load:.0f}s, {n_new} new items {t_items:.0f}s '
          f'({t_items / max(n_new, 1):.2f} s/item), bad_hash {bad_hash}, J {None if not jr else {k: jr.get(k) for k in ("J_gov", "J_wiki", "error")}}', flush=True)
    del mod; torch.cuda.empty_cache()
print(f'[e62] done {time.time() - t_start:.0f}s', flush=True)
