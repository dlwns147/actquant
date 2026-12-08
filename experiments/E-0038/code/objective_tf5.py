"""E-0038 gs15 port (12-09, D-040/D-041; fix round 4 12-09 exec_8): the registered calibration objective on the transformers-5 stack.

Registered objective (prereg lines 13, 76): token-mean JSD vs full precision on the 16 COMPLETE eval windows
(results/menu/window_ids.json[1:]). Fix round 4: every valid next-token position of each window is scored (16,383 per window), not
only the last 512 as the reference tests/rloop/t13_dependency_poc.py phase_objective (and the 12-04 lock records) did.
Student: the reference's scored block repeated at every 512-token offset of the window (fwd_scored): for prefix Pn = 512 .. 15,872, one
prefill of x[:Pn] through the KIVI fake-quant cache, then the next 512 tokens through that cache; plus block 0 (positions 0..510, no
prefix). 16,383 positions per window, each scored once; the last block is exactly the reference's (so jsd_last512 reproduces it). Teacher: one full forward without cache of ev.model before any ev.sample (as the reference), all 16,383 positions per window,
bf16, held in CPU RAM for the whole run (~80 GB for 16 windows; ev.sample edits ev.model in place and also changes a deep copy).
jsd_tok: log m = logaddexp(log q, log p) - log 2 from the log-probabilities (no probability floor); identical inputs give 0 (asserted).
The window JSD = mean over its 16,383 positions; the endpoint objective `jsd` = mean of the 16 window values (all windows have the same
length, so this is the token mean). Also recorded (diagnostic, not used by the lock): `jsd_last512` = the same pass restricted to the
last 512 positions (the reference's scored set), per window and mean.
Records per endpoint: per-window JSD, top-1 agreement with the teacher, token-JSD quantiles, elapsed s, backend.
usage: python3 objective_tf5.py --endpoints <json list of {name, arch, arch_hash}> --out <jsonl> [--names a,b] [--repeat N] [--nwin K]
       (--nwin: smoke only, first K windows)
cwd: anywhere; the tf5 tree is E0038_SEARCH (default /SSD/actquant_rloop/E-0038/search_tf5)."""
import argparse, copy, json, math, os, sys, time
SEARCH = os.environ.get('E0038_SEARCH', '/SSD/actquant_rloop/E-0038/search_tf5')
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0038'
MP = '/SSD/huggingface/Qwen/Qwen3-8B'
AWQ = 'save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16'
NTOK = 16384; ANS = 512; CHUNK = 512
ap = argparse.ArgumentParser()
ap.add_argument('--endpoints', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--names', default=None); ap.add_argument('--repeat', type=int, default=1)
ap.add_argument('--windows', default=f'{E}/results/menu/window_ids.json'); ap.add_argument('--nwin', type=int, default=16)
a = ap.parse_args()
T0 = time.time()
def P(*x): print(f'[obj_tf5 {time.time() - T0:7.1f}s]', *x, flush=True)

os.environ.setdefault('USE_HUB_KERNELS', '0')
os.chdir(SEARCH); sys.path.insert(0, SEARCH); sys.path.insert(0, SEARCH + '/tests/rloop')
import torch, transformers
assert int(transformers.__version__.split('.')[0]) >= 5
import model.tf5 as MT5
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
import e0013_frame as F


def fwd_scored(mod, ids, lp, out):
    """Student over the complete window, every valid next-token position (0 .. NTOK-2) scored once against the teacher log-probs
    lp [NTOK-1, V]. Block 0: one forward of x[:CHUNK] (no prefix), positions 0 .. CHUNK-2. Block b = 1 .. NTOK/CHUNK-1: the
    reference scored block at prefix Pn = b*CHUNK, verbatim (one prefill of x[:Pn] through the KIVI cache, logits_to_keep=1, then
    x[Pn:Pn+CHUNK] through that cache), positions Pn-1 .. Pn+CHUNK-2. The last block (Pn = NTOK-ANS) is the reference's scored set,
    so jsd_last512 must equal the reference value. Each position reads a cache built by ONE prefill of everything before its
    block, as a benchmark prompt does (a running 512-token chunked cache builds ThinK masks / quantized groups differently)."""
    x = torch.tensor([ids], device='cuda')

    def score(s0, lq):
        lt = lp[s0:s0 + lq.shape[0]].float()
        out['jsd'].append(jsd_tok(lq, lt)); out['agree'].append((lq.argmax(-1) == lt.argmax(-1)).float())
        if s0 == NTOK - 1 - ANS: out['last_old'] = float(jsd_floor_old(lq, lt).mean())
    with torch.no_grad():
        o = mod(x[:, :CHUNK], attention_mask=torch.ones_like(x[:, :CHUNK]), use_cache=True)
        score(0, o.logits[0, :CHUNK - 1].float()); del o
        for Pn in range(CHUNK, NTOK, CHUNK):
            e = min(Pn + CHUNK, NTOK)
            o1 = mod(x[:, :Pn], attention_mask=torch.ones_like(x[:, :Pn]), use_cache=True, logits_to_keep=1)
            o2 = mod(x[:, Pn:e], attention_mask=torch.ones_like(x[:, :e]), past_key_values=o1.past_key_values, use_cache=True)
            score(Pn - 1, torch.cat([o1.logits[0, -1:], o2.logits[0, :-1]], 0).float()); del o1, o2


def fwd_teacher(mod, ids):
    x = torch.tensor([ids], device='cuda')
    with torch.no_grad():
        o = mod(x, use_cache=False)
    return o.logits[0, :NTOK - 1].to(torch.bfloat16)


def jsd_floor_old(lq, lp):
    """The reference's former jsd_tok (mixture probability floored at 1e-7). Diagnostic only (jsd_last512_floor_old): lets the smoke check
    that the last block reproduces the reference record exactly. Never used by the objective or the lock."""
    q, p = lq.log_softmax(-1), lp.log_softmax(-1)
    m = (0.5 * (q.exp() + p.exp())).clamp_min(1e-7).log()
    return 0.5 * ((q.exp() * (q - m)).sum(-1) + (p.exp() * (p - m)).sum(-1))


def jsd_tok(lq, lp):
    q, p = lq.log_softmax(-1), lp.log_softmax(-1)
    m = torch.logaddexp(q, p) - math.log(2)
    return 0.5 * ((q.exp() * (q - m)).sum(-1) + (p.exp() * (p - m)).sum(-1))


def main():
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import set_seed
    eps = json.load(open(a.endpoints))
    if a.names: eps = [e for e in eps if e['name'] in a.names.split(',')]
    assert eps, 'no endpoints selected'
    wins = json.load(open(a.windows))[1:]; assert len(wins) == 16 and all(len(w) == NTOK for w in wins)
    wins = wins[:a.nwin]
    cfg = F.load_cfg()
    config = json.load(open('config/qwen3.json'))['Qwen3-8B']; self_test(); enable_kv_rotation(parts='kv'); set_seed(0)
    ev = LlamaEvaluator(config, accelerator=Accelerator(), device_map={'': 0}, model_id=MP, method={'w': ['awq_table'], 'kv': ['kivi', 'think']},
                        datasets=[], precomputed_train_loaders={}, precomputed_test_loaders={}, dtype=torch.bfloat16,
                        bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
                        residual_length=128, attn_sink=8, k_quant_scheme='channel', v_quant_scheme='token', awq_table=AWQ)
    backend = MT5.describe(ev.model); backend['gpu'] = torch.cuda.get_device_name(0); backend['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES')
    P('backend', json.dumps(backend))
    # teacher: ev.model BEFORE any ev.sample (ev.sample edits ev.model in place, and a deep copy is changed by it too: exec_8 diagnostic
    # results/smoke/diag_last512.json, max|dlogit| 23.9 after sampling), all 16,383 positions per window, bf16, held in CPU RAM
    # (16 x 16,383 x 151,936 x 2 B = 80 GB; no disk). Checks: repeat-forward of window 0 equal; identity JSD ~ 0.
    t0 = time.time(); TEACH = [fwd_teacher(ev.model, ids).cpu() for ids in wins]; t_teacher = (time.time() - t0) / len(wins)
    teacher_repeat_maxdiff = float((fwd_teacher(ev.model, wins[0]).float().cpu() - TEACH[0].float()).abs().max())
    lt = TEACH[0][-ANS:].cuda().float(); ident = float(jsd_tok(lt, lt).abs().max()); del lt
    P('teacher', len(wins), 'windows,', round(t_teacher, 2), 's/window; repeat max|dlogit|', teacher_repeat_maxdiff, '; identity JSD max', ident)
    assert teacher_repeat_maxdiff == 0.0, teacher_repeat_maxdiff
    assert ident < 1e-6, ident
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'a') as f:
        for e in eps:
            assert F.arch_key(e['arch']) == e['arch_hash'], e['name']
            t1 = time.time(); mod = ev.sample(e['arch']).eval(); t_build = time.time() - t1
            assert mod.config.kivi_config.packing is False and mod.config.quant_kv_output is False
            for rep in range(a.repeat):
                t1 = time.time(); per, per512, old512, agree, toks, npos = [], [], [], [], [], []
                for k, ids in enumerate(wins):
                    lp = TEACH[k].cuda(); out = dict(jsd=[], agree=[], last_old=None)
                    fwd_scored(mod, ids, lp, out); del lp
                    j = torch.cat(out['jsd']); g = torch.cat(out['agree']); assert j.numel() == NTOK - 1, j.numel()
                    per.append(float(j.double().mean())); per512.append(float(j[-ANS:].double().mean())); old512.append(out['last_old'])
                    agree.append(float(g.mean())); toks.append(j.cpu()); npos.append(int(j.numel()))
                    P('window', e['name'], rep, k, round(per[-1], 8), 'last512', round(per512[-1], 8))
                tj = torch.cat(toks)
                r = dict(name=e['name'], arch_hash=e['arch_hash'], repeat=rep, bytes=F.memory(cfg, e['arch']), objective='complete_window',
                         n_windows=len(wins), n_positions_per_window=npos, chunk=CHUNK, jsd_per_window=per, jsd=sum(per) / len(per),
                         jsd_last512_per_window=per512, jsd_last512=sum(per512) / len(per512), jsd_last512_floor_old_per_window=old512,
                         top1_agree_per_window=agree, top1_agree=sum(agree) / len(agree),
                         token_jsd_q=dict((str(q), float(tj.quantile(q))) for q in (0.5, 0.9, 0.99)),
                         token_jsd_max=float(tj.max()), t_build_s=t_build, t_s=time.time() - t1, t_teacher_per_window_s=t_teacher,
                         teacher_repeat_maxdiff=teacher_repeat_maxdiff, jsd_identity_max=ident, platform='gs15 tf5', backend=backend,
                         peak_mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
                f.write(json.dumps(r) + '\n'); f.flush()
                P('objective', e['name'], rep, round(r['jsd'], 8), 'last512', round(r['jsd_last512'], 8), 'agree', round(r['top1_agree'], 4), round(r['t_s']))
            del mod; torch.cuda.empty_cache()
    P('done')


main()
