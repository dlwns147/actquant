"""E-0038 gs15 port (12-09, D-040/D-041): the registered calibration objective on the transformers-5 stack.

Same objective as tests/rloop/t13_dependency_poc.py phase_objective (reference, not edited): token-mean JSD vs the
unquantized model on the last 512 tokens of the 16 eval windows (results/menu/window_ids.json[1:]); the student prefills
15,872 tokens through the KIVI fake-quant cache, then the 512 scored tokens; the teacher is one full forward without cache.
fwd_scored / fwd_teacher / jsd_tok are copied verbatim from the reference. Model build = the reference gpu_setup settings,
on the tf5 tree (model.tf5: KIVI + ThinK fake-quant path, the 4.51.3 sdpa registered under 'sdpa'; packing off).
Records per endpoint: per-window JSD, top-1 agreement with the teacher, token-JSD quantiles, elapsed s, backend.
usage: python3 objective_tf5.py --endpoints <json list of {name, arch, arch_hash}> --out <jsonl> [--names a,b] [--repeat N]
cwd: anywhere; the tf5 tree is E0038_SEARCH (default /SSD/actquant_rloop/E-0038/search_tf5)."""
import argparse, json, os, sys, time
SEARCH = os.environ.get('E0038_SEARCH', '/SSD/actquant_rloop/E-0038/search_tf5')
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0038'
MP = '/SSD/huggingface/Qwen/Qwen3-8B'
AWQ = 'save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16'
NTOK = 16384; ANS = 512
ap = argparse.ArgumentParser()
ap.add_argument('--endpoints', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--names', default=None); ap.add_argument('--repeat', type=int, default=1)
ap.add_argument('--windows', default=f'{E}/results/menu/window_ids.json')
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


def fwd_scored(mod, ids):
    x = torch.tensor([ids], device='cuda'); Pn = NTOK - ANS
    with torch.no_grad():
        o1 = mod(x[:, :Pn], attention_mask=torch.ones_like(x[:, :Pn]), use_cache=True, logits_to_keep=1)
        o2 = mod(x[:, Pn:], attention_mask=torch.ones_like(x), past_key_values=o1.past_key_values, use_cache=True)
        lg = torch.cat([o1.logits[0, -1:], o2.logits[0, :-1]], 0).float()
    del o1, o2
    return lg


def fwd_teacher(mod, ids):
    x = torch.tensor([ids], device='cuda')
    with torch.no_grad():
        o = mod(x, use_cache=False, logits_to_keep=ANS + 1)
    return o.logits[0, :ANS].float()


def jsd_tok(lq, lp):
    q, p = lq.log_softmax(-1), lp.log_softmax(-1)
    m = (0.5 * (q.exp() + p.exp())).clamp_min(1e-7).log()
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
    cfg = F.load_cfg()
    config = json.load(open('config/qwen3.json'))['Qwen3-8B']; self_test(); enable_kv_rotation(parts='kv'); set_seed(0)
    ev = LlamaEvaluator(config, accelerator=Accelerator(), device_map={'': 0}, model_id=MP, method={'w': ['awq_table'], 'kv': ['kivi', 'think']},
                        datasets=[], precomputed_train_loaders={}, precomputed_test_loaders={}, dtype=torch.bfloat16,
                        bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
                        residual_length=128, attn_sink=8, k_quant_scheme='channel', v_quant_scheme='token', awq_table=AWQ)
    backend = MT5.describe(ev.model); backend['gpu'] = torch.cuda.get_device_name(0); backend['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES')
    P('backend', json.dumps(backend))
    tdir = f'/SSD/actquant_rloop/E-0038/teacher_{os.getpid()}'; os.makedirs(tdir, exist_ok=True); tt = time.time()
    for k, ids in enumerate(wins): torch.save(fwd_teacher(ev.model, ids).to(torch.bfloat16).cpu(), f'{tdir}/w{k}.pt')
    t_teacher = time.time() - tt; P('teacher done', round(t_teacher, 1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    try:
        with open(a.out, 'a') as f:
            for e in eps:
                assert F.arch_key(e['arch']) == e['arch_hash'], e['name']
                t1 = time.time(); mod = ev.sample(e['arch']).eval(); t_build = time.time() - t1
                assert mod.config.kivi_config.packing is False and mod.config.quant_kv_output is False
                for rep in range(a.repeat):
                    t1 = time.time(); per, agree, toks = [], [], []
                    for k, ids in enumerate(wins):
                        lq = fwd_scored(mod, ids); lp = torch.load(f'{tdir}/w{k}.pt').cuda().float()
                        j = jsd_tok(lq, lp); per.append(float(j.mean())); toks.append(j.cpu())
                        agree.append(float((lq.argmax(-1) == lp.argmax(-1)).float().mean())); del lq, lp
                    tj = torch.cat(toks)
                    r = dict(name=e['name'], arch_hash=e['arch_hash'], repeat=rep, bytes=F.memory(cfg, e['arch']), jsd_per_window=per,
                             jsd=sum(per) / len(per), top1_agree_per_window=agree, top1_agree=sum(agree) / len(agree),
                             token_jsd_q=dict((str(q), float(tj.quantile(q))) for q in (0.5, 0.9, 0.99)), token_jsd_max=float(tj.max()),
                             t_build_s=t_build, t_s=time.time() - t1, t_teacher_s=t_teacher, platform='gs15 tf5', backend=backend,
                             peak_mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
                    f.write(json.dumps(r) + '\n'); f.flush(); P('objective', e['name'], rep, round(r['jsd'], 8), 'agree', round(r['top1_agree'], 4), round(r['t_s']))
                del mod; torch.cuda.empty_cache()
    finally:
        for k in range(len(wins)):
            if os.path.exists(f'{tdir}/w{k}.pt'): os.remove(f'{tdir}/w{k}.pt')
        os.rmdir(tdir)
    P('done')


main()
