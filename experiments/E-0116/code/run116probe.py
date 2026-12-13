"""E-0116 exec_1 instrumented cap-reaching byte / compaction probe (one process = one arm). Built from E-0113 run113.py (eviction arms) and
E-0115 run115pk.py (PK); E-0113 / E-0111 code is IMPORTED, never edited.
  python run116probe.py --arm PK|snap|rkv --b B --items a.json[,b.json] --target-P P --out DIR [--k 0,1,..] [--cap 16384]
Item: the MATH TRAIN item (E-0113 calib113 / thr113; never a 'pm' item) whose prompt length is nearest --target-P (the arm's worst-binding P from
bytes116.json). ignore_eos=True and no stop token: every sequence reaches the cap (byte probe, not an accuracy run). Sampler otherwise as run113.
Eviction arms: B_b = run113's --Bb audit lut (bytes113.solve, what the verdict runs use). vllm113._evict_layer is wrapped: per compaction call and
row it records layer, P, retained decoded count before (c - P) and after (B_b), and the MEASURED CUDA allocation peak of the call above the
pre-call allocation (the fake-quant harness's transient: gathered copies, scorer, re-coding); E113_CHECK=1 validates every compaction.
Writes DIR/probe_<arm>.json (events, transient stats, codec dtypes, throughput, STATS)."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True, choices=['PK', 'snap', 'rkv']); p.add_argument('--b', type=int, default=3)
p.add_argument('--items', required=True); p.add_argument('--target-P', type=int, required=True); p.add_argument('--out', required=True)
p.add_argument('--k', default='0'); p.add_argument('--cap', type=int, default=16384); p.add_argument('--util', type=float, default=0.5)
p.add_argument('--res', default='/SSD/actquant_rloop/E-0111/code/reservation_pm.json'); p.add_argument('--mem', default='/SSD/actquant_rloop/E-0111/mem111.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
a = p.parse_args()
import torch
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
cands = []
for fi in a.items.split(','):
    for x in json.load(open(fi)):
        assert x['id'].startswith('mathtrain|'), x['id']
        ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        cands.append((abs(len(ids) - a.target_P), x['id'], x, ids))
cands.sort(key=lambda t: (t[0], t[1])); _, _, X, IDS = cands[0]; P = len(IDS)
allP = sorted(len(c[3]) for c in cands)
arm = 'PK' if a.arm == 'PK' else f'{a.arm}_b{a.b}'
print(f'[probe116] arm {arm} item {X["id"]} P {P} (target {a.target_P}; train prompt range {allP[0]}..{allP[-1]})', flush=True)
RP = json.load(open(a.res))['math']
EV = []; TR = []; INFO = {}
if a.arm == 'PK':
    pk = RP['arms']['PK']; os.environ['E111_PK'] = json.dumps(dict(bits=pk['bits'], T={str(l): pk['T'][str(l)] for l in range(8)})); os.environ['E111_LSTAR'] = '0'
    import vllm111 as V
    V.install('PK'); MOD = V; Bb = None
else:
    import bytes113, vllm113
    M = json.load(open(a.mem)); fixed = M['fp32_state']['bytes'] + M['conv_state_bf16']
    lut = [bytes113.solve(a.b, q, a.arm, RP['R'], fixed) for q in range(4096)]; Bb = lut[P]
    vllm113.install(a.b, a.arm, torch.tensor(lut, dtype=torch.int64, device='cuda')); MOD = vllm113; V = vllm113.V
    orig = vllm113._evict_layer
    def wrapped(kv_cache, K, V_, l, st, nkv, D):
        evr = st['evr']
        if 'codec' not in INFO:
            INFO['codec'] = dict(kv_cache_dtype=str(kv_cache.dtype), kv_cache_shape=list(kv_cache.shape), obs_ring_dtype=str(vllm113.T['ring'][l].dtype),
                                 kv_bits=vllm113.E['bits'], qmax=None if vllm113.E['bits'] is None else 2 ** vllm113.E['bits'] - 1, group=V.KVG,
                                 rotation='Hadamard 256 (vllm111)', scorer=vllm113.E['scorer'], obs=vllm113.E['obs'], win=vllm113.E['win'], pool=vllm113.E['pool'])
            try:
                from vllm.forward_context import get_forward_context
                for k_, m_ in get_forward_context().no_compile_layers.items():
                    kc = getattr(m_, 'kv_cache', None)
                    if isinstance(kc, (list, tuple)) and len(kc) == 2 and hasattr(kc[1], 'dtype') and kc[1].dim() >= 3:
                        INFO['codec'].update(gdn_conv_dtype=str(kc[0].dtype), gdn_ssm_dtype=str(kc[1].dtype), gdn_ssm_shape=list(kc[1].shape[1:])); break
            except Exception as ex: INFO['codec']['gdn_err'] = repr(ex)
        for r in evr:
            st1 = dict(st); st1['evr'] = [r]
            torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
            orig(kv_cache, K, V_, l, st1, nkv, D)
            torch.cuda.synchronize(); tr = torch.cuda.max_memory_allocated() - base
            c = int(st['cprev'][r]); P_ = int(st['P'][r]); b_ = int(st['Bb'][r])
            TR.append(tr)
            if l == 0: EV.append(dict(step=vllm113.STATS['steps'], row=r, P=P_, retained_before=c - P_, retained_after=b_, n_cand=c - P_ - vllm113.E['win'], transient_l0=tr))
    vllm113._evict_layer = wrapped
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
KS = [int(k) for k in a.k.split(',')]
MML = (P + a.cap + 16 + 1023) // 1024 * 1024
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=len(KS), max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', compilation_config={'cudagraph_mode': 'PIECEWISE'})
eng = llm.llm_engine
for k in KS:
    eng.add_request(f'p116r{k}', TokensPrompt(prompt_token_ids=IDS), SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.cap,
                    seed=64000 + int(X['idx']) + k, ignore_eos=True, skip_special_tokens=False, detokenize=False))
t0 = time.time(); fin = {}; cur = {}; marks = []; tl = t0
while len(fin) < len(KS):
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o in outs_:
        cur[o.request_id] = len(o.outputs[0].token_ids)
        if o.finished: fin[o.request_id] = dict(n_gen=len(o.outputs[0].token_ids), finish=o.outputs[0].finish_reason)
    if time.time() - tl > 30:
        tl = time.time(); g = sum(cur.values()); marks.append((round(tl - t0, 1), g)); print(f'[probe116] {tl - t0:.0f}s gen {g} ({g / (tl - t0):.0f} tok/s)', flush=True)
sec = time.time() - t0; gen = sum(cur.values())
pre = len(getattr(V, 'PREEMPTED', []))
rec = dict(arm=arm, item=X['id'], P=P, target_P=a.target_P, train_P_range=[allP[0], allP[-1]], ks=KS, B_b_run=Bb, finished=fin, sec=sec, gen_tokens=gen,
           tok_s=gen / sec, marks=marks, preempted=pre, torch_max_reserved=torch.cuda.max_memory_reserved(), gpu=torch.cuda.get_device_name(), host=os.uname().nodename,
           stats=dict(MOD.STATS), vstats=dict(V.STATS) if MOD is not V else None, codec=INFO.get('codec'),
           pk_T=None if a.arm != 'PK' else RP['arms']['PK']['T']['0'], pk_bits=None if a.arm != 'PK' else RP['arms']['PK']['bits'])
if a.arm != 'PK':
    rb = sorted(set(e['retained_before'] for e in EV)); ra = sorted(set(e['retained_after'] for e in EV))
    rec.update(n_compactions_l0=len(EV), retained_before_set=rb, retained_after_set=ra, first_eviction_step=EV[0]['step'] if EV else None,
               transient_max=max(TR) if TR else None, transient_min=min(TR) if TR else None, transient_n=len(TR), events=EV[:40] + (EV[-5:] if len(EV) > 45 else []))
os.makedirs(a.out, exist_ok=True)
json.dump(rec, open(f'{a.out}/probe_{arm}.json', 'w'), indent=1)
print(f'[probe116] done {arm}: {json.dumps({k: v for k, v in rec.items() if k not in ("events", "marks")})}', flush=True)
