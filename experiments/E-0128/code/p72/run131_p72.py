"""E-0128 p72 COPY of run131.py + env E72_TOPK=k (k=5): top-k logprob sidecar <TAG>_topk.jsonl. Unset = identical to run131.py. NOTE: vLLM logprobs=k returns the sampled token too (k+1 entries), the dump keeps the k best.
E-0125 p1: COPY of E-0121 run121.py + env E125_FQ=1: state plans (--s32 <plan>) run on fq125 (in-place fake quant on vLLM's native fp32 state,
fused decode kernel) instead of vllm111 codec store + s32_118 shadow; --state SPK with E125_FQ=1 needs --s32 <S-9 plan>. Everything else unchanged.
E-0121 docstring: E-0121 p1 runner = COPY of E-0118 run118.py (same prompts, sampler, seeds 64000 + idx + k, engine settings, row fields) with the KV menu of
D-097 and the joint plans: --kv PK | PK432 | K4 | K3 | K2 | MIX (--kvplan <json W [8][4][2]>) | REF2 | REF3 | REF4 (E-0113 uniform path) | NONE;
--state fp32 | SPK (S-9, GGA@4+PW) | S20 | S30 | <name> (any GGA plan with fp32 heads via s32_118: --s32 <plan.pt> --state-bytes <plan bytes>).
KV schedule + SnapKV-D fallback per (kv, state, M) from sched121 (bytes116 ledger); --mb 0 = no cap (lut None, nothing evicted).
Trace mode (--trace <ids.pt> --prompt-len 128): every calibration sequence is fed as prompt ids[:128] + vLLM trace replay of ids[128:]
(SamplingParams.trace_decode_token_ids, LLM(enable_trace_replay=True)): the cache path of the arm runs exactly as in generation but the tokens
are the trace. A wrapper on the GPU sampler reads the raw logits of every step: --teacher <out.pt> stores the top-64 log-probs (fp32
log_softmax) per (sequence, step); --jsd <teacher.pt> computes per (sequence, step) the Jensen-Shannon divergence (nats) between the teacher
and this arm on the 65-bucket partition {teacher top-64 tokens, rest} (a coarsening: <= the full-vocabulary JSD), plus the forced-token NLL.
  python run121.py --kv K3 --state SPK --mb 128 --items F --out D [--k 0,1,2] ...
  python run121.py --kv K3 --state fp32 --trace calib_ids.pt --jsd teacher.pt --out D --tag K3"""
import argparse, json, os, sys, time
TOPK = int(os.environ.get('E72_TOPK', '0'))   # p72: >0 = also dump the top-k raw log-probs of every generated token (vLLM logprobs=k)
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--kv', required=True); p.add_argument('--kvplan', default=''); p.add_argument('--state', default='fp32'); p.add_argument('--s32', default='')
p.add_argument('--state-bytes', type=int, default=0); p.add_argument('--mb', type=float, default=0); p.add_argument('--items', default=''); p.add_argument('--out', required=True)
p.add_argument('--ids-file', default=''); p.add_argument('--k', default='0'); p.add_argument('--seed-base', type=int, default=64000)
p.add_argument('--cap', type=int, default=16384); p.add_argument('--tag', default=''); p.add_argument('--util', type=float, default=0.85); p.add_argument('--max-seqs', type=int, default=96)
p.add_argument('--T', default='')   # p11: explicit PK thresholds (comma list, overrides the cap rule)
p.add_argument('--tmb', type=float, default=0)   # p10: PK threshold cap parameter (MB) with NO eviction (--mb 0)
p.add_argument('--res', default='code/reservation.json'); p.add_argument('--n', type=int, default=0)
p.add_argument('--trace', default=''); p.add_argument('--prompt-len', type=int, default=128); p.add_argument('--teacher', default=''); p.add_argument('--jsd', default=''); p.add_argument('--topk', type=int, default=64); p.add_argument('--ntrace', type=int, default=0)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN')
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
import sched121
MODEL = json.load(open(a.res))['model']
KV = a.kv; W = None
if KV == 'MIX': W = json.load(open(a.kvplan))['W']
SARM = {'fp32': 'PK', 'SPK': 'SPK'}.get(a.state, a.state)
fixed = None
if a.state not in ('fp32', 'SPK') and SARM not in sched121.FIXED:
    assert a.state_bytes > 0, 'a new state plan needs --state-bytes (plan bytes incl. PW queue)'; fixed = a.state_bytes + sched121.S118.SCR + sched121.S118.CONV
SCH = None
if KV not in ('NONE',) and not KV.startswith('REF'):
    SCH = sched121.Sched(MODEL, 'PK' if KV == 'PK' else ('PK432' if KV == 'PK432' else 'static'), SARM, (a.tmb if a.tmb > 0 else (a.mb if a.mb > 0 else 1e4)) * 1e6, W=W if KV == 'MIX' else (sched121.uniform(int(KV[1])) if KV in ('K4', 'K3', 'K2') else None), fixed=fixed)
    if a.T: SCH.T = [int(x) for x in a.T.split(',')]
    if KV == 'PK': os.environ['E111_PK'] = json.dumps(dict(bits=[8, 4, 2], T={str(l): SCH.T for l in range(8)}))
    if KV == 'PK432': os.environ['E111_PK'] = json.dumps(dict(bits=[4, 3, 2], T={str(l): [0] + SCH.T for l in range(8)}))
if KV.startswith('REF'):
    SCH = sched121.Sched(MODEL, 'static', SARM, (a.mb if a.mb > 0 else 1e4) * 1e6, W=sched121.uniform(int(KV[3:])), fixed=fixed)
import vllm111
import torch
LUT = None
if a.mb > 0 and SCH is not None:
    LUT = torch.tensor([SCH.Bb(P) if SCH.Bb(P) >= 128 else 128 for P in range(2048)], dtype=torch.int64, device='cuda')
FQ = os.environ.get('E125_FQ', '0') == '1'
if FQ: assert a.s32, 'E125_FQ=1 needs the plan file (--s32)'
STATE = None if (a.state == 'fp32' or FQ) else 'SPK'
if a.s32 and not FQ:
    import s32_118; kd = f'{a.out}/e67_{os.path.basename(a.s32)[:-3]}'; os.makedirs(f'{kd}/results', exist_ok=True)
    s32_118.kernel_plan(a.s32, f'{kd}/results/gga_plan.pt'); vllm111.E67 = kd; s32_118.capture()
import vllm121
vllm121.install('M' if KV in ('MIX', 'K4', 'K3', 'K2') else KV, STATE, LUT, W=(SCH.W if KV in ('MIX', 'K4', 'K3', 'K2') else None))
if a.s32 and FQ: import fq125; fq125.install(a.s32)
elif a.s32: s32_118.install(a.s32)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
IM_END = tok.convert_tokens_to_ids('<|im_end|>')
LBL = (a.tag or f'{KV}-{a.state}')
os.makedirs(a.out, exist_ok=True)
jobs = []
TR = None
if a.trace:
    # ------------------------------------------------------------------ trace replay (teacher-forced) mode
    TR = torch.load(a.trace)['ids']; TR = TR[:a.ntrace] if a.ntrace else TR; NS, LT = TR.shape; PL = a.prompt_len; NT = LT - PL
    for i in range(NS):
        sp = SamplingParams(temperature=1.0, max_tokens=NT, seed=0, ignore_eos=True, trace_decode_token_ids=[int(t) for t in TR[i, PL:]], skip_special_tokens=False, detokenize=False)
        jobs.append(('tr', None, dict(id=f'trace{i}', idx=i), [int(t) for t in TR[i, :PL]], 0, sp))
    K_ = a.topk
    if a.teacher: TT = dict(lp=torch.zeros(NS, NT, K_), ix=torch.zeros(NS, NT, K_, dtype=torch.int32), nll=torch.zeros(NS, NT), seen=torch.zeros(NS, NT, dtype=torch.bool))
    else:
        tt = torch.load(a.jsd); TLP = tt['lp'].cuda(); TIX = tt['ix'].cuda().long()
        TT = dict(jsd=torch.zeros(NS, NT, device='cuda'), nll=torch.zeros(NS, NT, device='cuda'), top1=torch.zeros(NS, NT, dtype=torch.bool, device='cuda'), seen=torch.zeros(NS, NT, dtype=torch.bool, device='cuda'))
    import vllm.v1.worker.gpu.sample.sampler as SM
    oc = SM.Sampler.__call__
    def call(self, logits, input_batch):
        out = oc(self, logits, input_batch)
        idx_np = input_batch.idx_mapping_np; n = len(idx_np)
        if n == 0: return out
        rid = [self.req_states.index_to_req_id.get(int(i)) for i in idx_np]
        if any(r is None or not r.startswith('e121t') for r in rid): return out             # warm-up / dummy rows
        seq = torch.tensor([int(r[5:].split('-')[0]) for r in rid], device=logits.device)
        stp = (self.req_states.total_len.gpu[input_batch.idx_mapping] - self.req_states.prompt_len.gpu[input_batch.idx_mapping]).long()
        lg = torch.log_softmax(logits[:n].float(), -1)
        ok = (stp >= 0) & (stp < NT); sq, st, lg = seq[ok], stp[ok], lg[ok]
        if 'TRg' not in TT: TT['TRg'] = TR.to(logits.device)
        tgt = TT['TRg'][sq, PL + st]
        nll = -lg.gather(1, tgt[:, None])[:, 0]
        if a.teacher:
            v, ix = lg.topk(K_, -1)
            sqc, stc = sq.cpu(), st.cpu()
            TT['lp'][sqc, stc] = v.cpu(); TT['ix'][sqc, stc] = ix.int().cpu(); TT['nll'][sqc, stc] = nll.cpu(); TT['seen'][sqc, stc] = True
        else:
            tl_ = TLP[sq, st]; ti = TIX[sq, st]
            pp = torch.cat([tl_.exp(), (1 - tl_.exp().sum(-1, keepdim=True)).clamp_min(0)], -1)
            qq = lg.gather(1, ti).exp(); qq = torch.cat([qq, (1 - qq.sum(-1, keepdim=True)).clamp_min(0)], -1)
            m = 0.5 * (pp + qq)
            kl = lambda x, y: torch.where(x > 0, x * (x.clamp_min(1e-30).log() - y.clamp_min(1e-30).log()), torch.zeros_like(x)).sum(-1)
            TT['jsd'][sq, st] = 0.5 * kl(pp, m) + 0.5 * kl(qq, m); TT['nll'][sq, st] = nll
            TT['top1'][sq, st] = lg.argmax(-1) == ti[:, 0]; TT['seen'][sq, st] = True
        return out
    SM.Sampler.__call__ = call
else:
    KS = [int(k) for k in a.k.split(',')]
    keep = set(json.load(open(a.ids_file))) if a.ids_file else None
    items = [x for fi in a.items.split(',') for x in json.load(open(fi)) if keep is None or x['id'] in keep]
    items.sort(key=lambda x: x['id'])
    for x in items:
        ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        assert len(ids) < 2048
        for k in KS:
            sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.cap, seed=a.seed_base + int(x['idx']) + k, stop_token_ids=[IM_END],
                                skip_special_tokens=False, detokenize=False, logprobs=(TOPK or None))
            jobs.append(('pm', f'{a.out}/{LBL}_pm.jsonl', x, ids, k, sp))
    jobs.sort(key=lambda j: -len(j[3]))
    if a.n: jobs = jobs[:a.n]
    done = set()
    fn0 = f'{a.out}/{LBL}_pm.jsonl'
    if os.path.exists(fn0): done = {(json.loads(l)['id'], json.loads(l).get('k', 0)) for l in open(fn0)}
    jobs = [j for j in jobs if (j[2]['id'], j[4]) not in done]
    if not jobs: print('[run121] nothing to do', flush=True); sys.exit(0)
MML = (max(len(j[3]) + j[5].max_tokens for j in jobs) + 16 + 1023) // 1024 * 1024
print(f'[run121] {LBL} kv {KV} state {a.state} M {a.mb} sched {SCH.info() if SCH else None} jobs {len(jobs)} MML {MML} max_seqs {a.max_seqs}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, enable_trace_replay=bool(a.trace),
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
if a.s32 and not FQ: __import__('s32_118').S['live'] = True
eng = llm.llm_engine; byid = {}
for n, j in enumerate(jobs):
    rq = f'e121t{n}' if a.trace else f'e121r{n}'
    if a.trace: rq = f"e121t{j[2]['idx']}"
    eng.add_request(rq, TokensPrompt(prompt_token_ids=j[3]), j[5]); byid[rq] = j
def key(rid):
    if rid in byid: return rid
    return next(k for k in byid if rid.startswith(k + '-') or k.startswith(rid + '-'))
t0 = time.time(); done_n = 0; cur = {}; tlast = t0
while done_n < len(jobs):
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o in outs_:
        cur[o.request_id] = len(o.outputs[0].token_ids)
        if not o.finished: continue
        rk = key(o.request_id); s_, fn, x, ids, k, sp = byid[rk]; done_n += 1
        if a.trace: continue
        g = list(o.outputs[0].token_ids); stop = bool(g) and g[-1] in (IM_END, tok.eos_token_id)
        pre = sum(1 for r in vllm111.PREEMPTED if r == o.request_id or r.startswith(rk + '-'))
        sim = SCH.simulate(len(ids), len(g)) if (SCH is not None and LUT is not None) else None
        row = dict(exp='E-0125', engine='v125-fq' if FQ else 'v121-fake', fq=FQ, arm=LBL, kv=KV, state=a.state, kvplan=a.kvplan or None, s32=a.s32 or None, M=int(a.mb * 1e6), T=SCH.T if SCH else None,
                   sim=sim, ran_on=torch.cuda.get_device_name(), contest='math', set=s_, id=x['id'], idx=x['idx'], k=k, seed=sp.seed, n_in=len(ids), n_tokens=len(g), n_gen=len(g),
                   cap=sp.max_tokens, hit_cap=not stop, finish=o.outputs[0].finish_reason, preempted=pre, t_done=round(time.time() - t0, 1), gen_ids=g,
                   text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False), bench='math', gold=x['gold'], level=x['level'], subject=x['subject'], prompt_len=len(ids))
        if LUT is not None: assert vllm121.STATS['over_rows'] == 0, vllm121.STATS
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
        if TOPK and o.outputs[0].logprobs:   # p72: sidecar <TAG>_topk.jsonl: per generated token the TOPK highest raw log-probs (ids, lp) + the sampled token's lp; pm.jsonl row unchanged
            lps = o.outputs[0].logprobs
            with open(fn.replace('_pm.jsonl', '_topk.jsonl'), 'a') as f:
                f.write(json.dumps(dict(id=x['id'], k=k, seed=sp.seed, n=len(g), tid=[[int(t) for t in sorted(d, key=lambda t: d[t].rank)[:TOPK]] for d in lps],
                                        tlp=[[round(float(d[t].logprob), 4) for t in sorted(d, key=lambda t: d[t].rank)[:TOPK]] for d in lps], slp=[round(float(d[g[i]].logprob), 4) if g[i] in d else None for i, d in enumerate(lps)])) + '\n')
    if time.time() - tlast > 60:
        tlast = time.time(); gen = sum(cur.values())
        print(f'[run121] {tlast - t0:.0f}s gen {gen} ({gen / (tlast - t0):.0f} tok/s) finished {done_n}/{len(jobs)} v111 {dict(vllm111.STATS)} e113 {__import__("vllm113").STATS} v121 {vllm121.STATS}', flush=True)
sec = time.time() - t0
rec = dict(arm=LBL, kv=KV, state=a.state, M=a.mb, finished=done_n, n=len(jobs), sec=sec, gen_tokens=sum(cur.values()), stats=dict(vllm111.STATS), e113=__import__('vllm113').STATS,
           v121=vllm121.STATS, s32=(__import__('s32_118').STATS if not FQ else None) if a.s32 else None, fq=__import__('fq125').STATS if FQ else None, fq_cfg={k: v for k, v in __import__('fq125').S.items() if k in ('nw', 'fast', 'fused')} if FQ else None, gpu=torch.cuda.get_device_name(), sched=SCH.info() if SCH else None)
if a.trace:
    if a.teacher:
        assert bool(TT['seen'].all()), int((~TT['seen']).sum()); TT.pop('TRg', None); torch.save(dict(TT, prompt_len=PL), a.teacher)
        rec.update(teacher=a.teacher, nll_mean=float(TT['nll'].mean()))
    else:
        assert bool(TT['seen'].all()), int((~TT['seen']).sum())
        tt = torch.load(a.jsd); dn = TT['nll'].cpu() - tt['nll']
        res = dict(jsd=TT['jsd'].cpu(), dnll=dn, top1=TT['top1'].cpu())
        torch.save(res, f'{a.out}/jsd_{LBL}.pt')
        rec.update(jsd_mean=float(TT['jsd'].mean()), jsd_tok_sd=float(TT['jsd'].std()), dnll_mean=float(dn.mean()), top1_agree=float(TT['top1'].float().mean()),
                   jsd_by_pos={f'{lo}-{hi}': float(TT['jsd'][:, lo:hi].mean()) for lo, hi in ((0, 256), (256, 640), (640, 1280), (1280, NT))},
                   jsd_seq=[float(x) for x in TT['jsd'].mean(1).cpu()])
    print(f'[run121] trace {LBL}: ' + json.dumps({k: v for k, v in rec.items() if k in ('jsd_mean', 'dnll_mean', 'top1_agree', 'jsd_by_pos', 'nll_mean')}), flush=True)
open(f'{a.out}/timing_{LBL}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run121] done {LBL}: {done_n}/{len(jobs)} {sec:.0f}s v121 {vllm121.STATS}', flush=True)
