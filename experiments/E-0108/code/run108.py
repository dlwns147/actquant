"""E-0108 exec_1: RULER (E-0106 items) on stock vLLM 0.35 with vllm98 fake KV / state codecs (E-0098 exec_17 runner, unchanged modules).
One process = one arm, cells in order of length; each cell = one llm.generate over its items. Rows are scored afterwards in the tf5 env (score108.py):
the vLLM venv has no nltk (RULER scorer).
  python run108.py --arm A0|R|K|K2|S5|K3S5|K2S5 --out <dir> [--cells ru_mk3@8k,...|all] [--n N] [--util 0.85] [--max-seqs 32]
Prompt = E-0106 / E-0099 tasks99.template (chat template, enable_thinking = item['think'] = False, + the RULER answer prefix), as run106.
Decoding = greedy (run106's choice for RULER), max_tokens = item cap, stop on <|im_end|> / eos; the stop token is cut from the text (run106 text_of).
Prefill: the whole prompt in one step (enable_chunked_prefill False, max_num_batched_tokens = max_model_len) in EVERY arm, as engine98i's
batch-1 prefill in run106: prompt queries see bf16 K / V and the fp32 state; the prompt's KV groups g with (g + 2) 128 <= L - 1 are coded at
the end of the prompt (t_pack rule), the prompt-end state is coded once (S5 arms). Rows: <out>/<cell>/<arm>.jsonl (resumable by id)."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
X = '/SSD/actquant_rloop/work/rloop/experiments'
ITEMS = f'{X}/E-0106/results/raw/items'
CELLS = [f'{t}@{L}' for L in ('8k', '16k', '32k') for t in ('ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2')]
p = argparse.ArgumentParser()
p.add_argument('--bench', default='ruler', choices=['ruler', 'helmet']); p.add_argument('--lens', default='16k,32k')
p.add_argument('--arm', required=True); p.add_argument('--out', required=True); p.add_argument('--cells', default='all'); p.add_argument('--n', type=int, default=0)
p.add_argument('--util', type=float, default=0.85); p.add_argument('--max-seqs', type=int, default=32)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN')
a = p.parse_args()
HE = ['he_nq', 'he_triviaqa', 'he_hotpotqa', 'he_popqa', 'he_msmarco', 'he_trec_coarse', 'he_trec_fine', 'he_banking77', 'he_clinic150', 'he_infbench_qa', 'he_infbench_mc']
NLGROUPS = ('rag', 'icl', 'rerank')    # HELMET: stop at any newline token (run106), prompt rendered without the chat template (item['prompt'])
if a.bench == 'helmet': CELLS = [f'{t}@{L}' for L in a.lens.split(',') for t in HE]
cells = CELLS if a.cells == 'all' else a.cells.split(',')
import vllm98
vllm98.install(a.arm)
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer


from tasks_tmpl import template  # noqa: E402


tok = AutoTokenizer.from_pretrained(a.model)
work = []
for c in cells:
    fi = f'{ITEMS}/{c}.json'
    if not os.path.exists(fi): fi = f'/SSD/actquant_rloop/E-0108/items_extra/{c}.json'    # E-0106 items missing from the gs15 copy (infbench @16k)
    xs = json.load(open(fi))
    if a.n: xs = xs[:a.n]
    fn = f'{a.out}/{c}/{a.arm}.jsonl'
    done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
    xs = [x for x in xs if x['id'] not in done]
    assert all(not x['think'] for x in xs)
    if xs: work.append((c, fn, [(x, tok(x['prompt'] if 'prompt' in x else template(tok, x), add_special_tokens=False).input_ids) for x in xs]))
if not work: print('[run108] nothing to do', flush=True); sys.exit(0)
LMAX = max(len(ids) + x['cap'] for _, _, js in work for x, ids in js) + 16
MML = (LMAX + 1023) // 1024 * 1024
print(f'[run108] arm {a.arm} kv_bits {vllm98.CFG["kv_bits"]} state {vllm98.CFG["state"]} cells {[w[0] for w in work]} max_model_len {MML}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
IM_END = tok.convert_tokens_to_ids('<|im_end|>'); STOPS = {IM_END, tok.eos_token_id}; BASE = set(STOPS)
NL = None
os.makedirs(a.out, exist_ok=True)
t00 = time.time()
for c, fn, js in work:
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    nl = (js[0][0].get('meta') or {}).get('group') in NLGROUPS
    if nl and NL is None: NL = {i for i in range(len(tok)) if '\n' in tok.decode([i])}
    STOPS = set(BASE)
    stops = [IM_END]    # vLLM allows <= 128 stop_token_ids (E-0106 stops at any of 201 newline tokens): decode to the cap, cut at the first newline token below (greedy: identical prefix)
    sps = [SamplingParams(temperature=0.0, max_tokens=x['cap'], stop_token_ids=stops, skip_special_tokens=False, detokenize=False) for x, _ in js]
    np0 = len(vllm98.PREEMPTED); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids in js], sps, use_tqdm=False)
    sec = time.time() - t0; pre_ids = vllm98.PREEMPTED[np0:]
    with open(fn, 'a') as f:
        for (x, ids), o in zip(js, outs):
            g = list(o.outputs[0].token_ids)
            if nl:
                for i_, t_ in enumerate(g):
                    if t_ in NL or t_ in BASE: g = g[:i_ + 1]; break
                stop = bool(g) and (g[-1] in NL or g[-1] in BASE)
            else: stop = bool(g) and g[-1] in STOPS
            text = tok.decode(g[:-1] if stop and g[-1] in BASE else g, skip_special_tokens=False)
            f.write(json.dumps(dict(exp='E-0108', engine='v108-fake-' + a.arm, arm=a.arm, kv_bits=vllm98.CFG['kv_bits'], state=vllm98.CFG['state'], cell=c,
                                    task=c.split('@')[0], L=int(c.split('@')[1][:-1]) * 1024, id=x['id'], doc=x['doc'], n_in=len(ids), n_in_e106=x.get('n_in'),
                                    cap=x['cap'], n_gen=len(g), hit_cap=not stop, finish=o.outputs[0].finish_reason,
                                    preempted=sum(1 for r in pre_ids if r == o.request_id or r.startswith(o.request_id + '-')), gen_ids=g, text=text)) + '\n')
    rec = dict(cell=c, arm=a.arm, n=len(js), sec=sec, in_tokens=sum(len(i) for _, i in js), gen_tokens=sum(len(o.outputs[0].token_ids) for o in outs),
               preempted=len(pre_ids), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, gpu=torch.cuda.get_device_name(), stats=dict(vllm98.STATS),
               max_model_len=MML, max_seqs=a.max_seqs, util=a.util, host=os.uname().nodename)
    open(f'{a.out}/{c}/timing_{a.arm}.jsonl', 'a').write(json.dumps(rec) + '\n')
    print(f'[run108] {a.arm} {c}: {len(js)} items {sec:.0f}s in {rec["in_tokens"]} gen {rec["gen_tokens"]} preempted {len(pre_ids)} stats {dict(vllm98.STATS)}', flush=True)
print(f'[run108] done {a.arm} {time.time() - t00:.0f}s', flush=True)
