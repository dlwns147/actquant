"""E-0108 exec_3: ZebraLogic (E-0106 zebra.json, 100 puzzles) on the vLLM fake-quant runner (vllm98, same modules as run108 / run98v).
  python run108z.py --arm A0|R|K|K2|S5|K3S5|K2S5 --out <dir> [--n N] [--cap 16384] [--util 0.85] [--max-seqs 32]
Prompt = item messages through the chat template, thinking on (E-0106 run106 / tasks99 template, item prefix appended). Sampler = exec_17 MATH sampler
(T 1, top-p .95, top-k 20, min-p 0, seed 64000 + item idx), cap 16,384 (item cap 32,768 overridden). Prefill as run108 (whole prompt in one step).
Rows: <out>/zebra/<arm>.jsonl (resumable by id). Scored afterwards by score108z.py. Does not touch run108.py's arms."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
ITEMS = '/SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw/items/zebra.json'
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True); p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=0); p.add_argument('--cap', type=int, default=16384)
p.add_argument('--util', type=float, default=0.85); p.add_argument('--max-seqs', type=int, default=32); p.add_argument('--items', default=ITEMS)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN')
a = p.parse_args()
import vllm98
vllm98.install(a.arm)
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
from tasks_tmpl import template
tok = AutoTokenizer.from_pretrained(a.model)
xs = json.load(open(a.items))
if a.n: xs = xs[:a.n]
fn = f'{a.out}/zebra/{a.arm}.jsonl'
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
js = [(x, tok(template(tok, x), add_special_tokens=False).input_ids) for x in xs if x['id'] not in done]
if not js: print('[run108z] nothing to do', flush=True); sys.exit(0)
MML = (max(len(i) for _, i in js) + a.cap + 16 + 1023) // 1024 * 1024
print(f'[run108z] arm {a.arm} kv_bits {vllm98.CFG["kv_bits"]} state {vllm98.CFG["state"]} items {len(js)} cap {a.cap} max_model_len {MML}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
IM_END = tok.convert_tokens_to_ids('<|im_end|>')
sps = [SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.cap, seed=64000 + int(x['idx']), stop_token_ids=[IM_END],
                      skip_special_tokens=False, detokenize=False) for x, _ in js]
os.makedirs(os.path.dirname(fn), exist_ok=True)
np0 = len(vllm98.PREEMPTED); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids in js], sps, use_tqdm=False)
sec = time.time() - t0; pre_ids = vllm98.PREEMPTED[np0:]
with open(fn, 'a') as f:
    for (x, ids), o in zip(js, outs):
        g = list(o.outputs[0].token_ids); stop = bool(g) and g[-1] == IM_END
        text = tok.decode(g[:-1] if stop else g, skip_special_tokens=False)
        f.write(json.dumps(dict(exp='E-0108', engine='v108z-fake-' + a.arm, arm=a.arm, kv_bits=vllm98.CFG['kv_bits'], state=vllm98.CFG['state'], cell='zebra', id=x['id'], doc=x['doc'],
                                idx=x['idx'], size=x['meta']['size'], n_in=len(ids), cap=a.cap, n_gen=len(g), hit_cap=not stop, finish=o.outputs[0].finish_reason,
                                preempted=sum(1 for r in pre_ids if r == o.request_id or r.startswith(o.request_id + '-')), gen_ids=g, text=text)) + '\n')
rec = dict(cell='zebra', arm=a.arm, n=len(js), sec=sec, in_tokens=sum(len(i) for _, i in js), gen_tokens=sum(len(o.outputs[0].token_ids) for o in outs), preempted=len(pre_ids),
           peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, gpu=torch.cuda.get_device_name(), stats=dict(vllm98.STATS), max_model_len=MML, max_seqs=a.max_seqs, util=a.util, host=os.uname().nodename)
open(f'{a.out}/zebra/timing_{a.arm}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run108z] {a.arm}: {len(js)} items {sec:.0f}s gen {rec["gen_tokens"]} preempted {len(pre_ids)} stats {dict(vllm98.STATS)}', flush=True)
