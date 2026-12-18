"""E-0148 A3 capture: solo replay of 4096 forced WikiText(train) tokens as decode on the DB7 plan with L22 h16 set to --bits. Saves hook148.CAP."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser(); p.add_argument('--bits', type=int, required=True); p.add_argument('--out', required=True); p.add_argument('--T', type=int, default=4096)
p.add_argument('--text', default='/SSD/actquant_rloop/work/rloop/experiments/E-0148/results/wt_window.txt'); p.add_argument('--util', type=float, default=0.85)
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
RT = '/SSD/actquant_rloop/E-0128'
MODEL_DIR = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'; PLAN0 = f'{RT}/p52/conv/plan_DB7.pt'
import sched121
MODEL = json.load(open(f'{RT}/code125/reservation.json'))['model']
SCH = sched121.Sched(MODEL, 'static', 'DB7', 1e4 * 1e6, W=sched121.uniform(3), fixed=6998368 + sched121.S118.SCR + sched121.S118.CONV)
import vllm111
import torch
import vllm121
vllm121.install('M', None, None, W=SCH.W)
d = torch.load(PLAN0, map_location='cpu', weights_only=False)
ks = sorted(d['plan']); d['plan'][ks[22]][0][16] = a.bits
PLAN = a.out + f'.plan{a.bits}.pt'; torch.save(d, PLAN)
import hook148 as H
H.install(PLAN)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
from vllm.v1.engine.input_processor import InputProcessor
InputProcessor._normalize_trace_replay_params = lambda self, sampling_params, prompt_len: None
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
ids = tok(tok.apply_chat_template([{'role': 'user', 'content': 'Continue the following text.'}], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
tr = tok(open(a.text).read(), add_special_tokens=False).input_ids[:a.T]; assert len(tr) == a.T
sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, max_tokens=a.T, seed=1, skip_special_tokens=False, detokenize=False, trace_decode_token_ids=tr)
MML = (len(ids) + a.T + 64 + 1023) // 1024 * 1024
llm = LLM(model=MODEL_DIR, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=1, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, enable_trace_replay=True,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', compilation_config={'cudagraph_mode': 'PIECEWISE'})
eng = llm.llm_engine; H.CAP.update(S0=None, O0=None, step=[])   # drop warmup / dummy-run captures
eng.add_request('e148', TokensPrompt(prompt_token_ids=ids), sp)
t0 = time.time(); fin = None
while fin is None:
    for o in eng.step():
        if o.finished: fin = o
print(f'[run148] bits {a.bits} done {time.time() - t0:.0f}s n_out {len(fin.outputs[0].token_ids)} steps {len(H.CAP["step"])} prompt {len(ids)} {fq125_stats if False else ""}', flush=True)
torch.save(dict(H.CAP, bits=a.bits, prompt_len=len(ids), plan_w=d['plan'][ks[22]][1][16].clone()), a.out)
os.remove(PLAN)
