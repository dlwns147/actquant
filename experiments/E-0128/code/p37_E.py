"""E-0128 p37 E (gs15 aqrl_main, cwd E-0128): range growth of the GDN fp32 state. W4 student (HF, bf16 weights = dequantized W4 AWQ), 8 longest sub40 traces (prompt + W4 generation),
for each GDN layer / head: fp32 recurrent state S_P at generation positions P in (1K, 4K, 8K, 12K; the 8 longest W4 traces are 13.5-16.2K tokens so 16K is not reachable): absmax, Frobenius rms, max over key-rows of the row L2 norm. State at P by a second call of the
same torch chunk kernel on the prefix (n_in + P tokens). usage: python3 code/p37_E.py p37/E_state.npz"""
import sys, json, time, numpy as np, torch
import transformers.models.qwen3_5.modeling_qwen3_5 as M
from transformers import AutoModelForCausalLM, AutoTokenizer
out = sys.argv[1]; POS = (1024, 4096, 8192, 12288); NT = 8
T = json.load(open('p6/traces118p6.json')); S = json.load(open('sub40.json'))
items = {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0118/items/pilot118.json'))}
sel = sorted(S, key=lambda i: -T[i]['n_gen'])[:NT]
mp = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'; tok = AutoTokenizer.from_pretrained(mp)
model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
orig = M.torch_chunk_gated_delta_rule
ST = {}; cnt = [0]; CUR = {}
def stats(Sx):  # [1,H,K,V]
    s = Sx[0].float(); return s.abs().amax((1, 2)).cpu().numpy(), s.square().mean((1, 2)).sqrt().cpu().numpy(), s.square().sum(2).sqrt().amax(1).cpu().numpy()
def hooked(query, key, value, g, beta, **kw):
    j = cnt[0] % 24; cnt[0] += 1
    o, S_T = orig(query, key, value, g=g, beta=beta, **{**kw, 'output_final_state': True})
    with torch.no_grad():
        for pi, P in enumerate(POS):
            n = CUR['n_in'] + P
            if n > query.shape[1]: continue
            _, Sp = orig(query[:, :n], key[:, :n], value[:, :n], g=g[:, :n], beta=beta[:, :n], **{**kw, 'output_final_state': True})
            a, r, m = stats(Sp)
            for nm, v in (('absmax', a), ('rms', r), ('rowmax', m)): ST.setdefault(nm, np.full((len(sel), len(POS), 24, 32), np.nan))[CUR['r'], pi, j] = v
    return o, S_T
M.torch_chunk_gated_delta_rule = hooked
t0 = time.time()
for r, i in enumerate(sel):
    t = T[i]; ids = tok(tok.apply_chat_template([{'role': 'user', 'content': items[t['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == t['n_in']; full = torch.tensor([ids + t['gen_ids']]).cuda(); CUR.update(n_in=t['n_in'], r=r); cnt[0] = 0
    with torch.no_grad(): model.model(input_ids=full)
    print(r, t['id'], t['n_gen'], f'{time.time() - t0:.0f}s', torch.cuda.max_memory_allocated() / 2**30, flush=True)
np.savez(out, **ST, pos=np.array(POS), ids=np.array([T[i]['id'] for i in sel]), n_gen=np.array([T[i]['n_gen'] for i in sel]))
