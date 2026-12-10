"""E-0093 step B, dense: is a row's KIVI-quantized K / V in experiments/E-0085/code/engine85.py independent of the other
rows and of the unused buffer positions?  Unit test on a 2-layer random-weight Qwen3 with Qwen3-8B attention shapes
(32 q heads, 8 KV heads, head_dim 128, hidden 4096) and the W4KV2 cache rule (K 2-bit per channel in 128-token groups,
V 2-bit per token in 128-channel groups, residual 128, sink 8, Hadamard-rotated fake_quant from search_tf5).

The Engine class is engine85.py's own source, exec'd with two textual substitutions so it runs on --device cpu:
"device='cuda'" -> device=DEV and the EFFICIENT_ATTENTION sdpa context -> SDPA_CTX() (on cuda: the original context).
Prefill: engine85 prefills every row alone (batch 1, engine85.py:68), so prefill is not a batch question; here each
row's prompt K / V are written by a plain batch-1 forward of the same model (raw, unquantized), identically in every
run. Then all rows decode teacher-forced tokens together through Engine.step (the code under test).

Tests (each row r of a batch of 4 with prompt lengths 40 / 100 / 127 / 200, N decode steps):
  T1 alone vs batch : row r run as a batch of 1 vs inside the batch of 4 (bitwise; max abs diff)
  T2 other rows     : same batch, the other rows' tokens replaced (same lengths): row r bitwise?
  T3 tail content   : same batch, every buffer pre-filled with 0 vs NaN (the unused positions [len, Tmax)): bitwise? NaN?
  T3b               : the same with a finite fill (1000.0) vs 0
  T4 codec alone    : every fake_quant call of the batch run (inputs recorded) re-run one row at a time: bitwise?
"""
import argparse, contextlib, json, os, sys, types
import torch

p = argparse.ArgumentParser(); p.add_argument('--device', default='cpu'); p.add_argument('--steps', type=int, default=300)
p.add_argument('--out', required=True); a = p.parse_args()
DEV = a.device
TF5 = '/SSD/actquant_rloop/work/search_tf5'; sys.path.insert(0, TF5); os.chdir(TF5)
from model.kv_rotation import enable_kv_rotation
enable_kv_rotation(parts='kv')
import model.KIVICache as KC
assert KC.fake_quant.__name__ == '_rotated_fake_quant'

src = open('/SSD/actquant_rloop/work/rloop/experiments/E-0085/code/engine85.py').read()
n_dev = src.count("device='cuda'"); n_ctx = src.count('sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])')
assert n_dev >= 1 and n_ctx == 1
src = src.replace("device='cuda'", 'device=DEV').replace('sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])', 'SDPA_CTX()')
ns = {'__name__': 'engine85_t'}
exec(compile(src, 'engine85.py(test copy)', 'exec'), ns)
from torch.nn.attention import sdpa_kernel, SDPBackend
ns['DEV'] = DEV
ns['SDPA_CTX'] = (lambda: sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])) if DEV == 'cuda' else contextlib.nullcontext
Engine = ns['Engine']

from transformers import Qwen3Config, Qwen3ForCausalLM
torch.manual_seed(0)
NL = 2
cfg = Qwen3Config(hidden_size=4096, num_attention_heads=32, num_key_value_heads=8, head_dim=128, num_hidden_layers=NL,
                  intermediate_size=512, vocab_size=1024, max_position_embeddings=4096, rope_theta=1e6, attn_implementation='sdpa')
m = Qwen3ForCausalLM(cfg).to(DEV, torch.bfloat16).eval()
m.config.kivi_config = types.SimpleNamespace(residual_length=128, sink=8, packing=False, k_quant_scheme='channel', v_quant_scheme='token',
                                             k_group_size=[128] * NL, k_bits=[2] * NL, v_group_size=[128] * NL, v_bits=[2] * NL, enable_think=True)
import model.tf5.convert  # noqa: F401  (Engine.__init__ imports it)

LENS = [40, 100, 127, 200]; B = len(LENS); N = a.steps; TMAX = max(LENS) + N + 16
g = torch.Generator().manual_seed(1)
PROMPTS = [torch.randint(0, 1024, (n,), generator=g).tolist() for n in LENS]
GEN = [torch.randint(0, 1024, (N,), generator=g).tolist() for _ in LENS]
ALT_P = [torch.randint(0, 1024, (n,), generator=g).tolist() for n in LENS]
ALT_G = [torch.randint(0, 1024, (N,), generator=g).tolist() for _ in LENS]


@torch.no_grad()
def raw_prefill(e, ids, r):
    out = m(torch.tensor([ids], device=DEV), use_cache=True)
    c = out.past_key_values
    for l in range(NL):
        k, v = c.layers[l].keys, c.layers[l].values
        e.K[l][r, :, :len(ids)] = k[0]; e.V[l][r, :, :len(ids)] = v[0]
    e.km[:, r] = 1; e.vm[:, r] = 1


REC = []


def run(prompts, gens, fill=None, record=False):
    e = Engine(m)
    e.alloc(len(prompts), TMAX)
    if fill is not None:
        for t in e.K + e.V: t.fill_(fill)
    for r, ids in enumerate(prompts): raw_prefill(e, ids, r)
    orig = KC.fake_quant
    if record:
        def rec(inp, gs, bits, along='channel', attention_mask=None):
            out = orig(inp, gs, bits, along, attention_mask); REC.append((inp.clone(), gs, bits, along, out.clone())); return out
        e.KC = types.SimpleNamespace(fake_quant=rec)
    lens = [len(x) for x in prompts]; lg = []
    for t in range(N):
        lg.append(e.step([gens[r][t] for r in range(len(prompts))], [n + t for n in lens]))
    lg = torch.stack(lg, 1)        # (rows, N, V)
    rows = [dict(K=[e.K[l][r, :, :lens[r] + N].clone() for l in range(NL)], V=[e.V[l][r, :, :lens[r] + N].clone() for l in range(NL)], lg=lg[r])
            for r in range(len(prompts))]
    return rows


def cmp(x, y):
    """bitwise equal?, max abs diff, #differing elements, first differing token position (K / V: position axis 1)."""
    eq = torch.equal(x, y) if not (x.isnan().any() or y.isnan().any()) else bool(((x == y) | (x.isnan() & y.isnan())).all())
    d = (x.float() - y.float()).abs().nan_to_num(nan=float('inf'))
    return dict(equal=eq, max_abs=float(d.max()), n_diff=int((d > 0).sum()), nan_x=int(x.isnan().sum()), nan_y=int(y.isnan().sum()))


def cmp_rows(A, Bs, label):
    out = []
    for r, (x, y) in enumerate(zip(A, Bs)):
        row = dict(test=label, row=r, prompt_len=LENS[r])
        for l in range(NL):
            row[f'K{l}'] = cmp(x['K'][l], y['K'][l]); row[f'V{l}'] = cmp(x['V'][l], y['V'][l])
            # first differing position (prefill region is [0, LENS[r]))
            dk = (x['K'][l].float() - y['K'][l].float()).abs().nan_to_num(nan=1).amax((0, 2))
            nz = torch.nonzero(dk > 0).view(-1); row[f'K{l}_first_diff_pos'] = int(nz[0]) if len(nz) else None
        row['logits'] = cmp(x['lg'], y['lg'])
        dl = (x['lg'].float() - y['lg'].float()).abs().nan_to_num(nan=1).amax(-1); nz = torch.nonzero(dl > 0).view(-1)
        row['logits_first_diff_step'] = int(nz[0]) if len(nz) else None
        out.append(row)
    return out


res = dict(device=DEV, torch=torch.__version__, lens=LENS, steps=N, n_layers=NL, engine_src_subst=dict(device=n_dev, sdpa_ctx=n_ctx))
batch = run(PROMPTS, GEN, fill=0.0, record=True)
alone = [run([PROMPTS[r]], [GEN[r]], fill=0.0)[0] for r in range(B)]
res['T1_alone_vs_batch'] = cmp_rows(batch, alone, 'T1')
res['T1_alone_vs_alone_repeat'] = cmp_rows(alone[:1], [run([PROMPTS[0]], [GEN[0]], fill=0.0)[0]], 'T1rep')   # determinism control
other = run([PROMPTS[0]] + ALT_P[1:], [GEN[0]] + ALT_G[1:], fill=0.0)
res['T2_other_rows_changed_row0'] = cmp_rows(batch[:1], other[:1], 'T2')
nanrun = run(PROMPTS, GEN, fill=float('nan'))
res['T3_tail_nan_vs_zero'] = cmp_rows(batch, nanrun, 'T3')
res['T3b_tail_finite_vs_zero'] = cmp_rows(batch, run(PROMPTS, GEN, fill=1000.0), 'T3b')
# T4: codec row-independence on identical inputs
t4 = dict(calls=len(REC), multi_row_calls=0, rows_checked=0, rows_not_bitwise=0, max_abs=0.0, by_along={})
for inp, gs, bits, along, out in REC:
    s = t4['by_along'].setdefault(along, dict(calls=0, max_rows=0, rows_not_bitwise=0))
    s['calls'] += 1; s['max_rows'] = max(s['max_rows'], inp.shape[0])
    if inp.shape[0] > 1: t4['multi_row_calls'] += 1
    for r in range(inp.shape[0]):
        y = KC.fake_quant(inp[r:r + 1].contiguous(), gs, bits, along)
        t4['rows_checked'] += 1
        if not torch.equal(y, out[r:r + 1]):
            t4['rows_not_bitwise'] += 1; s['rows_not_bitwise'] += 1; t4['max_abs'] = max(t4['max_abs'], float((y.float() - out[r:r + 1].float()).abs().max()))
res['T4_codec_row_alone'] = t4
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(f'{a.out}/dense_{DEV}.json', 'w'), indent=1)


def summ(rows):
    return [(r['row'], all(r[f'{t}{l}']['equal'] for t in 'KV' for l in range(NL)), r['logits']['equal'], r['logits']['max_abs'],
             max(r[f'{t}{l}']['max_abs'] for t in 'KV' for l in range(NL)), r['K0_first_diff_pos'], r['logits_first_diff_step']) for r in rows]


for k in ('T1_alone_vs_batch', 'T1_alone_vs_alone_repeat', 'T2_other_rows_changed_row0', 'T3_tail_nan_vs_zero', 'T3b_tail_finite_vs_zero'):
    print(k, '(row, KV bitwise, logits bitwise, logits max abs, KV max abs, K0 first diff pos, logits first diff step)', summ(res[k]))
print('T4', t4)
