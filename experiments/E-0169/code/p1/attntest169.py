"""chunk169 attention emulation: (a) w=16 (no KV quantisation) equals one causal sdpa (bf16 noise only); (b) w=3 differs only for queries of chunks >= 3 (first quantised group is read from chunk index 3: s=384 -> qt = 128*max(0, 383//128-1) = 128)."""
import os, torch, torch.nn.functional as F
os.environ['E169_CHUNK'] = '128'
import arms126; arms126.pre('xx')
import engine98y
import chunk169 as CH
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
fn = ALL_ATTENTION_FUNCTIONS['sdpa']
torch.manual_seed(0); dev = 'cuda'; T = 1000; Hq, nkv, D = 16, 4, 128
q = torch.randn(1, Hq, T, D, device=dev, dtype=torch.bfloat16); k = torch.randn(1, nkv, T, D, device=dev, dtype=torch.bfloat16); v = torch.randn(1, nkv, T, D, device=dev, dtype=torch.bfloat16)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=D ** -0.5, enable_gqa=True).transpose(1, 2)
CH.CK['on'] = 128
for w in (16, 3):
    CH.CK['w'] = w; o, _ = fn(None, q, k, v, None, scaling=D ** -0.5); d = (o.float() - ref.float()).abs().amax(-1).amax(-1)[0]
    first = int((d > 0.02).nonzero()[0]) if bool((d > 0.02).any()) else -1
    print('w', w, 'max abs diff vs causal sdpa', float(d.max()), 'first query token with diff > 0.02:', first, 'mean diff over tokens >= 384:', float(d[384:].mean()))
