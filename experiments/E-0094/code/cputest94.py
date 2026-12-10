"""CPU unit test of sim94's position logic: tiny random Qwen3 (fp32), parallel sim vs a token-by-token decode that applies the
engine85 cache rule step by step (prefill raw + prefill-region quantization; after each step: K group when (p+1) % R == 0, V
position p - R). Unrotated fake_quant (rotation is the same function on both sides). cwd = search_tf5."""
import sys, os
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM
import model.KIVICache as KC
from quant.kivi_utils.new_pack import fake_quant as fq
from sim94 import Sim, R, SINK
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=128, max_position_embeddings=4096, torch_dtype='float32')
m = Qwen3ForCausalLM(cfg).eval(); sim = Sim(m, KC, fq, qchunk=200, hchunk=300)


@torch.no_grad()
def ref(ids, n, l0, part, b, g, p):
    T = len(ids); x, cs = sim.embed(ids[:n]); K = [None] * 3; V = [None] * 3; km = vm = None; lps = []
    for l in range(3):
        q, k, v = sim.qkv(l, x, cs); K[l] = torch.zeros(1, 2, T, 128); V[l] = torch.zeros(1, 2, T, 128); K[l][:, :, :n] = k; V[l][:, :, :n] = v
        if l == l0: km, vm = sim.masks(q, k, v, n, p if part == 'k' else 0, p if part == 'v' else 0)
        x = sim.post(l, x, sim.attn_fp(q, k, v))
    lps.append(torch.log_softmax(m.lm_head(m.model.norm(x[:, -1:]))[0, 0], -1)[ids[n]])
    fk = -(-SINK // g) * g; has_mask = n > R
    def kgroup(a, post):
        xk = K[l0][:, :, a:a + R] * km[None, :, None]; f = fk if a == 0 else 0
        if f < R: xk = torch.cat([xk[:, :, :f], fq(xk[:, :, f:].contiguous(), g, b, 'channel')], 2)
        if post: xk = xk * km[None, :, None]
        K[l0][:, :, a:a + R] = xk
    def vpos(j):
        xv = V[l0][:, :, j:j + 1] * vm[None, :, None]; y = xv if j < SINK else fq(xv.contiguous(), g, b, 'token'); V[l0][:, :, j:j + 1] = y * vm[None, :, None]
    if part == 'k':
        for a in range(0, (n // R) * R, R): kgroup(a, has_mask)
    else:
        for j in range(0, max(0, n - R)): vpos(j)
    for pos in range(n, T - 1):
        x = m.model.embed_tokens(ids[pos:pos + 1][None]); cs = m.model.rotary_emb(x, torch.tensor([[pos]]))
        for l in range(3):
            q, k, v = sim.qkv(l, x, cs); K[l][:, :, pos] = k[:, :, 0]; V[l][:, :, pos] = v[:, :, 0]
            o = F.scaled_dot_product_attention(q, K[l][:, :, :pos + 1], V[l][:, :, :pos + 1], enable_gqa=True, scale=128 ** -0.5)
            x = sim.post(l, x, o)
            if l == l0 and part == 'k' and (pos + 1) % R == 0: kgroup(pos + 1 - R, False)
            if l == l0 and part == 'v' and pos + 1 > R: vpos(pos - R)
        lps.append(torch.log_softmax(m.lm_head(m.model.norm(x))[0, 0], -1)[ids[pos + 1]])
    return torch.stack(lps)


@torch.no_grad()
def par(ids, n, l0, part, b, g, p):
    x, cs = sim.embed(ids)
    for i in range(l0): x = sim.layer_fp(i, x, cs)
    q, k, v = sim.qkv(l0, x, cs); msk = sim.masks(q, k, v, n, p if part == 'k' else 0, p if part == 'v' else 0)
    return sim.run_from(l0, x, cs, ids, n, sim.kv_first(l0, cs, (q, k, v), msk, n, part, b, g, True))


ok = True
for n, mgen in ((300, 420), (100, 300), (129, 260)):
    ids = torch.randint(0, 512, (n + mgen,))
    with torch.no_grad(): fp = sim.run_from(0, *sim.embed(ids), ids, n)
    for (l0, part, b, g, p) in ((1, 'k', 2, 32, 32), (0, 'k', 3, 128, 0), (2, 'k', 2, 64, 0), (1, 'v', 2, 64, 48), (2, 'v', 4, 128, 0), (0, 'v', 2, 32, 16)):
        a, r = par(ids, n, l0, part, b, g, p), ref(ids, n, l0, part, b, g, p)
        d = (a - r).abs().max().item(); dn = abs((fp - a).mean().item() - (fp - r).mean().item()); eff = (fp - a).abs().max().item()
        good = d < 1e-4; ok &= good
        print(f'n {n} m {mgen} L{l0} {part} b{b} g{g} p{p}: max|lp_par - lp_ref| {d:.2e}  |dNLL diff| {dn:.2e}  (effect max|lp - lp_fp| {eff:.3f}) {"OK" if good else "FAIL"}', flush=True)
print('CPU TEST', 'PASS' if ok else 'FAIL')
