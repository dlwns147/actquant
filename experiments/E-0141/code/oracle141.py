"""E-0141 p1: ring (key rank 16 + last 4 off-subspace writes) vs static key rank, fp32 state, on the p76 traces.
usage: python oracle141.py basis OUT | eval OUT [n_traces_smoke]
Keys are rotated per key head into the eigenbasis of the calibration-split key second moment, so rank r = the first r rows.
Traces: even index = split A, odd = split B; a trace is always evaluated with the basis of the OTHER split."""
import sys, json, time, numpy as np, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache
import transformers.models.qwen3_5.modeling_qwen3_5 as M

MODEL = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'
P = '/SSD/actquant_rloop/E-0128/p76/c24_'
mode, out = sys.argv[1], sys.argv[2]
smoke = int(sys.argv[3]) if len(sys.argv) > 3 else 0
torch.set_grad_enabled(False)
NL, NK, NV, D, NH = 24, 16, 32, 128, 768
BANDS = (2048, 8192, 16384)                     # generated-token position; prompt tokens are not scored
RANKS = [16, 20, 21, 22]                        # static arms; 16 = arm (c)
CHUNK, BLK = 1024, 256

tok = AutoTokenizer.from_pretrained(MODEL)
IT = {x['id']: x['user'] for x in json.load(open(P + 'items.json'))}
SEQ = []
for i, t in enumerate(json.load(open(P + 'traces.json'))):
    pr = tok(tok.apply_chat_template([{"role": "user", "content": IT[t["id"]]}], tokenize=False, add_generation_prompt=True,
             enable_thinking=True), add_special_tokens=False).input_ids
    assert len(pr) == t["n_in"], (t["id"], len(pr), t["n_in"])
    SEQ.append(dict(i=i, id=t['id'], n_in=len(pr), ids=pr + t['gen_ids']))

model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map='cuda').eval()
LT = model.config.text_config.layer_types
LIN = {l: j for j, l in enumerate(i for i, t in enumerate(LT) if t == 'linear_attention')}
assert len(LIN) == NL

# capture the GDN kernel inputs (raw q,k before l2norm; v, g, beta)
orig = M.torch_chunk_gated_delta_rule
CAP, REF, want_ref = [], [], [False]
def cap(query, key, value, g, beta, **kw):
    CAP.append((query[0], key[0], value[0], g[0], beta[0]))
    if want_ref[0]:   # same kernel, fp32 query => fp32 output; the model itself continues with its own bf16 call
        REF.append(orig(query[:, :256].float(), key[:, :256], value[:, :256], g=g[:, :256], beta=beta[:, :256], **dict(kw, output_final_state=False))[0][0].float())
    return orig(query, key, value, g=g, beta=beta, **kw)
M.torch_chunk_gated_delta_rule = cap

def forward(s):
    """yields (t0, q[n,24,16,128], k[n,24,16,128], v[n,24,32,128], g[n,24,32], beta[n,24,32]) per chunk, raw dtypes"""
    ids = torch.tensor(s['ids'], device='cuda')[None]
    cache = DynamicCache(config=model.config.text_config)
    for t0 in range(0, ids.shape[1], CHUNK):
        CAP.clear()
        model.model(input_ids=ids[:, t0:t0 + CHUNK], past_key_values=cache, use_cache=True)
        assert len(CAP) == NL
        yield (t0,) + tuple(torch.stack([c[a] for c in CAP], 1) for a in range(5))

def nk(x): return M.l2norm(x.float(), dim=-1, eps=1e-6)

if mode == 'basis':
    C = []
    for s in SEQ:
        c = torch.zeros(NL, NK, D, D, dtype=torch.float64, device='cuda')
        for t0, q, k, v, g, b in forward(s):
            kn = nk(k).permute(1, 2, 0, 3).double()
            c += kn.transpose(-1, -2) @ kn
        C.append(c.cpu()); print(s['i'], len(s['ids']), flush=True)
    C = torch.stack(C)
    W, ev = [], []
    for half in (0, 1):
        e, V = torch.linalg.eigh(C[half::2].sum(0).cuda())
        W.append(V.flip(-1).float().cpu()); ev.append(e.flip(-1).cpu())
    torch.save(dict(W=torch.stack(W), ev=torch.stack(ev)), out + '/basis.pt')
    sys.exit()

WB = torch.load(out + '/basis.pt')['W'].cuda()   # [2,24,16,128,128]

# ---------------- recurrences ----------------
NR = len(RANKS)
RING = 4
# modes: 0-3 static teacher-forced (ranks), 4 ring teacher-forced, 5-8 static rollout (ranks), 9 ring rollout; 10 = dense reference norm
NM = 2 * (NR + 1)

@torch.jit.script
def run_block(q, k, v, a, beta, S, Z: list[torch.Tensor], Zr, kr, dt, dr, acc, band, valid, t0: int, ranks: list[int], o_out):
    # q,k [n,H,128] rotated; v [n,H,128]; a,beta [n,H]; S dense [H,128,128]; Z static rollout [H,r,128]; Zr ring rollout [H,16,128]
    # kr ring keys [H,4,112]; dt / dr ring writes of teacher-forced / rollout [H,4,128]; acc [3,H,11,3] sums of squares (read, erase, write)
    nr = len(ranks)
    R = ranks[0]
    for i in range(q.shape[0]):
        ai = a[i][:, None, None]; b = beta[i][:, None]
        ki = k[i][:, None, :]; qi = q[i][:, None, :]; vi = v[i]
        S.mul_(ai)
        for r in range(nr):
            Z[r].mul_(ai)
        Zr.mul_(ai); dt.mul_(ai); dr.mul_(ai)
        # contributions of the row segments [0:r0], [r0:r1], ... of the dense state
        lo: list[int] = [0] + ranks
        hi: list[int] = ranks + [128]
        kseg: list[torch.Tensor] = []
        for s in range(nr + 1):
            kseg.append(torch.bmm(ki[:, :, lo[s]:hi[s]], S[:, lo[s]:hi[s]]).squeeze(1))
        tail_k: list[torch.Tensor] = [kseg[nr]]
        for s in range(nr - 1, -1, -1):
            tail_k.append(tail_k[-1] + kseg[s])       # tail_k[j] = sum of segments >= nr - j
        kv = tail_k[nr]
        d = b * (vi - kv)
        S.baddbmm_(k[i][:, :, None], d[:, None, :])
        qseg: list[torch.Tensor] = []
        for s in range(nr + 1):
            qseg.append(torch.bmm(qi[:, :, lo[s]:hi[s]], S[:, lo[s]:hi[s]]).squeeze(1))
        tail_q: list[torch.Tensor] = [qseg[nr]]
        for s in range(nr - 1, -1, -1):
            tail_q.append(tail_q[-1] + qseg[s])
        o = tail_q[nr]
        if t0 + i < o_out.shape[0]:
            o_out[t0 + i] = o
        kp = k[i][:, R:]
        wk = torch.bmm(kr, kp[:, :, None]).transpose(1, 2)      # [H,1,4]
        wq = torch.bmm(kr, q[i][:, R:, None]).transpose(1, 2)
        read: list[torch.Tensor] = []; erase: list[torch.Tensor] = []; write: list[torch.Tensor] = []
        for r in range(nr):                                      # static, teacher-forced: error = rows >= rank
            e = tail_k[nr - r - 1]
            read.append(tail_q[nr - r - 1]); erase.append(e); write.append(b * e)
        e = tail_k[nr - 1] - torch.bmm(wk, dt).squeeze(1)        # ring, teacher-forced
        slot = (t0 + i) % 4
        kr[:, slot] = kp
        dt[:, slot] = d
        wq2 = torch.bmm(kr, q[i][:, R:, None]).transpose(1, 2)
        read.append(tail_q[nr - 1] - torch.bmm(wq2, dt).squeeze(1)); erase.append(e); write.append(b * e)
        for r in range(nr):                                      # static rollout
            n = ranks[r]
            kvh = torch.bmm(ki[:, :, :n], Z[r]).squeeze(1)
            dh = b * (vi - kvh)
            Z[r].baddbmm_(k[i][:, :n, None], dh[:, None, :])
            oh = torch.bmm(qi[:, :, :n], Z[r]).squeeze(1)
            read.append(o - oh); erase.append(kv - kvh); write.append(d - dh)
        # ring rollout: ring keys are those of writes t-4..t-1 for the erase (wk), t-3..t for the read (wq2)
        kvh = torch.bmm(ki[:, :, :R], Zr).squeeze(1) + torch.bmm(wk, dr).squeeze(1)
        dh = b * (vi - kvh)
        Zr.baddbmm_(k[i][:, :R, None], dh[:, None, :])
        dr[:, slot] = dh
        oh = torch.bmm(qi[:, :, :R], Zr).squeeze(1) + torch.bmm(wq2, dr).squeeze(1)
        read.append(o - oh); erase.append(kv - kvh); write.append(d - dh)
        read.append(o); erase.append(kv); write.append(d)
        sq = torch.stack([torch.stack(read, 1), torch.stack(erase, 1), torch.stack(write, 1)], 2).square().sum(-1)   # [H,11,3]
        bi = band[i]                                             # [H] 0..2, valid marks scored tokens
        acc.scatter_add_(0, bi[None, :, None, None].expand(1, sq.shape[0], sq.shape[1], 3), (sq * valid[i][:, None, None]).double()[None])

def run(batch, o_keep):
    B = len(batch); H = NH * B
    T = max(len(s['ids']) for s in batch)
    t_start = time.time()
    I = [torch.zeros(T, NL, n, D, dtype=torch.bfloat16, device='cuda') for _ in range(B) for n in (NK, NK, NV)]
    G = torch.zeros(T, B, NL, NV, device='cuda'); Bt = torch.zeros(T, B, NL, NV, device='cuda')
    for bi, s in enumerate(batch):
        want_ref[0] = (s['i'] == o_keep)
        for t0, q, k, v, g, b in forward(s):
            n = q.shape[0]
            for x, y in zip(I[3 * bi:3 * bi + 3], (q, k, v)):
                assert y.dtype == torch.bfloat16
                x[t0:t0 + n] = y
            G[t0:t0 + n, bi] = g.float(); Bt[t0:t0 + n, bi] = b.float()
            want_ref[0] = False
    z = lambda *sh: torch.zeros(*sh, device='cuda')
    S = z(H, D, D); Z = [z(H, r, D) for r in RANKS]; Zr = z(H, RANKS[0], D)
    kr = z(H, RING, D - RANKS[0]); dt = z(H, RING, D); dr = z(H, RING, D)
    acc = torch.zeros(3, H, NM + 1, 3, dtype=torch.float64, device='cuda')
    o_out = z(256, H, D)
    gsum = z(B, NL, NV); 
    nin = torch.tensor([s['n_in'] for s in batch], device='cuda'); ln = torch.tensor([len(s['ids']) for s in batch], device='cuda')
    W = torch.stack([WB[1 - s['i'] % 2] for s in batch])        # [B,24,16,128,128], basis of the other split
    for t0 in range(0, T, BLK):
        n = min(BLK, T - t0)
        rot = []
        for a in range(2):
            x = torch.stack([nk(I[3 * bi + a][t0:t0 + n]) for bi in range(B)], 1)          # [n,B,24,16,128]
            x = (x.permute(1, 2, 3, 0, 4) @ W).permute(3, 0, 1, 2, 4)                        # [n,B,24,16,128]
            rot.append(x.repeat_interleave(NV // NK, dim=3).reshape(n, H, D).contiguous())
        q, k = rot[0] * D ** -0.5, rot[1]
        v = torch.stack([I[3 * bi + 2][t0:t0 + n] for bi in range(B)], 1).float().reshape(n, H, D)
        g = G[t0:t0 + n]; beta = Bt[t0:t0 + n].reshape(n, H)
        t = torch.arange(t0, t0 + n, device='cuda')[:, None]
        gp = t - nin[None]; val = (gp >= 0) & (t < ln[None]) & (gp < BANDS[-1])
        band = (gp >= BANDS[0]).long() + (gp >= BANDS[1]).long()
        gsum += (g * val[:, :, None, None]).sum(0)
        run_block(q, k, v, g.reshape(n, H).exp(), beta, S, Z, Zr, kr, dt, dr, acc,
                  band.repeat_interleave(NH, 1), val.repeat_interleave(NH, 1), t0, RANKS, o_out)
    nsc = torch.stack([((torch.arange(T, device='cuda')[:, None] - nin >= (0 if j == 0 else BANDS[j - 1])) &
                        (torch.arange(T, device='cuda')[:, None] - nin < BANDS[j]) & (torch.arange(T, device='cuda')[:, None] < ln)).sum(0) for j in range(3)], 1)
    print('batch', [s['i'] for s in batch], T, round(time.time() - t_start), 's', flush=True)
    return (acc.reshape(3, B, NL, NV, NM + 1, 3).permute(1, 0, 2, 3, 4, 5).cpu().numpy(),
            (gsum / nsc.sum(1)[:, None, None]).cpu().numpy(), nsc.cpu().numpy(), o_out, T)

order = sorted(SEQ, key=lambda s: len(s['ids']))
if smoke: order = order[:smoke]
NB = 4
batches = [order[i:i + NB] for i in range(0, len(order), NB)]
ACC = np.zeros((len(SEQ), 3, NL, NV, NM + 1, 3)); MG = np.zeros((len(SEQ), NL, NV)); NS = np.zeros((len(SEQ), 3))
for bn, batch in enumerate(batches):
    keep = batch[0]['i'] if bn == 0 else -1
    a, mg, ns, o_out, T = run(batch, keep)
    for bi, s in enumerate(batch):
        ACC[s['i']], MG[s['i']], NS[s['i']] = a[bi], mg[bi], ns[bi]
    if bn == 0:   # setup check: per-step fp32 recurrence (rotated basis) vs the model's GDN kernel output, first 256 tokens
        chk = []
        for l in range(NL):
            ref = REF[l]                                                   # [256,32,128]
            mine = o_out[:, l * NV:(l + 1) * NV]
            rel = (mine - ref).norm(dim=-1) / ref.norm(dim=-1)
            flat = (mine - ref).norm() / ref.norm()
            chk.append([float(rel.max()), float(flat)])
        print('setup check per GDN layer [max per token/head rel err, layer rel err]:', chk, flush=True)
        json.dump(chk, open(out + '/check.json', 'w'))
    np.savez(out + '/acc.npz', acc=ACC, mg=MG, ns=NS, ranks=RANKS, ids=[s['id'] for s in SEQ])
