"""E-0111 exec_1: PACKED per-sequence byte measurements on engine98x (E-0098 exec_22) for the reservation.
usage (gs15, E-0098 tf5 env, PYTHONPATH e98u_code first): E93_MF=8 python mem111.py <out.json>
Measures with torch.cuda.memory_allocated deltas (allocator-held bytes, not formulas):
  kv[U2|U3|U4][T]   packed KV slice (arenas + rings + scales, all 8 attention layers) per row at slice length T, for several T
                    (slope = bytes / token, intercept = rings / fixed)
  state_codes       GGA+PW per-row store (codes + aux + PW queue) = FastStore slice per row (S2_GGA_PW)
  fp32_state        vLLM / engine fp32 GDN recurrent state per row (24 layers x H x 128 x 128 x 4) and the conv state per row
  dec_scratch       the per-step pre-encode block SS + ps per row (engine98u.scratch_bytes / MF)
  conv_ws           peak extra allocation of the fp32 -> codes conversion (FastStore.enc, exact mode) of ONE row, one layer at a time
                    (the live fp32 state is converted layer by layer; codes are written into the row's store)"""
import os, sys, json, time
os.environ.setdefault('E93_MF', '8')
import engine98x as EX                      # noqa: F401  (first: engine98u + class kernel)
import engine98u as EU
import engine98i as EI
import state98f as SF
import packed98 as P
import torch
import hyb93b as H, lib97
EI.takeover()
out = sys.argv[1]
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
MF = P.MF
R = dict(MF=MF, engine='engine98x', info=str(EU.INFO), t=time.strftime('%F %T'))
def alloc(): torch.cuda.synchronize(); return torch.cuda.memory_allocated()
TS = [4096, 8192, 16384, 17408, 18432, 33792, 34816]
R['kv'] = {}
for case in ('U2', 'U3', 'U4'):
    eng, ctx = EI.build(model, tok, att, case, None, None)
    R['kv'][case] = {}
    for T in TS:
        a0 = alloc(); sl = eng.slice_cls(eng, T); a1 = alloc()
        R['kv'][case][T] = dict(slice_per_row=(a1 - a0) / MF, formula=P.seq_bytes(eng, P.up(T, 1024)))
        del sl; torch.cuda.empty_cache()
    print('MEM111 kv', case, json.dumps(R['kv'][case]), flush=True)
    del eng; torch.cuda.empty_cache()
# state codec store (GGA+PW) per row + decode scratch
eng, ctx = EI.build(model, tok, att, 'U3', None, 'S2_GGA_PW')
st = eng.state_store
a0 = alloc(); s1 = st.new_slice(); a1 = alloc()
R['state_codes'] = dict(slice_per_row=(a1 - a0) / MF, bytes_per_seq=st.bytes_per_seq(),
                        per_layer={str(j): sum(t[0].numel() * t.element_size() for t in d.values()) for j, d in s1['S'].items()})
R['dec_scratch'] = dict(per_row=EU.scratch_bytes(eng) / MF)
# conversion workspace: ONE row, every GDN layer in turn (exact encode, as the vLLM runner's gdn_prefill_encode at the switch)
Hs = {j: st.lay[j].H for j in st.lay}
peak = 0; per = {}
for j in sorted(st.lay):
    d = {k: v[:1] for k, v in s1['S'][j].items()}
    x = torch.randn(1, Hs[j], SF.KD, SF.VD, device='cuda') * 0.05
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); b0 = torch.cuda.memory_allocated()
    xt = x.transpose(-1, -2).contiguous().transpose(-1, -2)          # the transposed fp32 copy the runner makes (vLLM [H,V,K] -> [H,K,V])
    st.enc(j, d, xt.contiguous(), xt.contiguous())
    torch.cuda.synchronize(); pk = torch.cuda.max_memory_allocated() - b0
    per[str(j)] = pk; peak = max(peak, pk); del xt
R['conv_ws'] = dict(peak_one_layer=peak, per_layer=per, H=Hs)
# fp32 state / conv state per row (shapes of the engine's own fp32 GDN state, gdn modules)
gm = SF._gdn_module(model) if hasattr(SF, '_gdn_module') else None
nst = 0; nconv = 0
for j, L in st.lay.items(): nst += L.H * SF.KD * SF.VD * 4
cfg = model.config.get_text_config()
try:
    conv_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads * 2 + cfg.linear_value_head_dim * cfg.linear_num_value_heads
    nconv = len(st.lay) * conv_dim * (cfg.linear_conv_kernel_dim - 1) * 2
except Exception as e: nconv = None; R['conv_err'] = repr(e)
R['fp32_state'] = dict(bytes=nst, n_gdn_layers=len(st.lay))
R['conv_state_bf16'] = nconv
json.dump(R, open(out, 'w'), indent=1)
print('MEM111', json.dumps({k: v for k, v in R.items() if k != 'kv'}), flush=True)
