"""E-0137 issue 1: packed-engine arena measurement for ONE 2,048-token request per arm (E-0126 engine98y + arms126 rows).
usage (gs15 aqrl_main, env_x19.sh, CUDA_VISIBLE_DEVICES set): python arena137.py <ROW: K3D93|K3G93|K> <out.json>
Verifies the loaded plan path + sha256 (engine98y.SPLAN), the resident state dtype and every persistent buffer in the per-sequence state slice (PW queues included), the KV arena bytes
(packed98.seq_bytes at Tcap 2048) and the measured torch peak of the one request (minus weights, B=1, MF=32 scratch reported separately)."""
import os, sys, json, hashlib, math
PL = dict(K3D93='/SSD/actquant_rloop/E-0128/p12/plans/plan_K3D93.pt', K3G93='/SSD/actquant_rloop/E-0136/plans/plan_G20.pt')
row, out = sys.argv[1], sys.argv[2]
os.environ['E93_MF'] = '32'; os.environ['E126_S'] = '1'; os.environ['E126_AUTO'] = '/SSD/actquant_rloop/E-0126/p3/bench126s_rtx.json:auto_max'
import arms126
if row in PL: arms126.PLANS[row] = PL[row]; arms126.ROWS[row] = ('U3', row)
arms126.pre(row)
import engine98y as EY
arms126.add()
import engine98u as EU, engine98t as ET, engine98i as EI, engine98f as EF, engine98j as EJ, packed98 as P, torch, time
import hyb93b as H, gen98 as G98, lib97, mathscore as M, sched98t
from sampler import SEED_BASE
from run98t import load_items
its = load_items('/SSD/actquant_rloop/E-0132/items/fresh120_p12.json', 1)
label, kv_pick, state, entry = G98.resolve(row)
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
torch.cuda.synchronize(); w0 = torch.cuda.memory_allocated()
eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=True)
x = its[0]; ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
n_in = len(ids); NGEN = 2048 - n_in
it = dict(ids=ids, cap=NGEN, key=x['idx'], x=x, stops=(), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx'])))
Tmax = 2048
st = eng.state_store; rec = dict(row=row, label=label, state=str(state), n_in=n_in, n_gen_forced=NGEN, Tmax=Tmax, splan=EY.SPLAN, state_kind=getattr(st, 'fast_kind', getattr(st, 'kind', None)))
if EY.SPLAN: rec['plan_sha256'] = hashlib.sha256(open(EY.SPLAN, 'rb').read()).hexdigest()
rec['kv_seq_bytes_2048'] = int(P.seq_bytes(eng, P.up(Tmax, 1024)))
rec['state_bytes_per_seq'] = int(st.bytes_per_seq()) if hasattr(st, 'bytes_per_seq') else 0
if hasattr(st, 'slices'): st.slices = []
import gc; gc.collect(); torch.cuda.synchronize(); d0 = torch.cuda.memory_allocated()
sl = eng.slice_cls(eng, P.up(Tmax, 1024)); torch.cuda.synchronize(); d1 = torch.cuda.memory_allocated()
seen = set(); bufs = {}
def walk(o, pre, depth=0):
    if depth > 8 or id(o) in seen: return
    if torch.is_tensor(o):
        if o.is_cuda and o.data_ptr() not in seen: seen.add(o.data_ptr()); bufs[pre] = dict(shape=list(o.shape), dtype=str(o.dtype), bytes=o.numel() * o.element_size())
        return
    seen.add(id(o))
    if isinstance(o, dict):
        for k, v in o.items(): walk(v, f'{pre}/{k}', depth + 1)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o[:200]): walk(v, f'{pre}[{i}]', depth + 1)
    elif hasattr(o, '__dict__') and type(o).__module__ != 'builtins':
        for k, v in vars(o).items():
            if k in ('e', 'eng', 'items', 'model', 'views', 'graph', '_g', '_gout'): continue
            walk(v, f'{pre}.{k}', depth + 1)
walk(sl, 'slice')
import re
agg = {}
for k, v in bufs.items():
    g = re.sub(r'\[\d+\]|/\d+|\.layers/\d+', '', k); g = re.sub(r'/\d+', '', g); a_ = agg.setdefault(g + '|' + v['dtype'], dict(n=0, bytes=0)); a_['n'] += 1; a_['bytes'] += v['bytes']
rec['slice_rows_MF'] = EF.MF; rec['slice_alloc_delta_bytes'] = int(d1 - d0); rec['slice_alloc_per_row'] = (d1 - d0) / EF.MF
rec['slice_buffers_by_group'] = agg; rec['slice_tensor_bytes_total'] = sum(v['bytes'] for v in bufs.values()); rec['slice_tensor_bytes_per_row'] = rec['slice_tensor_bytes_total'] / EF.MF; rec['n_slice_tensors'] = len(bufs)
pass
rec['scratch_bytes_MF32'] = int(EU.scratch_bytes(eng)) if st is not None else 0; rec['scratch_bytes_per_row'] = rec['scratch_bytes_MF32'] / EF.MF
import state98f as SF2
gd = [m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')]
rec['n_gdn_layers'] = len(gd)
rec['conv_state_bytes_per_row'] = int(sum(m.conv1d.weight.shape[0] * m.conv1d.weight.shape[2] * m.conv1d.weight.element_size() for m in gd)); rec['conv_state_dtype'] = str(gd[0].conv1d.weight.dtype); rec['conv_state_len'] = int(gd[0].conv1d.weight.shape[2])
fp32_rec = int(sum(SF2._nh(m) * SF2.KD * SF2.VD * 4 for m in gd))
rec['recurrent_state_resident'] = ('fp32 [H,128,128] per GDN layer, allocated in HF cache at join: %d B/row' % fp32_rec) if st is None else 'packed codes/aux/queue (slice.state, uint8+fp16+fp8-queue uint8+fp32 scales) + fp32 decode scratch SS/SO (MF rows)'
rec['recurrent_state_fp32_bytes_per_row_if_dense'] = fp32_rec
rec['state_dtype'] = 'fp32' if st is None else 'packed GGA codes uint8 + fp16 aux + PW queue uint8(FP8 e4m3)+fp32 scale; width-32 heads = fp32 in aux row'
rec['arena_bytes_2048'] = rec['slice_alloc_per_row'] + rec['scratch_bytes_per_row'] + rec['conv_state_bytes_per_row'] + (fp32_rec if st is None else 0)
if row in PL:
    _pl = torch.load(PL[row], map_location='cpu', weights_only=False)['plan']; hist = {}
    for _l, (_b, _w) in _pl.items():
        for _x in _b.tolist(): hist[int(_x)] = hist.get(int(_x), 0) + 1
    rec['plan_head_bits_hist'] = hist; rec['plan_path_loaded_by_engine'] = EY.SPLAN
# RESIDENT layout check (launch_2 issue 2): the per-head bit widths and byte counts are read from the LIVE state object (st.lay[j].heads = (bits, code off, aux off, code bytes, aux elems))
# and from the shapes of the live slice tensors (sl.state['S'][j]), then compared with the frozen plan; the plan file is read only to give the reference per-layer bit lists.
fails = []; res = dict(kind='dense fp32 (no plan)' if st is None else str(rec['state_kind']))
if st is not None and row in PL:
    lay = getattr(st, 'lay', None)
    if not lay: fails.append('live state has no .lay (resident layout not inspectable)')
    else:
        keys = sorted(lay); live = [[int(h[0]) for h in lay[j].heads] for j in keys]; res['n_layers_live'] = len(keys)
        pbits = [[int(x) for x in _pl[k][0].tolist()] for k in sorted(_pl)]
        if live != pbits: fails.append('live per-head bits differ from the frozen plan (layer/head order)')
        lh = {}
        for L in live:
            for b in L: lh[b] = lh.get(b, 0) + 1
        res['resident_head_bits_hist'] = {str(k): v for k, v in sorted(lh.items())}
        if {int(k): v for k, v in lh.items()} != rec['plan_head_bits_hist']: fails.append('resident bits histogram != plan histogram')
        Sd = sl.state['S']; per = []
        for n_, j in enumerate(keys):
            hs = lay[j].heads; nb = sum(int(h[3]) for h in hs); na = sum(int(h[4]) for h in hs); d = Sd[j] if isinstance(Sd, dict) else Sd[n_]
            cb, ab = int(d['codes'].shape[-1]) * d['codes'].element_size(), int(d['aux'].shape[-1])
            if int(d['codes'].shape[-1]) != nb or ab != na or d['codes'].dtype != torch.uint8 or d['aux'].dtype != torch.float16: fails.append(f'layer {j}: live tensor shape/dtype != layout bytes (codes {tuple(d["codes"].shape)} vs {nb}, aux {tuple(d["aux"].shape)} vs {na})')
            per.append([[int(x) for x in h] for h in hs])
        # launch_4 issue 3: LIVE PW queue tensors (qp, qps, qv, qvs of every GDN layer) against the frozen layout (frozen_plans.json pw_queue + heads_per_layer): shape, dtype, bytes; any mismatch fails the resident check
        FZ = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'frozen_plans.json'))); Q = FZ['pw_queue']; arm_ = 'D93' if row == 'K3D93' else 'G93'; Hf = FZ[arm_]['heads_per_layer']; MFq = int(EF.MF); pwq = []; qtot = 0
        if len(keys) != len(Hf): fails.append(f'PW queue: {len(keys)} live layers != frozen {len(Hf)}')
        if MFq != Q['MF']: fails.append(f'PW queue: live slice rows {MFq} != frozen {Q["MF"]}')
        for n_, j in enumerate(keys):
            d = Sd[j] if isinstance(Sd, dict) else Sd[n_]; Hn = Hf[n_] if n_ < len(Hf) else -1; ex = dict(qp=((MFq, Q['M_PW'], Hn, Q['K']), 1), qps=((MFq, Q['M_PW'], Hn), 4), qv=((MFq, Q['M_PW'], Hn, Q['V']), 1), qvs=((MFq, Q['M_PW'], Hn), 4)); ent = dict(layer=int(j), H=Hn)
            for nm, (shp, eb) in ex.items():
                t = d.get(nm) if hasattr(d, 'get') else None
                if t is None: fails.append(f'layer {j}: PW queue tensor {nm} missing'); continue
                live = dict(shape=list(t.shape), dtype=str(t.dtype), bytes=int(t.numel() * t.element_size())); expb = int(math.prod(shp) * eb); ent[nm] = live; qtot += live['bytes']
                if tuple(t.shape) != shp or live['dtype'] != Q['dtypes'][nm] or live['bytes'] != expb or not t.is_cuda: fails.append(f'layer {j}: PW queue {nm} live {live} != frozen shape {list(shp)} dtype {Q["dtypes"][nm]} bytes {expb}')
            pwq.append(ent)
        res['pw_queue'] = dict(layers=pwq, bytes_total_slice=int(qtot), bytes_per_row=qtot / MFq, expected_bytes_per_row=int(sum(Q['M_PW'] * h * (Q['K'] + Q['V'] + 8) for h in Hf)), M_PW=Q['M_PW'])
        if abs(res['pw_queue']['bytes_per_row'] - res['pw_queue']['expected_bytes_per_row']) > 0: fails.append('PW queue bytes per row != frozen layout')
        res['resident_state_row_bytes'] = int(sum(int(d['codes'].shape[-1]) + 2 * int(d['aux'].shape[-1]) for d in (Sd.values() if isinstance(Sd, dict) else Sd)))
        res['resident_layout_sha256'] = hashlib.sha256(json.dumps(per).encode()).hexdigest()
elif st is None: res['note'] = 'dense fp32 recurrent state, no plan'
else: fails.append('plan row but no plan loaded')
if rec['n_in'] + rec['n_gen_forced'] != 2048: fails.append('calibration length != 2048')
res['fails'] = fails; res['pass'] = not fails; rec['resident'] = res; rec['resident_check_pass'] = not fails; rec['resident_layout_sha256'] = res.get('resident_layout_sha256')
del sl; gc.collect()
rec['kv_bytes_by_tcap'] = {str(T): int(P.seq_bytes(eng, T)) for T in (1024, 2048, 3072, 4096, 8192, 12288, 16384, 17408)}
rec['kv_bytes_per_token'] = (rec['kv_bytes_by_tcap']['16384'] - rec['kv_bytes_by_tcap']['2048']) / (16384 - 2048)
rec['kv_slope_linear_check'] = all(abs((rec['kv_bytes_by_tcap'][str(T)] - rec['kv_bytes_by_tcap']['2048']) - rec['kv_bytes_per_token'] * (T - 2048)) < 1 for T in (3072, 4096, 8192, 12288, 17408))

torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); a0 = torch.cuda.memory_allocated()
smp = ET.Sampler('prod'); t0 = time.time()
with torch.no_grad(), rt.context(), ctx():
    res = sched98t.run(eng, [it], 1, Tmax, smp, on_done=None, window=0.0, log=lambda m: None)
torch.cuda.synchronize()
rec.update(weights_bytes=int(w0), alloc_before_run=int(a0), alloc_after_run=int(torch.cuda.memory_allocated()), peak_run=int(torch.cuda.max_memory_allocated()), n_gen=len(it.get('_gen', [])), wall=time.time() - t0,
           engine_conf=str(EU.INFO)[:600], gpu=torch.cuda.get_device_name(), attn_impl=str(getattr(model.config, '_attn_implementation', None)))
json.dump(rec, open(out, 'w'), indent=1, default=str); print(json.dumps(rec, indent=1, default=str)[:4000])
