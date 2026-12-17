"""E-0143 p1 stage-1 capture: the E-0139 p1 harness (E-0128 p76 F32 reference run, W4 AWQ, fp32 state) run unchanged; keeps only the
reference inputs (k, v, g, beta per token, prompt-end state, vLLM state snapshots) of ONE GDN layer (default 21) for trace 0. usage: python cap143.py <p76 args>"""
import os, sys, json, time, atexit, importlib.util, runpy
import numpy as np
import torch

E128 = '/SSD/actquant_rloop/E-0128'
OUT = os.environ.get('E139_OUT', '/SSD/actquant_rloop/E-0139/out'); os.makedirs(OUT, exist_ok=True)
WIDTHS = [int(x) for x in os.environ.get('E139_WIDTHS', '2,3').split(',')]
CHK = os.environ.get('E139_CHK', '0') == '1'; WSQ = [b for b in WIDTHS if b != 32]
spec = importlib.util.spec_from_file_location('fq74', f'{E128}/code74/fq125.py'); fq74 = importlib.util.module_from_spec(spec); spec.loader.exec_module(fq74)
G = dict(layout=None, cap=None, dec=None, done={}, n_in=None, st={}, P={}, nt=None, step=0, chk={}, t0=time.time(), ntr=None)
H_, V_, K_, HK_ = 32, 128, 128, 16


def argval(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


TR = json.load(open(f"{E128}/{argval('--traces')}")); NTR = int(argval('--n', len(TR)))
NIN = [t['n_in'] for t in TR]; G['ntr'] = NTR
WT = {}
_T = torch.load(f'{E128}/p52/urun/plan_U_st_0_0_3.pt', weights_only=False); _names = list(_T['plan'].keys()); assert len(_names) == 24
for j, nm in enumerate(_names): WT[j] = _T['plan'][nm][1].float().contiguous()



CAPJ = int(os.environ.get('E143_LAYER', '21'))
D = dict(S0=None, k=[], v=[], g=[], b=[], vs=[], vt=[], ntok=0)


def l2(x): return x * (1.0 / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6))


@torch.no_grad()
def process(j, md, ssm_v, self_):
    """collect the layer-CAPJ reference inputs (k l2-normed, v, g, beta) of trace 0, same row handling as E-0139 cap139."""
    lay = G['layout']; nd = int(md.num_decodes); sv = md.non_spec_state_indices_tensor
    cap, dec = G['cap'], G['dec']; cu = md.prefill_query_start_loc if md.num_prefills > 0 else None
    for r, (rid, n) in enumerate(lay):
        tr = int(rid[2:].split('-')[0])
        if tr != 0 or j != CAPJ: continue
        if r < nd:
            k, v, g, b = l2(dec['k'][r:r + 1].float()), dec['v'][r:r + 1], dec['g'][r:r + 1], dec['b'][r:r + 1]
        else:
            p = r - nd; a0, a1 = int(cu[p]), int(cu[p + 1])
            if not bool(md.prefill_has_initial_state[p]):
                assert D['ntok'] == 0 and n == NIN[0]; D['S0'] = ssm_v[int(sv[r])].float().cpu(); continue
            k, v, g, b = cap['k'][0, a0:a1].float(), cap['v'][0, a0:a1], cap['g'][0, a0:a1], cap['beta'][0, a0:a1]
            if not bool(abs(float((k[0, 0] ** 2).sum()) - 1.0) < 1e-3): k = l2(k)
        for key, x in zip('kvgb', (k, v, g, b)): D[key].append(x.float().cpu().clone())
        D['ntok'] += k.shape[0]
        if D['ntok'] % 512 < k.shape[0] or D['ntok'] >= len(TR[0]['gen_ids']) - 16:
            D['vs'].append(ssm_v[int(sv[r])].float().cpu()); D['vt'].append(D['ntok'])


def save():
    d = {x: torch.cat(D[x]).numpy() for x in 'kvgb'}
    d.update(S0=D['S0'].numpy(), vs=torch.stack(D['vs']).numpy(), vt=np.array(D['vt']), w=WT[CAPJ].numpy(), n_in=NIN[0], ngen=len(TR[0]['gen_ids']))
    np.savez(f'{OUT}/inputs_L{CAPJ}_tr0.npz', **d)
    print('[cap143] saved tokens', D['ntok'], flush=True)


atexit.register(save)

# ---- patches (installed around fq125.install of the harness) -----------------------------------------------------------------------------------------
import fq125 as FQ
import vllm.v1.worker.gpu.model_runner as MR
_sort0 = MR.sort_batch_req_ids


def sort2(num_tokens_per_req, draft_tokens, decode_query_len):
    r = _sort0(num_tokens_per_req, draft_tokens, decode_query_len)
    G['layout'] = [(x, int(num_tokens_per_req[x])) for x in r] if all(str(x).startswith('sr') for x in r) else None
    return r


MR.sort_batch_req_ids = sort2
_inst0 = FQ.install


def inst2(plan):
    _inst0(plan)
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    C = QG.QwenGatedDeltaNetAttention; oc = C._forward_core
    ofd = FQ.fused_decode

    def fd2(ssm, idx, j, A_log, a, b, dt_bias, q, k, v):
        N = q.shape[0]
        G['dec'] = dict(q=q.float().clone(), k=k.float().clone(), v=v.float().clone(),
                        g=(-A_log.float().exp() * torch.nn.functional.softplus(a[:N].float() + dt_bias.float())).contiguous(), b=b[:N].float().sigmoid().contiguous())
        return ofd(ssm, idx, j, A_log, a, b, dt_bias, q, k, v)
    FQ.fused_decode = fd2

    def core2(self, mixed_qkv, b, a, core_attn_out):
        from vllm.forward_context import get_forward_context
        md = get_forward_context().attn_metadata; md = md.get(self.prefix) if isinstance(md, dict) else None
        if md is None or G['layout'] is None: return oc(self, mixed_qkv, b, a, core_attn_out)
        cg = self.chunk_gated_delta_rule
        if not getattr(cg, '_c139', False):
            ofm = cg._forward_method

            def fm(*a_, **k_):
                G['cap'] = {kk: (vv.detach() if torch.is_tensor(vv) else vv) for kk, vv in k_.items()}; return ofm(*a_, **k_)
            cg._forward_method = fm; cg._c139 = True
        G['cap'] = None; G['dec'] = None
        r = oc(self, mixed_qkv, b, a, core_attn_out)
        process(FQ._layer_j(self.prefix), md, self.kv_cache[1], self)
        return r
    C._forward_core = core2


FQ.install = inst2
sys.argv = [f'{E128}/code76/strided128_p76.py'] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
