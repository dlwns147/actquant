"""E-0142: state dump / fp32 injection on top of fq125 (in-place GDN state fake quant).
mode 'fp'  : every row keeps vLLM's native fp32 GDN state (fq125 bypassed).
mode 'q'   : deployed fq125 path; a row whose slot is flagged native (after inject) runs vLLM's native fp32 kernel from then on.
Dump / inject happen in the sampler wrapper, after the forward of output step t0-1: the state then holds prompt + gen[:t0-1], the next forward
processes gen[t0-1] and samples gen[t0] (first free token). Row i of the sampler batch = row i of the GDN decode slot list of that forward.
The 3 GDN layers of one group share one state tensor and each has its OWN slot index, so slots and native flags are kept per layer."""
import torch
import fq125

R = dict(mode='q', ssm={}, idx={}, flag={}, any_nat=False, count={}, mixed_calls=0, injected=0, dumped=0)


def install(mode, plan):
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    native = QG.fused_sigmoid_gating_delta_rule_update
    R['mode'] = mode
    fq125.install(plan)
    quant = QG.fused_sigmoid_gating_delta_rule_update
    opre = fq125.apply_prefill

    def prefill(ssm, idx, j, lens=None):
        if j in R['flag']: R['flag'][j][idx.long().clamp_min(0)] = False
        R['ssm'][j] = ssm
        if R['mode'] == 'fp': return
        return opre(ssm, idx, j, lens)
    fq125.apply_prefill = prefill

    def fsg(**kw):
        j = fq125.S['cur']
        if j is None or kw.get('num_accepted_tokens') is not None: return quant(**kw)
        N = kw['q'].shape[1]; ssm = kw['initial_state']; idx = kw['ssm_state_indices'][:N]
        R['ssm'][j] = ssm; R['idx'][j] = idx
        if j not in R['flag']: R['flag'][j] = torch.zeros(ssm.shape[0], dtype=torch.bool, device=ssm.device)
        kn = dict(kw, ssm_state_indices=idx)
        if R['mode'] == 'fp': return native(**kn)
        if not R['any_nat']: return quant(**kw)
        nat = R['flag'][j][idx.long().clamp_min(0)] & (idx > 0); z = torch.zeros_like(idx)
        r = native(**dict(kn, ssm_state_indices=torch.where(nat, idx, z)))
        q = quant(**dict(kw, ssm_state_indices=torch.where(nat, z, idx)))
        R['mixed_calls'] += 1
        return torch.where(nat[None, :, None, None], r[0], q[0]), r[1]
    QG.fused_sigmoid_gating_delta_rule_update = fsg


def read(slots):
    """[L, H, V, K] fp32 on cpu. slots[n] = state slot of the n-th GDN layer."""
    return torch.stack([R['ssm'][j][s] for j, s in zip(sorted(R['ssm']), slots)]).cpu()


def inject(slots, x):
    """overwrite the slots with fp32 matrices x [L, H, V, K]; returns per layer: relative Frobenius error of the carried state vs x, the
    largest per-head norm ratio carried / x, and that head's index."""
    err, ratio, head = [], [], []
    for n, (j, s) in enumerate(zip(sorted(R['ssm']), slots)):
        y = x[n].to(R['ssm'][j].device); c = R['ssm'][j][s]
        err.append(float((c - y).norm() / y.norm()))
        m = (c.flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1)).max(0)
        ratio.append(float(m.values)); head.append(int(m.indices))
        R['ssm'][j][s] = y; R['flag'][j][s] = True
    R['any_nat'] = True; R['injected'] += 1
    return dict(err=err, ratio=ratio, head=head)


def hook_sampler(t0, fn):
    """fn(rid_base, slots per layer) is called once per request after the forward of output step t0-1."""
    import vllm.v1.worker.gpu.sample.sampler as SM
    oc = SM.Sampler.__call__

    def call(self, logits, input_batch):
        for i, ri in enumerate(input_batch.idx_mapping_np):
            rid = self.req_states.index_to_req_id.get(int(ri))
            if rid is None or not rid.startswith('e142'): continue
            b = rid.split('-')[0]
            c = R['count'].get(b, 0); R['count'][b] = c + 1        # c = output step being sampled now
            if c == t0 - 1:
                assert len(R['idx']) == len(R['ssm']) == 24 and all(i < v.shape[0] for v in R['idx'].values()), (i, len(R['idx']))
                slots = [int(R['idx'][j][i]) for j in sorted(R['idx'])]; assert min(slots) > 0
                assert len({(R['ssm'][j].data_ptr(), s) for j, s in zip(sorted(R['ssm']), slots)}) == 24, slots
                fn(b, slots)
        return oc(self, logits, input_batch)
    SM.Sampler.__call__ = call
