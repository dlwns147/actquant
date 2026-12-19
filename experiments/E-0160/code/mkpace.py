"""E-0160 p1 step 2: build code/pace/fqpace_r.py (copy of E-0156 code_p3/fqpace.py) and code/pace/run131r.py (copy of code_p3/run131p.py). fqpace.py itself is not edited.
fqpace_r: (1) prompt rounded after every position that is a multiple of 256 (the repository / paper harness, Schedule(prefill=256, prompt_end=False)); NO rounding at the prompt end;
(2) prompt k and v are INT8-rounded (raw, before the L2 norm, as the repository's _round_buffer does on the op arguments) by wrapping fused_post_conv_prep (apply_l2norm=False, round, normalise);
(3) needs the prompt run in pieces that end on multiples of 256: run131r.py E160_CHUNK=256 (chunked prefill, long_prefill_token_threshold 256, token budget >= max_seqs * 257 so no piece is cut short)."""
import re, os, shutil
E = '/SSD/actquant_rloop/E-0156/code_p3'; D = '/SSD/actquant_rloop/E-0160/code/pace'
os.makedirs(D, exist_ok=True)
s = open(f'{E}/fqpace.py').read()
def rep(a, b, cnt=1):
    global s
    assert s.count(a) >= 1, a
    s = s.replace(a, b) if cnt == 0 else s.replace(a, b, cnt)
rep('def round_rows(ssm, idx, lens, j, force=False):', 'def round_rows(ssm, idx, lens, j, force=False, period=None):')
rep("    L = _layer(j, ssm.device)\n    NS, H, V, K = ssm.shape\n", "    L = _layer(j, ssm.device); period = period or S['period']\n    NS, H, V, K = ssm.shape\n")
rep("((idx > 0) & ((lens_.long() % S['period']) == 0))", "((idx > 0) & ((lens_.long() % period) == 0))")
rep("S['hm'][ssm.device], S['period'], H=H", "S['hm'][ssm.device], period, H=H")
rep("c = chk['acc'].setdefault('force' if force else 'dec',", "c = chk['acc'].setdefault('force' if force else ('chunk' if period != S['period'] else 'dec'),")
rep("    STATS['pre_launch' if force else 'dec_launch'] += 1\n", "    STATS['pre_launch' if force else ('chunk_launch' if period != S['period'] else 'dec_launch')] += 1\n    if chk is not None and not force and period != S['period']:\n        h_ = chk['acc'].setdefault('chunk_lens', dict(multiple_of_period=0, other=0)); ll = lens_[idx > 0]\n        h_['multiple_of_period'] += int((ll % period == 0).sum()); h_['other'] += int((ll % period != 0).sum())\n")
rep("STATS = dict(dec_launch=0, pre_launch=0, kv_round_calls=0)", "STATS = dict(dec_launch=0, pre_launch=0, chunk_launch=0, kv_round_calls=0, pp_kv_calls=0)")
rep("VB: tl.constexpr, FORCE: tl.constexpr):", "VB: tl.constexpr, FORCE: tl.constexpr, SDT: tl.constexpr = 0):")
rep("        sc = tl.maximum((hi - lo) * tl.div_rn(1.0, qmax), 1e-12)   # torch: tensor / python scalar = multiply by fp32 reciprocal\n",
    "        sc = tl.maximum((hi - lo) * tl.div_rn(1.0, qmax), 1e-12)   # torch: tensor / python scalar = multiply by fp32 reciprocal\n"
    "        if SDT == 1:\n            sc = tl.maximum(sc.to(tl.float16).to(tl.float32), 5.960464477539063e-08)   # repository scale_dtype='fp16'\n"
    "        elif SDT == 2:\n            sc = tl.maximum(sc.to(tl.bfloat16).to(tl.float32), 5.960464477539063e-08)\n")
rep("FORCE=force,\n", "FORCE=force, SDT=S['sdt'],\n")
rep("hm={}, ofs=None)", "hm={}, ofs=None, sdt={'fp32': 0, 'fp16': 1, 'bf16': 2}[os.environ.get('PACE_SCALE', 'fp32')])")
# prompt INT8 writes: wrap fused_post_conv_prep
rep("    QG.fused_sigmoid_gating_delta_rule_update = fsg\n",
"""    QG.fused_sigmoid_gating_delta_rule_update = fsg
    ofp = QG.fused_post_conv_prep
    from vllm.third_party.flash_linear_attention.ops.chunk import l2norm_fwd

    def fpp(*a, **kw):
        if S['cur'] is None or S['off'] or not kw.get('apply_l2norm', False):
            return ofp(*a, **kw)
        q, k1, v1, g, beta = ofp(*a, **kw)            # stock call: q normalised once (fp32 -> bf16), g, beta
        kw2 = dict(kw); kw2['apply_l2norm'] = False
        _, k, v, _, _ = ofp(*a, **kw2)                # raw k, v (bf16 conv output)
        STATS['pp_kv_calls'] += 1
        return q, l2norm_fwd(int8_round(k)), int8_round(v), g, beta
    QG.fused_post_conv_prep = fpp
""")
rep("""        if md.num_prefills > 0 and not S['off']:
            round_rows(self.kv_cache[1], md.prefill_state_indices, None, j, force=True)""",
"""        if md.num_prefills > 0:
            nd = md.num_decodes; lp = S['lens'][nd: nd + md.num_prefills]
            assert lp.shape[0] == md.prefill_state_indices.shape[0], (lp.shape, md.prefill_state_indices.shape)
            if not S['off']:
                round_rows(self.kv_cache[1], md.prefill_state_indices, lp, j, force=False, period=int(os.environ.get('E160_CHUNK', '256')))
            if os.environ.get('E160_DUMP'):      # diagnostic: dump the state of rows whose length is in E160_DUMP_LENS (their last prompt call), for the chunked-vs-whole comparison
                want = [int(x) for x in os.environ['E160_DUMP_LENS'].split(',')]
                for i_, ln_ in enumerate(lp.tolist()):
                    if ln_ in want:
                        os.makedirs(os.environ['E160_DUMP'], exist_ok=True)
                        torch.save(self.kv_cache[1][int(md.prefill_state_indices[i_])].clone().cpu(), f"{os.environ['E160_DUMP']}/st_L{j}_n{ln_}.pt")""")
rep("C._forward_core = core; C._e156p = True", "C._forward_core = core; C._e156p = True")
rep("PACE-4/8 fake quant installed", "PACE-4/8 (E-0160 repaired prompt schedule) fake quant installed")
open(f'{D}/fqpace_r.py', 'w').write(s)
r = open(f'{E}/run131p.py').read()
assert 'import fqpace; fqpace.install' in r
r = r.replace('import fqpace; fqpace.install', 'import fqpace_r as fqpace; fqpace.install')
old = "max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,\n          enable_prefix_caching=False, enable_chunked_prefill=False,"
assert old in r
new = "max_num_seqs=a.max_seqs, max_num_batched_tokens=(a.max_seqs * (int(os.environ['E160_CHUNK']) + 1) + 64 if os.environ.get('E160_CHUNK') else MML),\n          enable_prefix_caching=False, enable_chunked_prefill=bool(os.environ.get('E160_CHUNK')), **(dict(long_prefill_token_threshold=int(os.environ['E160_CHUNK']), async_scheduling=False) if os.environ.get('E160_CHUNK') else {}),"
r = r.replace(old, new)
open(f'{D}/run131r.py', 'w').write(r)
import py_compile; py_compile.compile(f'{D}/fqpace_r.py', doraise=True); py_compile.compile(f'{D}/run131r.py', doraise=True); print('built pace')
