"""E-0093 step 6 (d) CPU check: engine93x.Engine(mode='fp') leaves the shared kivi_config unchanged, so an engine85 Engine built
next in the same process passes its constructor asserts (engine93's fp mode set residual_length = 1e9 and broke it). Also shows
the old engine93 failing the same sequence. Mock model (config + 36 layer slots); no weights.
  python dfix93x.py --out <json>     (cwd = search_tf5)"""
import argparse, json, types
from model.kv_rotation import enable_kv_rotation
import engine85 as E85, engine93 as E93, engine93x as X
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); enable_kv_rotation(parts='kv')
def mock():
    kc = types.SimpleNamespace(k_bits=[2] * 36, v_bits=[2] * 36, k_group_size=[128] * 36, v_group_size=[128] * 36, residual_length=E85.R, sink=E85.SINK,
                               k_quant_scheme='channel', v_quant_scheme='token', packing=False, enable_think=True, k_pruning_dim=[0] * 36, v_pruning_dim=[0] * 36)
    return types.SimpleNamespace(config=types.SimpleNamespace(kivi_config=kc, quant_kv_output=None), model=types.SimpleNamespace(layers=[None] * 36))
res = {}
for name, M in (('engine93x', X), ('engine93', E93)):
    m = mock(); before = dict(vars(m.config.kivi_config)); M.Engine(m, mode='fp'); after = dict(vars(m.config.kivi_config))
    ch = {k: (before[k], after[k]) for k in before if before[k] != after[k]}
    try: E85.Engine(m, fp=False); ok = True
    except AssertionError: ok = False
    res[name] = dict(config_changed_by_fp_engine={k: str(v) for k, v in ch.items()}, engine85_constructs_after=ok); print(name, res[name])
res['pass'] = res['engine93x']['engine85_constructs_after'] and not res['engine93x']['config_changed_by_fp_engine'] and not res['engine93']['engine85_constructs_after']
json.dump(res, open(a.out, 'w'), indent=1); print('pass', res['pass'])
