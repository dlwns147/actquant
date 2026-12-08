"""GPU check of utils/route_metric.py inside LlamaEvaluator (PROJECT.md 11-09): the search value S for 3 configs of the routing
plan must reproduce the far_read.py routing rows (ln S == ln sum_h F_h Ah_h of the stored row, |difference| <= 1e-3), and the
divergence of the same pass must match the stored J. Usage: python tests/route_smoke.py <plan> <awq_table> <model_path> <model_name> <config>"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(plan_p, awq_table, model_path, model_name, config_p):
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True'); os.environ['KV_STRIDE_KEEP'] = '1'
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import glob
    plan = json.load(open(plan_p)); P = plan['protocol']; fis = f"{os.path.dirname(plan['out'])}/{model_name}_fisher/fisher.json"
    rows = {}
    for f in glob.glob(f"{plan['out']}/shard*.jsonl"):
        for x in map(json.loads, open(f)):
            rows[x['id']] = x
    F = np.array(json.load(open(fis))['F'])
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(config_p))[model_name]; acc = Accelerator()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=f'{model_path}/{model_name}',
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=awq_table, doc_ids=P['doc_ids'], route_fisher=fis)
    ok = True
    for c in plan['configs'][:3]:
        m, _ = ev.eval(acc, c['arch'], 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        S = list(m.values())[0]; Jn = list(ev.route.last_J.values())[0]; r = rows[c['id']]
        Aw = float(np.log((F * np.array(r['Ah'])).sum())); d = abs(np.log(S) - Aw)
        print(f"[route_smoke] {c['id']}: ln S {np.log(S):+.5f} stored {Aw:+.5f} |d| {d:.1e}; J {Jn:.5f} stored {np.mean(r['J']):.5f}", flush=True)
        ok &= d <= 1e-3 and abs(Jn - np.mean(r['J'])) <= 1e-3 * max(1.0, np.mean(r['J']))
    print('[route_smoke] ' + ('PASS' if ok else 'FAIL'), flush=True)
    assert ok


if __name__ == '__main__':
    main(*sys.argv[1:6])
