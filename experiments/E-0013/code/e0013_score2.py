"""E-0013 v2 (rloop iter 38, S7): e0013_score.py + --w_method awq (the archive's correlation.py path: fresh load + run_awq per arch) and --seed.
E-0013 (rloop iter 26, S7): score configurations on the frozen fresh six-task panel (GPU, A100-80GB).
For each configuration (--cfgs: a json list of {"name", "arch"} or "knap:7" / "knap:13" = the archived knapsack finals rows) and each
panel item (panel_items.jsonl from e0013_prep.py, first --m ranks per task): greedy generation exactly as utils/helmet.pred_helmet
(same prompt build/_tokenize, stop tokens, max_new_tokens, HELMET post_process/metric), plus the raw logits of the FIRST generated
token (top-20 ids/values) and the configuration's memory bytes (e0013_frame.memory = utils/func.compute_memory).
--replay N: instead of the panel, rebuild the archived HELMET-200 items (seed 42, rows_per_task 200, as pred_helmet did) for the first
items of the six tasks (N in total) and compare prompt hash, generated-token count and output text with the stored knapsack run.
    python3 -u tests/rloop/e0013_score.py --cfgs knap:7 --panel <panel_items.jsonl> --m 1 --out <dir>"""
import argparse, csv, hashlib, json, os, random, sys, time
from types import SimpleNamespace
t_start = time.time()
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument('--cfgs', required=True); ap.add_argument('--panel', default='')
ap.add_argument('--m', type=int, default=0); ap.add_argument('--out', required=True); ap.add_argument('--replay', type=int, default=0); ap.add_argument('--logits_off_cfgs', default='')
ap.add_argument('--w_method', default='awq_table', choices=['awq', 'awq_table']); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--tasks', nargs='+', default=['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150'])
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
import utils.helmet as UH
import datasets
from transformers import AutoTokenizer
import e0013_frame as F
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; L = 16384
KN = f'save/awq_table/2611101700_{m}_{T_}_finals'
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
from utils.func import set_seed; set_seed(a.seed)   # correlation.py main: set_seed(args.seed=0) before any build
_EVK = dict(seqlen=4096, min_seqlen=8192, datasets=['chat:gov_report']) if a.w_method == 'awq_table' else dict(seqlen=2048, min_seqlen=0, datasets=[])  # 'awq' = correlation.py bench_evaluator
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': [a.w_method], 'kv': ['kivi', 'think']}, n_sample=128, **_EVK,
                    dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd' if a.w_method == 'awq_table' else 'cross_entropy', last_tokens=512 if a.w_method == 'awq_table' else None, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
tok = AutoTokenizer.from_pretrained(f'{pth}/{m}', use_fast=True)
fcfg = F.load_cfg()

def knap_arch(i):
    return json.loads(next(r for r in csv.DictReader(open(KN + '/archs.csv')) if r['idx'] == str(i))['arch_json'])
if a.cfgs.startswith('knap:'):
    CFGS = [dict(name=f'knap{i}' + ('' if j == 0 else f'_rep{j}'), arch=knap_arch(int(i))) for j, i in enumerate(a.cfgs[5:].split(','))]
else:
    CFGS = json.load(open(a.cfgs))

hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[L]
def load(task, S):
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', '')
    args = SimpleNamespace(max_test_samples=S, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
    df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    return data, name, int(c['generation_max_length']), stop_nl, metric

# ---- items: (task, cluster, item_dict) ----
ITEMS = []; DATA = {}
if a.replay:
    per = [a.replay // len(a.tasks) + (1 if j < a.replay % len(a.tasks) else 0) for j in range(len(a.tasks))]
    REF = {}
    for task, k in zip(a.tasks, per):
        data, name, gen, stop_nl, metric = load(task, 200); DATA[task] = (data, name, gen, stop_nl, metric)
        items = data['data']
        if len(items) > 200:
            b = len(items) // 200; sel = [j * b + j % b for j in range(200)]; items = items.select(sel) if hasattr(items, 'select') else [items[j] for j in sel]
        ref = {json.loads(x)['i']: json.loads(x) for x in open(f'{KN}/m_helmet200_a100/helmet_{CFGS[0]["name"][4:].split("_")[0]}_len16384/{task}.jsonl')}
        for i in range(k): ITEMS.append((task, f'replay:{i}', dict(items[i]))); REF[(task, f'replay:{i}')] = ref[i]
else:
    for x in open(a.panel):
        r = json.loads(x)
        if r['task'] in a.tasks and r['rank'] < a.m: ITEMS.append((r['task'], r['cluster'], r['item']))
    for task in a.tasks: DATA[task] = load(task, 1)                    # templates + post_process only (item-independent)
print(f'[e0013] {len(ITEMS)} items, {len(CFGS)} configurations; setup {time.time() - t_start:.0f}s', flush=True)

nl = list({tok.convert_tokens_to_ids(t) for t in ('\n', 'Ċ', 'ĊĊ', '<0x0A>')} - {None, tok.unk_token_id})
TIMES = []
for cf in CFGS:
    t0 = time.time(); mod = ev.sample(cf['arch']); t_load = time.time() - t0
    eos = mod.generation_config.eos_token_id; eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    mem = F.memory(fcfg, cf['arch']); rows = []; t1 = time.time()
    for task, cl, item in ITEMS:
        data, name, gen, stop_nl, metric = DATA[task]
        enc = UH._tokenize(dict(item), data, tok, L, gen).to(mod.device)
        with torch.no_grad():
            out = mod.generate(**enc, max_new_tokens=gen, do_sample=False, num_beams=1, temperature=1.0, eos_token_id=eos + (nl if stop_nl else []),
                               pad_token_id=tok.pad_token_id or eos[0], return_dict_in_generate=True, output_logits=cf['name'] not in a.logits_off_cfgs.split(','))
        n_in = enc.input_ids.size(1); seq = out.sequences[0, n_in:]
        text = tok.decode(seq, skip_special_tokens=True)
        o = {'output': data['system_template'].format(**item) + text, 'input_len': n_in, 'output_len': int(seq.numel())}
        mets, others = data['post_process'](o, item)
        z = out.logits[0][0].float() if out.logits is not None else torch.zeros(20, device=seq.device); tv, ti = torch.topk(z, 20)
        r = dict(cfg=cf['name'], task=task, cluster=cl, score=float(mets[metric]), metric=metric, metrics={k: float(v) for k, v in mets.items()},
                 parsed_output=others.get('parsed_output'), output=text, gen_ids=seq.tolist(), generated_tokens=int(seq.numel()), max_new_tokens=gen,
                 hit_max=bool(seq.numel() >= gen), context_tokens=n_in, answer=item.get('answer', item.get('answers')),
                 top20_ids=ti.tolist(), top20_logits=tv.tolist(), input_sha256=hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest(),
                 memory_bytes=mem)
        if a.replay:
            ref = REF[(task, cl)]
            r['replay'] = dict(hash_match=ref['input_sha256'] == r['input_sha256'], text_match=ref['output'] == text,
                               ntok_match=int(ref['generated_tokens']) == r['generated_tokens'], stored_output=ref['output'], stored_score=ref['score'])
        rows.append(r)
    t_items = time.time() - t1
    with open(os.path.join(a.out, f'{cf["name"]}.jsonl'), 'w') as f:
        for r in rows: f.write(json.dumps(r, default=str) + '\n')
    TIMES.append(dict(cfg=cf['name'], t_sample_s=t_load, t_items_s=t_items, n_items=len(rows), memory_bytes=mem))
    print(f'[e0013] {cf["name"]}: mean score {np.mean([r["score"] for r in rows]):.4f} over {len(rows)} items; sample {t_load:.0f}s, items {t_items:.0f}s', flush=True)
    if a.replay:
        ok = all(r['replay']['hash_match'] and r['replay']['text_match'] and r['replay']['ntok_match'] for r in rows)
        print(f'[e0013] REPLAY {"PASS" if ok else "FAIL"}: ' + json.dumps([(r['task'], r['cluster'], r['replay']['hash_match'], r['replay']['text_match'], r['replay']['ntok_match']) for r in rows]), flush=True)
    del mod; torch.cuda.empty_cache()
json.dump(dict(times=TIMES, t_setup_s=None, t_total_s=time.time() - t_start, slurm_job_id=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename,
               gpu=torch.cuda.get_device_name(0)), open(os.path.join(a.out, f'timing_{os.environ.get("SLURM_JOB_ID", "x")}.json'), 'w'), indent=1)
print('[e0013] done', flush=True)
