# 12-02 R17: rebuild the exact label maps used by tests/rename_probe.py (same HELMET item construction and maps_for), CPU only.
import os, sys, json, re, random, hashlib
from types import SimpleNamespace
sys.path.insert(0, '.')
import utils.helmet as UH, datasets
from transformers import AutoTokenizer
L = 16384; tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B', use_fast=True)
src = open('tests/rename_probe.py').read(); exec(src[src.index('LAB = re.compile'):src.index('STORED = {}')])
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[L]; OUT = {}
for task in ['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']:
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', ''); gen = int(c['generation_max_length'])
    args = SimpleNamespace(max_test_samples=200, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None; df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    items = data['data']
    if len(items) > 200:
        b = len(items) // 200; sel = [j * b + j % b for j in range(200)]; items = items.select(sel) if hasattr(items, 'select') else [items[j] for j in sel]
    for i, it in enumerate(items):
        enc = UH._tokenize(it, data, tok, L, gen); h = hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest()
        labs = [m_.group(2) for m_ in LAB.finditer(it['context'])] + [str(it['answer'])]
        OUT.setdefault(f'{task}|{h}', maps_for(labs, i))   # first occurrence, as the probe (it skips repeated hashes)
    print(task, 'done', flush=True)
json.dump(OUT, open('save/rename/maps.json', 'w')); print('wrote', len(OUT))
