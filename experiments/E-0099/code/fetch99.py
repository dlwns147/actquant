"""E-0099 exec_1: fetch each dataset once (stdlib only) into <D>/<name>_data/; record source, revision, sha256 -> results/probes/data_sources.json.
  python3 fetch99.py [--list]"""
import hashlib, json, os, subprocess, sys, tarfile, urllib.request
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0099/data'; X = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'fetch'}), timeout=120)
def js(u): return json.load(get(u))
HF = {'longbench_v2': ('THUDM/LongBench-v2', lambda p: p == 'data.json'),
      'livecodebench': ('livecodebench/code_generation_lite', lambda p: p == 'test6.jsonl'),
      'zebralogic': ('allenai/ZebraLogicBench', lambda p: p.startswith('grid_mode/') and p.endswith('.parquet')),
      'zebralogic_wildeval': ('WildEval/ZebraLogic', lambda p: p.startswith('grid_mode/') and p.endswith('.parquet')),
      'math': ('EleutherAI/hendrycks_math', lambda p: '/test-' in p),
      'math500': ('HuggingFaceH4/MATH-500', lambda p: p == 'test.jsonl')}
listing = '--list' in sys.argv; rec = {}
def save(name, rel, url, rev, src):
    fn = f'{D}/{name}_data/{rel}'; os.makedirs(os.path.dirname(fn), exist_ok=True)
    if not os.path.exists(fn):
        with get(url) as r, open(fn + '.part', 'wb') as f:
            while b := r.read(1 << 20): f.write(b)
        os.replace(fn + '.part', fn)
    h = hashlib.sha256()
    with open(fn, 'rb') as f:
        while b := f.read(1 << 20): h.update(b)
    rec.setdefault(name, dict(source=src, revision=rev, files={}))['files'][rel] = dict(sha256=h.hexdigest(), bytes=os.path.getsize(fn))
for name, (repo, want) in HF.items():
    try:
        rev = js(f'https://huggingface.co/api/datasets/{repo}')['sha']
        tree = js(f'https://huggingface.co/api/datasets/{repo}/tree/{rev}?recursive=true')
        fs = [t['path'] for t in tree if t['type'] == 'file']
        if listing: print(name, repo, rev, [(t['path'], t.get('size')) for t in tree if t['type'] == 'file'][:40]); continue
        for p in filter(want, fs): save(name, p, f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{p}', rev, 'hf:' + repo)
        print('ok', name, rec.get(name, {}).get('files', {}).keys(), flush=True)
    except Exception as e: print('FAIL', name, repr(e), flush=True)
if not listing:
    rev = js('https://api.github.com/repos/princeton-pli/LongProc/commits/main')['sha']
    save('longproc', 'repo.tar.gz', f'https://codeload.github.com/princeton-pli/LongProc/tar.gz/{rev}', rev, 'github:princeton-pli/LongProc')
    out = f'{D}/longproc_data/repo'
    if not os.path.exists(out):
        with tarfile.open(f'{D}/longproc_data/repo.tar.gz') as t: t.extractall(out + '.tmp', filter='data')
        os.rename(out + '.tmp/' + os.listdir(out + '.tmp')[0], out); os.rmdir(out + '.tmp')
    json.dump(rec, open(f'{X}/results/probes/data_sources.json', 'w'), indent=1); print('ok longproc', rev)
