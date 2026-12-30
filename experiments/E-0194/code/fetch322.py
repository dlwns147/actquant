"""fetch322.py REPO.. (stdlib, CPU Slurm job): small hybrids of other recurrent families (user 12-31 02:27) -> /data-store1/.../huggingface/REPO; safetensors, json, jinja, tokenizer files only (no code, no .bin); sizes and sha256 of LFS files checked; revision, sizes -> REPO/fetch322.json"""
import hashlib, json, os, sys, urllib.request
H = '/data-store1/leesangjun/SSD/huggingface'
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'fetch'}), timeout=120)
bad = 0
for repo in sys.argv[1:]:
    try:
        rev = json.load(get(f'https://huggingface.co/api/models/{repo}'))['sha']; tree = json.load(get(f'https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true')); rec = {}
        for t in tree:
            p = t['path']
            if t['type'] != 'file' or not p.endswith(('.safetensors', '.json', '.jinja', '.model', '.txt', 'README.md')): continue
            if '/' in p: continue
            fn = f'{H}/{repo}/{p}'; os.makedirs(os.path.dirname(fn), exist_ok=True); want = (t.get('lfs') or {}).get('oid')
            if not os.path.exists(fn):
                h = hashlib.sha256()
                with get(f'https://huggingface.co/{repo}/resolve/{rev}/{p}') as r, open(fn + '.part', 'wb') as f:
                    while b := r.read(1 << 22): f.write(b); h.update(b)
                assert os.path.getsize(fn + '.part') == t['size'], (p, 'size'); assert not want or h.hexdigest() == want, (p, 'sha256')
                os.replace(fn + '.part', fn)
            rec[p] = t['size']
        json.dump(dict(repo=repo, revision=rev, files=rec), open(f'{H}/{repo}/fetch322.json', 'w'), indent=1); print('ok', repo, rev[:10], f'{sum(rec.values())/1e9:.2f} GB', flush=True)
    except Exception as e: bad = 1; print('FAIL', repo, repr(e), flush=True)
sys.exit(bad)
