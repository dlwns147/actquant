"""Checkpoint identity by CONTENT (launch_4 issue 2): sha256 of the bytes of every weight shard (*.safetensors) and of every other regular file of the checkpoint folder.
Cached by (realpath, size, mtime_ns) in $E137_CKPT_CACHE (default /SSD/actquant_rloop/E-0137/ckpt_cache.json; flock-protected, atomic rename): a shard whose size or mtime_ns changed is re-hashed.
ckpt(model) -> dict(path, realpath, files={name: {bytes, mtime_ns, sha256}}, weights_digest = sha256 of the sorted 'name:sha256' lines of the shards, ckpt_digest = same over all files, config_json, safetensors_index, tokenizer_json, chat_template)."""
import os, json, hashlib, fcntl
CACHE = os.environ.get('E137_CKPT_CACHE', '/SSD/actquant_rloop/E-0137/ckpt_cache.json')
def fsha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        while True:
            b = fh.read(1 << 24)
            if not b: break
            h.update(b)
    return h.hexdigest()
def ckpt(model):
    R = os.path.realpath(model); names = sorted(f for f in os.listdir(R) if os.path.isfile(f'{R}/{f}')); os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE + '.lock', 'a') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try: c = json.load(open(CACHE))
        except (OSError, ValueError): c = {}
        files = {}; dirty = False
        for f in names:
            st = os.stat(f'{R}/{f}'); k = f'{R}/{f}|{st.st_size}|{st.st_mtime_ns}'
            if k not in c: c[k] = fsha(f'{R}/{f}'); dirty = True
            files[f] = dict(bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=c[k])
        if dirty:
            json.dump(c, open(CACHE + '.tmp', 'w')); os.replace(CACHE + '.tmp', CACHE)
    dg = lambda sel: hashlib.sha256('\n'.join(f'{f}:{files[f]["sha256"]}' for f in sorted(files) if sel(f)).encode()).hexdigest()
    return dict(path=model, realpath=R, files=files, weights_digest=dg(lambda f: f.endswith('.safetensors')), ckpt_digest=dg(lambda f: True), n_shards=sum(f.endswith('.safetensors') for f in files),
                config_json=files['config.json']['sha256'], safetensors_index=files['model.safetensors.index.json']['sha256'], tokenizer_json=files['tokenizer.json']['sha256'], chat_template=files.get('chat_template.jinja', {}).get('sha256'))
if __name__ == '__main__':
    import sys; r = ckpt(sys.argv[1]); print(json.dumps({k: v for k, v in r.items() if k != 'files'}, indent=1))
