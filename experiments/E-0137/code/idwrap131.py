"""Run-time input identity wrapper around the UNMODIFIED run131.py (launch_4 issue 2). usage: python [-u] idwrap131.py [-u] <path/run131.py> <run131 args...>
Runs run131.py through runpy (same argv, same namespace semantics) with ONE addition: when run131 writes a result row (json.dumps of the dict with exp == 'E-0125' and gen_ids), the row gets
  input_ids_sha256 = sha256(json.dumps(list of token ids)) of the prompt token ids the worker SUBMITTED to the engine (the job tuple byid[rk][3] that was passed in TokensPrompt(prompt_token_ids=...) to eng.add_request),
  input_ids_echo_sha256 = the same hash of the ids the engine returned in RequestOutput.prompt_token_ids (they must be equal, else the run aborts), input_ids_n, request_id,
  ckpt_weights_digest / ckpt_digest = content hashes of the checkpoint folder (ckpt_ident.py), computed once at start (cached by path+size+mtime_ns).
The row must also match its job (id, k, n_in, prompt_len). A sidecar <out>/<tag>_ident.json holds the full checkpoint identity at start and at the end (unchanged_after_run). No vLLM / run131 code is edited or imported here."""
import sys, os, json, hashlib, atexit, argparse, time
args = sys.argv[1:]
while args and args[0] == '-u': args.pop(0)
script = args[0]; sys.argv = list(args)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt_ident
p = argparse.ArgumentParser(add_help=False, allow_abbrev=False); p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--out', default=''); p.add_argument('--tag', default='')
ns, _ = p.parse_known_args(args[1:])
ID = ckpt_ident.ckpt(ns.model); t0 = int(time.time())
side = f'{ns.out}/{ns.tag}_ident.json'; os.makedirs(ns.out, exist_ok=True)
json.dump(dict(tag=ns.tag, start=t0, wrapper_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), run131=script, run131_sha256=hashlib.sha256(open(script, 'rb').read()).hexdigest(), checkpoint=ID, argv=args[1:]), open(side, 'w'), indent=1)
def _end():
    try:
        d = json.load(open(side)); d['checkpoint_unchanged_after_run'] = ckpt_ident.ckpt(ns.model) == ID; d['end'] = int(time.time()); json.dump(d, open(side, 'w'), indent=1)
    except Exception as e: print('[idwrap131] end check failed', repr(e), flush=True)
atexit.register(_end)
_dumps = json.dumps
H = lambda ids: hashlib.sha256(_dumps([int(t) for t in ids]).encode()).hexdigest()
N = [0]
def dumps(obj, *a, **k):
    if isinstance(obj, dict) and obj.get('exp') == 'E-0125' and 'gen_ids' in obj:
        g = sys._getframe(1).f_globals; o, rk, byid = g['o'], g['rk'], g['byid']; j = byid[rk]; ids = j[3]; echo = o.prompt_token_ids
        assert echo is not None, 'engine returned no prompt_token_ids'
        s1, s2 = H(ids), H(echo)
        assert s1 == s2, f'submitted ids != engine echo for {rk}'
        assert j[2]['id'] == obj['id'] and j[4] == obj['k'] and len(ids) == obj['n_in'] == obj['prompt_len'], f'row / job mismatch {rk}'
        obj.update(input_ids_sha256=s1, input_ids_echo_sha256=s2, input_ids_n=len(ids), request_id=o.request_id, ckpt_weights_digest=ID['weights_digest'], ckpt_digest=ID['ckpt_digest']); N[0] += 1
    return _dumps(obj, *a, **k)
json.dumps = dumps
import runpy
runpy.run_path(script, run_name='__main__')
