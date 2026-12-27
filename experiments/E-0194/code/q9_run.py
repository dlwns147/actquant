"""q9_run.py TARGET.py [args]: run an engine driver of the 4B chain on Qwen3.5-9B. No file of the chain is edited and no text of it replaced; the only model-specific inputs are env (M4B, W4Q, E168_PLAN, E190_TAB, E191_CMP) and lib97.load.
lib97.load loads M4B = the BF16 checkpoint of part A (dequantised W4) and reads packed W4 from W4Q. Its set_weights('awqgptq4') wants the 4B's w4.safetensors: stubbed (the loaded weights already are those values).
Its own check (packed -> dense == loaded weight, bitwise, per linear) is then asserted here: every linear of export_meta.json, 0 values different."""
import builtins, json, os, runpy, sys
assert '9b' in os.environ['M4B'].lower(), ('q9_run: not the 9B', os.environ['M4B'])
NLIN = json.load(open(os.path.join(os.path.dirname(os.environ['W4Q']), 'export_meta.json')))['n_linears']
_imp = builtins.__import__


def _patch(L):
    load0 = L.load

    def load(fp=False):
        assert not fp
        L.R.set_weights = lambda *a, **k: None
        model, tok, rt, wck = load0()
        assert wck['n'] == NLIN and wck['linears_differ'] == 0 and wck['values_differ'] == 0, ('packed W4 != BF16 checkpoint', wck, NLIN)
        cfg = getattr(model.config, 'text_config', model.config)
        print(f'[q9] model {os.environ["M4B"]}: hidden {cfg.hidden_size}, {cfg.num_hidden_layers} layers; packed W4 == loaded weights bit for bit in {wck["n"]} linears: PASS', flush=True)
        assert cfg.hidden_size == 4096
        return model, tok, rt, wck
    L.load = load; L._q9 = True


def _import(name, *a, **k):
    m = _imp(name, *a, **k)
    L = sys.modules.get('lib97')
    if L is not None and hasattr(L, 'load') and not getattr(L, '_q9', False): _patch(L)
    return m


builtins.__import__ = _import
t = os.path.abspath(sys.argv[1]); sys.argv = [t] + sys.argv[2:]; sys.path.insert(0, os.path.dirname(t))
runpy.run_path(t, run_name='__main__')
