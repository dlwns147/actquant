"""E-0186 offline load check (CPU, HF_HUB_OFFLINE=1, no trust_remote_code): each model loads with the native tf5 class, the hook finds the
recurrent mixers, and on a short real prompt the hook-off path == native bitwise for 3 decode steps; prints geometry."""
import sys, os, copy, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h186 as HK, run186 as RU
RU.DEV = 'cpu'
for key in sys.argv[1:]:
    m, tok = RU.load(key, dev='cpu')
    hk = HK.install(m, 'cpu', 4)
    print(key, type(m).__name__, 'arch', hk.arch, 'n_rec_layers', hk.NL, 'H', hk.H, 'Kr', hk.Kr, 'Vd', hk.Vd, 'G', hk.G, 'Hk', hk.Hk, 'r', hk.r, 'params_B', round(sum(p.numel() for p in m.parameters()) / 1e9, 3),
          'weights_GB', round(sum(p.numel() * p.element_size() for p in m.parameters()) / 1e9, 2), 'cfg', m.config.model_type, flush=True)
    ids = tok(RU.prompt_text(key, tok, 'What is 17 * 23? Think step by step.'), return_tensors='pt', add_special_tokens=(key == 'granite'))['input_ids']
    with torch.inference_mode():
        hk.mode = 'off'; lg, cache = RU.fwd(m, ids, None)
        nxt = int(lg.argmax())
        P = {}
        for mode in ('native', 'off'):
            c = copy.deepcopy(cache); hk.mode = mode; L = []; t = nxt
            for i in range(3): hk.n = i; l, _ = RU.fwd(m, t, c); L.append(l); t = int(l.argmax())
            P[mode] = torch.cat(L)
        print(key, 'parity bitwise', torch.equal(P['native'], P['off']), 'calls', hk.calls, 'text', repr(tok.decode([nxt])), 'eos', RU.eos_ids(m, tok),
              'state dtype', HK.rec_states(cache, hk)[0].dtype, tuple(HK.rec_states(cache, hk)[0].shape), flush=True)
    del m
