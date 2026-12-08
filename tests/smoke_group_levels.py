"""Smoke test for LlamaSearchSpace(group_levels=...) (PROJECT.md (83)): (1) group_levels=False reproduces the committed sampler
draw for draw (same seed -> identical archs); (2) group_levels=True decouples K from V and kdim from vdim within a cost level while
the eff_kvbits spread is kept. python tests/smoke_group_levels.py (CPU node, from the search repo)"""
import sys, json, subprocess, importlib.util, types, numpy as np
sys.path.insert(0, '.')
from search_space.llama import LlamaSearchSpace
from utils.func import get_net_info
src = open('tests/_llama_head.py').read()   # = git show HEAD:./search_space/llama.py (written on the login node)
old = types.ModuleType('llama_head'); old.__file__ = 'search_space/llama.py'; exec(compile(src, 'llama_head', 'exec'), old.__dict__)
cfg = json.load(open('config/llama.json'))['Llama-3.1-8B-Instruct']; nb = cfg['n_block']
pm = {'w': [f'{b}.{l}' for b in range(nb) for l in cfg['linear']], 'k': [], 'v': []}
kw = dict(bits={'w': [4], 'k': [2, 3, 4], 'v': [2, 3, 4]}, group_size={'w': 128, 'k': [[128, 64, 32], [128, 64, 32], [128]], 'v': [[128, 64, 32], [128, 64, 32], [128]]},
          pass_module=pm, config=cfg, comp_obj=['eff_kvbits'], comp_obj_min=[0.0], comp_obj_max=[16.0], n_token=8192,
          k_pruning_dim=[0, 16, 32, 48, 64], v_pruning_dim=[0, 16, 32, 48, 64])
import copy   # the constructor rewrites group_size in place -> one copy per space
S_old, S_new, S_grp = old.LlamaSearchSpace(**copy.deepcopy(kw)), LlamaSearchSpace(**copy.deepcopy(kw)), LlamaSearchSpace(**copy.deepcopy(kw), group_levels=True)
print('k_option', S_new.k_option)
np.random.seed(0); a = S_old.sample(200); np.random.seed(0); b = S_new.sample(200)
print('(1) default identical to HEAD:', a == b)
np.random.seed(0); g = S_grp.sample(300)
KO = S_new.k_option; f = lambda x: [np.mean([KO.index(tuple(y)) for y in x['q']['k']]), np.mean([KO.index(tuple(y)) for y in x['q']['v']]), np.mean(x['p']['k']), np.mean(x['p']['v'])]
for nm, X in (('default', b), ('group', g)):
    Z = np.array([f(x) for x in X]); c = np.array([get_net_info(x, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=8192)['eff_kvbits'] for x in X])
    print(f'(2) {nm}: corr(K idx, V idx) {np.corrcoef(Z[:, 0], Z[:, 1])[0, 1]:.2f}, corr(pruned K, pruned V) {np.corrcoef(Z[:, 2], Z[:, 3])[0, 1]:.2f}, '
          f'eff_kvbits range [{c.min():.2f}, {c.max():.2f}] quartiles {np.percentile(c, [25, 50, 75]).round(2)}, K idx - V idx 90th pct {np.percentile(Z[:, 0] - Z[:, 1], 90):.2f}')
