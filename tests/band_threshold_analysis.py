"""band_threshold_analysis.py — how COMP_OBJ_THRESHOLD controls the post_search
memory-band occupancy (and why it is NOT what limits the run to 1 benchmarked arch).

Context
-------
The joint post_search (post_search.py::select_joint, the --second_expr path) picks
the final architecture(s) like this:
  1. recompute `memory` for every arch in the 2nd-stage iter_<it>.stats archive at
     the deployment `n_token` (get_net_info → compute_memory; residual_length=0,
     sink=attn_sink, exactly as select_joint calls it);
  2. keep archs inside the budget box [v-thr*v, v+thr*v]  (thr = COMP_OBJ_THRESHOLD,
     post_search.sh, default 0.01);
  3. sort the in-box archs by their ALREADY-MEASURED JSD and return the top `-n`.

So the number of *benchmarked* archs is `-n` (post_search.sh N), NOT the band size.
This script quantifies step 2: for each n_token group and each COMP_OBJ_VAL in the
post_search.sh sweep, how many archs land in the band at thr ∈ {0.001, 0.005, 0.01}.

Findings (Llama-3.1-8B-Instruct, eps0 archive 2607070153, 10500 archs)
----------------------------------------------------------------------
* The band is never the bottleneck: even the tightest cell (thr=0.001 at the
  top-of-range budget) holds ~9-17 archs; typical cells hold 40-970. The "only 1
  sample" symptom is `-n 1`, not the threshold.
* count scales ~linearly with thr (band width = 2*thr*budget; archs are dense,
  ~7.9k distinct memory levels over the archive).
* For fixed thr, count drops as n_token grows (16384→131072): larger KV weight
  spreads the projected memory over a wider range (2.06G→4.58G), lowering density.
* Each n_token group's HIGHEST budget is the sparsest (achievable-max edge is
  one-sided). thr=0.005 keeps every budget's pool >=41; thr=0.001 dips to ~9.

Guidance: if you raise `-n` to benchmark several in-band archs, thr=0.005 is the
balanced pool (min ~41). Keep thr small (0.001-0.005) if the selected arch must sit
close to the nominal budget — a wide band lets the measured-best drift to the
high-memory edge (lowest JSD) and overshoot the budget by up to +thr.

Run (no GPU/torch needed — memory is pure arithmetic; torch is stubbed if absent):
  python3 tests/band_threshold_analysis.py
  python3 tests/band_threshold_analysis.py --stats <other iter_N.stats> --thresholds 0.001 0.005 0.01
"""
import os, sys, json, types, argparse
import numpy as np

# tests/ runs standalone: stub torch (utils.func only needs the top-level import;
# compute_memory/get_net_info are torch-free) then import the canonical projector.
if 'torch' not in sys.modules:
    _t = types.ModuleType('torch'); _t.Tensor = object; sys.modules['torch'] = _t
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from utils.func import compute_memory   # noqa: E402

# Default sweep — mirrors sbatch/actquant/iter/post_search.sh (Llama-3.1-8B-Instruct):
# n_token -> the 12 COMP_OBJ_VAL budgets launched at that n_token.
DEFAULT_GROUPS = {
    16384:  [4969209856, 5069086720, 5168963584, 5268840448, 5405417472, 5505294336,
             5605171200, 5705048064, 5841625088, 5941501952, 6041378816, 6141255680],
    32768:  [5170536448, 5371076608, 5571616768, 5772156928, 5606744064, 5807284224,
             6007824384, 6208364544, 6042951680, 6243491840, 6444032000, 6644572160],
    65536:  [5573189632, 5975056384, 6376923136, 6778789888, 6009397248, 6411264000,
             6813130752, 7214997504, 6445604864, 6847471616, 7249338368, 7651205120],
    131072: [6378496000, 7183015936, 7987535872, 8792055808, 6814703616, 7619223552,
             8423743488, 9228263424, 7250911232, 8055431168, 8859951104, 9664471040],
}
DEFAULT_STATS = ('save/second_search/2607070153_Llama-3.1-8B-Instruct_joint_hqq_'
                 'kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0_dk0_st128_'
                 'pp512_sk8_s0/iter_200.stats')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stats', default=DEFAULT_STATS,
                   help='2nd-stage joint iter_<it>.stats (the --second_expr archive)')
    p.add_argument('--config', default='config/llama.json')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    p.add_argument('--attn_sink', type=int, default=8,
                   help='must match the search-time / post_search --attn_sink')
    p.add_argument('--w_group_size', type=int, default=128)
    p.add_argument('--k_group_size', type=int, default=128)
    p.add_argument('--v_group_size', type=int, default=128)
    p.add_argument('--thresholds', type=float, nargs='+', default=[0.001, 0.005, 0.01])
    p.add_argument('--include_candidates', action='store_true',
                   help="also count the stats' 'candidates' list (select_joint's "
                        "--second_include_candidates)")
    p.add_argument('--min_k', type=int, nargs='+', default=[5, 10, 20],
                   help='also report the min symmetric thr needed to reach each K')
    return p


def main(args):
    config = json.load(open(args.config))[args.model_name]
    group_size = {'w': args.w_group_size, 'k': args.k_group_size, 'v': args.v_group_size}
    sf = json.load(open(args.stats))
    archive = sf['archive'] + (sf.get('candidates', []) if args.include_candidates else [])
    archs = [e[0] for e in archive]
    print(f"stats: {args.stats}")
    print(f"archive: {len(archs)} archs  (attn_sink={args.attn_sink}, "
          f"group_size={group_size})\n")

    mem_cache = {}
    def mem_for(nt):
        if nt not in mem_cache:
            # select_joint calls get_net_info(..., n_token=nt, attn_sink=sink) →
            # compute_memory(..., residual_length=0, sink=attn_sink).
            mem_cache[nt] = np.array(
                [compute_memory(a, config, group_size, n_token=nt, sink=args.attn_sink)
                 for a in archs], float)
        return mem_cache[nt]

    T = args.thresholds
    summary = {}
    for nt, vals in DEFAULT_GROUPS.items():
        mem = mem_for(nt)
        print("=" * 100)
        print(f"n_token={nt}  | projected memory: min={mem.min()/1e9:.3f}G  "
              f"max={mem.max()/1e9:.3f}G  median={np.median(mem)/1e9:.3f}G  "
              f"range={ (mem.max()-mem.min())/1e9:.3f}G")
        print("  budget(GB)  " + "".join(f"  thr={t:<6}(±{t*100:g}%)" for t in T))
        counts = {t: [] for t in T}
        for v in vals:
            row = f"  {v/1e9:8.3f}   "
            for t in T:
                n = int(((mem >= v - t*v) & (mem <= v + t*v)).sum())
                counts[t].append(n)
                row += f"  {n:12d}"
            oob = "" if mem.min() <= v <= mem.max() else "  <OUT-OF-RANGE>"
            print(row + oob)
        summary[nt] = counts
        print()

    print("=" * 100)
    print("SUMMARY — in-box count over the 12 budgets per n_token (min / median / max):")
    print(f"  {'n_token':>8}" + "".join(f"    thr={t:<6}" for t in T))
    for nt in DEFAULT_GROUPS:
        row = f"  {nt:>8}"
        for t in T:
            c = np.array(summary[nt][t])
            row += f"    {c.min():>3}/{int(np.median(c)):>3}/{c.max():<4}"
        print(row)

    if args.min_k:
        print("\n" + "=" * 100)
        print(f"Min symmetric thr to reach >=K archs (step 5e-4, '>0.20'=not reached), "
              f"K={args.min_k}:")
        grid = np.arange(0.0005, 0.2001, 0.0005)
        for nt, vals in DEFAULT_GROUPS.items():
            mem = mem_for(nt)
            print(f"\n n_token={nt}")
            for v in vals:
                parts = []
                for K in args.min_k:
                    hit = next((t for t in grid
                                if int(((mem >= v - t*v) & (mem <= v + t*v)).sum()) >= K),
                               None)
                    parts.append(f"K>={K}: {('%.4f' % hit) if hit else '>0.20'}")
                print(f"   {v/1e9:8.3f}G   " + "   ".join(parts))


if __name__ == '__main__':
    main(build_parser().parse_args())
