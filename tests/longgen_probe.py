"""Long-generation headroom / KV-sensitivity probe (2026-11-04; PROJECT.md section 6, rule registered there before any value).
Work-queue form, so one Slurm array serves many (model, config, set, shard) tasks:
    sbatch --array=0-7%8 ... sbatch/actquant/awq_table.sh script "tests/longgen_probe.py queue <manifest.jsonl>" <model>
Each array job claims the next unclaimed manifest line (O_EXCL lock file), reloads the model only when the model / config
changes, and runs until the manifest is exhausted. A line: {"model": <path>, "cfg": "fp16|kv4|kv2|kv2p32", "set": <name>,
"start": i, "n": n, "k": k, "max_new": T}.
cfg: fp16 = no quantization; kvB = uniform KIVI K / V B bits, group 128, residual 128, sink 8, Hadamard KV rotation (the deployed
KV primitives); kv2p32 = 2-bit + ThinK 32 channels on K and V. Weights stay BF16 -- this isolates the decode-time KV regime.
Output: save/longgen_probe/<model>/<cfg>/<set>_s<start>_n<n>.jsonl via utils.longgen.pred_longgen."""
import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.system('pip install -q --no-deps /NAS/SJ/wheels/mathverify/math_verify-0.9.0-py3-none-any.whl '
          '/NAS/SJ/wheels/mathverify/latex2sympy2_extended-1.11.0-py3-none-any.whl /NAS/SJ/wheels/mathverify/antlr4_python3_runtime-4.13.2-py3-none-any.whl')
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.longgen import pred_longgen

assert sys.argv[1] == 'queue'
MAN = sys.argv[2]; LOCK = os.path.join(os.path.dirname(MAN), 'locks_' + os.path.basename(MAN).split('.')[0]); os.makedirs(LOCK, exist_ok=True)
tasks = [json.loads(l) for l in open(MAN) if l.strip()]
cur, m, tok, rot = None, None, None, False


def load(model, cfg):
    global m, tok, rot
    del m; torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(model)
    m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='flash_attention_2').eval()
    if cfg != 'fp16':
        from model.replace import replace_kv_cache
        n = m.config.num_hidden_layers; bits = int(cfg[2]); pr = 32 if cfg.endswith('p32') else 0
        replace_kv_cache(m, tok, method=['kivi', 'think'], n_block=n, residual_length=128, sink=8)
        kc = m.config.kivi_config
        kc.k_bits, kc.v_bits, kc.k_group_size, kc.v_group_size = [bits] * n, [bits] * n, [128] * n, [128] * n
        kc.k_pruning_dim, kc.v_pruning_dim, kc.enable_think = [pr] * n, [pr] * n, pr > 0
        if not rot:
            import model.kv_rotation as kvr
            kvr.enable_kv_rotation(); rot = True


for j, t in enumerate(tasks):
    try:
        os.close(os.open(os.path.join(LOCK, f'{j:04d}'), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        continue
    if (t['model'], t['cfg']) != cur:
        if cur is not None and cur[1] != 'fp16' and t['cfg'] == 'fp16':
            m = None                                                      # a KIVI-converted model cannot go back to FP16
        load(t['model'], t['cfg']); cur = (t['model'], t['cfg'])
    out = f"save/longgen_probe/{os.path.basename(t['model'])}/{t['cfg']}"
    s = pred_longgen(m, tok, out, sets=[t['set']], max_new_tokens=t['max_new'], n_per_set=t['n'], k=t['k'], seed=0, start=t['start'])
    print('PROBE', j, os.path.basename(t['model']), t['cfg'], t['set'], t['start'], t['n'], s, flush=True)
