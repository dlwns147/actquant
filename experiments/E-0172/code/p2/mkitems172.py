"""E-0172 p1: control (empty-history) selector items from prompts512_172.json: prompt_ids (Qwen3.5 chat template, thinking ON), cap 16384, prefix_len 0 - the E-0169 mksel169 control item format.
Split: prompts of at most 128 tokens (whole-prompt path = chunk path) and the rest (128-token chunk path), as E-0169 p2. vllm-venv python."""
import json, hashlib
from transformers import AutoTokenizer
P = '/SSD/actquant_rloop/E-0172'; M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; CAP = 16384
tok = AutoTokenizer.from_pretrained(M); pr = json.load(open(f'{P}/p1cal/prompts512_172.json'))
ids_of = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
ctl = [dict(id=x['id'], idx=x['idx'], prompt_ids=ids_of(x), cap=CAP, prefix_len=0) for x in pr]
sh = [x for x in ctl if len(x['prompt_ids']) <= 128]; lo = [x for x in ctl if len(x['prompt_ids']) > 128]
json.dump(sh, open(f'{P}/items/sel_control_short.json', 'w')); json.dump(lo, open(f'{P}/items/sel_control_long.json', 'w'))
print('items', len(ctl), 'short', len(sh), 'long', len(lo), 'min/median/max len', min(len(x['prompt_ids']) for x in ctl), sorted(len(x['prompt_ids']) for x in ctl)[256], max(len(x['prompt_ids']) for x in ctl))
for n in ('short', 'long'): print(n, hashlib.sha256(open(f'{P}/items/sel_control_{n}.json', 'rb').read()).hexdigest())
