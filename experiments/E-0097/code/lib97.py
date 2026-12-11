"""E-0097 shared loader: Qwen3.5-4B, W4 awqclipstd packed (as run96 kv4 arm), items of E-0090, greedy decode helper."""
import json, os, gc, torch
import arms68 as R, mathscore as M, hyb93b as H
import engine93hq as Q
E90 = '/SSD/actquant_rloop/work/rloop/experiments/E-0090'


def load(fp=False):
    model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'
    ws = R.set_weights(model, 'bf16' if fp else 'awqgptq4')
    if not fp:
        sw = Q.W4Swap(model, os.environ['W4Q'], keep_fake=True); wck = sw.check(); sw.drop_fake(); del ws
    else: wck = None
    for q in model.parameters(): q.requires_grad_(False)
    gc.collect(); torch.cuda.empty_cache()
    rt = R.ArmRuntime(model, 'a0', None)
    return model, tok, rt, wck


def items(tok, n, start=0):
    its = json.load(open(f'{E90}/results/items/items.json'))[start:start + n]
    return its, [tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True),
                     add_special_tokens=False).input_ids for x in its]


def greedy_run(eng, rt, ids_list, B, cap):
    """greedy decode; returns per item dict(gen, mx = max logit per step (fp32 list), marg)."""
    its = [dict(ids=ids, cap=cap, key=i, stops=(M.IM_END,), mx=[], marg=[]) for i, ids in enumerate(ids_list)]
    out = {}
    def choose(lg, it, n):
        s = lg.float().reshape(-1); tv = torch.topk(s, 2).values
        it['mx'].append(float(tv[0])); it['marg'].append(float(tv[0] - tv[1])); return int(torch.argmax(s))
    def on_done(it): out[it['key']] = dict(gen=list(it['_gen']), mx=it['mx'], marg=it['marg'])
    Tmax = ((max(len(i) for i in ids_list) + cap + 16 + 511) // 512) * 512
    with torch.no_grad(), rt.context(): eng.run(its, B, Tmax, choose, on_done=on_done)
    return [out[i] for i in range(len(ids_list))]
