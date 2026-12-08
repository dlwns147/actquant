"""Label-free long-range dependency of each search document (2026-10-12; user: "why should we use random docs? ... check
related works"). FP16 model only, no quantized config, no benchmark label. Related work it ports to our objective:
  ProLong (Chen et al., ACL 2024): dependency strength of a document = delta perplexity of a segment with vs without
      the long context;
  LongPPL (Fang et al., ICLR 2025): key tokens = tokens whose log-prob gains from the long context (long-short difference);
  Na et al. (IJCAI 2021): NAS proxy data chosen by entropy (mostly low-entropy plus some high-entropy examples) keeps the
      search outcome better than random.
For every document of the item bank -- same loader, chat layout, length and answer window as the stage-2 objective --
and every window token:
  lsd_<c>   log p(token | whole document) - log p(token | the last c tokens before it), c in 512 / 2048
  ent       teacher entropy (nats); mt  teacher top1 - top2 log-prob margin
-> <out>.json : {doc index: {lsd512: [...], lsd2048: [...], ent: [...], mt: [...]}} (window order)
    python tests/doc_dependency.py --model_path /SSD/huggingface/meta-llama --model_name Llama-3.1-8B-Instruct \
        --stats save/awq_table/bo3/<model>_seed/iter_0.stats --n_sample 128 --out save/awq_table/irt/<model>_docdep.json
"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data import get_loader  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True); p.add_argument('--model_name', required=True)
    p.add_argument('--stats', required=True, help='any archive measured with the objective: its protocol fixes the documents')
    p.add_argument('--n_sample', type=int, default=128); p.add_argument('--seqlen', type=int, default=0)
    p.add_argument('--dataset', default='', help='override the protocol corpus (other document types for the pool)')
    p.add_argument('--ctx', type=int, nargs='+', default=[512, 2048]); p.add_argument('--out', required=True)
    a = p.parse_args()
    proto = json.load(open(a.stats))['protocol']; W = int(proto['last_tokens']); L = a.seqlen or int(proto['seqlen'])
    from transformers import AutoModelForCausalLM
    mid = f'{a.model_path}/{a.model_name}'
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa').eval()
    loader = get_loader(a.dataset or proto['dataset'], model=mid, n_sample=a.n_sample, train=True, seed=0, seqlen=L,
                        min_seqlen=int(proto['min_seqlen']), answer_tokens=W)
    out = {}

    @torch.no_grad()
    def window_logp(ids):
        h = model.model(input_ids=ids).last_hidden_state[:, -W - 1:-1]
        lp = model.lm_head(h).float().log_softmax(-1)[0]                 # [W, vocab]
        return lp
    for d, (inputs, _, _) in enumerate(loader):
        ids = inputs[:1].to(0); tgt = ids[0, -W:]
        lp = window_logp(ids); full = lp.gather(-1, tgt[:, None]).squeeze(-1)
        top2 = lp.topk(2, -1).values
        rec = dict(ent=(-(lp.exp() * lp).sum(-1)).tolist(), mt=(top2[:, 0] - top2[:, 1]).tolist())
        for c in a.ctx:
            sp = window_logp(ids[:, -(W + c):]); short = sp.gather(-1, tgt[:, None]).squeeze(-1)
            rec[f'lsd{c}'] = (full - short).tolist()
        out[d] = {k: [round(v, 4) for v in vs] for k, vs in rec.items()}
        if d % 16 == 0:
            print(f'[docdep] doc {d}: mean lsd ' + ' '.join(f'{c}={sum(out[d][f"lsd{c}"]) / W:.3f}' for c in a.ctx), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(protocol=proto, window=W, seqlen=L, docs=out), open(a.out, 'w'))
    print(f'[docdep] {len(out)} documents -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
