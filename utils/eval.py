import time
import math
from functools import partial
from statistics import median
from tqdm import tqdm
import gc

import torch
import torch.nn as nn
from .data import *
from .loss import JSD, TopK, ForwardKL, MarginLoss
from .func import clean_up


def get_loss_mask(seq_shift_labels, key_tokens=None, last_tokens=None, ignore_index=-100, device=None):
    """
    Create a boolean mask for loss/logits based on labels, key_token, and last_tokens.
    Used in eval_loss and get_logits to keep only positions that participate in loss.

    Parameters:
        seq_shift_labels: [seq_len-1] tensor of labels (shifted, i.e. labels[:, 1:])
        key_tokens: Optional list of token indices to keep. If None, all valid positions are kept.
        last_tokens: Optional int. If set, keep only the last N positions.
        ignore_index: Label value to ignore (excluded from mask).
        device: Device for new tensors; defaults to seq_shift_labels.device.

    Returns:
        mask: [seq_len-1] bool tensor, True where loss is computed.
    """
    if device is None:
        device = seq_shift_labels.device
    mask = (seq_shift_labels != ignore_index)
    if key_tokens is not None:
        key_mask = torch.zeros_like(mask, dtype=torch.bool)
        key_mask[key_tokens] = True
        mask = mask & key_mask
    if last_tokens is not None:
        seq_len = seq_shift_labels.size(0)
        start_idx = max(0, seq_len - last_tokens)
        last_tokens_mask = torch.arange(seq_len, device=device) >= start_idx
        mask = mask & last_tokens_mask
    return mask


# Function to evaluate perplexity (ppl) on a specified model and tokenizer
@torch.no_grad()
def load_and_eval_ppl(model, model_name='', device=torch.device("cuda:0"), dataset='wikitext2', seqlen=2048, testloader=None, tokenizer=None):
    # Print status
    print(f"Evaluating on {dataset}")

    # Get the test loader
    if testloader is None:
        if tokenizer is None:
            tokenizer = get_tokenizer(model_name)

        testloader = get_loader(name=dataset, train=False, seed=0, seqlen=seqlen, tokenizer=tokenizer)
        print(f"Dataset Loaded.")

    # Evaluate ppl in no grad context to avoid updating the model
    with torch.no_grad():
        ppl_test = eval_ppl(model, testloader, seqlen=seqlen, device=device)
    return ppl_test 

# What enters the loss. 'last' = only the --last_tokens window (the split is
# there anyway); 'full' = every position the label/key masks allow, with the
# split unchanged.
SCORE_LAST = 'last'
SCORE_FULL = 'full'
# 2026-10-11: per-document item responses for document selection (IRT, SJ/actquant/twin/irt_docs.py): when a
# caller sets utils.eval.PER_SEQ = [], eval_loss appends every scored sequence's own mean loss (loader order). None
# (default) = nothing is recorded, eval_loss unchanged.
PER_SEQ = None
# 2026-10-13 (compose-correct-race stage 2): if a set of loader positions, eval_loss scores ONLY those documents
# (successive halving over documents); None = all (the default, unchanged)
DOC_SUBSET = None
# 2026-10-11 (user: "did you check the generated tokens or logits?"): per-TOKEN record of the scored window, same opt-in
# pattern. When a caller sets utils.eval.PER_TOK = [], eval_loss appends per scored sequence a dict of float/int lists
# over the window positions: sm (the margin/smargin term of that token), mt / ms (teacher / student log-margin on the
# TEACHER's top-2), flip (student top-1 != teacher top-1), nll_s / nll_t (label NLL of student / teacher), dist (tokens
# back to the label's previous occurrence in the sequence, 0 = never seen: the copy structure KV error should hit),
# pos (absolute position). Margin / smargin / jsd only (they hold the teacher logits). None = nothing recorded.
PER_TOK = None
# 2026-11-22 context-contribution fidelity (tests/far_read.py ctxfid): a list -> eval_loss appends every scored sequence's
# masked logits (CPU, bf16) on the JSD path, in loader order. None (default) = unchanged.
LOGIT_CAPTURE = None
LABEL_CAPTURE = None   # 2026-11-22: with LOGIT_CAPTURE, the scored targets (CPU long) in the same order
# 2026-11-13 metric D (context-information loss, tests/far_read.py jfix plan prior): PRIOR = per scored sequence (loader order) the FP16
# log-probs of the same window positions read from the FP-kept context only (sink + local tokens); _per_token then adds du / uu / dd:
# the Fisher (FP16-weighted, centred) products of d = log q - log p and u = log p_local - log p. None = nothing added.
PRIOR = None
# 2026-10-30: True = the prefill keeps only its LAST position's logit at every prompt length (the > 65536 rule below, opt-in
# for shorter prompts). The last-window score reads only that position, so the value is the same up to GEMM-shape rounding;
# it saves the prompt's full logits (8K x 152K vocab = 2.4 GB bf16), which is what made the 8K stage-1 protocol OOM on 24 GB
# GPUs. False (default) = every existing archive's path, unchanged.
KEEP_LAST_PREFILL = False
# 2026-11-08 write / read split (tests/far_read.py wr): PREFILL_CAPTURE = {} stores, per loader position, the prefill's
# logits and a CPU copy of its cache right after the prefill; PREFILL_REPLAY = such a dict makes eval_loss skip its own
# prefill forward and continue the answer span from the stored one (the cache then reads the CURRENT model's KV config,
# so another arch can read what this one wrote). Both None (default) = eval_loss unchanged.
PREFILL_CAPTURE = None
PREFILL_REPLAY = None


def _cache_to(c, dev):
    for k, v in vars(c).items():
        if isinstance(v, list):
            setattr(c, k, [t.to(dev) if torch.is_tensor(t) else t for t in v])
    return c


def _snapshot(out):
    import copy
    kc = getattr(out.past_key_values, 'kivi_config', None)
    if kc is not None:
        out.past_key_values.kivi_config = None
    c = _cache_to(copy.deepcopy(out.past_key_values), 'cpu')
    if kc is not None:
        out.past_key_values.kivi_config = kc
    return out.logits.detach().cpu(), c


def _replay(rec, model):
    import copy
    from types import SimpleNamespace
    lg, c = rec; c = _cache_to(copy.deepcopy(c), model.device)
    if hasattr(c, 'kivi_config'):
        c.kivi_config = model.config.kivi_config
    return SimpleNamespace(logits=lg.to(model.device), past_key_values=c)
SCORE_CHOICES = (SCORE_LAST, SCORE_FULL)


def _check_score(score):
    if score not in SCORE_CHOICES:
        raise ValueError(f"score must be one of {SCORE_CHOICES}, got {score!r}")


@torch.no_grad()
def eval_ppl(model, accelerator, loader, seqlen=2048, stride=0,
             last_tokens=None, prefill_prompt=False, score=SCORE_LAST):
    """PPL evaluation. Forward strategy mirrors eval_loss:
      1) prefill_prompt + last_tokens: prefill prompt, stride answer span.
      2) stride > 0: chunked forward over whole sequence.
      3) else: single forward pass.
    `last_tokens` sets the prefill/answer SPLIT. `score` says whether it is also
    the SCORING window:
      'last' — CE/PPL over the last N positions only (default, and the
               historical behaviour)
      'full' — CE/PPL over every position, with the split unchanged
    The denominator tracks actual scored tokens so PPL stays apples-to-apples
    across stride / last_tokens variants.
    """
    _check_score(score)
    nlls = []
    n_positions = []

    # Loop through each batch
    for inputs, attention_mask, labels in tqdm(loader, desc='Eval PPL'):
        total_seq_len = inputs.shape[1]

        # ── Forward strategy ──
        # `last_tokens` is the prefill/answer SPLIT; `score` says whether it is
        # also the SCORING window (see the docstring).
        _span = last_tokens
        _win = last_tokens if score == SCORE_LAST else None
        use_prefill_mode = (
            prefill_prompt and _span is not None
            and 0 < _span < total_seq_len
        )
        if use_prefill_mode:
            prompt_len = total_seq_len - _span
            answer_stride = stride if (stride is not None and stride > 0) else _span
            chunked_logits = []
            past_key_values = None

            # Prefill prompt
            prompt_attn = attention_mask[:, :prompt_len] if attention_mask is not None else None
            prompt_out = model(
                inputs[:, :prompt_len],
                attention_mask=prompt_attn,
                past_key_values=past_key_values,
                use_cache=True,
            )
            chunked_logits.append(prompt_out.logits)
            past_key_values = prompt_out.past_key_values

            # Stride through answer span
            for start in range(prompt_len, total_seq_len, answer_stride):
                end = min(start + answer_stride, total_seq_len)
                chunk_attn = attention_mask[:, :end] if attention_mask is not None else None
                chunk_outputs = model(
                    inputs[:, start:end],
                    attention_mask=chunk_attn,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                chunked_logits.append(chunk_outputs.logits)
                past_key_values = chunk_outputs.past_key_values
            lm_logits = torch.cat(chunked_logits, dim=1)
        elif stride is not None and stride > 0:
            chunked_logits = []
            past_key_values = None
            for start in range(0, total_seq_len, stride):
                end = min(start + stride, total_seq_len)
                chunk_input = inputs[:, start:end]
                chunk_attn = attention_mask[:, :end] if attention_mask is not None else None
                chunk_outputs = model(
                    chunk_input,
                    attention_mask=chunk_attn,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                chunked_logits.append(chunk_outputs.logits)
                past_key_values = chunk_outputs.past_key_values
            lm_logits = torch.cat(chunked_logits, dim=1)
        else:
            outputs = model(inputs, attention_mask=attention_mask)
            lm_logits = outputs.logits

        # Shift logits and labels for next-token prediction
        shift_logits = lm_logits[:, :-1, :].contiguous()  # [B, T-1, V]
        shift_labels = inputs[:, 1:].contiguous()         # [B, T-1]

        # scoring window: keep only the last N scored positions per sequence.
        if _win is not None:
            t_shift = shift_logits.shape[1]
            start_idx = max(0, t_shift - _win)
            shift_logits = shift_logits[:, start_idx:, :]
            shift_labels = shift_labels[:, start_idx:]

        shift_logits = shift_logits.reshape(-1, shift_logits.size(-1))
        shift_labels = shift_labels.reshape(-1)

        # Compute CE on scored positions
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits, shift_labels)

        # Weight by actual scored-token count (handles last_tokens correctly)
        n_pos = shift_labels.numel()
        nlls.append(loss.float() * n_pos)
        n_positions.append(n_pos)

    # # Loop through each batch
    # for i in tqdm(range(0,n_sample,bs), desc='Eval PPL'):

    #     # Calculate end index
    #     j = min(i+bs, n_sample)

    #     # Prepare inputs and move to device
    #     inputs = testenc[:,(i * seqlen):(j * seqlen)].to(device)
    #     inputs = inputs.reshape(j-i, seqlen)

    #     # Forward pass through the model
    #     lm_logits = model(inputs).logits

    #     # Shift logits and labels for next token prediction
    #     shift_logits = lm_logits[:, :-1, :].contiguous()
    #     shift_labels = inputs[:, 1:]

    #     # Compute loss
    #     loss_fct = nn.CrossEntropyLoss()
    #     loss = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))

    #     # Calculate negative log likelihood
    #     neg_log_likelihood = loss.float() * seqlen * (j-i)

    #     # Append to list of negative log likelihoods
    #     nlls.append(neg_log_likelihood)

    # print(f'{accelerator.device} nlls : {len(nlls)}')
    # nlls = accelerator.gather_for_metrics(nlls)
    # print(f'{accelerator.device} gathered nlls : {len(nlls)}')
    # nlls = torch.cat(nlls)
    # print(f'{accelerator.device} torch nlls : {nlls.shape}')
    nlls = torch.stack(accelerator.gather_for_metrics(nlls)).flatten()
    total_positions = sum(accelerator.gather_for_metrics(n_positions))

    # PPL = exp(sum(NLL) / total scored positions). With last_tokens, the
    # denominator shrinks accordingly; without it, total_positions ≈
    # len(nlls) * (seqlen - 1) which matches the legacy formula.
    ppl = torch.exp(nlls.sum() / max(total_positions, 1))

    # Empty CUDA cache to save memory
    # torch.cuda.empty_cache()

    return ppl.item()

@torch.no_grad()
def _per_token(q_logits, p_logits, shift_labels, mask, input_ids, sharpen):
    """PER_TOK record of one sequence (see PER_TOK). q = candidate, p = FP teacher, both [T, vocab] on the window."""
    lq, lp = q_logits.float().log_softmax(-1), p_logits.float().log_softmax(-1)
    top2 = lp.topk(2, dim=-1).indices
    mt = lp.gather(-1, top2[:, :1]).squeeze(-1) - lp.gather(-1, top2[:, 1:2]).squeeze(-1)
    ms = lq.gather(-1, top2[:, :1]).squeeze(-1) - lq.gather(-1, top2[:, 1:2]).squeeze(-1)
    sm = torch.clamp(mt - ms, min=0) + sharpen * torch.clamp(ms - mt, min=0)
    pos = torch.nonzero(mask).flatten()                               # shift coords: position j predicts token j+1
    lab = shift_labels[mask].to(lq.device)
    nll_s = -lq.gather(-1, lab[:, None]).squeeze(-1); nll_t = -lp.gather(-1, lab[:, None]).squeeze(-1)
    ids = input_ids.detach().cpu(); dist = []
    for j, y in zip(pos.tolist(), lab.tolist()):
        prev = torch.nonzero(ids[: j + 1] == y).flatten()
        dist.append(int(j + 1 - prev[-1]) if len(prev) else 0)
    r = lambda t: [round(float(v), 4) for v in t.float().cpu()]
    lm = torch.logsumexp(torch.stack([lq, lp]), 0) - math.log(2)       # 2026-11-02: per-token JSD (the stage-2 loss) for position profiles
    jsd = 0.5 * ((lp.exp() * (lp - lm)).sum(-1) + (lq.exp() * (lq - lm)).sum(-1))
    rec = dict(sm=r(sm), mt=r(mt), ms=r(ms), jsd=[round(float(v), 6) for v in jsd.float().cpu()], flip=(lq.argmax(-1) != lp.argmax(-1)).int().cpu().tolist(),
                nll_s=r(nll_s), nll_t=r(nll_t), dist=dist, pos=(pos + 1).cpu().tolist())
    if PRIOR is not None:
        PU = PRIOR[len(PER_TOK)]; du, uu, dd = [], [], []
        for c in range(0, lp.shape[0], 64):   # 11-13: row chunks (Qwen3 vocab 152K OOM'd a 24 GB card at 512 rows)
            lpc = lp[c:c + 64]; w = lpc.exp(); u = PU[c:c + 64].to(lq.device).float() - lpc; d = lq[c:c + 64] - lpc
            u = u - (w * u).sum(-1, keepdim=True); d = d - (w * d).sum(-1, keepdim=True)
            du += [float(v) for v in (w * d * u).sum(-1).cpu()]; uu += [float(v) for v in (w * u * u).sum(-1).cpu()]; dd += [float(v) for v in (w * d * d).sum(-1).cpu()]
        rec.update(du=du, uu=uu, dd=dd)
    return rec


def _dense_seq(dense_logits_list, batch_idx, seq_idx, ref):
    """One sequence of FP-teacher logits, on `ref`'s device.

    The teacher logits may be parked on CPU (get_logits(store_device='cpu'), used
    by post_search to keep n_sample*last_tokens*vocab off the GPU) — upload just
    this sequence. A no-op when they already sit next to the student logits, so
    the GPU-resident path (search.py) is unchanged.
    """
    t = dense_logits_list[batch_idx][seq_idx].contiguous()
    return t if t.device == ref.device else t.to(ref.device, non_blocking=True)


class LazyGpuList:
    """List-of-lists of teacher logits held on CPU; `[batch][seq]` uploads that
    ONE tensor to `device`. Drop-in for `evaluator.dense_logits[dataset]`.

    Used by correlation.py, which converts already-GPU dense_logits to CPU after
    the fact (`_move_all_dense_logits_to_cpu`). NEW code does not need it: pass
    `get_logits(store_device='cpu')` and eval_loss uploads per sequence itself
    (`_dense_seq`), which also avoids guessing the target device on a sharded
    model.
    """

    class _Batch:
        def __init__(self, seqs, device):
            self._seqs, self._device = seqs, device

        def __getitem__(self, j):
            t = self._seqs[j]
            return t.to(self._device, non_blocking=True) if t.device.type == 'cpu' else t

        def __len__(self):
            return len(self._seqs)

    def __init__(self, batches, device=None):
        self._batches = batches
        self._device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    def __getitem__(self, i):
        return LazyGpuList._Batch(self._batches[i], self._device)

    def __len__(self):
        return len(self._batches)


@torch.no_grad()
def get_logits(model, loader, key_token_list=None, last_tokens=None, ignore_index=-100,
               store_device=None):
    """
    Get model logits for each batch, storing only positions that participate in loss
    (masked by get_loss_mask) to reduce memory.

    Parameters:
        model: The model to run.
        loader: DataLoader yielding (inputs, attention_mask, labels).
        key_token_list: Optional list of key token indices per batch/seq (same format as in eval_loss).
        last_tokens: Optional int; only last N positions per sequence are kept.
        ignore_index: Label value to ignore.
        store_device: Optional device to park each masked tensor on as it is
            produced (e.g. 'cpu'). Streaming the move keeps the whole set from
            piling up on the GPU during the teacher pass; wrap the result in
            LazyGpuList to read it back lazily.

    Returns:
        dense_logits_list: List of batches. Each batch is a list of tensors of shape
            [num_masked, vocab_size] per sequence (masked positions only).
    """
    if key_token_list is not None:
        assert len(loader) == len(key_token_list)
    dense_logits_list = []
    for batch_idx, (inputs, attention_mask, labels) in enumerate(loader):
        outputs = model(inputs)
        lm_logits = outputs.logits[:, :-1, :].contiguous().detach()
        shift_labels = labels[:, 1:].contiguous()
        batch_size = lm_logits.shape[0]
        batch_masked = []
        for seq_idx in range(batch_size):
            seq_shift_labels = shift_labels[seq_idx]
            key_tokens = key_token_list[batch_idx][seq_idx] if key_token_list is not None else None
            if key_tokens is None and key_token_list is not None:
                batch_masked.append(torch.empty(0, lm_logits.size(-1), device=lm_logits.device, dtype=lm_logits.dtype))
                continue
            mask = get_loss_mask(seq_shift_labels, key_tokens=key_tokens, last_tokens=last_tokens, ignore_index=ignore_index, device=lm_logits.device)
            logits_s = lm_logits[seq_idx][mask]
            # park it off-GPU right away when asked (see store_device)
            batch_masked.append(logits_s.to(store_device) if store_device else logits_s)
        del lm_logits
        clean_up()

        dense_logits_list.append(batch_masked)
    return dense_logits_list


TOKEN_STAT_FIELDS = ('jsd', 'kl_pq', 'ce_q', 'ce_p', 'p_top1', 'p_margin', 'p_entropy',
                     'q_margin_on_p', 'flip', 'tv_top5')


@torch.no_grad()
def token_stats_seq(q_logits, p_logits, labels, eps=1e-7):
    """Per-token diagnostics of student q vs FP teacher p on the scored positions
    (rows already masked, [T, vocab]). `jsd` is the exact per-row term of JSD()
    (its batchmean is the mean of this column); the rest are cheap views of the
    same pair so metric VARIANTS can be computed offline without another forward:
      kl_pq          KL(teacher || student)
      ce_q / ce_p    NLL of the reference token under student / teacher
      p_top1         teacher top-1 probability
      p_margin       teacher log-prob gap top1 - top2 (small = a fork)
      p_entropy      teacher entropy (nats)
      q_margin_on_p  student log-prob gap between the TEACHER's top1 and top2
      flip           1 if the student's argmax differs from the teacher's
      tv_top5        sum |p - q| over the teacher's top-5 tokens
    Returns a float32 CPU array [T, len(TOKEN_STAT_FIELDS)]."""
    # jsd: JSD.forward's exact ops in the logits' own dtypes (the teacher is often
    # fp16), with the vocab sum kept per row instead of batch-averaged
    _m = (0.5 * (q_logits.softmax(-1) + p_logits.softmax(-1))).clamp_min(eps).log()
    jsd = 0.5 * (nn.functional.kl_div(_m, q_logits.log_softmax(-1), reduction='none', log_target=True).sum(-1)
                 + nn.functional.kl_div(_m, p_logits.log_softmax(-1), reduction='none', log_target=True).sum(-1))
    jsd = jsd.float()
    del _m
    lq = q_logits.float().log_softmax(-1)
    lp = p_logits.float().log_softmax(-1)
    pq, pp = lq.exp(), lp.exp()
    kl_pq = (pp * (lp - lq)).sum(-1)
    lab = labels.long().unsqueeze(-1)
    ce_q = -lq.gather(-1, lab).squeeze(-1)
    ce_p = -lp.gather(-1, lab).squeeze(-1)
    top5_v, top5_i = lp.topk(5, dim=-1)
    p_margin = top5_v[:, 0] - top5_v[:, 1]
    p_entropy = -(pp * lp).sum(-1)
    q_margin_on_p = lq.gather(-1, top5_i[:, :1]).squeeze(-1) - lq.gather(-1, top5_i[:, 1:2]).squeeze(-1)
    flip = (lq.argmax(-1) != top5_i[:, 0]).float()
    tv_top5 = (pp.gather(-1, top5_i) - pq.gather(-1, top5_i)).abs().sum(-1)
    out = torch.stack([jsd, kl_pq, ce_q, ce_p, top5_v[:, 0].exp(), p_margin, p_entropy,
                       q_margin_on_p, flip, tv_top5], dim=-1)
    del lq, lp, pq, pp
    return out.cpu().numpy()


@torch.no_grad()
def eval_loss(model, accelerator, loader, seqlen=2048, loss_func='cross_entropy', dense_logits_list=None, key_token_list=None, stride=0, last_tokens=None, ignore_index=-100, prefill_prompt=False, score=SCORE_LAST, token_stats=None):
    """
    Evaluate loss on a model using a data loader.

    Parameters:
        model: The model to evaluate
        accelerator: Accelerator object for distributed training
        loader: DataLoader containing input data
        seqlen: Sequence length (for compatibility)
        loss_func: 'cross_entropy' or 'jsd'
        dense_logits_list: List of dense logits for JSD calculation (required for 'jsd')
        key_token_list: Pre-computed key token list (format: [batch_idx][seq_idx] -> list of token indices)
                       If provided, only key tokens are used for loss calculation.
                       If None, all tokens (except ignore_index) are used.
        stride: If > 0, splits each sequence into chunks of this size and performs multiple
                forward passes with use_cache=True, computing loss only on new tokens per chunk.
                If 0 (default), performs a single forward pass over the full sequence.
        last_tokens: If set, only the last N positions per sequence participate in loss.
        prefill_prompt: If True (and last_tokens is set), prefill the prompt
                (positions [:-last_tokens]) in one forward, then push the answer
                (last `last_tokens` positions) in chunks of `stride` (or one chunk
                of `last_tokens` if `stride <= 0`). This matches real-decode KV
                cache evolution far more closely than chunking the whole sequence.
        ignore_index: Index to ignore in loss calculation
        token_stats: Optional list. With loss_func='jsd', one
                `token_stats_seq` array per scored sequence is appended (in loader
                order) — a diagnostic side output; the returned loss is unchanged.

    Returns:
        Average loss value
    """
    _check_score(score)
    if loss_func in ('jsd', 'rjsd', 'sgap', 'margin', 'smargin'):
        assert dense_logits_list is not None, f"dense_logits_list must be provided for {loss_func}"
    if token_stats is not None and loss_func != 'jsd':
        raise ValueError(f"token_stats needs loss_func='jsd' (teacher logits), got {loss_func!r}")
    if key_token_list is not None:
        assert len(loader) == len(key_token_list)

    # List to store losses and sequence lengths
    losses = []
    seqlens = []

    # Loop through each batch
    for batch_idx, (inputs, attention_mask, labels) in enumerate(loader):
        if DOC_SUBSET is not None and batch_idx not in DOC_SUBSET:
            continue
        batch_size = inputs.shape[0]
        total_seq_len = inputs.shape[1]

        # ── Forward strategy ────────────────────────────────────────
        # 1) prefill_prompt + last_tokens set: prefill prompt, then stride answer.
        # 2) stride>0: chunked forward over the whole sequence (legacy).
        # 3) else: single forward pass.
        # `last_tokens` is the prefill/answer SPLIT; `score` says whether it
        # is also the SCORING window. score='full' prefills the
        # prompt, strides the last `last_tokens` through the cache, and scores
        # the WHOLE sequence -- the only usable shape with key tokens, which are
        # too sparse to survive an AND with a small window.
        _span = last_tokens
        _win = last_tokens if score == SCORE_LAST else None
        use_prefill_mode = (
            prefill_prompt and _span is not None
            and 0 < _span < total_seq_len
        )
        if use_prefill_mode:
            prompt_len = total_seq_len - _span
            answer_stride = stride if (stride is not None and stride > 0) else _span
            chunked_logits = []
            past_key_values = None

            # Prefill prompt
            prompt_input = inputs[:, :prompt_len]
            prompt_attn = attention_mask[:, :prompt_len] if attention_mask is not None else None
            # 2026-10-27: a 128K-token prompt's full logits are 31 GB (vocab 128K, bf16) and OOM even on an H200, yet the
            # last-window score reads only the prompt's LAST position. Beyond 65536 prompt tokens keep just that logit and
            # cut the labels to match (shift / mask then see the same scored positions). Protocols at <= 64K -- every
            # existing archive -- keep the full-logit path unchanged, so their values do not move.
            keep_last = ((prompt_len > 65536 or KEEP_LAST_PREFILL) and _win is not None and key_token_list is None)
            _pk = dict(attention_mask=prompt_attn, past_key_values=past_key_values, use_cache=True)
            if PREFILL_REPLAY is not None:
                prompt_out = _replay(PREFILL_REPLAY[batch_idx], model); assert (prompt_out.logits.shape[1] == 1) == keep_last
            elif keep_last:                       # transformers >= 4.50 names it logits_to_keep, 4.45-4.49 num_logits_to_keep
                try:
                    prompt_out = model(prompt_input, logits_to_keep=1, **_pk)
                except TypeError:
                    prompt_out = model(prompt_input, num_logits_to_keep=1, **_pk)
            else:
                prompt_out = model(prompt_input, **_pk)
            if PREFILL_CAPTURE is not None:
                PREFILL_CAPTURE[batch_idx] = _snapshot(prompt_out)
            if keep_last:
                labels = labels[:, prompt_len - 1:]
            chunked_logits.append(prompt_out.logits)
            past_key_values = prompt_out.past_key_values

            # Stride through the answer span
            for start in range(prompt_len, total_seq_len, answer_stride):
                end = min(start + answer_stride, total_seq_len)
                chunk_input = inputs[:, start:end]
                chunk_attn = attention_mask[:, :end] if attention_mask is not None else None
                chunk_outputs = model(
                    chunk_input,
                    attention_mask=chunk_attn,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                chunked_logits.append(chunk_outputs.logits)
                past_key_values = chunk_outputs.past_key_values
            lm_logits = torch.cat(chunked_logits, dim=1)
        elif stride is not None and stride > 0:
            # Split the sequence into stride-sized chunks and forward incrementally.
            # Each chunk only passes new tokens; past KV cache provides context.
            # Equivalent to a single full forward pass but memory-efficient for long sequences.
            chunked_logits = []
            past_key_values = None
            for start in range(0, total_seq_len, stride):
                end = min(start + stride, total_seq_len)
                chunk_input = inputs[:, start:end]
                # attention_mask must cover all tokens seen so far (past + current)
                chunk_attn = attention_mask[:, :end] if attention_mask is not None else None
                chunk_outputs = model(
                    chunk_input,
                    attention_mask=chunk_attn,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                chunked_logits.append(chunk_outputs.logits)
                past_key_values = chunk_outputs.past_key_values
            lm_logits = torch.cat(chunked_logits, dim=1)
        else:
            outputs = model(inputs, attention_mask=attention_mask)
            lm_logits = outputs.logits

        # Shift logits and labels for next token prediction
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        
        # Process each sequence in the batch
        batch_losses = []
        batch_seqlens = []
        
        for seq_idx in range(batch_size):
            # Get sequence-specific logits and labels
            seq_shift_logits = shift_logits[seq_idx]  # [seq_len-1, vocab_size]
            seq_shift_labels = shift_labels[seq_idx]  # [seq_len-1]

            key_tokens = key_token_list[batch_idx][seq_idx] if key_token_list is not None else None
            if key_tokens is None and key_token_list is not None:
                continue
            mask = get_loss_mask(seq_shift_labels, key_tokens=key_tokens, last_tokens=_win, ignore_index=ignore_index, device=seq_shift_labels.device)

            cur_seqlen = mask.sum().item()
            if cur_seqlen == 0:
                continue
            
            # Reshape for loss computation
            seq_shift_logits = seq_shift_logits.reshape(-1, seq_shift_logits.size(-1))
            seq_shift_labels = seq_shift_labels.reshape(-1)
            
            # Compute loss on selected tokens
            if loss_func == 'cross_entropy':
                loss_fct = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='mean')
                loss = loss_fct(seq_shift_logits[mask], seq_shift_labels[mask])
            
            elif loss_func == 'sgap':                    # 11-27: sample-surprisal gap (utils.loss.SurprisalGap)
                from utils.loss import SurprisalGap
                loss = SurprisalGap()(seq_shift_logits[mask], _dense_seq(dense_logits_list, batch_idx, seq_idx, seq_shift_logits))

            elif loss_func == 'rjsd':                    # 11-26: mean root JSD (utils.loss.RootJSD)
                from utils.loss import RootJSD
                loss = RootJSD()(seq_shift_logits[mask], _dense_seq(dense_logits_list, batch_idx, seq_idx, seq_shift_logits))

            elif loss_func == 'jsd':
                # Dense logits for this sequence are already masked (same mask as seq_shift_logits)
                dense_logits_seq = _dense_seq(dense_logits_list, batch_idx,
                                              seq_idx, seq_shift_logits)
                # Compute JSD on selected tokens
                loss_fct = JSD()
                loss = loss_fct(seq_shift_logits[mask], dense_logits_seq)
                if token_stats is not None:
                    token_stats.append(token_stats_seq(seq_shift_logits[mask], dense_logits_seq,
                                                       seq_shift_labels[mask]))
                if LOGIT_CAPTURE is not None:
                    LOGIT_CAPTURE.append(seq_shift_logits[mask].to(torch.bfloat16).cpu())
                    if LABEL_CAPTURE is not None:
                        LABEL_CAPTURE.append(seq_shift_labels[mask].cpu())
                if PER_TOK is not None:          # 2026-11-02: the per-token record on the JSD path too (position profiles)
                    PER_TOK.append(_per_token(seq_shift_logits[mask], dense_logits_seq, seq_shift_labels, mask, inputs[seq_idx], 0.0))

            elif loss_func in ('margin', 'smargin'):
                # teacher-margin erosion (utils/loss.MarginLoss); same dense-logits path.
                # smargin also charges gap WIDENING (finding 89)
                dense_logits_seq = _dense_seq(dense_logits_list, batch_idx,
                                              seq_idx, seq_shift_logits)
                loss_fct = MarginLoss(sharpen=MarginLoss.SHARPEN if loss_func == 'smargin' else 0.0)
                loss = loss_fct(seq_shift_logits[mask], dense_logits_seq)
                if PER_TOK is not None:
                    PER_TOK.append(_per_token(seq_shift_logits[mask], dense_logits_seq, seq_shift_labels, mask, inputs[seq_idx],
                                              MarginLoss.SHARPEN if loss_func == 'smargin' else 0.0))

            elif loss_func == 'forward_kl':
                # directional KL(FP16 teacher ‖ candidate); same dense-logits path as jsd
                dense_logits_seq = _dense_seq(dense_logits_list, batch_idx,
                                              seq_idx, seq_shift_logits)
                loss_fct = ForwardKL()
                loss = loss_fct(seq_shift_logits[mask], dense_logits_seq)

            else:
                raise NotImplementedError(f'{loss_func} is not implemented')
            
            if PER_SEQ is not None:
                PER_SEQ.append(float(loss.float()))
            # Weight loss by sequence length
            loss = loss.float() * cur_seqlen
            batch_losses.append(loss)
            batch_seqlens.append(cur_seqlen)
        
        # Aggregate batch losses
        if len(batch_losses) > 0:
            losses.extend(batch_losses)
            seqlens.extend(batch_seqlens)

    # Compute average loss
    if len(losses) == 0:
        # Every sequence was skipped -> nothing was measured. Returning 0.0 for a
        # DIVERGENCE reads as "perfect architecture", which is the most damaging
        # possible silent failure: it wins every selection. The realistic cause is
        # key_tokens AND last_tokens both set — key tokens are sparse and spread
        # over the whole document, so a small answer window often intersects none
        # of them (MEASURED on a real archive: gov/qmsum @512 with last_tokens=128
        # keeps 0 of ~6 key tokens per document on 3 of 4 models). Use
        # score='entire_sequence', which keeps the prefill/answer split at
        # last_tokens while scoring every key token.
        raise ValueError(
            "eval_loss scored ZERO positions: every sequence was skipped. "
            "With use_key_token this usually means key_tokens and the "
            "last_tokens window do not intersect — pass "
            f"score='{SCORE_FULL}' to score every key token while "
            "keeping the prefill/answer split.")
    
    losses = torch.stack(accelerator.gather_for_metrics(losses)).flatten()
    total_seqlen = sum(accelerator.gather_for_metrics(seqlens))
    
    if total_seqlen > 0:
        loss_sum = losses.sum() / total_seqlen
    else:
        loss_sum = torch.tensor(0.0)

    return loss_sum.item()


def eval_metric(model, accelerator, metric, loader, seqlen, loss_func='cross_entropy', dense_logits_list=None, key_token_list=None, stride=0, last_tokens=None, prefill_prompt=False, score=SCORE_LAST, tokenizer=None, limit=None, batch_size=None, num_fewshot=None, verbosity='INFO', task_manager=None, task_dict=None, token_stats=None):
    """
    Evaluate metric on a model using a data loader.
    
    Supported metrics:
        - 'ppl': Perplexity
        - 'loss': Loss (cross_entropy or jsd)
        - 'gsm8k': GSM8K zero-shot evaluation
    
    Parameters:
        model: The model to evaluate
        accelerator: Accelerator object for distributed training
        metric: Metric to evaluate ('ppl', 'loss', or 'gsm8k')
        loader: DataLoader containing input data
        seqlen: Sequence length
        loss_func: 'cross_entropy' or 'jsd' (for 'loss' metric)
        dense_logits_list: List of dense logits for JSD calculation (required for 'jsd')
        key_token_list: Pre-computed key token list (optional, for 'loss' metric)
        stride: Chunk size for stride-aware evaluation (0 = single forward pass, default)
        last_tokens: The answer window: the prefill/answer split point, and the
            scoring window when score='last' (for the 'loss'/'ppl' metrics)
        score: 'last' — score only the last_tokens window (default);
            'full' — score every position the label/key masks allow, with the
            prefill/answer split still at last_tokens.
        tokenizer: Tokenizer (required for 'gsm8k')
        limit: Limit number of samples (for 'gsm8k')
        batch_size: Batch size (for 'gsm8k')
        num_fewshot: Number of few-shot examples (for 'gsm8k')
        verbosity: Verbosity level (for 'gsm8k')
        task_manager: Task manager (for 'gsm8k')
        task_dict: Task dictionary (for 'gsm8k')
    
    Returns:
        Metric value
    """
    if metric == 'ppl':
        return eval_ppl(model, accelerator, loader, seqlen=seqlen, stride=stride,
                        last_tokens=last_tokens, prefill_prompt=prefill_prompt,
                        score=score)
    elif metric == 'loss':
        return eval_loss(model, accelerator, loader, seqlen=seqlen, loss_func=loss_func, dense_logits_list=dense_logits_list, key_token_list=key_token_list, stride=stride, last_tokens=last_tokens, prefill_prompt=prefill_prompt, score=score, token_stats=token_stats)
    elif 'gsm8k' in metric:
        return eval_zeroshot(model, tokenizer, task_list=[metric], limit=limit, batch_size=batch_size, num_fewshot=num_fewshot, verbosity=verbosity, task_manager=task_manager, task_dict=task_dict)
    else:
        raise NotImplementedError(f'{metric} is not supported')


@torch.no_grad()
def measure_latency(model, generation, device, batch_size=64, prompt_length=64, generation_length=128, iteration=10, max_time=1e9) :

    def cuda_timestamp(sync=False, device=None):
        if sync:
            torch.cuda.synchronize(device=device)
        return time.perf_counter()

    time_fn = partial(cuda_timestamp, device=device)

    def _step(input):
        t_step_start = time_fn()
        model(input)
        t_step_end = time_fn(True)
        return t_step_end - t_step_start

    def _step_gen(input, generation_length):
        t_step_start = time_fn()
        model.generate(input,min_new_tokens=generation_length, max_new_tokens=generation_length)
        t_step_end = time_fn(sync=True)
        return t_step_end - t_step_start
    
    latency = []
    if (generation) :
        # setting for token generation
        max_length = prompt_length + generation_length
        model.config.max_length = max_length
        config_use_cache = model.config.use_cache
        generation_config_use_cache = model.generation_config.use_cache
        model.config.use_cache = True
        model.generation_config.use_cache = True

        # make dummy input
        random_input = torch.randint(0, 31999, (batch_size, prompt_length), dtype=torch.long)
        random_input = random_input.to(device).contiguous()

        # dummy inference
        model.generate(random_input,min_new_tokens=generation_length, max_new_tokens=generation_length)

        # latency for 10 iterations
        # starter,ender = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        for i in tqdm(range(iteration)):
            # starter.record()
            # model.generate(random_input,min_new_tokens=generation_length, max_new_tokens=generation_length)
            # ender.record()
            # torch.cuda.synchronize()
            # cur_time = starter.elapsed_time(ender)
            cur_time = max_time
            try:
                cur_time = _step_gen(random_input, generation_length)
            except RuntimeError:
                pass
            latency.append(cur_time)

    else :
        # setting for prompt processing
        # batch_size = 1
        config_use_cache = model.config.use_cache
        generation_config_use_cache = model.generation_config.use_cache
        model.config.use_cache = False
        model.generation_config.use_cache = False
        # iteration = 50

        # make dummy input for module.weight shape
        random_input = torch.randint(0, 31999, (batch_size, 2048), dtype=torch.long)
        random_input = random_input.to(device).contiguous()
        
        # dummy inference
        model(random_input)

        # latency for 50 iterations
        # starter,ender = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        for i in tqdm(range(iteration)):
            # starter.record()
            # model(random_input)
            # ender.record()
            # torch.cuda.synchronize()
            # cur_time = starter.elapsed_time(ender)
            cur_time = _step(random_input)
            latency.append(cur_time)

    # curr_time = starter.elapsed_time(ender)
    median_latency = median(latency)
    # mean_latency = curr_time/iteration

    model.config.use_cache = config_use_cache
    model.generation_config.use_cache = generation_config_use_cache
    
    gc.collect()
    torch.cuda.empty_cache()

    return median_latency

@torch.no_grad()
def eval_zeroshot(model, tokenizer, task_list=['coqa', 'gsm8k', 'truthfulqa'], batch_size=None, task_manager=None, task_dict=None, num_fewshot=None, limit=None, verbosity='INFO'):
    
    from lm_eval.models.huggingface import HFLM
    from lm_eval import tasks, evaluator, utils
    import datasets
    datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True
    
    # model.tie_weights = lambda: None
    hflm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size if batch_size is not None else 1) #, batch_size='auto')
    
    results = evaluator.simple_evaluate(
        model=hflm,
        tasks=task_list,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        limit=limit,
        verbosity=verbosity,
        task_manager=task_manager,
        task_dict=task_dict
    )
    
    return results['results']


# @torch.no_grad()
# def eval_loss(model, accelerator, loader, seqlen=2048, loss_func='cross_entropy', dense_logits_list=None):
#     # Get input IDs
#     # testenc = testenc.input_ids

#     # Calculate number of samples
#     # n_sample = testenc.numel() // seqlen
  
#     # List to store negative log likelihoods
#     losses = []
    
#     # Loop through each batch
#     # for i, inputs in enumerate(loader):
#     for i, (inputs, attention_mask, labels) in enumerate(loader):
#         # outputs = model(inputs)
#         outputs = model(inputs, attention_mask=attention_mask)
#         lm_logits = outputs.logits

#         # Shift logits and labels for next token prediction
#         shift_logits = lm_logits[:, :-1, :].contiguous()
#         shift_logits = shift_logits.reshape(-1, shift_logits.size(-1))
        
#         # Compute loss
#         if loss_func == 'cross_entropy':
#             loss_fct = nn.CrossEntropyLoss()
#             shift_labels = inputs[:, 1:].reshape(-1)
#             loss = loss_fct(shift_logits, shift_labels)
#         elif loss_func == 'jsd':
#             assert dense_logits_list != None
#             dense_logits = dense_logits_list[i]
#             shift_dense_logits = dense_logits[:, :-1, :].reshape(-1, shift_logits.size(-1)).contiguous()
#             shift_labels = labels[:, 1:].reshape(-1, 1)
#             loss_fct = JSD()
#             loss = loss_fct(shift_logits, shift_dense_logits, label=shift_labels)
#         else:
#             raise NotImplementedError(f'{loss_func} is not implemented')

#         # Calculate negative log likelihood
#         loss = loss.float() * seqlen * lm_logits.shape[0]

#         # Append to list of negative log likelihoods
#         losses.append(loss)

#     # for i in range(0,n_sample,bs):

#     #     # Calculate end index
#     #     j = min(i+bs, n_sample)

#     #     # Prepare inputs and move to device
#     #     inputs = testenc[:,(i * seqlen):(j * seqlen)].to(device)
#     #     inputs = inputs.reshape(j-i, seqlen)

#     #     # Forward pass through the model
#     #     outputs = model(inputs)
#     #     lm_logits = outputs.logits

#     #     # Shift logits and labels for next token prediction
#     #     shift_logits = lm_logits[:, :-1, :]
#     #     shift_logits = shift_logits.reshape(-1, shift_logits.size(-1)).contiguous()
#     #     shift_labels = inputs[:, 1:]

#     #     # Compute loss
#     #     if loss_func == 'cross_entropy':
#     #         loss_fct = nn.CrossEntropyLoss()
#     #         loss = loss_fct(shift_logits, shift_labels.reshape(-1))
#     #     elif loss_func == 'jsd':
#     #         dense_logits = dense_logits_list[i: j]
#     #         dense_logits = dense_logits[:, :-1, :].reshape(-1, dense_logits.size(-1)).contiguous()
#     #         loss_fct = JSD()
#     #         loss = loss_fct(shift_logits, dense_logits)
#     #     else:
#     #         raise NotImplementedError(f'{loss_func} is not implemented')

#         # # Calculate negative log likelihood
#         # loss = loss.float() * seqlen * (j-i)
#         # loss = accelerator.gather_for_metrics(loss)

#         # # Append to list of negative log likelihoods
#         # losses.append(loss)
    
#     # Compute sum of negative log_likelihood
#     # losses = accelerator.gather_for_metrics(losses)
#     # print(f'losses: {losses}, {len(losses)}')
#     # losses = torch.cat(losses)
#     losses = torch.stack(accelerator.gather_for_metrics(losses)).flatten()
#     loss_sum = losses.sum() / (len(losses) * seqlen)
#     # loss_sum = torch.stack(losses).sum() / seqlen

#     return loss_sum.item()
