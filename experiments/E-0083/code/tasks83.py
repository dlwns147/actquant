"""E-0083 item generators and scorers. build(task, L, n, tok, seed) -> list of dicts
 {id, ctx (chat text up to the question), q (question + assistant prefix), gold, cap, nl (stop at newline), gold_first}
RULER tasks: ported from the published generators as vendored in search_tf5/utils/ruler_utils (that package imports an
absent nltk punkt and an absent Paul Graham dump, so it is not imported). Same templates, frequencies, hops, 1-shot
examples, answer prefixes; the prefix opens the assistant turn. Multi-value NIAH's essay haystack = wikitext-2 train.
HELMET: data.py's templates; system_template opens the assistant turn; items are outside every project verdict set:
 json_kv       fresh random UUID pairs (file on disk is k220 = ~16K only, and its items were verdict items)
 kilt_*        TRAIN-file questions (all 993 NQ dev questions were in a verdict draw or its reserve pool); gold passages +
               the question's 5 hard negatives + random train-file passages that contain no gold answer (the k220 / k1000
               retrieval files are not on disk) -> easier distractors than HELMET's, stated in the report
 icl_*         banking77: queries from TRAIN, removed from the demo pool (HELMET judges on test);
               clinic150: queries from the TEST split (HELMET judges on validation)
MRCR: openai/mrcr 8-needle, official scorer."""
import difflib, hashlib, json, os, random, re, string
import numpy as np
from common59 import wiki_paragraphs
HEL = "/SSD/actquant_rloop/E-0038/HELMET"
MRCR = "/SSD/huggingface/datasets/datasets--openai--mrcr/snapshots/f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d/8needle/8needle_%d.parquet"
FRESH = "/SSD/actquant_rloop/work/rloop/experiments/E-0013/results/fresh/fresh_keys.json"
RULER = ["mk3", "mv", "vt", "cwe", "fwe"]
HELMET = ["json_kv", "kilt_nq", "kilt_hotpotqa", "icl_banking77", "icl_clinic150"]
TASKS = RULER + HELMET + ["mrcr"]
CAPS = dict(mk3=100, mv=128, vt=60, cwe=120, fwe=50, json_kv=100, kilt_nq=20, kilt_hotpotqa=20, icl_banking77=20, icl_clinic150=20)
NL = {"kilt_nq", "kilt_hotpotqa", "icl_banking77", "icl_clinic150"}        # HELMET stop_new_line: true
_W = None


def words():
    global _W
    if _W is None:
        import wonderwords
        r = wonderwords.RandomWord()
        _W = sorted({x for c in ["noun", "adjective", "verb"] for x in r._categories[c]})
    return _W


def uid(r):
    import uuid
    return str(uuid.UUID(int=r.getrandbits(128), version=4))


def chat(tok, user, prefix):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False) + prefix


def ntok(tok, s):
    return len(tok(s, add_special_tokens=False).input_ids)


def fit(tok, make, L, gen, start):
    """Largest size whose user text + gen tokens fits in L (RULER's rule), by proportional search on one seed."""
    n = start
    for _ in range(12):
        t = ntok(tok, make(random.Random(0), n)[0]) + gen
        if L * 0.985 <= t <= L:
            return n
        n = max(1, int(n * (L * 0.993) / t))
    while ntok(tok, make(random.Random(0), n)[0]) + gen > L:
        n = int(n * 0.99)
    return n


# ---- RULER: make(rng, size) -> (user, assistant prefix, gold list, question marker)
def mk3(r, n):
    nd = "One of the special magic uuids for {k} is: {v}."
    s = [nd.format(k=uid(r), v=uid(r)) for _ in range(n)]
    k, v = uid(r), uid(r)
    s.insert(r.randrange(n), nd.format(k=k, v=v))
    u = ("A special magic uuid is hidden within the following text. Make sure to memorize it. I will quiz you about the uuid afterwards.\n"
         + "\n".join(s) + f"\nWhat is the special magic uuid for {k} mentioned in the provided text?")
    return u, f"The special magic uuid for {k} mentioned in the provided text is", [v], "\nWhat is the special magic"


_P = None


def mv(r, n):
    """n = number of wikitext sentences."""
    global _P
    if _P is None:
        _P = [x.strip() + "." for p in wiki_paragraphs("train") for x in p.split(" . ") if x.strip()]
    st = r.randrange(len(_P)); s = [_P[(st + i) % len(_P)] for i in range(n)]
    k = r.choice(words()); vs = [str(r.randint(10 ** 6, 10 ** 7 - 1)) for _ in range(4)]
    for p, v in zip(sorted(r.sample(range(n), 4), reverse=True), vs):
        s.insert(p, f"One of the special magic numbers for {k} is: {v}.")
    u = ("Some special magic numbers are hidden within the following text. Make sure to memorize it. I will quiz you about the numbers afterwards.\n"
         + " ".join(s) + f"\nWhat are all the special magic numbers for {k} mentioned in the provided text?")
    return u, f"The special magic numbers for {k} mentioned in the provided text are", vs, "\nWhat are all the special"


def _vt(r, n, k):
    vs = []
    while len(vs) < 5:
        x = "".join(r.choices(string.ascii_uppercase, k=k))
        if x not in vs:
            vs.append(x)
    val = r.randint(10000, 99998)
    ch = [f"VAR {vs[0]} = {val}"] + [f"VAR {vs[i + 1]} = VAR {vs[i]} " for i in range(4)]
    s = ["The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n"] * n
    for j, p in enumerate(sorted(r.sample(range(n), 5))):
        s.insert(p + j, ch[j])
    u = ("Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n" + " ".join(s).replace(". \n", ".\n")
         + f"\nQuestion: Find all variables that are assigned the value {val} in the text above.")
    return u, f"Answer: According to the chain(s) of variable assignment in the text above, 5 variables are assigned the value {val}, they are:", vs


def vt(r, n):
    eu, ep, ev = _vt(r, 10, 3)
    u, p, vs = _vt(r, n, 5)
    return eu + " " + ep + " " + " ".join(ev) + "\n\n\n" + u, p, vs, "\nQuestion: Find all variables"


def _cwe(r, n, a, b):
    w = r.sample(words(), n); l = w[:10] * a + w[10:] * b; r.shuffle(l)
    return ("Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n"
            + " ".join(f"{i + 1}. {x}" for i, x in enumerate(l)) + "\nQuestion: What are the 10 most common words in the above list?"), w[:10]


CWP = "Answer: The top 10 words that appear most often in the list are:"


def cwe(r, n):
    n = min(n, len(words()))
    eu, ea = _cwe(r, 40, 10, 3); u, a = _cwe(r, n, 30, 3)
    return eu + " " + CWP + " ".join(f"{i + 1}. {w}" for i, w in enumerate(ea)) + "\n\n" + u, CWP, a, "\nQuestion: What are the 10"


def fwe_factory(L):
    from scipy.special import zeta

    def fwe(r, n):
        V = L // 50; vocab = set()
        while len(vocab) < V:
            vocab.add("".join(r.choices(string.ascii_lowercase, k=6)))
        vocab = sorted(vocab); r.shuffle(vocab); vocab[0] = "..."
        cnt = (n * (np.arange(1, V + 1, dtype=float) ** -2.0) / zeta(2.0)).astype(int)
        l = [w for w, c in zip(vocab, cnt) for _ in range(c)]; r.shuffle(l)
        u = ("Read the following coded text and track the frequency of each coded word. Find the three most frequently appeared coded words. "
             + " ".join(l) + "\nQuestion: Do not provide any explanation. Please ignore the dots '....'. What are the three most frequently "
             "appeared words in the above coded text?")
        return u, "Answer: According to the coded text above, the three most frequently appeared words are:", vocab[1:4], "\nQuestion: Do not"
    return fwe


# ---- HELMET
def json_kv(r, n, depth=None):
    kv = [(uid(r), uid(r)) for _ in range(n)]
    i = r.randrange(n) if depth is None else int(round(depth * (n - 1)))
    d = [kv[j] for j in r.sample([j for j in range(n) if j != i], 2)]
    u = ("JSON data:\n{\n" + ",\n".join(f'    "{k}": "{v}"' for k, v in kv) + "\n}\n\nExtract the value corresponding to the specified key in the JSON "
         "object below.\n\n" + "\n\n".join(f"Key: {k}\nCorresponding value: {v}" for k, v in d) + f"\n\nKey: {kv[i][0]}")
    return u, "Corresponding value:", [kv[i][1]], "\n\nExtract the value corresponding"


def norm(s):
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def kilt(task, n, seed, L, tok):
    nm = {"kilt_nq": "nq-train-multikilt_1000_k3_dep6", "kilt_hotpotqa": "hotpotqa-train-multikilt_1000_k3_dep3"}[task]
    rows, pool = {}, {}
    for l in open(f"{HEL}/data/kilt/{nm}.jsonl"):
        x = json.loads(l); rows.setdefault(x["question"], x)
        for c in x["ctxs"] + x["hard_negative_ctxs"]:
            pool[c["text"]] = c
    pool = [pool[k] for k in sorted(pool)]
    qs = random.Random(seed).sample(sorted(rows), n + 60)[:]
    out = []
    pt = lambda c: f"Document (Title: {c['title']}): {c['text']}"  # noqa: E731
    avg = np.mean([ntok(tok, pt(c)) + 1 for c in pool[:400]])
    gold_n = 1 if task == "kilt_nq" else 2
    demos_n = 2
    for q in qs:
        if len(out) == n:
            break
        x, r = rows[q], random.Random(f"{seed}{q}")
        pos = x["positive_ctxs"][:gold_n]; ans = x["answers"]
        if len(pos) < gold_n:
            continue
        na = [norm(a) for a in ans]
        if any(a in ("yes", "no", "") for a in na):
            continue                       # yes / no answers: substring match is not informative
        if not any(a in norm(c["title"] + " " + c["text"]) for a in na for c in pos):
            continue
        gid = {c["text"] for c in pos}; clean = lambda c: c["text"] not in gid and not any(a in norm(c["title"] + " " + c["text"]) for a in na)  # noqa: E731
        neg = [c for c in x["hard_negative_ctxs"] if clean(c)]
        dq = r.sample([y for y in rows if y != q], demos_n)
        dem = "\n\n".join("\n\n".join(pt(c) for c in rows[y]["ctxs"]) + f"\n\nQuestion: {y}\nAnswer: {rows[y]['answers'][0]}" for y in dq) + "\n\n"
        k = int((L - 100 - ntok(tok, dem)) / avg)
        while len(neg) < k - gold_n:
            c = r.choice(pool)
            if clean(c) and c not in neg:
                neg.append(c)
        r.shuffle(neg)
        nd = 6 if task == "kilt_nq" else 3
        dep = (len(out) % nd) / (nd - 1)
        at = int(round(dep * len(neg)))
        if gold_n == 1:
            cs = neg[:at] + pos + neg[at:]
        else:
            cs = list(neg)
            for p, c in zip(sorted(r.sample(range(len(cs) + 1), 2), reverse=True), pos):
                cs.insert(p, c)
        while True:
            u = ("Use the given documents to write a concise and short answer to the question. Write your answer in the following format:\n"
                 f"Answer: [answer]\n\n{dem}" + "\n\n".join(pt(c) for c in cs) + f"\n\nQuestion: {q}")
            if ntok(tok, u) <= L - 40:
                break
            i = max(j for j, c in enumerate(cs) if c["text"] not in gid); cs.pop(i)
        out.append(dict(id=f"{task}|train|{hashlib.sha1(q.encode()).hexdigest()[:12]}", key=q, u=u, p="Answer:", gold=ans, mark="\n\nQuestion:"))
    assert len(out) == n, len(out)
    return out


def icl(task, n, seed, L, tok):
    from datasets import load_from_disk
    b = task == "icl_banking77"
    D = load_from_disk(f"{HEL}/hf_offline/" + ("PolyAI__banking77" if b else "clinc__clinc_oos__plus"))
    lf = "label" if b else "intent"; nl = 77 if b else 151
    tr = [(x["text"], x[lf]) for x in D["train"]]
    r0 = random.Random(seed)
    used = set(json.load(open(FRESH))[task])
    nk = lambda s: task.split("_")[1] + "|" + " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())  # noqa: E731
    qs, seen = [], set()
    src = tr if b else [(x["text"], x[lf]) for x in D["test"]]
    for t in r0.sample(src, len(src)):
        if nk(t[0]) not in used and t[1] not in seen:          # distinct labels until exhausted (HELMET balances)
            qs.append(t); seen.add(t[1])
        if len(qs) == n:
            break
    assert len(qs) == n
    qset = {q[0] for q in qs}; pool = [t for t in tr if t[0] not in qset]
    by = {}
    for t in pool:
        by.setdefault(t[1], []).append(t)

    def prompt(q, shots):
        r = random.Random(f"{seed}{q[0]}"); m = list(range(nl)); r.shuffle(m)
        rounds = -(-shots // len(by)); new = [[] for _ in range(rounds)]
        for v in by.values():
            idx = []
            while len(idx) < rounds:
                idx += r.sample(range(len(v)), min(rounds - len(idx), len(v)))
            for i, j in enumerate(idx):
                new[i].append(v[j])
        for x in new:
            r.shuffle(x)
        d = [y for x in new for y in x][:shots]
        u = ('Use the provided mapping from the text to label to assign a label to the text. Only output "label: {label}" and nothing else. \n\n'
             + "\n\n".join(f"{t}\nlabel: {m[y]}" for t, y in d) + f"\n\n{q[0]}")
        return u, str(m[q[1]])
    shots = {(True, 32768): 1450, (True, 131072): 5900, (False, 32768): 1750, (False, 131072): 7050}[(b, L)]  # HELMET's counts
    while ntok(tok, prompt(qs[0], shots)[0]) > L - 60:
        shots = int(shots * 0.98)
    out = []
    for q in qs:
        u, a = prompt(q, shots)
        out.append(dict(id=f"{task}|{'train' if b else 'test'}|{hashlib.sha1(q[0].encode()).hexdigest()[:12]}", key=q[0], u=u, p="label:",
                        gold=[a], mark=f"\n\n{q[0]}"))
    return out


def mrcr(n, seed, L, tok):
    import pandas as pd
    d = pd.concat([pd.read_parquet(MRCR % i) for i in (0, 1)], ignore_index=True).sort_values("n_chars", kind="stable")
    out = []
    for i, x in d[d.n_chars > L * 3].iterrows():
        msgs = json.loads(x.prompt)
        t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if ntok(tok, t) >= L:
            out.append((i, t, x))
        if len(out) == n:
            break
    cap = int(max(ntok(tok, x.answer) for _, _, x in out) * 1.15) + 32
    res = []
    for i, t, x in out:
        c = t.rfind("<|im_start|>user\n")
        res.append(dict(id=f"mrcr8|{i}", key=str(i), ctx=t[:c], q=t[c:], gold=[x.answer], rnd=x.random_string_to_prepend, cap=cap,
                        msg_index=int(x.desired_msg_index)))
    return res


def build(task, L, n, tok, smoke=False):
    seed = 83000 + TASKS.index(task) * 10 + (1 if L > 40000 else 0) + (5000 if smoke else 0)
    if task == "mrcr":
        its = mrcr(n, seed, L, tok)
    elif task.startswith("kilt"):
        its = kilt(task, n, seed, L, tok)
    elif task.startswith("icl"):
        its = icl(task, n, seed, L, tok)
    else:
        mk = dict(mk3=mk3, mv=mv, vt=vt, cwe=cwe, fwe=fwe_factory(L), json_kv=json_kv)[task]
        size = fit(tok, mk, L, CAPS[task], max(60, L // 60))
        its = []
        for i in range(n):
            r = random.Random(seed * 1000 + i); s = size
            while True:
                st = r.getstate()
                a = mk(r, s, (i % 6) / 5) if task == "json_kv" else mk(r, s)
                if ntok(tok, a[0]) + CAPS[task] <= L:
                    break
                r.setstate(st); s = int(s * 0.995)
            its.append(dict(id=f"{task}|s{seed}|{i}", key=f"{seed}-{i}", u=a[0], p=a[1], gold=a[2], mark=a[3]))
    for x in its:
        if "ctx" not in x:
            t = chat(tok, x["u"], x["p"]); c = t.rfind(x["mark"]); assert c > 0, x["id"]
            x["ctx"], x["q"] = t[:c], t[c:]; x["cap"] = CAPS[task]; del x["u"]
        x["ctx_ids"] = tok(x["ctx"], add_special_tokens=False).input_ids
        x["q_ids"] = tok(x["q"], add_special_tokens=False).input_ids
        x["sha"] = hashlib.sha256(json.dumps([x["ctx_ids"], x["q_ids"]]).encode()).hexdigest()[:16]
        x["nl"] = task in NL; x["task"] = task; x["L"] = L
        x["gold_first"] = tok(x["gold"][0] if task == "mrcr" else " " + x["gold"][0], add_special_tokens=False).input_ids[0]
    return its


def parse_output(output, prefix="Answer:"):           # HELMET utils.parse_output, verbatim
    def ls(s, sub):
        return re.sub(f"^{re.escape(sub)}", "", s, flags=re.IGNORECASE)
    for pat in [re.compile(f"(?:{prefix})(.*)(?:\n|$)", flags=re.IGNORECASE), re.compile(r"(?:^)(.*)(?:\n|$)")]:
        m = pat.search(output)
        if m is not None:
            return ls(m[1].strip(), prefix).strip()


def score(task, text, it):
    g = it["gold"]
    if task in RULER:                                   # RULER string_match_all / HELMET ruler_recall
        return sum(a.lower() in text.lower() for a in g) / len(g)
    if task.startswith("icl"):                          # HELMET: exact match of the parsed label
        return float(norm(parse_output(text, "label:") or "") == norm(g[0]))
    if task == "json_kv" or task.startswith("kilt"):    # HELMET: substring exact match
        p = parse_output(text, "corresponding value:" if task == "json_kv" else "Answer:") or ""
        return float(any(norm(a) in norm(t) for a in g for t in (text, p)))
    if not text.startswith(it["rnd"]):                  # MRCR official
        return 0.0
    return difflib.SequenceMatcher(None, text.removeprefix(it["rnd"]), g[0].removeprefix(it["rnd"])).ratio()
