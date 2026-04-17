"""
TASK 5 — MuSiQue + 2WikiMultiHop: multi-benchmark comparison
=============================================================
Problem:  Only HotpotQA evaluated. No multi-benchmark comparison table.
Fix:      Run NSRAG on 200 MuSiQue + 200 2WikiMultiHop dev questions.
Expected: MuSiQue EM 20-35 (harder than HotpotQA, 2-4 hop).
          2Wiki EM 25-40 (different question types).
Run:      python task5_multibench.py
"""

import json, os, time, re, string
from collections import Counter
from tqdm import tqdm
from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL        = "qwen2-72b-instruct"
N_EACH       = 200

client = Groq(api_key=GROQ_API_KEY)

# ── EVAL ─────────────────────────────────────────────────────────────
def normalize(s):
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    return ' '.join(s.split())

def em(pred, golds):
    if isinstance(golds, str): golds = [golds]
    return float(any(normalize(pred) == normalize(g) for g in golds))

def f1(pred, golds):
    if isinstance(golds, str): golds = [golds]
    def _f1(p, g):
        pt = normalize(p).split(); gt = normalize(g).split()
        common = Counter(pt) & Counter(gt)
        n = sum(common.values())
        if not n: return 0.0
        return 2*(n/len(pt))*(n/len(gt))/(n/len(pt)+n/len(gt))
    return max(_f1(pred, g) for g in golds)

# ── LLM ──────────────────────────────────────────────────────────────
def llm(prompt, max_tokens=60, retries=3):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role":"user","content":prompt}],
                temperature=0, max_tokens=max_tokens
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            time.sleep(2**attempt*5)
    return ""

# ── INDEX ─────────────────────────────────────────────────────────────
def build_index(data, dataset_name):
    from sentence_transformers import SentenceTransformer
    import faiss, numpy as np

    docs = {}
    for item in data:
        # MuSiQue and 2Wiki both have 'context' or 'paragraphs' field
        ctx = item.get("context", item.get("paragraphs", []))
        if isinstance(ctx, list):
            for para in ctx:
                if isinstance(para, dict):
                    title = para.get("title", para.get("idx", str(len(docs))))
                    text  = para.get("paragraph_text",
                            para.get("sentences", [""])[0] if isinstance(
                            para.get("sentences"), list) else "")
                else:
                    title = str(len(docs)); text = str(para)
                if title not in docs:
                    docs[title] = {"title": title, "text": text}
        elif isinstance(ctx, dict):
            for title, sents in zip(ctx.get("title",[]), ctx.get("sentences",[])):
                text = " ".join(sents) if isinstance(sents, list) else sents
                if title not in docs:
                    docs[title] = {"title": title, "text": text}

    corpus = list(docs.values())
    if not corpus:
        print(f"WARNING: empty corpus for {dataset_name}")
        return None, None, []

    print(f"{dataset_name} corpus: {len(corpus)} passages")
    emb   = SentenceTransformer("BAAI/bge-base-en-v1.5")
    texts = [f"{d['title']} {d['text'][:300]}" for d in corpus]
    vecs  = emb.encode(texts, batch_size=128, normalize_embeddings=True,
                       show_progress_bar=True)
    idx   = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs.astype("float32"))
    return idx, emb, corpus

def retrieve(q, idx, corpus, emb, top_k=5):
    import numpy as np
    if idx is None: return []
    qv = emb.encode([q], normalize_embeddings=True).astype("float32")
    _, ids = idx.search(qv, top_k)
    return [corpus[i] for i in ids[0] if i < len(corpus)]

# ── MULTI-HOP AGENT ──────────────────────────────────────────────────
def decompose(question, n_hops=2):
    n = min(n_hops, 4)
    prompt = f"""Break into {n} atomic sub-questions. JSON only, no markdown:
{{"sub_questions":[{{"id":1,"question":"...","depends_on":[]}},{{"id":2,"question":"...","depends_on":[1]}}]}}
Question: {question}"""
    raw = re.sub(r'```json|```','', llm(prompt, max_tokens=300)).strip()
    try:
        return json.loads(raw)["sub_questions"][:n+1]
    except:
        return [{"id":1,"question":question,"depends_on":[]}]

def answer_hop(sub_q, passages, prev):
    ctx  = "\n".join(f"[{i+1}] {p['title']}: {p['text'][:200]}"
                     for i,p in enumerate(passages))
    prev_str = "; ".join(str(v) for v in prev.values()) or "none"
    prompt = f"""Answer in 1-5 words. Best guess, never say unknown.
Previous: {prev_str}
Context:
{ctx}
Question: {sub_q}
Answer:"""
    return llm(prompt, max_tokens=25)

def synthesise(question, trace):
    t = "\n".join(f"Step {h['hop']}: {h['sub_q']} → {h['answer']}"
                  for h in trace)
    prompt = f"""Final answer (1-5 words, best guess):
Original: {question}
Steps:
{t}
Answer:"""
    return llm(prompt, max_tokens=20)

def run_one(item, dataset_name, idx, corpus, emb):
    question = item["question"]

    # Get gold answers — format differs by dataset
    if dataset_name == "musique":
        gold = [item.get("answer", "")]
        # MuSiQue also has answer_aliases
        gold += item.get("answer_aliases", [])
    else:  # 2wiki
        gold = [item.get("answer", "")]

    # Estimate hop count from dataset
    n_hops = len(item.get("question_decomposition",
               item.get("supporting_facts", {}).get("title", ["",""])))) \
             if hasattr(item.get("question_decomposition",
             item.get("supporting_facts",{})), "__len__") else 2
    n_hops = max(2, min(n_hops, 4))

    sqs          = decompose(question, n_hops)
    hop_trace    = []
    prev_answers = {}

    for sq in sqs:
        passages = retrieve(question + " " + sq["question"],
                            idx, corpus, emb)
        ans      = answer_hop(sq["question"], passages, prev_answers)
        prev_answers[sq["id"]] = ans
        hop_trace.append({
            "hop":    sq["id"],
            "sub_q":  sq["question"],
            "answer": ans
        })

    final = synthesise(question, hop_trace)

    return {
        "question":   question,
        "gold":       gold,
        "prediction": final,
        "em":         em(final, gold),
        "f1":         f1(final, gold),
        "n_hops":     len(hop_trace),
        "dataset":    dataset_name
    }

# ── LOAD DATASETS ────────────────────────────────────────────────────
def load_musique(n=200):
    path = "data/musique/dev_1k.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)[:n]
    # try HuggingFace
    from datasets import load_dataset
    ds = load_dataset("alakahanar/musique", trust_remote_code=True)
    data = list(ds.get("validation", ds["train"]))[:n]
    os.makedirs("data/musique", exist_ok=True)
    with open(path, "w") as f: json.dump(data, f)
    return data

def load_2wiki(n=200):
    path = "data/2wikimultihop/dev_1k.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)[:n]
    from datasets import load_dataset
    ds = load_dataset("voidful/2wikimultihopqa", trust_remote_code=True)
    data = list(ds.get("validation", ds["train"]))[:n]
    os.makedirs("data/2wikimultihop", exist_ok=True)
    with open(path, "w") as f: json.dump(data, f)
    return data

# ── MAIN ─────────────────────────────────────────────────────────────
def main():
    os.makedirs("results", exist_ok=True)
    all_results = []

    for dataset_name, loader in [("musique", load_musique),
                                  ("2wiki",   load_2wiki)]:
        print(f"\n{'='*55}")
        print(f"Running {dataset_name.upper()} ({N_EACH} questions)")
        print('='*55)

        data = loader(N_EACH)
        print(f"Loaded {len(data)} questions")

        idx, emb, corpus = build_index(data, dataset_name)
        ckpt_path = f"results/task5_{dataset_name}_ckpt.json"

        done = {}
        if os.path.exists(ckpt_path):
            with open(ckpt_path) as f:
                done = {r["question"]: r for r in json.load(f)}
            print(f"Resuming: {len(done)} done")

        ds_results = list(done.values())

        for item in tqdm(data, desc=dataset_name):
            q = item["question"]
            if q in done:
                all_results.append(done[q])
                continue

            r = run_one(item, dataset_name, idx, corpus, emb)
            ds_results.append(r)
            all_results.append(r)
            done[q] = r

            if len(ds_results) % 25 == 0:
                with open(ckpt_path, "w") as f:
                    json.dump(ds_results, f)

            time.sleep(0.4)

        # final checkpoint
        with open(ckpt_path, "w") as f:
            json.dump(ds_results, f)

        # per-dataset stats
        n   = len(ds_results)
        em_ = round(100*sum(r["em"] for r in ds_results)/n, 2)
        f1_ = round(100*sum(r["f1"] for r in ds_results)/n, 2)
        ah  = round(sum(r["n_hops"] for r in ds_results)/n, 2)
        print(f"\n{dataset_name}: EM={em_} F1={f1_} AvgHops={ah}")

    # Full comparison table
    summary = {}
    for ds in ["musique", "2wiki"]:
        subset = [r for r in all_results if r["dataset"] == ds]
        if subset:
            n = len(subset)
            summary[ds] = {
                "n":       n,
                "EM":      round(100*sum(r["em"] for r in subset)/n, 2),
                "F1":      round(100*sum(r["f1"] for r in subset)/n, 2),
                "avg_hops":round(sum(r["n_hops"] for r in subset)/n, 2)
            }

    # Add HotpotQA from Phase 1 for the full table
    summary["hotpotqa_naive"] = {"EM": 16.6, "F1": 35.32, "n": 1000}

    print("\n" + "="*65)
    print("TASK 5 — MULTI-BENCHMARK RESULTS (NSRAG)")
    print("="*65)
    print(f"{'Benchmark':<20} {'EM':>6} {'F1':>6} {'n':>6}")
    print("-"*65)
    for ds, s in summary.items():
        print(f"{ds:<20} {str(s.get('EM','—')):>6} {str(s.get('F1','—')):>6} {str(s.get('n','—')):>6}")
    print("="*65)

    with open("results/task5_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open("results/task5_all.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\nThis gives you the multi-benchmark comparison table for your paper.")

if __name__ == "__main__":
    main()
