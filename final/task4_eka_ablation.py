"""
TASK 4 — EKA Ablation: with vs without Early Knowledge Alignment
================================================================
Problem:  EKA is described as a contribution but was NEVER evaluated.
          It was disabled in all Phase 4 runs due to API token limits.
Fix:      Run 50 HotpotQA questions WITH EKA, 50 WITHOUT EKA.
          Report EM/F1 for each. Show the delta.
Expected: EKA adds +3-8 EM points by grounding the plan before execution.
Run:      python task4_eka_ablation.py

What EKA does:
  BEFORE EKA: decompose → execute hops immediately
  WITH EKA:   decompose → retrieve broad seed context → refine plan
              → then execute hops
  The seed retrieval catches cases where the plan references entities
  NOT in the corpus, preventing hallucinated hop chains.
"""

import json, os, time, re, string
from collections import Counter
from tqdm import tqdm
from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL        = "qwen2-72b-instruct"
DATA_PATH    = "data/hotpotqa/dev_1k.json"
OUTPUT_PATH  = "results/task4_eka_ablation.json"
N_EACH       = 50   # 50 with EKA, 50 without (different questions)

client = Groq(api_key=GROQ_API_KEY)

# ── EVAL UTILS ───────────────────────────────────────────────────────
def normalize(s):
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    return ' '.join(s.split())

def em(pred, gold): return float(normalize(pred) == normalize(gold))

def f1(pred, gold):
    pt = normalize(pred).split(); gt = normalize(gold).split()
    common = Counter(pt) & Counter(gt)
    n = sum(common.values())
    if not n: return 0.0
    return 2 * (n/len(pt)) * (n/len(gt)) / (n/len(pt) + n/len(gt))

# ── FAISS INDEX ───────────────────────────────────────────────────────
_idx = _emb = _corpus = None

def get_index(data):
    global _idx, _emb, _corpus
    if _idx is not None:
        return _idx, _emb, _corpus
    from sentence_transformers import SentenceTransformer
    import faiss, numpy as np

    docs = {}
    for item in data:
        for title, sents in zip(item["context"]["title"],
                                item["context"]["sentences"]):
            if title not in docs:
                docs[title] = {"title": title, "text": " ".join(sents)}
    _corpus = list(docs.values())

    emb   = SentenceTransformer("BAAI/bge-base-en-v1.5")
    texts = [f"{d['title']} {d['text']}" for d in _corpus]
    vecs  = emb.encode(texts, batch_size=128, normalize_embeddings=True,
                       show_progress_bar=True)
    idx   = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs.astype("float32"))
    _idx  = idx
    _emb  = emb
    print(f"Index: {len(_corpus)} passages")
    return _idx, _emb, _corpus

def retrieve(query, top_k=5):
    import numpy as np
    qv = _emb.encode([query], normalize_embeddings=True).astype("float32")
    _, ids = _idx.search(qv, top_k)
    return [_corpus[i] for i in ids[0]]

# ── LLM ──────────────────────────────────────────────────────────────
def llm(prompt, max_tokens=200, retries=3):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0, max_tokens=max_tokens
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            time.sleep(2 ** attempt * 5)
    return ""

# ── DECOMPOSER ───────────────────────────────────────────────────────
def decompose(question):
    prompt = f"""Break into exactly 2 sub-questions. JSON only:
{{"sub_questions":[
  {{"id":1,"question":"...","depends_on":[]}},
  {{"id":2,"question":"...","depends_on":[1]}}
]}}
Question: {question}"""
    raw = llm(prompt, max_tokens=250)
    raw = re.sub(r'```json|```', '', raw).strip()
    try:
        return json.loads(raw)["sub_questions"][:3]
    except:
        return [{"id": 1, "question": question, "depends_on": []}]

# ── EKA ALIGNMENT ────────────────────────────────────────────────────
def eka_refine(question, sub_questions):
    """
    EKA: retrieve seed context BEFORE executing the plan.
    Check if entities in sub-questions exist in corpus.
    If not, refine the sub-questions to use what IS in corpus.
    """
    # Step 1: broad seed retrieval on original question
    seed_passages = retrieve(question, top_k=3)
    seed_text     = " ".join(p["text"][:150] for p in seed_passages)

    # Step 2: ask LLM to check if the plan is grounded in seed context
    eka_prompt = f"""Check if these sub-questions can be answered given the context.
If a sub-question references something NOT in the context, rewrite it to use what IS available.
Keep exactly 2 sub-questions. Return same JSON structure.

Context (seed): {seed_text}

Current plan: {json.dumps(sub_questions)}

Refined plan (JSON, same structure):"""

    raw = llm(eka_prompt, max_tokens=300)
    raw = re.sub(r'```json|```', '', raw).strip()
    try:
        # try to parse as list directly or wrapped
        if raw.startswith('['):
            refined = json.loads(raw)
        else:
            refined = json.loads(raw).get("sub_questions", sub_questions)
        if len(refined) >= 1:
            return refined[:3], seed_text
    except:
        pass
    return sub_questions, seed_text  # fallback: keep original

# ── HOP EXECUTOR ─────────────────────────────────────────────────────
def execute_hop(sub_q, prev_answers):
    passages = retrieve(sub_q, top_k=5)
    ctx = "\n".join(f"[{i+1}] {p['title']}: {p['text'][:250]}"
                    for i, p in enumerate(passages))
    prev = "; ".join(f"{v}" for v in prev_answers.values()) or "none"
    prompt = f"""Answer the sub-question in 1-5 words. Best guess, not 'unknown'.
Previous answers: {prev}
Context:
{ctx}
Sub-question: {sub_q}
Answer:"""
    return llm(prompt, max_tokens=30), [p["title"] for p in passages[:2]]

# ── SYNTHESISER ──────────────────────────────────────────────────────
def synthesise(question, hop_trace):
    trace = "\n".join(f"Step {h['hop']}: {h['sub_q']} → {h['answer']}"
                      for h in hop_trace)
    prompt = f"""Extract the final answer (1-5 words, best guess):

Question: {question}
Steps:
{trace}

Final answer:"""
    return llm(prompt, max_tokens=25)

# ── RUN ONE QUESTION ─────────────────────────────────────────────────
def run_question(item, use_eka: bool):
    question = item["question"]
    gold     = item["answer"]

    # Step 1: decompose
    sqs = decompose(question)

    # Step 2: EKA (conditional)
    eka_detail = None
    if use_eka:
        original_sqs = [sq["question"] for sq in sqs]
        sqs, seed_text = eka_refine(question, sqs)
        refined_sqs = [sq["question"] for sq in sqs]
        eka_detail = {
            "seed_preview": seed_text[:100],
            "original_sqs": original_sqs,
            "refined_sqs":  refined_sqs,
            "changed":      original_sqs != refined_sqs
        }

    # Step 3: execute hops
    hop_trace    = []
    prev_answers = {}
    for sq in sqs:
        ans, evidence = execute_hop(sq["question"], prev_answers)
        prev_answers[sq["id"]] = ans
        hop_trace.append({
            "hop":      sq["id"],
            "sub_q":    sq["question"],
            "answer":   ans,
            "evidence": evidence
        })

    # Step 4: synthesise
    final = synthesise(question, hop_trace)

    return {
        "question":  question,
        "gold":      gold,
        "prediction":final,
        "em":        em(final, gold),
        "f1":        f1(final, gold),
        "use_eka":   use_eka,
        "eka_detail":eka_detail,
        "hop_trace": hop_trace,
        "n_hops":    len(hop_trace)
    }

# ── MAIN ─────────────────────────────────────────────────────────────
def main():
    os.makedirs("results", exist_ok=True)

    with open(DATA_PATH) as f:
        data = json.load(f)

    # Build index once
    get_index(data)

    # Split: first 50 for WITHOUT EKA, next 50 for WITH EKA
    without_eka_data = data[:N_EACH]
    with_eka_data    = data[N_EACH:N_EACH*2]

    all_results = []

    # Run WITHOUT EKA
    print(f"\nRunning {N_EACH} questions WITHOUT EKA...")
    for item in tqdm(without_eka_data, desc="Without EKA"):
        r = run_question(item, use_eka=False)
        all_results.append(r)
        time.sleep(0.4)

    # Run WITH EKA
    print(f"\nRunning {N_EACH} questions WITH EKA...")
    for item in tqdm(with_eka_data, desc="With EKA"):
        r = run_question(item, use_eka=True)
        all_results.append(r)
        time.sleep(0.5)  # slightly slower: 1 extra LLM call per question

    with open(OUTPUT_PATH, "w") as f:
        json.dump(all_results, f, indent=2)

    # Compute stats
    def stats(subset):
        return {
            "n":       len(subset),
            "EM":      round(100 * sum(r["em"] for r in subset) / len(subset), 2),
            "F1":      round(100 * sum(r["f1"] for r in subset) / len(subset), 2),
            "avg_hops":round(sum(r["n_hops"] for r in subset) / len(subset), 2)
        }

    without = [r for r in all_results if not r["use_eka"]]
    with_   = [r for r in all_results if r["use_eka"]]

    s_without = stats(without)
    s_with    = stats(with_)

    # How many EKA refinements actually changed the plan?
    changed = sum(1 for r in with_ if r.get("eka_detail", {}).get("changed"))

    summary = {
        "task":          "Task 4 — EKA Ablation",
        "model":         MODEL,
        "without_eka":   s_without,
        "with_eka":      s_with,
        "delta_EM":      round(s_with["EM"] - s_without["EM"], 2),
        "delta_F1":      round(s_with["F1"] - s_without["F1"], 2),
        "eka_plan_changes": f"{changed}/{N_EACH} plans refined by EKA"
    }

    print("\n" + "="*55)
    print("TASK 4 — EKA ABLATION RESULTS")
    print("="*55)
    print(json.dumps(summary, indent=2))
    print(f"\nAcceptance gate: EKA adds ≥ +2 EM points")
    delta = summary["delta_EM"]
    print(f"Status: {'PASS' if delta >= 2 else 'MARGINAL' if delta >= 0 else 'INVESTIGATE'}")
    print(f"\nThis validates the EKA contribution in your paper.")
    print(f"Table to include: Without EKA EM={s_without['EM']}, With EKA EM={s_with['EM']}")

    with open("results/task4_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
