"""
TASK 1 — Fix Phase 4 synthesis bug
===================================
Problem:  LLaMA-3.1-8B says UNKNOWN too aggressively.
          Synthesiser prompt is too abstractive.
          EKA disabled due to token limits.
Fix:      Switch to Qwen-2.5-7B-Instruct (better instruction following).
          Make synthesiser prompt extractive ("best guess, not unknown").
          Re-run on 200 HotpotQA dev questions.
Expected: EM jumps from 8.4 → 35-50.
Run:      python task1_fix_phase4.py
"""

import json, os, time, re, string, sys
from collections import Counter
from tqdm import tqdm
from groq import Groq

# ── CONFIG ──────────────────────────────────────────────────────────
MODEL        = "qwen2-72b-instruct"   # Groq-hosted, far better than llama-8b
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
DATA_PATH    = "data/hotpotqa/dev_1k.json"
OUTPUT_PATH  = "results/task1_fixed_agent.json"
CKPT_PATH    = "results/task1_checkpoint.json"
N_QUESTIONS  = 200
TOP_K        = 5

client = Groq(api_key=GROQ_API_KEY)

# ── EVAL UTILS ───────────────────────────────────────────────────────
def normalize(s):
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    return ' '.join(s.split())

def em(pred, gold): return float(normalize(pred) == normalize(gold))

def f1(pred, gold):
    p_tok = normalize(pred).split()
    g_tok = normalize(gold).split()
    common = Counter(p_tok) & Counter(g_tok)
    n = sum(common.values())
    if not n: return 0.0
    prec = n / len(p_tok); rec = n / len(g_tok)
    return 2 * prec * rec / (prec + rec)

# ── EMBEDDING + FAISS ────────────────────────────────────────────────
def build_index(corpus):
    from sentence_transformers import SentenceTransformer
    import faiss, numpy as np
    print("Building FAISS index...")
    emb = SentenceTransformer("BAAI/bge-base-en-v1.5")
    texts = [f"{d['title']} {d['text']}" for d in corpus]
    vecs  = emb.encode(texts, batch_size=128, normalize_embeddings=True,
                       show_progress_bar=True)
    idx   = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs.astype("float32"))
    return idx, vecs, emb

def retrieve(question, idx, corpus, emb, top_k=TOP_K):
    import numpy as np
    qv = emb.encode([question], normalize_embeddings=True).astype("float32")
    _, ids = idx.search(qv, top_k)
    return [corpus[i] for i in ids[0]]

# ── LLM CALLS ────────────────────────────────────────────────────────
def llm(prompt, max_tokens=80, retries=4):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=max_tokens
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            wait = 2 ** attempt * 5
            print(f"  Retry {attempt+1}/{retries} after {wait}s: {e}")
            time.sleep(wait)
    return "UNKNOWN"

# ── DECOMPOSER ───────────────────────────────────────────────────────
DECOMPOSE_PROMPT = """Break this 2-hop question into exactly 2 sub-questions.
Return ONLY valid JSON, no markdown:
{{
  "sub_questions": [
    {{"id": 1, "question": "...", "domain": "general", "depends_on": []}},
    {{"id": 2, "question": "...", "domain": "general", "depends_on": [1]}}
  ]
}}

Question: {q}"""

def decompose(question):
    raw = llm(DECOMPOSE_PROMPT.format(q=question), max_tokens=300)
    raw = re.sub(r'```json|```', '', raw).strip()
    try:
        data = json.loads(raw)
        sqs  = data.get("sub_questions", [])[:3]  # hard cap at 3
        if not sqs:
            raise ValueError("empty")
        return sqs
    except:
        # fallback: single sub-question = original question
        return [{"id": 1, "question": question,
                 "domain": "general", "depends_on": []}]

# ── ANSWER SUB-QUESTION ──────────────────────────────────────────────
HOP_PROMPT = """Answer the sub-question using ONLY the context below.
Give a SHORT answer (1-5 words). Do NOT say 'unknown' — give your best guess.
Previous answers: {prev}

Context:
{ctx}

Sub-question: {q}
Answer (1-5 words):"""

def answer_hop(sub_q, passages, prev_answers):
    ctx  = "\n".join(f"[{i+1}] {p['title']}: {p['text'][:300]}"
                     for i, p in enumerate(passages))
    prev = "; ".join(f"Q{k}: {v}" for k, v in prev_answers.items()) or "none"
    return llm(HOP_PROMPT.format(q=sub_q, ctx=ctx, prev=prev), max_tokens=40)

# ── SYNTHESISER (THE FIX) ────────────────────────────────────────────
# KEY CHANGE: "best guess, never say unknown, extract the answer"
SYNTH_PROMPT = """You have completed a multi-hop reasoning chain.
Extract the FINAL answer to the original question.
Answer in 1-5 words. NEVER say 'unknown' — always give your best guess.

Original question: {q}

Reasoning chain:
{trace}

Final answer (1-5 words, your best guess):"""

def synthesise(question, hop_trace):
    trace = "\n".join(
        f"Step {h['hop']}: {h['sub_q']} → {h['answer']}"
        for h in hop_trace
    )
    return llm(SYNTH_PROMPT.format(q=question, trace=trace), max_tokens=30)

# ── CORPUS BUILDER ───────────────────────────────────────────────────
def build_corpus(data):
    docs = {}
    for item in data:
        ctx = item.get("context", {})
        for title, sents in zip(ctx.get("title", []),
                                ctx.get("sentences", [])):
            text = " ".join(sents)
            if title not in docs:
                docs[title] = {"title": title, "text": text}
    return list(docs.values())

# ── MAIN ─────────────────────────────────────────────────────────────
def main():
    os.makedirs("results", exist_ok=True)

    with open(DATA_PATH) as f:
        data = json.load(f)[:N_QUESTIONS]

    corpus = build_corpus(data)
    print(f"Corpus: {len(corpus)} passages")

    idx, _, emb = build_index(corpus)

    # resume from checkpoint
    done = {}
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            done = {d["id"]: d for d in json.load(f)}
        print(f"Resuming from checkpoint: {len(done)} done")

    results = list(done.values())
    em_scores, f1_scores = [], []

    for item in tqdm(data, desc="Task1 Fixed Agent"):
        qid = item.get("id", item["question"][:30])
        if qid in done:
            em_scores.append(done[qid]["em"])
            f1_scores.append(done[qid]["f1"])
            continue

        question = item["question"]
        gold     = item["answer"]

        # Step 1: decompose
        sub_questions = decompose(question)

        # Step 2: execute hops
        hop_trace    = []
        prev_answers = {}

        for sq in sub_questions:
            passages = retrieve(question + " " + sq["question"],
                                idx, corpus, emb)
            ans      = answer_hop(sq["question"], passages, prev_answers)
            prev_answers[sq["id"]] = ans
            hop_trace.append({
                "hop":   sq["id"],
                "sub_q": sq["question"],
                "answer": ans,
                "evidence": [p["title"] for p in passages[:2]]
            })

        # Step 3: synthesise (THE KEY FIX — extractive prompt + Qwen)
        final = synthesise(question, hop_trace)

        em_s = em(final, gold)
        f1_s = f1(final, gold)
        em_scores.append(em_s)
        f1_scores.append(f1_s)

        row = {
            "id": qid, "question": question,
            "prediction": final, "gold": gold,
            "em": em_s, "f1": f1_s,
            "hop_trace": hop_trace
        }
        results.append(row)
        done[qid] = row

        # checkpoint every 25
        if len(results) % 25 == 0:
            with open(CKPT_PATH, "w") as f:
                json.dump(results, f)

        time.sleep(0.3)

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    n  = len(em_scores)
    em_final = round(100 * sum(em_scores) / n, 2)
    f1_final = round(100 * sum(f1_scores) / n, 2)

    summary = {
        "task": "Task 1 — Fixed Phase 4",
        "model": MODEL,
        "n": n,
        "EM": em_final,
        "F1": f1_final,
        "vs_naive_rag_EM": 16.6,
        "improvement": round(em_final - 16.6, 2)
    }

    print("\n" + "="*55)
    print("TASK 1 RESULTS — FIXED PHASE 4")
    print("="*55)
    print(json.dumps(summary, indent=2))
    print("\nAcceptance gate: EM > 16.6 (beat naive RAG)")
    print(f"Status: {'PASS' if em_final > 16.6 else 'STILL INVESTIGATING'}")

    with open("results/task1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
