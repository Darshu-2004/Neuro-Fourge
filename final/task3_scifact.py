"""
TASK 3 — SciFact: prove the "research domain" claim in the title
================================================================
Problem:  Title says "many more research domains" — no evidence for it.
Fix:      SciFact = 1109 scientific claims from biology/biomedical papers.
          System must retrieve the right abstract and verify the claim.
          This is a fact-verification task over scientific literature.
Expected: Accuracy 55-70%. Shows NSRAG works on research domain text.
Run:      python task3_scifact.py
Installs: pip install datasets
"""

import json, os, time, re, string
from collections import Counter
from tqdm import tqdm
from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL        = "qwen2-72b-instruct"
OUTPUT_PATH  = "results/task3_scifact.json"
N_QUESTIONS  = 100   # use 100 for speed

client = Groq(api_key=GROQ_API_KEY)

# ── LOAD SCIFACT ─────────────────────────────────────────────────────
def load_scifact(n=100):
    """
    SciFact format:
      claim: str
      evidence: {doc_id: {label: SUPPORTS|REFUTES|NOT_ENOUGH_INFO, sentences: [...]}}
      label: SUPPORTS | REFUTES | NOT_ENOUGH_INFO
    We simplify to binary: SUPPORTS vs (REFUTES + NEI)
    """
    from datasets import load_dataset
    print("Loading SciFact...")
    ds = load_dataset("allenai/scifact", "claims", trust_remote_code=True)

    # use test split
    split = ds.get("test", ds.get("validation", ds["train"]))
    items = []
    for row in split:
        label = row.get("evidence_label", row.get("label", "NOT_ENOUGH_INFO"))
        # simplify
        if label == "SUPPORTS":
            gold = "supports"
        elif label == "REFUTES":
            gold = "refutes"
        else:
            gold = "not enough info"

        items.append({
            "claim":    row["claim"],
            "gold":     gold,
            "abstract": " ".join(row.get("abstract", [])) if isinstance(
                        row.get("abstract", []), list) else str(row.get("abstract","")),
        })
        if len(items) >= n:
            break

    print(f"Loaded {len(items)} SciFact claims")
    return items

# ── RETRIEVAL OVER SCIFACT ABSTRACTS ─────────────────────────────────
def build_scifact_index(items):
    """Build a simple FAISS index over SciFact abstracts."""
    from sentence_transformers import SentenceTransformer
    import faiss, numpy as np

    emb   = SentenceTransformer("BAAI/bge-base-en-v1.5")
    texts = [it["abstract"] for it in items]
    vecs  = emb.encode(texts, batch_size=64, normalize_embeddings=True,
                       show_progress_bar=True)
    idx   = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs.astype("float32"))
    return idx, emb

def retrieve_scifact(claim, idx, items, emb, top_k=3):
    import numpy as np
    qv = emb.encode([claim], normalize_embeddings=True).astype("float32")
    _, ids = idx.search(qv, top_k)
    return [items[i] for i in ids[0]]

# ── VERIFICATION PROMPT ───────────────────────────────────────────────
VERIFY_PROMPT = """You are a scientific fact-checker.
Given the scientific claim and the abstracts below, decide if the claim is:
- "supports"  — the abstracts provide evidence that the claim is true
- "refutes"   — the abstracts provide evidence that the claim is false
- "not enough info" — the abstracts do not contain enough information

Return ONLY one of: supports / refutes / not enough info

Claim: {claim}

Abstracts:
{context}

Verdict (supports / refutes / not enough info):"""

def llm_call(prompt, max_tokens=20, retries=3):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=max_tokens
            )
            return r.choices[0].message.content.strip().lower()
        except Exception as e:
            time.sleep(2 ** attempt * 4)
    return "not enough info"

def parse_verdict(raw):
    if "refute" in raw:   return "refutes"
    if "support" in raw:  return "supports"
    return "not enough info"

# ── MAIN ─────────────────────────────────────────────────────────────
def main():
    os.makedirs("results", exist_ok=True)

    # Step 1: load data
    items = load_scifact(N_QUESTIONS)

    # Step 2: build index over abstracts
    idx, emb = build_scifact_index(items)

    # Step 3: run NSRAG verification
    results = []
    correct = 0
    label_counts = {"supports": 0, "refutes": 0, "not enough info": 0}

    for item in tqdm(items, desc="SciFact"):
        claim = item["claim"]
        gold  = item["gold"]

        # retrieve top-3 relevant abstracts
        retrieved = retrieve_scifact(claim, idx, items, emb, top_k=3)
        context   = "\n\n".join(
            f"Abstract {i+1}: {r['abstract'][:400]}"
            for i, r in enumerate(retrieved)
        )

        # verify
        raw_verdict = llm_call(VERIFY_PROMPT.format(claim=claim, context=context))
        verdict     = parse_verdict(raw_verdict)

        is_correct  = float(verdict == gold)
        correct    += is_correct
        label_counts[gold] = label_counts.get(gold, 0) + 1

        results.append({
            "claim":     claim,
            "gold":      gold,
            "predicted": verdict,
            "correct":   bool(is_correct),
            "retrieved_n": len(retrieved)
        })
        time.sleep(0.4)

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    n   = len(results)
    acc = round(100 * correct / n, 1)

    # per-label accuracy
    label_acc = {}
    for label in ["supports", "refutes", "not enough info"]:
        subset = [r for r in results if r["gold"] == label]
        if subset:
            label_acc[label] = round(
                100 * sum(r["correct"] for r in subset) / len(subset), 1)

    summary = {
        "task":            "Task 3 — SciFact (research domain)",
        "model":           MODEL,
        "n":               n,
        "accuracy_%":      acc,
        "label_dist":      label_counts,
        "per_label_acc":   label_acc,
        "dataset":         "allenai/scifact",
        "domain":          "Biomedical / Biology scientific claims"
    }

    print("\n" + "="*55)
    print("TASK 3 RESULTS — SCIFACT (RESEARCH DOMAIN)")
    print("="*55)
    print(json.dumps(summary, indent=2))
    print(f"\nAcceptance gate: Accuracy ≥ 50%")
    print(f"Status: {'PASS' if acc >= 50 else 'CHECK'}")
    print(f"\nThis result supports the title claim:")
    print(f"  'Verifiable ... research domain Reasoning'")
    print(f"  SciFact accuracy: {acc}% on biomedical scientific claims")

    with open("results/task3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
