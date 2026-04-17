"""Task A — Re-run Phase 4 on 200 HotpotQA questions with fixed synthesizer."""
import sys, json, os, time
sys.path.insert(0, ".")
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from phase3.hybrid_retriever import RetrievalRouter
from phase4.nsrag_agent import NSRAGAgent
from eval.evaluate import evaluate

DATA   = "data/hotpotqa/dev_1k.json"
OUT    = "results/task1_fixed_agent_metrics.json"
PREDS  = "results/task1_fixed_agent_preds.json"
N      = 200

# Build corpus from first 200 questions
router = RetrievalRouter()
with open(DATA) as f:
    data = json.load(f)[:N]

corpus = {}
for item in data:
    ctx = item.get("context", {})
    titles = ctx.get("title", [])
    sents  = ctx.get("sentences", [])
    for title, ss in zip(titles, sents):
        if title not in corpus:
            corpus[title] = {"title": title, "text": " ".join(ss)}
router.dense.index_corpus(list(corpus.values()))
print(f"Corpus: {len(corpus)} passages")

agent   = NSRAGAgent(router=router)
results = []
ckpt    = "results/task1_checkpoint.json"

# load checkpoint if exists
done_ids = set()
if os.path.exists(ckpt):
    with open(ckpt) as f:
        results = json.load(f)
    done_ids = {r["id"] for r in results}
    print(f"Resuming from checkpoint: {len(done_ids)} done")

for i, item in enumerate(data):
    qid = item.get("id", str(i))
    if qid in done_ids:
        continue
    q    = item["question"]
    gold = item["answer"] if isinstance(item.get("answer"), list) else [item.get("answer","")]

    t0  = time.time()
    res = agent.run(q)
    results.append({
        "id":         qid,
        "question":   q,
        "prediction": res.final_answer,
        "gold_answers": gold,
        "hops":       res.total_hops,
        "latency":    res.latency,
    })

    # checkpoint every item
    with open(ckpt, "w") as f:
        json.dump(results, f)

    if (i+1) % 10 == 0:
        done = len(results)
        preds = [r["prediction"] for r in results]
        golds = [r["gold_answers"] for r in results]
        eval_input = [{"prediction": r["prediction"], "gold_answers": r["gold_answers"]} for r in results]
        m = evaluate(eval_input)
        print(f"  [{done}/{N}] EM={m['EM']:.1f} F1={m['F1']:.2f}")

# Final evaluation
eval_input = [{"prediction": r["prediction"], "gold_answers": r["gold_answers"]} for r in results]
m = evaluate(eval_input)

metrics = {
    "task":    "Task A — Fixed Phase 4 (qwen2-72b synthesizer)",
    "n":       len(results),
    "EM":      m["EM"],
    "F1":      m["F1"],
    "baseline_EM":  16.6,
    "baseline_F1":  35.32,
    "EM_delta": round(m["EM"] - 16.6, 2),
    "F1_delta": round(m["F1"] - 35.32, 2),
    "gate_pass": m["EM"] > 16.6,
}

print("\n" + "="*50)
print("TASK A RESULTS")
print("="*50)
print(json.dumps(metrics, indent=2))
print(f"\nGate (EM > 16.6): {'PASS' if metrics['gate_pass'] else 'FAIL'}")

with open(OUT,  "w") as f: json.dump(metrics,  f, indent=2)
with open(PREDS,"w") as f: json.dump(results, f, indent=2)
print(f"\nSaved: {OUT}")
