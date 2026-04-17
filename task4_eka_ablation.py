"""Task D — EKA ablation: 50 without vs 50 with EKA."""
import sys, json, os, time
sys.path.insert(0, ".")
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from phase3.hybrid_retriever import RetrievalRouter
from phase4.nsrag_agent import NSRAGAgent, answer_subquestion, decompose, topological_sort
from eval.evaluate import evaluate

DATA  = "data/hotpotqa/dev_1k.json"
N_EKA = 50  # items 0-49 without EKA, 50-99 with EKA
os.makedirs("results", exist_ok=True)

# Build shared router
router = RetrievalRouter()
data   = json.load(open(DATA))

corpus = {}
for item in data[:200]:
    ctx = item.get("context",{})
    for title, sents in zip(ctx.get("title",[]), ctx.get("sentences",[])):
        if title not in corpus:
            corpus[title] = {"title":title,"text":" ".join(sents)}
router.dense.index_corpus(list(corpus.values()))
print(f"Corpus: {len(corpus)} passages indexed")

def run_batch(items, use_eka=False):
    """Run NSRAG on a batch. Returns list of prediction dicts."""
    from groq import Groq
    import itertools
    GROQ_KEYS = [os.environ.get(f"GROQ_API_KEY{'' if i==1 else i}","").strip() for i in range(1,11)]
    GROQ_KEYS = [k for k in GROQ_KEYS if k]

    results = []
    eka_modified = 0

    for item in items:
        q    = item["question"]
        gold = item["answer"] if isinstance(item.get("answer"),list) else [item.get("answer","")]
        t0   = time.time()

        try:
            dag = decompose(q)
            if not dag.valid or not dag.sub_questions:
                ev  = router.dense.retrieve(q)
                ans, _ = answer_subquestion(q, ev, {})
                results.append({"question":q,"prediction":ans,"gold_answers":gold,"hops":1,"eka_modified":False})
                continue

            if use_eka:
                # EKA: retrieve seed passages on original question
                seed_ev = router.dense.retrieve(q, top_k=3)
                seed_ctx = " ".join(p.text[:200] for p in seed_ev)

                # Check each sub-question against corpus and refine if missing
                refined = False
                for sq in dag.sub_questions:
                    sq_ev = router.dense.retrieve(sq.question, top_k=1)
                    if not sq_ev or sq_ev[0].text[:50] not in seed_ctx:
                        # Refine: inject entity from seed
                        entity_hint = seed_ctx[:100]
                        from groq import Groq as _G
                        for k in GROQ_KEYS:
                            try:
                                r = _G(api_key=k).chat.completions.create(
                                    model="llama-3.1-8b-instant",
                                    messages=[{"role":"user","content":
                                        f"Rewrite this sub-question to mention entities from the context.\n"
                                        f"Context: {entity_hint}\nSub-question: {sq.question}\nRewritten:"}],
                                    temperature=0, max_tokens=60)
                                new_q = r.choices[0].message.content.strip()
                                if new_q and new_q != sq.question:
                                    sq.question = new_q
                                    refined = True
                                break
                            except: continue
                if refined:
                    eka_modified += 1

            # Execute hops
            ordered = topological_sort(dag)[:4]
            intermediate = {}
            for hop_num, sq in enumerate(ordered, 1):
                ctx_d = {k:v for k,v in intermediate.items() if k in sq.depends_on}
                ev    = router.route(sq, ctx_d)
                ans, conf = answer_subquestion(sq.question, ev, ctx_d)
                intermediate[sq.id] = ans

            # Synthesize
            from groq import Groq as _G
            trace = "\n".join(f"Step {i+1}: {sq.question} -> {intermediate.get(sq.id,'')}"
                              for i,sq in enumerate(ordered))
            final = ""
            for k in GROQ_KEYS:
                try:
                    r = _G(api_key=k).chat.completions.create(
                        model="qwen2-72b-instruct",
                        messages=[{"role":"user","content":
                            f"Extract the final answer in 1-5 words. NEVER say unknown.\n"
                            f"Q: {q}\nReasoning:\n{trace}\nFinal answer:"}],
                        temperature=0, max_tokens=30)
                    final = r.choices[0].message.content.strip()
                    break
                except:
                    try:
                        r = _G(api_key=k).chat.completions.create(
                            model="llama-3.1-8b-instant",
                            messages=[{"role":"user","content":
                                f"Answer in 1-5 words. Do not say unknown.\nQ: {q}\n{trace}\nAnswer:"}],
                            temperature=0, max_tokens=30)
                        final = r.choices[0].message.content.strip()
                        break
                    except: continue

            results.append({
                "question": q, "prediction": final, "gold_answers": gold,
                "hops": len(ordered), "eka_modified": use_eka and refined,
            })
        except Exception as e:
            results.append({"question":q,"prediction":"","gold_answers":gold,"hops":0,"eka_modified":False})

        time.sleep(0.2)

    return results, eka_modified

# Run without EKA
print("\n--- Running 50 questions WITHOUT EKA ---")
no_eka_results, _ = run_batch(data[:50], use_eka=False)
no_eka_eval = evaluate([{"prediction":r["prediction"],"gold_answers":r["gold_answers"]} for r in no_eka_results])
print(f"WITHOUT EKA: EM={no_eka_eval['EM']:.1f} F1={no_eka_eval['F1']:.2f}")

# Run with EKA
print("\n--- Running 50 questions WITH EKA ---")
eka_results, eka_mod = run_batch(data[50:100], use_eka=True)
eka_eval = evaluate([{"prediction":r["prediction"],"gold_answers":r["gold_answers"]} for r in eka_results])
print(f"WITH EKA:    EM={eka_eval['EM']:.1f} F1={eka_eval['F1']:.2f}")
print(f"EKA modified: {eka_mod}/50 plans")

summary = {
    "task": "Task D — EKA Ablation",
    "without_eka": {"n":50,"EM":no_eka_eval["EM"],"F1":no_eka_eval["F1"]},
    "with_eka":    {"n":50,"EM":eka_eval["EM"],    "F1":eka_eval["F1"],
                    "plans_modified":eka_mod},
    "EM_delta":    round(eka_eval["EM"]-no_eka_eval["EM"],2),
    "F1_delta":    round(eka_eval["F1"]-no_eka_eval["F1"],2),
    "gate_pass":   eka_eval["EM"]-no_eka_eval["EM"] >= 2,
}

print("\n" + "="*50)
print("TASK D — EKA ABLATION RESULTS")
print("="*50)
print(json.dumps(summary, indent=2))
print(f"\nGate (EKA adds >=2 EM): {'PASS' if summary['gate_pass'] else 'FAIL'}")

json.dump(summary, open("results/task4_eka_ablation_summary.json","w"), indent=2)
print("Saved: results/task4_eka_ablation_summary.json")
