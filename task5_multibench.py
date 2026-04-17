"""Tasks E+F — MuSiQue + 2WikiMultiHop evaluation (200 each)."""
import sys, json, os, time, re
sys.path.insert(0, ".")
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from phase3.hybrid_retriever import RetrievalRouter
from phase4.nsrag_agent import NSRAGAgent
from eval.evaluate import evaluate

os.makedirs("results", exist_ok=True)
N = 200

def build_router_from_data(data, n=200):
    router = RetrievalRouter()
    corpus = {}
    for item in data[:n]:
        # MuSiQue format
        for para in item.get("paragraphs", []):
            title = para.get("title", para.get("idx",""))
            body  = para.get("paragraph_text", para.get("text",""))
            key   = str(title)
            if key and key not in corpus:
                corpus[key] = {"title":key,"text":body[:500]}
        # 2Wiki format
        for title, sents in zip(item.get("context",{}).get("title",[]),
                                 item.get("context",{}).get("sentences",[])):
            if title not in corpus:
                corpus[title] = {"title":title,"text":" ".join(sents)[:500]}
    router.dense.index_corpus(list(corpus.values()))
    return router, len(corpus)

def get_gold(item):
    ans = item.get("answer") or item.get("answer_aliases","")
    if isinstance(ans, list): return ans
    return [str(ans)]

def run_eval(data, name, n=200):
    print(f"\n{'='*50}")
    print(f"Running {name} ({n} questions)...")
    router, n_passages = build_router_from_data(data, n)
    print(f"  Corpus: {n_passages} passages")

    agent   = NSRAGAgent(router=router)
    results = []
    ckpt    = f"results/ckpt_{name.replace(' ','_')}.json"

    done_ids = set()
    if os.path.exists(ckpt):
        results  = json.load(open(ckpt))
        done_ids = {r["id"] for r in results}
        print(f"  Resuming: {len(done_ids)} done")

    for i, item in enumerate(data[:n]):
        qid = str(item.get("id", item.get("_id", str(i))))
        if qid in done_ids: continue
        q    = item["question"]
        gold = get_gold(item)

        try:
            res = agent.run(q)
            pred = res.final_answer
            hops = res.total_hops
        except Exception as e:
            pred = ""; hops = 0

        results.append({"id":qid,"question":q,"prediction":pred,"gold_answers":gold,"hops":hops})
        json.dump(results, open(ckpt,"w"))

        if (i+1) % 25 == 0:
            m = evaluate([{"prediction":r["prediction"],"gold_answers":r["gold_answers"]} for r in results])
            print(f"  [{i+1}/{n}] EM={m['EM']:.1f} F1={m['F1']:.2f}")

    m = evaluate([{"prediction":r["prediction"],"gold_answers":r["gold_answers"]} for r in results])
    avg_hops = round(sum(r["hops"] for r in results)/max(len(results),1), 2)
    print(f"  FINAL: EM={m['EM']:.1f} F1={m['F1']:.2f} avg_hops={avg_hops}")
    return m, avg_hops, results

# ── Task E: MuSiQue ─────────────────────────────────────────────────
musique_data = json.load(open("data/musique/dev_1k.json"))
musique_m, musique_hops, musique_res = run_eval(musique_data, "MuSiQue", N)

musique_summary = {
    "task": "Task E — MuSiQue multi-hop",
    "n": N, "EM": musique_m["EM"], "F1": musique_m["F1"],
    "avg_hops": musique_hops,
}
json.dump(musique_summary, open("results/task5_musique_summary.json","w"), indent=2)
print(f"Saved: results/task5_musique_summary.json")

# ── Task F: 2WikiMultiHop ────────────────────────────────────────────
wiki2_data = json.load(open("data/2wikimultihop/dev_1k.json"))
wiki2_m, wiki2_hops, wiki2_res = run_eval(wiki2_data, "2WikiMultiHop", N)

# per-type breakdown
type_stats = {}
for r, item in zip(wiki2_res, wiki2_data[:N]):
    qt = item.get("type","unknown")
    type_stats.setdefault(qt,{"n":0,"correct":0})
    type_stats[qt]["n"]       += 1
    golds = [g.strip().lower() for g in r["gold_answers"]]
    pred  = r["prediction"].strip().lower()
    type_stats[qt]["correct"] += int(pred in golds or any(pred==g for g in golds))

wiki2_summary = {
    "task": "Task F — 2WikiMultiHop",
    "n": N, "EM": wiki2_m["EM"], "F1": wiki2_m["F1"],
    "avg_hops": wiki2_hops,
    "by_type": {t:{"n":v["n"],"EM":round(100*v["correct"]/max(v["n"],1),1)}
                for t,v in type_stats.items()},
}
json.dump(wiki2_summary, open("results/task5_2wiki_summary.json","w"), indent=2)
print(f"Saved: results/task5_2wiki_summary.json")

print("\nDone. Task E + F complete.")
