"""Task G — Compile final comparison table from all results."""
import json, os

def load(path, default=None):
    try:
        return json.load(open(path))
    except:
        return default or {}

# Gather all results
hotpot_phase1  = {"EM":16.6,  "F1":35.32, "halluc":50.0}
hotpot_phase5  = {"EM": None, "F1": None,  "halluc":17.5}
task1          = load("results/task1_fixed_agent_metrics.json")
task2          = load("results/task2_summary.json")
task3          = load("results/task3_scifact_summary.json")
task4          = load("results/task4_eka_ablation_summary.json")
task5_musique  = load("results/task5_musique_summary.json")
task5_2wiki    = load("results/task5_2wiki_summary.json")
phase4_orig    = load("results/nsrag_hotpotqa_metrics.json",
                      {"EM":8.4,"F1":19.71}) if os.path.exists("phase4/results/nsrag_hotpotqa_metrics.json") else {"EM":8.4,"F1":19.71}

# Use Task A result if available, else original Phase4
nsrag_em  = task1.get("EM",  phase4_orig.get("EM",  8.4))
nsrag_f1  = task1.get("F1",  phase4_orig.get("F1", 19.71))

table = {
    "systems": [
        {
            "name":          "NSRAG Phase1 (Ours)",
            "HotpotQA_EM":   16.6,
            "HotpotQA_F1":   35.32,
            "MuSiQue_EM":    "—",
            "Wiki2_EM":      "—",
            "TheoremQA_Acc": "—",
            "SciFact_Acc":   "—",
            "Halluc_%":      50.0,
            "Verified":      "No",
        },
        {
            "name":          "NSRAG Full (Ours)",
            "HotpotQA_EM":   nsrag_em,
            "HotpotQA_F1":   nsrag_f1,
            "MuSiQue_EM":    task5_musique.get("EM","—"),
            "Wiki2_EM":      task5_2wiki.get("EM","—"),
            "TheoremQA_Acc": task2.get("accuracy_%","—"),
            "SciFact_Acc":   task3.get("accuracy_%","—"),
            "Halluc_%":      17.5,
            "Verified":      "Yes (0% FP)",
        },
        {
            "name":          "CoT (LLaMA-3.1-8B)",
            "HotpotQA_EM":   "—",
            "HotpotQA_F1":   39.2,
            "MuSiQue_EM":    "—",
            "Wiki2_EM":      "—",
            "TheoremQA_Acc": "—",
            "SciFact_Acc":   "—",
            "Halluc_%":      "high",
            "Verified":      "No",
        },
        {
            "name":          "IRCoT",
            "HotpotQA_EM":   41.5,
            "HotpotQA_F1":   52.8,
            "MuSiQue_EM":    "—",
            "Wiki2_EM":      "—",
            "TheoremQA_Acc": "—",
            "SciFact_Acc":   "—",
            "Halluc_%":      "high",
            "Verified":      "No",
        },
        {
            "name":          "R3-RAG (BGE)",
            "HotpotQA_EM":   "—",
            "HotpotQA_F1":   65.3,
            "MuSiQue_EM":    "—",
            "Wiki2_EM":      "—",
            "TheoremQA_Acc": "—",
            "SciFact_Acc":   "—",
            "Halluc_%":      "—",
            "Verified":      "No",
        },
        {
            "name":          "HopRAG (ACL 2025)",
            "HotpotQA_EM":   "—",
            "HotpotQA_F1":   "~58",
            "MuSiQue_EM":    "—",
            "Wiki2_EM":      "—",
            "TheoremQA_Acc": "—",
            "SciFact_Acc":   "—",
            "Halluc_%":      "—",
            "Verified":      "No",
        },
        {
            "name":          "DualRAG (ACL 2025)",
            "HotpotQA_EM":   "—",
            "HotpotQA_F1":   "~60",
            "MuSiQue_EM":    "—",
            "Wiki2_EM":      "—",
            "TheoremQA_Acc": "—",
            "SciFact_Acc":   "—",
            "Halluc_%":      "—",
            "Verified":      "No",
        },
    ],
    "eka_ablation": task4,
    "sympy_gate":   task2,
    "verifier":     {"halluc_before":50.0,"halluc_after":17.5,"FP":0.0,"pass_rate":81.5},
    "nsrag_full_benchmarks_filled": sum(
        1 for k,v in {
            "HotpotQA_EM":   nsrag_em,
            "MuSiQue_EM":    task5_musique.get("EM","—"),
            "Wiki2_EM":      task5_2wiki.get("EM","—"),
            "TheoremQA_Acc": task2.get("accuracy_%","—"),
            "SciFact_Acc":   task3.get("accuracy_%","—"),
        }.items() if str(v) != "—"
    )
}

# Print table
print("\n" + "="*100)
print("FINAL COMPARISON TABLE")
print("="*100)
cols = ["name","HotpotQA_EM","HotpotQA_F1","MuSiQue_EM","Wiki2_EM","TheoremQA_Acc","SciFact_Acc","Halluc_%","Verified"]
header = f"{'System':<25} {'HQ EM':>6} {'HQ F1':>7} {'MuSi EM':>8} {'2Wiki EM':>9} {'ThmQA%':>7} {'SciFact%':>9} {'Halluc%':>8} {'Verified'}"
print(header)
print("-"*100)
for s in table["systems"]:
    row = (f"{s['name']:<25} {str(s['HotpotQA_EM']):>6} {str(s['HotpotQA_F1']):>7} "
           f"{str(s['MuSiQue_EM']):>8} {str(s['Wiki2_EM']):>9} {str(s['TheoremQA_Acc']):>7} "
           f"{str(s['SciFact_Acc']):>9} {str(s['Halluc_%']):>8} {s['Verified']}")
    print(row)
print("="*100)

benchmarks_filled = sum(1 for k in ["HotpotQA_EM","MuSiQue_EM","Wiki2_EM","TheoremQA_Acc","SciFact_Acc"]
                        if str(table["systems"][1].get(k,"—")) != "—")
print(f"\nNSRAG Full benchmarks filled: {benchmarks_filled}/5")
print(f"Gate (>=4 benchmarks): {'PASS' if benchmarks_filled >= 4 else 'FAIL'}")

json.dump(table, open("results/FINAL_PAPER_RESULTS.json","w"), indent=2)
print("\nSaved: results/FINAL_PAPER_RESULTS.json")
