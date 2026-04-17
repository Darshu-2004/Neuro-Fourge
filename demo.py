import json

# Phase 4 metrics
with open('phase4/results/nsrag_hotpotqa_metrics.json') as f:
    m4 = json.load(f)
print('=== PHASE 4: NSRAG AGENT (n=500) ===')
print(json.dumps(m4, indent=2))

# Phase 5 metrics
with open('phase5/results/verifier_metrics.json') as f:
    m5 = json.load(f)
print('\n=== PHASE 5: FORMAL VERIFIER (n=200) ===')
print(json.dumps(m5, indent=2))

# Sample correct predictions
with open('phase4/results/nsrag_hotpotqa.json') as f:
    preds = json.load(f)

correct = [p for p in preds if p['prediction'].strip().lower() in [g.strip().lower() for g in p['gold_answers']]]
print(f'\n=== CORRECT PREDICTIONS: {len(correct)} / {len(preds)} ===')
for p in correct[:5]:
    print(f"Q:         {p['question']}")
    print(f"Predicted: {p['prediction']}  |  Gold: {p['gold_answers'][0]}")
    print(f"Hops:      {p['hops']}")
    print()
