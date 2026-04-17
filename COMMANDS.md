# NSRAG — Command Reference

## Start the App

```bash
python frontend/app.py
```
Open: http://localhost:5000

---

## Test Agents (no server needed)

```bash
# Run all 8 JEE test questions
python -c "
import sys, os
sys.path.insert(0, '.')
os.environ['PYTHONIOENCODING'] = 'utf-8'

def stub(p, max_tokens=300): return '{}'
from agents.physics_agent import PhysicsAgent
from agents.chem_agent import ChemAgent
from agents.math_agent import MathAgent

pa, ca, ma = PhysicsAgent(stub), ChemAgent(stub), MathAgent(stub)

tests = [
    (pa, 'A projectile launched at 30 degrees, 20 m/s. g=10 m/s^2'),
    (pa, 'Wave speed 340 m/s. Young modulus +4%, density -2%. New speed?'),
    (ca, '44g of carbon combusted in excess oxygen. Moles of CO2?'),
    (ca, 'pH of 0.01 M HCl solution'),
    (pa, '4 microF and 6 microF capacitors in series with 12V. C_eq and Q?'),
    (ma, 'Two dice thrown. Probability sum is 7?'),
    (ma, 'Find C(10,3)'),
    (ma, 'Integrate x^2 from 0 to 3'),
]
for agent, q in tests:
    r = agent.solve(q)
    print('OK  ' + r.answer[:70] if r else 'FAIL ' + q[:50])
"
```

---

## API Calls (curl)

```bash
# Health check
curl http://localhost:5000/health

# Physics — Projectile
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Projectile at 45 degrees, 20 m/s. Find height and range.","domain":"physics"}'

# Physics — Capacitors
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"4 microF and 6 microF in series with 12V. Find C_eq.","domain":"physics"}'

# Physics — Wave speed error propagation
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Wave speed 340 m/s. Young modulus increases 4%, density decreases 2%. New speed?","domain":"physics"}'

# Chemistry — pH
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"pH of 0.01 M HCl","domain":"chemistry"}'

# Chemistry — Moles
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"44g of carbon combusted in excess oxygen. Moles of CO2?","domain":"chemistry"}'

# Math — Probability
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Two dice thrown. Find probability sum is 7.","domain":"math"}'

# Math — Integral
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Integrate x^2 from 0 to 3","domain":"math"}'
```

---

## Kill Server / Restart

```bash
# Kill all Flask processes (Windows)
powershell -Command "Get-NetTCPConnection -LocalPort 5000 | ForEach-Object { Stop-Process -Id \$_.OwningProcess -Force }"

# Then restart
python frontend/app.py
```

---

## Run Benchmarks

```bash
# Phase 2 — Decomposer eval (HotpotQA, n=50)
python phase2/decomposer.py

# Phase 3 — Hybrid retrieval eval
python phase3/hybrid_retriever.py

# Phase 4 — Full NSRAG agent eval (HotpotQA)
python phase4/nsrag_agent.py

# Phase 5 — Verifier eval
python phase5/verifier.py

# Run all phases sequentially
python run_all_phases.py

# Task benchmarks (individual)
python task1_fix_phase4.py       # HotpotQA / MuSiQue
python task2_theoremqa_sympy.py  # TheoremQA
python task3_scifact.py          # SciFact / PubMedQA
python task4_eka_ablation.py     # EKA ablation
python task5_multibench.py       # Multi-benchmark
python task6_final_table.py      # Final results table → FINAL_PAPER_RESULTS.json
```

---

## Agent Modules

| File | Handles |
|------|---------|
| `agents/formula_corpus.py` | SymPy formula KB, MOLAR_MASS, ERROR_PROP table |
| `agents/physics_agent.py` | Projectile, capacitor, lens, error propagation |
| `agents/chem_agent.py` | pH, moles/stoichiometry, ideal gas |
| `agents/math_agent.py` | Probability, combinatorics, SymPy equations |
| `agents/orchestrator.py` | Routes to correct agent (singleton) |

## Pipeline Phases

| Phase | File | Role |
|-------|------|------|
| Pre | `agents/orchestrator.py` | Neuro-symbolic agents (bypass Ph2-5) |
| 2 | `phase2/decomposer.py` | LLM DAG decomposition + query term enrichment |
| 3 | `phase3/hybrid_retriever.py` | BGE dense + BM25 sparse + KG + SymPy solver |
| 4 | `phase4/nsrag_agent.py` | Multi-hop retrieval-augmented answering |
| 5 | `phase5/verifier.py` | SymPy gate + Chain-of-Verification + attribution |

---

## Check Results

```bash
# View final benchmark results
python -c "import json; print(json.dumps(json.load(open('FINAL_PAPER_RESULTS.json')), indent=2))"

# Check Qdrant index size
python -c "
from qdrant_client import QdrantClient
c = QdrantClient(path='phase3/qdrant_storage')
print(c.get_collection('nsrag_corpus'))
"
```

---

## Environment

```bash
# Check Groq keys loaded
python -c "
import os; from dotenv import load_dotenv, find_dotenv; load_dotenv(find_dotenv())
keys = [k for k in [os.environ.get(f'GROQ_API_KEY{i}','') for i in ['','2','3','4','5','6']] if k]
print(f'{len(keys)} Groq key(s) loaded')
"
```
