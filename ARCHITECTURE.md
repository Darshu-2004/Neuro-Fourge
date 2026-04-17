# NSRAG — Neuro-Symbolic RAG: Architecture & Codebase

## What This System Is

A **Neuro-Symbolic Retrieval-Augmented Generation** system for verifiable reasoning on JEE/science questions.

- **Neural** = LLM (Groq / llama-3.1-8b-instant) understands language, generates code, decomposes questions
- **Symbolic** = Python / SymPy executes computations exactly and deterministically
- **RAG** = Qdrant vector DB + BM25 retrieves supporting evidence before answering

The system routes every question through two tracks depending on its nature:

```
Question
   │
   ├─► Multi-Agent Track (math/physics/chem with computable answers)
   │     LLM generates Python/SymPy code → execute → verified answer
   │
   └─► 5-Phase RAG Track (factual/multi-hop questions)
         Phase 2 → Phase 3 → Phase 4 → Phase 5
```

---

## File Map

```
GenAI/
├── frontend/
│   └── app.py                  Main Flask server + 5-phase pipeline controller
│
├── agents/                     Multi-Agent neuro-symbolic layer
│   ├── orchestrator.py         Routes to correct specialist agent (singleton)
│   ├── math_agent.py           Handles all math via LLM code generation + SymPy
│   ├── physics_agent.py        Physics via formula corpus + log-diff theorem
│   ├── chem_agent.py           Chemistry via formula corpus + data tables
│   └── formula_corpus.py       Formula knowledge base (SymPy expressions + metadata)
│
├── phase2/
│   └── decomposer.py           LLM decomposes question → DAG of sub-questions
│                               Also enriches sub-questions with domain keywords
│                               for better Phase 3 retrieval
│
├── phase3/
│   └── hybrid_retriever.py     3-head retrieval:
│                               Head 1: Qdrant dense (BGE-base-en-v1.5) + BM25 sparse
│                               Head 2: Neo4j KG traversal (disabled if unavailable)
│                               Head 3: SymPy symbolic solver (for equation questions)
│
├── phase4/
│   └── nsrag_agent.py          Multi-hop agent: executes sub-questions in topo order,
│                               accumulates intermediate answers, synthesizes final answer
│
├── phase5/
│   └── verifier.py             3-gate formal verification:
│                               Gate 1: SymPy equation consistency check
│                               Gate 2: Chain-of-Verification (3 yes/no checks)
│                               Gate 3: Attribution (claim–evidence word overlap)
│
├── eval/
│   └── evaluate.py             EM + F1 metrics (HotpotQA standard)
│
├── task1_fix_phase4.py         Benchmark: HotpotQA + MuSiQue (500 questions)
├── task2_theoremqa_sympy.py    Benchmark: TheoremQA (30 math theorems)
├── task3_scifact.py            Benchmark: PubMedQA / SciFact
├── task4_eka_ablation.py       Ablation: Early Knowledge Alignment on/off
├── task5_multibench.py         Multi-dataset benchmark runner
├── task6_final_table.py        Aggregates all results → FINAL_PAPER_RESULTS.json
│
├── submission/
│   └── nsrag_ieee_paper.tex    IEEE paper (5 benchmarks, TikZ figures)
│
├── COMMANDS.md                 All run commands (quick reference)
└── ARCHITECTURE.md             This file
```

---

## Core Logic: Multi-Agent Track

**Entry point:** `frontend/app.py → solve_question() → get_agent_orchestrator().run()`

### How it works

```
Question + domain
        │
        ▼
AgentOrchestrator._route()          [agents/orchestrator.py]
        │
        ├─► PhysicsAgent.solve()    domain == "physics"
        ├─► ChemAgent.solve()       domain == "chemistry"
        └─► MathAgent.solve()       domain == "math"
```

### MathAgent  (`agents/math_agent.py`)

**Design principle:** One generic engine, no per-problem-type methods.

```
MathAgent.solve()
   │
   ├─ _solve_probability()   dice / coins — sample space enumeration (SymPy Rational)
   ├─ _solve_combinatorics() nCr / nPr — SymPy binomial/factorial
   └─ _solve_sympy()         ← GENERIC ENGINE for everything else
         │
         ├─ LLM generates Python/SymPy code from question (neural)
         ├─ Full Python builtins available: set, range, len, abs, sum, ...
         ├─ SymPy available: sp.integrate, sp.solve, sp.Matrix, sp.diff, ...
         └─ exec() runs the code safely → extracts result (symbolic)
```

**Works for:** calculus, set relations, counting/onto-functions, eigenvalues,
algebra, number theory, geometry — anything expressible in Python.

**Example (set relation problem):**
```python
# LLM generates this automatically:
A = [-2,-1,0,1,2,3,4]
R = set((x,y) for x in A for y in A if 2*x + y <= 2)
missing_reflex = [(a,a) for a in A if (a,a) not in R]
missing_symm = set((y,x) for (x,y) in R if (y,x) not in R)
result = len(R) + len(missing_reflex) + len(missing_symm)  # → 33
```

### PhysicsAgent  (`agents/physics_agent.py`)

```
PhysicsAgent.solve()
   │
   ├─ _solve_error_propagation()   Log-differentiation theorem (NOT hardcoded per-problem)
   │     dz/z = Σ(exponent_i × dx_i/x_i)
   │     Covers: wave speed v=√(Y/ρ), pendulum T=2π√(L/g), resistance R=ρL/A
   │     Config driven by ERROR_PROP table in formula_corpus.py
   │
   └─ _solve_generic()             Corpus lookup → LLM variable extraction → SymPy
         │
         ├─ lookup(question, "physics") scores every formula in CORPUS by keyword match
         ├─ LLM extracts numeric values for formula's variables (neural)
         └─ formula.sympy_expr.subs(values) evaluates exactly (symbolic)
```

### ChemAgent  (`agents/chem_agent.py`)

```
ChemAgent.solve()
   │
   ├─ _solve_generic_chem()        Corpus lookup → LLM → SymPy  (primary path)
   │
   ├─ _solve_ph()                  Strong acid/base/weak acid — uses data tables:
   │                               STRONG_ACIDS, STRONG_BASES sets
   ├─ _solve_stoichiometry()       n = m/M — uses MOLAR_MASS data table (69 entries)
   └─ _solve_ideal_gas()           PV=nRT — LLM extracts P/V/n/T from text
```

### Formula Corpus  (`agents/formula_corpus.py`)

Not hardcoded formulas — a **knowledge base** of SymPy expressions that any agent can retrieve:

```python
@dataclass
class FormulaEntry:
    name, domain, formula_str
    sympy_expr: sp.Expr          # RHS as SymPy — evaluated exactly
    lhs_symbol: sp.Symbol
    sympy_symbols: Dict          # variable name → SymPy symbol
    phrase_triggers: List[str]   # high-weight keywords for lookup
    keyword_triggers: List[str]  # low-weight keywords
    variable_desc: Dict          # human-readable var descriptions for LLM
    units: Dict

CORPUS = [12 FormulaEntry objects]   # projectile, capacitor, lens, gas law, pH, moles...
ERROR_PROP = {3 rules}               # wave speed, pendulum, resistance
MOLAR_MASS = {69 substances}         # C:12, NaCl:58.5, C6H12O6:180, ...
```

`lookup(question, domain, top_k)` — scores each formula by keyword overlap, returns top matches.

---

## Core Logic: 5-Phase RAG Track

Used when multi-agent returns `None` (factual/multi-hop questions not solvable symbolically).

### Phase 2 — Symbolic DAG Decomposer  (`phase2/decomposer.py`)

```
Question
    │  LLM prompt → structured JSON
    ▼
QuestionDAG
  └── SubQuestion[]
        ├── id, question, domain, depends_on
        └── enriched_query ← NEW: sub-question + key terms from original
                                   e.g. "[capacitors series voltage microfarad]"
                                   → better Qdrant vector match in Phase 3
```

**Key functions:**
- `decompose(question)` — calls Groq, parses JSON DAG, validates dependency edges
- `topological_sort(dag)` — execution order respecting dependencies
- `extract_query_terms(question)` — stopword-filtered content words, sorted by length
- `enrich_subquestion_query(sub_q, original)` — appends `[term1 term2 ...]` to sub-question

### Phase 3 — Hybrid Retrieval  (`phase3/hybrid_retriever.py`)

```
SubQuestion.enriched_query
    │
    ├─► HybridRetriever.retrieve()    dense BGE-base-en-v1.5 embedding → Qdrant cosine
    │                                 + BM25 sparse (30k token hash space, TF-weighted)
    ├─► KGRetriever.retrieve()        Neo4j graph traversal 1-2 hops (if available)
    └─► SymbolicSolver.extract()      LLM generates SymPy code → runs → returns as passage
```

**RetrievalRouter.route()** combines all three heads, deduplicates by (title, source), ranks by score.

**Critical:** retrieval uses `enriched_query` (not bare sub-question) so domain vocab from the original question reaches the embedding.

### Phase 4 — Multi-Hop NSRAG Agent  (`phase4/nsrag_agent.py`)

```
for each SubQuestion in topological order:
    1. Build context from prior hop answers (intermediate dict)
    2. Route sub-question → retrieve evidence (Phase 3)
    3. answer_subquestion(sub_q, evidence, context)
       → LLM reads [DENSE]/[KG]/[SOLVER] passages + prior answers → 1-10 word answer
    4. compute_utility() → early-stop if conf > 0.9 and utility < 0.25

synthesize_final(question, hop_trace)
    → qwen2-72b (fallback: llama) synthesizes all hops → final answer
```

**EKA (Early Knowledge Alignment):** pre-retrieves seed context before DAG execution, refines sub-questions if they reference things not in corpus. Currently disabled to reduce API calls.

### Phase 5 — Formal Verifier  (`phase5/verifier.py`)

```
answer + hop_trace
    │
    ├─ Gate 1: SymPy equation check
    │     Extract LaTeX equations from answer → sp.sympify → LHS-RHS == 0?
    │     Only applies to math/physics domains.
    │
    ├─ Gate 2: Chain-of-Verification (CoV)
    │     LLM generates 3 yes/no fact-check questions about the answer
    │     LLM answers each → count failures → fail if ≥2 failures
    │
    └─ Gate 3: Attribution
          Extract factual claims from answer
          Check each claim: word overlap with evidence ≥ 30%?
          hallucination_rate = ungrounded_claims / total_claims
          pass if confidence = 1 - halluc_rate ≥ 0.6
```

---

## Request Flow (complete)

```
POST /ask  {question, domain}
     │
     ▼
solve_question(question, domain_hint)
     │
     ├─1─ detect_domain()  or use domain_hint
     │
     ├─2─ AgentOrchestrator.run()          ← try multi-agent FIRST
     │         │ success → return result
     │         │ None    → fall through
     │
     ├─3─ Phase 2: decompose(question)
     │         → QuestionDAG with enriched_query on each SubQuestion
     │
     ├─4─ Phase 3+4: NSRAGAgent.run(question)
     │         → retrieves evidence per sub-question (using enriched_query)
     │         → LLM answers each hop
     │         → synthesizes final answer
     │
     ├─5─ Phase 2 (SymPy gate): try_sympy(question)
     │         → regex extracts math expressions → SymPy evaluates
     │
     └─6─ Phase 5: FormalVerifier.verify()
               → 3-gate check on whichever answer we have
               → returns verified=True/False + confidence
```

---

## Known Limitations (honest)

| Problem | Root Cause | Status |
|---------|-----------|--------|
| Complex multi-step math (onto functions, etc.) not going through MathAgent | `can_handle()` misses keywords like "onto", "surjective", "function" | Fix: add keywords to `can_handle` + ensure `_solve_sympy` prompt covers counting problems |
| Phase 4 hallucinates on JEE math | Phase 4 LLM answers sub-questions from retrieved passages; Qdrant has no JEE corpus indexed | Qdrant is empty unless populated with domain data |
| Phase 5 CoV adds latency | 3 extra LLM calls per verification | Works correctly now after fixing `hop_trace` argument |
| Small LLM (8B) sometimes generates wrong code | llama-3.1-8b-instant limitations | Code is verified by execution — wrong code raises exception → returns None |

---

## What "Neuro-Symbolic" Means Here

| Component | Neural (LLM) | Symbolic (Python/SymPy) |
|-----------|-------------|------------------------|
| MathAgent | Generates Python code for any math problem | Executes it exactly |
| PhysicsAgent | Extracts numeric values from question text | Substitutes into SymPy formula |
| ChemAgent | Identifies substance, extracts concentration | Applies pH/moles formula |
| Phase 2 | Decomposes question into typed sub-questions | Validates DAG structure |
| Phase 3 | Generates SymPy code for equation sub-questions | Runs it as a retrieval head |
| Phase 5 | Chain-of-Verification questions + attribution | SymPy equation consistency gate |

**The invariant:** LLM never does arithmetic. SymPy/Python does. LLM only understands language and structure.

---

## Datasets Used

| Dataset | Questions | Used For |
|---------|-----------|---------|
| HotpotQA dev | 1000 (eval 500) | Phase 2/3/4 baseline + NSRAG eval |
| MuSiQue | 200 | Multi-hop generalization |
| 2WikiMultiHopQA | 200 | Cross-dataset eval |
| TheoremQA | 30 | Math theorem reasoning (SymPy gate) |
| PubMedQA | 500 | Biomedical factual QA |

No training. All evaluation only. LLM weights not modified.
