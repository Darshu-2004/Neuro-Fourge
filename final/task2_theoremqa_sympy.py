"""
TASK 2 — TheoremQA eval: trigger SymPy gate on real math/physics
=================================================================
Problem:  SymPy solver built but never triggered (HotpotQA has no equations).
          Title claims Physics/Math but no experiment shows it.
Fix:      Run 30 TheoremQA questions through the NSRAG pipeline.
          SymPy will fire on math/physics questions automatically.
          Show one concrete example in the paper log.
Expected: SymPy triggers on 15-20 of 30 questions.
          Accuracy: 30-50% (competitive for open-source 7B model).
Run:      python task2_theoremqa_sympy.py
"""

import json, os, time, re, sympy as sp
from tqdm import tqdm
from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL        = "qwen2-72b-instruct"
DATA_PATH    = "data/theoremqa/test.json"
OUTPUT_PATH  = "results/task2_theoremqa.json"
N_QUESTIONS  = 30   # 10 math + 10 physics + 10 EECS

client = Groq(api_key=GROQ_API_KEY)

# ── SYMPY SOLVER (THE STAR OF THIS TASK) ─────────────────────────────
EQUATION_TRIGGERS = [
    r'\b(solve|calculate|compute|evaluate|find|derive|integrate|differentiate)\b',
    r'\b(equation|formula|integral|derivative|limit|series|matrix|vector)\b',
    r'[=\+\-\*/\^√∫∑∏]',
    r'\b([xyz])\s*=',
    r'\d+[\+\-\*/]\d+',
    r'\b(theorem|law|formula|principle)\b'
]

def should_trigger_sympy(question):
    q = question.lower()
    return any(re.search(p, q) for p in EQUATION_TRIGGERS)

SYMPY_FORMALIZE_PROMPT = """Convert this math/physics question to executable Python using sympy.
Return ONLY Python code. End with: result = <answer>
If not solvable symbolically, write: result = None

Import sympy as sp. Use sp.symbols, sp.solve, sp.simplify etc.

Question: {q}

Python code:"""

def sympy_solve(question):
    """Try to solve the question symbolically with SymPy."""
    raw = llm_call(SYMPY_FORMALIZE_PROMPT.format(q=question), max_tokens=300)
    code = re.sub(r'```python|```', '', raw).strip()

    safe_ns = {
        "sp": sp,
        "symbols": sp.symbols,
        "solve":   sp.solve,
        "simplify":sp.simplify,
        "expand":  sp.expand,
        "factor":  sp.factor,
        "integrate":sp.integrate,
        "diff":    sp.diff,
        "Matrix":  sp.Matrix,
        "Rational":sp.Rational,
        "sqrt":    sp.sqrt,
        "pi": sp.pi, "E": sp.E, "oo": sp.oo,
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "exp": sp.exp, "log": sp.log,
        "__builtins__": {}
    }
    try:
        exec(code, safe_ns)
        result = safe_ns.get("result")
        if result is not None and result is not False:
            result_str = str(sp.simplify(result) if hasattr(result, 'simplify') else result)
            return {
                "triggered":    True,
                "sympy_result": result_str,
                "code":         code,
                "error":        None
            }
    except Exception as e:
        return {"triggered": True, "sympy_result": None,
                "code": code, "error": str(e)}
    return {"triggered": False}

# ── LLM FALLBACK ─────────────────────────────────────────────────────
ANSWER_PROMPT = """Answer this scientific question. Be concise.
If it involves calculation, show the key steps then state the answer.

Question: {q}

Answer:"""

def llm_call(prompt, max_tokens=200, retries=3):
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
            time.sleep(2 ** attempt * 4)
    return ""

# ── ANSWER CHECKER ───────────────────────────────────────────────────
def check_answer(prediction, gold, answer_type):
    """
    TheoremQA uses different answer types:
    float, integer, bool, expression, list
    """
    pred_str = str(prediction).strip().lower()
    gold_str = str(gold).strip().lower()

    if answer_type == "bool":
        pred_bool = pred_str in ("true", "yes", "1")
        gold_bool = gold_str in ("true", "yes", "1")
        return float(pred_bool == gold_bool)

    if answer_type in ("float", "integer"):
        try:
            pred_num = float(re.findall(r'-?\d+\.?\d*', pred_str)[0])
            gold_num = float(gold_str)
            # Allow 5% relative tolerance for floats
            if gold_num == 0:
                return float(abs(pred_num) < 1e-6)
            return float(abs(pred_num - gold_num) / abs(gold_num) < 0.05)
        except:
            return 0.0

    # expression / string: check if gold appears in prediction
    return float(gold_str in pred_str or pred_str in gold_str)

# ── DOMAIN CLASSIFIER ────────────────────────────────────────────────
def classify_domain(item):
    field = item.get("field", "").lower()
    if "physics" in field: return "physics"
    if "math" in field or "algebra" in field or "calculus" in field: return "math"
    if "chem" in field: return "chemistry"
    return "EECS"

# ── MAIN ─────────────────────────────────────────────────────────────
def main():
    os.makedirs("results", exist_ok=True)

    with open(DATA_PATH) as f:
        all_data = json.load(f)

    # pick 10 from each domain
    by_domain = {"math": [], "physics": [], "EECS": []}
    for item in all_data:
        d = classify_domain(item)
        if d in by_domain and len(by_domain[d]) < 10:
            by_domain[d].append(item)

    data = by_domain["math"] + by_domain["physics"] + by_domain["EECS"]
    print(f"Running on {len(data)} TheoremQA questions:")
    for d, items in by_domain.items():
        print(f"  {d}: {len(items)} questions")

    results     = []
    sympy_fired = 0
    correct     = 0

    for item in tqdm(data, desc="TheoremQA"):
        question    = item["Question"]
        gold        = item["Answer"]
        ans_type    = item.get("Answer_type", "float")
        domain      = classify_domain(item)
        theorem     = item.get("theorem", "")

        # Step 1: check if SymPy should trigger
        sympy_result = {"triggered": False}
        final_answer = ""

        if should_trigger_sympy(question):
            print(f"\n  [SYMPY] Triggered on: {question[:60]}...")
            sympy_result = sympy_solve(question)
            if sympy_result.get("sympy_result"):
                final_answer = sympy_result["sympy_result"]
                sympy_fired += 1
                print(f"  [SYMPY] Result: {final_answer}")

        # Step 2: LLM fallback if SymPy didn't solve it
        if not final_answer:
            llm_ans      = llm_call(ANSWER_PROMPT.format(q=question))
            final_answer = llm_ans
            # try to extract numeric answer
            nums = re.findall(r'-?\d+\.?\d*', llm_ans)
            if nums and ans_type in ("float", "integer"):
                final_answer = nums[-1]

        # Step 3: check correctness
        is_correct = check_answer(final_answer, gold, ans_type)
        correct += is_correct

        row = {
            "question":     question,
            "gold":         gold,
            "answer_type":  ans_type,
            "domain":       domain,
            "theorem":      theorem,
            "prediction":   final_answer,
            "correct":      bool(is_correct),
            "sympy_triggered": sympy_result["triggered"],
            "sympy_result": sympy_result.get("sympy_result"),
            "sympy_error":  sympy_result.get("error"),
        }
        results.append(row)
        time.sleep(0.5)

    # save
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    n       = len(results)
    acc     = round(100 * correct / n, 1)
    sym_pct = round(100 * sympy_fired / n, 1)

    # per-domain breakdown
    domain_stats = {}
    for r in results:
        d = r["domain"]
        domain_stats.setdefault(d, {"n": 0, "correct": 0})
        domain_stats[d]["n"] += 1
        domain_stats[d]["correct"] += r["correct"]

    summary = {
        "task":               "Task 2 — TheoremQA (SymPy gate)",
        "model":              MODEL,
        "n":                  n,
        "accuracy_%":         acc,
        "sympy_triggered_%":  sym_pct,
        "sympy_triggered_n":  sympy_fired,
        "domain_breakdown":   {
            d: {
                "n":        v["n"],
                "accuracy": round(100 * v["correct"] / v["n"], 1)
            } for d, v in domain_stats.items()
        }
    }

    print("\n" + "="*55)
    print("TASK 2 RESULTS — THEOREMQA + SYMPY")
    print("="*55)
    print(json.dumps(summary, indent=2))

    # Show one concrete SymPy example for the paper
    sympy_examples = [r for r in results if r["sympy_triggered"]]
    if sympy_examples:
        ex = sympy_examples[0]
        print("\n" + "─"*55)
        print("CONCRETE SYMPY EXAMPLE (put this in your paper):")
        print(f"  Question:  {ex['question'][:80]}")
        print(f"  SymPy ans: {ex['sympy_result']}")
        print(f"  Gold ans:  {ex['gold']}")
        print(f"  Correct:   {ex['correct']}")
        print("─"*55)

    with open("results/task2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAcceptance gates:")
    print(f"  SymPy triggers ≥ 15 questions: {'PASS' if sympy_fired >= 15 else 'CHECK'}")
    print(f"  Accuracy ≥ 30%:               {'PASS' if acc >= 30 else 'CHECK'}")

if __name__ == "__main__":
    main()
