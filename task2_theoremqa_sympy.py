"""Task B — TheoremQA + SymPy gate proof."""
import json, os, time, re, sympy as sp, builtins
from tqdm import tqdm
from groq import Groq
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

GROQ_KEYS = [os.environ.get(f"GROQ_API_KEY{'' if i==1 else i}","").strip() for i in range(1,11)]
GROQ_KEYS = [k for k in GROQ_KEYS if k]
clients   = [Groq(api_key=k) for k in GROQ_KEYS]
_idx      = 0
MODEL     = "llama-3.1-8b-instant"
print(f"Using {len(clients)} Groq client(s)")

os.makedirs("results", exist_ok=True)

# ── LLM ──────────────────────────────────────────────────────────────
def llm(prompt, max_tokens=200):
    global _idx
    for _ in range(len(clients)*2):
        try:
            r = clients[_idx % len(clients)].chat.completions.create(
                model=MODEL, messages=[{"role":"user","content":prompt}],
                temperature=0, max_tokens=max_tokens)
            _idx += 1
            return r.choices[0].message.content.strip()
        except Exception as e:
            _idx += 1
            time.sleep(3)
    return ""

# ── Domain from question text ─────────────────────────────────────────
def get_domain(q):
    q = q.lower()
    if any(w in q for w in ["velocity","force","mass","energy","gravity","electric",
                              "magnetic","current","voltage","wave","quantum","photon",
                              "pressure","temperature","acceleration","momentum"]):
        return "physics"
    if any(w in q for w in ["circuit","signal","filter","bandwidth","transistor",
                              "amplifier","decibel","binary","boolean","network graph",
                              "fourier transform","convolution","neural network"]):
        return "eecs"
    return "math"

# ── Direct SymPy solvers for known patterns ───────────────────────────
def direct_sympy(question):
    """Try to solve directly with SymPy without LLM code gen."""
    q = question.lower()

    # Factorial / combinatorics
    m = re.search(r'(\d+)\s*!', question)
    if m:
        n = int(m.group(1))
        result = int(sp.factorial(n))
        return str(result), f"sp.factorial({n})"

    # Stirling numbers / ordered subsets: divide n into k non-empty ordered subsets
    m = re.search(r'divide.*?(\d+)\s*elements.*?(\d+)\s*non.empty\s*ordered', q)
    if m:
        n, k = int(m.group(1)), int(m.group(2))
        # Stirling2(n,k) * k!
        result = int(sp.functions.combinatorial.numbers.stirling(n, k) * sp.factorial(k))
        return str(result), f"sp.stirling({n},{k}) * sp.factorial({k})"

    # Simple integral patterns: integral of x^n
    m = re.search(r'integral of x\^(\d+)', q)
    if m:
        n = int(m.group(1)); x = sp.Symbol('x')
        result = sp.integrate(x**n, x)
        return str(result), f"sp.integrate(x**{n}, x)"

    # Solve quadratic ax^2 + bx + c = 0
    m = re.search(r'solve.*?(-?\d*)\s*x\^?2\s*([+-]\s*\d*)\s*x\s*([+-]\s*\d+)\s*=\s*0', q)
    if m:
        x = sp.Symbol('x')
        expr_str = question[question.lower().find('solve'):].split('=')[0]
        try:
            sols = sp.solve(expr_str, x)
            return str(sols), f"sp.solve({expr_str!r}, x)"
        except: pass

    # Eigenvalues of 2x2 matrix
    m = re.search(r'\[\s*\[(.+?)\]\s*,\s*\[(.+?)\]\s*\]', question)
    if m:
        try:
            r1 = [int(x.strip()) for x in m.group(1).split(',')]
            r2 = [int(x.strip()) for x in m.group(2).split(',')]
            M = sp.Matrix([r1, r2])
            eigs = M.eigenvals()
            return str(list(eigs.keys())), f"Matrix({[r1,r2]}).eigenvals()"
        except: pass

    return None, None

# ── LLM SymPy code gen ────────────────────────────────────────────────
SYMPY_PROMPT = """Write Python sympy code to solve this math/physics question.
NO import statements — sympy is pre-imported as sp.
Last line MUST be: result = <numeric or symbolic answer>
Use: sp.symbols, sp.solve, sp.integrate, sp.diff, sp.Matrix, sp.factorial,
sp.binomial, sp.sqrt, sp.pi, sp.E, sp.sin, sp.cos, sp.exp, sp.log,
sp.Rational, sp.simplify, sp.N, sp.limit, sp.oo, sp.functions.combinatorial.numbers.stirling

Question: {q}

Python code only (no markdown, no imports, result= last line):"""

TRIGGER = [
    r'\b(solve|calculate|compute|evaluate|integrate|differentiate|find)\b',
    r'\b(equation|integral|derivative|matrix|eigenvalue|determinant|factorial)\b',
    r'\b(divide|permutation|combination|binomial|stirling)\b',
    r'[=√∫∑]', r'\d+\s*[\+\-\*/\^]\s*\d+', r'x\^?\d',
]

def should_trigger(q):
    return any(re.search(p, q.lower()) for p in TRIGGER)

def llm_sympy(question):
    raw  = llm(SYMPY_PROMPT.format(q=question), max_tokens=300)
    code = re.sub(r'```(?:python)?|```', '', raw).strip()
    code = "\n".join(l for l in code.splitlines()
                     if not l.strip().startswith(("import ","from ")))
    safe = {"__builtins__": builtins.__dict__, "sp": sp, "sympy": sp}
    try:
        exec(code, safe)
        result = safe.get("result")
        if result is not None:
            try: val = str(round(float(sp.N(result)), 6))
            except: val = str(result)
            return val, code, None
        return None, code, "result is None"
    except Exception as e:
        return None, code, str(e)

# ── Answer checker ────────────────────────────────────────────────────
def check(pred, gold, atype):
    p, g = str(pred).strip().lower(), str(gold).strip().lower()
    if atype == "bool":
        pb = p in ("true","yes","1","true.","correct")
        gb = g in ("true","yes","1")
        return pb == gb
    if atype in ("float","integer"):
        try:
            nums = re.findall(r'-?\d+\.?\d*(?:e[+-]?\d+)?', p)
            if not nums: return False
            pn, gn = float(nums[-1]), float(g)
            if gn == 0: return abs(pn) < 1e-4
            return abs(pn - gn) / abs(gn) < 0.05
        except: return False
    return g in p or p in g

# ── Main ──────────────────────────────────────────────────────────────
def main():
    data = json.load(open("data/theoremqa/test.json"))
    print(f"TheoremQA: {len(data)} questions")

    by_domain = {"math":[],"physics":[],"eecs":[]}
    for item in data:
        d = get_domain(item["Question"])
        if d in by_domain and len(by_domain[d]) < 10:
            by_domain[d].append(item)

    samples = by_domain["math"] + by_domain["physics"] + by_domain["eecs"]
    print(f"Selected: math={len(by_domain['math'])} physics={len(by_domain['physics'])} eecs={len(by_domain['eecs'])}")

    results = []
    sympy_attempts = sympy_succeeded = correct_sympy = correct_llm = total_correct = 0

    for item in tqdm(samples, desc="TheoremQA"):
        q       = item["Question"]
        gold    = item["Answer"]
        atype   = item.get("Answer_type","float")
        domain  = get_domain(q)
        method  = "llm"
        sympy_val = sympy_code = sympy_err = None

        # Step 1: direct SymPy (pattern-based, no LLM)
        if should_trigger(q):
            sympy_attempts += 1
            sympy_val, sympy_code = direct_sympy(q)
            if sympy_val:
                method = "sympy_direct"
                sympy_succeeded += 1
                safe_q = q[:60].encode('ascii','replace').decode()
                print(f"\n  [SYMPY DIRECT] {safe_q}")
                print(f"  result={sympy_val}  gold={gold}")
            else:
                # Step 2: LLM-generated SymPy code
                sympy_val, sympy_code, sympy_err = llm_sympy(q)
                if sympy_val:
                    method = "sympy_llm"
                    sympy_succeeded += 1
                    safe_q = q[:60].encode('ascii','replace').decode()
                    print(f"\n  [SYMPY LLM] {safe_q}")
                    print(f"  result={sympy_val}  gold={gold}")

        # Step 3: LLM answer (always run for comparison / fallback)
        llm_ans = llm(f"Answer in 1-10 words or give the number only:\n{q}", max_tokens=80)
        nums = re.findall(r'-?\d+\.?\d*(?:e[+-]?\d+)?', llm_ans)
        final = sympy_val if sympy_val else (nums[-1] if nums and atype in ("float","integer") else llm_ans[:100])

        ok = check(final, gold, atype)
        total_correct += ok
        if sympy_val: correct_sympy += ok
        else:         correct_llm   += ok

        results.append({
            "question": q, "gold": gold, "answer_type": atype, "domain": domain,
            "prediction": final, "correct": bool(ok), "method": method,
            "sympy_attempted": should_trigger(q),
            "sympy_succeeded": bool(sympy_val),
            "sympy_val": sympy_val, "sympy_code": sympy_code, "sympy_err": sympy_err,
            "llm_raw": llm_ans[:150],
        })
        time.sleep(0.2)

    n   = len(results)
    acc = round(100*total_correct/n, 1)
    domain_stats = {}
    for r in results:
        d = r["domain"]
        domain_stats.setdefault(d, {"n":0,"correct":0,"sympy_succeeded":0})
        domain_stats[d]["n"]              += 1
        domain_stats[d]["correct"]        += r["correct"]
        domain_stats[d]["sympy_succeeded"]+= r["sympy_succeeded"]

    summary = {
        "task": "Task B — TheoremQA + SymPy gate",
        "model": MODEL, "n": n,
        "accuracy_%": acc,
        "sympy_attempted_n":   sympy_attempts,
        "sympy_attempted_%":   round(100*sympy_attempts/n,1),
        "sympy_succeeded_n":   sympy_succeeded,
        "sympy_succeeded_%":   round(100*sympy_succeeded/max(sympy_attempts,1),1),
        "sympy_accuracy_%":    round(100*correct_sympy/max(sympy_succeeded,1),1),
        "llm_only_accuracy_%": round(100*correct_llm/max(n-sympy_succeeded,1),1),
        "gate_sympy_trigger":  sympy_attempts >= 10,
        "gate_accuracy":       acc >= 30,
        "domain_breakdown": {
            d: {"n":v["n"], "accuracy_%":round(100*v["correct"]/v["n"],1),
                "sympy_succeeded":v["sympy_succeeded"]}
            for d,v in domain_stats.items()
        }
    }

    print("\n" + "="*55)
    print("TASK B — THEOREMQA RESULTS")
    print("="*55)
    print(json.dumps(summary, indent=2))

    # Best SymPy example for paper
    sympy_ex = [r for r in results if r["sympy_succeeded"]]
    correct_ex= [r for r in sympy_ex if r["correct"]]
    example = (correct_ex or sympy_ex or results)[0]
    print("\n--- SYMPY EXAMPLE FOR PAPER ---")
    print(f"Q: {example['question'][:100]}")
    print(f"Method: {example['method']}  Predicted: {example['prediction']}  Gold: {example['gold']}  Correct: {example['correct']}")
    if example.get("sympy_code"):
        print(f"Code:\n{example['sympy_code'][:200]}")

    json.dump(results, open("results/task2_theoremqa.json","w"), indent=2)
    json.dump(summary, open("results/task2_summary.json","w"), indent=2)
    json.dump(example, open("results/sympy_example.json","w"), indent=2)

    print(f"\nGate — SymPy triggers ≥10: {'PASS' if summary['gate_sympy_trigger'] else 'FAIL'} ({sympy_attempts})")
    print(f"Gate — Accuracy ≥30%:      {'PASS' if summary['gate_accuracy'] else 'FAIL'} ({acc}%)")
    print(f"Saved: results/task2_summary.json + results/sympy_example.json")

if __name__ == "__main__":
    main()
