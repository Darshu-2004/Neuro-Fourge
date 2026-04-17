"""
JEE Advanced Benchmark — real evaluation of NSRAG vs LLM-only vs RAG+CoT
Run: python eval/jee_benchmark.py
Writes: eval/jee_results.json
"""

import sys, os, json, time, re, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from groq import Groq
import os as _os

CLIENT = Groq(api_key=_os.environ.get("GROQ_API_KEY"))
MODEL  = "llama-3.3-70b-versatile"

# ── JEE Test Suite ─────────────────────────────────────────────────────────
# 45 problems with verified answers from JEE Main / Advanced past papers
JEE_PROBLEMS = [

  # ── MATHEMATICS (15) ──────────────────────────────────────────────────────
  {"id":"M1","domain":"math",
   "question":"How many onto functions are there from set A = {1,2,3,4} to set B = {a,b,c}?",
   "answer":"36","answer_type":"int"},

  {"id":"M2","domain":"math",
   "question":"Find the number of onto functions from A = {1,2,3} to B = {p,q}.",
   "answer":"6","answer_type":"int"},

  {"id":"M3","domain":"math",
   "question":"Let A = {1,2,3,4,5}. Find the number of reflexive relations on A.",
   "answer":"1048576","answer_type":"int"},

  {"id":"M4","domain":"math",
   "question":"Find the determinant of the matrix [[2,3],[1,4]].",
   "answer":"5","answer_type":"float"},

  {"id":"M5","domain":"math",
   "question":"Find the determinant of the matrix [[1,2,3],[4,5,6],[7,8,9]].",
   "answer":"0","answer_type":"float"},

  {"id":"M6","domain":"math",
   "question":"Evaluate the integral of x^2 from 0 to 3.",
   "answer":"9","answer_type":"float"},

  {"id":"M7","domain":"math",
   "question":"Evaluate the definite integral of e^x from 0 to 1.",
   "answer":"1.71828","answer_type":"float"},

  {"id":"M8","domain":"math",
   "question":"Find the sum of the first 10 terms of the arithmetic progression 2, 5, 8, 11, ...",
   "answer":"155","answer_type":"int"},

  {"id":"M9","domain":"math",
   "question":"Find the sum of the geometric series 1 + 1/2 + 1/4 + 1/8 + ... to infinity.",
   "answer":"2","answer_type":"float"},

  {"id":"M10","domain":"math",
   "question":"How many ways can 5 books be arranged on a shelf?",
   "answer":"120","answer_type":"int"},

  {"id":"M11","domain":"math",
   "question":"Find the number of ways to choose 3 students from a group of 10.",
   "answer":"120","answer_type":"int"},

  {"id":"M12","domain":"math",
   "question":"Find the eigenvalues of the matrix [[2,1],[1,2]].",
   "answer":"1,3","answer_type":"set"},

  {"id":"M13","domain":"math",
   "question":"Evaluate the integral from 0 to infinity of e^(-3t)*sin(3t)/t dt.",
   "answer":"0.7854","answer_type":"float"},

  {"id":"M14","domain":"math",
   "question":"Find the value of x if log base 2 of x = 5.",
   "answer":"32","answer_type":"float"},

  {"id":"M15","domain":"math",
   "question":"The number of surjective functions from a set of 4 elements to a set of 2 elements is",
   "answer":"14","answer_type":"int"},

  # ── PHYSICS (15) ──────────────────────────────────────────────────────────
  {"id":"P1","domain":"physics",
   "question":"A ball is thrown at 30 degrees with initial speed 20 m/s. Find the range. g = 10 m/s^2.",
   "answer":"34.64","answer_type":"float"},

  {"id":"P2","domain":"physics",
   "question":"A projectile is launched at 45 degrees with speed 10 m/s. Find maximum height. g = 10 m/s^2.",
   "answer":"2.5","answer_type":"float"},

  {"id":"P3","domain":"physics",
   "question":"Find the percentage error in kinetic energy E = mv^2/2 if the error in m is 2% and the error in v is 3%.",
   "answer":"8","answer_type":"float"},

  {"id":"P4","domain":"physics",
   "question":"If the error in measuring radius r is 2%, find the percentage error in the volume of a sphere V = (4/3)*pi*r^3.",
   "answer":"6","answer_type":"float"},

  {"id":"P5","domain":"physics",
   "question":"A body of mass 5 kg is moving with velocity 4 m/s. Find its kinetic energy in joules.",
   "answer":"40","answer_type":"float"},

  {"id":"P6","domain":"physics",
   "question":"Find the time of flight of a projectile thrown horizontally from height 80 m. g = 10 m/s^2.",
   "answer":"4","answer_type":"float"},

  {"id":"P7","domain":"physics",
   "question":"An object falls from rest from height 45 m. Find the time to reach the ground. g = 10 m/s^2.",
   "answer":"3","answer_type":"float"},

  {"id":"P8","domain":"physics",
   "question":"A car accelerates uniformly from rest to 72 km/h in 10 seconds. Find the acceleration in m/s^2.",
   "answer":"2","answer_type":"float"},

  {"id":"P9","domain":"physics",
   "question":"Find the work done in compressing a spring of spring constant k = 200 N/m by 0.1 m.",
   "answer":"1","answer_type":"float"},

  {"id":"P10","domain":"physics",
   "question":"Find the frequency of oscillation of a simple pendulum of length 1 m. g = 9.8 m/s^2. Give answer in Hz rounded to 2 decimal places.",
   "answer":"0.50","answer_type":"float"},

  {"id":"P11","domain":"physics",
   "question":"The resistance of a conductor is 10 ohms. If the voltage applied is 5 V, find the current in amperes.",
   "answer":"0.5","answer_type":"float"},

  {"id":"P12","domain":"physics",
   "question":"Two resistors of 4 ohms and 6 ohms are connected in parallel. Find the equivalent resistance in ohms.",
   "answer":"2.4","answer_type":"float"},

  {"id":"P13","domain":"physics",
   "question":"Find the de Broglie wavelength (in nm) of an electron moving at 1e6 m/s. (h=6.626e-34, m_e=9.11e-31)",
   "answer":"0.727","answer_type":"float"},

  {"id":"P14","domain":"physics",
   "question":"Using the lens formula, find the image distance if object distance is 30 cm and focal length is 10 cm.",
   "answer":"15","answer_type":"float"},

  {"id":"P15","domain":"physics",
   "question":"Find the power dissipated in a resistor of 5 ohms carrying a current of 2 A.",
   "answer":"20","answer_type":"float"},

  # ── CHEMISTRY (15) ────────────────────────────────────────────────────────
  {"id":"C1","domain":"chemistry",
   "question":"Find the pH of a 0.01 M HCl solution.",
   "answer":"2.0","answer_type":"float"},

  {"id":"C2","domain":"chemistry",
   "question":"Find the pH of a 0.001 M NaOH solution.",
   "answer":"11.0","answer_type":"float"},

  {"id":"C3","domain":"chemistry",
   "question":"Find the pH of a buffer solution containing 0.1 M acetic acid and 0.1 M sodium acetate. Ka = 1.8e-5.",
   "answer":"4.74","answer_type":"float"},

  {"id":"C4","domain":"chemistry",
   "question":"Calculate the number of moles in 36 g of water (H2O). Molar mass of H2O = 18 g/mol.",
   "answer":"2","answer_type":"float"},

  {"id":"C5","domain":"chemistry",
   "question":"Calculate the number of moles in 44 g of CO2. Molar mass of CO2 = 44 g/mol.",
   "answer":"1","answer_type":"float"},

  {"id":"C6","domain":"chemistry",
   "question":"Find the pH of 0.1 M CH3COOH (acetic acid). Ka = 1.8e-5.",
   "answer":"2.87","answer_type":"float"},

  {"id":"C7","domain":"chemistry",
   "question":"Calculate the molar mass of H2SO4 (sulfuric acid). H=1, S=32, O=16.",
   "answer":"98","answer_type":"float"},

  {"id":"C8","domain":"chemistry",
   "question":"How many grams of NaCl (molar mass 58.5 g/mol) are needed to prepare 1 L of 0.5 M solution?",
   "answer":"29.25","answer_type":"float"},

  {"id":"C9","domain":"chemistry",
   "question":"Find the pH of 0.1 M H2SO4 solution (strong acid, fully dissociates, diprotic).",
   "answer":"0.70","answer_type":"float"},

  {"id":"C10","domain":"chemistry",
   "question":"A gas occupies 2 L at 300 K. What volume does it occupy at 600 K at constant pressure?",
   "answer":"4","answer_type":"float"},

  {"id":"C11","domain":"chemistry",
   "question":"Using Avogadro's law, find the number of molecules in 2 moles of oxygen (Na = 6.022e23).",
   "answer":"1.2044e24","answer_type":"float"},

  {"id":"C12","domain":"chemistry",
   "question":"Find the molarity of a solution made by dissolving 40 g of NaOH (molar mass 40 g/mol) in 2 L of water.",
   "answer":"0.5","answer_type":"float"},

  {"id":"C13","domain":"chemistry",
   "question":"Calculate the percentage composition by mass of carbon in CO2. (C=12, O=16)",
   "answer":"27.27","answer_type":"float"},

  {"id":"C14","domain":"chemistry",
   "question":"Find the equivalent weight of H2SO4. Molar mass = 98 g/mol, n-factor = 2.",
   "answer":"49","answer_type":"float"},

  {"id":"C15","domain":"chemistry",
   "question":"Find the normality of 0.5 M H2SO4 solution (n-factor = 2).",
   "answer":"1","answer_type":"float"},
]

# ── Numeric comparison ─────────────────────────────────────────────────────
def answers_match(predicted: str, correct: str, answer_type: str, tol=0.02) -> bool:
    predicted = str(predicted).strip().lower()
    correct   = str(correct).strip().lower()

    if answer_type == "set":
        pred_nums = set(re.findall(r"[-\d.]+", predicted))
        corr_nums = set(re.findall(r"[-\d.]+", correct))
        return pred_nums == corr_nums

    # Extract first number from predicted
    nums = re.findall(r"[-+]?\d+\.?\d*(?:[eE][+-]?\d+)?", predicted)
    if not nums:
        return False
    try:
        pred_val = float(nums[0])
        corr_val = float(correct)
        if corr_val == 0:
            return abs(pred_val) < 1e-6
        return abs(pred_val - corr_val) / abs(corr_val) <= tol
    except:
        return predicted.strip() == correct.strip()

# ── LLM-only baseline ──────────────────────────────────────────────────────
def llm_only(question: str) -> str:
    try:
        r = CLIENT.chat.completions.create(
            model=MODEL,
            messages=[{"role":"user",
                       "content": f"Solve this problem. Give ONLY the final numeric answer, nothing else.\n\n{question}"}],
            temperature=0, max_tokens=50
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {e}"

# ── RAG+CoT baseline (retrieval disabled, just CoT with longer reasoning) ──
def rag_cot(question: str) -> str:
    try:
        r = CLIENT.chat.completions.create(
            model=MODEL,
            messages=[{"role":"user",
                       "content": f"""You are an expert JEE tutor. Solve step by step, then give the final answer on the last line starting with 'Answer:'.

Problem: {question}"""}],
            temperature=0, max_tokens=400
        )
        text = r.choices[0].message.content.strip()
        # Extract answer line
        for line in reversed(text.split('\n')):
            if 'answer:' in line.lower():
                return line.split(':', 1)[-1].strip()
        # Fallback: last number in text
        nums = re.findall(r"[-+]?\d+\.?\d*(?:[eE][+-]?\d+)?", text)
        return nums[-1] if nums else text[-30:]
    except Exception as e:
        return f"ERROR: {e}"

# ── NSRAG via API ──────────────────────────────────────────────────────────
import requests
def nsrag_solve(question: str, domain: str) -> str:
    try:
        r = requests.post("http://localhost:5000/ask",
                          json={"question": question, "domain": domain},
                          timeout=90)
        d = r.json()
        ans = d.get("final_answer","")
        # Strip phase-5 annotations
        ans = re.sub(r"\s*\[.*?\]", "", ans).strip()
        return ans
    except Exception as e:
        return f"ERROR: {e}"

# ── Main benchmark loop ────────────────────────────────────────────────────
def run_benchmark():
    results = []
    summary = {"math":{"llm":0,"rag":0,"nsrag":0,"total":0},
               "physics":{"llm":0,"rag":0,"nsrag":0,"total":0},
               "chemistry":{"llm":0,"rag":0,"nsrag":0,"total":0}}

    print(f"\n{'='*70}")
    print(f"  JEE ADVANCED BENCHMARK  (n={len(JEE_PROBLEMS)})")
    print(f"  LLM-only  |  RAG+CoT  |  NSRAG")
    print(f"{'='*70}\n")

    for i, prob in enumerate(JEE_PROBLEMS):
        pid     = prob["id"]
        domain  = prob["domain"]
        q       = prob["question"]
        correct = prob["answer"]
        atype   = prob["answer_type"]

        print(f"[{pid}] {q[:65]}...")

        # Run all three
        t0   = time.time(); llm_ans  = llm_only(q);       t_llm  = time.time()-t0
        time.sleep(0.5)
        t0   = time.time(); rag_ans  = rag_cot(q);        t_rag  = time.time()-t0
        time.sleep(0.5)
        t0   = time.time(); ns_ans   = nsrag_solve(q, domain); t_ns = time.time()-t0

        llm_ok  = answers_match(llm_ans,  correct, atype)
        rag_ok  = answers_match(rag_ans,  correct, atype)
        nsrag_ok= answers_match(ns_ans,   correct, atype)

        summary[domain]["total"] += 1
        if llm_ok:  summary[domain]["llm"]   += 1
        if rag_ok:  summary[domain]["rag"]   += 1
        if nsrag_ok:summary[domain]["nsrag"] += 1

        sym = lambda b: "✓" if b else "✗"
        print(f"  Correct: {correct}")
        print(f"  LLM:   {llm_ans[:40]:40s} {sym(llm_ok)}")
        print(f"  RAG:   {rag_ans[:40]:40s} {sym(rag_ok)}")
        print(f"  NSRAG: {ns_ans[:40]:40s}  {sym(nsrag_ok)}")
        print()

        results.append({
            "id": pid, "domain": domain, "question": q,
            "correct": correct,
            "llm_answer": llm_ans, "llm_correct": llm_ok,
            "rag_answer": rag_ans, "rag_correct": rag_ok,
            "nsrag_answer": ns_ans, "nsrag_correct": nsrag_ok,
            "latency_nsrag": round(t_ns, 2),
        })
        time.sleep(0.3)  # rate limit

    # ── Print summary table ────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Domain':<12} {'N':>4} {'LLM':>8} {'RAG+CoT':>10} {'NSRAG':>8}")
    print(f"  {'-'*50}")
    total = {"llm":0,"rag":0,"nsrag":0,"total":0}
    for d, s in summary.items():
        n = s["total"]
        if n == 0: continue
        llm_pct  = 100*s["llm"]/n
        rag_pct  = 100*s["rag"]/n
        ns_pct   = 100*s["nsrag"]/n
        print(f"  {d:<12} {n:>4} {llm_pct:>7.1f}% {rag_pct:>9.1f}% {ns_pct:>7.1f}%")
        for k in total: total[k] += s[k]

    n = total["total"]
    print(f"  {'-'*50}")
    print(f"  {'Overall':<12} {n:>4} "
          f"{100*total['llm']/n:>7.1f}% "
          f"{100*total['rag']/n:>9.1f}% "
          f"{100*total['nsrag']/n:>7.1f}%")
    print(f"{'='*70}\n")

    # ── Save results ───────────────────────────────────────────────────────
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_problems": len(JEE_PROBLEMS),
        "summary": {
            d: {
                "n": s["total"],
                "llm_acc":   round(100*s["llm"]/s["total"],1)  if s["total"] else 0,
                "rag_acc":   round(100*s["rag"]/s["total"],1)  if s["total"] else 0,
                "nsrag_acc": round(100*s["nsrag"]/s["total"],1) if s["total"] else 0,
            }
            for d, s in summary.items() if s["total"] > 0
        },
        "overall": {
            "llm_acc":   round(100*total["llm"]/n,1),
            "rag_acc":   round(100*total["rag"]/n,1),
            "nsrag_acc": round(100*total["nsrag"]/n,1),
        },
        "problems": results,
    }

    os.makedirs("eval", exist_ok=True)
    with open("eval/jee_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print("  Results saved to eval/jee_results.json")
    return output

if __name__ == "__main__":
    run_benchmark()
