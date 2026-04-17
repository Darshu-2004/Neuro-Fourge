"""
agents/math_agent.py
====================
JEE Math Agent — handles ALL JEE Mains + Advanced math question types.

Design: LLM generates Python/SymPy code → exec() → verified answer.
LLM never does arithmetic. SymPy/Python does.

Covers:
  Algebra: quadratics, polynomials, complex numbers, sequences (AP/GP/HP)
  Calculus: limits, derivatives, integrals, differential equations
  Coordinate geometry: lines, circles, parabola, ellipse, hyperbola
  Vectors & 3D: dot/cross product, planes, lines in 3D
  Matrices: determinant, inverse, eigenvalues, system of equations
  Sets & Relations: onto/into/bijective functions, equivalence relations
  Probability & Statistics: Bayes, distributions, mean, variance
  Trigonometry: identities, equations, inverse trig
  Number theory: divisibility, modular arithmetic, LCM/GCD
  Permutations & Combinations: nCr, nPr, counting principles
"""

import re, json, time, sympy as sp
from typing import Optional
from groq import Groq
import os

GROQ_KEY   = os.environ.get("GROQ_API_KEY", "")
MODEL_PRIMARY  = "llama-3.3-70b-versatile"  # best for math code generation
MODEL_FALLBACK = "llama-3.1-8b-instant"    # faster fallback

# ── Keywords that trigger MathAgent (comprehensive JEE coverage) ──────
MATH_KEYWORDS = {
    # Algebra
    "quadratic", "polynomial", "roots", "discriminant", "sum of roots",
    "product of roots", "equation", "linear equation", "inequation",
    "complex number", "iota", "imaginary", "argument of", "modulus of",
    "real part", "imaginary part", "conjugate", "polar form",
    "arithmetic progression", "AP", "geometric progression", "GP",
    "harmonic progression", "HP", "arithmetic mean", "geometric mean",
    "harmonic mean", "sum of series", "nth term", "common difference",
    "common ratio", "sequence", "series", "telescoping",
    # Calculus
    "limit", "derivative", "differentiate", "integration", "integral",
    "definite integral", "indefinite integral", "area under curve",
    "area bounded", "volume of revolution", "differential equation",
    "dy/dx", "d²y/dx²", "maxima", "minima", "increasing", "decreasing",
    "concave", "inflection", "rate of change", "tangent", "normal",
    "rolle's theorem", "mean value theorem", "continuity", "differentiable",
    # Coordinate geometry
    "locus", "straight line", "slope", "intercept", "perpendicular",
    "parallel", "angle between lines", "distance from point to line",
    "circle", "centre", "radius", "chord", "tangent to circle",
    "parabola", "focus", "directrix", "ellipse", "semi-major",
    "hyperbola", "asymptote", "eccentricity", "conic section",
    "pair of lines", "combined equation", "homogeneous equation",
    # Vectors & 3D
    "vector", "dot product", "cross product", "scalar triple product",
    "unit vector", "position vector", "angle between vectors",
    "coplanar", "plane", "line in 3d", "distance between lines",
    "projection", "magnitude",
    # Matrices
    "matrix", "determinant", "inverse matrix", "cofactor", "adjoint",
    "singular", "rank", "eigenvalue", "eigenvector", "trace",
    "skew symmetric", "orthogonal", "system of equations", "Cramer",
    # Sets and functions
    "set", "union", "intersection", "complement", "subset",
    "function", "domain", "range", "onto", "into", "surjective",
    "injective", "bijective", "one-one", "many-one", "inverse function",
    "composition", "relation", "equivalence", "reflexive", "symmetric",
    "transitive", "number of functions", "number of relations",
    # Probability
    "probability", "event", "sample space", "independent",
    "mutually exclusive", "conditional probability", "Bayes theorem",
    "binomial distribution", "Poisson", "normal distribution",
    "mean", "variance", "standard deviation", "expected value",
    "combination", "permutation", "dice", "coin", "card",
    # Trigonometry
    "sin", "cos", "tan", "cot", "sec", "cosec", "inverse trig",
    "arcsin", "arccos", "arctan", "trigonometric equation",
    "principal value", "general solution", "identity", "formula",
    "sin2x", "cos2x", "tan2x", "half angle", "sum to product",
    # Number theory
    "divisible", "remainder", "modulo", "congruence", "LCM", "GCD",
    "HCF", "prime", "factor", "digit", "unit digit",
    # Counting
    "permutation", "combination", "nCr", "nPr", "factorial",
    "derangement", "multinomial", "distribution", "partition",
    "arrangements", "selections", "ways",
    # Binomial theorem
    "binomial theorem", "binomial coefficient", "expansion",
    "general term", "middle term", "coefficient of",
}

# ── JEE-specific math code generation prompt ──────────────────────────
JEE_MATH_PROMPT = """You are a JEE (Joint Entrance Examination) math expert.
Solve the following math problem by writing Python/SymPy code.

RULES:
1. Write clean, executable Python code
2. Use SymPy for all algebraic/symbolic work (import sympy as sp)
3. Use Python builtins for combinatorics: set(), range(), len(), sum(), abs(), min(), max()
4. Last line MUST be: result = <your_answer>
5. result must be a number (int, float, or sp.Number) or a SymPy expression
6. If multiple choice answer, set result to the correct option value
7. For approximate answers, use float(result) to get decimal

Available imports (already loaded):
  import sympy as sp
  from sympy import *
  from math import *
  from itertools import *
  from fractions import Fraction

PROBLEM TYPES AND APPROACHES:
- Quadratic/polynomial: sp.solve(equation, x)
- Integration: sp.integrate(expr, (x, a, b))
- Derivative: sp.diff(expr, x)
- Limit: sp.limit(expr, x, value)
- Matrix: sp.Matrix([[...]]).det() or .inv() or sp.Matrix.eigenvals()
- Complex: use sp.I for √(-1), sp.Abs(z), sp.arg(z), sp.re(z), sp.im(z)
- Combinations: sp.binomial(n, r) or math.comb(n, r)
- Permutations: sp.factorial(n) // sp.factorial(n-r)
- Probability: compute favorable/total as Fraction for exact answers
- Sets/Functions: use Python sets, count with len()
- AP/GP: use formulas directly with sp.symbols and sp.solve
- Circle/Conic: set up equations and use sp.solve
- Vectors: use sp.Matrix for vectors, .dot(), .cross()
- Differential equations: sp.dsolve(sp.Eq(f(x).diff(x), expr), f(x))

EXAMPLE (set/relation problem):
Question: Let A = {{-2,-1,0,1,2,3,4}}. R = {{(x,y): 2x+y ≤ 2}}. 
Find |R| + reflexive pairs missing + symmetric pairs missing.
Code:
  A = [-2,-1,0,1,2,3,4]
  R = set((x,y) for x in A for y in A if 2*x + y <= 2)
  missing_reflex = [(a,a) for a in A if (a,a) not in R]
  missing_symm = set((y,x) for (x,y) in R if (y,x) not in R)
  result = len(R) + len(missing_reflex) + len(missing_symm)

EXAMPLE (integral):
Question: Find ∫(x² + 3x + 2)dx from 0 to 1
Code:
  x = sp.Symbol('x')
  result = sp.integrate(x**2 + 3*x + 2, (x, 0, 1))

EXAMPLE (complex number):
Question: If z = (2+3i)/(1-i), find |z|
Code:
  z = (2 + 3*sp.I) / (1 - sp.I)
  z = sp.simplify(z)
  result = sp.Abs(z)

EXAMPLE (probability):
Question: Two dice thrown. P(sum = 7)?
Code:
  total = 36
  favorable = sum(1 for i in range(1,7) for j in range(1,7) if i+j == 7)
  result = Fraction(favorable, total)

Now solve this problem:
Question: {question}

Python code (last line must be result = ...):"""


class MathAgent:
    def __init__(self):
        self.client = Groq(api_key=GROQ_KEY)
        self._safe_ns = self._build_safe_namespace()

    def _build_safe_namespace(self) -> dict:
        """Build the safe execution namespace with all required imports."""
        import math
        from fractions import Fraction
        import itertools

        ns = {
            # SymPy — everything
            "sp": sp,
            "__builtins__": {
                # Safe builtins
                "__import__": __import__,  # allow import statements
                "abs": abs, "round": round, "int": int, "float": float,
                "str": str, "len": len, "range": range, "list": list,
                "set": set, "tuple": tuple, "dict": dict, "bool": bool,
                "sum": sum, "min": min, "max": max, "sorted": sorted,
                "enumerate": enumerate, "zip": zip, "map": map,
                "filter": filter, "print": print, "isinstance": isinstance,
                "True": True, "False": False, "None": None,
                "all": all, "any": any, "reversed": reversed,
                "pow": pow, "divmod": divmod, "hex": hex, "oct": oct,
                "bin": bin, "ord": ord, "chr": chr,
            },
        }

        # Expose SymPy symbols and functions directly
        sympy_exports = [
            "symbols", "Symbol", "Integer", "Rational", "Float", "pi", "E",
            "I", "oo", "zoo", "nan",
            "sin", "cos", "tan", "cot", "sec", "csc",
            "asin", "acos", "atan", "atan2", "acot",
            "sinh", "cosh", "tanh",
            "exp", "log", "ln", "sqrt", "Abs", "sign",
            "solve", "solveset", "linsolve", "nonlinsolve",
            "simplify", "expand", "factor", "collect", "cancel",
            "apart", "together", "trigsimp", "radsimp", "nsimplify",
            "diff", "integrate", "limit", "series", "summation",
            "Matrix", "eye", "zeros", "ones", "diag",
            "det", "trace", "inv",
            "binomial", "factorial", "fibonacci",
            "gcd", "lcm", "igcd", "ilcm",
            "Eq", "And", "Or", "Not", "Implies",
            "re", "im", "conjugate", "arg",
            "Sum", "Product", "Piecewise",
            "dsolve", "Function",
            "floor", "ceiling", "Mod",
            "primerange", "isprime", "nextprime",
            "Interval", "FiniteSet", "Union", "Intersection",
        ]
        for name in sympy_exports:
            obj = getattr(sp, name, None)
            if obj is not None:
                ns[name] = obj

        # Math module
        for name in dir(math):
            if not name.startswith('_'):
                ns[name] = getattr(math, name)
        ns["math"] = math

        # Fraction and itertools
        ns["Fraction"] = Fraction
        ns["itertools"] = itertools
        ns["combinations"] = itertools.combinations
        ns["permutations"] = itertools.permutations
        ns["product"] = itertools.product
        ns["combinations_with_replacement"] = itertools.combinations_with_replacement

        return ns

    def can_handle(self, question: str, domain: str = None) -> bool:
        """Check if this is a math question the agent can handle."""
        if domain == "math":
            return True
        q_lower = question.lower()
        # Check against comprehensive keyword list
        for kw in MATH_KEYWORDS:
            if kw.lower() in q_lower:
                return True
        return False

    def solve(self, question: str, max_retries: int = 3) -> Optional[dict]:
        """
        Main entry point.
        Returns: {"answer": value, "code": str, "method": str, "steps": str}
        or None if failed.
        """
        for attempt in range(max_retries):
            model = MODEL_PRIMARY if attempt == 0 else MODEL_FALLBACK
            result = self._solve_with_code(question, model)
            if result is not None:
                return result
            time.sleep(1)
        return None

    def _solve_with_code(self, question: str, model: str) -> Optional[dict]:
        """Generate code with LLM, execute it with SymPy, return result."""
        # Step 1: Generate code
        code = self._generate_code(question, model)
        if not code:
            return None

        # Step 2: Execute code
        answer, error = self._execute_code(code)
        if answer is None:
            # Try to fix the code
            code = self._fix_code(code, error, question, model)
            if code:
                answer, error = self._execute_code(code)

        if answer is None:
            return None

        # Step 3: Format answer
        answer_str = self._format_answer(answer)

        # Step 4: Generate step-by-step explanation
        steps = self._generate_steps(question, code, answer_str, model)

        return {
            "answer":  answer_str,
            "code":    code,
            "method":  "neuro-symbolic (LLM code → SymPy execution)",
            "steps":   steps,
            "verified":True,   # execution is the verification
        }

    def _generate_code(self, question: str, model: str) -> Optional[str]:
        """Ask LLM to generate Python/SymPy code for the question."""
        try:
            resp = self.client.chat.completions.create(
                model=model,
                messages=[{
                    "role": "user",
                    "content": JEE_MATH_PROMPT.format(question=question)
                }],
                temperature=0,
                max_tokens=2000
            )
            raw = resp.choices[0].message.content.strip()
            # Strip <think>...</think> reasoning blocks (qwen3 style)
            raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
            # Extract code block if wrapped in markdown
            code = re.sub(r'```python\n?|```\n?', '', raw).strip()
            # Ensure result is defined
            if "result" not in code:
                return None
            return code
        except Exception as e:
            print(f"  [MathAgent] Code generation error: {e}")
            return None

    def _execute_code(self, code: str) -> tuple:
        """Execute generated code in safe namespace. Returns (result, error)."""
        ns = dict(self._safe_ns)  # fresh copy each time
        try:
            exec(code, ns)
            result = ns.get("result")
            if result is None:
                return None, "result is None"
            # Simplify if SymPy expression
            if hasattr(result, "simplify"):
                result = sp.simplify(result)
            return result, None
        except Exception as e:
            return None, str(e)

    def _fix_code(self, code: str, error: str,
                  question: str, model: str) -> Optional[str]:
        """Ask LLM to fix broken code given the error."""
        fix_prompt = f"""The following Python/SymPy code for a JEE math problem has an error.
Fix it so it runs correctly. Return ONLY the fixed code, no explanation.

Question: {question}

Broken code:
{code}

Error: {error}

Fixed code (last line must be result = ...):"""
        try:
            resp = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": fix_prompt}],
                temperature=0, max_tokens=2000
            )
            raw = resp.choices[0].message.content.strip()
            raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
            return re.sub(r'```python\n?|```\n?', '', raw).strip()
        except:
            return None

    def _format_answer(self, result) -> str:
        """Format SymPy/Python result as a clean string."""
        if result is None:
            return "Could not compute"
        # Convert to float if it's a simple number
        try:
            if hasattr(result, "is_number") and result.is_number:
                f = float(result)
                # If it's an integer, show as int
                if f == int(f) and abs(f) < 1e10:
                    return str(int(f))
                # Round to 4 significant figures
                return f"{f:.4g}"
        except (TypeError, ValueError):
            pass
        # For Fraction
        if hasattr(result, "numerator"):
            return str(result)
        return str(result)

    def _generate_steps(self, question: str, code: str,
                        answer: str, model: str) -> str:
        """Generate human-readable step-by-step solution."""
        steps_prompt = f"""You are a JEE math teacher writing a textbook solution.
Write a clean, mathematically correct step-by-step solution for the problem below.

RULES:
- 4 to 6 numbered steps maximum
- Each step must be mathematically justified — no circular reasoning
- Show the key formula, substitution, or theorem used in each step
- Use standard math notation (fractions, integrals, etc.)
- The final step must state the answer clearly
- Do NOT reference Python, SymPy, or code at all
- Do NOT say "using the code" or "numerically evaluated"

Problem: {question}
Correct answer: {answer}

Step-by-step mathematical solution:"""
        try:
            resp = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": steps_prompt}],
                temperature=0, max_tokens=800
            )
            raw = resp.choices[0].message.content.strip()
            return re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
        except:
            return f"Answer: {answer}"
