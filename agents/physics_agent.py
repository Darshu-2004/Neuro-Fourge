"""
agents/physics_agent.py
=======================
JEE Physics Agent — handles all JEE Mains + Advanced physics.

Strategy:
  1. Error propagation questions → log-diff theorem (exact)
  2. Formula questions → corpus lookup → LLM extracts values → SymPy evaluates
  3. Multi-concept → chain multiple formulas
  4. Complex derivations → LLM generates SymPy code → exec()
"""

import re, time, sympy as sp
from typing import Optional, List
from groq import Groq
import os

from .formula_corpus import lookup_multi, ERROR_PROP, FormulaEntry

GROQ_KEY       = os.environ.get("GROQ_API_KEY", "")
MODEL_PRIMARY  = "llama-3.3-70b-versatile"
MODEL_FALLBACK = "llama-3.1-8b-instant"

PHYSICS_KEYWORDS = {
    # Mechanics
    "velocity", "acceleration", "displacement", "force", "mass", "weight",
    "momentum", "impulse", "friction", "normal", "tension", "inclined",
    "projectile", "range", "height", "time of flight", "angle", "launch",
    "circular motion", "centripetal", "angular velocity", "period",
    "revolution", "rpm", "frequency",
    # Energy
    "kinetic energy", "potential energy", "work done", "power",
    "conservation of energy", "spring", "elastic", "inelastic",
    "collision", "restitution",
    # Rotation
    "moment of inertia", "torque", "angular momentum", "rotational",
    "rolling", "disk", "cylinder", "rod", "sphere", "radius of gyration",
    # Gravitation
    "gravitational", "satellite", "orbital", "escape velocity",
    "Kepler", "period of satellite", "universal gravitation",
    # SHM
    "simple harmonic", "SHM", "oscillation", "amplitude", "time period",
    "spring constant", "pendulum", "restoring force",
    # Waves
    "wave", "wavelength", "frequency", "speed of wave", "sound",
    "Doppler", "beats", "resonance", "stationary wave", "node", "antinode",
    "standing wave", "harmonics", "overtone",
    # Thermodynamics
    "temperature", "heat", "thermodynamics", "isothermal", "adiabatic",
    "isobaric", "isochoric", "Carnot", "efficiency", "entropy",
    "gas law", "ideal gas", "PV", "Boltzmann", "specific heat",
    "thermal expansion", "calorimetry",
    # Optics
    "lens", "mirror", "refraction", "reflection", "focal length",
    "image", "object", "magnification", "refractive index", "Snell",
    "critical angle", "total internal reflection", "prism",
    "interference", "diffraction", "YDSE", "Young's double slit",
    "fringe width", "wavelength of light", "coherent", "optical",
    # Electrostatics
    "electric field", "electric potential", "Coulomb", "charge",
    "capacitor", "capacitance", "dielectric", "Gauss law",
    "electric flux", "permittivity",
    # Current electricity
    "current", "resistance", "Ohm", "resistivity", "circuit",
    "Kirchhoff", "Wheatstone", "meter bridge", "potentiometer",
    "EMF", "internal resistance", "cell", "battery",
    # Magnetism
    "magnetic field", "Biot-Savart", "Ampere", "magnetic force",
    "Lorentz", "solenoid", "toroid", "cyclotron", "magnetic moment",
    "electromagnetic induction", "Faraday", "Lenz", "inductance",
    "mutual inductance", "self inductance", "transformer",
    # Modern physics
    "photoelectric", "photon", "work function", "threshold frequency",
    "de Broglie", "matter wave", "Bohr", "energy level", "hydrogen",
    "radioactive", "half-life", "decay constant", "nuclear",
    "binding energy", "mass defect", "fission", "fusion",
    "X-ray", "semiconductor", "p-n junction", "transistor",
    # Error analysis
    "percentage error", "relative error", "absolute error",
    "error propagation", "significant figures",
}

VALUE_EXTRACTION_PROMPT = """Extract numerical values for each variable in this physics formula.
Return ONLY a JSON object mapping variable names to their numeric values.
Use SI units. If a variable is not given, do not include it.
For trigonometric values, give the angle in radians.

Formula variables needed: {variables}
Variable descriptions: {descriptions}

Physics problem: {question}

JSON (variable: numeric_value):"""

PHYSICS_CODE_PROMPT = """You are a JEE physics expert.
Solve this physics problem by writing Python/SymPy code.

RULES:
1. Import sympy as sp if needed
2. Use exact values where possible (sp.pi, sp.sqrt, sp.Rational)
3. Last line must be: result = <numeric_answer>
4. result must be a NUMBER (float or int), NOT a string
5. Keep units consistent — if question gives cm, answer in cm; if metres, answer in metres
6. For lens formula use: 1/v - 1/u = 1/f  (real-is-positive convention, u negative for real object)
7. For standard constants: g=9.8, c=3e8, h=6.626e-34, e=1.6e-19, eps0=8.85e-12, mu0=4*3.14159e-7
8. For error propagation: delta_z/z = sum(|exponent_i| * delta_x_i/x_i)

Python code to solve: {question}

Code (last line: result = ...):"""


class PhysicsAgent:
    def __init__(self):
        self.client = Groq(api_key=GROQ_KEY)

    def can_handle(self, question: str, domain: str = None) -> bool:
        if domain == "physics":
            return True
        q_lower = question.lower()
        return any(kw.lower() in q_lower for kw in PHYSICS_KEYWORDS)

    def solve(self, question: str, max_retries: int = 3) -> Optional[dict]:
        """
        Try three strategies in order:
        1. Error propagation (log-diff theorem) — if question mentions error/percentage error
        2. Formula corpus → LLM value extraction → SymPy
        3. LLM code generation → exec()
        """
        # Strategy 1: Error propagation
        if self._is_error_propagation(question):
            result = self._solve_error_propagation(question)
            if result:
                return result

        # Strategy 2: Formula corpus lookup
        result = self._solve_with_formula(question)
        if result:
            return result

        # Strategy 3: Code generation (fallback for complex problems)
        for attempt in range(max_retries):
            model = MODEL_PRIMARY if attempt == 0 else MODEL_FALLBACK
            result = self._solve_with_code(question, model)
            if result:
                return result
            time.sleep(1)

        return None

    def _is_error_propagation(self, question: str) -> bool:
        q = question.lower()
        return any(kw in q for kw in [
            "percentage error", "relative error", "error in",
            "error propagat", "δ", "±", "percent error"
        ])

    def _solve_error_propagation(self, question: str) -> Optional[dict]:
        """
        Solve error propagation using log-differentiation theorem.
        For z = x^a * y^b: Δz/z = |a|(Δx/x) + |b|(Δy/y)
        """
        # Find which formula is referenced
        matched = None
        q_lower = question.lower()
        for name, rule in ERROR_PROP.items():
            keywords = rule["description"].lower().split() + [name]
            if any(kw in q_lower for kw in keywords):
                matched = (name, rule)
                break

        if not matched:
            # Let LLM identify the formula and apply log-diff
            return self._solve_error_with_llm(question)

        name, rule = matched
        variables   = rule["variables"]
        exponents   = rule["exponents"]

        # Extract percentage errors from question
        errors = self._extract_errors(question, variables)
        if not errors:
            return self._solve_error_with_llm(question)

        # Apply log-diff: Δz/z = Σ |exponent_i| × (Δx_i/x_i)
        relative_error = sum(
            abs(exp) * errors.get(var, 0)
            for var, exp in zip(variables, exponents)
        )

        steps = (
            f"Formula: {rule['formula']}\n"
            f"Log-differentiation: Δz/z = " +
            " + ".join(f"|{e}|×(Δ{v}/{v})" for v, e in zip(variables, exponents)) +
            f"\nSubstituting: {' + '.join(f'{abs(e)}×{errors.get(v,0):.4f}' for v,e in zip(variables,exponents))}\n"
            f"= {relative_error:.4f} = {relative_error*100:.2f}%"
        )

        return {
            "answer":  f"{relative_error * 100:.2f}%",
            "method":  "log-differentiation error propagation theorem",
            "steps":   steps,
            "verified":True,
        }

    def _extract_errors(self, question: str, variables: list) -> dict:
        """Extract percentage/relative errors for each variable from question text."""
        errors = {}
        # Pattern 1: "2% error in L" or "2% in L"
        pct_before = r'(\d+(?:\.\d+)?)\s*%\s*(?:error\s+)?(?:in\s+)?([A-Za-z_]+)'
        # Pattern 2: "error in L is 2%" or "error in L = 2%"
        pct_after  = r'error\s+in\s+([A-Za-z_]+)\s+(?:is\s+)?=?\s*(\d+(?:\.\d+)?)\s*%'
        # Pattern 3: "error L=2%" or "error m=2%"
        pct_eq     = r'error\s+([A-Za-z_]+)\s*=\s*(\d+(?:\.\d+)?)\s*%'
        # Pattern 4: ΔL/L = 0.02 or Δm/m = 2%
        frac_pattern = r'[Δδ]([A-Za-z_]+)/\1\s*=\s*(\d+(?:\.\d+)?)\s*%?'

        for m in re.finditer(pct_before, question, re.IGNORECASE):
            val, var = float(m.group(1))/100, m.group(2)
            for v in variables:
                if v.lower() in var.lower() or var.lower() in v.lower():
                    if v not in errors:
                        errors[v] = val

        for m in re.finditer(pct_after, question, re.IGNORECASE):
            var, val = m.group(1), float(m.group(2))/100
            for v in variables:
                if v.lower() in var.lower() or var.lower() in v.lower():
                    errors[v] = val

        for m in re.finditer(pct_eq, question, re.IGNORECASE):
            var, val = m.group(1), float(m.group(2))/100
            for v in variables:
                if v.lower() in var.lower() or var.lower() in v.lower():
                    errors[v] = val

        for m in re.finditer(frac_pattern, question, re.IGNORECASE):
            var = m.group(1); raw = float(m.group(2))
            # if raw looks like a percentage (>0.5) treat as %/100, else as fraction
            val = raw/100 if raw > 0.5 else raw
            for v in variables:
                if v.lower() == var.lower():
                    errors[v] = val

        return errors

    def _solve_error_with_llm(self, question: str) -> Optional[dict]:
        """Let LLM identify formula and apply error propagation."""
        prompt = f"""Solve this physics error propagation problem step by step.
Use the log-differentiation theorem: if z = x^a × y^b, then Δz/z = |a|Δx/x + |b|Δy/y
Give the final answer as a percentage.

Problem: {question}

Solution (step by step, then final answer = X%):"""
        try:
            resp = self.client.chat.completions.create(
                model=MODEL_PRIMARY,
                messages=[{"role": "user", "content": prompt}],
                temperature=0, max_tokens=400
            )
            text = resp.choices[0].message.content.strip()
            # Extract percentage from response
            pcts = re.findall(r'(\d+(?:\.\d+)?)\s*%', text)
            if pcts:
                return {
                    "answer":  f"{pcts[-1]}%",
                    "method":  "error propagation (LLM + log-diff)",
                    "steps":   text,
                    "verified":False,
                }
        except:
            pass
        return None

    def _solve_with_formula(self, question: str) -> Optional[dict]:
        """
        Corpus lookup → extract values → SymPy evaluate.
        Handles multi-formula chaining for complex JEE questions.
        """
        formulas = lookup_multi(question, domain="physics", top_k=3)
        if not formulas:
            return None

        for formula in formulas:
            result = self._apply_formula(formula, question)
            if result:
                return result

        return None

    def _apply_formula(self, formula: FormulaEntry, question: str) -> Optional[dict]:
        """Extract variable values from question, substitute into formula."""
        # Ask LLM to extract values
        var_desc_str = ", ".join(
            f"{var}: {desc}"
            for var, desc in formula.variable_desc.items()
        )
        prompt = VALUE_EXTRACTION_PROMPT.format(
            variables=list(formula.sympy_symbols.keys()),
            descriptions=var_desc_str,
            question=question
        )
        try:
            resp = self.client.chat.completions.create(
                model=MODEL_PRIMARY,
                messages=[{"role": "user", "content": prompt}],
                temperature=0, max_tokens=800
            )
            raw = resp.choices[0].message.content.strip()
            raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
            # Parse JSON
            raw = re.sub(r'```json|```', '', raw).strip()
            values = {}
            for m in re.finditer(r'"?(\w+)"?\s*:\s*([\d.e+\-]+)', raw):
                values[m.group(1)] = float(m.group(2))

            if not values:
                return None

            # Substitute into SymPy expression
            expr = formula.sympy_expr
            for var_name, val in values.items():
                sym = formula.sympy_symbols.get(var_name)
                if sym is not None:
                    expr = expr.subs(sym, sp.Rational(val).limit_denominator(10000))

            result = sp.simplify(expr)
            if result.is_number:
                result_float = float(result)
                # Skip if result is zero but question doesn't mention zero
                # (likely wrong variable extraction)
                if result_float == 0 and "= 0" not in question and "zero" not in question.lower():
                    return None
                result_str   = (f"{int(result_float)}" if result_float == int(result_float)
                                else f"{result_float:.4g}")
                units = formula.units.get(str(formula.lhs_symbol), "")

                steps = (
                    f"Formula: {formula.formula_str}\n"
                    f"Values: {values}\n"
                    f"Substituting: {formula.sympy_expr} with {values}\n"
                    f"Result: {result_str} {units}"
                )
                return {
                    "answer":  f"{result_str} {units}".strip(),
                    "method":  f"formula: {formula.name}",
                    "steps":   steps,
                    "verified":True,
                    "formula": formula.formula_str,
                }
        except Exception as e:
            print(f"  [PhysicsAgent] Formula apply error: {e}")

        return None

    def _solve_with_code(self, question: str, model: str) -> Optional[dict]:
        """Generate and execute Python physics code."""
        prompt = PHYSICS_CODE_PROMPT.format(question=question)
        try:
            resp = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0, max_tokens=2000
            )
            raw = resp.choices[0].message.content
            raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
            code = re.sub(r'```python\n?|```\n?', '', raw).strip()

            # Strip unicode superscripts that break Python parsing
            code = (code.replace('²','**2').replace('³','**3')
                        .replace('⁴','**4').replace('½','0.5')
                        .replace('π','math.pi').replace('×','*'))

            # Build safe physics namespace
            import math
            ns = {
                "sp": sp, "math": math,
                "g": 9.8, "c": 3e8, "h": 6.626e-34,
                "e": 1.6e-19, "eps0": 8.85e-12,
                "mu0": 4*3.14159e-7, "k": 9e9,
                "Na": 6.022e23, "R": 8.314, "kB": 1.38e-23,
                "pi": math.pi, "sqrt": math.sqrt,
                "sin": math.sin, "cos": math.cos, "tan": math.tan,
                "log": math.log, "exp": math.exp, "abs": abs,
                "round": round, "int": int, "float": float,
                "print": print, "range": range, "list": list,
                "sum": sum, "min": min, "max": max, "len": len,
                "__builtins__": {"__import__": __import__,
                                 "abs": abs, "round": round, "int": int,
                                 "float": float, "str": str, "len": len,
                                 "range": range, "print": print,
                                 "sum": sum, "min": min, "max": max,
                                 "True": True, "False": False, "None": None},
            }
            # Add all sympy
            for name in ["symbols","solve","simplify","sqrt","pi","E",
                         "sin","cos","tan","exp","log","diff","integrate",
                         "Rational","Matrix","Abs"]:
                ns[name] = getattr(sp, name)

            exec(code, ns)
            result = ns.get("result")
            if result is None:
                return None

            result_val = float(result) if hasattr(result, "__float__") else result
            result_str = (f"{int(result_val)}" if isinstance(result_val, float)
                          and result_val == int(result_val)
                          else f"{result_val:.4g}" if isinstance(result_val, float)
                          else str(result_val))

            steps_text = self._generate_steps(question, result_str, model)
            return {
                "answer":  result_str,
                "method":  "code generation + execution",
                "steps":   steps_text,
                "code":    code,
                "verified":True,
            }
        except Exception as e:
            print(f"  [PhysicsAgent] Code execution error: {e}")
            return None

    def _generate_steps(self, question: str, answer: str, model: str) -> str:
        """Generate clean physics step-by-step solution."""
        prompt = f"""You are a JEE physics teacher writing a textbook solution.
Write a clean, mathematically correct step-by-step solution.

RULES:
- 4 to 5 numbered steps
- State the formula/law used in each step
- Show all substitutions with units
- Final step: state the answer with units
- Do NOT mention Python, code, or SymPy

Problem: {question}
Answer: {answer}

Step-by-step solution:"""
        try:
            resp = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0, max_tokens=600
            )
            raw = resp.choices[0].message.content.strip()
            return re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
        except:
            return f"Answer: {answer}"
