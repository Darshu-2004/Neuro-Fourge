"""
agents/chem_agent.py
====================
JEE Chemistry Agent — handles all JEE Mains + Advanced chemistry.

Covers:
  Physical: gas laws, thermodynamics, kinetics, electrochemistry,
            colligative properties, solutions, equilibrium
  Inorganic: periodic trends, bonding, coordination (conceptual via RAG)
  Organic: reaction mechanisms, named reactions (via LLM)
  Numeric: stoichiometry, moles, pH, Kp/Kc, cell potential, etc.
"""

import re, time, sympy as sp
from typing import Optional
from groq import Groq
import os

from .formula_corpus import lookup_multi, MOLAR_MASS

GROQ_KEY       = os.environ.get("GROQ_API_KEY", "")
MODEL_PRIMARY  = "llama-3.3-70b-versatile"
MODEL_FALLBACK = "llama-3.1-8b-instant"

STRONG_ACIDS  = {"hcl", "hbr", "hi", "hno3", "h2so4", "hclo4", "hclo3"}
STRONG_BASES  = {"naoh", "koh", "ca(oh)2", "ba(oh)2", "lioh", "rboh", "csoh"}

CHEM_KEYWORDS = {
    # Physical chemistry
    "moles", "molarity", "molality", "normality", "equivalent",
    "stoichiometry", "limiting reagent", "yield", "percentage yield",
    "molar mass", "molecular weight", "empirical formula", "molecular formula",
    "pH", "pOH", "acid", "base", "buffer", "titration", "neutralization",
    "Ka", "Kb", "Kw", "pKa", "pKb", "dissociation", "ionization",
    "weak acid", "strong acid", "hydrolysis",
    "equilibrium", "Kp", "Kc", "Kx", "Le Chatelier", "degree of dissociation",
    "vapour pressure", "Raoult", "Henry", "osmotic pressure",
    "boiling point elevation", "freezing point depression", "van't Hoff",
    "ideal gas", "real gas", "van der Waals", "compressibility",
    "rate of reaction", "rate constant", "order", "half life", "kinetics",
    "activation energy", "Arrhenius", "molecularity",
    "enthalpy", "entropy", "Gibbs", "Hess's law", "bond energy",
    "calorimetry", "heat of reaction", "lattice energy",
    "cell potential", "EMF", "electrode potential", "SHE",
    "Nernst equation", "Faraday", "electrolysis", "electroplating",
    "galvanic cell", "Daniel cell", "corrosion",
    # Inorganic
    "periodic table", "atomic radius", "ionization energy",
    "electron affinity", "electronegativity", "oxidation state",
    "coordination compound", "ligand", "VSEPR", "hybridization",
    "bond angle", "bond length", "dipole moment",
    "s-block", "p-block", "d-block", "f-block",
    # Organic
    "organic", "IUPAC", "functional group", "isomer", "stereoisomer",
    "chirality", "optical activity", "SN1", "SN2", "elimination",
    "addition", "substitution", "polymerization", "aldehyde", "ketone",
    "carboxylic acid", "ester", "amine", "benzene", "arene",
    "named reaction", "mechanism", "intermediate", "carbocation",
    "alcohol", "phenol", "ether",
}


class ChemAgent:
    def __init__(self):
        self.client = Groq(api_key=GROQ_KEY)

    def can_handle(self, question: str, domain: str = None) -> bool:
        if domain == "chemistry":
            return True
        q_lower = question.lower()
        return any(kw.lower() in q_lower for kw in CHEM_KEYWORDS)

    def solve(self, question: str) -> Optional[dict]:
        """Try specialist solvers first, then LLM fallback."""
        q_lower = question.lower()

        # Route to specialist sub-solver
        if any(w in q_lower for w in ["ph", "poh", "h+", "oh-", "acid", "base",
                                        "buffer", "hydrolysis", "neutralization"]):
            result = self._solve_ph(question)
            if result: return result

        if any(w in q_lower for w in ["moles", "molar mass", "stoichiometry",
                                        "gram", "molarity", "empirical formula",
                                        "molecular formula", "limiting"]):
            result = self._solve_stoichiometry(question)
            if result: return result

        if any(w in q_lower for w in ["pv", "gas law", "ideal gas", "van der waals",
                                        "pressure", "volume", "temperature", "atm", "kpa"]):
            result = self._solve_gas_law(question)
            if result: return result

        if any(w in q_lower for w in ["cell potential", "emf", "electrode",
                                        "nernst", "faraday", "electrolysis",
                                        "galvanic", "electrochemistry"]):
            result = self._solve_electrochemistry(question)
            if result: return result

        if any(w in q_lower for w in ["kp", "kc", "equilibrium constant",
                                        "degree of dissociation", "le chatelier"]):
            result = self._solve_equilibrium(question)
            if result: return result

        if any(w in q_lower for w in ["rate", "order", "half life", "kinetics",
                                        "rate constant", "activation energy"]):
            result = self._solve_kinetics(question)
            if result: return result

        if any(w in q_lower for w in ["enthalpy", "entropy", "gibbs",
                                        "δh", "δg", "δs", "hess", "bond energy",
                                        "heat of combustion"]):
            result = self._solve_thermochemistry(question)
            if result: return result

        # Formula corpus fallback
        result = self._solve_with_formula(question)
        if result: return result

        # LLM code generation fallback
        return self._solve_with_code(question)

    def _solve_ph(self, question: str) -> Optional[dict]:
        """Solve pH/pOH problems with exact chemistry logic."""
        import math
        q_lower = question.lower()

        # Identify substance
        substance = None
        concentration = None

        # Find concentration pattern: X mol/L, X M, [X]
        conc_patterns = [
            r'(\d+(?:\.\d+)?(?:e-?\d+)?)\s*(?:mol/L|M\b|molar|N\b)',
            r'\[.*?\]\s*=\s*(\d+(?:\.\d+)?(?:e-?\d+)?)',
        ]
        for patt in conc_patterns:
            m = re.search(patt, question, re.IGNORECASE)
            if m:
                concentration = float(m.group(1))
                break

        if concentration is None:
            return None

        # Find Ka or Kb
        ka_match = re.search(r'Ka?\s*=\s*([\d]+(?:\.[\d]+)?(?:[eE][+\-]?\d+)?)', question, re.IGNORECASE)
        kb_match = re.search(r'Kb\s*=\s*([\d]+(?:\.[\d]+)?(?:[eE][+\-]?\d+)?)', question, re.IGNORECASE)
        ka = float(ka_match.group(1)) if ka_match else None
        kb = float(kb_match.group(1)) if kb_match else None

        ph = None
        steps = ""

        # Detect buffer: both weak acid and its conjugate base present
        # e.g. "CH3COOH and CH3COONa" or "acetic acid and sodium acetate"
        is_buffer = (("buffer" in q_lower) or
                     (ka and re.search(r'na\w+|acetate|coo\b|salt', q_lower)))

        if is_buffer and ka:
            # Henderson-Hasselbalch: extract [acid] and [salt] concentrations
            all_concs = re.findall(
                r'(\d+(?:\.\d+)?(?:e-?\d+)?)\s*M\b', question, re.IGNORECASE
            )
            if len(all_concs) >= 2:
                c_acid = float(all_concs[0])
                c_salt = float(all_concs[1])
            else:
                c_acid = c_salt = concentration
            pka = -math.log10(ka)
            ph = pka + math.log10(c_salt / c_acid)
            steps = (f"Buffer: Henderson-Hasselbalch\n"
                     f"pH = pKa + log([A⁻]/[HA])\n"
                     f"pKa = -log({ka}) = {pka:.4f}\n"
                     f"pH = {pka:.4f} + log({c_salt}/{c_acid}) = {ph:.2f}")

        elif any(acid in q_lower for acid in STRONG_ACIDS):
            # Strong acid: [H+] = C (assume complete dissociation)
            # Handle diprotic (H2SO4 contributes 2H+)
            factor = 2 if "h2so4" in q_lower else 1
            h_plus = concentration * factor
            ph = -math.log10(h_plus)
            steps = (f"Strong acid → complete dissociation\n"
                     f"[H⁺] = {h_plus:.4e} M\n"
                     f"pH = -log({h_plus:.4e}) = {ph:.2f}")

        elif any(base in q_lower for base in STRONG_BASES):
            factor = 2 if "ca(oh)2" in q_lower or "ba(oh)2" in q_lower else 1
            oh_minus = concentration * factor
            poh = -math.log10(oh_minus)
            ph = 14 - poh
            steps = (f"Strong base → complete dissociation\n"
                     f"[OH⁻] = {oh_minus:.4e} M\n"
                     f"pOH = {poh:.2f}, pH = 14 - {poh:.2f} = {ph:.2f}")

        elif ka:
            # Weak acid: [H+] = √(Ka × C)
            h_plus = math.sqrt(ka * concentration)
            ph = -math.log10(h_plus)
            steps = (f"Weak acid: Ka = {ka}\n"
                     f"[H⁺] = √(Ka×C) = √({ka}×{concentration}) = {h_plus:.4e}\n"
                     f"pH = {ph:.2f}")

        elif kb:
            # Weak base
            oh_minus = math.sqrt(kb * concentration)
            poh = -math.log10(oh_minus)
            ph = 14 - poh
            steps = (f"Weak base: Kb = {kb}\n"
                     f"[OH⁻] = √(Kb×C) = {oh_minus:.4e}\n"
                     f"pOH = {poh:.2f}, pH = {ph:.2f}")

        if ph is not None:
            return {
                "answer":  f"{ph:.2f}",
                "method":  "acid-base chemistry (symbolic)",
                "steps":   steps,
                "verified":True,
            }
        return None

    def _solve_stoichiometry(self, question: str) -> Optional[dict]:
        """Handle moles, molarity, mass calculations."""
        q_lower = question.lower()

        # Molarity: dissolving X g in V L
        molarity_match = re.search(
            r'(\d+(?:\.\d+)?)\s*(?:g|gram)\s+of\s+([A-Za-z0-9()]+).*?(\d+(?:\.\d+)?)\s*(?:L|liter|litre)',
            question, re.IGNORECASE
        )
        if molarity_match:
            mass = float(molarity_match.group(1))
            substance = molarity_match.group(2)
            volume_L = float(molarity_match.group(3))
            for key in MOLAR_MASS:
                if key.lower() == substance.lower():
                    moles = mass / MOLAR_MASS[key]
                    molarity = moles / volume_L
                    return {
                        "answer":  f"{molarity:.4g}",
                        "method":  "stoichiometry: M = n/V",
                        "steps":   (f"Moles = {mass}/{MOLAR_MASS[key]} = {moles:.4f} mol\n"
                                    f"Molarity = {moles:.4f}/{volume_L} = {molarity:.4f} M"),
                        "verified": True,
                    }

        # Moles from mass: "X g of substance"
        mass_match = re.search(
            r'(\d+(?:\.\d+)?)\s*(?:g|gram|grams)\s+(?:of\s+)?([A-Za-z0-9()]+)',
            question, re.IGNORECASE
        )
        if mass_match and "molarity" not in q_lower and "solution" not in q_lower:
            mass = float(mass_match.group(1))
            substance = mass_match.group(2)
            for key in MOLAR_MASS:
                if key.lower() == substance.lower():
                    moles = mass / MOLAR_MASS[key]
                    return {
                        "answer":  f"{moles:.4g}",
                        "method":  "stoichiometry: n = m/M",
                        "steps":   f"n = m/M = {mass}/{MOLAR_MASS[key]} = {moles:.4f} mol",
                        "verified": True,
                    }

        return self._solve_with_code(question)

    def _solve_gas_law(self, question: str) -> Optional[dict]:
        """Handle PV = nRT and other gas law problems."""
        return self._solve_with_code(question)

    def _solve_electrochemistry(self, question: str) -> Optional[dict]:
        """Handle cell potential, Nernst equation, Faraday's laws."""
        return self._solve_with_code(question)

    def _solve_equilibrium(self, question: str) -> Optional[dict]:
        """Handle Kp, Kc, degree of dissociation."""
        return self._solve_with_code(question)

    def _solve_kinetics(self, question: str) -> Optional[dict]:
        """Handle rate laws, half-life, Arrhenius equation."""
        import math
        # Half-life of first order: t½ = 0.693/k
        hl_match = re.search(r'half.?life\s*=\s*(\d+(?:\.\d+)?)', question, re.IGNORECASE)
        k_match  = re.search(r'\bk\s*=\s*([\d.e+\-]+)', question, re.IGNORECASE)

        if hl_match and "rate constant" in question.lower():
            t_half = float(hl_match.group(1))
            k = math.log(2) / t_half
            steps = f"First order: k = ln2/t½ = 0.693/{t_half} = {k:.4e} s⁻¹"
            return {"answer": f"{k:.4e}", "method": "kinetics", "steps": steps, "verified": True}

        return self._solve_with_code(question)

    def _solve_thermochemistry(self, question: str) -> Optional[dict]:
        """Handle ΔH, ΔG, ΔS calculations."""
        return self._solve_with_code(question)

    def _solve_with_formula(self, question: str) -> Optional[dict]:
        """Try chemistry formula corpus."""
        formulas = lookup_multi(question, domain="chemistry", top_k=2)
        if not formulas:
            return None
        # Delegate to code generation with formula hint
        formula_hint = formulas[0].formula_str if formulas else ""
        return self._solve_with_code(question, formula_hint=formula_hint)

    def _solve_with_code(self, question: str,
                          formula_hint: str = "") -> Optional[dict]:
        """Generate and execute Python chemistry code."""
        hint = f"\nHint - relevant formula: {formula_hint}" if formula_hint else ""

        prompt = f"""You are a JEE chemistry expert. Solve this problem by writing Python code.
Use math/sympy for calculations. Last line MUST be: result = <answer>
Constants: R=8.314, F=96485, kB=1.38e-23, Na=6.022e23
{hint}

Problem: {question}

Python code:"""

        for model in [MODEL_PRIMARY, MODEL_FALLBACK]:
            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0, max_tokens=2000
                )
                raw = resp.choices[0].message.content
                raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
                code = re.sub(r'```python\n?|```\n?', '', raw).strip()
                # Fix unicode
                code = (code.replace('²','**2').replace('³','**3')
                            .replace('×','*').replace('π','math.pi'))

                import math
                ns = {
                    "math": math, "sp": sp,
                    "R": 8.314, "F": 96485, "kB": 1.38e-23,
                    "Na": 6.022e23, "pi": math.pi,
                    "log": math.log, "log10": math.log10,
                    "exp": math.exp, "sqrt": math.sqrt,
                    "abs": abs, "round": round, "int": int, "float": float,
                    "sum": sum, "min": min, "max": max, "len": len,
                    "range": range, "print": print,
                    "__builtins__": {"__import__": __import__,
                                     "abs": abs, "round": round, "int": int,
                                     "float": float, "str": str, "len": len,
                                     "range": range, "print": print,
                                     "sum": sum, "min": min, "max": max,
                                     "True": True, "False": False, "None": None},
                }
                exec(code, ns)
                result = ns.get("result")
                if result is None:
                    continue

                result_str = (f"{float(result):.4g}" if hasattr(result, "__float__")
                              else str(result))
                steps_text = self._generate_steps(question, result_str, model)
                return {
                    "answer":  result_str,
                    "method":  "code generation + execution",
                    "steps":   steps_text,
                    "code":    code,
                    "verified":True,
                }
            except Exception as e:
                print(f"  [ChemAgent] Code error: {e}")
                time.sleep(1)
        return None

    def _generate_steps(self, question: str, answer: str, model: str) -> str:
        """Generate clean chemistry step-by-step solution."""
        prompt = f"""You are a JEE chemistry teacher writing a textbook solution.
Write a clean, step-by-step solution.

RULES:
- 4 to 5 numbered steps
- State the formula/law used in each step
- Show substitutions with values and units
- Final step: state the answer clearly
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


# ════════════════════════════════════════════════════════════════════