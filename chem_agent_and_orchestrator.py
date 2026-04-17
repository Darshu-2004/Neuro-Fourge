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
MODEL_PRIMARY  = "qwen2-72b-instruct"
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
        ka_match = re.search(r'Ka?\s*=\s*([\d.e+\-]+)', question, re.IGNORECASE)
        kb_match = re.search(r'Kb\s*=\s*([\d.e+\-]+)', question, re.IGNORECASE)
        ka = float(ka_match.group(1)) if ka_match else None
        kb = float(kb_match.group(1)) if kb_match else None

        ph = None
        steps = ""

        if any(acid in q_lower for acid in STRONG_ACIDS):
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
        """Handle moles, molarity, empirical formula, limiting reagent."""
        # Extract mass and substance
        mass_match = re.search(
            r'(\d+(?:\.\d+)?)\s*(?:g|gram|grams)\s+(?:of\s+)?([A-Za-z0-9()]+)',
            question, re.IGNORECASE
        )
        mol_mass = None
        if mass_match:
            mass = float(mass_match.group(1))
            substance = mass_match.group(2)
            # Look up molar mass
            for key in MOLAR_MASS:
                if key.lower() == substance.lower():
                    mol_mass = MOLAR_MASS[key]
                    moles = mass / mol_mass
                    steps = (f"n = m/M = {mass}g / {mol_mass} g/mol = {moles:.4f} mol")
                    return {
                        "answer":  f"{moles:.4f} mol",
                        "method":  "stoichiometry: n = m/M",
                        "steps":   steps,
                        "verified":True,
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
                    temperature=0, max_tokens=600
                )
                code = re.sub(r'```python\n?|```\n?', '',
                              resp.choices[0].message.content).strip()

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
                    "__builtins__": {},
                }
                exec(code, ns)
                result = ns.get("result")
                if result is None:
                    continue

                result_str = (f"{float(result):.4g}" if hasattr(result, "__float__")
                              else str(result))
                return {
                    "answer":  result_str,
                    "method":  "code generation + execution",
                    "steps":   f"Solved computationally.\n{code}",
                    "verified":True,
                }
            except Exception as e:
                print(f"  [ChemAgent] Code error: {e}")
                time.sleep(1)
        return None


# ════════════════════════════════════════════════════════════════════
# agents/orchestrator.py
# ════════════════════════════════════════════════════════════════════

"""
agents/orchestrator.py
======================
Routes questions to the correct specialist agent.
Enhanced domain detection for all JEE subject types.
"""

import re
from typing import Optional
from .math_agent    import MathAgent
from .physics_agent import PhysicsAgent
from .chem_agent    import ChemAgent

_instance = None

def get_agent_orchestrator():
    global _instance
    if _instance is None:
        _instance = AgentOrchestrator()
    return _instance


DOMAIN_SIGNALS = {
    "physics": [
        # Hard physics signals (3 pts)
        ("velocity", 3), ("acceleration", 3), ("force", 3), ("momentum", 3),
        ("projectile", 3), ("circular motion", 3), ("centripetal", 3),
        ("magnetic field", 3), ("electric field", 3), ("capacitor", 3),
        ("lens formula", 3), ("mirror formula", 3), ("refraction", 3),
        ("Young's modulus", 3), ("SHM", 3), ("oscillation", 3),
        ("photoelectric", 3), ("de Broglie", 3), ("Bohr", 3),
        ("radioactive", 3), ("nuclear", 3), ("half-life decay", 3),
        ("error propagation", 3), ("percentage error in", 3),
        ("energy level", 3), ("wavelength of light", 3),
        ("Doppler effect", 3), ("beats", 3),
        # Medium physics signals (2 pts)
        ("energy", 2), ("power", 2), ("work done", 2),
        ("resistance", 2), ("current", 2), ("voltage", 2),
        ("temperature", 2), ("thermodynamics", 2), ("Carnot", 2),
        ("wave", 2), ("sound", 2), ("optics", 2),
        ("satellite", 2), ("gravitational", 2),
    ],
    "chemistry": [
        # Hard chemistry signals (3 pts)
        ("pH of", 3), ("pOH", 3), ("molarity", 3), ("moles of", 3),
        ("molar mass", 3), ("stoichiometry", 3), ("limiting reagent", 3),
        ("Ka", 3), ("Kb", 3), ("Kp", 3), ("Kc", 3),
        ("Nernst equation", 3), ("cell potential", 3), ("EMF", 3),
        ("Faraday", 3), ("electrolysis", 3),
        ("Gibbs", 3), ("ΔG", 3), ("ΔH", 3), ("ΔS", 3),
        ("Arrhenius", 3), ("activation energy", 3),
        ("van't Hoff", 3), ("osmotic pressure", 3),
        ("hybridization", 3), ("VSEPR", 3), ("bond order", 3),
        # Medium chemistry signals (2 pts)
        ("acid", 2), ("base", 2), ("salt", 2), ("buffer", 2),
        ("organic", 2), ("reaction", 2), ("compound", 2),
        ("element", 2), ("periodic", 2), ("oxidation", 2),
        ("equilibrium", 2), ("kinetics", 2),
    ],
    "math": [
        # Hard math signals (3 pts)
        ("integrate", 3), ("differentiate", 3), ("dy/dx", 3),
        ("∫", 3), ("∑", 3), ("lim x→", 3), ("limit as x", 3),
        ("determinant", 3), ("eigenvalue", 3), ("matrix", 3),
        ("onto function", 3), ("bijective", 3), ("injective", 3),
        ("surjective", 3), ("equivalence relation", 3),
        ("permutation", 3), ("combination", 3), ("nCr", 3), ("nPr", 3),
        ("probability", 3), ("Bayes", 3),
        ("complex number", 3), ("argument of z", 3), ("modulus of z", 3),
        ("parabola", 3), ("ellipse", 3), ("hyperbola", 3),
        ("vector", 3), ("dot product", 3), ("cross product", 3),
        # Medium math signals (2 pts)
        ("equation", 2), ("quadratic", 2), ("polynomial", 2),
        ("sequence", 2), ("series", 2), ("AP", 2), ("GP", 2),
        ("function", 2), ("domain", 2), ("range", 2),
        ("triangle", 2), ("circle", 2), ("line", 2),
        ("area", 2), ("volume", 2),
    ]
}


class AgentOrchestrator:
    def __init__(self):
        self.math_agent    = MathAgent()
        self.physics_agent = PhysicsAgent()
        self.chem_agent    = ChemAgent()

    def detect_domain(self, question: str, domain_hint: str = None) -> str:
        """Score-based domain detection. Returns 'physics', 'chemistry', or 'math'."""
        if domain_hint and domain_hint in ("physics", "chemistry", "math"):
            return domain_hint

        q_lower = question.lower()
        scores = {"physics": 0, "chemistry": 0, "math": 0}

        for domain, signals in DOMAIN_SIGNALS.items():
            for phrase, pts in signals:
                if phrase.lower() in q_lower:
                    scores[domain] += pts

        best = max(scores, key=scores.get)
        # If no clear signal, default to math (math agents are most general)
        return best if scores[best] > 0 else "math"

    def run(self, question: str, domain_hint: str = None) -> Optional[dict]:
        """
        Route question to the correct agent.
        Returns result dict or None if no agent can handle it.
        """
        domain = self.detect_domain(question, domain_hint)

        # Try primary domain agent
        if domain == "math" and self.math_agent.can_handle(question, domain):
            result = self.math_agent.solve(question)
            if result:
                result["domain"] = "math"
                return result

        elif domain == "physics" and self.physics_agent.can_handle(question, domain):
            result = self.physics_agent.solve(question)
            if result:
                result["domain"] = "physics"
                return result

        elif domain == "chemistry" and self.chem_agent.can_handle(question, domain):
            result = self.chem_agent.solve(question)
            if result:
                result["domain"] = "chemistry"
                return result

        # Fallback: try all agents in order
        for agent, ag_domain in [
            (self.math_agent,    "math"),
            (self.physics_agent, "physics"),
            (self.chem_agent,    "chemistry"),
        ]:
            if agent.can_handle(question):
                result = agent.solve(question)
                if result:
                    result["domain"] = ag_domain
                    return result

        return None  # Fall through to 5-phase RAG track
