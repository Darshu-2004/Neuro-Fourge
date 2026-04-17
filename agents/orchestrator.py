import re
from typing import Optional
from agents.math_agent    import MathAgent
from agents.physics_agent import PhysicsAgent
from agents.chem_agent    import ChemAgent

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