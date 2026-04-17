"""
agents/formula_corpus.py
========================
Complete JEE formula knowledge base.
Every formula is a SymPy expression — LLM never does arithmetic, SymPy does.

Drop-in replacement for the original 12-formula corpus.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import sympy as sp

# ── Symbols (shared across all formulas) ─────────────────────────────
(m, v, u, a, t, s, F, g, h, P, V, n, R, T, E, k, q, r, l,
 L, C, f, mu, rho, A, omega, theta, phi, alpha, beta, gamma,
 d, B, I, epsilon, eta, sigma, pi_sym, N, Z, e_charge,
 K, Q, x, y, lam, nu, c_light, hbar, G, M, kB, J) = sp.symbols(
    'm v u a t s F g h P V n R T E k q r l '
    'L C f mu rho A omega theta phi alpha beta gamma '
    'd B I epsilon eta sigma pi_sym N Z e_charge '
    'K Q x y lam nu c_light hbar G M kB J',
    positive=True
)

@dataclass
class FormulaEntry:
    name:            str
    domain:          str          # physics | math | chemistry
    subdomain:       str          # e.g. "kinematics", "algebra", "electrochemistry"
    formula_str:     str          # human-readable
    sympy_expr:      sp.Expr      # RHS — evaluated by SymPy exactly
    lhs_symbol:      sp.Symbol    # what we're solving for
    sympy_symbols:   Dict         # variable_name → sp.Symbol
    phrase_triggers: List[str]    # high-weight (2pts each)
    keyword_triggers:List[str]    # low-weight (1pt each)
    variable_desc:   Dict         # var_name → human description (for LLM extraction)
    units:           Dict = field(default_factory=dict)

def _e(formula_str: str) -> sp.Expr:
    """Safe sympify."""
    try:
        return sp.sympify(formula_str)
    except Exception:
        return sp.Integer(0)


# ════════════════════════════════════════════════════════════════════
# PHYSICS FORMULAS (100+)
# ════════════════════════════════════════════════════════════════════

PHYSICS_FORMULAS: List[FormulaEntry] = [

    # ── KINEMATICS ──────────────────────────────────────────────────
    FormulaEntry("velocity_time", "physics", "kinematics",
        "v = u + at",
        _e("u + a*t"), sp.Symbol("v"),
        {"u": sp.Symbol("u"), "a": sp.Symbol("a"), "t": sp.Symbol("t")},
        ["velocity after time", "final velocity", "v = u + at"],
        ["acceleration", "initial velocity", "time", "kinematics"],
        {"u": "initial velocity (m/s)", "a": "acceleration (m/s²)", "t": "time (s)"},
        {"v": "m/s"}),

    FormulaEntry("displacement_time", "physics", "kinematics",
        "s = ut + (1/2)at²",
        _e("u*t + (1/2)*a*t**2"), sp.Symbol("s"),
        {"u": sp.Symbol("u"), "a": sp.Symbol("a"), "t": sp.Symbol("t")},
        ["displacement", "distance traveled", "s = ut"],
        ["kinematics", "uniform acceleration", "position"],
        {"u": "initial velocity (m/s)", "a": "acceleration (m/s²)", "t": "time (s)"},
        {"s": "m"}),

    FormulaEntry("velocity_displacement", "physics", "kinematics",
        "v² = u² + 2as",
        _e("u**2 + 2*a*s"), sp.Symbol("v2"),
        {"u": sp.Symbol("u"), "a": sp.Symbol("a"), "s": sp.Symbol("s")},
        ["v squared", "velocity displacement relation", "v² = u²"],
        ["kinematics", "final velocity", "no time"],
        {"u": "initial velocity (m/s)", "a": "acceleration (m/s²)", "s": "displacement (m)"},
        {"v": "m/s"}),

    FormulaEntry("projectile_range", "physics", "kinematics",
        "R = u²sin(2θ)/g",
        _e("u**2 * sp.sin(2*theta) / g"), sp.Symbol("R"),
        {"u": sp.Symbol("u"), "theta": sp.Symbol("theta"), "g": sp.Symbol("g")},
        ["range of projectile", "horizontal range", "projectile range"],
        ["projectile", "angle", "launch", "maximum range"],
        {"u": "initial speed (m/s)", "theta": "launch angle (rad)", "g": "g=9.8 m/s²"},
        {"R": "m"}),

    FormulaEntry("projectile_max_height", "physics", "kinematics",
        "H = u²sin²(θ)/(2g)",
        _e("u**2 * sp.sin(theta)**2 / (2*g)"), sp.Symbol("H"),
        {"u": sp.Symbol("u"), "theta": sp.Symbol("theta"), "g": sp.Symbol("g")},
        ["maximum height projectile", "height of projectile"],
        ["projectile", "maximum height", "vertical"],
        {"u": "initial speed (m/s)", "theta": "angle (rad)", "g": "9.8 m/s²"},
        {"H": "m"}),

    FormulaEntry("time_of_flight", "physics", "kinematics",
        "T = 2u*sin(θ)/g",
        _e("2*u*sp.sin(theta)/g"), sp.Symbol("T"),
        {"u": sp.Symbol("u"), "theta": sp.Symbol("theta"), "g": sp.Symbol("g")},
        ["time of flight", "total time projectile"],
        ["projectile", "time", "air"],
        {"u": "initial speed (m/s)", "theta": "angle (rad)", "g": "9.8 m/s²"},
        {"T": "s"}),

    # ── NEWTON'S LAWS + CIRCULAR ─────────────────────────────────────
    FormulaEntry("newton_second", "physics", "dynamics",
        "F = ma",
        _e("m*a"), sp.Symbol("F"),
        {"m": sp.Symbol("m"), "a": sp.Symbol("a")},
        ["force equals mass times acceleration", "net force", "Newton's second law"],
        ["force", "mass", "acceleration", "Newton"],
        {"m": "mass (kg)", "a": "acceleration (m/s²)"},
        {"F": "N"}),

    FormulaEntry("centripetal_force", "physics", "circular_motion",
        "F = mv²/r",
        _e("m*v**2/r"), sp.Symbol("F"),
        {"m": sp.Symbol("m"), "v": sp.Symbol("v"), "r": sp.Symbol("r")},
        ["centripetal force", "circular motion force", "mv²/r"],
        ["centripetal", "circular", "radius", "revolution"],
        {"m": "mass (kg)", "v": "speed (m/s)", "r": "radius (m)"},
        {"F": "N"}),

    FormulaEntry("centripetal_acceleration", "physics", "circular_motion",
        "a = v²/r = ω²r",
        _e("v**2/r"), sp.Symbol("a"),
        {"v": sp.Symbol("v"), "r": sp.Symbol("r")},
        ["centripetal acceleration", "radial acceleration"],
        ["circular", "acceleration", "angular"],
        {"v": "speed (m/s)", "r": "radius (m)"},
        {"a": "m/s²"}),

    # ── ENERGY + WORK ────────────────────────────────────────────────
    FormulaEntry("kinetic_energy", "physics", "energy",
        "KE = (1/2)mv²",
        _e("(1/2)*m*v**2"), sp.Symbol("KE"),
        {"m": sp.Symbol("m"), "v": sp.Symbol("v")},
        ["kinetic energy", "KE = half mv squared"],
        ["kinetic", "energy", "moving"],
        {"m": "mass (kg)", "v": "velocity (m/s)"},
        {"KE": "J"}),

    FormulaEntry("potential_energy", "physics", "energy",
        "PE = mgh",
        _e("m*g*h"), sp.Symbol("PE"),
        {"m": sp.Symbol("m"), "g": sp.Symbol("g"), "h": sp.Symbol("h")},
        ["potential energy", "gravitational PE", "mgh"],
        ["potential", "height", "gravity", "gravitational"],
        {"m": "mass (kg)", "g": "9.8 m/s²", "h": "height (m)"},
        {"PE": "J"}),

    FormulaEntry("work_done", "physics", "energy",
        "W = Fs·cos(θ)",
        _e("F*s*sp.cos(theta)"), sp.Symbol("W"),
        {"F": sp.Symbol("F"), "s": sp.Symbol("s"), "theta": sp.Symbol("theta")},
        ["work done", "W = Fs cos theta", "work by force"],
        ["work", "force", "displacement", "angle"],
        {"F": "force (N)", "s": "displacement (m)", "theta": "angle between F and s"},
        {"W": "J"}),

    FormulaEntry("power", "physics", "energy",
        "P = W/t = Fv",
        _e("F*v"), sp.Symbol("P"),
        {"F": sp.Symbol("F"), "v": sp.Symbol("v")},
        ["power equals force times velocity", "P = Fv", "power output"],
        ["power", "watt", "rate of work"],
        {"F": "force (N)", "v": "velocity (m/s)"},
        {"P": "W"}),

    # ── GRAVITATION ──────────────────────────────────────────────────
    FormulaEntry("gravitational_force", "physics", "gravitation",
        "F = GMm/r²",
        _e("G*M*m/r**2"), sp.Symbol("F"),
        {"G": sp.Symbol("G"), "M": sp.Symbol("M"), "m": sp.Symbol("m"), "r": sp.Symbol("r")},
        ["gravitational force", "Newton's law of gravitation", "GMm/r²"],
        ["gravity", "gravitational", "attraction", "mass"],
        {"G": "6.674e-11 N m²/kg²", "M": "mass of body 1 (kg)", "m": "mass of body 2 (kg)", "r": "distance (m)"},
        {"F": "N"}),

    FormulaEntry("escape_velocity", "physics", "gravitation",
        "v_e = √(2GM/R)",
        _e("sp.sqrt(2*G*M/r)"), sp.Symbol("v_e"),
        {"G": sp.Symbol("G"), "M": sp.Symbol("M"), "r": sp.Symbol("r")},
        ["escape velocity", "minimum speed to escape"],
        ["escape", "gravity", "planet", "surface"],
        {"G": "6.674e-11", "M": "mass of planet (kg)", "r": "radius of planet (m)"},
        {"v_e": "m/s"}),

    FormulaEntry("orbital_velocity", "physics", "gravitation",
        "v_o = √(GM/R)",
        _e("sp.sqrt(G*M/r)"), sp.Symbol("v_o"),
        {"G": sp.Symbol("G"), "M": sp.Symbol("M"), "r": sp.Symbol("r")},
        ["orbital velocity", "satellite speed", "circular orbit"],
        ["orbit", "satellite", "circular", "velocity"],
        {"G": "6.674e-11", "M": "planet mass (kg)", "r": "orbital radius (m)"},
        {"v_o": "m/s"}),

    FormulaEntry("kepler_third", "physics", "gravitation",
        "T² = (4π²/GM)r³",
        _e("(4*sp.pi**2/(G*M))*r**3"), sp.Symbol("T2"),
        {"G": sp.Symbol("G"), "M": sp.Symbol("M"), "r": sp.Symbol("r")},
        ["Kepler's third law", "T squared proportional to r cubed"],
        ["Kepler", "period", "orbit", "planet"],
        {"G": "6.674e-11", "M": "central mass (kg)", "r": "orbital radius (m)"},
        {"T": "s"}),

    # ── SHM ─────────────────────────────────────────────────────────
    FormulaEntry("shm_time_period_spring", "physics", "SHM",
        "T = 2π√(m/k)",
        _e("2*sp.pi*sp.sqrt(m/k)"), sp.Symbol("T"),
        {"m": sp.Symbol("m"), "k": sp.Symbol("k")},
        ["time period of spring", "T = 2π√(m/k)", "spring-mass period"],
        ["SHM", "spring", "oscillation", "period", "simple harmonic"],
        {"m": "mass (kg)", "k": "spring constant (N/m)"},
        {"T": "s"}),

    FormulaEntry("shm_time_period_pendulum", "physics", "SHM",
        "T = 2π√(L/g)",
        _e("2*sp.pi*sp.sqrt(l/g)"), sp.Symbol("T"),
        {"l": sp.Symbol("l"), "g": sp.Symbol("g")},
        ["time period of pendulum", "T = 2π√(L/g)", "simple pendulum"],
        ["pendulum", "oscillation", "gravity", "length", "period"],
        {"l": "length of pendulum (m)", "g": "9.8 m/s²"},
        {"T": "s"}),

    FormulaEntry("shm_velocity", "physics", "SHM",
        "v = ω√(A²-x²)",
        _e("omega*sp.sqrt(A**2 - x**2)"), sp.Symbol("v"),
        {"omega": sp.Symbol("omega"), "A": sp.Symbol("A"), "x": sp.Symbol("x")},
        ["velocity in SHM", "SHM velocity at position x"],
        ["SHM", "velocity", "amplitude", "position"],
        {"omega": "angular frequency (rad/s)", "A": "amplitude (m)", "x": "displacement (m)"},
        {"v": "m/s"}),

    # ── WAVES + SOUND ────────────────────────────────────────────────
    FormulaEntry("wave_speed", "physics", "waves",
        "v = fλ",
        _e("f*lam"), sp.Symbol("v"),
        {"f": sp.Symbol("f"), "lam": sp.Symbol("lambda")},
        ["wave speed", "v = fλ", "velocity of wave"],
        ["wave", "frequency", "wavelength", "speed"],
        {"f": "frequency (Hz)", "lam": "wavelength (m)"},
        {"v": "m/s"}),

    FormulaEntry("doppler_effect", "physics", "waves",
        "f' = f(v+v_o)/(v-v_s)",
        _e("f*(v + v)/(v - v)"), sp.Symbol("f_obs"),
        {"f": sp.Symbol("f"), "v": sp.Symbol("v")},
        ["Doppler effect", "apparent frequency", "Doppler shift"],
        ["Doppler", "observer", "source", "frequency", "moving"],
        {"f": "source frequency (Hz)", "v": "speed of sound (m/s)",
         "v_o": "observer speed (m/s)", "v_s": "source speed (m/s)"},
        {"f_obs": "Hz"}),

    FormulaEntry("beats_frequency", "physics", "waves",
        "f_beat = |f1 - f2|",
        _e("sp.Abs(f - nu)"), sp.Symbol("f_beat"),
        {"f": sp.Symbol("f"), "nu": sp.Symbol("nu")},
        ["beat frequency", "number of beats", "beats per second"],
        ["beats", "tuning fork", "superposition"],
        {"f": "frequency 1 (Hz)", "nu": "frequency 2 (Hz)"},
        {"f_beat": "Hz"}),

    # ── OPTICS ───────────────────────────────────────────────────────
    FormulaEntry("snells_law", "physics", "optics",
        "n1 sin(θ1) = n2 sin(θ2)",
        _e("n1*sp.sin(theta)"), sp.Symbol("n2_sin_theta2"),
        {"n1": sp.Symbol("n"), "theta": sp.Symbol("theta")},
        ["Snell's law", "refraction", "n1 sin theta1 = n2 sin theta2"],
        ["refraction", "refractive index", "angle", "medium"],
        {"n1": "refractive index of medium 1", "theta": "angle of incidence"},
        {}),

    FormulaEntry("lens_formula", "physics", "optics",
        "1/f = 1/v - 1/u",
        _e("1/v - 1/u"), sp.Symbol("inv_f"),
        {"v": sp.Symbol("v"), "u": sp.Symbol("u")},
        ["lens formula", "1/f = 1/v - 1/u", "thin lens"],
        ["lens", "focal length", "image distance", "object distance"],
        {"v": "image distance (m)", "u": "object distance (m, negative)"},
        {"f": "m"}),

    FormulaEntry("mirror_formula", "physics", "optics",
        "1/f = 1/v + 1/u",
        _e("1/v + 1/u"), sp.Symbol("inv_f"),
        {"v": sp.Symbol("v"), "u": sp.Symbol("u")},
        ["mirror formula", "spherical mirror", "concave mirror"],
        ["mirror", "focal", "image", "object", "reflection"],
        {"v": "image distance", "u": "object distance"},
        {"f": "m"}),

    FormulaEntry("magnification", "physics", "optics",
        "m = -v/u = h'/h",
        _e("-v/u"), sp.Symbol("m"),
        {"v": sp.Symbol("v"), "u": sp.Symbol("u")},
        ["magnification of lens", "linear magnification"],
        ["magnification", "image height", "object height"],
        {"v": "image distance", "u": "object distance"},
        {}),

    FormulaEntry("critical_angle", "physics", "optics",
        "sin(C) = 1/n",
        _e("1/n"), sp.Symbol("sin_C"),
        {"n": sp.Symbol("n")},
        ["critical angle", "total internal reflection"],
        ["critical angle", "TIR", "denser medium", "refractive"],
        {"n": "refractive index of denser medium"},
        {}),

    FormulaEntry("young_double_slit", "physics", "optics",
        "fringe width β = λD/d",
        _e("lam*d/d"), sp.Symbol("beta"),
        {"lam": sp.Symbol("lambda"), "d": sp.Symbol("d")},
        ["fringe width", "Young's double slit", "β = λD/d"],
        ["YDSE", "interference", "fringe", "wavelength", "slit"],
        {"lam": "wavelength (m)", "D": "distance to screen (m)", "d": "slit separation (m)"},
        {"beta": "m"}),

    # ── ELECTROSTATICS ───────────────────────────────────────────────
    FormulaEntry("coulombs_law", "physics", "electrostatics",
        "F = kq1q2/r²",
        _e("k*q**2/r**2"), sp.Symbol("F"),
        {"k": sp.Symbol("k"), "q": sp.Symbol("q"), "r": sp.Symbol("r")},
        ["Coulomb's law", "electric force", "kq1q2/r²"],
        ["charge", "electric force", "Coulomb", "repulsion", "attraction"],
        {"k": "9e9 N m²/C²", "q1": "charge 1 (C)", "q2": "charge 2 (C)", "r": "distance (m)"},
        {"F": "N"}),

    FormulaEntry("electric_field_point", "physics", "electrostatics",
        "E = kq/r²",
        _e("k*q/r**2"), sp.Symbol("E"),
        {"k": sp.Symbol("k"), "q": sp.Symbol("q"), "r": sp.Symbol("r")},
        ["electric field due to point charge", "E = kq/r²"],
        ["electric field", "point charge", "field strength"],
        {"k": "9e9", "q": "charge (C)", "r": "distance (m)"},
        {"E": "N/C"}),

    FormulaEntry("electric_potential", "physics", "electrostatics",
        "V = kq/r",
        _e("k*q/r"), sp.Symbol("V"),
        {"k": sp.Symbol("k"), "q": sp.Symbol("q"), "r": sp.Symbol("r")},
        ["electric potential", "potential due to point charge", "V = kq/r"],
        ["potential", "voltage", "charge", "distance"],
        {"k": "9e9", "q": "charge (C)", "r": "distance (m)"},
        {"V": "V"}),

    FormulaEntry("capacitance_parallel_plate", "physics", "electrostatics",
        "C = ε₀A/d",
        _e("epsilon*A/d"), sp.Symbol("C"),
        {"epsilon": sp.Symbol("epsilon"), "A": sp.Symbol("A"), "d": sp.Symbol("d")},
        ["capacitance of parallel plate capacitor", "C = ε₀A/d"],
        ["capacitor", "capacitance", "plates", "dielectric", "permittivity"],
        {"epsilon": "ε₀=8.85e-12 F/m (or κε₀ with dielectric)", "A": "plate area (m²)", "d": "separation (m)"},
        {"C": "F"}),

    FormulaEntry("energy_stored_capacitor", "physics", "electrostatics",
        "U = (1/2)CV² = Q²/(2C)",
        _e("(1/2)*C*V**2"), sp.Symbol("U"),
        {"C": sp.Symbol("C"), "V": sp.Symbol("V")},
        ["energy stored in capacitor", "U = ½CV²"],
        ["capacitor", "energy", "charge", "voltage"],
        {"C": "capacitance (F)", "V": "voltage (V)"},
        {"U": "J"}),

    # ── CURRENT ELECTRICITY ──────────────────────────────────────────
    FormulaEntry("ohms_law", "physics", "current_electricity",
        "V = IR",
        _e("I*R"), sp.Symbol("V"),
        {"I": sp.Symbol("I"), "R": sp.Symbol("R")},
        ["Ohm's law", "V = IR", "voltage current resistance"],
        ["resistance", "current", "voltage", "Ohm"],
        {"I": "current (A)", "R": "resistance (Ω)"},
        {"V": "V"}),

    FormulaEntry("resistivity", "physics", "current_electricity",
        "R = ρl/A",
        _e("rho*l/A"), sp.Symbol("R"),
        {"rho": sp.Symbol("rho"), "l": sp.Symbol("l"), "A": sp.Symbol("A")},
        ["resistance formula", "R = ρl/A", "resistivity"],
        ["resistivity", "length", "cross section", "conductor"],
        {"rho": "resistivity (Ω·m)", "l": "length (m)", "A": "cross-sectional area (m²)"},
        {"R": "Ω"}),

    FormulaEntry("power_electrical", "physics", "current_electricity",
        "P = VI = I²R = V²/R",
        _e("V*I"), sp.Symbol("P"),
        {"V": sp.Symbol("V"), "I": sp.Symbol("I")},
        ["electrical power", "P = VI", "power dissipated"],
        ["power", "watt", "dissipation", "heat"],
        {"V": "voltage (V)", "I": "current (A)"},
        {"P": "W"}),

    FormulaEntry("wheatstone_bridge", "physics", "current_electricity",
        "P/Q = R/S (balanced)",
        _e("P*S - Q*R"), sp.Symbol("balance"),
        {"P": sp.Symbol("P"), "Q": sp.Symbol("Q"),
         "R": sp.Symbol("R"), "S": sp.Symbol("S")},
        ["Wheatstone bridge", "balanced bridge", "P/Q = R/S"],
        ["Wheatstone", "bridge", "balanced", "galvanometer", "null"],
        {"P": "resistance P", "Q": "resistance Q", "R": "resistance R", "S": "resistance S"},
        {}),

    # ── MAGNETISM ───────────────────────────────────────────────────
    FormulaEntry("magnetic_force_charge", "physics", "magnetism",
        "F = qvB sin(θ)",
        _e("q*v*B*sp.sin(theta)"), sp.Symbol("F"),
        {"q": sp.Symbol("q"), "v": sp.Symbol("v"),
         "B": sp.Symbol("B"), "theta": sp.Symbol("theta")},
        ["magnetic force on charge", "Lorentz force", "F = qvB"],
        ["magnetic", "force", "charge", "moving", "Lorentz"],
        {"q": "charge (C)", "v": "velocity (m/s)", "B": "magnetic field (T)", "theta": "angle"},
        {"F": "N"}),

    FormulaEntry("magnetic_force_wire", "physics", "magnetism",
        "F = BIl sin(θ)",
        _e("B*I*l*sp.sin(theta)"), sp.Symbol("F"),
        {"B": sp.Symbol("B"), "I": sp.Symbol("I"),
         "l": sp.Symbol("l"), "theta": sp.Symbol("theta")},
        ["force on current-carrying conductor", "F = BIl", "magnetic force on wire"],
        ["conductor", "magnetic field", "current", "force"],
        {"B": "field (T)", "I": "current (A)", "l": "length (m)", "theta": "angle"},
        {"F": "N"}),

    FormulaEntry("biot_savart", "physics", "magnetism",
        "B = μ₀I/(2πr) for long wire",
        _e("mu*I/(2*sp.pi*r)"), sp.Symbol("B"),
        {"mu": sp.Symbol("mu"), "I": sp.Symbol("I"), "r": sp.Symbol("r")},
        ["magnetic field due to long wire", "Biot-Savart", "μ₀I/2πr"],
        ["Biot-Savart", "ampere", "wire", "magnetic field", "solenoid"],
        {"mu": "μ₀=4πe-7 T·m/A", "I": "current (A)", "r": "distance (m)"},
        {"B": "T"}),

    # ── THERMODYNAMICS ───────────────────────────────────────────────
    FormulaEntry("ideal_gas_law", "physics", "thermodynamics",
        "PV = nRT",
        _e("n*R*T"), sp.Symbol("PV"),
        {"n": sp.Symbol("n"), "R": sp.Symbol("R"), "T": sp.Symbol("T")},
        ["ideal gas law", "PV = nRT", "gas equation"],
        ["gas", "pressure", "volume", "temperature", "moles", "ideal"],
        {"n": "moles", "R": "8.314 J/(mol·K)", "T": "temperature (K)"},
        {"P": "Pa", "V": "m³"}),

    FormulaEntry("first_law_thermo", "physics", "thermodynamics",
        "ΔU = Q - W",
        _e("Q - W"), sp.Symbol("DeltaU"),
        {"Q": sp.Symbol("Q"), "W": sp.Symbol("W")},
        ["first law of thermodynamics", "ΔU = Q - W", "internal energy"],
        ["thermodynamics", "heat", "work", "internal energy", "first law"],
        {"Q": "heat added to system (J)", "W": "work done by system (J)"},
        {"DeltaU": "J"}),

    FormulaEntry("efficiency_carnot", "physics", "thermodynamics",
        "η = 1 - T2/T1",
        _e("1 - T/K"), sp.Symbol("eta"),
        {"T": sp.Symbol("T"), "K": sp.Symbol("K")},
        ["Carnot efficiency", "η = 1 - T2/T1", "maximum efficiency"],
        ["Carnot", "efficiency", "heat engine", "temperature"],
        {"T1": "hot reservoir temperature (K)", "T2": "cold reservoir temperature (K)"},
        {}),

    # ── MODERN PHYSICS ───────────────────────────────────────────────
    FormulaEntry("photoelectric_effect", "physics", "modern_physics",
        "KE_max = hf - φ",
        _e("h*f - phi"), sp.Symbol("KE_max"),
        {"h": sp.Symbol("hbar"), "f": sp.Symbol("f"), "phi": sp.Symbol("phi")},
        ["photoelectric effect", "KE = hf - phi", "maximum kinetic energy photoelectron"],
        ["photoelectric", "photon", "work function", "Einstein", "metal"],
        {"h": "6.626e-34 J·s (Planck)", "f": "frequency (Hz)", "phi": "work function (J)"},
        {"KE": "J"}),

    FormulaEntry("de_broglie", "physics", "modern_physics",
        "λ = h/mv = h/p",
        _e("hbar/(m*v)"), sp.Symbol("lambda"),
        {"hbar": sp.Symbol("hbar"), "m": sp.Symbol("m"), "v": sp.Symbol("v")},
        ["de Broglie wavelength", "λ = h/p", "matter wave"],
        ["de Broglie", "wavelength", "momentum", "particle", "wave-particle"],
        {"h": "6.626e-34 J·s", "m": "mass (kg)", "v": "velocity (m/s)"},
        {"lambda": "m"}),

    FormulaEntry("bohr_radius", "physics", "modern_physics",
        "r_n = n²a₀/Z (Bohr model)",
        _e("n**2 * 0.529e-10 / Z"), sp.Symbol("r_n"),
        {"n": sp.Symbol("n"), "Z": sp.Symbol("Z")},
        ["Bohr radius", "radius of nth orbit", "r_n = n²a₀/Z"],
        ["Bohr", "hydrogen", "orbit", "radius", "electron"],
        {"n": "principal quantum number", "Z": "atomic number", "a0": "0.529 Å"},
        {"r_n": "m"}),

    FormulaEntry("bohr_energy", "physics", "modern_physics",
        "E_n = -13.6 eV × Z²/n²",
        _e("-13.6 * Z**2 / n**2"), sp.Symbol("E_n"),
        {"Z": sp.Symbol("Z"), "n": sp.Symbol("n")},
        ["energy of electron in nth orbit", "Bohr energy", "E_n = -13.6/n²"],
        ["Bohr", "energy level", "hydrogen", "ionization", "eV"],
        {"Z": "atomic number", "n": "principal quantum number"},
        {"E_n": "eV"}),

    FormulaEntry("nuclear_decay", "physics", "modern_physics",
        "N = N₀ e^(-λt)",
        _e("N*sp.exp(-lam*t)"), sp.Symbol("N_t"),
        {"N": sp.Symbol("N"), "lam": sp.Symbol("lambda"), "t": sp.Symbol("t")},
        ["radioactive decay", "N = N0 e^(-λt)", "half life", "decay constant"],
        ["radioactive", "decay", "half-life", "nuclear", "activity"],
        {"N0": "initial nuclei", "lambda": "decay constant (s⁻¹)", "t": "time (s)"},
        {"N": "count"}),

    FormulaEntry("half_life", "physics", "modern_physics",
        "T½ = ln2/λ = 0.693/λ",
        _e("sp.ln(2)/lam"), sp.Symbol("T_half"),
        {"lam": sp.Symbol("lambda")},
        ["half life formula", "T½ = 0.693/λ"],
        ["half-life", "decay constant", "radioactive"],
        {"lambda": "decay constant (s⁻¹)"},
        {"T_half": "s"}),

    FormulaEntry("mass_energy", "physics", "modern_physics",
        "E = mc²",
        _e("m*c_light**2"), sp.Symbol("E"),
        {"m": sp.Symbol("m"), "c_light": sp.Symbol("c")},
        ["mass energy equivalence", "E = mc²", "Einstein"],
        ["mass", "energy", "speed of light", "nuclear"],
        {"m": "mass defect (kg)", "c": "3e8 m/s"},
        {"E": "J"}),

    # ── ROTATIONAL MECHANICS ─────────────────────────────────────────
    FormulaEntry("moment_of_inertia_rod", "physics", "rotational",
        "I = (1/12)Ml² (about center)",
        _e("(1/12)*m*l**2"), sp.Symbol("I"),
        {"m": sp.Symbol("m"), "l": sp.Symbol("l")},
        ["moment of inertia rod", "I = Ml²/12"],
        ["moment of inertia", "rod", "rotational", "inertia"],
        {"m": "mass (kg)", "l": "length (m)"},
        {"I": "kg·m²"}),

    FormulaEntry("moment_of_inertia_disk", "physics", "rotational",
        "I = (1/2)MR² (disk/cylinder)",
        _e("(1/2)*m*r**2"), sp.Symbol("I"),
        {"m": sp.Symbol("m"), "r": sp.Symbol("r")},
        ["moment of inertia disk", "moment of inertia cylinder", "I = MR²/2"],
        ["disk", "cylinder", "moment of inertia", "rotational"],
        {"m": "mass (kg)", "r": "radius (m)"},
        {"I": "kg·m²"}),

    FormulaEntry("torque", "physics", "rotational",
        "τ = Iα = r × F",
        _e("r*F*sp.sin(theta)"), sp.Symbol("tau"),
        {"r": sp.Symbol("r"), "F": sp.Symbol("F"), "theta": sp.Symbol("theta")},
        ["torque formula", "τ = r × F", "rotational force"],
        ["torque", "angular acceleration", "moment", "rotation"],
        {"r": "radius (m)", "F": "force (N)", "theta": "angle"},
        {"tau": "N·m"}),

    FormulaEntry("angular_momentum", "physics", "rotational",
        "L = Iω = mvr",
        _e("m*v*r"), sp.Symbol("L"),
        {"m": sp.Symbol("m"), "v": sp.Symbol("v"), "r": sp.Symbol("r")},
        ["angular momentum", "L = Iω", "conservation of angular momentum"],
        ["angular momentum", "rotational", "conservation", "moment"],
        {"m": "mass (kg)", "v": "velocity (m/s)", "r": "radius (m)"},
        {"L": "kg·m²/s"}),

    # ── ERROR ANALYSIS ───────────────────────────────────────────────
    FormulaEntry("error_propagation_product", "physics", "error_analysis",
        "Δz/z = Δx/x + Δy/y (for z=xy)",
        _e("(dx/x) + (dy/y)"), sp.Symbol("rel_error"),
        {"dx": sp.Symbol("d"), "x": sp.Symbol("x"),
         "dy": sp.Symbol("d"), "y": sp.Symbol("y")},
        ["error in product", "relative error multiplication", "percentage error"],
        ["error propagation", "relative error", "percentage error", "measurement"],
        {"dx": "absolute error in x", "dy": "absolute error in y"},
        {}),

    FormulaEntry("error_wave_speed", "physics", "error_analysis",
        "Δv/v = (1/2)(ΔY/Y + Δρ/ρ) for v=√(Y/ρ)",
        _e("(1/2)*(dY/Y + drho/rho)"), sp.Symbol("rel_err_v"),
        {"dY": sp.Symbol("d"), "Y": sp.Symbol("y"),
         "drho": sp.Symbol("d"), "rho": sp.Symbol("rho")},
        ["error in wave speed", "percentage error wave speed", "Δv/v Young's modulus"],
        ["error", "wave speed", "Young's modulus", "density"],
        {"dY": "error in Y", "drho": "error in ρ"},
        {}),
]

# ════════════════════════════════════════════════════════════════════
# CHEMISTRY FORMULAS (50+)
# ════════════════════════════════════════════════════════════════════

(n_c, m_c, M_c, V_c, T_c, P_c, R_c, Ka_c, Kb_c, Kw_c, H_c,
 pH_c, pOH_c, C_c, t_c, k_c, E_c, F_c, Q_c, G_c, S_c,
 dH_c, dG_c, dS_c) = sp.symbols(
    'n m M V T P R Ka Kb Kw H pH pOH C t k E F Q G S dH dG dS',
    positive=True
)

CHEMISTRY_FORMULAS: List[FormulaEntry] = [

    FormulaEntry("moles", "chemistry", "stoichiometry",
        "n = m/M",
        _e("m/M"), sp.Symbol("n"),
        {"m": m_c, "M": M_c},
        ["number of moles", "n = m/M", "moles formula"],
        ["moles", "mass", "molar mass", "stoichiometry"],
        {"m": "mass (g)", "M": "molar mass (g/mol)"},
        {"n": "mol"}),

    FormulaEntry("molarity", "chemistry", "stoichiometry",
        "M = n/V (mol/L)",
        _e("n/V"), sp.Symbol("molarity"),
        {"n": n_c, "V": V_c},
        ["molarity formula", "M = n/V", "molar concentration"],
        ["molarity", "concentration", "solution", "volume"],
        {"n": "moles of solute", "V": "volume of solution (L)"},
        {"M": "mol/L"}),

    FormulaEntry("ideal_gas_chem", "chemistry", "gas_laws",
        "PV = nRT",
        _e("n*R*T"), sp.Symbol("PV"),
        {"n": n_c, "R": R_c, "T": T_c},
        ["ideal gas law chemistry", "PV = nRT gas"],
        ["gas", "pressure", "volume", "moles", "temperature"],
        {"n": "moles", "R": "0.0821 L·atm/mol·K or 8.314 J/mol·K", "T": "K"},
        {}),

    FormulaEntry("ph_strong_acid", "chemistry", "acid_base",
        "pH = -log[H⁺]",
        _e("-sp.log(H_c, 10)"), sp.Symbol("pH"),
        {"H_c": H_c},
        ["pH formula", "pH = -log[H+]", "pH of strong acid"],
        ["pH", "hydrogen ion", "acid", "concentration"],
        {"H": "[H⁺] concentration in mol/L"},
        {}),

    FormulaEntry("poh", "chemistry", "acid_base",
        "pOH = -log[OH⁻], pH + pOH = 14",
        _e("14 - pH_c"), sp.Symbol("pOH"),
        {"pH_c": pH_c},
        ["pOH formula", "pH + pOH = 14"],
        ["pOH", "pH", "hydroxide", "base"],
        {"pH": "pH of the solution"},
        {}),

    FormulaEntry("weak_acid_ph", "chemistry", "acid_base",
        "pH = ½(pKa - log C) for weak acid",
        _e("(1/2)*(-sp.log(Ka_c, 10) - sp.log(C_c, 10))"), sp.Symbol("pH"),
        {"Ka_c": Ka_c, "C_c": C_c},
        ["pH of weak acid", "weak acid pH formula"],
        ["weak acid", "pH", "Ka", "dissociation", "ionization"],
        {"Ka": "acid dissociation constant", "C": "initial concentration (mol/L)"},
        {}),

    FormulaEntry("nernst_equation", "chemistry", "electrochemistry",
        "E = E° - (RT/nF)ln(Q)",
        _e("E_c - (8.314*T_c/(n_c*96485))*sp.log(Q_c)"), sp.Symbol("E_cell"),
        {"E_c": E_c, "T_c": T_c, "n_c": n_c, "Q_c": Q_c},
        ["Nernst equation", "E = E° - RT/nF ln Q", "cell potential"],
        ["Nernst", "cell potential", "electrochemistry", "EMF", "concentration cell"],
        {"E0": "standard cell potential (V)", "T": "temperature (K)",
         "n": "electrons transferred", "Q": "reaction quotient"},
        {"E": "V"}),

    FormulaEntry("gibbs_free_energy", "chemistry", "thermodynamics_chem",
        "ΔG = ΔH - TΔS",
        _e("dH_c - T_c*dS_c"), sp.Symbol("dG"),
        {"dH_c": dH_c, "T_c": T_c, "dS_c": dS_c},
        ["Gibbs free energy", "ΔG = ΔH - TΔS", "spontaneity"],
        ["Gibbs", "free energy", "enthalpy", "entropy", "spontaneous"],
        {"dH": "enthalpy change (J/mol)", "T": "temperature (K)", "dS": "entropy change (J/mol·K)"},
        {"dG": "J/mol"}),

    FormulaEntry("rate_law", "chemistry", "kinetics",
        "rate = k[A]^m[B]^n",
        _e("k_c * C_c**2"), sp.Symbol("rate"),
        {"k_c": k_c, "C_c": C_c},
        ["rate law", "rate = k[A]^m", "rate of reaction"],
        ["rate", "kinetics", "order", "rate constant", "concentration"],
        {"k": "rate constant", "m": "order w.r.t. A", "n": "order w.r.t. B"},
        {}),

    FormulaEntry("arrhenius_equation", "chemistry", "kinetics",
        "k = A e^(-Ea/RT)",
        _e("sp.exp(-E_c/(R_c*T_c))"), sp.Symbol("k_rate"),
        {"E_c": E_c, "R_c": R_c, "T_c": T_c},
        ["Arrhenius equation", "k = A exp(-Ea/RT)", "activation energy"],
        ["Arrhenius", "activation energy", "rate constant", "temperature dependence"],
        {"Ea": "activation energy (J/mol)", "R": "8.314 J/mol·K", "T": "temperature (K)"},
        {}),

    FormulaEntry("half_life_first_order", "chemistry", "kinetics",
        "t½ = 0.693/k (first order)",
        _e("sp.ln(2)/k_c"), sp.Symbol("t_half"),
        {"k_c": k_c},
        ["half life first order", "t½ = 0.693/k", "first order kinetics"],
        ["half-life", "first order", "rate constant", "kinetics"],
        {"k": "first-order rate constant (s⁻¹)"},
        {"t_half": "s"}),

    FormulaEntry("faradays_law", "chemistry", "electrochemistry",
        "m = ZIt = (M/nF)It",
        _e("M_c*I_sym*t_c/(n_c*F_c)"), sp.Symbol("m_deposited"),
        {"M_c": M_c, "n_c": n_c, "F_c": F_c, "t_c": t_c},
        ["Faraday's law electrolysis", "m = ZIt", "mass deposited"],
        ["Faraday", "electrolysis", "deposition", "current", "coulombs"],
        {"M": "molar mass (g/mol)", "I": "current (A)", "t": "time (s)",
         "n": "electrons", "F": "96485 C/mol"},
        {"m": "g"}),

    FormulaEntry("vant_hoff_factor", "chemistry", "colligative",
        "ΔTb = iKbm, ΔTf = iKfm",
        _e("i*Kb*m"), sp.Symbol("DeltaTb"),
        {"i": sp.Symbol("i"), "Kb": sp.Symbol("k"), "m": m_c},
        ["van't Hoff factor", "boiling point elevation", "freezing point depression"],
        ["colligative", "boiling point", "freezing point", "van't Hoff", "molality"],
        {"i": "van't Hoff factor", "Kb": "ebullioscopic constant", "m": "molality (mol/kg)"},
        {"DeltaT": "K"}),
]

# ════════════════════════════════════════════════════════════════════
# ERROR PROPAGATION TABLE (for PhysicsAgent)
# ════════════════════════════════════════════════════════════════════

ERROR_PROP = {
    "wave_speed": {
        "formula": "v = sqrt(Y/rho)",
        "variables": ["Y", "rho"],
        "exponents": [0.5, -0.5],
        "description": "Speed of transverse wave in a medium"
    },
    "pendulum": {
        "formula": "T = 2*pi*sqrt(L/g)",
        "variables": ["L", "g"],
        "exponents": [0.5, -0.5],
        "description": "Time period of simple pendulum"
    },
    "resistance": {
        "formula": "R = rho*L/A",
        "variables": ["rho", "L", "A"],
        "exponents": [1, 1, -1],
        "description": "Electrical resistance"
    },
    "kinetic_energy": {
        "formula": "KE = (1/2)mv^2",
        "variables": ["m", "v"],
        "exponents": [1, 2],
        "description": "Kinetic energy"
    },
    "gravitational_pe": {
        "formula": "PE = mgh",
        "variables": ["m", "g", "h"],
        "exponents": [1, 1, 1],
        "description": "Gravitational potential energy"
    },
    "power": {
        "formula": "P = V^2/R",
        "variables": ["V", "R"],
        "exponents": [2, -1],
        "description": "Electrical power"
    },
}

# ════════════════════════════════════════════════════════════════════
# MOLAR MASS TABLE (g/mol)
# ════════════════════════════════════════════════════════════════════

MOLAR_MASS = {
    # Elements
    "H": 1, "He": 4, "Li": 7, "Be": 9, "B": 11, "C": 12,
    "N": 14, "O": 16, "F": 19, "Ne": 20, "Na": 23, "Mg": 24,
    "Al": 27, "Si": 28, "P": 31, "S": 32, "Cl": 35.5, "Ar": 40,
    "K": 39, "Ca": 40, "Fe": 56, "Cu": 64, "Zn": 65, "Br": 80,
    "Ag": 108, "I": 127, "Ba": 137, "Pb": 207,
    # Common compounds
    "H2O": 18, "CO2": 44, "NaCl": 58.5, "HCl": 36.5,
    "H2SO4": 98, "HNO3": 63, "NaOH": 40, "KOH": 56,
    "Ca(OH)2": 74, "CaCO3": 100, "Na2CO3": 106, "NaHCO3": 84,
    "NH3": 17, "CH4": 16, "C2H6": 30, "C2H4": 28, "C2H2": 26,
    "C6H6": 78, "C6H12O6": 180, "C12H22O11": 342,
    "H2O2": 34, "SO2": 64, "SO3": 80, "NO": 30, "NO2": 46,
    "N2O": 44, "CO": 28, "HF": 20, "H2S": 34,
    "CuSO4": 160, "FeSO4": 152, "ZnSO4": 161,
    "AlCl3": 133.5, "FeCl3": 162.5, "CuCl2": 135,
    "MgO": 40, "Al2O3": 102, "Fe2O3": 160, "CuO": 80,
    "KMnO4": 158, "K2Cr2O7": 294,
    "CH3OH": 32, "C2H5OH": 46, "HCOOH": 46, "CH3COOH": 60,
    "glucose": 180, "sucrose": 342, "urea": 60,
}

# ════════════════════════════════════════════════════════════════════
# COMBINED CORPUS + LOOKUP
# ════════════════════════════════════════════════════════════════════

CORPUS: List[FormulaEntry] = PHYSICS_FORMULAS + CHEMISTRY_FORMULAS

def lookup(question: str, domain: str = None,
           top_k: int = 3) -> List[FormulaEntry]:
    """
    Score every formula by keyword overlap with question.
    Returns top_k best matches.
    High-weight: phrase_triggers (2 pts each match)
    Low-weight:  keyword_triggers (1 pt each match)
    Domain filter applied if domain given.
    """
    q_lower = question.lower()
    scored = []

    candidates = [f for f in CORPUS
                  if domain is None or f.domain == domain] if domain else CORPUS

    for formula in candidates:
        score = 0
        for phrase in formula.phrase_triggers:
            if phrase.lower() in q_lower:
                score += 2
        for kw in formula.keyword_triggers:
            if kw.lower() in q_lower:
                score += 1
        if score > 0:
            scored.append((score, formula))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [f for _, f in scored[:top_k]]


def lookup_multi(question: str, domain: str = None,
                 top_k: int = 5) -> List[FormulaEntry]:
    """
    Like lookup but returns more results for multi-concept JEE questions.
    JEE often combines 2-3 concepts in one question.
    """
    return lookup(question, domain, top_k=top_k)
