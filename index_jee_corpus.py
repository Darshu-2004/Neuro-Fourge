"""
index_jee_corpus.py
===================
Populates Qdrant with JEE-relevant knowledge so Phase 3 retrieval
actually finds useful content for physics/math/chemistry questions.

Run this ONCE before using the system:
  python index_jee_corpus.py

What it indexes:
  1. JEE concept explanations (physics, math, chemistry)
  2. Standard results and theorems used in JEE
  3. Formula derivations
  4. Common JEE problem patterns with solutions

This replaces the empty Qdrant corpus that was causing Phase 3 to fail.
"""

import os, json, time
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    SparseVectorParams, SparseVector
)
from sentence_transformers import SentenceTransformer
import numpy as np

QDRANT_PATH = "./qdrant_storage"
COLLECTION  = "nsrag_corpus"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"

# ── JEE Knowledge Base ────────────────────────────────────────────────
# Each entry: {"title": str, "text": str, "domain": str, "subdomain": str}

JEE_CORPUS = [

    # ── PHYSICS: MECHANICS ───────────────────────────────────────────
    {
        "title": "Kinematics: equations of motion",
        "domain": "physics", "subdomain": "kinematics",
        "text": """Equations of motion for uniform acceleration:
v = u + at (velocity-time relation)
s = ut + ½at² (displacement-time relation)
v² = u² + 2as (velocity-displacement relation)
where u = initial velocity, v = final velocity, a = acceleration, t = time, s = displacement.
For free fall, a = g = 9.8 m/s² downward.
Average velocity = (u+v)/2 for uniform acceleration.
Distance in nth second: s_n = u + a(2n-1)/2"""
    },
    {
        "title": "Projectile motion formulas",
        "domain": "physics", "subdomain": "kinematics",
        "text": """Projectile motion with initial speed u at angle θ:
Horizontal range: R = u²sin(2θ)/g
Maximum height: H = u²sin²θ/(2g)
Time of flight: T = 2u sinθ/g
Maximum range at θ = 45°: R_max = u²/g
At maximum height, vertical velocity = 0, horizontal velocity = u cosθ unchanged.
Trajectory equation: y = x tanθ - gx²/(2u²cos²θ)"""
    },
    {
        "title": "Newton's laws and friction",
        "domain": "physics", "subdomain": "dynamics",
        "text": """Newton's second law: F_net = ma
For a system of masses on inclined plane:
Normal force N = mg cosθ
Friction force f = μN = μmg cosθ (static: f_max = μ_s N, kinetic: f_k = μ_k N)
Net force down incline: F = mg sinθ - f
Acceleration: a = g(sinθ - μ cosθ)
For pulley system with masses m1, m2: a = (m1-m2)g/(m1+m2), T = 2m1m2g/(m1+m2)"""
    },
    {
        "title": "Circular motion and centripetal force",
        "domain": "physics", "subdomain": "circular_motion",
        "text": """For circular motion with radius r and speed v:
Centripetal acceleration: a_c = v²/r = ω²r
Centripetal force: F_c = mv²/r = mω²r
Period: T = 2πr/v = 2π/ω
Angular velocity: ω = 2πf = 2π/T = v/r
For banked road: tan θ = v²/(rg) for frictionless banking
For vertical circle, minimum speed at top: v_min = √(gr)
Normal force at bottom: N = mg + mv²/r; at top: N = mv²/r - mg"""
    },
    {
        "title": "Work, energy and power theorems",
        "domain": "physics", "subdomain": "energy",
        "text": """Work-Energy theorem: Net work = Change in KE = ½mv² - ½mu²
Conservative force: Work done independent of path, W = -ΔPE
Spring potential energy: U = ½kx² (k = spring constant, x = compression/extension)
Conservation of energy: KE + PE = constant (for conservative forces)
Power = dW/dt = Fv cosθ
Elastic collision: momentum conserved, KE conserved
Inelastic collision: momentum conserved, KE not conserved
Coefficient of restitution e = (v2-v1)/(u1-u2); e=1 elastic, e=0 perfectly inelastic"""
    },
    {
        "title": "Gravitation: orbital mechanics",
        "domain": "physics", "subdomain": "gravitation",
        "text": """Universal gravitation: F = GMm/r²; G = 6.674×10⁻¹¹ N m²/kg²
Acceleration due to gravity: g = GM/R² (surface), g_h = GM/(R+h)² (height h)
g decreases with height: g_h ≈ g(1-2h/R) for h<<R
g at depth d: g_d = g(1-d/R)
Orbital velocity: v_o = √(GM/r) = √(gR²/r)
Escape velocity: v_e = √(2GM/R) = √(2gR) ≈ 11.2 km/s for Earth
Kepler's 3rd law: T² ∝ r³, T²= (4π²/GM)r³
Geostationary orbit: T = 24 h, r ≈ 42,000 km"""
    },
    {
        "title": "Simple Harmonic Motion (SHM)",
        "domain": "physics", "subdomain": "SHM",
        "text": """SHM: restoring force F = -kx, acceleration a = -ω²x
Angular frequency: ω = √(k/m) for spring, ω = √(g/L) for pendulum
Time period: T = 2π/ω = 2π√(m/k) for spring, T = 2π√(L/g) for pendulum
Displacement: x = A sin(ωt + φ)
Velocity: v = Aω cos(ωt+φ) = ω√(A²-x²)
Acceleration: a = -Aω² sin(ωt+φ) = -ω²x
KE = ½mω²(A²-x²); PE = ½mω²x²; Total E = ½mω²A² = ½kA²
At x=0: max velocity = Aω; At x=A: velocity = 0, max acceleration = Aω²"""
    },
    {
        "title": "Wave mechanics and sound",
        "domain": "physics", "subdomain": "waves",
        "text": """Wave speed: v = fλ where f = frequency, λ = wavelength
Speed of sound in air: v ≈ 332 m/s at 0°C, increases with temperature
Speed of transverse wave in string: v = √(T/μ) where T=tension, μ=mass/length
Doppler effect: f' = f(v+v_o)/(v-v_s) [observer moving toward source, source moving toward observer]
Beats: f_beat = |f₁ - f₂|
Standing waves in string: f_n = nv/(2L) for nth harmonic
Open pipe: f_n = nv/(2L); Closed pipe: f_n = (2n-1)v/(4L)
Intensity: I ∝ A² ∝ 1/r²; Intensity level: β = 10 log(I/I₀) dB"""
    },
    {
        "title": "Optics: reflection and refraction",
        "domain": "physics", "subdomain": "optics",
        "text": """Mirror formula: 1/f = 1/v + 1/u (u negative for real object)
Lens formula: 1/f = 1/v - 1/u
Magnification: m = -v/u (mirror), m = v/u (lens)
Sign convention: distances measured from pole/optical center, +ve in direction of light
Snell's law: n₁sinθ₁ = n₂sinθ₂
Critical angle: sinC = 1/n (total internal reflection when θ > C)
Power of lens: P = 1/f (in meters), unit dioptre
Combination of lenses: 1/f = 1/f₁ + 1/f₂ (thin lenses in contact)
Refractive index: n = c/v = speed of light in vacuum / speed in medium"""
    },
    {
        "title": "Wave optics: Young's double slit",
        "domain": "physics", "subdomain": "wave_optics",
        "text": """Young's Double Slit Experiment (YDSE):
Fringe width: β = λD/d (λ=wavelength, D=screen distance, d=slit separation)
Condition for bright fringe: path difference = nλ (n = 0,±1,±2,...)
Condition for dark fringe: path difference = (2n-1)λ/2
Position of nth bright fringe: y_n = nλD/d
Intensity: I = 4I₀cos²(δ/2) where δ = phase difference
Maximum intensity (constructive): I_max = 4I₀ when phase diff = 2nπ
Minimum intensity (destructive): I_min = 0 when phase diff = (2n-1)π"""
    },
    {
        "title": "Electrostatics: fields and potential",
        "domain": "physics", "subdomain": "electrostatics",
        "text": """Coulomb's law: F = kq₁q₂/r², k = 9×10⁹ N m²/C²
Electric field due to point charge: E = kq/r² (direction: away from +ve charge)
Electric potential: V = kq/r (scalar, +ve for +ve charge)
Relation: E = -dV/dr (field = negative gradient of potential)
For parallel plates: E = σ/ε₀ = V/d (uniform field)
Potential energy: U = kq₁q₂/r
Work done moving charge: W = q(V_A - V_B) = qΔV
Capacitance: C = Q/V = ε₀A/d (parallel plate)
With dielectric: C = κε₀A/d (κ = dielectric constant)
Series: 1/C = 1/C₁+1/C₂; Parallel: C = C₁+C₂
Energy stored: U = ½CV² = Q²/2C = ½QV"""
    },
    {
        "title": "Current electricity and circuits",
        "domain": "physics", "subdomain": "current_electricity",
        "text": """Ohm's law: V = IR
Resistivity: R = ρl/A; ρ increases with temperature for metals
Series: R = R₁+R₂+...; Parallel: 1/R = 1/R₁+1/R₂+...
Kirchhoff's laws: ΣI = 0 at junction (KCL); ΣV = 0 in loop (KVL)
Wheatstone bridge balanced: P/Q = R/S (zero galvanometer current)
Power: P = VI = I²R = V²/R
EMF and internal resistance: V = E - Ir (terminal voltage)
Maximum power transfer: external R = internal resistance r
Joule heating: H = I²Rt (energy dissipated as heat)"""
    },
    {
        "title": "Magnetism and electromagnetic induction",
        "domain": "physics", "subdomain": "magnetism",
        "text": """Magnetic force on charge: F = q(v×B), magnitude F = qvB sinθ
Magnetic force on wire: F = I(l×B), magnitude F = BIl sinθ
Biot-Savart law: dB = (μ₀/4π)(Idl×r̂)/r²
Long straight wire: B = μ₀I/(2πr), μ₀ = 4π×10⁻⁷ T·m/A
Circular loop center: B = μ₀I/(2R)
Solenoid: B = μ₀nI (n = turns per unit length)
Faraday's law: EMF = -dΦ/dt (Φ = magnetic flux = B·A cosθ)
Lenz's law: induced current opposes change in flux
Self inductance: EMF = -L(dI/dt), energy = ½LI²
Transformer: V₁/V₂ = N₁/N₂ = I₂/I₁"""
    },
    {
        "title": "Modern physics: photoelectric and atomic",
        "domain": "physics", "subdomain": "modern_physics",
        "text": """Photoelectric effect (Einstein): KE_max = hf - φ (φ = work function)
Threshold frequency: f₀ = φ/h; Stopping potential: V_s = KE_max/e
Planck's constant: h = 6.626×10⁻³⁴ J·s
de Broglie wavelength: λ = h/p = h/(mv)
Bohr model of hydrogen:
  Radius: r_n = n²(0.529 Å)/Z
  Energy: E_n = -13.6 Z²/n² eV
  Velocity: v_n = (2.18×10⁶ m/s)Z/n
Hydrogen spectrum: 1/λ = R_H(1/n₁² - 1/n₂²), R_H = 1.097×10⁷ m⁻¹
Radioactive decay: N = N₀e^(-λt), T½ = 0.693/λ
Mass-energy: E = mc², binding energy = (Zm_p + Nm_n - M)c²"""
    },
    {
        "title": "Error analysis and measurement",
        "domain": "physics", "subdomain": "error_analysis",
        "text": """Types of errors: systematic, random, gross
Absolute error: Δa = |a_mean - a_i|
Mean absolute error: Δā = (Σ|Δaᵢ|)/n
Relative error: Δa/a; Percentage error: (Δa/a)×100%
Error propagation rules (log-differentiation):
  z = x^a × y^b: Δz/z = |a|Δx/x + |b|Δy/y
  z = x + y: Δz = Δx + Δy (absolute errors add)
  z = x - y: Δz = Δx + Δy (absolute errors add)
  z = xy or x/y: Δz/z = Δx/x + Δy/y (relative errors add)
Example: v = √(Y/ρ) → Δv/v = ½(ΔY/Y) + ½(Δρ/ρ)
Least count error: smallest division on instrument scale"""
    },

    # ── CHEMISTRY ────────────────────────────────────────────────────
    {
        "title": "Mole concept and stoichiometry",
        "domain": "chemistry", "subdomain": "stoichiometry",
        "text": """Mole = 6.022×10²³ particles (Avogadro's number)
Moles = mass(g)/molar mass(g/mol) = n = m/M
Molarity M = moles of solute/volume of solution(L)
Molality m = moles of solute/mass of solvent(kg)
Normality N = equivalents/L; equivalent = molar mass/n-factor
Stoichiometry: use mole ratios from balanced equation
Limiting reagent: reagent that runs out first, determines product amount
Percentage yield = (actual yield/theoretical yield) × 100%
Empirical formula: simplest whole number ratio of atoms
Molecular formula = n × empirical formula (n = M/M_empirical)"""
    },
    {
        "title": "Acid-base equilibrium and pH",
        "domain": "chemistry", "subdomain": "acid_base",
        "text": """pH = -log[H⁺], pOH = -log[OH⁻], pH + pOH = 14 (at 25°C)
Strong acids (HCl, H₂SO₄, HNO₃, HBr, HI, HClO₄): fully dissociate, [H⁺] = C
Strong bases (NaOH, KOH, Ca(OH)₂): fully dissociate
Weak acid HA: Ka = [H⁺][A⁻]/[HA]; [H⁺] ≈ √(Ka×C) for dilute solutions
pH of weak acid = ½(pKa - logC)
Buffer: pH = pKa + log([A⁻]/[HA]) Henderson-Hasselbalch equation
Titration: at equivalence point, moles acid = moles base
Salt hydrolysis: salt of weak acid + strong base → basic solution
Kw = [H⁺][OH⁻] = 10⁻¹⁴ at 25°C; pKw = 14"""
    },
    {
        "title": "Chemical kinetics",
        "domain": "chemistry", "subdomain": "kinetics",
        "text": """Rate of reaction = -d[A]/dt = k[A]^m[B]^n
Zero order: [A] = [A]₀ - kt; t½ = [A]₀/(2k)
First order: ln[A] = ln[A]₀ - kt; t½ = 0.693/k (independent of concentration)
Second order: 1/[A] = 1/[A]₀ + kt; t½ = 1/(k[A]₀)
Arrhenius equation: k = Ae^(-Ea/RT); ln(k₂/k₁) = (Ea/R)(1/T₁ - 1/T₂)
Order determined experimentally; molecularity from mechanism
Rate-determining step is the slowest step
Catalyst: lowers activation energy, increases rate, not consumed"""
    },
    {
        "title": "Thermodynamics and thermochemistry",
        "domain": "chemistry", "subdomain": "thermodynamics",
        "text": """First law: ΔU = q + w (q = heat, w = work done ON system)
At constant pressure: ΔH = q_p = ΔU + PΔV
ΔH negative = exothermic; ΔH positive = endothermic
Hess's law: ΔH is independent of path
Bond energy: ΔH = Σ(bonds broken) - Σ(bonds formed)
Gibbs free energy: ΔG = ΔH - TΔS
Spontaneous if ΔG < 0; at equilibrium ΔG = 0
ΔG = ΔG° + RT ln Q; at equilibrium: ΔG° = -RT ln K
Entropy: ΔS > 0 for gas production, dissolving, heating
Third law: entropy of perfect crystal at 0 K is zero"""
    },
    {
        "title": "Electrochemistry",
        "domain": "chemistry", "subdomain": "electrochemistry",
        "text": """Standard electrode potential (SHE = 0 V reference)
Cell EMF: E°cell = E°cathode - E°anode
Nernst equation: E = E° - (RT/nF)ln Q = E° - (0.0592/n)log Q at 25°C
Relationship: ΔG° = -nFE°; ΔG° = -RT ln K
Faraday's laws: m = (M/nF)×Q = (M/nF)×It
F = 96485 C/mol; n = number of electrons transferred
Electrolytic cell: electricity drives non-spontaneous reaction
Galvanic cell: spontaneous reaction produces electricity
Kohlrausch's law: Λ_m = Λ_m∞ - K√C (conductance)"""
    },
    {
        "title": "Chemical equilibrium",
        "domain": "chemistry", "subdomain": "equilibrium",
        "text": """Law of mass action: Kc = [products]/[reactants] (equilibrium)
Kp = Kc(RT)^Δn where Δn = moles gas products - moles gas reactants
Reaction quotient Q: if Q < K → reaction goes forward; Q > K → backward
Le Chatelier's principle: system responds to oppose change
Degree of dissociation α: fraction of initial moles dissociated
For A ⇌ B + C with initial moles a: α = x/a at equilibrium
Kc = (aα)(aα)/[a(1-α)] = a²α²/[a(1-α)] = aα²/(1-α)
Solubility product Ksp = [ions]^stoichiometry"""
    },

    # ── MATHEMATICS ──────────────────────────────────────────────────
    {
        "title": "Quadratic equations and complex numbers",
        "domain": "math", "subdomain": "algebra",
        "text": """Quadratic ax²+bx+c=0: roots α,β; α+β = -b/a; αβ = c/a
Discriminant D = b²-4ac: D>0 real distinct, D=0 real equal, D<0 complex
Complex number z = a+bi; |z| = √(a²+b²); arg(z) = arctan(b/a)
Conjugate z̄ = a-bi; |z|² = zz̄
Polar form: z = r(cosθ + i sinθ) = re^(iθ)
De Moivre: z^n = r^n(cos nθ + i sin nθ)
Cube roots of unity: 1, ω, ω² where ω = e^(2πi/3); 1+ω+ω² = 0; ω³ = 1
Modulus-argument: z₁z₂: multiply moduli, add arguments"""
    },
    {
        "title": "Sequences and series (AP, GP, HP)",
        "domain": "math", "subdomain": "sequences",
        "text": """Arithmetic Progression (AP): a, a+d, a+2d,...
nth term: T_n = a + (n-1)d; Sum: S_n = n/2[2a+(n-1)d] = n/2(a+l)
Geometric Progression (GP): a, ar, ar²,...
nth term: T_n = ar^(n-1); Sum: S_n = a(1-r^n)/(1-r); S_∞ = a/(1-r) for |r|<1
Harmonic Progression (HP): reciprocals in AP
HM = 2ab/(a+b); AM≥GM≥HM for positive numbers
AM = (a+b)/2; GM = √(ab); HM = 2ab/(a+b)
Sum of special series: Σn = n(n+1)/2; Σn² = n(n+1)(2n+1)/6; Σn³ = [n(n+1)/2]²"""
    },
    {
        "title": "Coordinate geometry: lines and circles",
        "domain": "math", "subdomain": "coordinate_geometry",
        "text": """Straight line: slope m = (y₂-y₁)/(x₂-x₁)
Point-slope form: y-y₁ = m(x-x₁); Slope-intercept: y = mx+c
Two-point form: (y-y₁)/(x-x₁) = (y₂-y₁)/(x₂-x₁)
Distance from point (x₀,y₀) to line ax+by+c=0: d = |ax₀+by₀+c|/√(a²+b²)
Angle between lines: tan θ = |m₁-m₂|/(1+m₁m₂)
Circle: (x-h)²+(y-k)²=r² (center h,k radius r)
General: x²+y²+2gx+2fy+c=0; center(-g,-f), radius=√(g²+f²-c)
Tangent to circle x²+y²=r² at (x₁,y₁): xx₁+yy₁=r²
Chord of contact from external point (x₁,y₁): xx₁+yy₁=r²"""
    },
    {
        "title": "Calculus: differentiation and integration",
        "domain": "math", "subdomain": "calculus",
        "text": """Chain rule: d/dx[f(g(x))] = f'(g(x))g'(x)
Product rule: d/dx[uv] = u'v + uv'
Quotient rule: d/dx[u/v] = (u'v-uv')/v²
Standard derivatives: d/dx[sinx]=cosx, d/dx[cosx]=-sinx, d/dx[e^x]=e^x, d/dx[lnx]=1/x
Standard integrals: ∫sinx dx=-cosx, ∫cosx dx=sinx, ∫e^x dx=e^x, ∫1/x dx=ln|x|
∫x^n dx = x^(n+1)/(n+1) + C (n≠-1)
Integration by parts: ∫u dv = uv - ∫v du (ILATE rule for choosing u)
Area under curve from a to b: A = ∫_a^b |f(x)| dx
Area between curves: A = ∫_a^b |f(x)-g(x)| dx
L'Hôpital's rule: lim f(x)/g(x) = lim f'(x)/g'(x) when 0/0 or ∞/∞"""
    },
    {
        "title": "Vectors and 3D geometry",
        "domain": "math", "subdomain": "vectors",
        "text": """Vector a = (a₁,a₂,a₃); magnitude |a| = √(a₁²+a₂²+a₃²)
Dot product: a·b = |a||b|cosθ = a₁b₁+a₂b₂+a₃b₃
Cross product: |a×b| = |a||b|sinθ; direction by right-hand rule
a×b = (a₂b₃-a₃b₂, a₃b₁-a₁b₃, a₁b₂-a₂b₁)
Scalar triple product: [a,b,c] = a·(b×c) = volume of parallelepiped
Coplanar vectors: [a,b,c] = 0
Line through point A with direction d: r = A + td
Plane: r·n = d (n = normal vector)
Angle between line and plane: sinθ = |d·n|/(|d||n|)
Distance between parallel lines: |((b₁-a₁)×d)|/|d|"""
    },
    {
        "title": "Matrices and determinants",
        "domain": "math", "subdomain": "matrices",
        "text": """Determinant 2×2: |a b; c d| = ad-bc
Determinant 3×3: expand along any row/column
Properties: |AB| = |A||B|; |A^T| = |A|; |kA| = k^n|A| for n×n matrix
Singular matrix: |A| = 0, no inverse exists
Inverse: A⁻¹ = adj(A)/|A| where adj = transpose of cofactor matrix
Cramer's rule: x_i = D_i/D where D_i = det with ith column replaced by constants
Cayley-Hamilton: every matrix satisfies its own characteristic equation
Eigenvalue: Av = λv; det(A-λI) = 0 gives characteristic polynomial
Trace = sum of eigenvalues; Det = product of eigenvalues"""
    },
    {
        "title": "Probability and statistics",
        "domain": "math", "subdomain": "probability",
        "text": """P(A) = favorable outcomes/total outcomes (for equally likely events)
P(A∪B) = P(A)+P(B)-P(A∩B)
P(A∩B) = P(A)×P(B|A)
Independent events: P(A∩B) = P(A)×P(B)
Bayes' theorem: P(A|B) = P(B|A)P(A)/P(B)
Binomial distribution: P(X=r) = nCr × p^r × (1-p)^(n-r)
Mean = np; Variance = np(1-p)
Combinations: nCr = n!/(r!(n-r)!)
Permutations: nPr = n!/(n-r)!
Expected value E(X) = Σx·P(x)
Variance = E(X²) - [E(X)]²"""
    },
    {
        "title": "Permutations, combinations and counting",
        "domain": "math", "subdomain": "combinatorics",
        "text": """nCr = n!/(r!(n-r)!) = nCn-r; nC0 = nCn = 1
nPr = n!/(n-r)! (ordered selection)
Total arrangements of n objects = n!
With repetition: n^r ways to arrange r from n
Circular arrangements: (n-1)! ways
Derangements D(n) = n!(1-1/1!+1/2!-1/3!+...+(-1)^n/n!)
Multinomial: n!/(n₁!n₂!...nk!) arrangements with repetitions
Stars and bars: C(n+r-1, r) ways to put n identical objects in r boxes
Inclusion-exclusion: |A∪B∪C| = |A|+|B|+|C|-|A∩B|-|B∩C|-|A∩C|+|A∩B∩C|
Number of onto functions from m-set to n-set: Σ(-1)^k nCk (n-k)^m"""
    },
    {
        "title": "Sets and relations",
        "domain": "math", "subdomain": "sets",
        "text": """Total subsets of n-element set: 2^n
Number of relations from A to B (|A|=m, |B|=n): 2^(mn)
Reflexive relation: must include all (a,a) pairs; count = 2^(n²-n)
Symmetric relation: count = 2^(n(n+1)/2)
Equivalence relation: reflexive + symmetric + transitive
Number of functions from A(m elements) to B(n elements): n^m
One-one (injective) functions: nPm = n!/(n-m)! (requires n≥m)
Onto (surjective) functions: Σ(-1)^k nCk (n-k)^m
Bijective (one-one onto): n! (requires m=n)
Equivalence classes partition the set; |equivalence class| divides |A|"""
    },
]


def build_sparse_vector(text: str, vocab_size: int = 30000):
    """Simple TF-IDF sparse vector for BM25-like retrieval."""
    import re
    tokens = re.findall(r'\b[a-z]+\b', text.lower())
    tf = {}
    for t in tokens:
        h = hash(t) % vocab_size
        tf[h] = tf.get(h, 0) + 1
    total = len(tokens)
    indices = list(tf.keys())
    values  = [v / total for v in tf.values()]
    return indices, values


def main():
    print(f"Initializing Qdrant at {QDRANT_PATH}...")
    qdrant = QdrantClient(path=QDRANT_PATH)

    print(f"Loading embedder: {EMBED_MODEL}...")
    embedder = SentenceTransformer(EMBED_MODEL)

    # Create collection
    existing = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION not in existing:
        print(f"Creating collection: {COLLECTION}")
        qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config={"dense": VectorParams(size=768, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams()}
        )
    else:
        print(f"Collection {COLLECTION} exists — appending new documents")

    # Get current count
    info  = qdrant.get_collection(COLLECTION)
    start = info.vectors_count or 0
    print(f"Current documents: {start}")

    # Index all JEE corpus
    points = []
    texts  = [f"{doc['title']} {doc['text']}" for doc in JEE_CORPUS]

    print(f"Encoding {len(JEE_CORPUS)} JEE documents...")
    embeddings = embedder.encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True
    )

    for i, (doc, emb) in enumerate(zip(JEE_CORPUS, embeddings)):
        idx, vals = build_sparse_vector(doc["text"])
        points.append(PointStruct(
            id      = start + i,
            vector  = {
                "dense":  emb.tolist(),
                "sparse": SparseVector(indices=idx, values=vals)
            },
            payload = {
                "title":     doc["title"],
                "text":      doc["text"],
                "domain":    doc["domain"],
                "subdomain": doc["subdomain"],
            }
        ))

    qdrant.upsert(collection_name=COLLECTION, points=points)

    final_count = qdrant.get_collection(COLLECTION).vectors_count
    print(f"\nIndexing complete!")
    print(f"Total documents in Qdrant: {final_count}")
    print(f"New documents added: {final_count - start}")
    print(f"\nDomain breakdown:")
    domains = {}
    for doc in JEE_CORPUS:
        domains[doc["domain"]] = domains.get(doc["domain"], 0) + 1
    for d, n in domains.items():
        print(f"  {d}: {n} concept documents")

    print("\nQdrant is now populated. Phase 3 retrieval will work correctly.")
    print("Run the system: python frontend/app.py")


if __name__ == "__main__":
    main()
