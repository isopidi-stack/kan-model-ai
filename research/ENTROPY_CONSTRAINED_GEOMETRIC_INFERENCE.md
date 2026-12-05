# KAN research proposal 02 — Entropy, truth constraints and geometric inference

**Ad veritatem.** Owner idea checkpoint 2026-12-06. Status: PARKED_DESIGN_ONLY. Future Project KAN research, not implementation, training, security certification, or a claim of intelligence emerging spontaneously. Companion: [KAN–SKA low-rank metric proposal](KAN_SKA_PROPOSAL.md).

## Motivation and attribution

Owner supplied Gemini's account of QUANTIOTA / Bouarfa Mahi, "The Entropy is the Machine Learning": https://www.youtube.com/watch?v=XNMP-QVstqo . The supplied account describes SKA entropy as H = -(1/ln 2) integral z dD, z=WX+b, D=sigmoid(z), and reports a claim that this integral constitutes learning. This note preserves that inspiration, not an independently verified video transcript or endorsement. The identity below is independently derived elementary calculus, not a new entropy theorem.

## Exact entropy identity and its limitation

For 0<D<1 and z=log(D/(1-D)), binary Shannon entropy is

$$S(D)=-[D\ln D+(1-D)\ln(1-D)]/\ln 2.$$

Hence

$$dS/dD=-z/\ln 2,\qquad S(D_1)-S(D_0)=-\frac{1}{\ln 2}\int_{D_0}^{D_1}z\,dD.$$

For D0=1/2 and D1=sigmoid(2) approximately 0.880797, entropy changes from 1 bit to approximately 0.527065 bit, a reduction of about 0.472935 bit. The integral is a difference of state functions, not a learning rule, and it needs a reference constant to equal absolute entropy. The identity extends componentwise to independent Bernoulli entropy sums; it is not joint entropy for correlated variables without additional conditions.

For the sigmoid parameterization,

$$\frac{dS}{dz}=-zD(1-D)/\ln 2.$$

Unconstrained entropy minimization favors either confident extreme as |z| grows; either class can be confidently wrong. The minimum 0 is attained at the probability endpoints, approached as |z| tends to infinity. At z=0 the derivative vanishes; no claim that descent always or immediately reaches an endpoint. Low predictive entropy is not correctness, calibration, knowledge, or information gain. For example, if the true class is 1, D=0.001 has entropy about 0.0114 bit but log loss about 6.908 nats. Supervised proper scoring, validated constraints, evidence and task objectives supply the missing grounding. Entropy minimization may be useful only under explicit assumptions, e.g. qualified semi-supervised objectives; test collapse and overconfidence.

## Research hypothesis: rendering a query as constrained inference

Geometry is a computational substrate, not by itself a mind. The analogy to rendering is structural, not a universal equivalence between optics and reasoning. We propose a hybrid architecture in which knowledge/embedding states have explicit semantics, evidence provenance, and consistency constraints; a query is an observer functional over admissible states.

Let s denote a latent structured state, E immutable observations with provenance, C(E) justified constraints, and F(E)={s:C(E,s)} the feasible set. A query O induces the answer set O(F(E)). Reject an answer only by a sound exclusion rule relative to the model. Return a value or enclosure only to the extent justified; multiple admissible answers remain alternatives, and missing evidence remains unresolved. Empty feasible sets indicate inconsistent model/evidence (not vacuous truth or permission to return anything). For uncertainty in model, calibration or constraints, preserve the associated branches and qualifications.

For numeric observables, a sufficient observer-resolution condition is diam O(F(E)) <= epsilon_O; for discrete answers, check agreement across all admissible states. With only a bounded enumerated population, label any resolution result as scoped, not exhaustive. A learned metric or confidence estimate is not a proof of truth. Observational equivalence is not necessarily physical or semantic identity.

Conceptual pipeline:
1. KAN proposes latent state candidates, scalar fields, residuals or query-conditioned search priorities. Existing SKA-inspired metric can guide proposal paths, not establish validity.
2. Shield retains raw observations, dependency graph and competing hypotheses; exact checks certify contradictions only within declared semantics. Learned anomaly scores remain separately calibrated diagnostics.
3. PAOHA retains dependencies, computes observer-relevant bounds, and schedules resolution according to query needs without deleting supplementary information.
4. ARGON-inspired projective/ray rendering operations may implement appropriate constraint and readout maps, provided their semantics, invariance and correctness are derived. No assumption that every knowledge problem can be embedded in twistor incidence or solved efficiently.
5. Return answer, uncertainty, provenance and reason for abstention. No fabricated confidence, silent overwrite or irreversible collapse.

Mug research precedent: all-zero occupancy satisfies exclusions but explains no observations. Positive support is not uniqueness; the full saved alternative union may be wider than a single feasible group. Point identity, surface connectivity and optical visibility are distinct constraints. Likewise in knowledge models, agreement of representations, semantic entailment, and truth in the world are separate questions. Exact arithmetic does not make an incorrect physical or semantic model true.

## Future falsifiable experiments (separate authorization required)

E0 entropy identity: analytic derivative, finite-difference and quadrature parity, reference constant, confident-wrong and stationary-point cases; compare entropy-only objective against evidence-grounded proper scoring. Record collapse and calibration.

E1 exact toy reasoning: small Boolean/finite-domain constraint systems with independently enumerated oracle; consistent, inconsistent, underdetermined and out-of-distribution inputs. Compare ordinary KAN proposals, entropy-only, exact constraint inference, and hybrid proposal + verifier. Test answer-set recall, contradiction rejection, abstention, calibration, accuracy/coverage tradeoff and cost. Do not assume geometry adds value; preserve negative results.

E2 correlated evidence: duplicate observation IDs, mutually exclusive alternatives, higher-order conflicts, ambiguous queries and downstream observer reactivation. Check that duplicated evidence does not produce false confidence and that unobserved sectors remain recoverable.

E3 knowledge/embedding extension: define explicit semantics for any proposed geometric encoding, transformation and decoder. Compare to ordinary constraint solvers and learned baselines at matched resources. Separate representational complexity, solver complexity and physical/semantic fidelity. Audit counterexamples, adversarial ambiguity, and out-of-distribution behavior. No claims of general intelligence, universal reasoning, self-initiation, or improvement of all AI absent controlled evidence.

Long-term ambition: reusable evidence-grounded inference and calibrated abstention instruments that can be evaluated across different AI architectures. The ambition is not a current result.

## Main project separation and restart

No source modification or training for Project KAN in this checkpoint. The main 3PNN1 renderer remains the priority. Latest owner research checkpoint is Mug13 completed within exploratory scope (not the older Mug12 restart, and not the earlier suggestion to start Mug13). Mug13 archive 3PNN1_MUG13_CONTINUITY_AUDIT.zip SHA256 89711d8b6130625b4e0c4bc5e7deaf0f19265c15e66673a5b957abbd96cd8e5a, as reported in the prior research turn; not rehashed in this documentation-only publication. Mug12 SHA256 7ff0e2da9170585862778a8cefc66b61840c300b5802b8f2d09be042747b4818. Mug13: 254 radius1–2 tuples, 17 observing-camera inner-clearance records (13 distinct group tuples), zero whole-far-cell uniform winding certificates, exact zero-winding endpoint variants for all 17. No visibility hyperedge promoted. Next Mug14: observer-driven subdivision of farther cells into conditional blocked and unresolved domains, preserving coverage, exact original cell constraints, shared dependencies, and the unproved occupied continuous-patch premise. Do not conflate fixed-endpoint winding with whole-hypothesis exclusion. No accepted pose change or formal Gate 9J.1 change. This pointer is a research handoff, not a new renderer repository update.

**Penrose in. Penrose throughout. Penrose out. Ad veritatem.**
