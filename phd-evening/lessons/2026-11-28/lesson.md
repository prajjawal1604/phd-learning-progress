# Evening PhD deep dive — 2026-11-28 (Asia/Kolkata)
## Judge bias, attribution axioms and reproducible explanation audits
**Historical backfill created 30 November 2026.** Same-day [morning lesson](../../../phd-morning/lessons/2026-11-28/lesson.md) and [morning references](../../../phd-morning/lessons/2026-11-28/references/index.md) fetched from main before authoring. Morning blob: `eb531a8a300a3ebe6eb522899bedad7837adb13d`; reference blob: `e968b14d063c0b3c56749a5eedc39a55e05ae800`. Source syllabi: [Advanced Generative AI](../../../advanced-generative-ai/syllabus.md), [AI for Cybersecurity](../../../ai-for-cybersecurity/syllabus.md). This is a same-topic deeper treatment, not a new syllabus session.

## Spoken navigation and prerequisites
10 minutes: explain the central distinction, derive one formula aloud, answer questions 1–2. 30 minutes: work both derivations, inspect the counterexample, trace the architecture and answer all oral questions. Extended 75–110 minutes: reproduce the lab while stationary, design the proposed experiment, critique the references and record a short research memo. Tutor protocol: ask one question, wait for spoken reasoning, challenge an assumption, then give the worked answer and follow-up. Prerequisites: today's morning lesson, conditional probability, basic calculus/algebra, held-out evaluation and Python. Define all new symbols at first use.

# Part I — Generative AI, deeper mechanisms
## 1. Chance-corrected agreement and imbalance
Morning introduced kappa. For confusion table rows reviewer A, columns B, p_o is diagonal fraction; p_e is the dot product of reviewer marginal proportions. With table [[5,1],[1,3]], p_o=.8, p_e=.52, κ=.5833. With rare positives and table [[95,2],[2,1]], p_o=.96, p_e=.97²+.03²=.9418, κ=.3127. Agreement rises while chance-adjusted agreement falls. Neither statistic proves correctness because both judges may share a bias. Report reviewer agreement with gold adjudication, label prevalence and category-level errors.

For pairwise judge order bias, score a pair twice with candidate order swapped, map choices back to candidate IDs, and measure inconsistency. A judge can be repeatable for the same ordering yet biased after swapping. Randomize order and blind system identity. A human rubric must define evidence support independently of fluency; two reviewers adjudicate disputed cases. Assess confidence intervals by question family and audit near-duplicate contamination.

# Part II — Cybersecurity, deeper mechanisms
## 2. Derive Shapley values and test their assumptions
For feature set N of size n and coalition value v(S), φ_i=Σ_{S⊆N\{i}} |S|!(n−|S|−1)!/n! · [v(S∪{i})−v(S)]. The weight is the fraction of random feature orderings in which S precedes i. Summing marginal effects across a permutation telescopes to v(N)−v(∅); averaging yields efficiency. For correlated variables, conditional and interventional value functions differ. A feature absent from the model may receive conditional attribution because it predicts a used feature. Explain the chosen semantics rather than claiming causal effects. Exact enumeration costs exponential coalitions; sampling or model-specific algorithms trade computation for approximation.

## 3. Counterexample: a proxy feature
Suppose f(x)=x1, and x2=x1 in the observed data. For x=(1,1), baseline E[f]=0 under a centered illustrative distribution, conditional v({x1})=v({x2})=1, v({x1,x2})=1; each gets .5. Under an independent/interventional missing-feature treatment, v({x2})=0 and attribution is (1,0). Both explanations answer different questions. A source port correlated with capture day can appear important without causally identifying an attack. Compare valid perturbations, repeated fits and grouped holdout performance before giving analysts actionable explanations.

## 4. Operational audit
Inspect true positives, false positives and false negatives separately; a global mean absolute attribution can hide rare critical failures. Preserve feature units, reference distribution, model version and the explanation method. Never expose sensitive identifiers in shared explanation traces.

## Architecture and trust boundaries
```text
Answer pairs -> randomized presentation -> judge + blinded humans -> agreement and gold accuracy
Frozen IDS + background distribution -> coalition values -> local attributions -> stability audit
``

## Worked case and experiment design
A fabricated alert model uses a capture-time proxy. The analyst sees a high attribution for a correlated field; it is not a causal incident explanation. Simultaneously, a text judge prefers a polished unsupported answer. Audit evidence support and attribution assumptions. Treat this as a constructed pedagogical case, not an observed deployment. Define the unit of analysis, fixed baseline, held-out groups and observable success/failure before changing a parameter. Keep raw outcomes and report numerators and denominators. If the system cannot observe an essential signal, no amount of persuasive explanation can supply evidence. Use only public or fabricated data and simulated tools; no real secrets, production targets, external actions or sensitive traces. Human authority is required for high-impact real decisions.

## Advanced runnable Python lab (standard library)
```python
from math import factorial
from itertools import combinations
def kappa(a,b,c,d):
    n=a+b+c+d; po=(a+d)/n
    pe=((a+b)*(a+c)+(c+d)*(b+d))/n**2
    return (po-pe)/(1-pe)
print(round(kappa(5,1,1,3),4),round(kappa(95,2,2,1),4))
def shap(v,features):
    n=len(features); out={}
    for i in features:
        rest=[j for j in features if j!=i]; total=0
        for k in range(n):
            for group in combinations(rest,k):
                s=frozenset(group)
                total+=factorial(k)*factorial(n-k-1)/factorial(n)*(v[s|{i}]-v[s])
        out[i]=total
    return out
v={frozenset():0,frozenset({0}):1,frozenset({1}):1,frozenset({0,1}):1}
print(shap(v,[0,1]))
v[frozenset({1})]=0
print(shap(v,[0,1]))
``
Expected outputs: 0.5833 0.3127 (rounded); {0: 0.5, 1: 0.5}; {0: 1.0, 1: 0.0}. The code is a compact mechanism demonstration, not a complete model training or production system. Outputs are analytically predicted; runtime execution not independently verified. Extend by varying one parameter at a time, logging assumptions and comparing a matched baseline. Save raw results and limitations. Do not run code while walking.

## Paper critique, counterexamples and research extension
Lundberg and Lee's framework unifies additive attributions under stated conditions; it does not establish causal effects. Norman et al. (2026 preprint) reports judge consistency and validity can diverge; our independent order-swap audit is a test design, not reproduction of their numerical results.

Compare order-randomized evidence-specific judging with an unblinded baseline, and conditional versus interventional attribution stability on a controlled proxy dataset. Predeclare human gold adjudication, group splits, error taxonomy and acceptable stability criterion. Write the primary hypothesis, falsifying observation, expected deployment constraint and uncertainty method before evaluation. If samples share a document, incident or generator, use that group as the resampling unit. Retain negative results and avoid interpreting a small synthetic suite as universal protection. Separate measured results from design-level proposals.

## Progressive Socratic oral examination
1. **Q:** Why can high agreement have modest kappa?
   **Answer:** Marginal label imbalance makes chance agreement high.
   **Follow-up:** Can both reviewers still be wrong?

2. **Q:** How detect position bias?
   **Answer:** Swap presentation order and map choices to stable IDs.
   **Follow-up:** Why blind model names?

3. **Q:** Why do Shapley contributions sum to the output difference?
   **Answer:** Marginal changes telescope along each ordering.
   **Follow-up:** What baseline determines that difference?

4. **Q:** Can an unused feature get conditional attribution?
   **Answer:** Yes, through dependence on a used feature.
   **Follow-up:** Does that imply the model directly reads it?

5. **Q:** Why compare false negatives separately?
   **Answer:** Important missed attacks can be hidden by aggregate summaries.
   **Follow-up:** How should sample counts be reported?

6. **Q:** What is the complexity issue?
   **Answer:** Exact coalition enumeration is exponential.
   **Follow-up:** What would approximation error mean for stability?

Spaced recall: reproduce the key derivation from memory, identify the strongest counterexample, explain the diagram's trust boundary, and state what evidence would refute the research hypothesis. End by explaining the trade-off in plain language to a non-specialist.

## Source map
- R1: Lundberg and Lee (2017), A Unified Approach to Interpreting Model Predictions; arXiv:1705.07874; https://arxiv.org/abs/1705.07874. Additive feature attribution framework; not causal proof.
- R2: Norman, Rivera and Hughes (2026), Reliability without Validity: A Systematic, Large-Scale Evaluation of LLM-as-a-Judge Models Across Agreement, Consistency, and Bias; arXiv:2606.19544; https://arxiv.org/abs/2606.19544. June 2026 preprint reports consistency and bias can coexist; abstract checked, not independently reproduced.

The same-day morning references are the source basis for this deeper treatment. Lundberg and Lee's framework unifies additive attributions under stated conditions; it does not establish causal effects. Norman et al. (2026 preprint) reports judge consistency and validity can diverge; our independent order-swap audit is a test design, not reproduction of their numerical results. All calculations, diagrams, synthetic cases and proposed evaluations are original teaching constructions; no new empirical claims or unverified recent developments are asserted. See [references/index.md](references/index.md).
No email, audio or narration generated. No local paper PDF claimed.
