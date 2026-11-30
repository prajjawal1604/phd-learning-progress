# Evening PhD deep dive — 2026-11-29 (Asia/Kolkata)
## Calibration diagnostics, prevalence shift and risk-constrained abstention
**Historical backfill created 30 November 2026.** Same-day [morning lesson](../../../phd-morning/lessons/2026-11-29/lesson.md) and [morning references](../../../phd-morning/lessons/2026-11-29/references/index.md) fetched from main before authoring. Morning blob: `443a7f0478adaac76cf547ffd16ba5563a22ab9b`; reference blob: `bc7d0cd1c5d6445188ea5f545d0b59d9c40c2045`. Source syllabi: [Advanced Generative AI](../../../advanced-generative-ai/syllabus.md), [AI for Cybersecurity](../../../ai-for-cybersecurity/syllabus.md). This is a same-topic deeper treatment, not a new syllabus session.

## Spoken navigation and prerequisites
10 minutes: explain the central distinction, derive one formula aloud, answer questions 1–2. 30 minutes: work both derivations, inspect the counterexample, trace the architecture and answer all oral questions. Extended 75–110 minutes: reproduce the lab while stationary, design the proposed experiment, critique the references and record a short research memo. Tutor protocol: ask one question, wait for spoken reasoning, challenge an assumption, then give the worked answer and follow-up. Prerequisites: today's morning lesson, conditional probability, basic calculus/algebra, held-out evaluation and Python. Define all new symbols at first use.

# Part I — Generative AI, deeper mechanisms
## 1. Proper scoring and temperature fitting
For Bernoulli outcome y with true probability q, expected Brier loss E[(p−y)²]=q(1−p)²+(1−q)p²=(p−q)²+q(1−q), minimized at p=q. This property encourages honest probability estimates in expectation. Negative log-likelihood −[y log p+(1−y)log(1−p)] penalizes confident errors strongly. For a logit z and temperature T, p=σ(z/T). Let β=1/T; derivative of average NLL with respect to β is mean z_i(p_i−y_i), and second derivative mean z_i²p_i(1−p_i)≥0. Optimize on calibration data only; evaluate untouched temporal test. A rank-preserving transform can improve probability quality but not discrimination. Do not infer that a language model's self-reported confidence is already calibrated.

## 2. Reliability and selective prediction
ECE=Σ_b (n_b/n)|mean(p)_b−mean(y)_b| for chosen bins. It depends on bin boundaries and sample sizes, so pair with Brier/NLL, reliability plots and uncertainty. If four probabilities [.9,.8,.4,.1] have labels [1,0,1,0], bins [0,.5),[.5,1] have observed frequencies .5,.5 and means .25,.85, ECE=.3. A threshold chosen on the test set to minimize selective risk overfits. With fixed review capacity, choose on validation the threshold meeting a coverage or risk bound and monitor drift.

# Part II — Cybersecurity, deeper mechanisms
## 3. Prevalence shift and odds correction
Assume class-conditional feature distributions remain fixed but prevalence changes from π_0 to π_1. Bayes gives posterior odds O_1(x)=O_0(x)·[π_1/(1−π_1)]/[π_0/(1−π_0)]. If calibrated p_0=.8 at π_0=.1, then odds 4 multiplied by (0.01/.99)/(.1/.9)=.090909 gives .363636, posterior .266667. This correction is invalid under changes in class-conditional telemetry or label semantics. Test its assumptions using representative labeled data. A well-calibrated historical detector can become overconfident when actual attacks are rarer.

## 4. Analyst referral cost
Let action options be automatically classify or refer. With misclassification cost C_e and referral cost C_r, refer if expected automatic error cost exceeds C_r, subject to review capacity. In security, false negatives and false positives have asymmetric costs: predict attack if p C_FN ≥ (1−p) C_FP, equivalently p≥C_FP/(C_FP+C_FN). With C_FN=20,C_FP=2 threshold≈.0909; this is a stylized loss model, not permission for autonomous containment. Real action requires policy, context and human authority. Report workload and missed attacks on all cases including referrals.

## Architecture and trust boundaries
```text
Frozen model -> separate calibration set -> fitted temperature -> temporal test -> reliability/risk-coverage monitoring
Calibrated attack probability -> cost-aware triage -> human referral under fixed capacity
``

## Worked case and experiment design
A fictional monitoring system shifts from a capture dataset with 10% malicious records to a production-like simulated 1% prevalence. Compare uncorrected probabilities with prior-adjusted values, but include a second scenario where class-conditional telemetry changes and the correction fails. Treat this as a constructed pedagogical case, not an observed deployment. Define the unit of analysis, fixed baseline, held-out groups and observable success/failure before changing a parameter. Keep raw outcomes and report numerators and denominators. If the system cannot observe an essential signal, no amount of persuasive explanation can supply evidence. Use only public or fabricated data and simulated tools; no real secrets, production targets, external actions or sensitive traces. Human authority is required for high-impact real decisions.

## Advanced runnable Python lab (standard library)
```python
import math
p=[.9,.8,.4,.1]; y=[1,0,1,0]
print(round(sum((a-b)**2 for a,b in zip(p,y))/4,3))
ece=0
for lo,hi in [(0,.5),(.5,1.01)]:
    pairs=[(a,b) for a,b in zip(p,y) if lo<=a<hi]
    ece+=len(pairs)/len(p)*abs(sum(a for a,b in pairs)/len(pairs)-sum(b for a,b in pairs)/len(pairs))
print(round(ece,3))
o=.8/.2*(.01/.99)/(.1/.9)
print(round(o/(1+o),6),round(2/(2+20),6))
z=[2,-1,1,-2]
beta=1
sig=lambda x:1/(1+math.exp(-x))
print(round(sum(a*(sig(beta*a)-b) for a,b in zip(z,y))/4,4))
``
Expected outputs: 0.255; 0.3; 0.266667 0.090909; derivative approximately -0.2537 (recompute from the code). The code is a compact mechanism demonstration, not a complete model training or production system. Outputs are analytically predicted; runtime execution not independently verified. Extend by varying one parameter at a time, logging assumptions and comparing a matched baseline. Save raw results and limitations. Do not run code while walking.

## Paper critique, counterexamples and research extension
Guo et al. demonstrates calibration issues and temperature scaling in studied settings, not an unconditional guarantee for shifted SOC data or free-form generation. NIST identifies risks but does not validate our chosen thresholds.

Compare confidence-only versus evidence-aware abstention and prior-adjusted versus unadjusted IDS scores on temporal group splits. Fix the review budget, estimate calibration uncertainty and preregister target risk reduction without unacceptable coverage loss. Write the primary hypothesis, falsifying observation, expected deployment constraint and uncertainty method before evaluation. If samples share a document, incident or generator, use that group as the resampling unit. Retain negative results and avoid interpreting a small synthetic suite as universal protection. Separate measured results from design-level proposals.

## Progressive Socratic oral examination
1. **Q:** Why is Brier minimized at q?
   **Answer:** Its expected loss is a squared distance plus irreducible variance.
   **Follow-up:** What happens to overconfident wrong predictions?

2. **Q:** Why is temperature scaling rank preserving?
   **Answer:** Multiplication by positive β and sigmoid are monotonic.
   **Follow-up:** Can it fix poor AUC?

3. **Q:** Why is ECE bin dependent?
   **Answer:** Different partitions change average discrepancies.
   **Follow-up:** What complementary metric would you report?

4. **Q:** When does prior correction hold?
   **Answer:** Only when class-conditional feature distributions stay stable.
   **Follow-up:** What evidence would challenge that assumption?

5. **Q:** Why use separate calibration data?
   **Answer:** Fitting and testing on the same set biases results.
   **Follow-up:** How to handle later time periods?

6. **Q:** How should review capacity be reported?
   **Answer:** Coverage, referred counts, composition and whole-system errors.
   **Follow-up:** Why is zero selective risk at no coverage meaningless?

Spaced recall: reproduce the key derivation from memory, identify the strongest counterexample, explain the diagram's trust boundary, and state what evidence would refute the research hypothesis. End by explaining the trade-off in plain language to a non-specialist.

## Source map
- R1: Guo, Pleiss, Sun and Weinberger (2017), On Calibration of Modern Neural Networks; arXiv:1706.04599; https://arxiv.org/abs/1706.04599. Empirical study of confidence calibration and temperature scaling; not a guarantee under distribution shift.
- R2: Autio et al. (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile; DOI:10.6028/NIST.AI.600-1; https://doi.org/10.6028/NIST.AI.600-1. Confabulation and evaluation risk management, not a calibration algorithm.

The same-day morning references are the source basis for this deeper treatment. Guo et al. demonstrates calibration issues and temperature scaling in studied settings, not an unconditional guarantee for shifted SOC data or free-form generation. NIST identifies risks but does not validate our chosen thresholds. All calculations, diagrams, synthetic cases and proposed evaluations are original teaching constructions; no new empirical claims or unverified recent developments are asserted. See [references/index.md](references/index.md).
No email, audio or narration generated. No local paper PDF claimed.
