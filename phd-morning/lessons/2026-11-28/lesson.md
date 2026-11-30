# Morning PhD lesson — 2026-11-28 (Asia/Kolkata)
## Evaluation metrics, judge reliability and interpretable security models
**Historical backfill created 30 November 2026.** [Generative AI syllabus](../../../advanced-generative-ai/syllabus.md) and [AI for Cybersecurity syllabus](../../../ai-for-cybersecurity/syllabus.md) on main. Unit 6 Session 1 (both subjects).

## Spoken routes and tutoring protocol
10 minutes: explain each central distinction, work the numeric example aloud, answer first two questions. 30 minutes: trace the architecture, derive the metric or mechanism, discuss every question and case. Extended 75–90 minutes: implement the lab while stationary, vary one controlled parameter, review sources and write a falsifiable research design. Tutor: ask one question at a time, wait for reasoning, then offer correction and follow-up.

## Prerequisites and definitions
Review conditional probability, classification metrics, train/validation/test separation, Python lists and basic algebra. In this lesson, an evidence unit is a precisely identifiable observation; a baseline is a simple comparison; a held-out test is not used for tuning. Additional symbols and mechanisms are defined in the sections below.

## Part A — Generative AI
Lexical similarity measures overlap, not truth. Exact match suits constrained extraction after normalization; free-form answers need claim-level verification and a rubric. Define correctness, support, completeness and abstention independently. Human adjudication resolves disagreements; an LLM judge is a measurement instrument with position and style biases, not ground truth. Use randomized answer order, blinded labels and a subset scored by two humans. Benchmark contamination happens when training examples or near duplicates leak into test data. Audit source families and versions before scoring.

## Part B — AI for Cybersecurity
Interpretability asks why the model produced a score, not what caused an intrusion. A linear logistic model gives log odds z=b+Σw_jx_j, with probability sigmoid(z). A contribution w_jx_j is exact relative to a zero baseline for log odds, but may be misleading when features are correlated or zero is unrealistic. SHAP uses coalition marginal effects averaged over feature orderings; its interpretation depends on the value function and background distribution. Compare local attribution stability under valid small changes and global behavior across false alarms and missed attacks.

## Mechanism, derivation and worked example
Cohen's kappa=(p_o-p_e)/(1-p_e); with 10 items, judges agree on 8, both label 6 positive, p_e=.6²+.4²=.52, κ=.28/.48=.5833. For two-feature value function v(∅)=0,v({A})=2,v({B})=1,v({A,B})=5, φ_A=((2-0)+(5-1))/2=3, φ_B=((1-0)+(5-2))/2=2. Sum=5, but this is attribution, not a causal intervention.

## Architecture
```text
Held-out questions → model answers → blinded rubric → human adjudication; IDS feature vector → predictor → attribution → analyst validation.
```

## Practical case and controlled experiment
A fabricated IDS alert ranks source port highly because of capture-day artifacts. A judge prefers verbose but unsupported explanations. Both can look convincing without being valid. Treat this example as a teaching simulation, not an actual measured deployment. Start with the simplest credible baseline; isolate the tested variable, predeclare expected results and retain failed cases. Use public or fabricated inputs, no operational credentials or private records. Keep groups independent across splits and document latency/hardware if timing a model.

## Runnable Python lab (standard library)
```python
po=.8; pe=.6*.6+.4*.4
print(round((po-pe)/(1-pe),3))
v0,va,vb,vab=0,2,1,5
phi_a=((va-v0)+(vab-vb))/2
phi_b=((vb-v0)+(vab-va))/2
print(phi_a,phi_b)
assert phi_a+phi_b==vab-v0
```
Expected result: 0.583; 3.0 2.0. These are analytically predicted outputs; code execution has not been independently verified in this backfill. Change a threshold, group, or input assumption and explain why the output changes. Save code, raw outputs, seed if random, and a one-paragraph limitations note. Do not run code during a walk.

## Misconceptions, trade-offs and failure modes
A high aggregate score does not demonstrate safe behavior across rare subgroups; a convincing explanation does not prove causal reasoning; a benchmark with a weak baseline can exaggerate gains. Separate missing evidence from incorrect inference, and distinguish a controlled simulation from external validity. Report the denominator and the authority boundary. A stricter policy or abstention threshold can improve safety while reducing useful completion; quantify both on the same fixed test cases.

## Oral examination and recall
1. **Q:** Why use kappa instead of agreement alone?\n   **Answer:** It adjusts for expected chance agreement under marginal rates.\n   **Follow-up:** Can kappa become unstable with rare labels?
2. **Q:** Do SHAP values establish causal attack mechanisms?\n   **Answer:** No; they explain a chosen model/value function.\n   **Follow-up:** How does a correlated proxy change the explanation?
3. **Q:** Why evaluate judge position bias?\n   **Answer:** Swapping answer order should not change the quality judgment.\n   **Follow-up:** Design a blinded paired test.

Additional recall: Explain the architecture without notes; reproduce the worked arithmetic; name one confounder and a condition under which the proposed approach fails. Explain how you would separate training from evaluation and how a negative result would change the research claim.

## Doctoral research extension
Does judge agreement with blinded human labels improve after order randomization and evidence-specific rubrics? Separately test attribution stability across valid perturbations and device groups. Pre-register a primary metric, minimum practically important difference, group-level split, matched baseline and ablation. Report sample counts and uncertainty, not only a headline improvement. Document limitations, data rights and human oversight.

## Source map and readings
- R1: Lundberg and Lee (2017), A Unified Approach to Interpreting Model Predictions; arXiv:1705.07874; https://arxiv.org/abs/1705.07874. Additive feature attribution framework; not causal proof.
- R2: Norman, Rivera and Hughes (2026), Reliability without Validity: A Systematic, Large-Scale Evaluation of LLM-as-a-Judge Models Across Agreement, Consistency, and Bias; arXiv:2606.19544; https://arxiv.org/abs/2606.19544. June 2026 preprint reports consistency and bias can coexist; abstract checked, not independently reproduced.
Syllabi establish the session scope. R1/R2 support the named research or risk concepts; mathematical examples, diagrams, code and synthetic cases are original pedagogical constructions, not published empirical results. Canonical landing-page metadata/abstracts checked during backfill; full-paper reading and redistribution rights not established. No claim of new developments after the historical lesson date. See [reference index](references/index.md). No email, audio or narration.
