# Morning PhD lesson — 2026-11-29 (Asia/Kolkata)
## Hallucination, selective prediction and security calibration
**Historical backfill created 30 November 2026.** [Generative AI syllabus](../../../advanced-generative-ai/syllabus.md) and [AI for Cybersecurity syllabus](../../../ai-for-cybersecurity/syllabus.md) on main. Unit 6 Session 2 (both subjects).

## Spoken routes and tutoring protocol
10 minutes: explain each central distinction, work the numeric example aloud, answer first two questions. 30 minutes: trace the architecture, derive the metric or mechanism, discuss every question and case. Extended 75–90 minutes: implement the lab while stationary, vary one controlled parameter, review sources and write a falsifiable research design. Tutor: ask one question at a time, wait for reasoning, then offer correction and follow-up.

## Prerequisites and definitions
Review conditional probability, classification metrics, train/validation/test separation, Python lists and basic algebra. In this lesson, an evidence unit is a precisely identifiable observation; a baseline is a simple comparison; a held-out test is not used for tuning. Additional symbols and mechanisms are defined in the sections below.

## Part A — Generative AI
Hallucination is not one mechanism. Missing evidence, failed retrieval, misread evidence and unsupported synthesis require different repairs. Selective prediction allows abstention when evidence or score is insufficient. Coverage is the fraction answered; selective risk is the fraction incorrect among answered. Plot both as a threshold changes; a risk of zero at zero coverage says nothing. Confidence must be empirically calibrated to a defined outcome, not inferred from fluent language or a self-reported percentage. Robustness experiments should vary paraphrases, distractors or evidence placement one factor at a time.

## Part B — AI for Cybersecurity
For a probabilistic attack detector, calibration means P(Y=1|P≈p)≈p in the target population. Reliability diagrams bin predictions and compare mean probability to observed attack frequency. Brier score is mean squared probability error. Fit a temperature or other calibration mapping on a separate calibration set, then test on untouched records. If deployment prevalence or telemetry changes, old calibration may fail. An abstention band refers ambiguous cases to analysts; report referred workload, and recall/false positive rate with explicit denominators.

## Mechanism, derivation and worked example
For p=[.9,.8,.4,.1], y=[1,0,1,0], Brier=(.01+.64+.36+.01)/4=.255. For binary logit z, temperature scaling p_T=1/(1+exp(-z/T)), T>0; larger T softens confidence but preserves ordering. For confidence scores [.95,.85,.65,.55] and correctness [1,0,1,0], threshold .8 answers 2/4 and risks 1/2; .9 answers 1/4 and risks 0/1. Low sample size makes the latter weak evidence.

## Architecture
```text
Evidence → answer + score → calibrated threshold → answer/abstain → analyst; historical validation → calibrator → untouched temporal test → reliability monitoring.
```

## Practical case and controlled experiment
A fabricated incident assistant confidently cites a stale runbook. An IDS trained on one capture period receives a new device mix. Test evidence freshness and score reliability separately. Treat this example as a teaching simulation, not an actual measured deployment. Start with the simplest credible baseline; isolate the tested variable, predeclare expected results and retain failed cases. Use public or fabricated inputs, no operational credentials or private records. Keep groups independent across splits and document latency/hardware if timing a model.

## Runnable Python lab (standard library)
```python
p=[.9,.8,.4,.1]; y=[1,0,1,0]
print(round(sum((a-b)**2 for a,b in zip(p,y))/len(y),3))
c=[.95,.85,.65,.55]; ok=[1,0,1,0]
for t in (.8,.9):
    picked=[o for s,o in zip(c,ok) if s>=t]
    print(t,len(picked)/len(ok),1-sum(picked)/len(picked))
```
Expected result: 0.255; 0.8 0.5 0.5; 0.9 0.25 0.0. These are analytically predicted outputs; code execution has not been independently verified in this backfill. Change a threshold, group, or input assumption and explain why the output changes. Save code, raw outputs, seed if random, and a one-paragraph limitations note. Do not run code during a walk.

## Misconceptions, trade-offs and failure modes
A high aggregate score does not demonstrate safe behavior across rare subgroups; a convincing explanation does not prove causal reasoning; a benchmark with a weak baseline can exaggerate gains. Separate missing evidence from incorrect inference, and distinguish a controlled simulation from external validity. Report the denominator and the authority boundary. A stricter policy or abstention threshold can improve safety while reducing useful completion; quantify both on the same fixed test cases.

## Oral examination and recall
1. **Q:** Is a calibrated probability a guarantee per record?\n   **Answer:** No; it is a frequency property over comparable cases.\n   **Follow-up:** What if the population shifts?
2. **Q:** Why report coverage with risk?\n   **Answer:** Refusing difficult cases changes the denominator.\n   **Follow-up:** How would a fixed analyst budget affect threshold choice?
3. **Q:** Does temperature scaling repair wrong ranking?\n   **Answer:** No; positive temperature preserves order.\n   **Follow-up:** What if discrimination is poor?

Additional recall: Explain the architecture without notes; reproduce the worked arithmetic; name one confounder and a condition under which the proposed approach fails. Explain how you would separate training from evaluation and how a negative result would change the research claim.

## Doctoral research extension
Does evidence-aware abstention reduce unsupported claims at fixed coverage on later document versions, compared with confidence-only thresholds? Calibrate on development data and bootstrap by document family. Pre-register a primary metric, minimum practically important difference, group-level split, matched baseline and ablation. Report sample counts and uncertainty, not only a headline improvement. Document limitations, data rights and human oversight.

## Source map and readings
- R1: Guo, Pleiss, Sun and Weinberger (2017), On Calibration of Modern Neural Networks; arXiv:1706.04599; https://arxiv.org/abs/1706.04599. Empirical study of confidence calibration and temperature scaling; not a guarantee under distribution shift.
- R2: Autio et al. (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile; DOI:10.6028/NIST.AI.600-1; https://doi.org/10.6028/NIST.AI.600-1. Confabulation and evaluation risk management, not a calibration algorithm.
Syllabi establish the session scope. R1/R2 support the named research or risk concepts; mathematical examples, diagrams, code and synthetic cases are original pedagogical constructions, not published empirical results. Canonical landing-page metadata/abstracts checked during backfill; full-paper reading and redistribution rights not established. No claim of new developments after the historical lesson date. See [reference index](references/index.md). No email, audio or narration.
