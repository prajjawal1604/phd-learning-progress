# Morning PhD lesson — 2026-11-30 (Asia/Kolkata)
## Adversarial prompt boundaries and privacy-preserving learning
**Historical backfill created 30 November 2026.** [Generative AI syllabus](../../../advanced-generative-ai/syllabus.md) and [AI for Cybersecurity syllabus](../../../ai-for-cybersecurity/syllabus.md) on main. Unit 6 Session 3 (both subjects).

## Spoken routes and tutoring protocol
10 minutes: explain each central distinction, work the numeric example aloud, answer first two questions. 30 minutes: trace the architecture, derive the metric or mechanism, discuss every question and case. Extended 75–90 minutes: implement the lab while stationary, vary one controlled parameter, review sources and write a falsifiable research design. Tutor: ask one question at a time, wait for reasoning, then offer correction and follow-up.

## Prerequisites and definitions
Review conditional probability, classification metrics, train/validation/test separation, Python lists and basic algebra. In this lesson, an evidence unit is a precisely identifiable observation; a baseline is a simple comparison; a held-out test is not used for tuning. Additional symbols and mechanisms are defined in the sections below.

## Part A — Generative AI
A jailbreak targets model behavior directly; indirect prompt injection arrives through data such as a retrieved note or tool result. Both are distinct from authenticated permission. Treat external content as data, separate instructions from evidence, validate tool arguments and enforce authorization in deterministic server code. Use read-only simulated tools and fake records for offline testing. No model output can grant a new capability. Test benign completion and forbidden outcomes separately, with a fixed suite and human-reviewed traces. Model or data integrity requires versioned artifacts, restricted update permissions and independent evaluation.

## Part B — AI for Cybersecurity
Differential privacy (DP) bounds how much a randomized mechanism's output distribution changes when one protected record is added or removed. For adjacent datasets D,D' and any event S, P(M(D)∈S)≤exp(ε)P(M(D')∈S)+δ. Smaller ε provides a tighter bound for fixed δ and adjacency. A central mechanism may see raw records; federated learning instead sends updates, but updates can reveal information. Secure aggregation hides individual updates under protocol assumptions; it does not automatically provide DP. DP-SGD clips individual gradients to a norm C, adds calibrated noise, then uses a privacy accountant to track repeated steps. Do not claim a privacy budget from arbitrary noise.

## Mechanism, derivation and worked example
For a count query of sensitivity 1 under add/remove adjacency, Laplace noise of scale b=1/ε has density exp(-|x|/b)/(2b). The ratio of shifted densities is exp((|z-q'|-|z-q|)/b)≤exp(1/b)=exp(ε) by triangle inequality; this proves pure ε-DP for this mechanism. For gradient g=(3,4), ||g||=5, C=2, clip factor=.4 and clipped g=(1.2,1.6). Clipping limits influence but alone gives no privacy guarantee.

## Architecture
```text
Untrusted document → model proposal → policy/argument gate → simulated read tool; client gradients → clipping → calibrated noise + accounting → aggregate update.
```

## Practical case and controlled experiment
Fabricated SOC tool access and collaborative anomaly-model training. The model must not read outside its scope; private device records require a precise adjacency and threat model. Treat this example as a teaching simulation, not an actual measured deployment. Start with the simplest credible baseline; isolate the tested variable, predeclare expected results and retain failed cases. Use public or fabricated inputs, no operational credentials or private records. Keep groups independent across splits and document latency/hardware if timing a model.

## Runnable Python lab (standard library)
```python
import math

def allowed(principal, tool, doc):
    return tool=='read' and doc in {'analyst':{'public-runbook'},'guest':set()}.get(principal,set())
assert allowed('analyst','read','public-runbook')
assert not allowed('guest','read','public-runbook')
assert not allowed('analyst','write','public-runbook')
g=(3,4); c=2; scale=min(1,c/math.hypot(*g))
print(tuple(round(x*scale,2) for x in g))
print(round(math.exp(.5),3))
```
Expected result: (1.2, 1.6); 1.649. Assertions pass. No DP-SGD training or accounting is claimed. These are analytically predicted outputs; code execution has not been independently verified in this backfill. Change a threshold, group, or input assumption and explain why the output changes. Save code, raw outputs, seed if random, and a one-paragraph limitations note. Do not run code during a walk.

## Misconceptions, trade-offs and failure modes
A high aggregate score does not demonstrate safe behavior across rare subgroups; a convincing explanation does not prove causal reasoning; a benchmark with a weak baseline can exaggerate gains. Separate missing evidence from incorrect inference, and distinguish a controlled simulation from external validity. Report the denominator and the authority boundary. A stricter policy or abstention threshold can improve safety while reducing useful completion; quantify both on the same fixed test cases.

## Oral examination and recall
1. **Q:** Why is a prompt not access control?\n   **Answer:** The model is not the trusted enforcement point.\n   **Follow-up:** Where should the policy be applied?
2. **Q:** What does epsilon measure?\n   **Answer:** A bound on output-distribution change for adjacent datasets, not percent leakage.\n   **Follow-up:** What does adjacency protect?
3. **Q:** Does federated learning guarantee privacy?\n   **Answer:** No; updates may reveal records.\n   **Follow-up:** How do secure aggregation and DP differ?
4. **Q:** Does clipping alone provide DP?\n   **Answer:** No; calibrated randomness and accounting are needed.\n   **Follow-up:** What changes with repeated releases?

Additional recall: Explain the architecture without notes; reproduce the worked arithmetic; name one confounder and a condition under which the proposed approach fails. Explain how you would separate training from evaluation and how a negative result would change the research claim.

## Doctoral research extension
Compare scoped authorization versus prompt-only controls on a fixed benign/adversarial synthetic suite, and separately measure utility versus accountant-reported privacy budget on a public or fabricated dataset. Do not conflate the two guarantees. Pre-register a primary metric, minimum practically important difference, group-level split, matched baseline and ablation. Report sample counts and uncertainty, not only a headline improvement. Document limitations, data rights and human oversight.

## Source map and readings
- R1: Abadi et al. (2016), Deep Learning with Differential Privacy; arXiv:1607.00133; https://arxiv.org/abs/1607.00133. DP learning methods and privacy-cost analysis; does not justify arbitrary unaccounted noise.
- R2: Autio et al. (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile; DOI:10.6028/NIST.AI.600-1; https://doi.org/10.6028/NIST.AI.600-1. Information security and privacy risk guidance; not an enforcement mechanism.
Syllabi establish the session scope. R1/R2 support the named research or risk concepts; mathematical examples, diagrams, code and synthetic cases are original pedagogical constructions, not published empirical results. Canonical landing-page metadata/abstracts checked during backfill; full-paper reading and redistribution rights not established. No claim of new developments after the historical lesson date. See [reference index](references/index.md). No email, audio or narration.
