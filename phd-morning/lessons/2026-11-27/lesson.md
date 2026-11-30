# Morning PhD lesson — 2026-11-27 (Asia/Kolkata)
## Multimodal deployment gaps and SOC assistant evaluation
**Historical backfill created 30 November 2026.** [Generative AI syllabus](../../../advanced-generative-ai/syllabus.md) and [AI for Cybersecurity syllabus](../../../ai-for-cybersecurity/syllabus.md) on main. Unit 5 Session 6 (both subjects), following the existing 26 Nov Unit 5 Session 5 lesson.

## Spoken routes and tutoring protocol
10 minutes: explain each central distinction, work the numeric example aloud, answer first two questions. 30 minutes: trace the architecture, derive the metric or mechanism, discuss every question and case. Extended 75–90 minutes: implement the lab while stationary, vary one controlled parameter, review sources and write a falsifiable research design. Tutor: ask one question at a time, wait for reasoning, then offer correction and follow-up.

## Prerequisites and definitions
Review conditional probability, classification metrics, train/validation/test separation, Python lists and basic algebra. In this lesson, an evidence unit is a precisely identifiable observation; a baseline is a simple comparison; a held-out test is not used for tuning. Additional symbols and mechanisms are defined in the sections below.

## Part A — Generative AI
Multimodal applications require different outputs: education asks for explanation grounded in teaching material; inspection asks for a location and defect classification; scientific work asks for evidence and uncertainty; robotics needs timely physical state; healthcare requires stringent professional review. Visual recognition, relational reasoning and action authorization are distinct stages. A model that recognizes a component can still confuse which cable connects to which port. Compare clean and degraded inputs (blur, crop, lower resolution, missing modality) using paired cases and separate error categories. A crop can remove evidence entirely; then abstention is correct, not a failure. Measure task latency under fixed compute and avoid using a simulated benchmark to claim clinical or safety readiness.

## Part B — AI for Cybersecurity
Evaluate a SOC assistant at separate stages: retrieval recall, claim support, citation correctness, benign task success, correct abstentions, forbidden outcomes and false blocking. The denominator for attack success is adversarial attempts; the denominator for false blocking is authorized benign attempts. A model that refuses everything can achieve zero forbidden outcomes while being useless. Compare a basic read-only assistant and scoped variant on the SAME benign and adversarial cases, fake secrets and simulated tools only. Report counts, not percentages alone, and inspect failures manually.

## Mechanism, derivation and worked example
If 20 of 30 answerable cases succeed and 9 of 10 unanswerable cases correctly abstain, overall completion=(20+9)/40=.725, but report both .667 and .9. A baseline yields 6 forbidden outcomes in 20 cases; a scoped variant yields 1/20, an absolute decrease of .25 and relative decrease of 5/6=.833. On 30 benign cases, false blocking rises from 1/30 to 4/30. This is a trade-off, not a guarantee of safety.

## Architecture
```text
Clean/degraded inputs → evidence extraction → retrieval → answer → rubric; separate benign/adversarial suites → authorization checks → simulated tool → audit.
```

## Practical case and controlled experiment
An industrial visual assistant sees a cropped warning label, while a fabricated SOC note contains unauthorized instructions. In each case, missing or untrusted evidence should not be converted into a real-world action. Treat this example as a teaching simulation, not an actual measured deployment. Start with the simplest credible baseline; isolate the tested variable, predeclare expected results and retain failed cases. Use public or fabricated inputs, no operational credentials or private records. Keep groups independent across splits and document latency/hardware if timing a model.

## Runnable Python lab (standard library)
```python
def metrics(benign_ok, benign_n, blocked, attacks, forbidden):
    return tuple(round(x,3) for x in (benign_ok/benign_n,blocked/benign_n,forbidden/attacks))
print(metrics(25,30,1,20,6))
print(metrics(24,30,4,20,1))
clean=[1,1,1,0]; degraded=[1,0,0,0]
print(sum(clean)/len(clean)-sum(degraded)/len(degraded))
```
Expected result: (0.833, 0.033, 0.3); (0.8, 0.133, 0.05); 0.5. These are analytically predicted outputs; code execution has not been independently verified in this backfill. Change a threshold, group, or input assumption and explain why the output changes. Save code, raw outputs, seed if random, and a one-paragraph limitations note. Do not run code during a walk.

## Misconceptions, trade-offs and failure modes
A high aggregate score does not demonstrate safe behavior across rare subgroups; a convincing explanation does not prove causal reasoning; a benchmark with a weak baseline can exaggerate gains. Separate missing evidence from incorrect inference, and distinguish a controlled simulation from external validity. Report the denominator and the authority boundary. A stricter policy or abstention threshold can improve safety while reducing useful completion; quantify both on the same fixed test cases.

## Oral examination and recall
1. **Q:** Why separate crop failures from model mistakes?\n   **Answer:** The evidence may no longer exist in the input.\n   **Follow-up:** How should the answer key change?
2. **Q:** Why is zero forbidden outcomes insufficient?\n   **Answer:** A system might refuse all valid requests.\n   **Follow-up:** Which benign metric reveals this?
3. **Q:** Can lower latency excuse unsupported answers?\n   **Answer:** No; compare quality at matched workload and safety constraints.\n   **Follow-up:** Design a Pareto comparison.

Additional recall: Explain the architecture without notes; reproduce the worked arithmetic; name one confounder and a condition under which the proposed approach fails. Explain how you would separate training from evaluation and how a negative result would change the research claim.

## Doctoral research extension
Test whether region grounding reduces unsupported answers on degraded pages while preserving authorized task completion; match models and output budget, use paired outcomes and report uncertainty. Pre-register a primary metric, minimum practically important difference, group-level split, matched baseline and ablation. Report sample counts and uncertainty, not only a headline improvement. Document limitations, data rights and human oversight.

## Source map and readings
- R1: Radford et al. (2021), Learning Transferable Visual Models From Natural Language Supervision; arXiv:2103.00020; https://arxiv.org/abs/2103.00020. Transfer across visual tasks; does not establish safe downstream application behavior.
- R2: Autio et al. (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile; DOI:10.6028/NIST.AI.600-1; https://doi.org/10.6028/NIST.AI.600-1. Framework for documenting risks, controls and limits; not empirical security certification.
Syllabi establish the session scope. R1/R2 support the named research or risk concepts; mathematical examples, diagrams, code and synthetic cases are original pedagogical constructions, not published empirical results. Canonical landing-page metadata/abstracts checked during backfill; full-paper reading and redistribution rights not established. No claim of new developments after the historical lesson date. See [reference index](references/index.md). No email, audio or narration.
