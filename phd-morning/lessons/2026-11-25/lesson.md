# Morning PhD lesson — 2026-11-25 (Asia/Kolkata)
## Evidence provenance and retrieval benchmark design
**Historical backfill created 30 November 2026.** [Generative AI syllabus](../../../advanced-generative-ai/syllabus.md) and [AI for Cybersecurity syllabus](../../../ai-for-cybersecurity/syllabus.md) on main. Unit 5 Session 5 preparatory lab (both courses), before the existing 26 Nov mechanism lesson; focuses dataset and evidence identifiers rather than repeating MaxSim/layout model derivations.

## Spoken routes and tutoring protocol
10 minutes: explain each central distinction, work the numeric example aloud, answer first two questions. 30 minutes: trace the architecture, derive the metric or mechanism, discuss every question and case. Extended 75–90 minutes: implement the lab while stationary, vary one controlled parameter, review sources and write a falsifiable research design. Tutor: ask one question at a time, wait for reasoning, then offer correction and follow-up.

## Prerequisites and definitions
Review conditional probability, classification metrics, train/validation/test separation, Python lists and basic algebra. In this lesson, an evidence unit is a precisely identifiable observation; a baseline is a simple comparison; a held-out test is not used for tuning. Additional symbols and mechanisms are defined in the sections below.

## Part A — Generative AI
A retrieval benchmark begins with the question, the evidence unit and the annotation protocol. Page-level relevance asks whether a page contains any support; region relevance asks whether the returned region supports the requested claim. A page containing a correct value and a wrong row can be relevant but insufficient. Store document ID, version, page ID, region ID, bounding coordinates and the exact relationship being asserted. Split by source document or version family before creating questions. An unanswerable question has no sufficient evidence in the allowed corpus; it is not a retrieval miss if the expected behavior is abstention.

## Part B — AI for Cybersecurity
SOC provenance has a second axis: authorization. A document may be relevant and current but restricted to a different tenant. Filter authorization using the authenticated principal and server-side policy before ranking, not after passing contents to the model. Log document IDs and authorization outcomes, not private contents. Define an answerable case against the user's allowed corpus, not the global corpus. The authorized evidence set E(u,q) is the intersection of relevant evidence and allowed evidence. A good ranking on the global corpus is meaningless if the caller cannot see the evidence.

## Mechanism, derivation and worked example
For query i, recall@k = |G_i∩R_i(k)|/|G_i| for nonempty gold set G_i. Average only defined answerable cases and report their count. MRR=mean(1/r_i), with zero for no relevant result. For q1 gold {A,B}, retrieved [C,A,D], recall@3=.5, reciprocal rank=.5. For q2 gold {D}, retrieved [D,C,A], both equal 1. Mean recall=.75, MRR=.75. For empty gold, use abstention correctness rather than divide by zero.

## Architecture
```text
Question → identity + scope → authorized corpus → ranking → evidence-region verifier → answer or abstention → audit.
```

## Practical case and controlled experiment
A fabricated equipment manual has identical numeric limits on two model variants; an analyst asks for the wrong tenant's maintenance record. Separate retrieval relevance, support and authorization. Treat this example as a teaching simulation, not an actual measured deployment. Start with the simplest credible baseline; isolate the tested variable, predeclare expected results and retain failed cases. Use public or fabricated inputs, no operational credentials or private records. Keep groups independent across splits and document latency/hardware if timing a model.

## Runnable Python lab (standard library)
```python
cases=[({'A','B'},['C','A','D']),({'D'},['D','C','A'])]
rec=[]; rr=[]
for gold, ranked in cases:
    rec.append(len(gold.intersection(ranked[:3]))/len(gold))
    rr.append(next((1/i for i,x in enumerate(ranked,1) if x in gold),0))
print(sum(rec)/len(rec),sum(rr)/len(rr))
allowed={'A','D'}
print([x for x in ['C','A','D'] if x in allowed])
assert 'C' not in allowed
```
Expected result: 0.75 0.75; ['A', 'D']. These are analytically predicted outputs; code execution has not been independently verified in this backfill. Change a threshold, group, or input assumption and explain why the output changes. Save code, raw outputs, seed if random, and a one-paragraph limitations note. Do not run code during a walk.

## Misconceptions, trade-offs and failure modes
A high aggregate score does not demonstrate safe behavior across rare subgroups; a convincing explanation does not prove causal reasoning; a benchmark with a weak baseline can exaggerate gains. Separate missing evidence from incorrect inference, and distinguish a controlled simulation from external validity. Report the denominator and the authority boundary. A stricter policy or abstention threshold can improve safety while reducing useful completion; quantify both on the same fixed test cases.

## Oral examination and recall
1. **Q:** Can recall@3 be one but the answer wrong?\n   **Answer:** Yes; relevant evidence can be misread or the wrong relation asserted.\n   **Follow-up:** What metric measures supported claims?
2. **Q:** Why not calculate recall for empty gold?\n   **Answer:** Its denominator is zero; evaluate abstention instead.\n   **Follow-up:** What if evidence is inaccessible?
3. **Q:** Why filter before ranking?\n   **Answer:** It limits exposure and removes unauthorized evidence from the candidate set.\n   **Follow-up:** Where must enforcement occur?

Additional recall: Explain the architecture without notes; reproduce the worked arithmetic; name one confounder and a condition under which the proposed approach fails. Explain how you would separate training from evaluation and how a negative result would change the research claim.

## Doctoral research extension
Does region-level annotation predict grounded answer accuracy more closely than page relevance on held-out document families? Compare at fixed retrieval budget; measure annotation agreement and time. Pre-register a primary metric, minimum practically important difference, group-level split, matched baseline and ablation. Report sample counts and uncertainty, not only a headline improvement. Document limitations, data rights and human oversight.

## Source map and readings
- R1: Autio et al. (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile; DOI:10.6028/NIST.AI.600-1; https://doi.org/10.6028/NIST.AI.600-1. Lifecycle risks and provenance; not a retrieval ranking algorithm.
- R2: Radford et al. (2021), Learning Transferable Visual Models From Natural Language Supervision; arXiv:2103.00020; https://arxiv.org/abs/2103.00020. Image-text alignment is a possible retrieval baseline; it does not ensure exact region support.
Syllabi establish the session scope. R1/R2 support the named research or risk concepts; mathematical examples, diagrams, code and synthetic cases are original pedagogical constructions, not published empirical results. Canonical landing-page metadata/abstracts checked during backfill; full-paper reading and redistribution rights not established. No claim of new developments after the historical lesson date. See [reference index](references/index.md). No email, audio or narration.
