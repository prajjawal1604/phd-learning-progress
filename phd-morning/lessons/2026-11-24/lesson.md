# Morning PhD lesson — 2026-11-24 (Asia/Kolkata)
## Temporal evidence and trustworthy synthetic evaluations
**Historical backfill created 30 November 2026.** [Generative AI syllabus](../../../advanced-generative-ai/syllabus.md) and [AI for Cybersecurity syllabus](../../../ai-for-cybersecurity/syllabus.md) on main. Unit 5 Session 4 consolidation (both subjects); bridge after 23 Nov, not an additional syllabus session.

## Spoken routes and tutoring protocol
10 minutes: explain each central distinction, work the numeric example aloud, answer first two questions. 30 minutes: trace the architecture, derive the metric or mechanism, discuss every question and case. Extended 75–90 minutes: implement the lab while stationary, vary one controlled parameter, review sources and write a falsifiable research design. Tutor: ask one question at a time, wait for reasoning, then offer correction and follow-up.

## Prerequisites and definitions
Review conditional probability, classification metrics, train/validation/test separation, Python lists and basic algebra. In this lesson, an evidence unit is a precisely identifiable observation; a baseline is a simple comparison; a held-out test is not used for tuning. Additional symbols and mechanisms are defined in the sections below.

## Part A — Generative AI
A video sequence is an ordered signal, not a bag of frames. A sampling interval Δ seconds can omit an event lasting w<Δ; with a uniformly random event phase and instantaneous periodic samples, the detection probability is min(1,w/Δ). This is a coverage bound, not a model accuracy estimate. For w=.2 and Δ=1, 80% of events may be missed even by a perfect sampled-frame classifier. Audio timestamps can complement frames but clocks must be aligned. For a clip whose recorded time is t'=a t+b, a is clock-rate error and b offset. Two shared anchors determine a and b; inconsistent residuals indicate jitter or a nonlinear clock. Preserve raw timestamps and alignment uncertainty. In industrial inspection, a brief warning lamp can precede an audible alarm; independent timestamp error can reverse their inferred order.

## Part B — AI for Cybersecurity
Synthetic incident records permit controlled experiments on rare patterns but they are not independent evidence of real prevalence. If generated templates share distinctive phrases with the test set, a classifier can learn the generator rather than security behavior. Split by generator/template family BEFORE paraphrasing. Preserve a separate externally validated or real authorized holdout; synthetic-only performance cannot establish operational utility. Code review is a prediction problem over findings; the unit of analysis must be a finding or file, not lines of code. Human confirmation and severity should be tracked separately. For a simulated code-review detector with 5 genuine findings, 4 detected, and 6 false alarms, precision=4/10=.4, recall=4/5=.8. A high recall does not mean the tool is deployable.

## Mechanism, derivation and worked example
Let T be true event time, S sampled times, and W event duration. With phase U uniform on [0,Δ), detection occurs when U≤W; integrate density 1/Δ over [0,min(W,Δ)] to get min(W/Δ,1). For timing anchors (0,.12),(100,100.22), a=1.001 and b=.12; a recorded time 50.17 maps back to 50. For findings, F1=2PR/(P+R)=.533.

## Architecture
```text
Video + audio → timestamps + alignment → event evidence → human review; synthetic generator → group split → detector → untouched holdout.
```

## Practical case and controlled experiment
Fabricated turbine warning video and simulated review findings. Compare periodic frames with event-triggered capture; no real incident records or live attack tools. Treat this example as a teaching simulation, not an actual measured deployment. Start with the simplest credible baseline; isolate the tested variable, predeclare expected results and retain failed cases. Use public or fabricated inputs, no operational credentials or private records. Keep groups independent across splits and document latency/hardware if timing a model.

## Runnable Python lab (standard library)
```python
from fractions import Fraction
for w in (Fraction(1,5), Fraction(1,2), Fraction(2)):
    print(float(min(1,w)))
a=(100.22-.12)/100
print(round((50.17-.12)/a,3))
tp,fp,fn=4,6,1
print(round(2*tp/(2*tp+fp+fn),3))
assert abs((50.17-.12)/a-50)<1e-8
```
Expected result: 0.2, 0.5, 1.0; 50.0; 0.533. These are analytically predicted outputs; code execution has not been independently verified in this backfill. Change a threshold, group, or input assumption and explain why the output changes. Save code, raw outputs, seed if random, and a one-paragraph limitations note. Do not run code during a walk.

## Misconceptions, trade-offs and failure modes
A high aggregate score does not demonstrate safe behavior across rare subgroups; a convincing explanation does not prove causal reasoning; a benchmark with a weak baseline can exaggerate gains. Separate missing evidence from incorrect inference, and distinguish a controlled simulation from external validity. Report the denominator and the authority boundary. A stricter policy or abstention threshold can improve safety while reducing useful completion; quantify both on the same fixed test cases.

## Oral examination and recall
1. **Q:** Why can a perfect classifier miss an event?\n   **Answer:** The event was not sampled.\n   **Follow-up:** What if the event is always synchronized with the sampling clock?
2. **Q:** Why split by generator family?\n   **Answer:** To prevent template shortcuts shared across splits.\n   **Follow-up:** How would you test on a new generator?
3. **Q:** Can F1 measure operational cost?\n   **Answer:** No; the cost of each error and review burden differ.\n   **Follow-up:** What happens with ten times lower prevalence?

Additional recall: Explain the architecture without notes; reproduce the worked arithmetic; name one confounder and a condition under which the proposed approach fails. Explain how you would separate training from evaluation and how a negative result would change the research claim.

## Doctoral research extension
Does stratifying video tests by event duration reveal a larger gap between uniform and event-triggered sampling under an equal frame budget? Predeclare duration bins and group splits; refute if the difference vanishes on unseen clips. Pre-register a primary metric, minimum practically important difference, group-level split, matched baseline and ablation. Report sample counts and uncertainty, not only a headline improvement. Document limitations, data rights and human oversight.

## Source map and readings
- R1: Radford et al. (2021), Learning Transferable Visual Models From Natural Language Supervision; arXiv:2103.00020; https://arxiv.org/abs/2103.00020. Image/text representation transfer; not temporal-order or incident-detection validation.
- R2: Autio et al. (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile; DOI:10.6028/NIST.AI.600-1; https://doi.org/10.6028/NIST.AI.600-1. Risk management and evaluation of generated outputs; not a synthetic-data accuracy guarantee.
Syllabi establish the session scope. R1/R2 support the named research or risk concepts; mathematical examples, diagrams, code and synthetic cases are original pedagogical constructions, not published empirical results. Canonical landing-page metadata/abstracts checked during backfill; full-paper reading and redistribution rights not established. No claim of new developments after the historical lesson date. See [reference index](references/index.md). No email, audio or narration.
