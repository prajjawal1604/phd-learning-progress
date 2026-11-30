# Evening PhD deep dive — 2026-11-24 (Asia/Kolkata)
## Temporal sampling, clock uncertainty and group-safe synthetic security evaluation
**Historical backfill created 30 November 2026.** Same-day [morning lesson](../../../phd-morning/lessons/2026-11-24/lesson.md) and [morning references](../../../phd-morning/lessons/2026-11-24/references/index.md) fetched from main before authoring. Morning blob: `1d3084e521b25cd9628d9d5a4722213c8164027c`; reference blob: `7500fd79495a47ca5526579b9bcfc7f637e15b91`. Source syllabi: [Advanced Generative AI](../../../advanced-generative-ai/syllabus.md), [AI for Cybersecurity](../../../ai-for-cybersecurity/syllabus.md). This is a same-topic deeper treatment, not a new syllabus session.

## Spoken navigation and prerequisites
10 minutes: explain the central distinction, derive one formula aloud, answer questions 1–2. 30 minutes: work both derivations, inspect the counterexample, trace the architecture and answer all oral questions. Extended 75–110 minutes: reproduce the lab while stationary, design the proposed experiment, critique the references and record a short research memo. Tutor protocol: ask one question, wait for spoken reasoning, challenge an assumption, then give the worked answer and follow-up. Prerequisites: today's morning lesson, conditional probability, basic calculus/algebra, held-out evaluation and Python. Define all new symbols at first use.

# Part I — Generative AI, deeper mechanisms
## 1. Derive coverage under random sampling
Morning treated periodic samples with uniformly random phase. For independent Poisson sampling at rate λ, the number N of samples during a warning interval of length w is Poisson(λw). Therefore P(N≥1)=1−exp(−λw). With λ=2/s and w=.2s this is .3297, lower than ideal periodic sampling at the same mean rate (.4). Poisson sampling avoids fixed-phase aliasing but has variable gaps. Neither model holds for an adversarially timed event without assumptions. For two independent sensing streams with detection probabilities p_v,p_a, OR fusion has coverage 1−(1−p_v)(1−p_a). For .4,.7 this gives .82. If both streams fail in the same noisy condition, independence overstates coverage. Use joint observed counts.

## 2. Time alignment and uncertainty
Fit recorded time y_i=a t_i+b+e_i, with anchor times t_i, measured times y_i and residual e_i. Minimizing squared residuals yields a=Σ(t_i−mean(t))(y_i−mean(y))/Σ(t_i−mean(t))² and b=mean(y)−a mean(t). Residuals diagnose jitter, outliers and nonlinear drift. At 100 ppm, clock error accumulates .36 seconds/hour. If two events have corrected times 5.0±.2 and 5.1±.2, intervals overlap; do not infer order. A more capable model cannot recover a temporal relationship absent from observations. For an inspection video, compare a timestamp-preserving frame sequence to pooled embeddings on the same clips.

# Part II — Cybersecurity, deeper mechanisms
## 3. Synthetic security findings and leakage
Suppose a security classifier learns token TEMPLATE_A which appears in every positive synthetic record and never negatives. A random split retains this shortcut. A grouped split holds out whole generator families. The estimand changes: performance on known templates versus unseen generators. Model selection must use separate development families; a final real or independently authored holdout is necessary to make any claim of transfer. Keep precision/recall for confirmed findings and report severity and false-positive review time.

If findings occur with prevalence π, true-positive rate r and false-positive rate f, Bayes gives precision πr/[πr+(1−π)f]. With r=.8,f=.05, π=.1 yields .64; π=.01 yields .1391. Even a stable conditional detector can overwhelm analysts after prevalence shift. Do not treat synthetic class balance as real prevalence. For code review, use deliberately fabricated findings and a hand-checked answer key; never target production software.

## 4. Counterexample and deployment constraint
Two detectors can both have F1=.8 on synthetic data yet one fails entirely on unseen logging formats. Label correctness, generator independence and benign variability matter more than maximizing synthetic samples. Sample at the unit of deployment (clip, repository or incident), not duplicated rows.

## Architecture and trust boundaries
```text
Video + audio -> anchor fit -> aligned evidence intervals -> event decision
Generator families -> grouped split -> train/dev/test -> findings review -> prevalence stress test
``

## Worked case and experiment design
A fabricated warning signal appears only briefly; microphone delay and frame gaps produce ambiguous order. Compare random versus periodic frame capture while holding expected frame budget fixed. Independently compare random-row versus family-grouped findings splits, then evaluate with an external hand-authored holdout. Treat this as a constructed pedagogical case, not an observed deployment. Define the unit of analysis, fixed baseline, held-out groups and observable success/failure before changing a parameter. Keep raw outcomes and report numerators and denominators. If the system cannot observe an essential signal, no amount of persuasive explanation can supply evidence. Use only public or fabricated data and simulated tools; no real secrets, production targets, external actions or sensitive traces. Human authority is required for high-impact real decisions.

## Advanced runnable Python lab (standard library)
```python
import math
w,rate=.2,2
print(round(1-math.exp(-rate*w),4),min(1,rate*w))
print(round(1-(1-.4)*(1-.7),2))
def precision(pi,r=.8,f=.05):
    return pi*r/(pi*r+(1-pi)*f)
print([round(precision(p),4) for p in (.1,.01)])
train={'template-A','template-B'}; test={'template-C'}
assert not train & test
``
Expected outputs: 0.3297 0.4; 0.82; [0.64, 0.1391]. Disjoint group assertion passes. The code is a compact mechanism demonstration, not a complete model training or production system. Outputs are analytically predicted; runtime execution not independently verified. Extend by varying one parameter at a time, logging assumptions and comparing a matched baseline. Save raw results and limitations. Do not run code while walking.

## Paper critique, counterexamples and research extension
Morning R1 (CLIP) establishes a representation-learning approach but not temporal order or clock calibration. R2 (NIST GAI Profile) motivates lifecycle risk documentation but provides no proof that a synthetic benchmark predicts operational precision. The equations here are teaching derivations.

Factorial comparison of temporal sampling policy and modality fusion under fixed budgets; bootstrap by clip, not frame. Separately compare group splits and externally authored security cases. Record unknown event ordering rather than forcing labels; report prevalence sensitivity and review workload. Write the primary hypothesis, falsifying observation, expected deployment constraint and uncertainty method before evaluation. If samples share a document, incident or generator, use that group as the resampling unit. Retain negative results and avoid interpreting a small synthetic suite as universal protection. Separate measured results from design-level proposals.

## Progressive Socratic oral examination
1. **Q:** Why is Poisson coverage lower in the example?
   **Answer:** Variable gaps create missed short intervals even at equal mean rate.
   **Follow-up:** When might random sampling nevertheless help?

2. **Q:** Why are overlapping timestamp intervals important?
   **Answer:** Ordering cannot be confidently resolved.
   **Follow-up:** How does clock drift grow over a long recording?

3. **Q:** What does the grouped split estimate?
   **Answer:** Transfer to unseen families, not merely memorization of templates.
   **Follow-up:** How would you avoid leakage in tuning?

4. **Q:** Why does precision drop at lower prevalence?
   **Answer:** False positives from the larger benign population dominate.
   **Follow-up:** What if false-positive rate drops tenfold?

5. **Q:** Can fusion probabilities be multiplied unconditionally?
   **Answer:** Only under the stated independence assumption.
   **Follow-up:** How could you estimate correlated misses?

6. **Q:** What result refutes the proposed sampling improvement?
   **Answer:** No meaningful gain on held-out clips at matched frame budget.
   **Follow-up:** What is the primary outcome?

Spaced recall: reproduce the key derivation from memory, identify the strongest counterexample, explain the diagram's trust boundary, and state what evidence would refute the research hypothesis. End by explaining the trade-off in plain language to a non-specialist.

## Source map
- R1: Radford et al. (2021), Learning Transferable Visual Models From Natural Language Supervision; arXiv:2103.00020; https://arxiv.org/abs/2103.00020. Image/text representation transfer; not temporal-order or incident-detection validation.
- R2: Autio et al. (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile; DOI:10.6028/NIST.AI.600-1; https://doi.org/10.6028/NIST.AI.600-1. Risk management and evaluation of generated outputs; not a synthetic-data accuracy guarantee.

The same-day morning references are the source basis for this deeper treatment. Morning R1 (CLIP) establishes a representation-learning approach but not temporal order or clock calibration. R2 (NIST GAI Profile) motivates lifecycle risk documentation but provides no proof that a synthetic benchmark predicts operational precision. The equations here are teaching derivations. All calculations, diagrams, synthetic cases and proposed evaluations are original teaching constructions; no new empirical claims or unverified recent developments are asserted. See [references/index.md](references/index.md).
No email, audio or narration generated. No local paper PDF claimed.
