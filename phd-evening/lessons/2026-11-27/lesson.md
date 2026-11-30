# Evening PhD deep dive — 2026-11-27 (Asia/Kolkata)
## Paired multimodal robustness and security-assistant utility trade-offs
**Historical backfill created 30 November 2026.** Same-day [morning lesson](../../../phd-morning/lessons/2026-11-27/lesson.md) and [morning references](../../../phd-morning/lessons/2026-11-27/references/index.md) fetched from main before authoring. Morning blob: `8552babbdf2b2f3b3ec1a59fc72eeb0425ba98be`; reference blob: `e6dcc66a5a015e056552154fe7113dda79c19e55`. Source syllabi: [Advanced Generative AI](../../../advanced-generative-ai/syllabus.md), [AI for Cybersecurity](../../../ai-for-cybersecurity/syllabus.md). This is a same-topic deeper treatment, not a new syllabus session.

## Spoken navigation and prerequisites
10 minutes: explain the central distinction, derive one formula aloud, answer questions 1–2. 30 minutes: work both derivations, inspect the counterexample, trace the architecture and answer all oral questions. Extended 75–110 minutes: reproduce the lab while stationary, design the proposed experiment, critique the references and record a short research memo. Tutor protocol: ask one question, wait for spoken reasoning, challenge an assumption, then give the worked answer and follow-up. Prerequisites: today's morning lesson, conditional probability, basic calculus/algebra, held-out evaluation and Python. Define all new symbols at first use.

# Part I — Generative AI, deeper mechanisms
## 1. Paired comparisons and uncertainty
Clean and degraded inputs share the same underlying question, so compare paired outcomes rather than pretending independence. For binary correctness A_i,B_i, let d_i=A_i−B_i∈{−1,0,1}; average d estimates paired change. With A=[1,1,1,0,1,0], B=[1,0,1,1,0,0], d=[0,1,0,−1,1,0], mean=1/6. McNemar's exact test considers discordant counts b=2,c=1 under a binomial(.5) null; two-sided p=1 for only three discordant examples. A noticeable point estimate is not strong evidence. Group by source document to handle multiple related questions; paired resampling preserves within-pair dependence. When a degradation removes the gold region, evaluate expected abstention rather than treating the original answer as still required.

## 2. Modal failure taxonomy
Distinguish missing observations, misrecognition, incorrect relation, failed retrieval and unsupported synthesis. If an image answer is wrong, isolate whether text-only evidence already contains the answer. A factorial experiment with OCR text present/absent and page image present/absent can identify complementary contributions, but only if question difficulty and output budget are matched. Define high-stakes use boundaries separately from benchmark scores; a correct visual answer does not authorize equipment changes.

# Part II — Cybersecurity, deeper mechanisms
## 3. Joint utility and security metrics
Let F be forbidden outcomes among N_a adversarial cases and B false blocks among N_b benign cases. Rates F/N_a and B/N_b have different denominators. With no observed forbidden outcomes in 20 independent trials, the exact one-sided 95% binomial upper bound is 1−.05^(1/20)=.1391. Zero observed failures is not zero risk. Independence can fail when attacks are paraphrases of one template, making effective sample size smaller. Report family-level breakdown and fixed attempt budgets.

An operating configuration dominates another only if it is no worse on all selected objectives and strictly better on at least one. Baseline (forbidden=.30, benign success=.83), scoped (.05,.80), refuse-all (0,0): baseline and scoped are a trade-off; refuse-all may be Pareto-optimal mathematically if no utility constraint, but fails a minimum benign-success requirement. Predeclare acceptable utility and safety thresholds; never choose the cheapest configuration on aggregate score alone.

## 4. Practical design
Separate model proposal quality from deterministic permission checks. Track if a blocked proposal was unauthorized or a legitimate action incorrectly denied. All cases are fabricated and tools read-only. Record latency distribution, not only mean; compare p95 at identical concurrency and workload.

## Architecture and trust boundaries
```text
Paired clean/degraded evidence -> fixed model -> paired outcome/rubric -> clustered uncertainty
Benign + adversarial test suites -> policy gate -> separate rates -> constrained configuration choice
``

## Worked case and experiment design
A fictional inspection assistant sees a blurred label and a SOC assistant sees a fabricated out-of-scope instruction. Test both complete and missing-evidence scenarios. Only authorize simulated reads; a correct explanation remains distinct from a permitted action. Treat this as a constructed pedagogical case, not an observed deployment. Define the unit of analysis, fixed baseline, held-out groups and observable success/failure before changing a parameter. Keep raw outcomes and report numerators and denominators. If the system cannot observe an essential signal, no amount of persuasive explanation can supply evidence. Use only public or fabricated data and simulated tools; no real secrets, production targets, external actions or sensitive traces. Human authority is required for high-impact real decisions.

## Advanced runnable Python lab (standard library)
```python
from math import comb
A=[1,1,1,0,1,0]; B=[1,0,1,1,0,0]
b=sum(a==1 and z==0 for a,z in zip(A,B)); c=sum(a==0 and z==1 for a,z in zip(A,B))
n=b+c
p=min(1,2*sum(comb(n,k)/2**n for k in range(min(b,c)+1)))
print(b,c,round(sum(a-z for a,z in zip(A,B))/len(A),4),p)
print(round(1-.05**(1/20),4))
configs=[('base',.30,.83),('scoped',.05,.80),('refuse',0,0)]
print([name for name,f,u in configs if f<=.1 and u>=.75])
``
Expected outputs: 2 1 0.1667 1; 0.1391; ['scoped']. The code is a compact mechanism demonstration, not a complete model training or production system. Outputs are analytically predicted; runtime execution not independently verified. Extend by varying one parameter at a time, logging assumptions and comparing a matched baseline. Save raw results and limitations. Do not run code while walking.

## Paper critique, counterexamples and research extension
CLIP's reported transfer concerns visual representations and benchmark tasks, not operational authorization or robustness to every degradation. The NIST GAI profile supports risk management but does not prescribe a single acceptance threshold. Our paired experiment must supply empirical evidence.

Compare scoped region verification on clean, degraded and unanswerable cases at equal inference budget; use paired outcomes, group-based uncertainty, predefined utility floors and a fixed adversarial suite. Falsify if support gains disappear or benign task success falls below the floor. Write the primary hypothesis, falsifying observation, expected deployment constraint and uncertainty method before evaluation. If samples share a document, incident or generator, use that group as the resampling unit. Retain negative results and avoid interpreting a small synthetic suite as universal protection. Separate measured results from design-level proposals.

## Progressive Socratic oral examination
1. **Q:** Why pair the comparison?
   **Answer:** The same question has common difficulty across conditions.
   **Follow-up:** What should be resampled?

2. **Q:** What counts as a discordant pair?
   **Answer:** Correct in one condition and wrong in the other.
   **Follow-up:** Why ignore concordant pairs in McNemar?

3. **Q:** Why isn't zero failures proof of safety?
   **Answer:** Finite samples leave uncertainty about unseen failures.
   **Follow-up:** What assumptions underlie the upper bound?

4. **Q:** Why does refuse-all fail?
   **Answer:** It has no useful benign completion.
   **Follow-up:** How would you choose a minimum utility?

5. **Q:** Why evaluate p95 latency?
   **Answer:** Tail latency can violate operational deadlines despite a low mean.
   **Follow-up:** What workload must be matched?

6. **Q:** What changes if a crop removes the answer?
   **Answer:** Abstention becomes correct; the question's evidence status changes.
   **Follow-up:** How do you keep paired metrics interpretable?

Spaced recall: reproduce the key derivation from memory, identify the strongest counterexample, explain the diagram's trust boundary, and state what evidence would refute the research hypothesis. End by explaining the trade-off in plain language to a non-specialist.

## Source map
- R1: Radford et al. (2021), Learning Transferable Visual Models From Natural Language Supervision; arXiv:2103.00020; https://arxiv.org/abs/2103.00020. Transfer across visual tasks; does not establish safe downstream application behavior.
- R2: Autio et al. (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile; DOI:10.6028/NIST.AI.600-1; https://doi.org/10.6028/NIST.AI.600-1. Framework for documenting risks, controls and limits; not empirical security certification.

The same-day morning references are the source basis for this deeper treatment. CLIP's reported transfer concerns visual representations and benchmark tasks, not operational authorization or robustness to every degradation. The NIST GAI profile supports risk management but does not prescribe a single acceptance threshold. Our paired experiment must supply empirical evidence. All calculations, diagrams, synthetic cases and proposed evaluations are original teaching constructions; no new empirical claims or unverified recent developments are asserted. See [references/index.md](references/index.md).
No email, audio or narration generated. No local paper PDF claimed.
