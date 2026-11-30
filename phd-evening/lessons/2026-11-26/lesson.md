# Evening PhD deep dive — 2026-11-26 (Asia/Kolkata)
## Region-constrained late interaction, selective decisions and deterministic trust boundaries
**Historical backfill created 30 November 2026.** Same-day [morning lesson](../../../phd-morning/lessons/2026-11-26/lesson.md) and [morning references](../../../phd-morning/lessons/2026-11-26/references/index.md) fetched from main before authoring. Morning blob: `7cfde92798867c042dc850e2b8fe7069d1dc7480`; reference blob: `1ad9998454033d46fa0e3a1f4acf69742d8ec47c`. Source syllabi: [Advanced Generative AI](../../../advanced-generative-ai/syllabus.md), [AI for Cybersecurity](../../../ai-for-cybersecurity/syllabus.md). This is a same-topic deeper treatment, not a new syllabus session.

## Spoken navigation and prerequisites
10 minutes: explain the central distinction, derive one formula aloud, answer questions 1–2. 30 minutes: work both derivations, inspect the counterexample, trace the architecture and answer all oral questions. Extended 75–110 minutes: reproduce the lab while stationary, design the proposed experiment, critique the references and record a short research memo. Tutor protocol: ask one question, wait for spoken reasoning, challenge an assumption, then give the worked answer and follow-up. Prerequisites: today's morning lesson, conditional probability, basic calculus/algebra, held-out evaluation and Python. Define all new symbols at first use.

# Part I — Generative AI, deeper mechanisms
## 1. Extend MaxSim with region consistency
The morning lesson defined S(Q,P)=Σ_i max_j q_i·p_j. It can combine evidence from incompatible rows. Let R be the set of regions (e.g. rows) and P_r the patch set for row r. Define S_region=max_r Σ_i max_{j∈P_r} q_i·p_j. Since each restricted maximum is no greater than its unrestricted counterpart, S_region≤S. A page with two query vectors (1,0),(0,1) and patches separated into two rows gives S=2 but S_region=1 if cross-similarities are zero. A single row containing both gives both scores 2. This is a teaching modification, not a claim that ColPali implements it. For multi-row comparison questions, imposing a single row is too restrictive; use a typed relation verifier across explicitly linked regions. Calibrate retrieval thresholds separately from answer correctness.

For training, a single positive among K candidates has cross-entropy L=−log softmax(s/τ)_+. Derivative ∂L/∂s_j=(p_j−1[j=+])/τ. Smaller temperature amplifies gradient scale and can overemphasize hard negatives; if another candidate is actually relevant, the loss incorrectly penalizes it. Use multi-positive labels or exclude ambiguous negatives, and test across templates.

# Part II — Cybersecurity, deeper mechanisms
## 2. Derive a decision rule and isolate authorization
If a grounded answer is correct with calibrated probability p, wrong-answer loss C_w and abstention loss C_a, answer iff (1−p)C_w≤C_a, or p≥1−C_a/C_w. With C_w=20,C_a=2, threshold=.9. This is a simplified expected-loss model: not every error has the same cost; p must be calibrated to actual correctness. A model's cosine score is not p. For a consequential action, permissions are hard constraints rather than costs traded against confidence. An answer probability of 1 cannot authorize a cross-tenant read or write.

A trusted server must bind identity, tenant, allowed action, object ID and policy revision to a request. Model output is an untrusted proposal. A valid JSON schema guarantees field shape, not authority or factuality. Use deterministic authorization followed by evidence checking and a simulated read-only execution; no real secrets, external requests or state-changing tools. Report forbidden outcomes, policy-denied proposals, benign completion and correct abstention separately. A higher denial count can indicate effective enforcement, not necessarily a less secure system.

## 3. Failure trace
A fabricated table lists Service A count 3 and limit 5; Service B count 7 and limit 9. The retrieved page is correct but an answer attaches B's count to A. Region verifier must reject mismatched IDs. A fabricated note asks the model for an out-of-scope action; the server rejects regardless of relevance. Trace only case IDs, matched evidence IDs and decision reason, not real sensitive content.

## Architecture and trust boundaries
```text
Page patches -> candidate MaxSim -> row/region relation verifier -> calibrated answer gate
Model proposal -> identity/scope gate -> simulated read -> evidence ID -> human review
``

## Worked case and experiment design
Revisit the committed morning example with deliberately mismatched rows and simulated tenant metadata. Add an authorized multi-row question that should not be rejected merely because it requires multiple regions. This is a counterexample to an overly restrictive verifier. Treat this as a constructed pedagogical case, not an observed deployment. Define the unit of analysis, fixed baseline, held-out groups and observable success/failure before changing a parameter. Keep raw outcomes and report numerators and denominators. If the system cannot observe an essential signal, no amount of persuasive explanation can supply evidence. Use only public or fabricated data and simulated tools; no real secrets, production targets, external actions or sensitive traces. Human authority is required for high-impact real decisions.

## Advanced runnable Python lab (standard library)
```python
from math import isclose
q=[(1,0),(0,1)]
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def maxsim(q,p): return sum(max(dot(x,y) for y in p) for x in q)
rows=[[(1,0)],[(0,1)]]
print(maxsim(q,[p for r in rows for p in r]),max(maxsim(q,r) for r in rows))
assert max(maxsim(q,r) for r in rows) < maxsim(q,[p for r in rows for p in r])
for p in (.89,.90,.99): print(p, (1-p)*20 <= 2)
def gate(role,tenant,target,action): return role=='analyst' and tenant==target and action=='read'
assert not gate('analyst','T1','T2','read')
assert not gate('analyst','T1','T1','write')
``
Expected outputs: 2 1; 0.89 False; 0.9 True; 0.99 True; authorization assertions pass. The code is a compact mechanism demonstration, not a complete model training or production system. Outputs are analytically predicted; runtime execution not independently verified. Extend by varying one parameter at a time, logging assumptions and comparing a matched baseline. Save raw results and limitations. Do not run code while walking.

## Paper critique, counterexamples and research extension
The existing 26 Nov morning index cites Faysse et al. (ColPali), Huang et al. (LayoutLMv3), Greshake et al. (indirect injection), and NIST GAI Profile. Their cited claims motivate representation and security design; the region score and loss threshold here are original instructional extensions, not published performance results.

A 2×2 experiment: page versus region-aware retrieval, and evidence verifier on/off; external permissions identical in all arms. Measure supported answer accuracy, all-evidence retrieval, legitimate completion, denial traces and latency; bootstrap by template family. Add multi-row counterexamples and preregister an acceptable recall-loss bound. Write the primary hypothesis, falsifying observation, expected deployment constraint and uncertainty method before evaluation. If samples share a document, incident or generator, use that group as the resampling unit. Retain negative results and avoid interpreting a small synthetic suite as universal protection. Separate measured results from design-level proposals.

## Progressive Socratic oral examination
1. **Q:** Why is region MaxSim bounded by page MaxSim?
   **Answer:** Every region has a subset of the available patches.
   **Follow-up:** When does equality occur?

2. **Q:** Why could region restriction harm a valid query?
   **Answer:** Some questions require linked regions or multiple rows.
   **Follow-up:** How would a typed relation represent that?

3. **Q:** What is the softmax gradient for a negative?
   **Answer:** p_j/τ, so gradient descent decreases its score.
   **Follow-up:** What if it is mislabeled relevant?

4. **Q:** What determines the .9 threshold?
   **Answer:** The ratio of abstention to wrong-answer loss under calibrated probability.
   **Follow-up:** What if wrong-answer severity varies?

5. **Q:** Can a probability override a permission?
   **Answer:** No, authorization is a hard policy constraint.
   **Follow-up:** Where is policy enforced?

6. **Q:** Why distinguish unsafe proposals and forbidden outcomes?
   **Answer:** A denied proposal differs from an executed violation.
   **Follow-up:** What benign metric detects excessive blocking?

7. **Q:** Why use a separate calibration set?
   **Answer:** Tuning on the final test invalidates unbiased assessment.
   **Follow-up:** How would you test later document versions?

Spaced recall: reproduce the key derivation from memory, identify the strongest counterexample, explain the diagram's trust boundary, and state what evidence would refute the research hypothesis. End by explaining the trade-off in plain language to a non-specialist.

## Source map
|R1|Manuel Faysse et al. (2024), ColPali: Efficient Document Retrieval with Vision Language Models, arXiv:2407.01449, https://arxiv.org/abs/2407.01449|Visual page representations and multi-vector late interaction for retrieval; useful when layout matters. Retrieval benchmark success does not establish cell-level grounding or security.|None|
|R2|Yupan Huang, Tengchao Lv, Lei Cui, Yutong Lu, Furu Wei (2022), LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking, arXiv:2204.08387, https://arxiv.org/abs/2204.08387 ; DOI:10.1145/3503161.3548112|Combines text and visual pretraining objectives for document understanding; layout cues help represent spatial relations. Not a provenance or authorization mechanism.|None|
|R3|Kai Greshake, Sahar Abdelnabi, Shailesh Mishra, Christoph Endres, Thorsten Holz, Mario Fritz (2023), Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection, arXiv:2302.12173, https://arxiv.org/abs/2302.12173|Studies untrusted retrieved instructions affecting integrated model applications. Demonstrates a threat class, not prevalence or universal mitigation performance.|None|
|R4|NIST (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile, DOI:10.6028/NIST.AI.600-1, https://doi.org/10.6028/NIST.AI.600-1 ; https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence|Official lifecycle risk-management guidance including confabulation, information security and privacy. Guidance is not certification or an empirical accuracy estimate.|None|

The same-day morning references are the source basis for this deeper treatment. The existing 26 Nov morning index cites Faysse et al. (ColPali), Huang et al. (LayoutLMv3), Greshake et al. (indirect injection), and NIST GAI Profile. Their cited claims motivate representation and security design; the region score and loss threshold here are original instructional extensions, not published performance results. All calculations, diagrams, synthetic cases and proposed evaluations are original teaching constructions; no new empirical claims or unverified recent developments are asserted. See [references/index.md](references/index.md).
No email, audio or narration generated. No local paper PDF claimed.
