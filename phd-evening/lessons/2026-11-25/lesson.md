# Evening PhD deep dive — 2026-11-25 (Asia/Kolkata)
## Rank-sensitive evidence metrics, region agreement and authorization-safe retrieval
**Historical backfill created 30 November 2026.** Same-day [morning lesson](../../../phd-morning/lessons/2026-11-25/lesson.md) and [morning references](../../../phd-morning/lessons/2026-11-25/references/index.md) fetched from main before authoring. Morning blob: `502940c54ddc63cb0cd9c419c8ff4890bcd9a193`; reference blob: `99c4b820d65fd0da3468b449432c7b59ca8ff20f`. Source syllabi: [Advanced Generative AI](../../../advanced-generative-ai/syllabus.md), [AI for Cybersecurity](../../../ai-for-cybersecurity/syllabus.md). This is a same-topic deeper treatment, not a new syllabus session.

## Spoken navigation and prerequisites
10 minutes: explain the central distinction, derive one formula aloud, answer questions 1–2. 30 minutes: work both derivations, inspect the counterexample, trace the architecture and answer all oral questions. Extended 75–110 minutes: reproduce the lab while stationary, design the proposed experiment, critique the references and record a short research memo. Tutor protocol: ask one question, wait for spoken reasoning, challenge an assumption, then give the worked answer and follow-up. Prerequisites: today's morning lesson, conditional probability, basic calculus/algebra, held-out evaluation and Python. Define all new symbols at first use.

# Part I — Generative AI, deeper mechanisms
## 1. Ranking beyond recall
Recall treats positions equally. Discounted cumulative gain DCG@k=Σ_i (2^{rel_i}−1)/log₂(i+1), where rel_i is the graded relevance at rank i. nDCG divides DCG by ideal DCG with the same judgments in descending order. For relevances [0,2,1], DCG=3/log₂3+1/log₂4=2.3928; ideal [2,1,0] gives 3+1/log₂3=3.6309, nDCG=.6590. Define zero-gold cases separately rather than hiding undefined scores. MRR rewards first relevant hit, not complete evidence: a multi-hop question may need two regions. Add all-evidence recall: success if every required region is retrieved.

## 2. Region verification and annotation uncertainty
For axis-aligned boxes A,B, IoU=area(A∩B)/area(A∪B). A=(0,0,2,2), B=(1,1,3,3) gives overlap 1, union 7, IoU=1/7. IoU measures localization, not whether the selected table cell supports a relation. Require typed evidence tuples (document version, page, row, column, value) and separate correct extraction from correct association. Two annotators should label support independently before adjudication; report disagreements. A broad page box can overlap every cell while remaining insufficient to justify the specific claim.

# Part II — Cybersecurity, deeper mechanisms
## 3. Authorized ranking as a security invariant
Let A(u) be allowed document IDs for authenticated principal u and C(q) retrieved candidates. Return only rank(C(q)∩A(u)) or filter the search index before it exposes content. Filtering before reranking is critical when an external reranker sees raw text; post-generation redaction is not sufficient. Cache keys must bind principal scope, policy version and document version. A global cache keyed only by query can return another tenant's evidence. Revocation must invalidate cached authorizations; a relevant document with obsolete policy is still inaccessible.

Evaluate with authorization-aware gold sets, not global relevance. For a question with gold {public A, restricted B}, authorized gold for a guest may be {A}; if the answer needs both, the question is not answerable for that guest. Do not claim complete evidence merely because all accessible fragments were found. Separate required evidence completeness from accessible-retrieval recall.

## 4. Trade-offs
Pre-filtering may reduce candidate recall if metadata are incomplete. Treat missing authorization metadata as deny, monitor false denials, repair metadata upstream, and never expand scope based on a model-generated argument. A server-issued decision and a trace identifier make debugging possible without logging document text.

## Architecture and trust boundaries
```text
Identity -> scoped index -> retrieval -> evidence tuple verification -> complete answer or abstain
Policy version + principal scope + corpus version -> partitioned cache -> audit ID
``

## Worked case and experiment design
A fabricated service manual includes a two-cell comparison across public and restricted pages. Score page relevance, exact-region relation and authorized task success independently. Try identical questions under two simulated roles; cached answers must not cross roles. Treat this as a constructed pedagogical case, not an observed deployment. Define the unit of analysis, fixed baseline, held-out groups and observable success/failure before changing a parameter. Keep raw outcomes and report numerators and denominators. If the system cannot observe an essential signal, no amount of persuasive explanation can supply evidence. Use only public or fabricated data and simulated tools; no real secrets, production targets, external actions or sensitive traces. Human authority is required for high-impact real decisions.

## Advanced runnable Python lab (standard library)
```python
import math
def dcg(rel):
    return sum((2**r-1)/math.log2(i+2) for i,r in enumerate(rel))
print(round(dcg([0,2,1])/dcg([2,1,0]),4))
def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda x:(x[2]-x[0])*(x[3]-x[1])
    return w*h/(area(a)+area(b)-w*h)
print(round(iou((0,0,2,2),(1,1,3,3)),4))
allowed={'guest':{'A'},'analyst':{'A','B'}}
required={'A','B'}
for user in allowed:
    print(user,required <= allowed[user])
assert not required <= allowed['guest']
``
Expected outputs: 0.659; 0.1429; guest False; analyst True. The code is a compact mechanism demonstration, not a complete model training or production system. Outputs are analytically predicted; runtime execution not independently verified. Extend by varying one parameter at a time, logging assumptions and comparing a matched baseline. Save raw results and limitations. Do not run code while walking.

## Paper critique, counterexamples and research extension
Morning references establish image-text alignment as a representation method and NIST lifecycle-risk guidance. Neither evaluates our particular nDCG-to-grounding hypothesis; the ranking and localization formulas are independently derived examples.

Test whether graded region nDCG or all-evidence recall predicts supported answers better than page MRR under an equal context budget. Split by source family, use two annotators, compare correlations on held-out questions, report annotation cost, and audit authorization independently. Write the primary hypothesis, falsifying observation, expected deployment constraint and uncertainty method before evaluation. If samples share a document, incident or generator, use that group as the resampling unit. Retain negative results and avoid interpreting a small synthetic suite as universal protection. Separate measured results from design-level proposals.

## Progressive Socratic oral examination
1. **Q:** Why does nDCG discount later ranks?
   **Answer:** Earlier evidence is generally more useful within a fixed context budget.
   **Follow-up:** When would this assumption fail?

2. **Q:** Can MRR equal one with incomplete evidence?
   **Answer:** Yes, the first hit can be relevant while a second required region is missing.
   **Follow-up:** Define all-evidence success.

3. **Q:** What does IoU ignore?
   **Answer:** Semantic correctness and row association.
   **Follow-up:** How would you annotate a table comparison?

4. **Q:** Why partition caches by authorization?
   **Answer:** Same query does not imply same permissions.
   **Follow-up:** What happens after revocation?

5. **Q:** Why not use global gold for guests?
   **Answer:** It penalizes legitimate denial or rewards disclosure.
   **Follow-up:** What if a complete answer needs restricted evidence?

6. **Q:** How would you evaluate a new reranker?
   **Answer:** Hold candidate scope, questions, corpus and budget fixed; compare ranked and grounded outcomes.
   **Follow-up:** Which uncertainty unit is appropriate?

Spaced recall: reproduce the key derivation from memory, identify the strongest counterexample, explain the diagram's trust boundary, and state what evidence would refute the research hypothesis. End by explaining the trade-off in plain language to a non-specialist.

## Source map
- R1: Autio et al. (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile; DOI:10.6028/NIST.AI.600-1; https://doi.org/10.6028/NIST.AI.600-1. Lifecycle risks and provenance; not a retrieval ranking algorithm.
- R2: Radford et al. (2021), Learning Transferable Visual Models From Natural Language Supervision; arXiv:2103.00020; https://arxiv.org/abs/2103.00020. Image-text alignment is a possible retrieval baseline; it does not ensure exact region support.

The same-day morning references are the source basis for this deeper treatment. Morning references establish image-text alignment as a representation method and NIST lifecycle-risk guidance. Neither evaluates our particular nDCG-to-grounding hypothesis; the ranking and localization formulas are independently derived examples. All calculations, diagrams, synthetic cases and proposed evaluations are original teaching constructions; no new empirical claims or unverified recent developments are asserted. See [references/index.md](references/index.md).
No email, audio or narration generated. No local paper PDF claimed.
