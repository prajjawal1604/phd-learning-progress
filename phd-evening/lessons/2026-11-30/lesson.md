# Evening PhD deep dive — 2026-11-30 (Asia/Kolkata)
## Capability-based enforcement, DP composition and utility-preserving private learning
**Historical backfill created 30 November 2026.** Same-day [morning lesson](../../../phd-morning/lessons/2026-11-30/lesson.md) and [morning references](../../../phd-morning/lessons/2026-11-30/references/index.md) fetched from main before authoring. Morning blob: `fcf4191813c288929a40c3602022ec34966ab04b`; reference blob: `6b447280aca766eb7611ffcaf3c84370933cc461`. Source syllabi: [Advanced Generative AI](../../../advanced-generative-ai/syllabus.md), [AI for Cybersecurity](../../../ai-for-cybersecurity/syllabus.md). This is a same-topic deeper treatment, not a new syllabus session.

## Spoken navigation and prerequisites
10 minutes: explain the central distinction, derive one formula aloud, answer questions 1–2. 30 minutes: work both derivations, inspect the counterexample, trace the architecture and answer all oral questions. Extended 75–110 minutes: reproduce the lab while stationary, design the proposed experiment, critique the references and record a short research memo. Tutor protocol: ask one question, wait for spoken reasoning, challenge an assumption, then give the worked answer and follow-up. Prerequisites: today's morning lesson, conditional probability, basic calculus/algebra, held-out evaluation and Python. Define all new symbols at first use.

# Part I — Generative AI, deeper mechanisms
## 1. Enforce capabilities outside the model
An LLM can generate a tool proposal but cannot mint authorization. A capability is a scoped permission tied to an authenticated principal, allowed operation, resource, and validity period. In a robust system the policy decision point evaluates a structured proposal using trusted identity and current server-side policy. The policy enforcement point performs only allowed operations. Treat model arguments, retrieved notes and tool outputs as untrusted. Separate read access, disclosure rights and write rights. A read-only tool can still disclose information if the object scope is wrong. Do not trust a role string supplied by the model itself. Audit denied and permitted attempts with stable identifiers; avoid logging sensitive payloads.

Construct a test matrix of authorized read, unknown resource, revoked permission, attempted write, and fabricated untrusted content. All objects and tools are simulated. An external gate must reject unauthorized operations regardless of how the model phrases the proposal. Negative tests are not proof of all future attacks; test benign completion as well as forbidden outcomes. Version policy and corpus; recheck authorization before execution if state can change.

# Part II — Cybersecurity, deeper mechanisms
## 2. Privacy composition and post-processing
Morning established the (ε,δ)-DP inequality. For pure DP sequential mechanisms M1 and M2 with ε1 and ε2, if M2 is ε2-DP conditional on every first output, the joint likelihood ratio factors: P(o1,o2|D)/P(o1,o2|D') = [P(o1|D)/P(o1|D')]·[P(o2|o1,D)/P(o2|o1,D')] ≤ exp(ε1+ε2). Thus two releases at ε=.5 and .7 have basic pure-DP composition ε=1.2. For approximate DP, basic composition adds ε and δ under the stated assumptions; advanced accountants can give tighter bounds. Releasing a deterministic function of a DP output without new access to raw data preserves the original guarantee (post-processing). Running a second query on the original dataset is not mere post-processing.

For Laplace count noise with scale b=1/ε, variance=2b²; at ε=.5, variance=8 and standard deviation≈2.828. Smaller ε strengthens the bound but increases noise for this mechanism. Relative utility loss is greater for small counts. A toy count exercise is not DP-SGD. For DP-SGD, define record adjacency, clip per-example gradients, add calibrated Gaussian noise, track sampling rate and steps with an appropriate accountant, report ε at chosen δ and evaluate utility. User-level versus example-level adjacency can produce different protection. Federated aggregation can reduce raw data exposure but secure aggregation and DP solve different threats; collusion and dropouts require a protocol-specific analysis.

## 3. Combined trust model
A private model can still generate unsupported answers or propose unauthorized actions. A perfectly scoped tool can still reveal allowed but unnecessary information if minimization is poor. Privacy guarantees, access control, robustness and correctness are distinct. Publish only aggregate results, use fake data in labs and record privacy assumptions separately from access policies.

## Architecture and trust boundaries
```text
Trusted identity + current policy -> enforcement point <- untrusted model proposal
Enforcement -> simulated permitted read -> minimized result -> trace
Client gradients -> clipping/noise -> accountant -> aggregate model -> privacy/utility report
``

## Worked case and experiment design
A fictional shared detector learns from multiple device owners, while a simulated SOC assistant requests a runbook. Define record-level versus user-level privacy for training and enforce resource-level access for inference. Show why neither guarantee substitutes for the other. Treat this as a constructed pedagogical case, not an observed deployment. Define the unit of analysis, fixed baseline, held-out groups and observable success/failure before changing a parameter. Keep raw outcomes and report numerators and denominators. If the system cannot observe an essential signal, no amount of persuasive explanation can supply evidence. Use only public or fabricated data and simulated tools; no real secrets, production targets, external actions or sensitive traces. Human authority is required for high-impact real decisions.

## Advanced runnable Python lab (standard library)
```python
import math
from dataclasses import dataclass
@dataclass(frozen=True)
class Request:
    object_id:str
    action:str

def enforce(trusted_role,policy,req):
    return (req.action,req.object_id) in policy.get(trusted_role,set())
policy={'analyst':{('read','public')},'guest':set()}
assert enforce('analyst',policy,Request('public','read'))
assert not enforce('guest',policy,Request('public','read'))
assert not enforce('analyst',policy,Request('private','read'))
assert not enforce('analyst',policy,Request('public','write'))
print('four simulated gate tests passed')
e1,e2=.5,.7
print(round(e1+e2,2),round(math.exp(e1+e2),4))
for e in (.5,1,2): print(e,round(math.sqrt(2)/e,4))
``
Expected outputs: four simulated gate tests passed; 1.2 3.3201; 0.5 2.8284; 1 1.4142; 2 0.7071. No DP-SGD privacy accountant or production authentication is implemented. The code is a compact mechanism demonstration, not a complete model training or production system. Outputs are analytically predicted; runtime execution not independently verified. Extend by varying one parameter at a time, logging assumptions and comparing a matched baseline. Save raw results and limitations. Do not run code while walking.

## Paper critique, counterexamples and research extension
Abadi et al. develops differentially private learning and privacy analysis, not privacy from arbitrary noise or proof of secure tool execution. NIST GAI Profile provides lifecycle risk guidance, not a privacy accountant or access policy implementation.

Separate two experiments: deterministic policy enforcement versus prompt-only control on fabricated allowed/denied cases, and a privacy-utility curve for a public or synthetic detector with a declared adjacency and validated accountant. Measure legitimate completion, forbidden outcomes, calibration, privacy budget and utility; do not merge them into one guarantee. Write the primary hypothesis, falsifying observation, expected deployment constraint and uncertainty method before evaluation. If samples share a document, incident or generator, use that group as the resampling unit. Retain negative results and avoid interpreting a small synthetic suite as universal protection. Separate measured results from design-level proposals.

## Progressive Socratic oral examination
1. **Q:** Why does a read-only tool still need object permissions?
   **Answer:** Reads can disclose restricted information.
   **Follow-up:** What identity must the gate trust?

2. **Q:** Why does JSON validation not suffice?
   **Answer:** It checks structure, not authorization.
   **Follow-up:** Where are permissions checked?

3. **Q:** Why do pure-DP epsilons add?
   **Answer:** Conditional likelihood ratios multiply, and exponents add.
   **Follow-up:** What assumption on the second mechanism is required?

4. **Q:** Does post-processing spend new privacy budget?
   **Answer:** Not if it only uses the already-private output.
   **Follow-up:** What if it queries raw data?

5. **Q:** Why does lower epsilon increase Laplace noise?
   **Answer:** Sensitivity divided by epsilon determines scale.
   **Follow-up:** Which queries are most utility-sensitive?

6. **Q:** Does secure aggregation replace DP?
   **Answer:** No; it limits update visibility while DP bounds record influence on output distributions.
   **Follow-up:** What adversary is protected against?

7. **Q:** Can DP guarantee a truthful assistant?
   **Answer:** No, privacy and correctness are different properties.
   **Follow-up:** What separate evaluation would you run?

Spaced recall: reproduce the key derivation from memory, identify the strongest counterexample, explain the diagram's trust boundary, and state what evidence would refute the research hypothesis. End by explaining the trade-off in plain language to a non-specialist.

## Source map
- R1: Abadi et al. (2016), Deep Learning with Differential Privacy; arXiv:1607.00133; https://arxiv.org/abs/1607.00133. DP learning methods and privacy-cost analysis; does not justify arbitrary unaccounted noise.
- R2: Autio et al. (2024), Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile; DOI:10.6028/NIST.AI.600-1; https://doi.org/10.6028/NIST.AI.600-1. Information security and privacy risk guidance; not an enforcement mechanism.

The same-day morning references are the source basis for this deeper treatment. Abadi et al. develops differentially private learning and privacy analysis, not privacy from arbitrary noise or proof of secure tool execution. NIST GAI Profile provides lifecycle risk guidance, not a privacy accountant or access policy implementation. All calculations, diagrams, synthetic cases and proposed evaluations are original teaching constructions; no new empirical claims or unverified recent developments are asserted. See [references/index.md](references/index.md).
No email, audio or narration generated. No local paper PDF claimed.
