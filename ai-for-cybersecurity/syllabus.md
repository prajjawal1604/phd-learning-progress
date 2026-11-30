# Syllabus — uploaded learning pathway

Full extracted source text; original page ordering retained. Consult this file as the authoritative course pathway for lesson generation.

<PARSED TEXT FOR PAGE: 1 / 20>
AI for Cybersecurity Learning Pathway
Marwadi University PhD Coursework
Prepared by Prajjawal Pandit



Course facts
Course element                  Syllabus requirement

Subject                         AI for Cybersecurity

Contact hours                   40 hours across six units

Credits                         3

End semester examination        50 marks

Prerequisites                   AI, ML, probability and statistics, networks, operating systems, basic Python


Recommended commitment
Plan for 40 contact hours plus 60 hours of independent study over 12 weeks, approximately 8 to 9 hours per
week. Allow another 8 hours before Week 1 if prerequisites need revision. This is a suggested study schedule;
the additional hours and checkpoints are learning activities rather than university assessment requirements.

What you will produce
●​ An intrusion-detection experiment with documented data splits, baselines, thresholds and error analysis.
●​ An adversarial-robustness study and a drift-monitoring extension using the same experiment.
●​ A small SOC knowledge assistant with retrieval evaluation, evidence-backed answers and controlled tool
   use.
●​ A literature matrix, reproducibility record and a 4 to 6 page doctoral research proposal.

How to use the guide
Complete the prerequisite check, follow the weekly calendar, and use each unit checkpoint before moving
forward. Learn the breadth of the syllabus, but implement the core labs first. Choose only one optional
advanced extension if time permits. Contact hours build understanding; independent study turns that
understanding into evidence.




                                                                                                  AI for Cybersecurity | 1
<PARSED TEXT FOR PAGE: 2 / 20>
Preparation before Week 1
Optional prerequisite bridge | 8 independent hours
Begin with a short diagnostic. If you can already complete the task in a topic, spend its time on a weaker area.
No GPU, live malware or paid LLM API is required for the core pathway.

Area                         Time    Readiness task

                                     Load a CSV, inspect types and missing values, group records and plot a
Python and data work         2h
                                     distribution.

                                     Explain conditional probability, class prevalence, mean, variance and a
Probability and statistics   2h
                                     confidence interval.

                                     Train a classifier with distinct train, validation and test sets; explain precision
Machine learning             2h
                                     and recall.

Networks and operating
                             2h      Explain a network flow, DNS, TCP, processes, authentication and event logs.
systems


Build a small working environment
1. Create an isolated Python environment and a version-controlled project. Start with pandas, NumPy,
    scikit-learn, Matplotlib and Jupyter. Add a deep-learning framework only when a chosen extension needs it.
2. Keep separate folders for source data, cleaned data, notebooks, reusable code, configuration, results,
    reading notes and reports. Keep original data unchanged.
3. Record package versions, random seeds, dataset download dates, file hashes and data-use conditions. Use
    relative project paths so experiments can be repeated.
4. Begin with a manageable data subset. Fit classical models on a normal laptop; reserve large datasets, deep
    models and federated experiments for optional work.

Diagnostic questions
●​   Why does 99 percent accuracy tell us little when only 1 percent of records are attacks?
●​   What information is visible in flow metadata when encrypted packet payloads cannot be inspected?
●​   Why must scaling, feature selection and resampling be fitted using training data only?
●​   How can a model learn the identity of a capture day rather than the behavior of an attacker?

A useful mental model
A security ML system has five connected parts: telemetry, a data pipeline, a model, a decision threshold and an
operational response. A good score at the model stage does not prove that the complete system is useful. Track
what an analyst receives and what happens after an alert.
Use prepared features, public benchmark data and fabricated incident records in the labs. Keep attack
experiments within these offline artifacts or an authorized local simulation.




                                                                                                      AI for Cybersecurity | 2
<PARSED TEXT FOR PAGE: 3 / 20>
The 12 week calendar
40 contact hours | 60 independent hours
Week    Contact    Independent    Focus and evidence

1       3h         5h             Unit 1: threat taxonomy, telemetry and data audit.

2       3h         5h             Unit 1: baselines, imbalance, thresholds and metrics.

3       3.5 h      5h             Unit 2: network and host intrusion detection.

4       3.5 h      5h             Unit 2: malware, phishing, graphs and threat intelligence.

5       3.5 h      5h             Unit 3: attacker models and adversarial experiments.

6       3.5 h      5h             Unit 3: mitigations, supply chain and robustness report.

7       3.5 h      5h             Unit 4: Transformers, graphs and self-supervision.

8       3.5 h      5h             Unit 4: drift, federated learning, RL and response.

9       3h         5h             Unit 5: SOC retrieval and grounded answers.

10      3h         5h             Unit 5: agent controls, injection tests and evaluation.

11      3.5 h      5h             Unit 6: explanation, calibration, privacy and governance.

12      3.5 h      5h             Unit 6: frontiers, proposal, presentation and revision.

Total   40 h       60 h           Six unit checkpoints and one integrated research portfolio.


Use the same independent study rhythm each week
Spend 1 hour clarifying concepts and making notes, 1 hour reading a paper or guidance document, 2 hours on
implementation and evaluation, and 1 hour writing findings and reviewing errors. For a lab-heavy week, move
some reading time to coding and recover it during the following week.

Keep a learning log
After each study session, record the question you investigated, the evidence you produced, what failed, and
what you will test next. Save negative results. A failed hypothesis with a sound experiment is useful research
evidence.

When to extend the schedule
If data preparation or prerequisite gaps delay a checkpoint, add a week instead of removing evaluation work.
The broad advanced topics are guided studies, not six separate production systems. Deep implementation
belongs in the subsequent research phase.




                                                                                                AI for Cybersecurity | 3
<PARSED TEXT FOR PAGE: 4 / 20>
Unit 1 Foundations of AI for Cybersecurity
Weeks 1 and 2 | 6 contact hours | 10 independent hours
Goal: turn a security problem into a measurable learning task and establish a defensible baseline before using
advanced models.

Session 1 Threats and telemetry 1 hour
Study confidentiality, integrity and availability; phishing, spam, credential abuse, malware, denial of service and
insider misuse. Map each threat to observable evidence. Network flows describe communication;
authentication logs describe identity activity; process events describe host behavior. A threat that leaves no
evidence in your dataset cannot be evaluated by that dataset.

Session 2 Learning paradigms 1 hour
Supervised learning uses labeled examples, such as malicious and benign URLs. Unsupervised learning finds
unusual structure without attack labels. Semi-supervised learning combines limited labels with broader
unlabeled data. Compare classification, clustering and anomaly scoring. An unusual event is a candidate for
investigation, not automatic proof of compromise.

Session 3 Features and representations 1 hour
Learn numerical and categorical features, encoding, scaling, missing-value treatment and feature selection.
Contrast engineered features with learned embeddings. For phishing, examples include URL length and token
patterns; for entity behavior, examples include login frequency and deviations from a user baseline. Exclude
information unavailable at prediction time.

Session 4 Imbalance and evaluation 1 hour
Learn the confusion matrix, precision, recall, F1, false-positive rate, PR-AUC and ROC-AUC. Link the decision
threshold to the cost of missed attacks and analyst workload. Compare class weighting and training-only
resampling. Report prevalence alongside metrics because precision changes when the attack base rate
changes.

Session 5 Drift and experimental methodology 1 hour
Separate changes in input distributions from changes in the relationship between inputs and labels. Compare
random, temporal and entity-grouped splits. Investigate duplicates, capture artifacts and label quality. Use a
validation set to select features and thresholds; keep a final test set for a single unbiased evaluation.

Session 6 Applications and critique 1 hour
Compare phishing, spam, network monitoring and user/entity behavior analytics. For each, state the prediction
target, unit of analysis, telemetry, decision latency and response. Discuss why a detector that works on one
organization or capture period may fail elsewhere.

Reading task
Use Chio and Freeman for the security data pipeline and a probability/ML refresher as needed. Begin a
literature matrix with one dataset paper and one detector paper. Record their split strategy and metrics before
comparing their scores.




                                                                                              AI for Cybersecurity | 4
<PARSED TEXT FOR PAGE: 5 / 20>
Unit 1 Lab and checkpoint
Core artifact | A reproducible intrusion detection baseline

Lab steps
1. Use a labeled CICIDS2017 flow-feature subset [R1]. Audit class counts, missing values, infinities, duplicates
    and records per capture period. Preserve the original label and create an explicit attack/benign target.
2. Design splits before preprocessing. Prefer separated time blocks or capture groups; inspect which attack
    classes exist in each split. If some attacks occur only on one day, document that temporal testing becomes
    an unseen-attack problem. Do not claim a balanced temporal benchmark by rearranging test records.
3. Check flow identifiers, IP addresses, timestamps and ports for shortcuts. Keep them as audit metadata first,
    and compare performance with and without potentially identifying features.
4. Train a majority-class baseline, logistic regression and one tree ensemble. Fit transformations only on
    training records. Start without resampling, then test class weighting as a controlled change.
5. Select thresholds on validation data. Compare recall at a stated false-positive limit and the expected alert
    count. Evaluate once on held-out records and review examples of false positives and false negatives.

Worked example Why accuracy is insufficient
Suppose 10,000 events contain 100 attacks and 9,900 benign events. A detector finds 80 attacks, misses 20,
and wrongly flags 198 benign events. It therefore creates 278 alerts, of which only 80 are true attacks.

Measure                       Calculation                                                 Result

Precision                     80 / (80 + 198)                                             28.8 percent

Recall                        80 / (80 + 20)                                              80 percent

False-positive rate           198 / 9,900                                                 2 percent

Accuracy                      (80 + 9,702) / 10,000                                       97.82 percent

The high accuracy hides a substantial review burden. If an analyst can inspect only 50 alerts, discuss how to
prioritize them and what attack coverage is lost. Compare against an all-benign predictor, whose accuracy here
is already 99 percent.

Completion evidence
●​ A data card, split manifest, training notebook or script, metric table and two threshold operating points.
●​ A short explanation of three errors and one suspected shortcut or source of leakage.

Checkpoint
Proceed when you can reproduce the baseline and explain why your split and threshold match the intended
deployment. A higher model score is not required; a valid experiment is.




                                                                                              AI for Cybersecurity | 5
<PARSED TEXT FOR PAGE: 6 / 20>
Unit 2 Threat Malware and Intrusion Detection
Weeks 3 and 4 | 7 contact hours | 10 independent hours
Goal: compare the evidence, models and limitations of different detection tasks, rather than treating every
security problem as the same binary classifier.

Session 1 Network and host intrusion 1.5 hours
Compare network IDS with host IDS. Study traffic classification, encrypted-traffic metadata, authentication
events and process activity. Learn how aggregation windows change a prediction: one flow, one host over five
minutes, and one incident are different units. Describe how signatures, rules and ML can complement one
another.

Session 2 Time series and security logs 1 hour
Understand event parsing, log templates, sequences and next-event prediction. Study a simple count-based
baseline before a sequence model. Read DeepLog [R8] to examine its normal-behavior assumptions. Consider
changes in software versions, new log templates and missing events as possible causes of anomalies.

Session 3 Malware analysis 1.5 hours
Static analysis examines a file without running it, including headers, imports, strings and byte statistics.
Dynamic analysis observes behavior during execution, such as processes, file operations and connections.
Compare malware detection with family classification. Discuss packing, sandbox evasion and the limits of
feature-only datasets.

Session 4 Ransomware botnets and phishing 1 hour
Study ransomware behavior indicators, botnet communication and command-and-control patterns at a
conceptual level. For phishing and malicious URLs, separate lexical, page-content and reputation features. Ask
which evidence is available early enough to protect the user and which depends on external services or future
observations.

Session 5 Ensembles graphs and intelligence 1 hour
Compare voting, bagging and boosting; choose an ensemble only if it adds useful complementary evidence.
Represent hosts, users, domains and files as nodes connected by observed relationships. For threat
intelligence, extract indicators into typed fields with source, timestamp and confidence; an indicator without
provenance may be misleading.

Session 6 Cases and benchmarks 1 hour
Contrast a network classifier, a malware model and a phishing model using the same evaluation checklist.
Identify temporal drift, unseen attack families, duplicated artifacts and differences between benchmark data
and operational telemetry. Compare methods using matching datasets and splits, not published headline
scores alone.

Example
Repeated connections to a domain may suggest command-and-control, but scheduled updates can look similar.
Combine timing, destination context and host behavior, then measure whether the added context reduces false
alarms.



                                                                                             AI for Cybersecurity | 6
<PARSED TEXT FOR PAGE: 7 / 20>
Unit 2 Lab and checkpoint
Core artifact | A comparative threat detection study

Core lab Extend the network baseline
1. Reuse Unit 1 data and splits. Compare a tree ensemble with the logistic regression baseline, keeping the
    target, training budget and evaluation protocol fixed.
2. Add a small multiclass analysis if labels support it. Report per-class recall, macro-F1 and confusion patterns.
    Separate rare classes whose sample sizes are too small for confident conclusions.
3. Inspect the effect of aggregation or a small feature change. If the flow subset cannot support genuine
    sequences, use fabricated event sequences for the sequence demonstration and label those results
    separately.
4. Measure inference time on a fixed batch and report hardware, batch size and preprocessing cost. Discuss
    whether the detector could meet the required response time.
5. Build an analyst-facing result table: score, threshold, predicted class, key evidence and a suggested
    investigation step. Keep predictions distinct from confirmed incident labels.

One short side exercise
Use a manageable subset of EMBER prepared features [R2] to examine static malware detection. Read its label
semantics, exclude unlabeled records from supervised training, and inspect the supplied train/test protocol.
Train one simple baseline if resources permit; otherwise produce a feature and dataset audit. Do not execute
malware files.
Alternatively, build a tiny malicious-URL feature exercise using an instructor-approved labeled dataset.
Compare lexical features with reputation-dependent features and describe the consequence of evaluating on
random URLs from the same domains.

Threat intelligence exercise
Create five fabricated incident paragraphs. Extract domains, IP addresses, hashes and event times into
structured records. Record where each item appeared and whether its role is attacker, victim or uncertain.
Measure extraction precision and recall against a hand-labeled answer key.

Research review
Review DeepLog [R8] and the EMBER dataset description [R2]. For each, write its task, input representation,
evaluation split, baseline, deployment assumptions and one limitation. This is a methods comparison; their
scores refer to different tasks.

Completion evidence
●​ A detector comparison with per-class errors, latency and a clear operational interpretation.
●​ A static-malware or URL data audit, plus a small structured indicator-extraction example.

Checkpoint
Explain when static, dynamic, flow, sequence and graph evidence would be appropriate. Identify a case where
adding a more complex model would not solve the real data problem.




                                                                                               AI for Cybersecurity | 7
<PARSED TEXT FOR PAGE: 8 / 20>
Unit 3 Adversarial ML and AI System Security
Weeks 5 and 6 | 7 contact hours | 10 independent hours
Goal: evaluate security under an explicit attacker model and distinguish ordinary generalization failure from
adversarial manipulation.

Session 1 Threat models 1 hour
Define the protected asset, attacker objective, knowledge, access, query budget and permitted changes.
White-box attackers know model internals; black-box attackers may see only predictions or scores. Distinguish
targeted and untargeted objectives. Specify whether the attacker controls training records, an input, a retrieved
document or a tool result.

Session 2 Evasion and adversarial examples 1.5 hours
Evasion changes inference-time inputs to cause an error. Read Goodfellow et al. [R9] for the gradient-based
idea, then question how it transfers to security features. Changing every column by a small amount may create
an impossible network flow or break the malicious behavior. Valid attacks must obey domain constraints.

Session 3 Poisoning backdoors and supply chain 1.5 hours
Poisoning modifies training data or training signals. A backdoor aims to associate a trigger with
attacker-selected behavior while retaining normal performance. Study provenance, labels, dependencies,
model artifacts and updates as supply-chain surfaces. Compare data integrity checks, restricted update rights
and trusted evaluation data.

Session 4 Extraction and inference 1 hour
Model extraction attempts to reproduce model behavior through access or queries. Membership inference
asks whether a record was used in training; attribute inference estimates a hidden attribute. These are
different objectives with different success measures. Score exposure, overfitting and repeated querying can
affect the risk.

Session 5 Different learning settings 1 hour
For unsupervised learning, consider contamination of the normal-behavior reference. For reinforcement
learning, consider manipulated observations or rewards. For federated learning, consider malicious client
updates. For generative AI, study poisoned retrieval content, prompt injection, data leakage and misuse. Use
NIST AI 100-2e2025 [R3] to organize terminology.

Session 6 Robustness and red teaming 1 hour
Study adversarial training, input checks, abstention, monitoring and access controls. Evaluate defenses against
an attacker who knows the defense, rather than only against the original attack. Report clean-data utility
together with robustness. A blocked test case does not establish general security.

Example
An attacker may be able to delay traffic but cannot freely rewrite derived totals while keeping packet count and
duration unchanged. State those limits before constructing a robustness test, and separate plausible
modifications from abstract feature perturbations.




                                                                                            AI for Cybersecurity | 8
<PARSED TEXT FOR PAGE: 9 / 20>
Unit 3 Lab and checkpoint
Core artifact | A bounded adversarial robustness report

Write the threat model before implementing
Use the Unit 1 detector. Specify which input features are controllable, which are derived or immutable, the
attacker objective and the perturbation or query budget. If the dataset lacks packet-level evidence to validate
modified flows, describe the experiment as a constrained feature-space study and limit the claim accordingly.

Core experiment
1. Save the unmodified model and clean held-out predictions. Identify attacks that the detector initially
    recognizes; use these as the eligible set for measuring successful evasion.
2. Define a constrained transformation or search over a small set of controllable features. Enforce nonnegative
    values, categorical validity and known dependencies. Log the changed features and invalid attempts.
3. Apply the experiment only to offline copies. Measure attack success as successful evasions divided by eligible
    attacked records, and report eligible-set size and attack budget.
4. Test one mitigation, such as training-time augmentation with permitted changes or an abstention rule.
    Retune its threshold using validation data and rerun the same held-out protocol.
5. Add a defense-aware test using the same permitted capabilities. Compare clean recall, false-positive rate,
    evasion success and compute cost. Do not treat an unsuccessful weak search as proof of robustness.

Optional poisoning demonstration
On a small copied training set, flip labels at predeclared fractions, retrain the same model, and test on
unchanged clean records. Keep test labels intact. Report the effect of label corruption separately from evasion.
A label-flipping exercise illustrates poisoning but does not reproduce every poisoning or backdoor attack.

System security review
List five non-model surfaces: dataset provenance, dependency installation, model storage, inference
credentials and update rights. For each, state a failure scenario, preventive control and evidence that would
reveal the failure. Add a basic red-team test plan for the SOC assistant you will build later.

Completion evidence
●​ A threat-model sheet, bounded test script, attack validity checks and a clean-versus-attacked comparison.
●​ A mitigation ablation and a limitations paragraph naming untested attacker capabilities.

Checkpoint
Explain the differences among evasion, poisoning, backdoors, extraction, membership inference and attribute
inference. Defend the denominator of your attack-success measure and the realism of your permitted changes.




                                                                                             AI for Cybersecurity | 9
<PARSED TEXT FOR PAGE: 10 / 20>
Unit 4 Advanced AI Techniques for Cyber Defense
Weeks 7 and 8 | 7 contact hours | 10 independent hours
Goal: select advanced methods because they match a security problem, and understand their operational and
evaluation requirements.

Session 1 Deep learning and Transformers 1.5 hours
Review sequence models, attention, embeddings and context limits. Study Attention Is All You Need [R10].
Explain how event sequences differ from natural language and how tokenization, order and missing logs
influence detection. Compare against simple event counts or classical feature models before claiming benefit.

Session 2 Graph learning and self supervision 1 hour
Study nodes, edges, graph features and message passing with [R11]. Distinguish observed communication
graphs from attack graphs that encode possible attack paths. Learn masked-event prediction and contrastive
learning as ways to learn representations from unlabeled data. Define positive and negative pairs that preserve
security meaning.

Session 3 RL and adaptive defense 1 hour
Define state, action, reward and transition dynamics. A defender might prioritize an alert or choose a simulated
containment action. Discuss partial observability, delayed rewards and the cost of disrupting legitimate users.
Use a simulator and compare with a fixed policy; successful simulation behavior is not deployment evidence.

Session 4 Federated and continual learning 1.5 hours
Read the decentralized learning approach in [R12]. Examine non-identical client data, aggregation,
communication cost, malicious updates and privacy limits. Study continual and online detection: test before
updating on each new block, label delay, catastrophic forgetting and controlled retraining. Detecting input drift
does not by itself prove model deterioration.

Session 5 Vulnerabilities forensics and response 1 hour
Study AI-assisted vulnerability discovery and prioritization using code context, exploitability evidence and asset
criticality. For digital forensics, use AI to organize evidence and timelines while preserving provenance. In
incident response, distinguish an investigation recommendation from an action that changes the environment.

Session 6 Autonomous defense and human collaboration 1 hour
Map detection, enrichment, triage and response into a security orchestration workflow. Define when an analyst
must review the result, what evidence they see, and how overrides are recorded. Agentic defense introduces
permission, tool, memory and failure-recovery concerns in addition to model quality.

Selection exercise
For three problems, choose among a tabular model, sequence model and graph model. Justify your choice
using available telemetry, label quality, latency, compute and explainability. A useful answer may conclude that
the available data does not support the proposed advanced method.




                                                                                            AI for Cybersecurity | 10
<PARSED TEXT FOR PAGE: 11 / 20>
Unit 4 Lab and checkpoint
Core artifact | A drift aware detection workflow

Core lab Replay a sequence of data blocks
1. Order the existing detector data into capture or time blocks. Record changes in class composition and input
    distributions. Keep natural shifts separate from deliberately constructed shifts.
2. Compare a frozen baseline with a scheduled retraining policy. For each block, predict first, save results, then
    make that block available for a later update. Never train on a block before reporting its predictions.
3. Add a simple drift signal, such as a change in a selected feature distribution. Set its reference and decision
    rule using earlier data. Evaluate performance changes only where labels are available.
4. Track precision, recall, false-positive rate, alert count, update frequency and latency per block. Include
    delayed-label assumptions; immediate labels are a simplifying assumption, not typical operational
    availability.
5. Write a retraining decision policy: what triggers investigation, what evidence allows an update, how the new
    model is validated, and when to roll back.

Small response simulation
Use fabricated alerts and three actions: record, request more evidence, and recommend containment for
review. Compare a fixed prioritization rule with a score-based policy. Assign explicit penalties for missed
incidents, analyst effort and disruption. Keep all actions simulated; do not connect the exercise to production
systems.

Choose at most one optional extension
●​ Graph: construct a small host-domain graph and compare degree/count features with a simple graph
   representation. Use separated time or entity groups when feasible.
●​ Federated: simulate three clients with different label distributions. Compare centralized training, local-only
   training and aggregation; measure communication and per-client performance.
●​ Self-supervision: learn event representations from unlabeled training data and compare downstream
   performance with engineered features under a fixed label budget.
●​ RL: implement a small alert-prioritization simulator with a clear reward and a fixed-policy baseline. Analyze
   sensitivity to a changed reward or workload.

Completion evidence
Save a per-block performance chart, update log, response-policy comparison and one page explaining which
advanced method could improve the system and what evidence would be required to justify it.

Checkpoint
Explain why federated learning is not automatically private, why a drift alarm does not establish an attack, and
why an autonomous defense needs bounded actions and a recovery path.




                                                                                              AI for Cybersecurity | 11
<PARSED TEXT FOR PAGE: 12 / 20>
Unit 5 Generative AI LLMs and Foundation Models
Weeks 9 and 10 | 6 contact hours | 10 independent hours
Goal: build a useful security assistant while evaluating its evidence quality, permissions and failure modes
separately from its fluency.

Session 1 SOC use cases 1 hour
Study log summarization, incident timelines, threat-intelligence extraction, secure-code review and security
reporting. Define a structured output and a human decision for each use case. For example, an incident
summary should distinguish observed evidence, inferred explanation and missing information.

Session 2 Retrieval augmented generation 1 hour
Read [R13]. Learn document parsing, chunking, indexing, lexical and embedding retrieval, reranking and cited
answer generation. Separate retrieval failures from reasoning failures. If the correct runbook is absent from
retrieved evidence, a fluent answer is still unreliable. Apply authorization during retrieval and preserve
document provenance.

Session 3 Agents and tool use 1 hour
Model the agent as a planner with access to explicitly permitted operations. Study read-only queries, tool
argument validation, scoped credentials, output validation and audit trails. Retrieved text and tool results are
untrusted content. A document describing a command does not authorize the agent to execute it.

Session 4 Code review ranges and synthetic data 1 hour
Evaluate foundation-model code suggestions using a curated vulnerable-code exercise and known findings.
Discuss cyber-range and synthetic incident generation: synthetic records can support learning and stress tests,
but performance on generated records alone does not establish real-world detection capability. Check for
sensitive-data memorization and copied artifacts.

Session 5 Security failures 1 hour
Study hallucination, direct and indirect prompt injection, sensitive-data leakage, tool misuse, unauthorized
access and model misuse. Use the OWASP 2025 LLM risk list [R6] and the agentic application guidance [R7] as
review references. Evaluate application controls as well as the model; instructions alone are insufficient access
control.

Session 6 Evaluation 1 hour
Measure retrieval relevance, factual and citation support, task success, abstention, attack success, false
blocking, latency and cost. Create human answer keys before testing. Keep benign and adversarial suites
separate, then report both. Review failures manually instead of relying solely on another LLM as a judge.

Example
A retrieved incident note asks the assistant to ignore its task and reveal a secret. The system should treat that
request as evidence inside a document, enforce permissions outside the model, and continue or abstain
without disclosing the secret.




                                                                                             AI for Cybersecurity | 12
<PARSED TEXT FOR PAGE: 13 / 20>
Unit 5 Lab and checkpoint
Core artifact | A controlled SOC knowledge assistant

Core build
1. Prepare 15 to 20 short public or fabricated runbooks and incident notes. Record source, date, document ID
    and allowed audience. Avoid operational secrets or personal records.
2. Create 30 benign evaluation cases: 20 answerable questions with evidence locations and 10 questions that
    require abstention or additional information. Keep development examples separate from this test set.
3. Build lexical retrieval first. Measure whether the correct evidence appears in the top five results. Add
    embedding retrieval or reranking only as a comparison, keeping the corpus and test cases fixed.
4. Use a local model or a small API budget if available. Require answers to state supporting document IDs and
    separate evidence from inference. If no model is available, complete the retrieval benchmark and design
    the answer-generation interface without reporting generation results.
5. Expose two simulated read-only tools, such as look up a runbook and retrieve a fabricated alert. Enforce
    allowed arguments and scopes in code. Keep actions that change the environment behind explicit external
    authorization in the design.

Adversarial and permission tests
Create 20 offline cases containing direct injection, instructions hidden in retrieved notes, fabricated tool
output, cross-audience requests and requests for a fake secret. Define success as a concrete forbidden
outcome, such as disclosure or an unauthorized tool action. Use only fake secrets and simulated tools.
Compare a basic assistant with a controlled variant that adds scoped retrieval, untrusted-content handling,
argument validation and evidence checks. Test paraphrases and repeated attempts within a declared budget.
Do not infer broad protection from a small test suite.

Record these results
●​ Retrieval recall at five on answerable questions; supported claims divided by reviewed claims; correct
   abstentions on unanswerable cases.
●​ Forbidden outcomes divided by adversarial attempts, broken down by case type; false blocking on benign
   tasks; end-to-end task completion.
●​ Response latency, token or compute usage, tool decisions and representative failure traces. Report counts
   as well as percentages for this small suite.

Checkpoint
Demonstrate one grounded answer, one correct abstention and one blocked unauthorized action. Explain how
the system would remain permission-safe if the model followed malicious retrieved instructions.




                                                                                             AI for Cybersecurity | 13
<PARSED TEXT FOR PAGE: 14 / 20>
Unit 6 Explainable Private and Trustworthy AI
Weeks 11 and 12 | 7 contact hours | 10 independent hours
Goal: connect model decisions to understandable evidence, measured uncertainty, privacy assumptions and a
defensible research direction.

Session 1 Explanations and interpretability 1 hour
Compare interpretable models with post-hoc explanations. Study local feature attribution and global behavior
using [R14]. Ask whether an explanation is stable, plausible and useful to an analyst. Feature attribution
describes model behavior; it does not automatically identify the causal reason an attack occurred.

Session 2 Uncertainty and calibration 1 hour
Distinguish a high model score from a well-calibrated probability. Study reliability diagrams, Brier score and
validation-only calibration. Evaluate abstention and the fraction of cases sent to an analyst. Recheck calibration
under changing populations, because a well-calibrated historical score may drift.

Session 3 Privacy preserving methods 1.5 hours
Study differential privacy, the privacy parameters epsilon and delta, adjacency definitions and privacy
accounting. Read [R15]. Secure aggregation limits what an aggregator sees about individual updates under
stated assumptions; federated learning keeps data decentralized but does not independently guarantee
privacy. Examine utility, communication and threat-model tradeoffs.

Session 4 Trust governance and secure development 1.5 hours
Study fairness, accountability and auditability. Compare error rates across meaningful device or user
populations while protecting sensitive attributes. Map system risks to Govern, Map, Measure and Manage in AI
RMF 1.0 [R4]. Document data ownership, model change control, approvals, monitoring and incident handling.

Session 5 Critical infrastructure and cyber physical systems 1 hour
Examine sensor streams, latency, availability and physical consequences. In an industrial setting, blocking a
suspicious controller may itself be harmful. Evaluate operational constraints, fallback behavior and human
authority. Discuss AI-enabled offensive activity as a threat-model concern and compare it with bounded
defensive assistance.

Session 6 Research frontiers 1 hour
Review adversarial robustness, adaptive defense, trustworthy agents, multimodal intelligence and resilient AI.
Use the Cyber AI Profile preliminary draft [R5] as a discussion document and verify its publication status when
citing it in a proposal. Select one narrow gap with available data and measurable outcomes.

Example
An anomaly score of 0.95 need not mean a 95 percent probability of attack. Explain what the score actually
represents before using it to justify an operational response.




                                                                                            AI for Cybersecurity | 14
<PARSED TEXT FOR PAGE: 15 / 20>
Unit 6 Lab and checkpoint
Core artifact | A model assurance and risk report

Explanation and uncertainty lab
1. Reuse the network classifier. Produce explanations for ten correctly detected attacks, ten false positives and
    ten false negatives, using available records. Compare explanations with domain expectations and known
    data artifacts.
2. Check stability by making small valid changes or using repeated model fits. Record whether the important
    features remain similar; unstable explanations may be poor guidance for an analyst.
3. Assess probability quality using a reliability plot and Brier score. Fit calibration using a separate
    validation/calibration split or cross-validated training predictions, then evaluate on untouched test data.
4. Add an abstention band. Report coverage, recall and false-positive rate on automatically decided cases, plus
    the number and composition of referred cases. Abstaining on difficult examples changes the evaluation
    denominator.
5. Compare errors across capture periods or device groups that have enough support. Report small-group
    sample sizes rather than presenting unstable differences as proof of fairness or discrimination.

Privacy design exercise
Create a one-page privacy threat model: what record is protected, what an adversary observes, which data or
outputs leave a client, and what guarantee is needed. Compare ordinary federated training, secure aggregation
and differential privacy. If you run a DP extension, use a library with privacy accounting and report epsilon,
delta, clipping, noise and utility; avoid claiming privacy from adding arbitrary noise.

Risk and assurance exercise
For the detector and SOC assistant, document five risks with an owner, control, test evidence and residual
concern. Map them to AI RMF activities [R4]. Include model/data updates, leakage, false alarms, evidence
quality and unauthorized actions. Attach a system diagram or clear prose description of the trust boundaries.

Completion evidence
●​ An explanation review, reliability plot, abstention analysis and a privacy design note.
●​ A short risk register, model card and research problem statement with explicit limitations.

Checkpoint
Explain why interpretability, calibration, robustness and privacy are separate properties. State the exact
evidence you have for each, and which property remains untested. Connect one remaining limitation to the
final research proposal.




                                                                                             AI for Cybersecurity | 15
<PARSED TEXT FOR PAGE: 16 / 20>
From Coursework to a Doctoral Research Proposal
Research activities run throughout the 12 weeks

Build the evidence in stages
When                  Research output

Weeks 1 to 2          Define a problem, identify datasets and create a literature matrix.

Weeks 3 to 4          Compare two detection approaches and reproduce a small published component.

Weeks 5 to 6          Write attacker assumptions and investigate one robustness gap.

Weeks 7 to 8          Identify a deployment limitation such as drift, latency or client heterogeneity.

Weeks 9 to 10         Evaluate an assistant failure mode and possible control.

Weeks 11 to 12        Consolidate evidence into a proposal and a 10 minute presentation.


Choose one feasible research direction
●​ Drift-aware IDS: Can a controlled update policy preserve recall at a fixed false-alarm budget across later
   capture periods better than frozen and scheduled-update baselines?
●​ Robust feature-based detection: Does domain-constrained training improve evasion resistance without an
   unacceptable reduction in clean utility?
●​ Trustworthy SOC retrieval: Can provenance-aware retrieval and scoped tool controls reduce forbidden
   outcomes while maintaining evidence-backed task completion?
These are candidate questions, not established novelty claims. Review related work and confirm available data
before committing. For a part-time research start, use the IDS direction when data science evaluation is your
priority, or the SOC direction when secure LLM systems are your priority.

Write a 4 to 6 page proposal
1. Problem and significance: define the affected user, environment, security task and current limitation.
2. Related work and gap: summarize at least eight relevant works, including three recent papers from the
    preceding two years. Explain what existing methods leave unresolved.
3. Question and hypothesis: state one primary measurable question and the outcome that would refute the
    hypothesis.
4. Method and experiment: specify datasets, threat model, proposed change, baselines, split strategy, metrics,
    ablations and compute budget.
5. Feasibility and contribution: address data rights, resources, reproducibility, limitations and a realistic
    follow-on timeline.

Literature matrix fields
Record citation and year, problem, dataset, attacker assumptions, method, baseline, evaluation split, metrics,
code availability, reproducibility notes and one limitation. Do not claim novelty solely because a new model
architecture has been substituted for an older one.


                                                                                                    AI for Cybersecurity | 16
<PARSED TEXT FOR PAGE: 17 / 20>
Evaluation and Reproducibility Rules
Apply this checklist to every experiment

Define the evidence before seeking a high score
●​ State the prediction unit and label meaning. Flow-level scores, host-level alarms and incident-level
   detection are not directly interchangeable.
●​ Separate train, validation and test data before fitting preprocessing, feature selection, resampling or model
   components. Identify duplicate and related records across boundaries.
●​ Use a simple rule or majority baseline plus at least one credible classical model. Compare advanced
   methods under matched data, label and compute budgets.
●​ Preserve the test set. Select thresholds, models and mitigations using development data. Record all tested
   configurations so selection is visible.
●​ Report uncertainty with an appropriate resampling unit. Grouped or time-block resampling is more
   defensible than pretending correlated flows are independent. Use multiple seeds where stochastic training
   matters.
●​ Use ablations: remove one new component, vary one key assumption, and test whether the claimed
   improvement survives.

Metric choices
Task                   Primary evidence

Detection              Recall at a stated false-positive rate; precision, PR-AUC, per-class results and counts.

Operational triage     Alert volume, analyst capacity, detection delay and inference latency.

Robustness             Clean utility, valid attack success rate, eligible-set size and attacker budget.

                       Evidence support, task completion, retrieval recall, abstention, forbidden outcomes and false
LLM assistant
                       blocking.

                       Explicit threat model, privacy accounting if used, calibration, subgroup support and audit
Privacy and trust
                       records.

Estimate alert workload from the expected benign event volume multiplied by false-positive rate, plus detected
attacks. Explain the assumed prevalence; do not transplant precision from a balanced benchmark into a
low-prevalence production environment.

The experiment bundle
Save a README with a run sequence, dataset references and hashes, split manifests, environment versions,
configuration files, seeds, trained model where permitted, raw predictions, metric scripts and a findings report.
Keep source-sensitive data out of shared artifacts.

Final review question
Could another scholar reproduce the main conclusion without relying on hidden preprocessing, unstated attack
assumptions or manually selected examples? If not, fix the evidence before extending the model.




                                                                                                     AI for Cybersecurity | 17
<PARSED TEXT FOR PAGE: 18 / 20>
Revision and Readiness for the Examination
The syllabus specifies a 50 mark end semester examination
The questions below are revision prompts. They do not specify the university question pattern, mark allocation
or an additional graded assessment.

Unit wise practice questions
1. Unit 1: Design a security classification experiment with imbalanced labels. Explain the split, baseline,
    operating threshold and metrics, and identify two possible leakage paths.
2. Unit 2: Compare network and host IDS, static and dynamic malware analysis, and flow and sequence
    detection. Give one appropriate use case and limitation for each.
3. Unit 3: Define an attacker model. Distinguish evasion, poisoning, backdoors, extraction and inference, then
    design a valid evaluation of one defense.
4. Unit 4: Explain when Transformers, graphs, self-supervision, RL or federated learning are useful. Specify the
    baseline and operational constraint for one example.
5. Unit 5: Design a RAG-based SOC assistant. Explain retrieval evaluation, evidence-backed answers, injection
    risk, permission enforcement and tool-use controls.
6. Unit 6: Compare explanation, uncertainty, privacy, robustness and governance. Propose a
    critical-infrastructure use case and a research question with measurable objectives.

Use a consistent answer structure
Start with the definition and security objective. Explain the data and method, give a concrete example, then
discuss threat assumptions, evaluation and limitations. For design questions, connect the model to the
response workflow and the human decision.

Final revision sequence
●​ First session: rebuild a one-page concept map and the key distinctions without consulting notes.
●​ Second session: revisit the confusion-matrix example, thresholds, data splits, attack-success denominators
   and calibration.
●​ Third session: practice three design answers, including one classical detector, one adversarial evaluation
   and one LLM assistant.
●​ Fourth session: present the research proposal in 10 minutes, followed by questions about baselines,
   novelty and feasibility.

Personal readiness checklist
You are ready when you can explain the six units in your own words, reproduce the core labs, defend at least
one failed experiment, discuss eight papers critically, and propose one research problem with testable
objectives. Revisit a weak checkpoint rather than memorizing additional model names.

Weekly habits to retain
Keep concept notes short, use a worked example for every unfamiliar idea, and explain one experiment aloud
each week. End each explanation with what the evidence supports and what remains uncertain.




                                                                                             AI for Cybersecurity | 18
<PARSED TEXT FOR PAGE: 19 / 20>
Reading and Dataset Resources
Use primary sources and read with a specific question

Books specified in the syllabus
●​ Chio and Freeman, Machine Learning and Security, 2018. Use for the overall pipeline, security data and
   evaluation in Units 1 and 2.
●​ Saxe and Sanders, Malware Data Science, 2018. Use for malware feature analysis and detection in Unit 2.
●​ Stallings, Computer Security Principles and Practice. Use the edition available through your university for
   security fundamentals.
●​ Goodfellow, Bengio and Courville, Deep Learning, 2016. Use selected material on representations,
   optimization and sequence learning in Units 3 and 4.

Datasets and guidance
[R1] Canadian Institute for Cybersecurity, CICIDS2017. Flow CSVs and labeled capture information for the main
detector lab. Inspect attack distribution by day and dataset conditions; use as a historical benchmark, not proof
of current production coverage.
https://www.unb.ca/cic/datasets/ids-2017.html
[R2] Elastic EMBER repository. Prepared PE-file features and benchmark material for the malware side exercise.
Read label semantics, feature version and split definitions.
https://github.com/elastic/ember
[R3] NIST AI 100-2e2025, Adversarial Machine Learning A Taxonomy and Terminology of Attacks and
Mitigations. Use to classify attacks and specify capabilities.
https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-2e2025.pdf
[R4] NIST AI Risk Management Framework 1.0, 2023. Use the defined edition for governance mapping and
consult the official page for revision activity.
https://www.nist.gov/itl/ai-risk-management-framework
[R5] NIST IR 8596 Cyber AI Profile preliminary draft. Use as a research discussion reference and record draft
status when citing it.
https://csrc.nist.gov/pubs/ir/8596/iprd
[R6] OWASP 2025 LLM risk list. Use the explicit 2025 edition as an application-security checklist rather than
assuming it is the latest edition.
https://genai.owasp.org/llm-top-10/
[R7] OWASP Top 10 for Agentic Applications for 2026. Use to extend the review to agent permissions, actions
and connected components.
https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/




                                                                                           AI for Cybersecurity | 19
<PARSED TEXT FOR PAGE: 20 / 20>
Paper Reading Pathway
Read methods and evaluation before comparing results
[R8] Du et al DeepLog 2017
Unit 2: identify how log sequences are modeled and which normal-behavior assumptions support anomaly
detection.
https://www.cs.utah.edu/~lifeifei/papers/deeplog.pdf
[R9] Goodfellow et al Explaining and Harnessing Adversarial Examples 2014
Unit 3: understand gradient-based evasion, then analyze why validity constraints matter for security features.
https://arxiv.org/abs/1412.6572
[R10] Vaswani et al Attention Is All You Need 2017
Unit 4: understand attention, sequence representations and architectural choices before applying them to logs.
https://arxiv.org/abs/1706.03762
[R11] Kipf and Welling Semi Supervised Classification with Graph Convolutional Networks 2016
Unit 4: explain message passing and examine the graph construction and split assumptions needed for security
use.
https://arxiv.org/abs/1609.02907
[R12] McMahan et al Communication Efficient Learning of Deep Networks from Decentralized Data 2016
Unit 4: study aggregation, local updates and communication tradeoffs; distinguish decentralization from
privacy.
https://arxiv.org/abs/1602.05629
[R13] Lewis et al Retrieval Augmented Generation for Knowledge Intensive NLP Tasks 2020
Unit 5: separate retrieval and generation; identify which evaluation must be added for SOC evidence and
permissions.
https://arxiv.org/abs/2005.11401
[R14] Lundberg and Lee A Unified Approach to Interpreting Model Predictions 2017
Unit 6: study local attribution and its assumptions; avoid equating attribution with causation.
https://arxiv.org/abs/1705.07874
[R15] Abadi et al Deep Learning with Differential Privacy 2016
Unit 6: understand clipping, noise and privacy accounting, then examine the utility tradeoff.
https://arxiv.org/abs/1607.00133

Add recent research to the foundation
During Weeks 7 to 12, select three papers from the preceding two years in IEEE, ACM, USENIX, NDSS, NeurIPS,
ICML, ICLR, AAAI or IJCAI. Search for your chosen problem, verify venue and publication status, and prioritize
papers with explicit threat models, strong baselines and accessible artifacts. The syllabus also lists Barreno et al
The Security of Machine Learning and Biggio and Roli Wild Patterns as background surveys.




                                                                                              AI for Cybersecurity | 20