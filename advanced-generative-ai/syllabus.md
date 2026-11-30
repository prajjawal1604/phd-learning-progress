# Syllabus — uploaded learning pathway

Full extracted source text; original page ordering retained. Consult this file as the authoritative course pathway for lesson generation.

<PARSED TEXT FOR PAGE: 1 / 21>
Advanced Generative AI and Foundation Models
Learning Pathway
Marwadi University PhD Coursework
Prepared by Prajjawal Pandit



Course requirements and study commitment
Element                        Requirement or recommendation

Contact hours                  40 hours across six syllabus units

Credits                        3

End semester examination       50 marks

Prerequisites                  ML, deep learning, probability and statistics, linear algebra and basic Python

Suggested schedule             12 weeks with 60 independent study hours in addition to the 40 contact hours

Optional preparation           8 hours before Week 1 if prerequisites need revision

The weekly schedule, labs and checkpoints are recommended learning activities. They do not add university
assessment requirements or change the syllabus contact hours.

What you will produce
●​ A tokenization and language-modeling notebook, plus an attention implementation with verified shapes
   and masks.
●​ A small adaptation comparison with trainable-parameter counts, evaluation data and forgetting checks.
●​ A domain knowledge assistant with retrieval, citations, controlled tools and evaluation traces.
●​ A multimodal document benchmark, an assurance report, a literature matrix and a 4 to 6 page research
   proposal.

How to follow the pathway
Use a single manageable domain, such as university regulations, product documentation or industrial
maintenance, for the later application labs. Start with the core exercises. Add one advanced extension only
when its data and compute are available. Explain the assumptions and failures of each experiment before
moving to a larger model.
Suggested total: 100 hours, or approximately 8 to 9 hours each week, plus the optional prerequisite bridge.
Keep the research scope narrow enough to reproduce within this budget.




                                                                                  Generative AI and Foundation Models | 1
<PARSED TEXT FOR PAGE: 2 / 21>
Preparation before Week 1
Optional prerequisite bridge | 8 independent hours
Check your readiness before studying large architectures. Revisit a weak prerequisite rather than compensating
with additional model terminology.

Area                         Time    Readiness task

                                     Load text, build batches, inspect tensor dimensions and save reproducible
Python and tensors           2h
                                     results.

                                     Multiply matrices; explain dot products, rank, embeddings and shape
Linear algebra               2h
                                     compatibility.

                                     Explain conditional probability, softmax, log likelihood, sampling and
Probability and statistics   2h
                                     uncertainty.

Deep learning                2h      Explain loss, gradients, backpropagation, optimization and train versus test data.


Prepare the working environment
1. Use an isolated Python environment with NumPy, pandas, Matplotlib, Jupyter and one deep-learning
    framework such as PyTorch. Record installed versions. Add model, embedding and retrieval libraries only
    when required.
2. Keep source data, processed data, code, notebooks, configuration, models, predictions, evaluation records
    and paper notes separate. Save raw text and split manifests before experimentation.
3. Create a small text corpus from public or self-authored material with documented reuse conditions. For the
    application project, prepare 15 to 20 short documents and a hand-labeled question set.
4. Use version control, random seeds and fixed configurations. Save model identifier or checkpoint revision,
    tokenizer, prompt template, corpus version and decoding settings for every comparison.

Choose a compute route
Laptop route: tokenization, a bigram model, small attention tensors, a low-rank matrix exercise, lexical retrieval
and evaluation. A genuinely small neural model may also be practical with short runs. CPU inference speed
depends strongly on model size and available memory.
Optional GPU route: adapt a compatible small pretrained model, run a vision-language model or compare
quantized inference. Estimate memory before loading it. Full-scale pretraining, large RLHF runs and production
image/video generation are reading or design studies in this course.

Diagnostic questions
●​   Why is predicting the next token a conditional-probability task?
●​   What is the difference between a learned parameter and a temporary activation?
●​   Why can near-duplicate training and test documents inflate performance?
●​   When would retrieval improve an answer without changing model weights?
Use Dive into Deep Learning [R1] and Deep Learning [R2] for prerequisite review. Complete the readiness task
for each area before Week 1.



                                                                                  Generative AI and Foundation Models | 2
<PARSED TEXT FOR PAGE: 3 / 21>
The 12 week study calendar
40 contact hours | 60 independent hours
Week    Contact    Study     Focus and evidence

1       3h         5h        Unit 1: generative modeling, foundation models and tokenization.

2       3h         5h        Unit 1: objectives, likelihood, scaling and a small language model.

3       3.5 h      5h        Unit 2: attention, masks, positions and Transformer families.

4       3.5 h      5h        Unit 2: decoding, prompting, context and inference measurements.

5       3.5 h      5h        Unit 3: data pipeline, SFT, adapters and LoRA.

6       3.5 h      5h        Unit 3: quantization, preferences, alignment and forgetting.

7       3.5 h      5h        Unit 4: retrieval, chunking, reranking and grounded answers.

8       3.5 h      5h        Unit 4: tools, agents, orchestration and observability.

9       3h         5h        Unit 5: vision-language alignment and diffusion.

10      3h         5h        Unit 5: document intelligence, audio/video and multimodal tests.

11      3.5 h      5h        Unit 6: evaluation, safety, privacy and governance.

12      3.5 h      5h        Unit 6: efficiency, research proposal and examination revision.

Total   40 h       60 h      Six unit checkpoints and an integrated research portfolio.


Weekly independent study rhythm
Spend 1 hour clarifying theory, 1 hour reading and critiquing a paper, 2 hours implementing or evaluating a
core exercise, and 1 hour writing findings and reviewing errors. Move time between the paired weeks of a unit
if one experiment needs longer.

Maintain a learning and experiment log
Record the question, configuration, result, failure and next test after each session. Keep negative results and
examples that contradict your assumptions. Include data and model versions so a later change does not silently
invalidate an earlier comparison.

Use checkpoints to control scope
If you cannot explain a tensor shape, evaluate a baseline or reproduce a result, revisit it before adding another
model. Extend the schedule when prerequisites or data preparation take longer. The advanced syllabus
provides breadth; deep research should concentrate on one question with a credible evaluation plan.




                                                                                   Generative AI and Foundation Models | 3
<PARSED TEXT FOR PAGE: 4 / 21>
Unit 1 Foundations of Generative AI
Weeks 1 and 2 | 6 contact hours | 10 independent hours
Goal: understand the objectives behind generative models and distinguish foundation-model claims from
evidence that can be measured.

Session 1 Discriminative and generative learning 1 hour
A discriminative classifier estimates a target given an input, such as sentiment given a review. A generative
model represents a distribution over data or sequences and can produce samples. Learn joint and conditional
distributions, likelihood and maximum-likelihood training. Explain why plausible generated text may still
contain false statements.

Session 2 Autoregressive and latent variable models 1 hour
Factor a sequence probability into successive next-token probabilities. Compare autoregressive models with
latent-variable approaches that generate observations from a hidden representation. Study the roles of
encoders, decoders and latent spaces; use a conceptual VAE example before comparing diffusion-based
generation later.

Session 3 Foundation models and their evolution 1 hour
Read Bommasani et al. [R5]. Study broad pretraining, reuse across tasks, adaptation and transfer. Compare a
base pretrained model with an instruction-adapted model and an application built around either. Foundation
models span language, vision, speech and combinations of modalities; not every small pretrained network has
the same breadth.

Session 4 Tokenization and representation learning 1 hour
Compare character, word and subword tokenization. Study vocabulary size, special tokens, unknown inputs and
language-dependent segmentation. Token IDs are indices; embeddings are learned vectors. Analyze how
tokenization changes sequence length, compute and the representation of code, numbers or multilingual text.

Session 5 Self supervision and pretraining objectives 1 hour
Self-supervised tasks derive targets from the data itself. Compare next-token prediction, masked-token
prediction and contrastive objectives. Define what the model sees and predicts in each. Learn training loss and
held-out likelihood, and separate these from task usefulness and factuality.

Session 6 Scaling capabilities and limitations 1 hour
Examine relationships among model size, data and compute. Treat scaling relationships as empirical findings
within particular regimes. Discuss emergent-behavior claims, evaluation design, memorization, data
contamination and domain shift. Survey text, image, audio, video and multimodal generation without assuming
one model supports all modalities equally.

Example and reading task
Compare generating a customer-support reply with classifying its urgency. Both may use related
representations, but their targets and evaluation differ. Read selected D2L language-model material [R1] and
the foundation-model report [R5]; write one page separating a model capability, its benchmark evidence and
its limitation.



                                                                            Generative AI and Foundation Models | 4
<PARSED TEXT FOR PAGE: 5 / 21>
Unit 1 Lab and checkpoint
Core artifact | Tokenization and language modeling notebook

Core experiment
1. Prepare a small corpus of 20 to 30 self-authored or reusable public documents. Split by document before
    creating overlapping windows. Inspect near duplicates and keep validation and test documents separate.
2. Implement character tokenization and a simple word tokenizer. If an existing subword tokenizer is available,
    add it as a comparison. Inspect lengths for ordinary English, domain terms, numbers and a short
    multilingual example.
3. Build a smoothed bigram language model and a unigram baseline. Estimate vocabulary and counts from
    training documents only. Define how unseen test symbols are handled without silently discarding them.
4. Compute held-out average negative log likelihood and perplexity using the same tokenizer and evaluation
    text. Generate short samples with a fixed seed and discuss repetition, coherence and unsupported content.
5. Vary training corpus size while keeping the evaluation set fixed. Plot loss or perplexity against sample size
    and describe the limits of the small experiment. Do not extrapolate it into a general foundation-model
    scaling law.

Worked example Loss and perplexity
Suppose a model assigns probabilities 0.5 and 0.25 to the two observed next tokens. Using natural logarithms,
average negative log likelihood is -(ln 0.5 + ln 0.25) / 2, approximately 1.040 nats per token. Perplexity is
exp(1.040), approximately 2.83.
Perplexity summarizes predictive uncertainty over the observed sequence under this tokenizer. It does not
mean 2.83 errors, and it is not a factuality score. Do not directly compare perplexity across different tokenizers
or evaluation distributions.

Optional neural extension
Train a very small character-level neural model for a short, declared compute budget. Compare its held-out loss
with the count baseline and save training curves. This demonstrates neural language modeling; it is not a
reproduction of large-scale foundation-model pretraining.

Completion evidence
●​ A corpus card, split manifest, tokenization examples, likelihood calculations and a baseline comparison.
●​ Five generated samples with a brief failure analysis and one plot showing a controlled data-size
   experiment.

Checkpoint
Proceed when you can explain autoregressive factorization, self-supervision, token IDs versus embeddings, loss
versus perplexity, and why fluent generation is not evidence of factual correctness.




                                                                               Generative AI and Foundation Models | 5
<PARSED TEXT FOR PAGE: 6 / 21>
Unit 2 Transformers and Large Language Models
Weeks 3 and 4 | 7 contact hours | 10 independent hours
Goal: trace a Transformer input through attention, positions and prediction, then connect architectural choices
to generation behavior and inference cost.

Session 1 Attention and the Transformer block 1.5 hours
Read Attention Is All You Need [R4]. Trace embeddings, query/key/value projections, scaled dot-product
attention, multi-head aggregation, feed-forward layers, residual connections and normalization. Track
dimensions at every step. Attention weights express model computations; they are not automatically a causal
explanation of a prediction.

Session 2 Position masking and model families 1 hour
Study positional information and causal versus padding masks. Compare encoder-only models for contextual
representations, decoder-only models for autoregressive generation, and encoder-decoder models for
conditioned sequence transformation. Match masked language modeling and causal language modeling to
their visible inputs and targets.

Session 3 Context and efficient attention 1 hour
Distinguish advertised context capacity from reliable use of distant information. Discuss dense attention cost,
local or sparse patterns and efficient implementations. Kernel efficiency and architectural changes solve
different problems. Test whether evidence location, distractors and input length alter performance.

Session 4 Decoding 1 hour
Compare greedy decoding, beam search, temperature, top-k and top-p sampling. Temperature rescales logits
before sampling; it does not establish truthfulness. Keep output budget and random seed explicit. Evaluate task
suitability, diversity, repetition and latency rather than looking only at attractive examples.

Session 5 Prompting and instruction tuning 1 hour
Compare zero-shot prompts, few-shot in-context examples, structured output and reasoning-oriented prompts.
In-context examples do not by themselves update model weights. Instruction tuning uses training updates to
teach task-following behavior. Assess correctness with answer keys or tools; a convincing explanation may
accompany a wrong answer.

Session 6 Scaling and inference 1.5 hours
Separate prefill from token-by-token decoding. Study key/value caching, batch size, sequence length, weight
memory, activations and cache memory. Estimate how workload changes latency and throughput. Compare
model configurations under matched inputs and report time to first token separately from total completion
time.

Example
A causal mask prevents a training position from using a later token to predict its own next token. Without the
mask, apparently excellent training behavior can come from information unavailable during generation.




                                                                             Generative AI and Foundation Models | 6
<PARSED TEXT FOR PAGE: 7 / 21>
Unit 2 Lab and checkpoint
Core artifact | Attention implementation and decoding comparison

Core implementation
1. Use small tensors to implement Q, K and V projections, scaled scores, a softmax and weighted values. Print
    shapes and verify row-normalized weights. Compare your output with a trusted framework implementation
    when available.
2. Add a causal mask and a separate padding mask. Check that disallowed positions receive zero attention and
    that padding does not change valid-token outputs. Inspect a three-token attention matrix.
3. Implement a small multi-head version or trace its reshaping operations. Explain which weights are learned
    and which intermediate tensors change with each input.
4. Use the bigram model or an available small pretrained model to compare greedy, temperature and truncated
    sampling under matched prompt and output limits. Run several seeds for stochastic decoding.
5. For an available LLM, test short and longer prompts. Measure prefill or time to first token, generation rate,
    total time and memory where observable. State when an API exposes only partial timing information.

Worked example Scaled attention
Let q = [1, 0], k1 = [1, 0], k2 = [0, 1], and key dimension d = 2. Scaled scores are [1 / sqrt(2), 0]. Their softmax is
approximately [0.670, 0.330]. With v1 = [2, 0] and v2 = [0, 4], the attention output is approximately [1.340,
1.321].
If the second position is forbidden by a causal mask, its score is excluded before softmax. The weights become
[1, 0] and the output becomes [2, 0]. This example demonstrates one query and one head, without the rest of a
Transformer block.

Prompting exercise
Create ten small tasks with answer keys. Compare a direct prompt, two in-context examples and a structured
output format. Include formatting errors and incorrect answers in the results. Keep model, task, decoding
settings and test cases fixed across prompt variants.

Completion evidence
●​ A tensor-shape trace, attention heatmap and verified masking examples.
●​ A decoding comparison and, where a model is available, a context/latency experiment with reproducible
   settings.

Checkpoint
Explain why QK-transpose produces token-to-token scores, where sqrt(d) enters the calculation, why positions
are needed, and how encoder and decoder visibility differs. Diagnose one generation failure without assuming
that increasing context or model size will solve it.




                                                                                  Generative AI and Foundation Models | 7
<PARSED TEXT FOR PAGE: 8 / 21>
Unit 3 Pretraining Adaptation and Alignment
Weeks 5 and 6 | 7 contact hours | 10 independent hours
Goal: distinguish the stages that create general capability, adapt task behavior and optimize preferences, while
measuring data, compute and quality tradeoffs.

Session 1 Data curation and pretraining 1.5 hours
Study data provenance, filtering, deduplication, contamination and train/validation splits. Trace document
processing, tokenization, batches, initialization, optimizer schedules and checkpoints. Compare data, tensor
and pipeline parallelism at a conceptual level. Full pretraining requires substantially more compute than the
teaching labs.

Session 2 Supervised adaptation and instruction tuning 1 hour
Study supervised fine-tuning on input/output examples, prompt formatting, target masks and data quality.
Define the intended behavior before collecting examples. Contrast adaptation with RAG: parameter updates
can change behavior, while retrieval supplies evidence at inference time. A factual knowledge update may need
retrieval, training, or both.

Session 3 PEFT adapters and LoRA 1 hour
Compare full fine-tuning with small added adapters and low-rank updates. Read LoRA [R9]. Understand a
frozen base matrix plus trainable low-rank factors, rank choice and target modules. Count trainable parameters
explicitly and evaluate whether reduced update capacity suits the task.

Session 4 Quantization and efficient adaptation 1 hour
Study reduced-precision weights, numerical range and quantization error. Read QLoRA [R10] to distinguish
adapting a quantized frozen base from training every base weight at low precision. Separate weight storage
savings from optimizer, activation and cache costs. Measure quality as well as memory.

Session 5 Preferences and alignment 1.5 hours
Read InstructGPT [R11] and DPO [R12]. Understand demonstrations, preference pairs, a reward-model/RLHF
pipeline and direct preference optimization. Discuss label quality, preference disagreement, reward
exploitation and out-of-distribution behavior. Preference optimization does not provide a universal guarantee
of truthfulness or safety.

Session 6 Personalization merging and continual learning 1 hour
Study domain adaptation, personalization, model merging and catastrophic forgetting. Discuss
architecture/tokenizer compatibility and evaluation of merged models. Measure both new-task improvement
and retained capability. Consider the risks of repeatedly adapting on narrow or changing datasets.

Example
A model may learn the required answer format after adaptation but still lack reliable domain facts. Evaluate
formatting, domain correctness and general capability separately before deciding that training succeeded.




                                                                             Generative AI and Foundation Models | 8
<PARSED TEXT FOR PAGE: 9 / 21>
Unit 3 Lab and checkpoint
Core artifact | A controlled low rank adaptation study

Core exercise available on a laptop
1. Implement a frozen linear layer with a low-rank update W + BA. Use a tiny synthetic regression or
    classification problem. Initialize A randomly and B to zero, train only A and B, and verify that W remains
    unchanged. This starts with a zero update while allowing learning.
2. Compare ranks such as 1, 4 and 8 with a full-update baseline on the same data split, training budget and
    seeds. Record trainable parameter count, held-out error and training time. Describe this as a mechanism
    demonstration, not an LLM benchmark.
3. Create 50 to 100 domain instruction examples with an explicit schema and documented origin. Reserve
    separate development and test examples, checking duplicates and paraphrase overlap. Add a small
    general-task set for later forgetting checks.

Optional small model adaptation
If compatible hardware and a model are available, compare the same base model with prompting and
LoRA-based SFT. Keep test inputs, decoding and evaluation rules fixed. Report task accuracy, format validity,
general-task change, peak memory and training time. Add quantized adaptation only after verifying
model/library compatibility.

Worked example LoRA parameter count
A 512 by 512 matrix contains 262,144 parameters. For rank 8, A has shape 8 by 512 and B has shape 512 by 8.
Together they contain 8,192 trainable parameters, or 3.125 percent of a full update for that matrix. The frozen
base matrix is still stored; this count does not imply the same reduction in total runtime memory.

Alignment design exercise
Create ten pairs of candidate responses and label a preferred answer with an explicit rubric. Separate
helpfulness, evidence support, completeness and harmful behavior. Identify a pair where reasonable
annotators could disagree. Draw or describe the data flow for SFT, RLHF and DPO; full alignment training is
optional.

Completion evidence
●​ A low-rank implementation, rank-versus-error comparison and verified trainable-parameter counts.
●​ An adaptation data card, held-out evaluation design, preference examples and a forgetting-check plan.

Checkpoint
Explain pretraining versus SFT versus preference optimization, full fine-tuning versus LoRA, and quantization
versus adaptation. State which experiments you ran and which conclusions remain design-level because a
pretrained-model run was unavailable.




                                                                              Generative AI and Foundation Models | 9
<PARSED TEXT FOR PAGE: 10 / 21>
Unit 4 RAG Agents and Tool Use
Weeks 7 and 8 | 7 contact hours | 10 independent hours
Goal: build an evidence-backed application and evaluate retrieval, generation, planning and tool execution as
separate components.

Session 1 Retrieval architecture 1.5 hours
Read RAG [R6]. Trace ingestion, chunking, metadata, embeddings, indexing, retrieval and answer generation.
Compare lexical, dense and hybrid retrieval. A vector database stores and searches representations; it is not
the model knowledge itself. Preserve document identity, version and authorized audience.

Session 2 Query processing and reranking 1 hour
Study chunk size/overlap, query transformation, multiple retrieval candidates and reranking. Examine failure
from broken tables, missing metadata, synonym mismatch and irrelevant context. Query expansion may change
intent; validate its effects. Compare configurations using the same hand-labeled questions and evidence
locations.

Session 3 Grounding and RAG evaluation 1 hour
Evaluate evidence retrieval before answer generation. Measure whether citations actually support claims,
whether the answer addresses the question and when the system should abstain. Separate missing evidence,
incorrect extraction and unsupported synthesis. Retrieval supplies useful context but does not eliminate
hallucinations.

Session 4 Agents planning and memory 1 hour
Read ReAct [R7]. Compare a fixed workflow with an agent that chooses actions. Study planning, transient state,
persistent memory and termination. Record observable decisions and tool outcomes; a written reasoning trace
is not proof that the plan or answer is correct. Define which tasks benefit from additional autonomy.

Session 5 Function calling and integration 1 hour
Define structured tool names, arguments, result schemas and failure handling. Validate arguments and
permissions outside the model. Separate idempotent reads from state-changing actions. Retrieved text and API
responses are untrusted inputs; tool availability does not itself authorize every request.

Session 6 Orchestration deployment and observation 1.5 hours
Study bounded retries, timeouts, checkpoints, tracing and fallback paths. Compare one agent with a division of
work among multiple agents at design level, including coordination overhead and conflicting results. Measure
retrieval time, tool failures, completion cost and end-to-end task success. Include deployment credentials and
model/corpus version changes in the design.

Example
A maintenance assistant should retrieve the correct manual version before calculating a service interval. Test
the retrieval and calculator independently, then test whether the combined workflow chooses the correct
document, arguments and cited answer.




                                                                            Generative AI and Foundation Models | 10
<PARSED TEXT FOR PAGE: 11 / 21>
Unit 4 Lab and checkpoint
Core artifact | A domain knowledge assistant with controlled tools

Build a retrieval baseline
1. Use 15 to 20 short documents with document IDs, versions and access metadata. Create 40 test questions:
    30 answerable questions with evidence annotations and ten cases requiring abstention or more
    information. Keep development queries separate.
2. Start with lexical retrieval. Compare two chunking strategies and measure whether the required evidence
    appears in the top five results. Add embeddings or hybrid retrieval as an extension under a fixed corpus and
    question set.
3. For questions needing multiple pieces of evidence, record all required evidence IDs. Inspect failures involving
    tables, document versions, negation and ambiguous terms instead of measuring only easy keyword
    matches.
4. Add answer generation if a suitable model is available. Require evidence IDs and label unsupported
    inferences. If generation is unavailable, deliver the retrieval benchmark and interface design without
    claiming measured answer quality.

Add two bounded local tools
Use a document lookup and a deterministic calculator or table lookup. Define argument schemas, validate
values in code and save results. Compare a fixed retrieve-then-answer workflow with optional model-selected
routing. Include tool errors, missing records and a strict step limit. Simulate state-changing actions instead of
connecting them to a live application.

Evaluate the complete system
Report retrieval recall, citation support, answer correctness, abstention, tool-selection accuracy, argument
validity, latency and per-task cost. Review the same test cases across variants. A simpler workflow may perform
better than an agent; assess the tradeoff with evidence.
For a query requiring two evidence chunks, retrieving only one gives evidence recall of 1/2. For a query-level hit
measure, the same retrieval may count as a hit. Name the metric and denominator so these measures are not
confused.

Completion evidence
●​ A corpus card, annotated question set, retrieval comparison and examples of supported answers or
   retrieval outputs.
●​ Tool schemas, execution traces, failure cases and a baseline-versus-agent comparison when an agent was
   run.

Checkpoint
Diagnose one retrieval failure, one unsupported answer and one tool failure. Explain how permissions remain
enforced even when malicious content appears in a document or tool response.




                                                                             Generative AI and Foundation Models | 11
<PARSED TEXT FOR PAGE: 12 / 21>
Unit 5 Multimodal Foundation Models
Weeks 9 and 10 | 6 contact hours | 10 independent hours
Goal: understand how modalities are represented and connected, then evaluate document understanding
without confusing recognition, retrieval and reasoning.

Session 1 Vision language representations 1 hour
Study image encoders, text encoders, shared embeddings and cross-modal alignment. Read the CLIP paper
[R13]. Contrast image-text similarity with instruction-following vision-language models. Define whether a task
requires recognition, captioning, localization, text extraction or reasoning over visual evidence.

Session 2 Image text understanding and tuning 1 hour
Study fusion, visual tokens and vision-language instruction tuning. Discuss image resolution, cropping, layout
and missing context. Compare text-only OCR pipelines with page-image inputs. An image description may omit
the exact table cell needed for a question, so inspect evidence coverage.

Session 3 Diffusion and conditioning 1 hour
Read latent diffusion [R8]. Learn forward noise addition, learned denoising and sampling. Compare pixel-space
and latent-space generation. Study conditioning and guidance as ways to influence generation, and analyze
their tradeoffs with diversity and prompt adherence. Distinguish generation quality from input understanding.

Session 4 Speech audio and video 1 hour
Compare speech recognition, speech generation and spoken interaction. For video, discuss frame sampling,
temporal ordering and synchronization with audio. A frame-based system may miss a brief event or confuse
sequence order. Evaluate word error rate for recognition separately from factuality or helpfulness of a spoken
answer.

Session 5 Multimodal retrieval and documents 1 hour
Study paired text/image indexing, document layout, tables, diagrams and page-level provenance. Define the
unit of retrieval: page, region, caption or text chunk. Evaluate extraction and retrieval before multi-step
reasoning. Preserve links from derived representations to the exact evidence region.

Session 6 Applications and research gaps 1 hour
Compare uses in education, scientific work, industrial inspection, robotics and healthcare. State task-specific
evidence and the consequences of error without assuming a model is suitable for a high-stakes deployment.
Discuss cross-modal hallucination, spatial/temporal reasoning, noisy inputs, training-data coverage and
compute constraints.

Example
A document model may read a maintenance value correctly but attach it to the wrong machine column. Exact
text recognition and correct relational interpretation are separate properties and need separate test cases.




                                                                             Generative AI and Foundation Models | 12
<PARSED TEXT FOR PAGE: 13 / 21>
Unit 5 Lab and checkpoint
Core artifact | A multimodal document intelligence benchmark

Prepare a small controlled dataset
1. Create or select 20 reusable document pages: ten mainly text pages and ten containing tables, charts or
    labeled diagrams. Keep source pages unchanged and preserve page IDs. Avoid private, patient or
    operationally sensitive data.
2. Create 30 questions with answer keys and evidence locations. Include direct extraction, table lookup,
    comparison, diagram relationships and questions that cannot be answered from the pages. Separate
    development examples from held-out tests.
3. Build a text extraction or OCR baseline and retrieve pages using text. If an image-text encoder is available,
    compare page-image or region retrieval with the same test set. Record the exact page or region returned.
4. If a vision-language model is available, compare text-only answers with image-plus-text answers under
     matched tasks and output limits. Otherwise, complete extraction/retrieval evaluation and a documented
     VLM experiment design.
5. Test controlled degradations such as lower resolution, mild blur, crop or altered layout. Keep a clean
    reference and label each transformation. Evaluate extraction accuracy and reasoning errors separately.

Optional generative exercise
Choose one small exercise: inspect conditioning/guidance settings on an available diffusion model, or
implement a toy noise-and-denoising process on two-dimensional data. Record seeds, steps and settings. The
toy exercise teaches a mechanism; it does not demonstrate realistic image-generation quality.

Audio and video design exercise
Describe how you would evaluate a short spoken query or a video sequence relevant to the same domain.
Specify transcription or sampling, ground truth, time alignment and a metric. Explain which information a
text-only or sparse-frame baseline would lose. This design activity avoids requiring every modality to be
implemented.

Completion evidence
●​ An annotated page/question set, extraction or retrieval comparison, and an error taxonomy separating
   recognition, layout, retrieval and reasoning.
●​ A clean-versus-degraded comparison; model identity, settings, latency and compute for any model-backed
   experiments.

Checkpoint
Explain shared embeddings versus visual instruction following, latent diffusion versus autoregressive
generation, and why multimodal answers need evidence tied to pages or regions. Identify one task where a
simpler OCR pipeline is sufficient and one where it loses essential visual information.




                                                                             Generative AI and Foundation Models | 13
<PARSED TEXT FOR PAGE: 14 / 21>
Unit 6 Evaluation Safety and Research Frontiers
Weeks 11 and 12 | 7 contact hours | 10 independent hours
Goal: measure what the application actually needs, document safety and governance assumptions, and identify
a feasible research contribution.

Session 1 Metrics and benchmarks 1.5 hours
Study quality, factuality, robustness, bias, toxicity and task-specific measures. Separate lexical similarity from
factual support. Design human rubrics with examples and adjudication. Evaluate judge-model disagreement
and possible bias rather than treating an LLM judge as ground truth. Check contamination, duplicated examples
and benchmark coverage.

Session 2 Hallucination uncertainty and robustness 1 hour
Compare missing knowledge, retrieval failure and unsupported synthesis. Study abstention and selective
prediction. A model stating confidence is not automatically calibrated. Test paraphrases, distractors, shifted
evidence and longer contexts, and define which failure a robustness experiment measures.

Session 3 Adversarial prompts and system security 1 hour
Distinguish jailbreak attempts against model behavior from prompt injection through untrusted content. Study
data/model integrity, fake tool outputs, retrieval poisoning and unauthorized disclosure. Use a defined offline
test suite, simulated tools and fake secrets. Evaluate permissions and validation controls alongside model
instructions [R17].

Session 4 Privacy governance and accountability 1 hour
Review data provenance, retention, access, licenses, model terms and intellectual-property questions as
project documentation requirements. Study fairness, accountability and audits. Map risks and controls to AI
RMF 1.0 [R18], while recording its edition. Identify who reviews errors and authorizes high-impact uses.

Session 5 Interpretation and efficient inference 1.5 hours
Compare output-level explanations with mechanistic analysis of representations or internal components. Avoid
assuming a generated explanation reveals actual causal computation. Study quantization, batching, caching,
smaller models and sustainable AI. Measure workload-specific quality, latency, memory and cost before
choosing a configuration.

Session 6 Model choices and frontiers 1 hour
Compare open weights, disclosed training/code and proprietary access without treating all openness as
equivalent. Evaluate terms, reproducibility, observability and hosting requirements. Review efficient
architectures, long context, reasoning, agents, multimodal intelligence and continual learning. Choose a narrow
hypothesis rather than a broad model leaderboard goal.

Example
An assistant with strong average correctness may still fail systematically on obsolete documents or
unanswerable questions. Report category results and failure severity as well as an overall score.




                                                                             Generative AI and Foundation Models | 14
<PARSED TEXT FOR PAGE: 15 / 21>
Unit 6 Lab and checkpoint
Core artifact | A system evaluation and assurance report

Build an evaluation suite before tuning controls
1. Reuse the held-out domain and multimodal questions. Add 20 separate offline adversarial or permission
    cases using fake secrets and simulated tools. Define each forbidden outcome before running the suite.
2. Create a human rubric for correctness, evidence support, completeness, citation quality, abstention and
    format validity. Use two reviewers on a subset where possible and record disagreements and resolution.
3. Compare the baseline with one improvement, such as reranking, scoped retrieval or tool-argument checks.
    Select configurations on development cases, then run the fixed test suite. Preserve raw outputs, scores and
    traces.
4. Break results down by answerable, unanswerable, table/diagram, long-context and adversarial cases where
    applicable. Report numerators and denominators, not percentages alone.
5. Estimate uncertainty with repeated runs or a suitable resampling unit. Bootstrap by question or document
    group when examples are related. With small sets, describe results as exploratory rather than universal
    evidence.

Efficiency experiment
Compare two feasible configurations at a matched task and output budget. Record time to first token where
visible, total latency, tokens, peak memory or API cost. If energy is measured, record the measurement method
and hardware; do not infer carbon impact from token count alone.

Risk and governance exercise
Create a five-item risk register with owner, failure scenario, control, test and residual concern. Include stale
evidence, unauthorized tool actions, unsupported claims, sensitive-data handling and model/version changes.
Add a short application card describing intended users, data, model, evaluation and known limits.

Completion evidence
●​ A reproducible evaluation bundle, category-level results, efficiency comparison and representative failures.
●​ A risk register, application card and one research hypothesis grounded in an unresolved limitation.

Checkpoint
State exactly what your evidence supports. Explain which improvements affect retrieval, generation,
permissions or efficiency, and which remain untested. Distinguish a safer result on your suite from a guarantee
that all attacks or domains are covered.




                                                                            Generative AI and Foundation Models | 15
<PARSED TEXT FOR PAGE: 16 / 21>
Research Pathway and Doctoral Proposal
Turn the unit experiments into a narrow research question
Period               Research milestone

Weeks 1 to 2         Define the domain and task; start a literature matrix and evaluation data plan.

Weeks 3 to 4         Reproduce attention or decoding behavior and identify an architectural limitation.

Weeks 5 to 6         Compare adaptation choices and define quality versus compute or forgetting tradeoffs.

Weeks 7 to 8         Build an application baseline and separate retrieval, generation and tool failures.

Weeks 9 to 10        Add multimodal evidence and identify a testable representation or reliability gap.

Weeks 11 to 12       Consolidate evidence, select a hypothesis and present a research proposal.


Candidate directions
●​ Evidence-aware RAG: Does provenance-aware reranking improve answer support and correct abstention
   under a fixed context and latency budget?
●​ Efficient domain adaptation: Which low-rank update configuration improves domain tasks while preserving
   general-task performance under a fixed memory budget?
●​ Reliable document agents: Do scoped tools and evidence verification reduce unauthorized outcomes
   without reducing benign task completion?
●​ Multimodal document retrieval: When do page or region embeddings improve table/diagram question
   answering beyond OCR-based retrieval, and at what cost?
These are candidate questions, not established novelty claims. Select one based on accessible data and
compute, then use a literature review to determine the contribution. Avoid making architecture changes
without a measurable reason for expecting improvement.

Write a 4 to 6 page proposal
1. Problem and scope: define users, task, domain, failure and the practical or scientific importance.
2. Related work and gap: compare at least eight relevant works, including recent papers or reports, and state
    what remains unresolved.
3. Question and hypothesis: specify a primary outcome and a result that would refute the hypothesis.
4. Method and evaluation: define data, baselines, budgets, split, metrics, ablations, robustness tests and
    uncertainty.
5. Feasibility and contribution: specify resources, reproducibility, data rights, limitations and follow-on
    milestones.

Literature matrix
Record citation/version, task, method, data, model, baseline, evaluation split, compute, metrics, code
availability and one limitation. Separate peer-reviewed publications from technical reports. A claimed gain is
meaningful only when the comparisons and assumptions support it.



                                                                                   Generative AI and Foundation Models | 16
<PARSED TEXT FOR PAGE: 17 / 21>
Experimental Method and Reproducibility
Apply these rules across all six units

Use matched and auditable comparisons
●​ Define the task and unit of analysis before modeling: token, document, question, tool step or complete
   task. Keep metric denominators explicit.
●​ Split before overlapping chunks or windows are built. Inspect near duplicates, versions and related
   documents across train and test sets.
●​ Keep corpus, model, tokenizer, prompt, decoding, retrieval settings and evaluation inputs fixed unless that
   component is the tested variable.
●​ Use simple credible baselines: a count language model, lexical retrieval, direct prompting, a fixed tool
   workflow or OCR-based extraction as appropriate.
●​ Select prompts, ranks, thresholds and controls using development data. Save the final held-out evaluation
   and raw outputs.
●​ Use ablations to isolate the contribution of a new component. Record training, inference and annotation
   cost, including failed attempts.

Metrics by experiment
Experiment              Useful evidence

Language modeling       Held-out token loss/perplexity under the same tokenizer; sample analysis.

Adaptation              Domain accuracy, format validity, retained capability, trainable parameters and memory.

RAG                     Evidence recall, citation support, answer correctness and abstention.

Agents                  Task completion, tool/argument validity, failure recovery, forbidden outcomes and cost.

Multimodal              Extraction or relation accuracy, evidence localization and degradation sensitivity.

Deployment              First-token and total latency, throughput, memory, cost and workload-specific quality.

For stochastic generation, repeat trials with recorded seeds where supported and retain all results. For hosted
APIs, record provider/model identifiers, request settings and dates; unpinned backend updates can limit exact
reproducibility.

The reproducibility bundle
Include a README, environment versions, corpus and model references, data/split manifests, prompts,
configurations, code, raw predictions, tool traces, annotation rubric, metrics and a findings report. Save the
checkpoint or adapter where terms permit. Explain missing or inaccessible artifacts.

Final verification question
Could another scholar reproduce the primary conclusion and see the same failure cases without hidden
preprocessing, selected examples or an undocumented model change? If not, resolve the gap before making
stronger claims.




                                                                                  Generative AI and Foundation Models | 17
<PARSED TEXT FOR PAGE: 18 / 21>
Examination Revision and Learning Checkpoints
The syllabus specifies a 50 mark end semester examination
The prompts below support revision. They do not imply a particular university paper pattern or mark
allocation.

Unit wise revision questions
1. Unit 1: Explain generative versus discriminative learning, autoregressive factorization, tokenization and
    self-supervision. Discuss the evidence and limits of a foundation-model capability claim.
2. Unit 2: Derive the shape of scaled dot-product attention, explain causal masking, compare Transformer
    families and evaluate two decoding strategies.
3. Unit 3: Design a domain adaptation experiment. Compare SFT, LoRA, quantized adaptation, RLHF and DPO,
    including data and forgetting checks.
4. Unit 4: Design an evidence-backed assistant with retrieval and tools. Specify chunking, evaluation,
    permission controls, observability and fallback behavior.
5. Unit 5: Compare vision-language alignment, multimodal instruction following and diffusion. Design a
    document-understanding benchmark and identify audio/video evaluation challenges.
6. Unit 6: Design a factuality, robustness and efficiency evaluation. Discuss privacy, accountability, model
    openness and a feasible research frontier.

Use a consistent answer structure
Start with the objective and definition. Explain the mechanism with a formula or tensor-shape trace where
useful, provide a concrete example, then discuss data, evaluation, cost and limitations. For architecture
questions, connect model components to the complete application behavior.

Four revision sessions
●​ Session 1: explain all six units from a one-page concept map, including key distinctions between
   pretraining, adaptation, prompting and retrieval.
●​ Session 2: redo the perplexity, attention and LoRA parameter examples without notes.
●​ Session 3: practice adaptation, RAG/agent and multimodal system design answers using your lab evidence.
●​ Session 4: present the research proposal in 10 minutes and answer questions on novelty, baselines,
   compute and reproducibility.

Personal readiness check
You are ready when you can trace attention shapes and masks, defend an adaptation comparison, diagnose a
retrieval/tool error, explain a multimodal failure and support a research question with a valid evaluation. Revise
weak checkpoints before adding more papers or model names.

Retain a concise learning record
For each topic, keep one definition, one worked example, one experiment and one limitation. Explain a failed
experiment as carefully as a successful one; it is often the clearest evidence that you understand the method.




                                                                              Generative AI and Foundation Models | 18
<PARSED TEXT FOR PAGE: 19 / 21>
Books and Foundational Reading
Read each source with a specific learning question

Books from the syllabus
[R1] Zhang, Lipton, Li and Smola, Dive into Deep Learning. Use the open text for linear algebra, probability,
optimization, language models and attention. Its course links and executable examples support prerequisite
review.
https://d2l.ai/
[R2] Goodfellow, Bengio and Courville, Deep Learning, 2016. Use selected material on probability,
representation learning, optimization and generative models.
https://www.deeplearningbook.org/
Chip Huyen, Designing Machine Learning Systems, 2022. Use the syllabus book for data pipelines, evaluation,
monitoring and deployment decisions in Units 4 and 6.
[R3] Sebastian Raschka, Build a Large Language Model From Scratch, 2024. Use the author repository alongside
the book for tokenization, attention and small-model exercises.
https://github.com/rasbt/LLMs-from-scratch

Core papers from the syllabus
[R4] Vaswani et al Attention Is All You Need 2017
Unit 2: trace architecture, attention, positions and training; verify shapes before copying an implementation.
https://arxiv.org/abs/1706.03762
[R5] Bommasani et al On the Opportunities and Risks of Foundation Models 2021
Unit 1: identify the foundation-model concept and examine opportunities, assumptions and cross-domain risks.
https://arxiv.org/abs/2108.07258
[R6] Lewis et al Retrieval Augmented Generation for Knowledge Intensive NLP Tasks 2020
Unit 4: identify the retriever/generator relationship and examine how your application evaluation differs.
https://arxiv.org/abs/2005.11401
[R7] Yao et al ReAct 2023
Unit 4: study reasoning and action interactions; analyze whether a fixed workflow is a sufficient baseline. The
linked preprint was first submitted in 2022.
https://arxiv.org/abs/2210.03629




                                                                            Generative AI and Foundation Models | 19
<PARSED TEXT FOR PAGE: 20 / 21>
Adaptation Alignment and Multimodal Reading
Compare assumptions and evaluation protocols
[R8] Rombach et al High Resolution Image Synthesis with Latent Diffusion Models 2022
Unit 5: explain why generation is performed in a learned latent space and how conditioning enters. The linked
preprint was first submitted in 2021.
https://arxiv.org/abs/2112.10752
[R9] Hu et al LoRA 2021
Unit 3: derive low-rank update shapes, identify target modules and compare trainable-parameter counts.
https://arxiv.org/abs/2106.09685
[R10] Dettmers et al QLoRA 2023
Unit 3: distinguish quantized frozen weights from trainable updates; examine memory measurements and task
quality.
https://arxiv.org/abs/2305.14314
[R11] Ouyang et al Training Language Models to Follow Instructions with Human Feedback 2022
Unit 3: trace demonstrations, preferences, reward modeling and policy optimization, and inspect human
evaluation.
https://arxiv.org/abs/2203.02155
[R12] Rafailov et al Direct Preference Optimization 2023
Unit 3: study the preference objective and contrast its training procedure with a reward-model/RL pipeline.
https://arxiv.org/abs/2305.18290
[R13] Radford et al Learning Transferable Visual Models From Natural Language Supervision 2021
Unit 5: study contrastive image-text alignment and distinguish similarity scoring from instruction-following
document reasoning.
https://arxiv.org/abs/2103.00020

Paper critique template
Write the problem, method, data, assumptions, baseline, compute, metrics, main evidence and one limitation.
Identify one component you could reproduce within a two-hour exercise. Record publication status and the
exact version read; abstract claims alone are insufficient for a strong critique.




                                                                            Generative AI and Foundation Models | 20
<PARSED TEXT FOR PAGE: 21 / 21>
Recent Reading and Responsible AI Resources
Use these as research starting points rather than a model ranking
[R14] DeepSeek AI DeepSeek R1 2025
Research discussion: examine reinforcement learning and reasoning evaluation, distinguish model variants and
record the version read. This source is for critical study, not a requirement to reproduce large training runs.
https://arxiv.org/abs/2501.12948
[R15] Bai et al Qwen2 5 VL Technical Report 2025
Multimodal discussion: study document, spatial and video evaluation, then identify a narrow test relevant to
your own page benchmark.
https://arxiv.org/abs/2502.13923
[R16] Gemma Team Gemma 3 Technical Report 2025
Efficiency discussion: compare architectural, multimodal and deployment choices; distinguish reported
experiments from assumptions that apply to your workload.
https://arxiv.org/abs/2503.19786
[R17] OWASP LLM application risks
Use the explicitly labeled 2025 risk list for injection, disclosure, data integrity and application controls. Record
the edition instead of assuming it is the latest release.
https://genai.owasp.org/llm-top-10/
[R18] NIST AI Risk Management Framework
Use AI RMF 1.0, 2023, to organize governance work. Consult the official page for revision activity and preserve
the edition used in your report.
https://www.nist.gov/itl/ai-risk-management-framework

Expand the doctoral literature review
Add recent papers from NeurIPS, ICML, ICLR, ACL, EMNLP, CVPR, ICCV, AAAI, IJCAI, IEEE or ACM relevant to your
chosen question. Include at least three works from the preceding two years, verify venue and publication
status, and prioritize clear baselines and accessible artifacts. Technical reports are useful evidence, but record
their status separately from peer-reviewed papers.

Reading sequence
Read foundations before selecting a frontier: probability and language modeling, attention, adaptation,
retrieval/agents, multimodal models, then evaluation and trust. Compare methods only after understanding
their data, budgets and metrics.




                                                                               Generative AI and Foundation Models | 21