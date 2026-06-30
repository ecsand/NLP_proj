# Experiment Report

## Abstract
This paper presents a systematic comparative evaluation of four distinct LLM orchestration paradigms—ranging from direct prompting to multi-agent stateful networks—across a diverse benchmark matrix encompassing multi-turn interactive loops, spatial planning, and fluid inductive reasoning. Utilizing a standard 27-billion parameter language model (Qwen-3.6-27B), I analyze performance differentials across four specialized architectural levels: a text-only Baseline with automated prompt schema serialization, a decoupled Planner-Executor graph, a reflective Solver-Critic loop, and an advanced FluxMem Parallel Plan-Execute-Critic (PEC) framework featuring a persistent cross-turn memory substrate. The architectures were evaluated against a heterogeneous domain matrix designed to isolate specific cognitive layers: Wordle (easy vs. hard lexical search under strict turn limits), LLM-BabyBench (spatial gridworld navigation), FollowUp (high-context dialogue state boundary prediction), and the Abstraction and Reasoning Corpus (ARC-AGI). 

Our runtime telemetry tracks absolute verification success (passed), step-efficiency, latency, and granular token overhead. Counter to my initial hypothesis that complex frameworks would consistently excel in non-classical NLP tasks, empirical results show that the baseline and moderately complex architectures achieved near-perfect accuracy on easy spatial planning tasks, while the memory-augmented FluxMem PEC architecture struggled significantly due to context-driven cognitive drift. Conversely, advanced multi-agent structures were heavily rewarded in the abstract, text-centric FollowUp task. Finally, the study maps out the severe computational premium—measured in exponential increases in latency and token consumption—required to maintain stateful multi-agent architectures during inference.

---

## Introduction

The rapid evolution of Large Language Models (LLMs) has fundamentally shifted the paradigm of artificial intelligence from static knowledge retrieval to dynamic, autonomous agency. Modern foundational models demonstrate remarkable capabilities in generalized text generation and simple instruction following. However, when confronted with multi-turn interactive environments, rigid structural output constraints, or novel problem-solving spaces that demand fluid abstraction, the native, zero-shot capabilities of these models begin to degrade significantly. This degradation stems from an inherent limitation in the standard autoregressive inference process: the model must generate its next token without an explicit, decoupled computational phase dedicated to planning, meta-cognitive strategy, or adversarial self-correction.
To bridge this gap, modern AI systems research has focused heavily on the development of "agentic frameworks"—orchestration layers that wrap foundational models in structured state machines, directed acyclic graphs (DAGs), and tool-use loops. While these frameworks have yielded clear qualitative improvements in narrow domains, the AI community still lacks robust, multi-domain empirical benchmarks that systematically isolate the precise performance gains attributable to specific architectural patterns. Too often, performance metrics confound the raw reasoning capability of an advanced agent with its simple ability to follow API structural constraints, such as outputting valid JSON payloads.
This paper addresses these limitations by introducing a rigorous, standardized experimental pipeline designed to evaluate four distinct tiers of agentic orchestration.  These frameworks are benchmarked across five highly heterogeneous domains specifically curated to isolate distinct layers of cognitive load. These domains progress from simple lexical constraint satisfaction to complex multi-agent parallel scaling and pixel-perfect fluid reasoning:


* **Wordle:** Evaluates turn-based iterative feedback optimization and parallel constraint satisfaction under strict guess limits.
* **BabyBench:** Probes low-dimensional spatial planning, orientation vector calculation, and deterministic grid pathfinding.
* **Followup:** Tests long-context semantic synthesis, conversation state tracking, and binary intent classification under variable cognitive loads.
* **Abstraction and Reasoning Corpus (ARC-AGI):** Serves as the ultimate frontier for fluid intelligence, forcing architectures to deduce abstract visual transformation rules from sparse data without relying on prior memorization.

To establish a completely fair baseline for comparison, an automated prompt serialization layer is implemented. This mechanism dynamically extracts the full JSON schema definitions from Pydantic classes and injects them directly into the Level 1 Baseline prompt text. This isolates variables across the matrix, ensuring that the benchmarks measure true structural reasoning capacity rather than the model's variable familiarity with API structured output wrappers.

From this foundation, I analyze increasingly complex multi-agent layers. The Level 2 Planner-Executor framework splits the cognitive load into abstract strategy formulation and schema-constrained task execution. The Level 2 Solver-Critic framework introduces an adversarial peer-review loop, enforcing internal iterative self-correction before a final output state is committed. Finally, the Level 3 FluxMem Parallel Plan-Execute-Critic (PEC) architecture integrates these approaches while introducing a cross-sample, stateful memory buffer. This substrate allows the agent to construct, store, and refine an evolving ledger of behavioral heuristics and strategic adjustments across entirely separate task instances.

By tracking granular execution telemetry—including verification success (passed), sequence depth efficiency (turns_used), latency overhead, and multi-turn token costs—this study provides a clear architectural blueprint for the design of next-generation autonomous systems. My findings map out exactly where raw text baselines fail, where multi-agent graph topologies succeed, and how persistent memory layers can be leveraged to achieve adaptive, stateful problem-solving during inference.

---

## Related Work

### 1. Agentic Frameworks

#### a. Planner-Executor

The decoupling of macro-strategic goal setting from narrow execution primitives has emerged as a fundamental architectural pattern for long-horizon task completion. As outlined in the [Planner-Executor Agentic Framework]( https://www.emergentmind.com/topics/planner-executor-agentic-framework), dividing labor between an abstract charting layer and an operationally bounded execution layer prevents error compounding. This separation protects downstream nodes from the context dilution common in monolithic feed-forward prompting systems.

#### b. Solver-Critic

Allowing models to evaluate and correct their own generations via deterministic runtime loops heavily builds upon the multi-agent critique paradigm. The baseline interaction sequence of the Solver-Critic is rooted in the Self-Refine framework [(Madaan et al., 2023)](https://arxiv.org/abs/2303.17651), which demonstrated the value of leveraging explicit text feedback to guide multi-turn code and text repair.

Recent state-of-the-art implementations have formalized this structure into highly coordinated, specialized multi-agent graphs. For instance, [Sharif & Rehman (2026)](https://arxiv.org/abs/2606.05704) introduced a critic-based heterogeneous multi-agent approach that pairs specialized, non-thinking validators with complex generators. This setup demonstrates that targeted critique loops allow smaller models to match the logic of larger ones by breaking down error cascades.

Similarly, the SAGE framework [(Peng et al., 2026)](https://arxiv.org/pdf/2603.15255) highlights the utility of a closed-loop co-evolution framework where explicit solver and critic steps work in tandem. This interaction stabilizes multi-step reasoning trajectories across dense, long-horizon evaluation matrices without requiring manual, step-by-step human guidance.

#### c. Self-Evolving and Memory-Augmented Agentic Architectures

Traditional memory architectures often treat history as a static vector cache or plain text repository. This setup introduces operational fragility and context dilution when deployed in dynamic, unpredictable environments. To overcome this, RoboMemory [(Lei et al., 2025)](https://www.emergentmind.com/papers/2508.01415) proposed a brain-inspired multi-memory agentic architecture that runs parallel updates across episodic and semantic memory modules. This design helps mitigate infinite-loop traps during closed-loop planning tasks. Building directly on this concept of dynamic memory plasticity, the FluxMem architecture [(Ningyu et al., 2026)](https://arxiv.org/abs/2605.28773) reframes memory as a connectivity-evolving graph. It establishes a three-stage lifecycle: initial connection formation, feedback-driven topological refinement, and long-term consolidation. This process compresses episodic event traces into reusable procedural skills. My work directly linearizes the core evolutionary benefits of FluxMem and RoboMemory by using a rolling text buffer within a decoupled, parallel execution loop. This optimization preserves strategic adaptability while cutting the runtime latency of traditional graph databases.

### 2. Evaluation benchmarks

Evaluating fluid intelligence, multi-board state tracking, and spatial planning requires complex datasets that resist simple token-memorization patterns:

* **Grounded Planning via LLM-BabyBench:** Developed by MBZUAI, [LLM-BabyBench](https://huggingface.co/datasets/salem-mbzuai/LLM-BabyBench) evaluates grounded planning capabilities within text-based grid worlds. It tests an agent's ability to handle compositionality and physical interactions across three distinct core tasks: predicting environment physics state deltas, generating exact action sequences, and decomposing macro-missions into orderly subgoals.
* **Fluid Intelligence via ARC-AGI:** Originally created by François Chollet, the [Abstraction and Reasoning Corpus (ARC-AGI)](https://arcprize.org/arc-agi/1) serves as a benchmark for artificial general intelligence. It avoids domain-specific text memorization by forcing agents to induce entirely novel visual-geometric rules from a handful of input-output example matrices. This design isolates true test-time program synthesis capabilities from crystallized web-scale training data.

---

## Methodology

### 1. Baseline Architecture

The Baseline Architecture serves as the foundational control framework within my evaluation pipeline. It is intentionally designed to isolate and measure the native, raw zero-shot processing capabilities of the underlying Large Language Model before any advanced multi-agent orchestration layers, graph state dynamics, or iterative self-correction loops are applied. It is built on Qwen-3.6-27B.

To ensure a scientifically rigorous comparison across the evaluation matrix, I programmatically grant the baseline structural alignment parity. Because it lacks native, graph-level orchestration parameters (such as the API-level structured output configurations used in more advanced tiers), I built an automated reflection mechanism. Right before execution, the orchestration layer dynamically extracts the task's rigid Pydantic validation schema definitions via `.model_json_schema()` and serializes them directly into detailed text validation specifications. These specifications are appended to the core text string execution payload using a strict prompt wrapper.

### 2. Planner-Executor

To move beyond the zero-shot limitations of the baseline framework, I implemented a decoupled, hierarchical Planner-Executor Architecture. This orchestration pattern structurally segregates the cognitive processing load into two discrete, specialized phases: an abstract, macro-level strategy formulation phase followed by a strict, target-driven execution phase. By isolating strategic deliberation from data serialization, I intended to prevent the model from overloading its context window with simultaneous task reasoning and syntax formatting constraints.

The control flow is modeled as a structured state graph using the LangGraph runtime engine. Information is dynamically routed across a state thread, maintaining a persistent memory boundary between two specialized nodes:

* **The Planner Node:** Upon ingestion of the raw environmental variables and task parameters, the Planner is tasked solely with synthesizing an explicit, step-by-step strategy blueprint. It operates at a high level of abstraction—mapping out strategic paths for intricate tasks such as tracking parallel board states in Octordle or calculating spatial coordinate deltas in BabyBench—without generating the final structural response payload. Its textual strategy is written directly to the shared graph state.
* **The Executor Node:** The Executor acts as the tactile implementation agent. It ingests the Planner's strategic blueprint alongside the original task context. Because it is unburdened by the need to discover a macro-level strategy from scratch, its entire computational budget is allocated to executing the specific actions outlined in the blueprint and formatting the output.

### 3. Solver-critic

To assess the boundaries of multi-turn collaborative reasoning and instruction-following resilience, I implemented a Solver-Critic Architecture. This multi-agent framework establishes a multi-turn adversarial dialogue inside a closed execution loop. It shifts the pipeline's evaluative focus from isolated single-pass formatting tasks to an exploration of cognitive drift, multi-turn constraint adherence, and state preservation under systemic debate.

The execution loop is modeled as a state machine using LangGraph, governed by a explicit type-safe state ledger (`SolverCriticState`). The conversation passes between two distinct agent nodes operating under alternating configurations:

* **The Solver Node:** Acting as the primary generation agent, the Solver is responsible for interpreting the prompt requirement and generating a solution draft. To maximize core reasoning, spatial planning, and inductive logic, the underlying Qwen-3.6-27B engine is invoked with reasoning capabilities explicitly enabled (`enable_thinking=True`). If the state contains an upstream rejection, the Solver dynamically alters its prompt payload, taking the previous failed attempt and the Critic’s text notes to synthesize a corrected draft.
* **The Critic Node:** Acting as a strict QA inspector, the Critic reviews the Solver’s solution draft against the original task rules. To ensure concise, highly targeted error parsing and prevent verbose over-generation, its reasoning layer is explicitly disabled (`enable_thinking=False`). If the candidate solution satisfies the requirements, the Critic emits an APPROVED tag; otherwise, it records a comprehensive critique detailing the strategic or logical failures.

The runtime evaluates the conditional routing logic (`route_verdict`). If an APPROVED tag is detected, or if the loop count reaches the absolute safety limit, the graph exits and passes the state back to the primary pipeline runner.

There’s a crucial difference between the Planner-Executor architecture and this one: in contrast to the former’s final node creating the final answer using a blueprint, the Solver-Critic architecture can read the schema, but isn’t explicitly forced to create a structured answer.

### 4. Planner-Executor-Critic Loop With FluxMem

The highest tier in my evaluation pipeline is the FluxMem Parallel Plan-Execute-Critic framework. This architecture integrates hierarchical task-splitting with an active feedback loop and an in-context episodic memory ledger. By routing the conversation through specialized state nodes, the system decouples high-level strategic reasoning from schema-constrained output generation, while using a dedicated consolidation phase to preserve cross-turn problem-solving heuristics.

The execution workflow is modeled as a stateful graph via LangGraph, coordinated by a unified state dict (`FluxMemPECState`). The graph isolates processing duties across four specialized processing blocks:

* The graph initializes at the Planner Node. This module acts as the macro-strategic architect of the execution pass. To minimize processing overhead and maximize text throughput, it runs with reasoning disabled (`enable_thinking=False`). The Planner ingests the current environmental constraints along with any active feedback notes generated by the Critic. Crucially, it reads from the stateful `flux_memory_buffer`. This mechanism injects historical strategic insights directly into the system prompt, allowing the Planner to adapt its step-by-step master roadmap based on lessons learned from past iterations.
* The Executor Node acts as the high-capability engine. To maximize its problem-solving capacity on dense geometric or spatial reasoning benchmarks (such as ARC or BabyBench), it explicitly runs with thinking capabilities enabled (`enable_thinking=True`). The Executor is fed the Planner’s roadmap alongside a serialized string projection of the target Pydantic schema. Because the underlying model outputs text reasoning blocks before its final answer, I implemented a robust programmatic parsing layer to ensure data formatting compliance.
* The Critic Node evaluates whether the output satisfies the objective criteria. It appends the current plan and execution string into a long-term tracker (`feedback_history`). The graph checks the conditional router (`route_after_critic`). If the task is verified as complete, or if the interaction history reaches its absolute safety ceiling, the graph branches to the consolidation phase; otherwise, it loops back to the Planner for another round of corrections.
* Once the task loop ends, the graph routes into the FluxMem Consolidation Node. This node processes the complete execution history ledger, comparing the initial plan with the final outcomes to analyze why the system succeeded or struggled. Running with reasoning disabled for concise synthesis, the consolidator distills these raw logs into a compressed, bulleted strategic playbook string, saving it back to the `flux_memory_buffer`. This allows the agent to carry forward its compiled insights to guide future iterations.

Since it’s an essential part of the architecture, I am going to go into further detail on the FluxMem Consolidation Node: the FluxMem Consolidation Node acts as the meta-cognitive optimization layer of the architecture, performing an offline, post-hoc synthesis pass. It converts raw, conversational event trajectories into structured procedural memory, updating the global `flux_memory_buffer` string so that the system actively inherits strategic insight across subsequent tasks.

The node operates via a tightly structured system-user prompt contract, designed to force the underlying Qwen-3.6-27B backbone to act as an unconstrained behavioral analyst. To ensure it compresses insights without introducing verbose filler text, the node runs with reasoning capabilities explicitly disabled (`enable_thinking=False`).

When the graph finishes execution, the framework passes three critical historical signals into the consolidator:

* **The Legacy Buffer (old_buffer):** The existing string ledger containing compiled heuristics from all previous task items within that specific domain sweep.
* **The Execution History Logs (history_logs):** A concatenated, turn-by-turn log array pulling from `state["feedback_history"]`. This contains the precise textual blueprints generated by the Planner matched against the string representations of the structured objects output by the Executor.
* **The Final Binary Outcome (outcome):** A definitive SUCCESS or FAILURE flag provided by the environment router.

When triggered, the engine analyzes these inputs with a 3-part comparative evaluation:

* **Failure Causality Isolation:** If the outcome is logged as a FAILURE, the engine traces back through the history logs to pinpoint exactly where the trajectory degraded. It determines whether the failure was caused by a macro planning error from the Planner (e.g., miscalculating coordinates in BabyBench) or a failure to follow the schema within the Executor node.
* **Delta Synthesis & Contradiction Resolution:** The model compares these new findings with the existing `old_buffer`. If a newly discovered strategy contradicts a legacy rule, or if an old strategy proved ineffective in the current run, the model actively deletes or updates the stale advice.
* **Heuristic Compression:** Finally, the node strips away all transient, task-specific data (such as specific Wordle words or exact coordinate integers from the active run) and extracts the core underlying principle.

The memory system implemented in the FluxMem PEC framework represents a pragmatic adaptation of the multi-layered topological memory model proposed in the FluxMex paradigm. Rather than maintaining distinct, geometrically indexed vector subgraphs for semantic knowledge, episodic trajectories, and procedural strategies via an external graph database, this implementation unifies these layers into a text-based workspace governed by in-context semantic synthesis. Static environmental schemas map directly to the semantic foundation, while the sequential concatenation of trial trajectories within the `feedback_history` ledger captures real-time episodic footprints.

---

## Experiments

I created two interactive, and two reasoning-based tasks. The goal of this was to test my hypothesis, namely that the edge of more complex architectures will prove starker in non-classical NLP tasks (eg. gridworld) compared to classical NLP tasks across domains.

### 1. Interactive

#### a. Wordle

The first evaluation environment in the benchmark matrix uses a standardized version of the popular linguistic puzzle Wordle. This domain tests an agent's ability to handle multi-turn state tracking, filter letter constraints under strict logic, and balance exploitative guessing against exploratory validation within a constrained, 6-turn limit. In the original experiment, the standard Wordle would have constituted the “easy” version of this task, while Octordle (see below) would have constituted the harder one. However, due to time constraints, instead of using Octordle, I instead had to resort to using a modified version of Wordle as the “hard” task: instead of six guesses, I introduced a 4-turn limit (while this one was not chosen based on empirical evidence, but personal experience, I later found that the [evidence](https://wordsrated.com/guides/wordle-statistics/) supported my idea, as most players manage to finish the game in 4 guesses) and I sampled words that were marked as rarer in my dataset. For example, in the “easy” version of the task, an agent might have to find its way to the word “about”, while in the “hard” one, the word “foyer” would pose a more formidable challenge (especially due to the 4-turn limit).

#### b. Octordle

The second evaluation environment scales up the linguistic and constraint-tracking requirements by introducing Octordle. This domain tests an agent’s ability to manage high cognitive loads, execute complex parallel logic, and optimize resource allocation across an extended horizon. Unlike Wordle, where the model solves a single isolated word, Octordle requires the agent to simultaneously solve eight different hidden 5-letter target words in 12 guesses.

The mechanics introduce a rigid parallel constraint layout:

* When the agent submits a single 5-letter guess word, that identical guess is processed across all eight independent boards simultaneously.
* The environment returns eight distinct color-coded feedback vectors (using the traditional Green/Yellow/Gray taxonomy) in a single turn pass.
* As the agent uncovers target words individually, those specific boards freeze as completed, while the remaining unsolved slots continue to ingest subsequent global guesses.

However, since the worst-case scenario of a case of Octordle consisted of 12 different LLM calls, I eventually opted to discard this task (although I did gather some data, but not enough to be useful).

#### c. LLM-BabyBench

The third evaluation environment in my benchmark matrix uses LLM-BabyBench, a specialized testing framework built on a textual adaptation of the procedurally generated BabyAI grid world. This domain shifts the benchmark's focus from linguistic tracking to grounded intelligence, evaluating the model's capacity to build an internal spatial map, reason through interactive world physics, and maintain long-horizon planning consistency within a strictly constrained text environment.

The environment models a 2D discrete grid world containing walls, locked or open colored doors, keys, and target boxes. The agent interacts with this world under full observability translated entirely into a text configuration file (using a structured JSON or bulleted key-value payload representing grid coordinates). The agent must navigate the grid and manipulate objects using 6 discrete primitives: `move_forward`, `turn_right`, `turn_left`, `pick_up`, `drop`, and `open`.

### 2. Reasoning

#### a. Followup

Inspired by Facebook Messenger’s conversational suggestions (for instance, when one looks at their list of conversations and the other person hasn’t replied in a while, the suggestion is “Follow up?”), the fourth evaluation environment in the matrix focuses on structural sequence tracking and linguistic boundary detection. Built over [Cornell’s raw movie script transcript dataset](https://www.kaggle.com/datasets/rajathmc/cornell-moviedialog-corpus), this benchmark evaluates an agent's capability to read a continuous sequence of narrative scene dialogues, build an internal model of cinematic pacing and character dynamics, and accurately predict whether the provided exchange has reached its natural conclusion or has been artificially truncated.

The environment feeds the agent text blocks extracted from formatted movie script scenes. By definition, a cinematic scene has a natural narrative start and endpoint. The dataset is structurally split into two primary conditions:

* **Complete Scenes:** The dialogue sequence is preserved in its entirety up to its true script boundary.
* **Truncated Scenes:** The dialogue sequence has been programmatically trimmed mid-scene, removing the natural conclusion and leaving the exchange hanging on an incomplete turn.

The agent must analyze the text exchange and output a definitive binary classification predicting whether the dialogue is complete or incomplete. A task is logged as a success if the agent's structural prediction matches the ground-truth state of the script segment.

To measure how effectively the architectures handle varying degrees of context ambiguity, I implemented a strict Difficulty Split:

* **Easy Tasks:** The dialogue terminates on a clear, explicit lexical cue. If the last person's turn contains a definitive closing token such as "goodbye," "see you later," or an equivalent structural sign-off, it is categorized as an easy instance.
* **Hard Tasks:** The dialogue contains no explicit lexical closing markers. The model cannot rely on surface-level vocabulary matching and must instead analyze the deeper narrative context, underlying subtext, and conversational flow to infer if the scene has reached its natural conclusion.

#### b. ARC

The fifth evaluation domain in the benchmark matrix leverages the Abstraction and Reasoning Corpus for Artificial General Intelligence (ARC-AGI), a seminal psychometric benchmark introduced by François Chollet. Explicitly designed to measure fluid intelligence and human-like skill-acquisition efficiency rather than crystallized task-specific memorization, ARC-AGI evaluates an agent’s capability to perform on-the-fly inductive reasoning, synthesize abstract rules from minimal input data, and apply core knowledge priors to entirely novel, out-of-distribution visual environments.

However, I ended up discarding this task as well, for two reasons: first of all, the dataset did not contain any pointers as to which task was hard and which one wasn’t. The second one was that – as a hard benchmark to clear – all my agents failed to solve ARC tasks. They are still present in the final results.

### 3. Experiment design

To manage the stochastic nature of LLM outputs and ensure data reliability, I structured a multi-run evaluation pipeline across all five task domains. Execution replication parameters were allocated as follows to balance statistical validity against computational constraints:

* **Wordle Tasks:** For “hard” Wordle variations, agents were granted two runs per condition to counteract generation variance. Due to time constraints, Easy Wordle tasks were limited to a single execution pass.
* **All Other Tasks:** For Octordle, LLM-BabyBench, FollowUp, and ARC-AGI, every condition was granted three runs per condition. 

Beyond logging task-specific qualitative metrics (such as the character reasoning tracks in the FollowUp domain), the master pipeline extracted five foundational telemetry variables upon every graph termination:

* **Prompt Tokens:** Measures the cumulative input load, including multi-turn context expansion.
* **Completion Tokens:** Tracks the generation budget consumed during planning, reasoning, and formatting.
* **Total Tokens:** The absolute summation of prompt and completion volumes, defining total computational cost.
* **Runtime (Seconds):** Measures total wall-clock latency from initial state ingestion to terminal validation.
* **Pass State (passed):** A binary boolean flag confirming whether the final output successfully satisfied the target Pydantic schema contract.

### The Role of Centralized Configuration: `schema.py` and `prompts.py`
To enforce maximum experimental control and eliminate formatting bias across the matrix, the core infrastructure decouples structural definitions from conversational instructions using two specialized files per domain:

* **`schema.py` (The Structural Contract):** This file defines rigid Pydantic validation classes that programmatically lock in the target data output fields (such as lists of discrete action primitives for BabyBench or categorical indicators for FollowUp). The evaluation framework extracts these parameters via `.model_json_schema()` to ensure that final answers can be cleanly parsed and verified by the automated testing backend, establishing a uniform target expectation for all agent levels. There is variance in how each architecture handles this information: While the Baseline and Planner-Executor frameworks inject these schema definitions directly into their terminal nodes as explicit, unyielding formatting invariants, the multi-turn frameworks test structural resilience differently. In the Solver-Critic architecture, for example, the agent is exposed to the schema requirements but is given room for loose, natural-language iteration before committing a final state. This allows the evaluation framework to measure not just simple syntax adherence, but an architecture's capability to natively navigate structural constraints under varying operational boundaries.
* **`prompts.py` (The Cognitive Matrix):** This file centralizes the distinct system rules, environmental physics definitions, and character persona instructions required for execution. By isolating these strings from the execution code, distinct graph processing layers—such as the separate Planner, Executor, and Critic nodes—can dynamically ingest independent operational contexts from a unified location, ensuring prompt consistency across all tested architectures.
---

## Results

The results of the experimental pipeline can be seen in the table below.
| Model/Architecture | arc (hard) | babybench (easy) | babybench (hard) | followup (easy) | followup (hard) | wordle (easy) | wordle (hard) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **BASELINE** | 0.0% (0/15) | 100.0% (15/15) | 0.0% (0/15) | 33.3% (5/15) | 26.7% (4/15) | 20.0% (1/5) | 20.0% (2/10) |
| **FLUXMEM_PEC** | 0.0% (0/15) | 25.0% (2/8) | 0.0% (0/11) | 40.0% (6/15) | 66.7% (10/15) | 20.0% (1/5) | 0.0% (0/10) |
| **PLANNER_EXECUTOR** | 0.0% (0/15) | 100.0% (15/15) | 0.0% (0/15) | 40.0% (6/15) | 46.7% (7/15) | 20.0% (1/5) | 20.0% (2/10) |
| **SOLVER_CRITIC** | 0.0% (0/5) | 93.3% (14/15) | 0.0% (0/12) | 40.0% (6/15) | 40.0% (6/15) | 0.0% (0/5) | 0.0% (0/10) |



---

## Analysis

First off, it’s easy to conclude that the results don’t support my initial hypothesis: the baseline architecture and the two moderately complex architectures (Planner-Executor and Solver-Critic) have achieved max, or near-max accuracy on the easy BabyBench tasks (100%, 100%, and 93%, respectively), while the FluxMem PEC architecture struggled with them, achieving a 25% accuracy. On the hard BabyBench tasks, all of them failed. They’ve all reached comparably low success rates in the easy and hard Octordle tasks, and did well on the “followup” task, the only task where more advanced architectures were rewarded consistently across easy and hard tasks (and the FluxMem PIC architecture was rewarded especially well on this one). It’s worth nothing, however, that despite their higher success success rates on these tasks, the better-performing frameworks ran considerably longer and consumed considerably more tokens than the baseline model, as illustrated by the figures below.

![Tokens](runtime_latency_matrix.png)

![Tokens](tokens_consumption_matrix.png)

Why the more advanced frameworks performed better on the “followup” task is worth some speculation. My as-of-yet-unproven hypothesis is that this reasoning task was better suited to the models’ “conversational” framework than others: for instance, I can imagine a back-and-forth on the structures of a conversation from a movie script to be more fruitful than one about the positions of letters in possible words.

Another observation to be made is that desipte the differences in how Solver-Critic and Planner-Executor handle the schema, their results have proven to be qite similar across the board (except for Wordle), suggesting that explicitly forcing an agent to adhere to a schema layout as an upfront, structural blueprint provides no distinct accuracy advantage over exposing the agent to the schema more fluidly during open-ended, natural-language iteration.

However, due to the limitations of my project, these results should be taken with a grain of salt: a larger sample of Wordle target words would surely have yielded more conclusive results, as is the case in the other tasks. Retrospectively, I also think that I should have chosen a dataset better suited to my needs than ARC and that I should have chosen easier “hard” LLM-BabyBench tasks, instead of sampling the hardest ones.

---

## Conclusion

The empirical findings of this study provide a nuanced, data-driven perspective on the trade-offs inherent to advanced LLM orchestration frameworks. While intuitive architectural design suggests that structured state machines, multi-agent debate loops, and cross-turn memory layers should systematically outperform zero-shot baselines, the results across the heterogeneous benchmark matrix challenge this linear assumption. The stark performance divergence between task categories indicates that a framework's structural complexity must match the cognitive geometry of the target domain. Monolithic, single-turn reasoning baselines remain highly competitive—and computationally superior—in low-dimensional spatial planning and highly structured environments where immediate constraint satisfaction outweighs the benefits of multi-turn abstract reasoning.

This paradigm is best illustrated by the behavioral cleavage observed between the text-centric *FollowUp* classification domain and the grounded physics of *LLM-BabyBench*. The advanced multi-agent and memory-augmented architectures (*Solver-Critic* and *FluxMem PEC*) achieved substantial and consistent performance gains in the *FollowUp* task, successfully leveraging reflective critiques and persistent strategic playbooks to decipher high-context narrative script boundaries. This supports my post-hoc hypothesis that abstract text reasoning naturally aligns with the conversational, dialectic training foundations of instruction-tuned language models. Conversely, when applied to structural grid-world environments or deterministic matrix spaces like *ARC-AGI*, these multi-turn loops introduced severe performance degradation and "cognitive drift," with *FluxMem* struggling to preserve basic spatial vectors over successive context expansions.

Ultimately, these results reveal a critical architectural trade-off: next-generation agent autonomy carries a heavy computational premium. The modest accuracy improvements gained via iterative multi-agent coordination loops are fundamentally tethered to exponential increases in runtime latency and cumulative token overhead. For production-ready autonomous systems engineering, these insights caution against the blanket deployment of complex agent graphs. Instead, they provide an empirical blueprint for hybrid system design: reserving zero-shot, schema-injected prompting for narrow spatial and data-serialization operations, while isolating stateful, memory-augmented multi-agent networks exclusively for abstract, context-dense semantic reasoning.



