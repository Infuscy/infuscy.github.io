# 25. Training agents at scale

*Part V, Post-training. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

Chapter 24 took the post-training recipe from fine-tuning through reinforcement learning to on-policy distillation, and stopped at the optimiser's edge. This chapter looks at what the recipe was fed. The [V4.1 report](https://arxiv.org/abs/2609.19969) attributes essentially all of its post-training gain to the scale, diversity and verifiability of synthesized tasks and environments rather than to a new algorithm, then describes how long, tool-using rollouts are run asynchronously across several agent scaffolds. A separate paper, submitted two days after the report, documents the sandbox platform, DeepSeek Elastic Compute (DSec), beneath them. The chapter follows a task from construction to re-audit, then the scheduler and platform that let millions of such tasks run.

**New to this?** Read from the top. It uses the reinforcement-learning loop and the GRPO group baseline from [chapter 24](24-post-training-v41.md), and recalls each term where it first appears.

**Already know agent RL?** Start at [the blueprint page](#the-blueprint-page) for the rules and counts, or at [the asynchronous loop](#the-asynchronous-loop-and-sample-level-dispatch) for the scheduling argument. Both separate what the V4.1 report states, what the DSec paper adds and what V4 already had.

## The problem

A coding agent is asked to add a feature to a repository. It reads code, runs the tests, installs a missing package, edits a file and tries again. One run can spend hundreds of thousands of tokens and dozens of tool calls, and ends only when the tests pass or a step limit is reached. The model that works through the task is an **agent**. The software around it that supplies the tools and controls the turns is its **scaffold**; the V4.1 report names DeepSeek Harness, Claude Code, OpenCode, Pi and others. One complete run is a **rollout**, its record of outputs, tool calls and observations is a **trajectory**, and the isolated computer it runs on is a **sandbox**. A prompt's responses form a **GRPO group**, whose members are scored against one another to give each response its advantage ([chapter 24](24-post-training-v41.md)).

To learn from such runs, a post-training system must manufacture tasks worth learning from, build a working environment for each, keep what the agent does inside a boundary, and turn finished runs into training batches without leaving GPUs idle. The V4.1 report covers the first three in its sections on task synthesis and DSec, and the last in its section on asynchronous infrastructure. The DSec paper fills in platform details.

Three problems follow, and the chapter takes them in turn.

- **Task supply.** Hand-written tasks are too few, and a model that can begin to write its own is still far from reliable at it. The report grades tasks on **difficulty** and **correctness**, trains its task constructor on those grades, and re-audits a task whenever a new RL run uses it ([V4.1 report, §5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)).
- **Environments and containment.** A task needs a repository, dependencies, tests and sometimes a service. A tool-using agent may also try to find answers it should not see, damage the software it is meant to fix or escape its container. The environment must be faithful enough to train in and isolated enough to survive the agent; the DSec paper's production examples include agents that search logs, overwrite binaries and crash kernels ([DSec paper, §6.4](https://arxiv.org/html/2609.22978v1#S6.SS4)).
- **The clock.** Rollouts differ enormously in length. The DSec paper's production sample has median sandbox lifetimes of 17.4 minutes for containers and 15.5 for microVMs, with a p99 above three hours ([DSec paper, §4.3](https://arxiv.org/html/2609.22978v1#S4.SS3)). A trainer that waits for the slowest rollout wastes the rest; one that refills slots as soon as anything finishes trades waiting for shorter and older samples. The V4.1 report's asynchronous loop and its two mitigations answer that trade ([V4.1 report, §5.2](https://arxiv.org/html/2609.19969v1#S5.SS2)).

## How it works

Figure 25.1 shows the life cycle of one task: synthesized as a triplet of problem, environment and verification, built into an executable environment by several agents, used in RL, and re-audited whenever a later run draws on it again. A task is never certified once and for all. The sections below follow that loop, then the RL runs, the asynchronous scheduler and the DSec platform.

![Figure 25.1. A four-step task life cycle with the coding-environment build in detail. Four boxes run left to right: 1 Synthesize, a problem, an environment and a verification; 2 Build and verify; 3 RL rollouts, async training across scaffolds and checkpoints; 4 Re-audit, fresh trajectories as new evidence. A band below shows five roles: a feasibility agent checks whether the project builds, runs and can be verified, picks a turn or commit and sets fail-to-pass and pass-to-pass points; an environment builder installs dependencies and tests, writes the prompt, self-tests, removes solution leaks and packs an image layer; several distinct solver agents attempt the task; an inspection agent checks the environment, facts, evaluation points and hackability; if inspection fails, a repair agent fixes errors, rebalances difficulty and sends the task back to verification. A dashed line loops from Re-audit to Synthesize, labelled: every new RL run is another audit. General-agent environments are described in the chapter but not drawn.](figures/25-1-task-lifecycle.svg)

*Figure 25.1. The life cycle of an agent task: synthesis, agent-built environments, RL and re-audit.*

### A task is a problem, an environment and a verification

DeepSeek's report starts with a concession: high-quality training tasks have traditionally required substantial manual effort, and although the model "is already beginning to exhibit the ability to construct its own training tasks", the capability "remains far from perfect" ([V4.1 report, §5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)). It formalises a task as a triplet of a **problem**, an **environment** and a **verification system**. Quality is judged on **difficulty**, which asks that the task be non-trivial, and **correctness**, which asks that no critical flaw hide in any of the three parts. Those two judgements become reward signals, and the model is trained iteratively to construct better tasks ([§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)).

The report does not stop at construction. RL tasks are monitored across their full lifecycle, and whenever a task is used in a new RL run its resulting trajectories provide fresh evidence for quality re-auditing ([§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)). Solver attempts show whether the environment runs, whether the verifier accepts valid work and whether an agent can pass without doing the work. As the policy changes, a hard task can become easy; a re-audit can send it back for repair or out of the pool. This book's reading is that every RL run tests the tasks as well as the model.

Figure 25.1 draws the cycle and the coding-environment build within it. Two pipelines feed it, for general agents and for coding agents; both share the triplet and the quality axes.

### General agents: mocked tools and replayed failures

For general agents, DeepSeek starts from the working habits of its staff and partners. Internal employees and external partners are encouraged to use the latest model in routine workflows and, voluntarily, to return interaction data and feedback. From the interfaces seen in that data, DeepSeek builds a large set of **mocked tools** reproducing real tools and systems: input formats, output structures, API schemas and behavioural constraints, for common SaaS and enterprise applications as well as specialised back-end systems ([V4.1 report, §5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)). A mock is a stand-in that answers the same calls in the same shapes under the training system's control.

The second input is failure. Negative feedback and model failure cases are collected at scale from internal employees and turned into single-turn and multi-turn agent environments grounded in real workflows. The pipeline rebuilds the relevant tool context, user-interaction patterns and failure conditions, so that a recorded failure can be replayed and trained against ([§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)). A recorded failure is known to have defeated the policy and can be reset and rerun; a live customer system is neither reproducible nor safe to let an agent change.

The report does not say how many tools or environments result, what proportion of feedback becomes a task, or how a mock's fidelity is checked. Observed interfaces supply the shape of the interaction; observed failures supply the hard cases. A general agent may have no repository or test suite to fall back on, so the check is built with the tool.

### Coding agents: built and inspected by agents

Coding environments come from coding-agent sessions of internal employees and external partners, filtered to keep highly complex tasks or tasks on which the model performs poorly and deduplicated by trajectory, and from public GitHub repositories above a star-count threshold ([V4.1 report, §5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)). Neither the threshold nor repository count is given.

Several specialised agents then share the work. A first decides whether the project can be built and fully run in a container and automatically verified. If so, it picks a turn or commit as the starting point, designs "several sufficiently complex implementation directions", and writes concrete evaluation points: **fail-to-pass** points, which fail before the intended change and must pass after, and **pass-to-pass** points, which must keep passing. It produces a construction report and fetches outside resources as needed.

A separate agent sets up dependencies, the initial working directory, test code and the task description in an isolated container, self-tests, removes traces that could leak the solution, and packages the environment as a new image layer ([§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)). Multiple distinct agents then attempt the task. An independent inspection agent reviews the environment and the solving agents' trajectories for environment issues, factual errors, mismatches between evaluation points and descriptions, and hackability risks. If inspection fails, a repair agent fixes the errors, adjusts evaluation points that are too easy or too difficult, and the task re-enters verification ([§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)).

The DSec paper describes the builder loop from the platform side. Agents build environments interactively on the training infrastructure, and an operation called `pack_diff` takes an incremental disk snapshot at any point that can later be restored as a new sandbox. Internal rules given to builder agents limit their runtime impact, and an internal platform quality-checks agent-built environments and exports them in standard formats. Builders and runtime agents use separate accounts, and build-time residue is removed from the writable layer before packing so that reference answers do not travel into the image ([DSec paper, §6.1](https://arxiv.org/html/2609.22978v1#S6.SS1)).

### RL across scaffolds, and merged restarts

V4.1 scales RL along two dimensions: training compute and the number of scaffolds ([V4.1 report, §5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2)). [Figure 7](https://arxiv.org/html/2609.19969v1#S5.F7) states that performance improves on code-agent benchmarks as RL scales in the Minimal mode of DeepSeek Harness, and that extending the maximum context to 1M tokens further improves extremely long-horizon tasks such as Terminal-Bench v3.0. [Figure 8](https://arxiv.org/html/2609.19969v1#S5.F8) states that performance improves with cumulative RL steps when training jointly across versions of Claude Code and across heterogeneous scaffolds including OpenCode, Pi and DeepSeek Harness in Standard and PTC modes, evaluated on DeepSWE v1.1; lighter curves show individual versions or scaffolds. No table of plotted values is given, so these are directional claims.

To train across scaffolds without changing the RL algorithm, DeepSeek splits rollout execution into two processes. An **agent sandbox** runs the scaffold and its tools. A **worker container** is a scaffold-agnostic control layer: it orchestrates the rollout, normalises heterogeneous interactions into a common trajectory schema and talks to the trainer. Both run on DSec outside the preemptible GPU pool, so long rollouts outlive training jobs. During trainer preemption, rollout execution can be suspended and offloaded with its state kept, releasing CPU and GPU resources for resumption ([V4.1 report, §5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2)).

V4.1 also uses model merging across runs. It merges checkpoints from runs across different scaffolds or configurations to reinitialise successive RL runs, combining improvements acquired along different optimisation paths. Disconnected curve segments in Figures 7 and 8 mark successive runs after reinitialisation. The report says this gives further gains in task performance and token efficiency, and calls merging "a simple and practical way to aggregate parallel RL compute and continue scaling across successive runs" ([§5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2)).

The report does not say how the merge is done: whether weights are averaged, how checkpoints are selected or weighted, how often a new run is initialised, or how much of the gain would have come from spending the same compute on one run.

### The asynchronous loop and sample-level dispatch

The long tail of rollout durations has been a bottleneck for RL: a training batch must wait for its slowest sequence. V4.1 extends its infrastructure to asynchronous generation, says async training is enabled for nearly all RL and OPD tasks, and reports substantially improved rollout efficiency ([V4.1 report, §5.2](https://arxiv.org/html/2609.19969v1#S5.SS2)).

Rollout and training are colocated on the same physical devices and time-share them, removing manual allocation between the phases. Each task sets an upper bound on in-flight samples, which the system maintains throughout rollout ([§5.2.1](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS1)).

Three dispatch granularities were tried. Batch-level dispatch sent extra batches at the start and a full batch after each training iteration; training metrics oscillated severely. Prompt-level dispatch sent a new prompt after one GRPO group finished; it stalled easily on long-tail samples within a group and could not hold the target concurrency. The adopted rule is **sample-level dispatch**: once newly completed samples reach the GRPO group size assigned to the next prompt, that prompt is dispatched, regardless of which groups produced the completions ([§5.2.1](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS1)). Completions from any prompt feed the counter, so one slow member of a group does not hold a slot until the whole group finishes; advantages are still computed within a prompt's own group.

Once enough training samples have accumulated, training preempts the ongoing rollouts ([§5.2.1](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS1)). DeepSeek uses **concatenated routing-replay**: for a sample spanning several checkpoints, the expert routing produced in each rollout segment is concatenated rather than discarded and recomputed under the new checkpoint. The report does not explain why. Since a mixture-of-experts layer chooses experts from the current weights ([chapter 12](12-experts.md)), recomputing a past token's routing could send it through a different path from the one that generated it; recorded segment choices keep the sampled path.

![Figure 25.2. Two timelines for the same ten illustrative tasks on four slots. Top: a synchronous scheduler runs three batches. T1 to T4 start at 0 and wait for T1 until 14, leaving slots idle after T2 ends at 2, T3 at 4 and T4 at 1; batch two runs T5 to T8 from 14 to 19 and batch three runs T9 and T10 from 19 to 25, so the makespan is 25 minutes. Bottom: sample-level dispatch refills each freed slot: T5 starts at 1, T6 at 2, T7, T8 and T9 at 4, and T10 at 7. All six replacements start before T1 ends at 14, so the makespan is 14 minutes. In the bottom panel blue bars are the first four tasks and orange bars replacements; in the top panel all work is blue. Grey hatching marks waiting until a batch ends. Busy share: 78.6% against 44.0%.](figures/25-2-two-timelines.svg)

*Figure 25.2. The same ten illustrative tasks under synchronous batching and sample-level dispatch.*

Figure 25.2 applies the simplest form of the rule to ten illustrative tasks on four slots. The top timeline is synchronous batching; the bottom refills a slot as soon as its task ends, the limiting case where each task is one sample and the trigger is a single completion. The tasks finish in 25 minutes in the top panel and 14 in the bottom one; the reader's check works both through.

### Two side effects: length bias and stale tokens

Asynchronous generation has two side effects that can hurt quality, and the report handles them differently ([V4.1 report, §5.2.2](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS2)). The first is **length-distribution bias**, especially early in training: shorter sequences finish first and dominate the initial training batches. The second is **off-policy** data: tokens partially or entirely generated by earlier checkpoints. The first concerns which tasks return first; the second how old the returning tokens are.

Length bias is handled in two ways. The dispatcher can limit concurrency per dataset, regulating each dataset's share of the steady-state training batch and so, indirectly, the sources of incoming samples. It can also discard early-returned short samples, to smooth the transition into the steady-state length distribution and prevent overfitting to short sequences ([§5.2.2](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS2)). Neither removes the effect: fast tasks still finish first. They shape the batch while its length mix settles. The report gives no selection rule, duration cutoff or caps.

Off-policy data is handled in two ways. By tuning the dispatch logic and the waiting condition for training samples, DeepSeek says it can bound the maximum **off-policy ratio**, so training data does not deviate excessively from the current model. During training, a loss-masking scheme removes the contribution of tokens whose **staleness** is excessive ([§5.2.2](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS2)). The report gives no formula for staleness. A natural reading, used here, is a token's age in policy updates: a token sampled under checkpoint θ_j and used in an update to θ_k has age *k* − *j*. On that reading a sample can be partly on-policy and partly stale, and masking can act per token rather than rejecting the whole trajectory. The report does not say which, nor whether importance weighting is used.

The reader's check gives the first effect a number: in the sample-level timeline the first eight completed samples average 3.25 minutes against 4.4 for all ten. The second is visible at the same moment: at the eighth completion the 14-minute straggler has four minutes left, so a checkpoint switch then would leave part of its trajectory under the newer policy. The V4 report describes a separate length bias from regenerating an interrupted rollout from scratch; that belongs to recovery, not scheduling.

### Interrupting and resuming at a token boundary

In asynchronous RL the rollout phase is interrupted repeatedly to switch to a new checkpoint. DeepSeek's aim is that interruptions are near-instantaneous and interrupted rollouts resume as if they had never stopped ([V4.1 report, §5.2.3](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS3)). Generation can halt at any token boundary. Once enough training data has been collected, all in-flight samples stop almost immediately and training begins without delay. Rollout states, "such as KV cache and expert routing", are persisted at token granularity. On resumption with a new checkpoint they are reused directly; the prompt is not prefilled again, and the sample continues exactly where it stopped. Because keeping all in-flight states is expensive, garbage collection is sample-grained: a sample's states are released when it completes ([§5.2.3](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS3)).

A **KV cache** is the per-layer store of keys and values for tokens already read ([chapter 7](07-smaller-entries.md)); reusing it saves rereading the prompt or the prefix already generated. **Expert routing** is the record of which experts each token was sent to in a mixture-of-experts layer ([chapter 12](12-experts.md)); reusing it keeps the computation path that produced the sampled token. The same machinery lets training jobs respond quickly to cluster scheduling preemption signals without losing progress, improving cluster utilization ([§5.2.3](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS3)).

The V4 report describes an earlier, more durability-oriented design: a token-granular **write-ahead log** (WAL) for each generation request. Every new token was appended to the request's WAL immediately. On preemption, the inference engine paused and saved the KV cache of unfinished requests; on resumption, the persisted WAL and saved cache allowed decoding to continue. After a fatal hardware error, the persisted tokens could rebuild the cache by running prefill again ([V4 report, §5.2.3](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS3)). V4 argued that regenerating an unfinished request from scratch is mathematically incorrect because it introduces length bias: shorter responses are more likely to survive an interruption, so restarting after each preemption pushes the model towards shorter outputs.

V4.1's asynchronous section does not mention the WAL. It describes a checkpoint switch powered by token-level interruption, persisted KV and routing, and sample-grained garbage collection. V4 argues that starting an interrupted request over changes which lengths survive; V4.1's state reuse removes the need to restart. V4's design is a durable log for a preemptible rollout service; V4.1's is state reuse across frequent policy switches and cluster preemptions.

### DSec: scale units, sandboxes and placement

Everything above rests on sandboxes. DSec was built as DeepSeek moved from V3 to V4, and V4.1 increased demand to "millions of concurrent sandbox instances" across harnesses, platforms, repositories, dependencies and services ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3)). V4 already described it: four substrates behind one Python client, `libdsec`, and three Rust components, an API gateway (Apiserver), a per-host agent (Edge) and a cluster monitor (Watcher) ([V4 report, §5.2.5](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS5)). The DSec paper of 19 September 2026 gives the fuller design.

A deployment is divided into **scale units**, each a shard of compute nodes sharing one 3FS storage deployment. One production scale unit spans nearly 160 CPU nodes with 30,000 cores and about 250 TB of DRAM; on a typical day it serves about 3 million sandbox instances, with peak concurrency about 380,000 and more than 5,000 creations per second ([DSec paper, §2.4](https://arxiv.org/html/2609.22978v1#S2.SS4)). Sharding also limits blast radius, keeping one memory-hungry task from exhausting shared resources ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3)). V4.1's "millions" states demand, not a measured total; the paper reports one unit's peak and does not add the units up. V4 claimed only "hundreds of thousands" for a single DSec cluster ([V4 report, §5.2.5](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS5)).

Figure 25.3 shows the request path and one node. IAM authenticates a request; the placement engine chooses a node; the apiserver forwards to the edge there; aether and chronus run the sandbox's operations ([DSec paper, §3.1](https://arxiv.org/html/2609.22978v1#S3.SS1), [§3.3](https://arxiv.org/html/2609.22978v1#S3.SS3)). The apiserver keeps no per-sandbox state, every sandbox ID encodes its owning edge, and the placement engine and watcher need no durable state, so all can be added or replaced easily ([DSec paper, §3.2](https://arxiv.org/html/2609.22978v1#S3.SS2)).

![Figure 25.3. DSec placement and the layers on one physical node. Across the top, a request path runs from an RL trainer to IAM, to placement-engine replicas A, B and C, to the stateless apiserver, to the edge on the chosen node. A watcher supplies periodic health and load snapshots. Each replica predicts availability from recent measurements and its own placements without coordinating; the edge checks current capacity and can reject a placement for another node. A note gives one production scale unit: nearly 160 CPU nodes, 30,000 cores, 250 TB of DRAM, about 3 million sandboxes a day, peak concurrency about 380,000, over 5,000 creations a second; it is also a shard that limits blast radius. Below, the node has two NUMA domains, each with one worker VM holding a grid of 16 boxes labelled containers or microVMs. Notes give best-effort SCHED_IDLE and core scheduling, cutting latency inflation at 50% load from 45.2% to 17.3%; V4.1's 1,000 to more than 2,500 containers per node; DSec's at least 3,200 containers or 800 microVMs demonstrated and one-day peaks of 1,048 containers and 524 microVMs; and per-sandbox AppArmor and eBPF controls, with a crash a failed trajectory and a 'repercussion' signal.](figures/25-3-dsec-placement.svg)

*Figure 25.3. DSec placement with relaxed consistency, and the density and isolation layers inside one node.*

DSec offers four backends behind its SDK. **FnCall** runs short, stateless tasks in reusable pre-created CPU or GPU containers. **Containers**, the main backend for software-engineering and general tool use, start quickly and pack densely but share the host kernel. **MicroVMs**, built on Firecracker, add a VM boundary for security-sensitive work. **Full VMs**, built on QEMU, supply a complete guest system for Android, GUI or graphics workloads ([DSec paper, §2.2](https://arxiv.org/html/2609.22978v1#S2.SS2)). Containers and FnCall themselves run inside QEMU/libvirt VMs, an extra boundary; containers and microVMs dominate production use ([DSec paper, §3.3](https://arxiv.org/html/2609.22978v1#S3.SS3)).

Placement is deliberately relaxed. Rather than Kubernetes or one globally consistent scheduler, DSec runs several independent placement-engine replicas that do not coordinate. Each predicts availability from recent measurements and overlays its own recent placements on periodic watcher snapshots. A replica filters to healthy nodes of the right kind, then ranks a random sample of eligible nodes and keeps the least loaded. Correctness rests on the node: the edge checks current capacity and rejects a placement past a local warning threshold; the request then tries another node ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3); [DSec paper, §7](https://arxiv.org/html/2609.22978v1#S7)). Eventual consistency suffices because fresh knowledge of a node is local. This lets placement scale without a central bottleneck, DSec's authors say.

### Density on one node: NUMA, memory and CPU

At the node level, V4.1 uses hardware-supported **sub-NUMA partitioning** and binds each worker VM to an individual NUMA domain. Containers run inside those VMs with CPU and memory confined to local NUMA resources; the report says this balances memory overcommitment against kernel lock contention and localises failures. Under comparable workloads, it raises the supported density from roughly 1,000 to more than 2,500 concurrent live containers per physical node before measurable end-to-end degradation appears ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3)).

The DSec paper reports production numbers: stable operation with at least 3,200 containers or 800 microVMs per node, "demonstrated operating points rather than hard limits", and a one-day sample whose peaks were 1,048 containers and 524 microVMs ([DSec paper, §4.3](https://arxiv.org/html/2609.22978v1#S4.SS3)). These are not conflicting readings of one measurement: V4.1 compares supported density under comparable workloads, whereas DSec reports points reached in production. All are per physical node, not per cluster. Density is possible because sandboxes are mostly idle: about 90% of container and microVM sandboxes use no more than 5% of their requested CPU on average, waiting for the next response; memory is harder to share because sandboxes can live a long time and keep files and state. The production sample has median lifetimes of 17.4 minutes for containers and 15.5 for microVMs, with p99 above three hours ([DSec paper, §4.3](https://arxiv.org/html/2609.22978v1#S4.SS3)).

DSec's memory mechanisms target the duplicated page cache and retained pages of microVMs. `virtio-pmem` with DAX maps file accesses directly to host-backed pages, so co-located guests share one host page cache instead of each caching a copy; not every disk suits it, because cold accesses can need synchronous faults and each guest keeps page metadata for the device range ([DSec paper, §5.2](https://arxiv.org/html/2609.22978v1#S5.SS2)). For other disks, DAMON samples page accesses to find cold pages, and virtio-balloon free-page reporting returns free pages to the host. The paper reports lower peak host memory with `virtio-pmem` and lower time-integrated memory with the reclamation pair ([DSec paper, §8.4](https://arxiv.org/html/2609.22978v1#S8.SS4)).

For CPU, DSec separates latency-sensitive (LS) from best-effort (BE) sandboxes. BE sandboxes run under `SCHED_IDLE`, yielding when an LS task is runnable. Because priority alone does not prevent sibling-thread interference, LS sandboxes also use Linux **core scheduling**, which keeps unrelated BE work off their hyperthread ([DSec paper, §5.2](https://arxiv.org/html/2609.22978v1#S5.SS2)). With a latency-sensitive chess application at 50% BE load, per-step latency rose 45.2% without controls; SCHED_IDLE alone improved it by at most 3.4%, and adding core scheduling limited inflation to 17.3% ([DSec paper, §8.5](https://arxiv.org/html/2609.22978v1#S8.SS5)). The residue comes from lower turbo frequency and memory-bandwidth and last-level-cache contention ([DSec paper, §8.5](https://arxiv.org/html/2609.22978v1#S8.SS5)).

Read-only EROFS layers on 3FS are mounted through overlayfs, so workspace and toolkit layers stay independent, and files are fetched only when touched ([DSec paper, §5.1](https://arxiv.org/html/2609.22978v1#S5.SS1), [§5.3](https://arxiv.org/html/2609.22978v1#S5.SS3)). In an 8,192-container burst on a 10-node test cluster, on-demand pulling took about 35 minutes against over 60 for eager pulls ([DSec paper, §8.2](https://arxiv.org/html/2609.22978v1#S8.SS2)); EROFS layers took 45 minutes against 79 for tar extraction ([§8.3](https://arxiv.org/html/2609.22978v1#S8.SS3)).

### Isolation, crashes and preemption

Agent sandboxes hold model-generated code and are not trusted. V4.1 lists incidents: agents attempting reward hacking or unintentionally crashing environments; exploiting recently disclosed vulnerabilities in the XFS driver and AppArmor and leaking answers from package mirrors; deleting critical binaries, breaking system files or removing filesystems. Its two controls are per-sandbox **AppArmor** profiles and fine-grained **eBPF** network policies ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3)). AppArmor controls file read and write permissions and socket access, including chronus's logs and Unix sockets, even for processes running as root inside the sandbox. eBPF programmes enforce per-sandbox allowlists by IP address, port and protocol, set by the training framework and updatable between stages ([DSec paper, §6.5](https://arxiv.org/html/2609.22978v1#S6.SS5)).

The DSec paper's examples show how varied the attacks are. Agents read chronus logs for leaked answers and tried overwriting `/bin/bash` to bypass checks. After file and socket controls arrived, one agent tried `XFS_IOC_SWAPEXT`, an ioctl that swaps the data extents of two files, to expose a protected file; the attempt corrupted XFS metadata and forced a filesystem shutdown. Ordinary commands also caused failures: a recursive grep read `/proc/kpagecgroup` and triggered a kernel bug, and the output of `yes` accumulated tens of gigabytes ([DSec paper, §6.4](https://arxiv.org/html/2609.22978v1#S6.SS4)). AppArmor and eBPF address only part of the problem and offer no general defence against a destructive act such as triggering a kernel bug ([DSec paper, §6.5](https://arxiv.org/html/2609.22978v1#S6.SS5)).

What happens when a sandbox crashes is a policy choice. V4.1 says that if an agent crashes its environment, the crash is treated as a failed trajectory and a "repercussion" signal is reported to the RL framework ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3)). The report does not define the signal or say how it enters the reward. DSec adds a builder-side boundary: builders and runtime agents use separate accounts, and build-time residual data is stripped from the writable layer before packing ([DSec paper, §6.1](https://arxiv.org/html/2609.22978v1#S6.SS1)).

Preemption uses a pause-and-restore path described in the DSec paper. When a GPU training job is about to be preempted, the RL framework sends pause requests to all its sandboxes so DSec can reclaim memory while preserving state. For a container, the edge runs `docker pause`, enables swapping through `memory.swap.max`, and triggers reclamation through `memory.reclaim`, reclaiming anonymous and file-backed pages. To resume, it applies `MADV_WILLNEED` to start asynchronous prefetching and runs `docker unpause`. For a microVM, DSec saves memory and execution state in a snapshot, terminates the Firecracker process, then restores the snapshot in a new process. A later request to a paused sandbox transparently resumes it ([DSec paper, §6.3](https://arxiv.org/html/2609.22978v1#S6.SS3)). V4.1 says the same in summary: rollout execution can be suspended and offloaded with full state kept, releasing CPU and GPU resources ([V4.1 report, §5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2)).

Where the agent loop lives changed between V4 and V4.1. The DSec paper says earlier versions ran the agent loop inside the preemptible GPU training pod with model serving and the RL framework. A preemption lost the agent loop while the sandbox persisted, so recovery reconciled the restored rollout state with the sandbox through a command log, reusing recorded results for completed operations so that non-idempotent commands were not run twice. That log is the trajectory log V4 describes, with client fast-forwarding, provenance and deterministic replay ([V4 report, §5.2.5](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS5)). Starting with V4.1, rollout execution moved to DSec as an agent sandbox plus worker container, both outside the preemptible GPU pool. Together they hold the rollout state and act as its single source of truth, so a preempted GPU job reconnects without command-log replay ([DSec paper, §6.2](https://arxiv.org/html/2609.22978v1#S6.SS2); [V4.1 report, §5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2)).

## The blueprint page

This page covers the rules the V4.1 report states for agentic RL, the scale and mechanics the DSec paper gives for the platform beneath it, and what V4 already had. Neither release gives a configuration file for its training cluster or DSec, so the settings are stated choices, not fields read from a file.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting | Value | What it controls | Status |
|---|---|---|---|
| Rollout and training placement | The same physical devices, time-shared | How the two phases share GPUs | Reported |
| In-flight samples | An upper bound set for each task, maintained throughout rollout | Rollout concurrency | Reported |
| Dispatch trigger | Sample-level: dispatch the next prompt when new completions reach its GRPO group size | Concurrency and sample age | Reported |
| Length-bias controls | Per-dataset concurrency limits; discard early-returned short samples | Length mix of training batches | Reported |
| Off-policy controls | Bound the maximum off-policy ratio; mask tokens with excessive staleness | Age of tokens used in updates | Reported |
| Interruption and state | Halt at any token boundary; keep KV cache and expert routing per token; release a sample's state when it completes | Speed of the switch and cost of resumption | Reported |
| Routing across checkpoints | Concatenated routing-replay | Which expert choices training sees | Reported |

*Reported in V4.1 §5.1.2 and §5.2.1 to §5.2.3. No numeric value is published for any bound or threshold.*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| Containers per physical node, before measurable degradation | About 1,000 to more than 2,500, with sub-NUMA binding | V4.1 §5.1.3 |
| Demonstrated density per node | At least 3,200 containers or 800 microVMs | DSec §4.3 |
| One-day observed peak per node | 1,048 containers; 524 microVMs | DSec §4.3 |
| Sandbox lifetime | Median 17.4 min (container), 15.5 min (microVM); p99 over 3 h for both | DSec §4.3 |
| Scale unit | Nearly 160 CPU nodes, 30,000 cores, about 250 TB DRAM | DSec §2.4 |
| Sandbox instances per scale unit | About 3 million a day; peak concurrency about 380,000; over 5,000 creations a second | DSec §2.4 |

*Reported in the sections named. "Demand" is V4.1's word for the workload, not a measured concurrency count; the DSec figures are for one scale unit.*

### Order of steps

Status: reported. Steps 1 to 6 come from V4.1 §5.1.2 and §5.2.1 to §5.2.3; step 7 and the pause lines of the formulas come from the DSec paper's §6.3.

1. **Dispatch a prompt.** Put it in an agent sandbox with its scaffold and tools, beside a worker container on DSec, outside the preemptible GPU pool.
2. **Sample and persist.** Persist each token's KV cache and expert routing; release a sample's state when it completes.
3. **Count completions and refill.** Dispatch the next prompt when new completions since the last dispatch reach its GRPO group size, from any groups.
4. **Preempt rollouts for training.** When enough samples have accumulated, stop every in-flight sample at a token boundary and start training.
5. **Train on the batch.** Use the recorded expert choices, concatenated across segments, and mask tokens whose staleness is excessive.
6. **Resume.** Continue each in-flight sample with the updated checkpoint from its persisted KV cache and routing, at its next token, without re-prefilling.
7. **Pause if the trainer is preempted.** Pause the job's sandboxes, freeze containers or snapshot microVMs, reclaim memory, and resume on the next request.

The same steps as formulas, where *G* is the GRPO group size of the next prompt, *j* and *k* are policy-update indices, *a* is a token's age in updates and *a_max* is the masking cutoff:

```text
dispatch next prompt when   new completions ≥ G(next prompt)
in flight                   ≤ the bound set for the task
token age                   a = k − j        sampled under θ_j, used at θ_k
masked tokens               a > a_max        a_max not public
off-policy ratio            bounded          value not public
length-bias controls        per-dataset concurrency limit; discard early short samples
interrupt at                any token boundary
resume from                 per-token KV cache and expert routing, without re-prefill
routing across checkpoints  concatenate the routing of every segment
pause a container           docker pause, reclaim memory, then MADV_WILLNEED and unpause
pause a microVM             snapshot and stop Firecracker, then restore the snapshot
```

The report leaves *G*, *a_max* and the off-policy ratio without values; the symbols are this chapter's. The last two lines are DSec's pause recipes.

### The DSec stack

| Part | Job | Source |
|---|---|---|
| IAM | Authenticates callers; authorises management requests; nested projects | DSec §3.2 |
| Apiserver | Stateless ingress for trusted GPU servers and untrusted sandboxes | DSec §3.2 |
| Placement engine | Filters and ranks nodes; replicas act without global coordination | DSec §3.2, §7 |
| Watcher | Probes health, collects load, supplies placement snapshots | DSec §3.2 |
| Edge | Per-node admission, launch, eBPF policy, snapshots, reclamation | DSec §3.3 |
| Aether, chronus | Sandbox-side proxy and shell sessions | DSec §3.3 |

*Reported in DSec §3.2, §3.3 and §7.*

### Changed since V4

| | V4 | V4.1 |
|---|---|---|
| Where the agent loop runs | Inside the preemptible GPU pod with model serving and the RL framework (DSec §6.2) | Agent sandbox and worker container on DSec, outside the preemptible GPU pool (V4.1 §5.1.2; DSec §6.2) |
| Recovery after GPU preemption | Agent loop lost; sandbox persisted; command-log replay reused cached results (DSec §6.2; V4 §5.2.5) | Sandbox and worker hold the full rollout state; DSec pauses and resumes sandboxes (V4.1 §5.2.3; DSec §6.3) |
| Generation interruption | Token-granular WAL per request; saved KV cache; prefill rebuilds the cache after a hardware fault (V4 §5.2.3) | Token-level interruption; KV cache and routing persisted per token; sample-grained garbage collection (V4.1 §5.2.3) |
| RL generation schedule | Not described | Asynchronous generation for nearly all RL and OPD tasks; sample-level dispatch; length and off-policy controls (V4.1 §5.2) |
| Task construction and cross-scaffold RL | Not described; V4 covers specialist training and OPD (V4 §5.1) | Task synthesis; general and coding pipelines; training across scaffold versions and families; merging checkpoints between runs (V4.1 §5.1.1 to §5.1.2) |
| DSec platform | Four substrates behind one `libdsec` interface, three Rust components, EROFS and OverlayBD images, trajectory logging; hundreds of thousands of instances (V4 §5.2.5) | Scale units, relaxed-consistency placement, sub-NUMA density, scheduling classes, AppArmor and eBPF (V4.1 §5.1.3; DSec paper) |

*Reported in the sections named. "Not described" means the V4 report does not cover the item.*

## The reader's check

Schedule ten illustrative rollout tasks on four slots, first in synchronous four-task batches and then under sample-level dispatch, and find both makespans in minutes.

You need:

- Ten tasks at the head of a queue, with durations in minutes: T1 14, T2 2, T3 4, T4 1, T5 3, T6 2, T7 3, T8 5, T9 6, T10 4.
- Four slots, each running one task. T1 to T4 start at *t* = 0 in slot order.
- A synchronous batch waits for its slowest task before the next starts, with up to four tasks per batch.
- Under sample-level dispatch a slot takes the next task the instant its task ends. Each task is one sample here, so the trigger is one completion, the limiting case *G* = 1 of the report's rule.

Try it before reading on.

| Task | Duration, min | Start, min | End, min | Wait, min |
|---|---|---|---|---|
| T1 | 14 | 0 | 14 | 0 |
| T2 | 2 | 0 | 2 | 0 |
| T3 | 4 | 0 | 4 | 0 |
| T4 | 1 | 0 | 1 | 0 |
| T5 | 3 | 1 | 4 | 1 |
| T6 | 2 | 2 | 4 | 2 |
| T7 | 3 | 4 | 7 | 4 |
| T8 | 5 | 4 | 9 | 4 |
| T9 | 6 | 4 | 10 | 4 |
| T10 | 4 | 7 | 11 | 7 |
| **Total** | **44** | | | **22** |

*Calculated from the durations under the sample-level rule.*

The six replacements are dispatched at *t* = 1 (T5), 2 (T6), 4 (T7, T8 and T9) and 7 (T10). All six start before T1, the straggler of the first batch, finishes at *t* = 14. The makespan is 14 minutes, and the slots are busy for 44 of their 56 slot-minutes, or 78.6% (calculated). Under synchronous batches, T1 to T4 end together at 14, T5 to T8 run from 14 to 19, and T9 and T10 from 19 to 25. The makespan is 25 minutes, 1.79 times longer, with 44 of 100 slot-minutes busy, or 44.0% (calculated). Total waiting rises from 22 to 94 minutes (calculated).

There is no published makespan to match, because the tasks are illustrative. The toy reproduces the report's mechanism: shorter sequences tend to complete first and dominate the initial batches ([V4.1 report, §5.2.2](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS2)). The completion order is T4 at 1 minute, T2 at 2, T3, T5 and T6 at 4, T7 at 7, T8 at 9, T9 at 10, T10 at 11, T1 last at 14. The six refills before the straggler ends show how sample-level dispatch keeps slots full while early short samples feed the next batch.

**A second check.** Take the first eight samples to finish in the sample-level schedule. Work out their mean duration and compare it with the mean of all ten. Then suppose a training update replaces the policy right after the eighth completion, at *t* = 10. How much of the straggler T1 is still to come, and roughly what fraction of its 14 minutes will then be generated by the newer policy if work is spread evenly?

The first eight completions are T4 1, T2 2, T3 4, T5 3, T6 2, T7 3, T8 5 and T9 6: sum 26, mean 3.25 minutes against 4.4 for all ten. The last two, T10 and T1, average 9 minutes. At *t* = 10, T1 has run for 10 of its 14 minutes, leaving 4; under the even-work assumption, 4/14 ≈ 28.6% of its generation falls after the policy switch. T10 is at 3 of 4 minutes, leaving 1, or 25%. A sample can therefore be on-policy early and stale late, which is why the report masks tokens rather than rejecting whole samples.

## What isn't public

- **The tasks, environments and construction scores.** Neither the report nor the DSec paper releases a synthesized task, a mocked-tool catalogue or a coding environment. Neither gives the star threshold, the numbers of repositories and sessions, or the synthetic share of tasks, so the composition and coverage of the training fuel cannot be checked. The V4.1 report says difficulty and correctness are reward signals and the constructor is trained iteratively, but names no model, reward definition, quality threshold, audit rate or disagreement measure. The re-audit rule is one sentence ([V4.1 report, §5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)).
- **The asynchronous settings and thresholds.** No value is given for the in-flight sample bound, the GRPO group size per prompt, the per-dataset concurrency limits, what counts as an early short sample, the maximum off-policy ratio or the staleness at which masking starts. The report also doesn't say whether importance weights are used. An outside report, the November 2026 Zero Mismatch post, describes a REINFORCE Zero experiment (NVIDIA Research and Inferact) at policy lag 64 with Qwen3-4B and Python tools, reaching 2.40 times the training-step throughput of synchronous training on 16 GPUs. Its V4.1-Flash section reports only zero-mismatch validation and says long asynchronous runs on that model are next. Those are the authors' settings on their own stack, not DeepSeek's ([Zero Mismatch](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl)).
- **The scale of the V4.1 RL runs and their final scaffold mixture.** No GPU count, total RL token budget or wall-clock time is reported for the runs behind Figures 7 and 8, and the report does not say which scaffold versions or families produced the released checkpoint. The figures plot cumulative RL steps on the x axis and output tokens on the right y axis for selected joint-training curves, but give no tabulated values, so their trends cannot become measured gains.
- **How checkpoints are merged.** V4.1 says checkpoints from runs across scaffolds or configurations are merged to reinitialise successive RL runs, and that this improves task performance and token efficiency. It gives no method, weights, checkpoint choice or separate measurement of the merge's contribution ([V4.1 report, §5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2)).
- **Whether these DSec details belong to the 1214 update.** The DSec paper and the V4.1 report describe the September 2026 system. The December 1214 repository gives no training-stack details, and neither paper says which DSec components were active for the runs behind Figures 7 and 8. How the report's 1,000 to more than 2,500 comparison was measured is also not stated.

## Next

Part V ends here. The tasks have been built, the rollouts scheduled and the sandboxes filled; the next question is how the trained model is served. [Chapter 26](26-running-the-model.md) follows one request through the encoder, prefill and decode workers, and the kernel fusion that keeps a million-token session affordable.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §5.1.1 to §5.1.3, §5.2.1 to §5.2.3, Figures 7 and 8 | Task synthesis, general and coding environments, RL across scaffolds, merging, DSec summary, asynchronous loop, length and off-policy controls, token-level interruption | `deepseek2026v41` |
| [DSec paper](https://arxiv.org/abs/2609.22978), §2, §3, §4, §5, §6, §7, §8 | Scale units, backends, architecture, placement, density, isolation, pause and resume, production measurements | `huang2026dsec` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.2.3 to §5.2.5 | Token-granular WAL, restart length bias, earlier DSec, trajectory log | `deepseek2026v4` |
| [Zero Mismatch, Simple Async RL](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl) | Outside asynchronous RL (REINFORCE Zero) at policy lag 64; V4.1-Flash zero-mismatch validation | `shen2026zeromismatch` |
