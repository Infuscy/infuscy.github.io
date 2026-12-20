# 24. Post-training V4.1

*Part V, Post-training. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

An agent is asked to fix a small bug. A direct answer of a few hundred tokens will do. The same model, asked to repair a whole repository, may need thousands of reasoning tokens, many tool calls and repeated tests. A fixed thinking budget wastes either money or accuracy. DeepSeek-V4.1-Flash answers both requests with one set of weights and a number in the prompt, an effort level from 1 to 100. How that number is taught is the subject of this chapter. It follows the three reported stages, fine-tuning, reinforcement learning and on-policy distillation, explains the effort-conditioned reward and the many-teacher distillation objective, and checks what the reported evaluations can and cannot show.

**New to this?** Read from the top. The chapter uses the prompt that carries the effort level from [chapter 22](22-what-the-model-reads-and-writes.md) and the reward-learning terms from [chapter 23](23-learning-from-rewards.md), and recalls each term where it's first needed.

**Already know the standard SFT, RL and distillation pipeline?** Start at [A number from 1 to 100](#a-number-from-1-to-100), or at [the blueprint page](#the-blueprint-page). The first derives the exponential effort schedule and the 1/e rule; the second gathers the equations, statuses and changes from V4.

## The problem

An agent is asked to fix a bug. The patch may be three lines, but the trace that finds it can run from a few hundred tokens to many thousands. The service pays for every generated token and the user waits for every second. The same weights should think briefly on the easy request and for much longer on the hard one.

An answer's score is a poor guide to how long it should have been. On a hard question, a long correct trace deserves a high reward; on an easy one, the same trace wastes tokens, and a shorter correct one should win. One fixed length penalty cannot express both wishes. The answer in DeepSeek-V4.1-Flash is to make the requested effort an input: one checkpoint receives an effort level *b* from 1 to 100, the prompt states it, and the training reward depends on it. The final training stage then has to fold many specialised teachers into the same weights and keep that control.

The [V4.1 report](https://arxiv.org/html/2609.19969v1#S5.SS1) calls the recipe standard: supervised fine-tuning (SFT), then reinforcement learning (RL), then on-policy distillation (OPD). It says it refrains from introducing novel post-training algorithms, and locates the change in the data and environment pipeline instead. Three things make that recipe hard to carry out at this scale:

- **A length dial that is fair.** The reward must make shorter answers more attractive at low effort and longer answers more attractive at high effort, without comparing answers requested at different effort levels on one scale.
- **Many teachers, one set of weights.** More than 40 teachers may differ in domain, training stage and architecture. The student must take what each can teach without the teachers' weights being merged.
- **A dense signal that is affordable.** Reverse KL over the full vocabulary gives a less noisy gradient than a sampled-token estimate, but it needs a teacher distribution over more than 100,000 tokens at every position of long trajectories ([V4 report, §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2), [§5.2.2](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS2)).

## How it works

Figure 24.1 shows the three stages and the pipeline that feeds the middle one. It is a map of the report's account, not a compute timeline: the arrows show order, and no box carries a duration or a data count because the report gives neither.

### Three stages in order

![Figure 24.1. The post-training pipeline, read left to right. A grey box for the pre-trained base model, V4.1-Flash-Base, points to a blue box for stage 1, SFT, labelled imitate examples and data not described. A blue box for stage 2, RL, reads synthesised tasks and rewards + effort b. A blue box for stage 3, OPD, reads student's own tokens scored by over 40 teachers. Under the RL box, three pale green boxes form the data and environment pipeline: task synthesis, with problem, environment, verification, difficulty and correctness; filter and calibrate, with filtering and deduplication, difficulty calibration, curriculum balance; and rollouts at scale, with isolated DSec sandboxes, asynchronous generation and preemption-safe state. An upward arrow labelled feeds joins the middle box to the RL stage. Two lower panels summarise what each stage contributes. The left panel, Inside RL: the effort dial, lists: effort level b in 1 to 100 is added to the prompt; M responses sampled at each training effort level; rewards mean-centred within each (prompt, effort) group; length penalty r^len = −min{Cmax, k(b)·ℓ/Lnorm}; another effort value can be sent at inference. The right panel, Inside OPD: many teachers, one student, lists: over 40 teachers, different domains and stages; architectures may differ from each other and student; student samples its own trajectories, not teacher's; full-vocabulary reverse KL at each token position; mixture and active teachers may be reconfigured. A footer separates reported facts from withheld details. The drawing is not to scale; arrows show order, not compute.](figures/24-1-pipeline.svg)

*Figure 24.1. The three post-training stages and the data pipeline that feeds RL.*

The sequence starts from the pre-trained base model, V4.1-Flash-Base. SFT comes first; the report gives only its place in the order, not its data, size or learning rate ([V4.1 report, §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)). Next comes RL. The policy samples responses in synthesised tasks and is rewarded by the task's verification system, with the effort-dependent length term added on top ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)). [Chapter 25](25-training-agents-at-scale.md) covers the task pipeline, DSec sandboxes and asynchronous rollout that form this stage's infrastructure. Last comes OPD: datasets from all domains, over 40 teacher models scoring the student's own trajectories ([§5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4)).

| Stage | What the model learns from | Signal | Where V4.1 reports it |
|---|---|---|---|
| SFT | Fixed examples | Per-token imitation | §5.1, named only |
| RL | Its own rollouts in synthesised tasks and environments | Task reward plus an effort-indexed length penalty | §5.1.2, §5.1.4 |
| OPD | Its own trajectories, scored by teachers | Full next-token distributions from the active teacher | §5.2.4 |

*The stage order is reported in V4.1 §5.1. Calling SFT off-policy imitation, RL outcome feedback and OPD dense per-token feedback is standard background ([On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation)), not a V4.1 claim.*

The report's explanation for why this plain recipe improved is blunt: "systematic improvements in the scale, diversity, and verifiability of synthesized data and environments account for essentially all of the observed gains" ([V4.1 report, §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)). It gives no ablation that separates those factors; the claim is treated below. Its statement that "we refrain from introducing novel post-training algorithms" is also worth keeping in view. Group Relative Policy Optimization (GRPO) was published in 2024 ([GRPO](https://arxiv.org/abs/2402.03300)) and used by DeepSeek-R1 ([DeepSeek-R1](https://arxiv.org/abs/2501.12948)); MiniLLM studied on-policy distillation with reverse KL in 2023 ([MiniLLM](https://arxiv.org/abs/2306.08543)). V4.1's contribution is how existing pieces are conditioned, scaled and fed.

### What the data pipeline adds

The unit of construction is a task triplet: a problem, an environment and a verification system. Each task is judged on difficulty (is it non-trivial?) and correctness (are its three parts free of critical flaws?), and the model is trained iteratively to construct better tasks ([V4.1 report, §5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)). Once a task enters an RL run, the resulting trajectories become fresh evidence for another quality audit. For general agents the sources include internal and partner feedback, mocked tool interfaces and recorded failures. For coding agents they include filtered sessions and public GitHub repositories above a star threshold, turned into containerised tasks by agents that build, test, inspect and repair the environment ([§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)). [Chapter 25](25-training-agents-at-scale.md) follows that lifecycle; here only its place in the recipe matters.

This is where the report says the gains are. It contrasts a "fixed and unremarkable optimization procedure" with investment in synthesis, environment construction, filtering, deduplication and difficulty calibration ([V4.1 report, §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)). The reasoning is easy to state: a reward is only as informative as the task that produces it. A verified task at the right difficulty supplies a useful gradient; a trivial or hackable one supplies noise. The report offers this as a conclusion from practice, not as a theorem, and gives no controlled decomposition. The sandbox controls in [§5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3) and evaluation precautions in [§5.3.1](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS1) show that the pipeline does not remove reward hacking; it observes attempts and constrains them.

### What V4 already established

DeepSeek-V4 described a two-stage paradigm: independent domain specialists, each trained with SFT then RL, followed by a single student trained by on-policy distillation ([V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1), [§5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)). V4's RL used GRPO, and its distillation used "more than ten" teachers. V4.1 keeps that broad order but presents it as one standard recipe and describes no separate effort specialists. The details that follow are V4's unless V4.1 is named.

GRPO is the group-relative idea that V4.1 still uses. A prompt is answered several times; rewards within that group are compared with one another, and the group mean serves as a baseline, so no separate critic network is needed. V4.1 speaks of the "GRPO group size" ([§5.2.1](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS1)) and mean-centres rewards within each prompt and effort subgroup ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)); it does not print a GRPO objective or the advantage scaling. [Chapter 23](23-learning-from-rewards.md) derives the algorithm from its original paper.

V4 also described how it scored tasks that are hard to verify. Easy cases could use rule-based verifiers or test cases. For harder ones, V4 dispensed with a conventional scalar reward model and used a Generative Reward Model (GRM) with rubric-guided RL data. The actor network itself acts as the GRM, and RL is applied to the GRM as well as to generation, so judging and solving improve together ([V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)). A reward model that reasons before scoring is the broader idea studied by Liu et al. ([Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495)). V4.1 says its tasks carry a verification system and reward signals, but it does not mention a GRM ([§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)). Whether V4's GRM survives in V4.1 is not stated.

The last piece of V4 background is effort. V4 trained distinct specialists for three reasoning modes, non-think, Think High and Think Max, with different length penalties, context windows and response formats; Think Max also received a system instruction ([V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)). V4.1 instead makes effort a scalar input during RL and reports one checkpoint that can interpolate between its trained levels.

### Many teachers, one student

V4.1's last stage is multi-teacher on-policy distillation. Figure 24.2 sketches its loop: the student writes a trajectory; a teacher chosen for the sample's domain supplies a distribution over the next token at every position; the student is moved towards those distributions; then it writes again. The bars in the figure are illustrative, not measurements. The important arrows are that the tokens come from the student, while the target distributions come from the teacher.

![Figure 24.2. A top band headed Teacher pool: over 40 models contains six illustrative teacher chips, teacher 1 to teacher N with N > 40, labelled earlier stage, another stage, other architecture, another stage and more domains. The note at the right says different domains, stages and architectures. Below, a left card for the active teacher for this sample says a dataset from all domains selects it and its architecture need not match the student's; it shows the distribution π_E(v | prefix) over every token v in V as illustrative bars. A right card for the student shows seven token cells s1 to sT it sampled itself and the distribution πθ(v | prefix) over every token, also illustrative bars. Both feed a central card headed Reverse KL at each sampled position, over every token v, with the formula D_t = sum_v πθ(v) [log πθ(v) − log π_E(v)], a note that this uses the whole vocabulary, not only the sampled token, and that student trajectories make the prefixes on-policy. An arrow leads to a card reading Gradient update to θ: lower the reverse KL; teacher weights stay fixed, and a loop returns to the student. The drawing is not to scale. A footer repeats that the bars are illustrative and cites V4.1 §5.2.4 and V4 §5.1.2.](figures/24-2-many-teachers.svg)

*Figure 24.2. The on-policy distillation loop: student tokens, teacher distributions over the full vocabulary, and an update to the student alone.*

The scale and heterogeneity are what V4.1 reports as changed. The final full-vocabulary OPD job uses datasets from all domains and "over 40 teacher models" ([V4.1 report, §5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4)). Because training procedures differ across domains, the best teacher for a domain may come from a different stage of development, and teachers may differ architecturally from one another and from the student. V4 used "more than ten" ([V4 report, §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)). Architecture can differ because the loss compares output distributions; no teacher hidden state needs to line up with the student's. V4 calls this consolidation "logits-level alignment" ([§5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)).

A pool of that size is an infrastructure problem too. V4's scheduler stores teacher weights in centralised distributed storage, loads them on demand with ZeRO-like sharding, caches last-layer hidden states and reconstructs full logits through each teacher's prediction head, and orders samples by teacher so at most one head sits in device memory. A TileLang kernel computes the exact KL ([V4 report, §5.2.2](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS2)). V4.1 says its framework supports "an effectively unbounded number of architecturally heterogeneous teachers", with switching at negligible cost, and that OPD also uses asynchronous generation ([§5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4)).

The OPD stage can also change while it runs. DeepSeek says it continuously tracks model capabilities and may adjust the dataset mixture, per-dataset concurrency limits and active teachers. Synchronous training has clean batch boundaries for such changes; with asynchronous generation, samples produced under different configurations can be in flight together, so the infrastructure must make transitions consistent without stopping rollout or training ([V4.1 report, §5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4)). The report says this works; it does not say how a sample generated under an older mixture is assigned, scored or discarded.

### On-policy, reverse and full vocabulary

The loss behind Figure 24.2 is a reverse Kullback-Leibler (KL) divergence. V4 writes the multi-teacher objective as *L*_OPD(*θ*) = Σᵢ *w*ᵢ · *D*_KL(πθ ∥ πEᵢ), a weighted sum of divergences between the student πθ and each teacher πEᵢ ([V4 report, §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2), Eq. 29). V4.1 does not restate the objective; it says that the final OPD stage is full-vocabulary and uses over 40 teachers ([§5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4)). The student comes first inside the divergence, hence "reverse": it is *D*_KL(student ∥ teacher), not *D*_KL(teacher ∥ student). V4 says *w*ᵢ is typically set by the relative importance of the expert; no rule or values are given.

On-policy means that the prefix at each position comes from a trajectory the student wrote. V4 says that computing this reverse KL requires sampling training trajectories from the student πθ, and that this makes the learning on-policy ([§5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)). The teacher does not generate the text; it grades every next-token choice at the state the student actually reached. The distinction is standard: [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation) calls off-policy distillation learning from another model's states, and calls on-policy distillation dense per-token feedback on the student's own states. These are external descriptions of the method, not V4.1's evidence for it.

Reverse KL is a deliberate direction. MiniLLM replaced the forward divergence with reverse KL so that a student would not overestimate the teacher's low-probability regions ([MiniLLM](https://arxiv.org/abs/2306.08543)). Reverse KL is mode-seeking: putting student probability where the teacher has almost none is heavily penalised, while the student is not forced to spread mass over regions the teacher barely uses. V4 and V4.1 adopt this direction and cite the same line of work.

At a single position, with prefix *s* from a student trajectory and vocabulary *V*, the reverse KL is *D* = Σᵥ πθ(*v* | *s*) · [log πθ(*v* | *s*) − log πE(*v* | *s*)], where the sum runs over every token *v*. V4 says earlier on-policy distillation work usually simplified this full-vocabulary loss to a token-level estimate, using the sampled token's log-ratio as a per-token advantage inside an RL loss. That is cheaper, but it gives high-variance gradient estimates and unstable training. V4 therefore computes full-vocabulary logit distillation, preserving the complete distribution ([§5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)). A two-token example shows the noise. Suppose the student gives 0.5 to each token and the teacher gives 0.9 and 0.1. The exact reverse KL is 0.5 × log(0.5 ÷ 0.9) + 0.5 × log(0.5 ÷ 0.1) = 0.511 nats. A one-token sample contributes either log(0.5 ÷ 0.9) = −0.588 or log(0.5 ÷ 0.1) = 1.609 (calculated). Averaged over samples it approaches 0.511, but each update sees one of two very different numbers. Full-vocabulary distillation evaluates the sum in one pass.

Two kinds of averaging are worth keeping apart. Full vocabulary makes the average over next-token choices exact at each visited prefix; it does not make the average over prefixes exact, because those prefixes are still sampled from the student. Both choices are part of "on-policy full-vocabulary reverse KL". The teacher scheduler described above is how V4 makes full-vocabulary OPD affordable, and V4.1 says its infrastructure carries that to over 40 teachers.

### A number from 1 to 100

V4.1 calls *b* a scalar effort level and an explicit conditioning signal during RL. It applies to both single-turn reasoning and multi-turn agentic tasks. The report prepends an instruction beginning `Reasoning Effort: {effort}` to the system prompt and says that the range is 1 to 100, with higher values requesting more thorough reasoning ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)).

For each training prompt *x* and each training effort level *b* in a finite set B, the policy samples *M*ᵦ responses at that prompt and effort ([V4.1 report, §5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4), Eq. 8). Responses sharing the same prompt and effort form a subgroup. Rewards are mean-centred within that subgroup to compute group-relative advantages, so responses at different effort levels are never compared directly. The arrangement keeps each comparison between answers to the same question at the same request, and removes any term shared by every answer in the group. What remains is the difference between answers: their task outcomes and their lengths. Because the coefficient of the length term falls as *b* rises, the shorter of two otherwise comparable answers is relatively more attractive at low effort than at high effort.

The reported part of the reward is the length penalty *r*^len = −min{Cmax, *k*(*b*) · *ℓ* ÷ Lnorm}, added to the response's reward ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4), Eq. 9). Here *ℓ* is the number of reasoning tokens, Lnorm is a reference length and Cmax caps the deduction. The coefficient is *k*(*b*) = k0 · exp(−(*b* − bmin) ÷ *τ*), with *τ* = *λ* · Δb̄ ([Eq. 10](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)). bmin is the lowest training effort, Δb̄ is the average spacing between training effort levels, and *λ* controls how quickly the penalty decays. k0 sets the overall pressure towards shorter reasoning; a smaller *τ* makes the penalty decay faster as effort rises and tends to separate the effort levels more strongly ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)). The total reward also contains the task's own reward, whose form and weight are not given.

The coefficient is a price, not a hard budget. A long correct answer can still earn more than a short wrong one. Cmax limits how much any trajectory can lose to this term, so an extremely long trajectory cannot be penalised without bound. At deployment, training uses only a finite set of effort levels, but intermediate values can elicit interpolated behaviour. The public API exposes three presets, low = 50, high = 75 and max = 100, while the scalar interface runs from 1 to 100; switching settings requires no change to the weights or decoding configuration ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4), [Table 2](https://arxiv.org/html/2609.19969v1#S5.T2)). The report does not say which effort levels made up B.

### Why the token price decays exponentially

The name "token price" is a metaphor for *k*(*b*) ÷ Lnorm, the reward lost per reasoning token before the cap. Equation 10 has a direct consequence: raising *b* by *τ* multiplies *k* by e⁻¹ = 0.3679, so the price of a token falls to 36.79% of its previous value (calculated). That is the 1/e relation the reader's check exercises. Since *τ*, bmin and k0 are not published, the relation does not say what effort increase cuts the price to 37% in practice.

Appendix C gives the schedule a marginal-utility motivation. Fix a problem *x* and let *p*ₓ(*ℓ*) be the probability that it is solved after *ℓ* reasoning tokens. In the uncapped region, the preferred length `ℓ*_x(b)` maximises *p*ₓ(*ℓ*) − *k*(*b*) · *ℓ* ÷ Lnorm (Eq. 13). At an interior optimum, the marginal gain in solve probability from one more token equals its price: the derivative `p′_x(ℓ*_x(b))` equals *k*(*b*) ÷ Lnorm (Eq. 14). Appendix C then assumes that the marginal gain itself decays exponentially, *p*′ₓ(*ℓ*) ≈ *a*ₓ · exp(−*ℓ* ÷ *s*ₓ), with *a*ₓ and *s*ₓ positive (Eq. 15). Substituting *k*(*b*) into the first-order condition, taking logs and solving gives `ℓ*_x(b)` ≈ *C*ₓ − *s*ₓ · log k0 + (*s*ₓ ÷ *τ*) · (*b* − bmin), where *C*ₓ = *s*ₓ · log(*a*ₓ · Lnorm) (Eq. 16).

In words, the exponential price is the inverse of an exponential marginal benefit. If each extra token buys a factor e less solve probability every *s*ₓ tokens, then lowering the price by a factor e buys about *s*ₓ more tokens. Raising effort by *τ* lowers the price by exactly e⁻¹, so it adds about *s*ₓ predicted tokens. k0 shifts the whole schedule: a larger k0 shortens preferred reasoning at every effort. *τ* sets the slope: a larger *τ* means more effort is needed for the same change in price, so length responds less to a unit change in effort. Figure 24.3 draws both parts: the coefficient against effort, and the deduction against length with its cap.

![Figure 24.3. Two stacked plots drawn from the report's equations with illustrative constants, not reported settings: bmin = 25, τ = 25, k0 = 0.5, Lnorm = 10,000 tokens and Cmax = 2 reward points. Panel A plots the normalised token-price coefficient k(b)/k0 from 0 to 1 against requested effort b from 25 to 100. A green curve falls from 1.000 at b = 25 to labelled values 0.368 at b = 50, 0.135 at b = 75 and 0.0498 at b = 100. A note says each step of τ multiplies k by 1/e; τ is 25 here. The API tiers low, high and max sit beneath b = 50, 75 and 100. Panel B plots the length deduction from 0 to 2 against reasoning tokens from 0 to 120k. Four rising lines then flatten at the dashed cap Cmax = 2: b = 25 in orange reaches the cap at 40k tokens, b = 50 in blue at 108.7k, while b = 75 in green and b = 100 in grey stay below the cap over the plotted range. A footer repeats the deduction formula, the uncapped local-model result that preferred length is affine in b with slope sx/τ, and the 1/e relation. The curves are equations, not measured model behaviour.](figures/24-3-effort-curves.svg)

*Figure 24.3. The effort dial from Equations 10 and 11, drawn with illustrative constants that are not DeepSeek's settings.*

The derivation assumes that the cap is inactive. The deduction reaches Cmax when *k*(*b*) · *ℓ* ÷ Lnorm reaches Cmax, at *ℓ* = Cmax · Lnorm ÷ *k*(*b*). Because *k* falls as effort rises, the cap binds earliest at the lowest effort. Once it binds, an extra token costs no reward at all; the first-order condition no longer describes the optimum, and Appendix C says the capped region must be treated separately. The illustrative numbers in Figure 24.3 put the crossing at 40,000 tokens for *b* = 25 and at 108,731 for *b* = 50, with the higher efforts not reaching it within the plot (calculated).

Appendix C is careful about the status of this argument. It calls the derivation "a local reward-level approximation, not a claim that measured average lengths must be linear or pointwise monotonic". Realised behaviour can deviate because the effort instruction may itself change the reasoning strategy, generation is stochastic, agent trajectories contain different numbers of turns, and subgroup reward normalisation changes the strength of optimisation ([Appendix C](https://arxiv.org/html/2609.19969v1#A3)). The smooth curves in Figure 24.3 come from the equations, not measurements.

### What the evaluations show

DeepSeek's evidence for the dial is its own evaluation of V4.1-Flash at effort values from 25 to 100 ([Figure 9](https://arxiv.org/html/2609.19969v1#S5.F9), [§5.3.2](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS2), [§5.3.3](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS3)). The report's headline endpoints are in the table below.

| Evaluated set | Metric | Effort 25 | Effort 100 | Change |
|---|---|---|---|---|
| Average of eight reasoning benchmarks | Pass@1 | 67.1% | 76.3% | +9.2 points (+13.7%) |
| DeepSWE v1.1, mini-SWE | Resolved | 66.0% | 74.2% | +8.2 points (+12.4%) |
| Terminal-Bench 2.1, DeepSeek Harness Minimal | Pass@1 | 82.4% | 90.6% | +8.2 points (+9.95%) |

*Reported in V4.1 §5.3.2 and Figure 9; point and relative changes calculated. The eight benchmarks are AIME 2026, Apex 2025 Shortlist, GPQA Diamond, HLE, IMO-AnswerBench, LiveCodeBench, MathArena Apex and SimpleQA-Verified. The report states the cost of these comparisons as roughly 2.5× more output tokens.*

Those are rises of 9.2, 8.2 and 8.2 points, or 13.7%, 12.4% and 9.95% relative to the effort-25 score (calculated). The report puts the cost at about 2.5× more output tokens ([§5.3.2](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS2)). It adds that gains are front-loaded: the 60 to 80 range already recovers most of the accuracy of the maximum setting at less than half its token budget, whereas the final step to effort 100 lengthens agent trajectories by 1.6 to 1.8× for only marginal improvements. The report suggests reserving max for the most challenging tasks. These statements describe [Figure 9](https://arxiv.org/html/2609.19969v1#S5.F9); the text prints no per-tier table, so only the endpoints above and the stated ranges can be checked from the text.

The average hides very different responses. Appendix B.3 reports that raising effort from 25 to 100 scales output on each of the eight reasoning benchmarks by 2.0 to 3.1×; for example, AIME 2026 goes from 4,600 to 11,400 tokens per response and MathArena Apex 2025 from 29,100 to 86,100. Accuracy changes unevenly too: MathArena Apex 2025 gains 40.3 points, from 25.3% to 65.6%, while GPQA Diamond gains 1.3 points and LiveCodeBench 2.6; AIME 2026 reaches 100% ([Appendix B.3](https://arxiv.org/html/2609.19969v1#A2.SS3)). One setting therefore does not buy the same improvement on every task.

The report also says that effort control learned on single-response reasoning transfers "faithfully" to long-horizon agentic trajectories ([§5.3.2](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS2)). Appendix B.2 qualifies that: across three scaffolds and two coding benchmarks, mean output tokens grew monotonically with effort in every pair, but Pass@1 tracked it only loosely and was not monotone at intermediate settings in most panels. Near saturation on Terminal-Bench 2.1, scaffold choice can matter as much as effort tier ([Appendix B.2](https://arxiv.org/html/2609.19969v1#A2.SS2)). The monotone accuracy statement in §5.3.3 belongs to the report's stated setups, not every harness. All these are DeepSeek's own runs; [chapter 29](29-measuring-the-model.md) takes up what benchmark scores can show.

## The blueprint page

This page covers the reported post-training recipe for V4.1-Flash: the stage order, the effort-conditioned reward, the full-vocabulary distillation interface and the changes from V4. V4.1 supplies the effort and pipeline; V4 supplies the OPD objective and teacher scheduler. The report describes the September release, not the December 1214 weights.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in the V4.1 report | Value | What it sets | Status |
|---|---|---|---|
| Stage order | SFT, then RL, then OPD | The order of the three training stages | Reported |
| Base model | V4.1-Flash-Base | The pre-trained model entering SFT | Reported |
| Effort input | `Reasoning Effort: {effort}` prepended to the system prompt | The conditioning signal seen by the policy | Reported |
| Effort scale | integers from 1 to 100 | Requested effort; higher asks for more thorough reasoning | Reported |
| Training effort set | a finite set B | Effort levels sampled during RL | Reported |
| Reward subgroup | responses with the same prompt and effort | The set whose rewards are mean-centred for advantages | Reported |
| Length penalty | r^len = −min{Cmax, k(b)·ℓ/Lnorm} | Deduction added to a response's reward | Reported |
| Penalty coefficient | k(b) = k0·exp(−(b − bmin)/τ) | Coefficient of the length penalty | Reported |
| Effort spacing | τ = λ·Δb̄ | The effort step that multiplies the coefficient by e⁻¹ | Reported |
| Distillation stage | final full-vocabulary OPD over datasets from all domains | The last stage before deployment | Reported |
| Teachers | over 40 teacher models | Models whose distributions the student matches | Reported |

*Status: reported in V4.1 §5.1, §5.1.4 and §5.2.4. The e⁻¹ factor follows from Equation 10 (calculated).*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| API effort values | low = 50, high = 75, max = 100 | V4.1 Table 2, §5.3.3 |
| Effort values evaluated | 25 to 100 | V4.1 Figure 9, §5.3.2 |
| Teachers in the final OPD stage | over 40 | V4.1 §5.2.4 |
| Teachers in V4's OPD | more than ten | V4 §5.1.2 |
| Output-token growth, effort 25 to 100 | 2.0 to 3.1× on each reasoning benchmark | V4.1 Appendix B.3 |
| Accuracy at 25 and 100 | 67.1% to 76.3% reasoning; 66.0% to 74.2% DeepSWE; 82.4% to 90.6% Terminal-Bench 2.1 | V4.1 §5.3.2 |
| Cost of those comparisons | about 2.5× more output tokens | V4.1 §5.3.2 |

*Reported by DeepSeek in its own evaluations. The final column gives the report section; the values are not independently reproduced here.*

### Order of steps

Status: the stage order and the RL reward are reported in V4.1 §5.1 and §5.1.4; the OPD objective and the full-vocabulary argument are reported for V4 in §5.1.2, and V4.1 says its final stage is full-vocabulary OPD in §5.2.4. The training effort set B, the response counts, the SFT data and the optimiser settings are not given.

1. **Fine-tune the base model.** Start from V4.1-Flash-Base and run SFT. The report gives only the stage's place in the order.
2. **Synthesise tasks and environments.** Build task triplets of problem, environment and verification system; filter, deduplicate and calibrate difficulty. They feed RL and are re-audited from new trajectories ([§5.1](https://arxiv.org/html/2609.19969v1#S5.SS1), [§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)).
3. **Sample effort-conditioned rollouts.** For each training prompt *x* and each effort level *b* in B, sample *M*ᵦ responses from the policy conditioned on the effort instruction ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4), Eq. 8).
4. **Score each response.** Add the length penalty to the task reward. The deduction is capped at Cmax and grows with *ℓ* through *k*(*b*) ([Eq. 9](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)).
5. **Form group-relative advantages.** Mean-centre rewards among responses that share the prompt and effort, never across effort levels ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)).
6. **Update the policy and continue RL.** The report describes large-scale asynchronous RL, model merging between runs, and a sandbox and worker that separate long-lived rollouts from training scheduling ([§5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2)); [chapter 25](25-training-agents-at-scale.md) gives details.
7. **Run the final on-policy distillation.** Sample student trajectories, choose the teacher for the sample's domain, and compute reverse KL over the full vocabulary at each position ([V4.1 report, §5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4); [V4 report, §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)).
8. **Update the student and reconfigure as needed.** Teachers stay fixed. Dataset mixture, per-dataset concurrency limits and active teachers may change during training without stopping rollout or training ([§5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4)).
9. **Deploy at a chosen effort.** Put the chosen effort in the system prompt. The API offers 50, 75 and 100; intermediate values are reported for inference, with no change to weights or decoding ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)).

The same steps as formulas, with symbols defined after the block:

```text
Stage order: SFT → RL → OPD

For each training prompt x and effort b ∈ B, sample M_b responses:
  z_{b,j} ~ πθ(· | x, b),        b ∈ B,  j = 1, …, M_b                (V4.1 Eq. 8)
  r^len_{b,j} = −min{ Cmax, k(b) · ℓ_{b,j} / Lnorm }                 (V4.1 Eq. 9)
  k(b) = k0 · exp(−(b − bmin) / τ),        τ = λ · Δb̄              (V4.1 Eq. 10)
  advantages: rewards mean-centred within each (x, b) subgroup
  k(b + τ) / k(b) = e^−1 = 0.3679

Appendix C, for a fixed problem x with solve probability p_x(ℓ):
  ℓ*_x(b) ∈ argmax_{ℓ ≥ 0} [ p_x(ℓ) − k(b) · ℓ / Lnorm ]             (Eq. 13)
  p'_x(ℓ*_x(b)) = k(b) / Lnorm                                       (Eq. 14)
  p'_x(ℓ) ≈ a_x · exp(−ℓ / s_x),     a_x > 0,  s_x > 0            (Eq. 15)
  ℓ*_x(b) ≈ C_x − s_x · log k0 + (s_x / τ) · (b − bmin)            (Eq. 16)
  ℓ*_x(b2) − ℓ*_x(b1) ≈ (s_x / τ) · (b2 − b1)                      (Eq. 17)
  C_x = s_x · log(a_x · Lnorm)

Multi-teacher on-policy distillation (V4 Eq. 29; V4.1 uses full-vocabulary OPD):
  L_OPD(θ) = Σ_{i=1}^{N} w_i · D_KL(πθ ∥ πE_i)
  at one position t, prefix s_t from a student trajectory y ~ πθ:
  D_t(θ) = Σ_{v ∈ V} πθ(v | s_t) · [ log πθ(v | s_t) − log πE(v | s_t) ]
```

The block leaves out the rest of the reward, the exact advantage normalisation, the rule for weighting or assigning teachers and the teacher scheduler described above, because the reports do not give them or because they sit in V4's separate engineering section ([§5.2.2](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS2)). The Appendix C lines assume an interior optimum with the penalty cap inactive.

In the block, *x* is a training prompt, *b* an effort level, B the finite set of training effort levels, *M*ᵦ the number sampled at *b*, and *z*_{b,j} response *j*. *ℓ*_{b,j} is the number of reasoning tokens, Lnorm the reference length, Cmax the cap, k0 the coefficient at bmin, bmin the lowest training effort, Δb̄ the average spacing between training effort levels, and *λ* the decay rate, so *τ* has effort units. In Appendix C, *p*ₓ(*ℓ*) is the probability of solving problem *x*, *a*ₓ and *s*ₓ are positive constants, *p*′ₓ is the derivative of *p*ₓ, and `ℓ*_x(b)` is the preferred length. In the distillation lines, *N* is the number of teachers, *w*ᵢ their weights, πθ the student, πEᵢ teacher *i*, *t* a token position, *s*ₜ the prefix, *y* a student trajectory and *V* the vocabulary. Appendix C writes the deduction as Eq. 11 and the coefficient as Eq. 12; its *x* is the problem.

### Changed since V4

| | V4 | V4.1 |
|---|---|---|
| Reported recipe | Domain specialists, each SFT then RL with GRPO; then unified OPD ([V4 §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1), [§5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)) | Standard SFT, then RL, then OPD; the report says it introduces no novel post-training algorithm and locates the change in data and environments ([V4.1 §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)) |
| Reasoning effort | Three modes (non-think, Think High, Think Max) as separate specialists, with different length penalties and context windows; Think Max adds a system instruction ([V4 §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)) | One scalar *b* from 1 to 100, prepended to the system prompt during RL; API tiers 50, 75 and 100 ([V4.1 §5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4), [Table 2](https://arxiv.org/html/2609.19969v1#S5.T2)) |
| Length control | Per-mode length penalties and context windows; no shared formula printed | Capped exponential penalty indexed by *b* (Eqs. 9 and 10); advantages mean-centred within each prompt and effort subgroup |
| Hard-to-verify rewards | Generative Reward Model: the actor acts as judge and is trained with RL on rubric-guided data ([V4 §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)) | Tasks carry a verification system and reward signals ([V4.1 §5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)); no GRM is mentioned |
| Teachers | More than ten domain-specific experts ([V4 §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)) | Over 40 teacher models from all domains, possibly from different stages and architectures ([V4.1 §5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4)) |
| Distillation | Reverse KL on student trajectories; full-vocabulary logits; more than ten teachers ([V4 §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2), [§5.2.2](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS2)) | Final full-vocabulary OPD with asynchronous generation; supports effectively unbounded heterogeneous teachers and dynamic reconfiguration ([V4.1 §5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4)) |
| Data | Domain-specific SFT and RL data and reward signals; not counted | Large-scale automated task synthesis, environments, filtering and difficulty calibration ([V4.1 §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1), [§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)) |
| Effort at inference | Separate mode checkpoints and response formats | Same checkpoint takes *b* in the prompt; intermediate values at inference; no weight or decoding change ([V4.1 §5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)) |

*Status: reported in the sections cited. The effort-conditioned reward formula is V4.1's; V4 §5.1 prints no such equation.*

## The reader's check

Work out what happens to the token-price coefficient when the requested effort rises by *τ*, and what the same arithmetic implies for a concrete scale. You need:

- The report's coefficient *k*(*b*) = k0 · exp(−(*b* − bmin) ÷ *τ*), with *τ* = *λ* · Δb̄ ([V4.1 report, §5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4), Eq. 10).
- Illustrative values bmin = 25, *τ* = 25, k0 = 0.5 reward points, Lnorm = 10,000 tokens and Cmax = 2 reward points. These are chosen for the arithmetic; none is a reported setting.
- The mapping of API tiers to effort: low = 50, high = 75, max = 100 ([Table 2](https://arxiv.org/html/2609.19969v1#S5.T2)).
- The definition *r*^len = −min{Cmax, *k*(*b*) · *ℓ* ÷ Lnorm} ([Eq. 9](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)).

Try it before reading on.

| Rise in effort | Working for the ratio | Ratio to the original k |
|---|---|---|
| *b* to *b* + *τ* | exp(−*τ* ÷ *τ*) | e⁻¹ = 0.3679 |
| *b* to *b* + 2*τ* | (e⁻¹)² | e⁻² = 0.1353 |
| *b* to *b* + 3*τ* | (e⁻¹)³ | e⁻³ = 0.04979 |
| **Three steps of *τ*** | **(e⁻¹)³** | **0.04979, so 4.98% remains** |

*Calculated from Equation 10. The ratio depends on the effort step divided by τ, not on the starting effort.*

The answer is e⁻¹ = 0.3679, or 36.79%. The report states the same rule in words: "Increasing b by τ multiplies the penalty coefficient by e−1" ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)). The step that gives this ratio is *τ*, not any fixed change in effort. For a general rise Δ*b*, the ratio is exp(−Δ*b* ÷ *τ*). Since *τ* = *λ* · Δb̄ is not published, the 37% step cannot be converted into effort points from the report alone.

| Effort *b* | *k*(*b*), reward points | Deduction on 10,000 tokens | Cap binds at *ℓ* = Cmax · Lnorm ÷ *k*(*b*) |
|---|---|---|---|
| 25 | 0.5000 | 0.5000 | 40,000 |
| 50 | 0.1839 | 0.1839 | 108,731 |
| 75 | 0.06767 | 0.06767 | 295,562 |
| 100 | 0.02489 | 0.02489 | 803,421 |

*Calculated from the illustrative values above. The coefficients are k0 × 1, k0 × e⁻¹, k0 × e⁻² and k0 × e⁻³; the cap columns are Cmax × Lnorm ÷ k(b). None of these settings is reported.*

The illustrative scale makes the 1/e rule visible. With bmin = 25 and *τ* = 25, the API tiers at 50, 75 and 100 sit at e⁻¹, e⁻² and e⁻³ of k0. That alignment is a convenience of the chosen numbers, not a reported property: bmin and *τ* are unknown. The table also shows the cap moving out of reach. At *b* = 25 it binds at 40,000 tokens; at *b* = 100 it would need 803,421.

**A second check.** Rebuild Appendix C's length slope from its first-order condition. You need *p*′ₓ(*ℓ*) ≈ *a*ₓ · exp(−*ℓ* ÷ *s*ₓ) from Eq. 15 and `p′_x(ℓ*_x(b))` = *k*(*b*) ÷ Lnorm from Eq. 14. Substitute *k*(*b*) = k0 · exp(−(*b* − bmin) ÷ *τ*), take natural logarithms and solve for `ℓ*_x(b)`. The left side gives log *a*ₓ − `ℓ*_x(b)` ÷ *s*ₓ; the right side gives log k0 − (*b* − bmin) ÷ *τ* − log Lnorm. Rearranging gives `ℓ*_x(b)` = *s*ₓ · log(*a*ₓ · Lnorm) − *s*ₓ · log k0 + (*s*ₓ ÷ *τ*) · (*b* − bmin), which is *C*ₓ − *s*ₓ · log k0 + (*s*ₓ ÷ *τ*) · (*b* − bmin). The slope is *s*ₓ ÷ *τ*, so `ℓ*_x(b₂) − ℓ*_x(b₁)` = (*s*ₓ ÷ *τ*) · (*b*₂ − *b*₁). If *s*ₓ = 1,500 tokens and *τ* = 25, an effort rise of 10 predicts 1,500 ÷ 25 × 10 = 600 more reasoning tokens (calculated). The factor is a fraction in the typeset Eq. 16 and in the HTML's MathML, *s*ₓ ÷ *τ*; a plain-text copy of the page can drop the fraction bar and make it look like a product.

## What isn't public

- **The SFT data and settings.** V4.1 names SFT only as the first stage. It gives no dataset size, source, filtering rule, number of examples, epochs or learning rate, and does not say whether its SFT data resembles the high-quality domain-specific data V4 used for specialists ([V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)).
- **Most of the RL objective and its settings.** The report prints the length penalty but not the rest of the reward, its weight, *M*ᵦ, the members of B, group normalisation, clipping, a KL anchor, learning rate, batch size, rollout budget or compute. It mentions a "GRPO group size" in its dispatcher ([§5.2.1](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS1)) without giving it. Open recipes such as [DAPO](https://arxiv.org/abs/2503.14476) publish such choices, but they are not V4.1's.
- **Every constant in the effort schedule.** k0, *λ*, Δb̄, *τ*, bmin, Lnorm and Cmax are not given, nor the training effort levels or how many responses each level sampled. The 1/e rule therefore cannot be turned into effort points or token counts, and the alignment of 50, 75 and 100 with e⁻¹, e⁻² and e⁻³ in Figure 24.3 and the reader's check is illustrative. No measurement of interpolation error between training levels is published.
- **The teacher list and the distillation rule.** "Over 40" is the only count. The report does not identify the teachers, their sizes, architectures or training stages, the domain-to-teacher mapping, how teachers are chosen for a sample, how their weights are set, what is in "datasets from all domains", or how samples produced under different configurations during asynchronous reconfiguration are handled. It also does not say whether the GRM from V4 is still used for hard-to-verify tasks, so no attribution to a particular teacher or mixture is possible.
- **Evidence for the data-scale claim, and safeguards after training.** V4.1 says the scale, diversity and verifiability of synthesized data and environments account for essentially all gains under a fixed optimisation procedure ([§5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)), but it publishes no ablation, no compute-matched comparison and no per-stage attribution. The report describes reward-hacking attempts and DSec controls during training ([§5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3)) and evaluation precautions ([§5.3.1](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS1)); it gives no rates of hacking or details of safeguards in the hosted service.
- **A post-training report for 1214 and an independent test.** The technical report describes the September V4.1-Flash release; the December 1214 checkpoint has no equivalent report, and [chapter 30](30-what-changed-in-1214.md) can establish only what changed in its files and model card. All the effort trade-offs above are DeepSeek's own runs, with no independent replication and no raw per-effort table.

## Next

One model now carries the effort dial, over 40 teachers have been folded into it, and the recipe has been followed without a new learning algorithm. None of that explains how the RL stage can sample enough long, tool-using tasks to train it. [Chapter 25](25-training-agents-at-scale.md) follows the task lifecycle from synthesis and environment construction through DSec's sandboxes and the asynchronous scheduler that keeps slow rollouts from idling the GPUs.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §5.1, §5.1.1, §5.1.3, §5.1.4, §5.2.1, §5.2.4, §5.3.1 to §5.3.3, Appendix B.2, Appendix B.3, Appendix C, Table 2, Figure 9 | Pipeline, data emphasis, effort conditioning, reward equations, API tiers, teachers, evaluation endpoints, 1/e relation | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.1.1, §5.1.2, §5.2.2 | Specialists, reasoning modes, GRM, reverse-KL OPD, full-vocabulary rationale, teacher scheduling | `deepseek2026v4` |
| [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation) | On-policy versus off-policy feedback, dense per-token signal, external background | `lu2025opd` |
| [MiniLLM](https://arxiv.org/abs/2306.08543) | Reverse KL for generative distillation, external background | `gu2023minillm` |
| [DeepSeekMath](https://arxiv.org/abs/2402.03300) | GRPO background | `shao2024grpo` |
| [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | GRPO use before V4.1, background | `deepseek2025r1` |
| [Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495) | Background on reward models that reason before scoring | `liu2025grm` |
| [DAPO](https://arxiv.org/abs/2503.14476) | An open RL recipe standing in for withheld settings, not V4.1's | `yu2025dapo` |
