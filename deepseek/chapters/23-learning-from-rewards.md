# 23. Learning from rewards

*Part V, Post-training. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

A model trained only to predict the next token has no reason to prefer a correct answer to a fluent wrong one. Post-training supplies the missing signal: demonstrations, then scalar rewards, then a teacher's per-token distribution. The question is how a score arriving after a whole answer safely changes the model that wrote it. The chapter supplies the arithmetic: a group's advantages, a clipped ratio and a KL penalty, and what DeepSeek's papers report.

**Can you answer these three questions?** If you can, skip this chapter.

1. What does an example teach a model, and what does a reward add that an example cannot?
2. What do the old policy, the reference policy and the clip each protect, and how does a group replace PPO's critic?
3. For four answers with rewards 1, 0, 0, 0, what are their GRPO advantages, and how did DeepSeek-R1 obtain its rewards?

If not, read from the top. [Chapter 3](03-predicting-the-next-token.md) covers next-token prediction, [chapter 4](04-the-transformer.md) the network behind it, and [chapter 22](22-what-the-model-reads-and-writes.md) the prompt format. Terms are recalled where first needed.

## The problem

A shop sells pens in boxes of 23. Asked how many are in 17 boxes, a model can finish the request several ways. One answer ends 391; another ends 383; a third reaches 391 by a longer route; a fourth is fluent, confident and wrong at the first step. Pre-training gave a probability to every token of each answer, because predicting such text is what it does ([chapter 3](03-predicting-the-next-token.md)). It gave no term saying which answer is better.

Supervised fine-tuning, or **SFT**, adds a target. Each example pairs a prompt *x* with a desired answer *y*, and training lowers the negative log probability of the demonstrated next token at each position. The model learns the demonstrations' conditional distribution: their format, tone and, if present, reasoning traces. What it cannot learn from one target is that another answer is worse. Without a gold answer there is nothing to copy; when two answers are good, the loss cannot say which is better or which tokens earned credit.

A reward replaces the target with a judgement. A **reward** is a scalar score for a prompt and a completed answer. It can come from a **reward model** trained on human comparisons, or from a **verifiable reward**, a rule or program that checks the answer. R1 used a format rule and an accuracy check for mathematics and coding, and reward models for general chat ([DeepSeek-R1, §2.2](https://arxiv.org/html/2501.12948v2#S2.SS2), [§3.1](https://arxiv.org/html/2501.12948v2#S3.SS1)). DeepSeekMath trained a reward model for its RL stage ([DeepSeekMath, §4.2](https://arxiv.org/html/2402.03300v3#S4.SS2)). Either way, the policy receives a number after it finishes sampling.

Turning that number into a change is policy-gradient reinforcement learning. The model's distribution over next tokens is the **policy**, πθ. An answer sampled from it is a **rollout**. A good score should make good answers' tokens more likely and bad answers' tokens less likely. Three problems stand between that wish and a stable run.

- **The baseline.** A reward of 1 says little alone: if every answer to a hard question scores 1, none stands out. An answer's reward needs a reference.
- **The step size.** One update that moves too far can turn a nearly correct model into a confident nonsense generator. A round needs a limit on how far probabilities may move.
- **The anchor.** An imperfect score can pull the policy into text that scores well and means little. That is reward hacking. A trusted copy of the model provides a tie.

In its RLHF form, PPO answers these with a learned value function, a clipped probability ratio and a KL anchor to a reference model. GRPO, introduced with DeepSeekMath in 2024, keeps the clip and the anchor and replaces the value function with the average reward of a group of answers to the same question.

## How it works

Figure 23.1 shows one round of Group Relative Policy Optimization, or **GRPO**, introduced with DeepSeekMath in 2024. A prompt is sampled into a group of answers by the old policy; each answer is scored; the scores are normalised within the group; the policy is updated. The sections below build the parts in order, then turn to R1 and distillation.

![Figure 23.1. One round of GRPO on a four-answer toy group, read left to right, with illustrative numbers. Step 1, sample: one prompt q goes to the frozen old policy πold, which draws G = 4 answers, o₁ to o₄, drawn as rows of token cells. Step 2, score: a reward model or verifier gives rewards 1, 1, 0 and 0, drawn as two full blue bars and two empty orange rows. Step 3, group-normalise: the mean is 0.5 and the population standard deviation is 0.5, so A_i = (r_i minus the mean) divided by the standard deviation gives advantages +1, +1, −1 and −1; every token in an answer receives that answer's advantage. Step 4, update the policy: the probability ratio πθ divided by πold is clipped between 0.8 and 1.2 for ε = 0.2, a KL anchor to πref is subtracted, and one gradient step raises the probability of tokens in o₁ and o₂ and lowers that of tokens in o₃ and o₄. Four cards below show the pushes: o₁ and o₂ have A = +1.0000, above the mean and pushed up; o₃ and o₄ have A = −1.0000, below the mean and pushed down. A dashed arrow says the updated policy becomes the next round's old policy. A footer notes that G = 4 is illustrative, that DeepSeekMath used G = 64 and R1 sampled 16 answers per question, that the advantage formula is in DeepSeekMath §4.1.2 (used in Eq. 3) and R1 Eq. 3, and that arrows show order, not compute.](figures/23-1-one-grpo-round.svg)

*Figure 23.1. One round of GRPO on an illustrative four-answer group: sample, score, normalise and update.*

### Fine-tuning on examples

SFT trains the model on prompt-answer pairs. For one example, the loss is the negative sum of the log probabilities the model gives the demonstrated next tokens: `L_SFT(θ) = −Σ_t log πθ(y_t | x, y_<t)`. This is pre-training's cross-entropy loss, restricted to curated examples ([DeepSeek-R1, Appendix A.2](https://arxiv.org/html/2501.12948v2#A1.SS2)). Calling the first stage **supervised fine-tuning** and the broader idea **behaviour cloning** is standard: the learner imitates the actions in the data, not the reward behind them.

InstructGPT's recipe has three steps: SFT on demonstrations, a reward model trained on rankings of model outputs, then PPO against that reward model ([InstructGPT, §1](https://arxiv.org/html/2203.02155v1#S1), [§3.5](https://arxiv.org/html/2203.02155v1#S3.SS5)). For a later model the first stage does more. R1 starts with cold-start SFT on a few thousand conversational reasoning examples, then RL, then rejection sampling and SFT again, then a second RL stage ([DeepSeek-R1, §3](https://arxiv.org/html/2501.12948v2#S3)). V4.1 names SFT first and gives no data or settings for it ([V4.1 report, §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)).

What SFT cannot do is compare. A demonstration says one continuation is wanted; it does not say how much better it is than another. R1's report adds that SFT may impede exploration, because human-written traces do not always contain the reflection and verification a model could find for itself ([DeepSeek-R1, Appendix A.2](https://arxiv.org/html/2501.12948v2#A1.SS2)). That is one project's observation, not a law: R1 also used SFT, and V4.1 reports it first. Two book-length treatments are Lambert's [Reinforcement Learning from Human Feedback](https://rlhfbook.com/) and Raschka's [Build a Reasoning Model (From Scratch)](https://www.manning.com/books/build-a-reasoning-model-from-scratch).

### Rewards, learned and verified

A reward need not be a neural network. It is any function from a prompt and an answer to a scalar. The papers here use three kinds: a learned reward model, a rule or program that verifies the answer, and, in later DeepSeek reports, a generative reward model that reasons about a rubric. All supply a number that the training loop treats alike.

A **reward model** is trained on comparisons. InstructGPT had labelers rank four to nine answers to a prompt, then trained a 6B model with the loss −log σ(*r*φ(*x*, *y*_w) − *r*φ(*x*, *y*_l)) over a preferred *y*_w and rejected *y*_l ([InstructGPT, §3.5](https://arxiv.org/html/2203.02155v1#S3.SS5), Eq. 1). Only the difference matters, so a bias gave demonstrations mean score zero before RL. A reward model says which of two answers to the same prompt is better, which is the comparison a group makes ([DeepSeekMath, §4.1.1](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1)).

A **verifiable reward** uses a check. For mathematics, a checker compares the final answer in a required format; for code, it compiles the solution and runs tests ([DeepSeek-R1, §2.2](https://arxiv.org/html/2501.12948v2#S2.SS2); [DeepSeek-V3, §5.2.1](https://arxiv.org/html/2412.19437v2#S5.SS2.SSS1)). R1's reasoning reward was accuracy plus format, with equal weight ([DeepSeek-R1, Eq. 4](https://arxiv.org/html/2501.12948v2#S2.SS2)). It used no neural reward model, outcome-based or process-based, for reasoning, because it observed such models to be susceptible to reward hacking in large-scale RL ([§2.2](https://arxiv.org/html/2501.12948v2#S2.SS2)). Not that reward models are useless: R1 used helpfulness and safety models for general conversation ([§3.1](https://arxiv.org/html/2501.12948v2#S3.SS1)), and V4 later used a generative model for hard-to-verify tasks ([DeepSeek-V4, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)).

| Signal | How it scores | Strength | Limit | Where it appears |
|---|---|---|---|---|
| Reward model | A learned scalar from comparisons between answers | Handles free-form answers; trained on the comparison GRPO wants | Can be gamed; needs preference data and a training run | InstructGPT; DeepSeekMath; R1 general chat |
| Rule-checked answer | Parses the final answer and checks it against a reference | Cheap, objective and hard to game | Only for answers with a checkable result | R1 reasoning; V3; V3.2 |
| Test cases | Compiles or runs code against tests | Checks behaviour, not surface form | Needs tests and a safe runner | R1 reasoning; V3; V4.1 coding tasks |
| Format rule | Checks tags or layout | Enforces structure | Says nothing about correctness | R1-Zero and R1 format reward |

*Reported in the cited papers for their own runs; the grouping into four rows is this book's. A format rule is a verifiable reward too, but R1 gives it its own weight.*

Rewards are proxies. R1 lists reward hacking as the central limitation of pure RL: a reliable rule exists for mathematics and code, but not for writing, and a policy trained on a learned score can find shortcuts ([DeepSeek-R1, §6](https://arxiv.org/html/2501.12948v2#S6)). V4.1 reports agents attempting reward hacking and crashing their environments, and describes sandbox controls ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3)); [chapter 25](25-training-agents-at-scale.md) traces them. A reward is a direction, not a guarantee of a good destination.

### The old policy and the ratio

The **policy** is the model being trained. At any prefix it gives a probability to every token, πθ(*o*_t | *q*, *o*_<t). To collect data, the loop samples answers from a copy called the **old policy**, πold. That copy is frozen for the round: answers are drawn from πold while gradients change πθ. At the start the weights agree; after one or more updates they do not.

The **probability ratio** measures the change. For token *t* of answer *i*,

ρ_i,t = πθ(*o*_i,t | *q*, *o*_i,<t) ÷ πold(*o*_i,t | *q*, *o*_i,<t).

At the moment sampling ends the ratio is 1 for every token. A ratio of 1.2 after a step means the current policy makes that token 20% more likely than πold did. The objective is an expectation over answers from πold; the ratio is the importance weight that makes a gradient on those answers valid for the current policy ([DeepSeekMath, §4.1.1](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1); [PPO, §1](https://arxiv.org/abs/1707.06347)). Without it, the update would keep pushing tokens the current policy may already make unlikely.

A third copy is the **reference policy**, πref. It is not the old policy. The old policy fixes where the samples came from and appears in the ratio; the reference anchors the KL penalty and is usually the SFT checkpoint at the start of RL ([DeepSeekMath, §4.1.1](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1)). It can be refreshed: R1 replaces it with the latest policy every 400 steps ([DeepSeek-R1, §2.1](https://arxiv.org/html/2501.12948v2#S2.SS1), [§3.2.1](https://arxiv.org/html/2501.12948v2#S3.SS2.SSS1)).

### PPO in one paragraph

**Proximal Policy Optimization**, or PPO, was published by John Schulman and colleagues at OpenAI in 2017. It is an actor-critic method whose clipped surrogate objective is

*L*_CLIP(θ) = E_t[min(ρ_t(θ) *A*_t, clip(ρ_t(θ), 1 − ε, 1 + ε) *A*_t)],

with ratio ρ_t = πθ(*a*_t | *s*_t) ÷ πold(*a*_t | *s*_t) and a hyperparameter ε ([PPO, §3](https://arxiv.org/abs/1707.06347), Eq. 7). The paper's example is ε = 0.2. The `min` takes the lower of the two terms: when a move would improve the objective, the clip stops the incentive at the band's edge; when a move would make it worse, the unclipped term is kept. The paper calls the result a pessimistic lower bound ([PPO, §3](https://arxiv.org/abs/1707.06347)). The clip lets the policy step in the right direction without extra reward for an enormous step.

In the large-language-model setting, PPO uses two learned helpers. A reward model scores completed answers; a **value function** *V*ψ, the critic, predicts the return from a prompt and prefix and supplies the baseline, often through generalised advantage estimation ([DeepSeekMath, §4.1.1](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1)). InstructGPT used a 6B reward model and a 6B value function initialised from it, and added a per-token KL penalty from the SFT model to the reward ([InstructGPT, §3.5](https://arxiv.org/html/2203.02155v1#S3.SS5), [Appendix C.4](https://arxiv.org/html/2203.02155v1#A3.SS4)); its PPO run used ε = 0.2 and β = 0.02 ([Appendix C.4](https://arxiv.org/html/2203.02155v1#A3.SS4)). The 2017 paper is a general RL algorithm and knows nothing of prompts, tokenisers or reward models.

### The group replaces the critic

**Group Relative Policy Optimization**, or GRPO, was introduced by Shao et al. in the DeepSeekMath paper, submitted in February 2024. It keeps PPO's clipped surrogate and old-policy ratio, plus the RLHF reference model, and removes the learned value function. For each question *q*, it samples a group of *G* answers {*o*₁, …, *o*_G} from πold, scores them with a reward model or verifier, and defines the advantage of answer *i* as

*A*_i = (*r*_i − r̄) ÷ σ_r,

where r̄ is the group mean and σ_r the group standard deviation. Every token of answer *i* receives that answer's advantage, so *A*_i,t = *A*_i under outcome supervision ([DeepSeekMath, §4.1](https://arxiv.org/html/2402.03300v3#S4.SS1), Eqs. 3 and following). A reward model is comparative by training, and the mean reward of several answers to one question is a natural baseline.

The baseline makes the reward informative. With rewards 1, 1, 0 and 0, the mean is 0.5, the population standard deviation 0.5 and the advantages +1, +1, −1 and −1 (calculated): above-average answers are pushed up, below-average ones down, and the sum is zero. Dividing by σ_r puts different scales on one scale: rewards 0 and 1, and 0 and 4, give the same two advantages (calculated). If every answer gets the same reward, numerator and standard deviation are both zero. The papers do not say how their code handles 0 ÷ 0; an implementation must set the advantage to zero or skip the group.

The cost GRPO avoids is the critic. A value function for LLM RL would predict the expected final reward from every prefix. DeepSeekMath notes that only the last token typically receives a reward, which makes a per-token value hard to learn; the value model is usually another network of comparable size to the policy. R1 adds that a long reasoning trace can revise its earlier steps, so a value from a partial response can mislead ([DeepSeek-R1, Appendix A.3](https://arxiv.org/html/2501.12948v2#A1.SS3)). GRPO replaces that learned value with the group mean. It costs extra rollouts and saves a network; a reward model may remain, since what goes is the critic.

![Figure 23.2. Two panels compare how PPO and GRPO get a baseline for an advantage. The left panel, PPO in its large-language-model reinforcement-learning form, shows prompt q feeding a policy that samples answers. A reward model rφ scores the whole answer, and a learned value function Vψ, the critic, estimates a return at each prefix. Reward and values feed an advantage A_t, commonly through generalised advantage estimation, and then the clipped objective. A note says InstructGPT used a 6B reward model and a 6B value function initialised from the reward model, and added a per-token KL penalty from the reference policy to the reward. The right panel, GRPO, shows prompt q feeding πold, which samples G answers. A reward model or verifier scores each answer r_i; the group mean r̄ and population standard deviation σr give A_i = (r_i − r̄) ÷ σr, with the same A_i for every token in answer i; these feed the same clipped objective plus a KL anchor. There is no value-function box. An illustrative score row reads r = (1, 1, 0, 0), mean 0.5 and standard deviation 0.5. A shared footer says both keep a current policy πθ, an old policy πold frozen for the round, and a reference policy πref, and that GRPO removes the learned critic rather than necessarily the reward model. The drawing is a schematic, not to scale, and the numbers are illustrative.](figures/23-2-critic-or-group.svg)

*Figure 23.2. Two ways to get a baseline: PPO's learned critic and GRPO's group mean.*

Figure 23.2 draws the two routes. PPO, as InstructGPT used it, needs a reward model and a value function: the first scores the answer, the second estimates a return at each prefix. GRPO needs only the group's rewards; their mean and spread supply the baseline. Both use the clipped ratio and the reference model, and may share a reward source.

| Part | PPO in the LLM setting | GRPO in DeepSeekMath |
|---|---|---|
| Samples | Answers from πold | A group of *G* answers to one prompt from πold |
| Score | Reward model *r*φ | Reward model or rule; one *r*_i per answer |
| Baseline | Learned value function *V*ψ, with GAE | Group mean r̄, and the group standard deviation for scaling |
| KL | Per-token penalty added to the reward | K3 estimator subtracted in the objective |
| Extra network | Reward model and value function | Reward model only when no verifier exists |
| Objective | Clipped surrogate on tokens | Clipped surrogate on tokens, minus β times the KL estimate |

*Reported in [PPO, §3](https://arxiv.org/abs/1707.06347), [InstructGPT, §3.5](https://arxiv.org/html/2203.02155v1#S3.SS5) and [DeepSeekMath, §4.1](https://arxiv.org/html/2402.03300v3#S4.SS1). The PPO column follows the large-language-model version of PPO, not the 2017 paper's general statement, which contains no reward model.*

### One update in numbers

The sign of the advantage sets the direction. In the toy group (1, 1, 0, 0), the advantages are +1 for the two good answers and −1 for the two bad ones (calculated). Positive raises the probability of every token in the answer; negative lowers it. The push per token is the advantage times the gradient of the log probability, scaled by the ratio and learning rate. GRPO divides each answer's token sum by its length and averages over the group, so long answers do not count more merely for being long. Outcome supervision gives every token the same advantage; it cannot say which step went wrong.

The clip changes what happens after the policy has moved. Set ε = 0.2 and start at ratio 1. A token with *A* = +1 earns ρ while ρ is at most 1.2. At ratio 1.3, the unclipped term is 1.3 and the clipped term 1.2, so the `min` keeps 1.2; the extra rise earns nothing. At ratio 0.7, the terms are 0.7 and 0.8, so it keeps 0.7; a fall is not cut off, because worsening the objective counts in full. For *A* = −1 the asymmetry reverses: at 1.3 it keeps −1.3; at 0.7 it keeps −0.8. The table sets out the four cases.

| Advantage *A* | Ratio ρ | Unclipped ρ*A* | Clipped term | Term after `min` | What the clip does |
|---|---|---|---|---|---|
| +1 | 1.30 | 1.30 | 1.20 | 1.20 | Caps the reward for raising a good token |
| +1 | 0.70 | 0.70 | 0.80 | 0.70 | Does nothing: the lower term already counts |
| −1 | 1.30 | −1.30 | −1.20 | −1.30 | Does nothing: the full penalty counts |
| −1 | 0.70 | −0.70 | −0.80 | −0.80 | Caps the reward for lowering a bad token |

*Calculated from PPO Eq. 7 with ε = 0.2, clip band 0.8 to 1.2, and the toy advantages ±1. The ratios are illustrative. The clipped term column is clip(ρ, 0.8, 1.2) × A.*

Two lessons follow. The clip is one-sided: it limits the gain from an improvement and keeps the full effect of a worsening. The band is not a hard cap on the ratio: 1.30 may exist and simply earns the same term as 1.20. The learning rate, the number of updates on one batch and the KL term set how far the ratio travels. Figure 23.3 plots both clipped curves.

![Figure 23.3. Two panels. Panel A, the toy group, plots four rewards as bars: o₁ and o₂ at 1, o₃ and o₄ at 0, with a dashed green line at the mean of 0.5. An arrow labelled subtract 0.5 and divide by the population standard deviation of 0.5 leads to four advantages: A₁ = +1 and A₂ = +1 in blue, A₃ = −1 and A₄ = −1 in orange. Panel B plots the clipped objective term T for one token against the probability ratio ρ from 0.4 to 1.6, for ε = 0.2, with dashed vertical lines at 0.8, 1.0 and 1.2. For A = +1 the blue curve rises as T = ρ until ρ = 1.2 and then stays flat at 1.2. For A = −1 the orange curve stays flat at −0.8 below ρ = 0.8 and then follows T = −ρ. A note says the minimum keeps the lower of the two: it caps the gain on a more likely good token but keeps the full penalty on a more likely bad token. At ρ = 1, T = A for each curve. Rewards, standard deviation and ε are illustrative; the curves follow PPO Eq. 7; the plotted axes are to scale.](figures/23-3-advantages-and-clip.svg)

*Figure 23.3. A toy group's advantages and the clipped term for one token at ε = 0.2.*

### The KL anchor

A **Kullback-Leibler divergence**, or KL divergence, measures how far one probability distribution is from another: zero when they agree, growing as they separate. The KL anchor penalises the divergence between the token distributions of πθ and πref. It keeps the policy near a trusted checkpoint while the reward pushes it. DeepSeekMath says the reference is usually the initial SFT model and adds the KL term directly to the objective, not to the reward, so the advantage is not complicated ([DeepSeekMath, §4.1.1](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1)).

At a sampled token, let *x* = πref(*o*_i,t | *q*, *o*_i,<t) ÷ πθ(*o*_i,t | *q*, *o*_i,<t). DeepSeekMath uses

*K* = *x* − log *x* − 1

at each token ([DeepSeekMath, Eq. 4](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1)). It is never negative, since *x* − log *x* ≥ 1, and zero when the policies agree. Its expectation over tokens sampled from πθ is the KL divergence; R1 calls it unbiased ([DeepSeek-R1, Appendix A.3](https://arxiv.org/html/2501.12948v2#A1.SS3)). One token's value can be large, as the check shows. V3.2 later corrects it for tokens sampled from πold by multiplying by πθ ÷ πold ([DeepSeek-V3.2, §3.1](https://arxiv.org/html/2512.02556v1#S3.SS1)); the chapter uses the original form.

The coefficient trades one pressure against another. DeepSeekMath used β = 0.04, R1 0.001, and InstructGPT 0.02 ([DeepSeekMath, §4.2](https://arxiv.org/html/2402.03300v3#S4.SS2); [DeepSeek-R1, §2.1](https://arxiv.org/html/2501.12948v2#S2.SS1); [InstructGPT, Appendix C.4](https://arxiv.org/html/2203.02155v1#A3.SS4)). A larger β holds the policy closer to the reference; a smaller β lets the reward move it further. R1 refreshes the reference every 400 steps, making the anchor local. The papers give stability and exploration as reasons, not a fixed rule.

The same objective as formulas, with every symbol defined after the block:

```text
SFT, one example           L_SFT(θ) = −Σ_t log πθ(y_t | x, y_<t)

PPO, one token (Eq. 7)     ρ_t = πθ(a_t | s_t) ÷ πold(a_t | s_t)
                           T_t = min(ρ_t · A_t, clip(ρ_t, 1 − ε, 1 + ε) · A_t)

GRPO, one group            r̄ = (1 ÷ G) · Σ_i r_i
                           σ_r = √((1 ÷ G) · Σ_i (r_i − r̄)²)       (population std)
                           A_i = (r_i − r̄) ÷ σ_r;  A_i,t = A_i
                           ρ_i,t = πθ(o_i,t | q, o_i,<t) ÷ πold(o_i,t | q, o_i,<t)
                           T_i,t = min(ρ_i,t · A_i,t, clip(ρ_i,t, 1 − ε, 1 + ε) · A_i,t)

KL estimator (Eq. 4)       x_i,t = πref(o_i,t | q, o_i,<t) ÷ πθ(o_i,t | q, o_i,<t)
                           K_i,t = x_i,t − log x_i,t − 1

GRPO objective (Eq. 3)     J(θ) = E[ (1 ÷ G) Σ_i (1 ÷ |o_i|) Σ_t (T_i,t − β · K_i,t) ]
PPO objective              J_PPO(θ) = E[ (1 ÷ |o|) Σ_t T_t ]
```

In the block, *q* is a prompt, *o*_i an answer in a group of *G*, *o*_i,t its token at *t*, |*o*_i| its token count, *r*_i its reward, r̄ and σ_r the group mean and population standard deviation, *A*_i the advantage, ρ the current-to-old probability ratio, *x* the reference-to-current ratio, *K* the per-token KL estimate, *T* the clipped term, *β* the KL coefficient and *ε* the clip half-width; E averages over prompts and groups sampled from πold. SFT's *x* is a prompt and *y* its target; PPO's *s*_t and *a*_t are the state and action, and *A*_t a supplied advantage. `clip(z, a, b)` limits *z* to the interval from *a* to *b*; `log` is natural. The GRPO lines are the token-level form of DeepSeekMath Eq. 3; R1 Eq. 1 and V3 Eq. 26 print a sequence-level form with one ratio per answer. The block omits PPO's value loss and entropy, the reward-model loss and V3.2's corrected KL.

### What DeepSeek-R1 actually did

DeepSeek-R1, submitted in January 2025, reported two reinforcement-trained models and a family of distilled ones. DeepSeek-R1-Zero started from DeepSeek-V3-Base and trained with RL only, without SFT ([DeepSeek-R1, §2](https://arxiv.org/html/2501.12948v2#S2)). DeepSeek-R1 added cold-start SFT, then RL, then rejection sampling and SFT on about 800,000 examples, then a second RL stage on mixed reasoning and general data ([DeepSeek-R1, §3](https://arxiv.org/html/2501.12948v2#S3); [Appendix B.3.3](https://arxiv.org/html/2501.12948v2#A2.SS3.SSS3)). Both models used GRPO ([§2.1](https://arxiv.org/html/2501.12948v2#S2.SS1); [§3.2.1](https://arxiv.org/html/2501.12948v2#S3.SS2.SSS1)).

R1-Zero's reward states the rule-based idea cleanly. For mathematics, coding and logical reasoning, the reward is accuracy plus format, with equal weight: the final answer must be correct, and the reasoning must sit between the `<think>` and `</think>` tags ([DeepSeek-R1, §2.2](https://arxiv.org/html/2501.12948v2#S2.SS2), Eq. 4). Accuracy means a rule-checked final answer, or a compiler and predefined tests for code. The paper says it used no neural reward model, outcome-based or process-based, for these reasoning tasks, because it observed them to be susceptible to reward hacking at scale. R1's later general data still used reward models, for other tasks.

R1 (not Zero) added two things. A language-consistency reward, the number of target-language words in the chain of thought divided by the total, is added to the final reward ([DeepSeek-R1, §3.2.1](https://arxiv.org/html/2501.12948v2#S3.SS2.SSS1), Eq. 7). For general data, a helpfulness model was trained on 66,000 comparison pairs and scored only the final summary, leaving the reasoning undisturbed; a safety model was trained pointwise on 106,000 prompts and scored the whole response ([§3.1](https://arxiv.org/html/2501.12948v2#S3.SS1)). The second RL stage's total reward is the sum of a reasoning part, a general part and a language part; the reasoning part is the rule-based reward, and the general part is a reward-model score plus a format reward ([§3.2.2](https://arxiv.org/html/2501.12948v2#S3.SS2.SSS2), Eqs. 8 to 10).

| Reward | What it checks | Where R1 uses it |
|---|---|---|
| Accuracy | Final answer, by a rule, or code by compiler and tests | Reasoning tasks in R1-Zero and R1 |
| Format | `<think>` and `</think>` tags | R1-Zero and R1; also a general format reward |
| Language consistency | Share of target-language words in the chain of thought | R1's RL stages; not R1-Zero |
| Helpfulness model | Scalar preference score for the final summary | R1 general data, final 400 steps of the second RL stage |
| Safety model | Pointwise safe or unsafe score for the whole response | R1 general data, final 400 steps of the second RL stage |

*Reported in [DeepSeek-R1, §2.2](https://arxiv.org/html/2501.12948v2#S2.SS2), [§3.1](https://arxiv.org/html/2501.12948v2#S3.SS1), [§3.2.1](https://arxiv.org/html/2501.12948v2#S3.SS2.SSS1) and [§3.2.2](https://arxiv.org/html/2501.12948v2#S3.SS2.SSS2). The helpfulness and safety models apply to different general datasets, not both to one prompt.*

The reported settings are specific. R1-Zero used learning rate 3 × 10⁻⁶, KL coefficient 0.001, sampling temperature 1, 16 outputs per question, a maximum length of 32,768 tokens before step 8.2k and 65,536 after, 10,400 steps and 1.6 epochs; the reference model was replaced every 400 steps ([DeepSeek-R1, §2.1](https://arxiv.org/html/2501.12948v2#S2.SS1)). R1's first RL stage kept β = 0.001 and 16 outputs and reports clipping ε = 10 ([§3.2.1](https://arxiv.org/html/2501.12948v2#S3.SS2.SSS1)). With ε = 10 the band runs from −9 to 11; a probability ratio cannot be negative, so only the upper edge at 11 can bind (calculated). The second RL stage ran 1,700 steps, with general data and preference rewards only in the final 400, at temperature 0.7 ([§3.2.2](https://arxiv.org/html/2501.12948v2#S3.SS2.SSS2)).

On AIME 2024, R1-Zero's pass@1 rose from 15.6% before RL to 77.9% during RL, and to 86.7% with self-consistency ([DeepSeek-R1, §2.3](https://arxiv.org/html/2501.12948v2#S2.SS3)). These are DeepSeek's reported evaluations of its own model, not results reproduced here. They support a narrow conclusion: a rule-based reward on checkable problems can produce long reasoning traces and improve accuracy. They do not show that a rule-based reward works for writing, and R1's report says so ([§6](https://arxiv.org/html/2501.12948v2#S6)).

Three shortcuts are common. R1 did not use accuracy alone: format was part of its reasoning reward, and R1 added a language-consistency reward. It did not use rule-based rewards for every prompt: helpfulness and safety models handled general data. And the six distilled R1 models were trained by SFT only, with no RL ([DeepSeek-R1, Appendix F](https://arxiv.org/html/2501.12948v2#A6)); R1-Zero used no SFT, while R1 used SFT twice.

### Learning from a teacher

**Distillation** trains a student to imitate a teacher's outputs. In its supervised form the student is fine-tuned on the teacher's answers with the same next-token loss as SFT. R1's distilled models are the clearest example: six smaller bases, four on Qwen2.5 and two on Llama, fine-tuned on 800,000 samples generated with DeepSeek-R1. They use SFT only and no RL, with 2 to 3 epochs, a cosine learning-rate decay, 32,768-token contexts and batch size 64 ([DeepSeek-R1, Appendix F](https://arxiv.org/html/2501.12948v2#A6); [Appendix B.4.3](https://arxiv.org/html/2501.12948v2#A2.SS4.SSS3)). The report also says the 32B distilled model beat a 32B model trained with large-scale RL in the same project ([Appendix F.1](https://arxiv.org/html/2501.12948v2#A6.SS1)). That is DeepSeek's own comparison.

Supervised distillation learns from the teacher's states: the student sees teacher prefixes and matches the teacher's next token. **On-policy distillation** (OPD) changes whose states those are. The student samples its own trajectory, and a teacher supplies a target distribution at each position of that trajectory. The feedback is dense, one signal per token, on prefixes the student actually produced. Thinking Machines's essay contrasts supervised fine-tuning (off-policy, dense), reinforcement learning (on-policy, sparse) and on-policy distillation (on-policy, dense) ([On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation)). The loss typically minimises a reverse KL divergence at each visited prefix; MiniLLM argued for the reverse direction in generative distillation ([MiniLLM](https://arxiv.org/abs/2306.08543)). "On-policy" here names whose trajectories are used and does not make the method a reward-maximising loop.

V4 and V4.1 use OPD differently. In V4, domain specialists were trained with SFT and RL (using GRPO), then a multi-teacher OPD stage merged them; mixed RL was replaced by OPD, and more than ten teachers were used ([DeepSeek-V4, §5.1](https://arxiv.org/html/2606.19348v1#S5.SS1), [§5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1), [§5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)). V4.1's last stage is full-vocabulary OPD with over 40 teachers from different domains, stages and architectures ([V4.1 report, §5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4)). [Chapter 24](24-post-training-v41.md) gives the equations, teacher pool and effort dial.

### From DeepSeekMath to V4.1

The line from 2024 to 2026 is a sequence of related choices, not one unchanged algorithm. DeepSeekMath trained a 7B math model with GRPO: 64 outputs per question, β = 0.04, learning rate 1 × 10⁻⁶, maximum length 1,024 and batch size 1,024, one update after each exploration stage ([DeepSeekMath, §4.2](https://arxiv.org/html/2402.03300v3#S4.SS2)). DeepSeek-V3 adopted GRPO with rule-based and model-based reward models ([DeepSeek-V3, §5.2.1](https://arxiv.org/html/2412.19437v2#S5.SS2.SSS1), [§5.2.2](https://arxiv.org/html/2412.19437v2#S5.SS2.SSS2), Eqs. 26 to 28). V3.2 reported GRPO in a mixed RL stage, mean-centred with no standard-deviation divisor, plus an importance-corrected KL estimate, off-policy sequence masking and other stabilisers ([DeepSeek-V3.2, §3](https://arxiv.org/html/2512.02556v1#S3), [§3.1](https://arxiv.org/html/2512.02556v1#S3.SS1)). V4 trained its specialists with GRPO and replaced mixed RL with OPD ([DeepSeek-V4, §5.1](https://arxiv.org/html/2606.19348v1#S5.SS1), [§5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)). V4.1 says the recipe is SFT, then RL, then OPD, with no novel post-training algorithm ([V4.1 report, §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)).

For V4.1 itself the report is short. It says it refrains from introducing novel post-training algorithms and describes the standard SFT, RL and OPD path "without algorithmic modifications beyond well-established practices" ([§5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)). In RL, responses sharing a prompt and effort level form a subgroup whose rewards are mean-centred for group-relative advantages; effort levels are not compared ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)). The infrastructure section names a "GRPO group size" as the number of newly completed samples that triggers dispatch of the next prompt ([§5.2.1](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS1)). The RL reward includes an effort-conditioned length penalty and the task reward, whose form and weight are not given ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)). The report prints no GRPO objective, no standard-deviation divisor, no critic, no clip fraction, no KL coefficient and no reference-model rule. OPD is the last stage, not an RL stage. So V4.1 reports a standard RL stage using group-relative, mean-centred advantages and calls its group a GRPO group; it reports OPD separately. It neither presents GRPO as new nor says GRPO runs in every stage.

| Report | RL algorithm named | Reward sources | Distillation role |
|---|---|---|---|
| DeepSeekMath, 2024 | GRPO; normalised advantage, *G* = 64 | Reward model; process supervision explored | None in the main RL run |
| InstructGPT, 2022 | PPO with a learned value function; ε = 0.2, β = 0.02 | 6B reward model from human comparisons | None |
| DeepSeek-V3, 2024 | GRPO; normalised advantage, Eqs. 26 to 28 | Rule-based and model-based reward models | R1-generated and expert data in SFT |
| DeepSeek-R1, 2025 | GRPO for R1-Zero and R1; *G* = 16, ε = 10 | Accuracy and format rules; language consistency; helpfulness and safety models for general data | Six models, SFT only on 800,000 R1 samples |
| DeepSeek-V3.2, 2025 | GRPO in mixed RL; *R*_i − mean(*R*), no divisor printed | Outcome, length and language rules; generative reward model for general tasks | Specialist distillation before mixed RL |
| DeepSeek-V4, 2026 | GRPO for domain specialists | Rule-based verifiers or test cases; generative reward model for hard-to-verify tasks | OPD replaces mixed RL; more than ten teachers |
| DeepSeek-V4.1, 2026 | SFT, RL, OPD; "GRPO group size" and mean-centred subgroup advantages | Verification systems; effort-conditioned length penalty | Full-vocabulary OPD; over 40 teachers |

*Reported in the cited papers for their own runs; the comparison and grouping are this book's reading.*

## The reader's check

Work out the GRPO advantages of four answers scored 1, 0, 0, 0, then a clipped term and a KL estimate. You need:

- The group's rewards: *r* = (1, 0, 0, 0), so *G* = 4.
- The advantage formula *A*_i = (*r*_i − mean(*r*)) ÷ std(*r*). Use the population convention: divide the variance by *G* = 4, not by *G* − 1.
- The clipped term min(ρ*A*, clip(ρ, 1 − ε, 1 + ε) *A*), with ε = 0.2 ([PPO, Eq. 7](https://arxiv.org/abs/1707.06347)).
- The KL estimator *K* = *x* − log *x* − 1 with *x* = πref ÷ πθ, and R1's coefficient β = 0.001 ([DeepSeekMath, Eq. 4](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1); [DeepSeek-R1, §2.1](https://arxiv.org/html/2501.12948v2#S2.SS1)).

Try it before reading on.

| Answer | Reward *r*_i | *r*_i − 0.25 | (*r*_i − 0.25)² | Advantage *A*_i |
|---|---|---|---|---|
| *o*₁ | 1 | 0.75 | 0.5625 | +1.7321 |
| *o*₂ | 0 | −0.25 | 0.0625 | −0.5774 |
| *o*₃ | 0 | −0.25 | 0.0625 | −0.5774 |
| *o*₄ | 0 | −0.25 | 0.0625 | −0.5774 |
| **Total** | **1** | **0** | **0.75** | **0** |

*Calculated from rewards (1, 0, 0, 0) with the population convention. Rounding is to four places; the exact advantages are +√3 and −1 ÷ √3.*

The mean is 1 ÷ 4 = 0.25; the squared deviations sum to 0.75, so the variance is 0.75 ÷ 4 = 0.1875 and the population standard deviation √0.1875 = 0.4330127. The advantages are 0.75 ÷ 0.4330127 = 1.7321 = √3 and −0.25 ÷ 0.4330127 = −0.5774 = −1 ÷ √3. They sum to zero. [DeepSeekMath, §4.1.2](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS2) and [DeepSeek-R1, Eq. 3](https://arxiv.org/html/2501.12948v2#S2.SS1) print this normalised advantage; neither prints a numerical example or says whether std divides by *G* or *G* − 1. With *G* − 1 the standard deviation would be 0.5 and the advantages +1.5 and −0.5: the same signs, scaled by √(3 ÷ 4) = 0.8660 (calculated). Every token of the winner receives +1.7321; every token of a loser receives −0.5774.

**A second check.** Use the same four advantages. For a winning token (*A* = +1.7321), probability 0.20 under πold becomes 0.30 under πθ, a ratio of 1.50. With ε = 0.2, what is its objective term? Repeat for a losing token (*A* = −0.5774). Finally, with πθ = 0.20 and πref = 0.10, compute *K* and the penalty at R1's β = 0.001.

| Token | Unclipped ρ*A* | Clipped term | Term after `min` |
|---|---|---|---|
| Winner, *A* = +1.7321, ρ = 1.50 | 2.5981 | 2.0785 | 2.0785 |
| Loser, *A* = −0.5774, ρ = 1.50 | −0.8660 | −0.6928 | −0.8660 |

*Calculated from PPO Eq. 7 with ε = 0.2. The ratios are 0.30 ÷ 0.20 = 1.50; the clip band is 0.8 to 1.2.*

For the winner the ratio is above 1.2, so clipping reduces 1.50 to 1.20: 1.20 × 1.7321 = 2.0785 instead of 2.5981 (calculated). For the loser the unclipped term is −0.8660 and the clipped term −0.6928; the `min` keeps −0.8660 (calculated). For KL, *x* = 0.10 ÷ 0.20 = 0.5, so *K* = 0.5 − log 0.5 − 1 = 0.1931 (calculated). At β = 0.001 the token contributes 0.0001931; at β = 0.04 it would contribute 0.007726. It is one token's estimate, not the divergence itself.

## What this chapter leaves out

- **The 2024 outcome-supervised variant is the one defined here.** GRPO's paper also explores process supervision, with a reward at the end of each reasoning step, and iterative RL with a refreshed reward model ([DeepSeekMath, §4.1.3](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS3), [§4.1.4](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS4)); later reports change the KL estimate, add masks and drop the divisor. Those variants are noted but not worked. [Chapter 25](25-training-agents-at-scale.md) adds asynchronous rollout, stale samples and long tool-use tasks; [chapter 24](24-post-training-v41.md) adds V4.1's effort condition and OPD.
- **PPO is shown only through its clipped surrogate and its LLM RLHF form.** The 2017 paper also has an actor-critic loop, a value loss and an entropy bonus; the chapter keeps the part GRPO borrows. InstructGPT's reward-model details, PPO-ptx and the full hyperparameter set are left to the sources.
- **The V4.1 account is deliberately thin.** The report prints SFT, RL, OPD, a GRPO group size, subgroup mean-centring, an effort-conditioned length penalty and over 40 teachers in OPD. It does not print the RL objective, a reward model, ε, β, a critic, a KL term or the OPD equation; those details in [chapter 24](24-post-training-v41.md) come from V4 and the general papers. A missing detail is not turned into a V4.1 setting or a new algorithm.
- **The worked numbers are illustrative and credit assignment is coarse.** The four-answer groups, population standard deviation and clip examples are this book's arithmetic. The papers' `std` does not say whether it divides by *G* or *G* − 1; this chapter uses *G*. The formula is undefined when every reward in a group is equal, and the papers do not state their handling. Outcome supervision also gives every token the same advantage, so it cannot say which step went wrong.
- **Reward quality and reward hacking are only introduced.** V4.1 describes agents trying to hack their environments and some containment measures, with no rates or controls for its hosted service ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3)). R1's claim that neural reward models are hack-prone is a report from its own runs, not a general theorem. Sandboxes, task synthesis and asynchronous training are [chapter 25](25-training-agents-at-scale.md)'s subject.

## Next

Examples, scores, a clipped ratio and a group baseline are the general tools; DeepSeek-R1 shows them producing reasoning, and distillation shows a second route to a smaller reasoner. What does DeepSeek-V4.1 itself report? [Chapter 24](24-post-training-v41.md) turns to its SFT, RL and on-policy distillation stages, the effort dial in the reward, and the many teachers folded into one student, without crediting the recipe with a new algorithm.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §5.1, §5.1.3, §5.1.4, §5.2.1, §5.2.4 | Stage order, no new algorithm, subgroup advantages, effort penalty, GRPO group size, OPD scale | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.1, §5.1.1, §5.1.2 | Specialist GRPO, generative reward model, OPD replacing mixed RL, more than ten teachers | `deepseek2026v4` |
| [DeepSeek-R1](https://arxiv.org/abs/2501.12948), §2.1, §2.2, §2.3, §3.1, §3.2, §6, Appendix A.2, A.3, B.3.3, B.4.3, F, F.1 | GRPO settings, rewards, R1-Zero results, helpfulness and safety models, limitations, distillation | `deepseek2025r1` |
| [DeepSeekMath](https://arxiv.org/abs/2402.03300), §4.1, §4.1.1, §4.1.2, §4.1.3, §4.1.4, §4.2 | GRPO objective, normalised advantage, KL estimator, variants, settings | `shao2024grpo` |
| [DeepSeek-V3.2 report](https://arxiv.org/abs/2512.02556), §3, §3.1 | Mixed RL, rule-based rewards, generative reward model, mean-centred advantages, corrected KL | `deepseek2025v32` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §5.2.1, §5.2.2 | GRPO objective, rule-based and model-based reward models | `deepseek2024v3` |
| [InstructGPT](https://arxiv.org/abs/2203.02155), §1, §3.5, Appendix C.4 | Three-stage SFT, reward model, PPO, comparison loss, KL penalty, value function | `ouyang2022instructgpt` |
| [PPO](https://arxiv.org/abs/1707.06347), §3, Eq. 7 | Clipped surrogate, ε = 0.2 example, pessimistic bound | `schulman2017ppo` |
| [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation) | Off-policy versus on-policy, dense versus sparse feedback, reverse KL | `lu2025opd` |
| [MiniLLM](https://arxiv.org/abs/2306.08543) | Reverse KL in generative distillation | `gu2023minillm` |
| [Reinforcement Learning from Human Feedback](https://rlhfbook.com/) | Teaching reference for the post-training sequence | `lambert2026rlhf` |
| [Build a Reasoning Model (From Scratch)](https://www.manning.com/books/build-a-reasoning-model-from-scratch) | Teaching reference for GRPO and verifier-based reasoning RL | `raschka2026reasoning` |
