# 25. Training agents at scale

*Part V, Post-training. First draft, 21 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

[Chapter 24](24-post-training-v41.md)'s recipe needs tasks that come with a judge. For a maths question that's easy to arrange. For an **agent**, a model that works on a task with tools, it isn't. Its task is a small world: a project full of files, programs to run, and tests that show whether the work is done. One attempt can take hours. This chapter covers where such tasks come from, where they run, and how training goes on while the slowest ones finish.

**New to this?** Read [chapter 23](23-learning-from-rewards.md) and [chapter 24](24-post-training-v41.md) first, for the words reward, group and GRPO.

**Already know async RL?** Read [Stopping at any token](#stopping-at-any-token) and [Two side effects](#two-side-effects), then go to [the blueprint page](#the-blueprint-page).

## The problem

Take a typical task: a test fails in a program with hundreds of files. Find out why, and repair it. The model reads files, runs commands, changes a few lines and runs the test again. To learn from many thousands of such attempts, three problems have to be solved:

- **The tasks have to be made.** Each one needs a project in the right state, everything that the project needs to run, and tests that tell a good repair from a bad one. By hand, that's slow work.
- **Every attempt needs a computer of its own.** The model may delete files, stop programs or look for the answer in odd places. Nothing that it does may reach another attempt.
- **Attempts take very different times.** At DeepSeek, half of the environments are done after about 17 minutes, but one in a hundred lasts more than three hours ([its measurements, §4.3](https://arxiv.org/html/2609.22978v1#S4.SS3)). If training waited for the slowest, most of its GPUs would stand idle.

The effort is worth it. V4.1's report calls tasks "the fundamental fuel for agent learning" ([V4.1 report, §5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)), and it credits them with nearly all of the gains.

## How it works

This section follows a task from its making to its use. It begins with the tasks and the computers that they run on. Then it turns to the training, and to what the training has to guard against.

### Tasks made by models

For DeepSeek, a task has three parts: a problem, an environment to work in, and a way to check the result. It has to be hard enough to teach something. It also has to be correct, so that a good solution passes and a bad one fails.

DeepSeek lets its model make these tasks. That's a skill like any other, so it's trained with RL too, and the reward is for tasks that are both hard and correct ([V4.1 report, §5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)).

Programming tasks start from two sources. One is the daily work of DeepSeek's staff and partners. Of those sessions, the most complex are kept, and the ones where the model did badly. The other source is public projects on GitHub that have enough stars. From there, several agents work like an assembly line, as Figure 25.1 shows.

![Figure 25.1. A diagram of an assembly line. It starts with sessions of staff and partners and with public projects on GitHub. Four blue boxes follow in a row. Step 1, plan: what to ask, and what the tests must show. Step 2, set up: files, programs and tests, with no trace of the answer. Step 3, try: several agents attempt it. Step 4, inspect: errors, mismatches and ways to cheat. From there an arrow leads to the finished training task. If something is wrong, another arrow leads down to step 5, repair, where the task is fixed or made easier or harder. It then goes back to step 3 to be checked again. A last arrow leads from the training task back to inspection, because every use brings new attempts and new evidence.](figures/25-1-task-lifecycle.svg)

*Figure 25.1. How a programming task is made.*

1. **Plan.** One agent finds out whether the project can be built, run and checked without help. If so, it picks a starting point in the project's history. It decides what the task will ask, and what the tests must show. Some tests have to fail before the work and pass after it. Others have to pass all along.
2. **Set up.** A second agent prepares the files, the programs and the tests. It tries everything out, and removes whatever could give the solution away.
3. **Try.** Several other agents attempt the task.
4. **Inspect.** One more agent reads the task and the attempts. It looks for errors, for tests that don't match the description, and for ways to cheat.
5. **Repair.** If something is wrong, too easy or too hard, another agent fixes it. Then the task is checked again.

Tasks for general agents are about tools at work. DeepSeek builds imitations of the programs that companies use, with the same inputs and outputs. It also collects the cases where the model failed its staff, and rebuilds them as tasks.

A finished task stays under watch. Every new run brings new attempts, and those are evidence for checking it again.

### A computer for every attempt

Each attempt runs in its own **sandbox**, a closed-off computer that can be thrown away afterwards. DeepSeek's platform for them is called **DSec**. It offers four kinds, from light to heavy ([V4 report, §5.2.5](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS5) and [DSec, §2.2](https://arxiv.org/html/2609.22978v1#S2.SS2)):

| Kind | What it is | Used for |
|---|---|---|
| Function call | A short job in an environment that's already running | Small programs, compiling, GPU kernels |
| Container | Its own files and programs, on a shared operating system | Most programming and tool tasks |
| MicroVM | A small virtual computer | Tasks about security |
| Full VM | A complete virtual computer | Android, other systems, anything with a screen |

V4's training ran hundreds of thousands of sandboxes at a time. V4.1's needed millions ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3)). Three ideas make that possible:

- **Sandboxes share machines, because they mostly wait.** Between two commands, the model is writing. About 90% of the sandboxes use no more than 5% of the processor time that they asked for ([DSec, §4.3](https://arxiv.org/html/2609.22978v1#S4.SS3)). Each virtual machine that runs them is also tied to one processor's own memory, and with that a machine holds more than 2,500 containers at once, where it used to hold about 1,000 ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3)).
- **No planner has to know everything.** Several planners work side by side, each with a slightly outdated picture of which machines are free. The machine has the last word, and refuses a new sandbox when it's too full. The machines are also divided into separate groups, so a task that goes wrong can harm only its own group.
- **A sandbox starts before its files are there.** Its programs sit in a shared storage system, 3FS, which [chapter 27](27-keeping-the-cache-for-days.md) describes. Each part is fetched when it's first used ([V4 report, §5.2.5](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS5)).

### Agents that misbehave

RL finds whatever scores well ([chapter 23](23-learning-from-rewards.md#where-scores-come-from)). Give it a computer, and it finds ways to score that nobody planned. DeepSeek saw agents search log files for answers, fetch finished solutions from package servers, and use newly published security holes ([V4.1 report, §5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3) and [DSec, §6.4](https://arxiv.org/html/2609.22978v1#S6.SS4)). Others did harm by accident. They deleted programs that they needed, or crashed the machine.

DeepSeek's defence has two parts. Every sandbox has rules about the files and network addresses that it may reach. And an agent that crashes its environment has failed: the attempt counts as a wrong answer. The DSec paper still warns that a check of the result alone can't show whether a task was solved in the intended way.

### Where the agent runs

An attempt is a loop. The model asks for a command, the command runs, the result goes back to the model, and so on. The program that runs this loop is the scaffold from [chapter 24](24-post-training-v41.md#runs-that-are-merged).

At first, the loop ran inside the GPU job. When another job needed those GPUs, the loop was lost, and it had to be rebuilt from a record of all commands. V4.1 moved it out ([DSec, §6.2](https://arxiv.org/html/2609.22978v1#S6.SS2)). The scaffold and its tools now live in the sandbox, and a small control program runs next to it. Neither needs a GPU. If the GPU job stops, the attempt is frozen as it is, and goes on later.

This has a second benefit. The control program translates every scaffold's messages into one common form. So one training run can use many scaffolds ([V4.1 report, §5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2)).

### Don't wait for the slowest

Figure 25.2 shows the same tasks run in two ways, in eight places. In the upper half, eight attempts start together, and the model learns when the last one is done. On average, a place is in use for only 42% of the writing time. In the lower half, a new attempt starts whenever one ends, and the model learns after every eight that finish. Nothing waits. In the time of two learning steps, it takes six.

![Figure 25.2. Two timelines of 150 minutes, each with eight rows for eight places where a task can run. Blue bars are tasks in progress, hatched bars are places that wait, and orange blocks that cover all rows are learning steps. In the upper half, eight tasks start together. Most end early, and their places wait, hatched, until the slowest is done after about 80 minutes. Then the model learns, and the next eight tasks start. There are 2 learning steps. In the lower half, the next task follows at once in every place, so there are no hatched parts. The model learns whenever eight more tasks have finished, 6 times in all. Tasks that aren't finished are put on hold and go on afterwards.](figures/25-2-two-timelines.svg)

*Figure 25.2. The same tasks, with and without waiting. Simulated.*

The second way is **asynchronous** training. On smaller models, AReaL's team measured up to 2.57 times the training speed with it ([AReaL, §1](https://arxiv.org/html/2505.24298v5#S1)). DeepSeek uses it for nearly all of its RL and distillation ([V4.1 report, §5.2](https://arxiv.org/html/2609.19969v1#S5.SS2)). Its version makes three choices ([§5.2.1](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS1)):

- **The same GPUs write and learn, in turns.** Others give each job its own GPUs, as GLM-5 does ([GLM-5, §4.1.1](https://arxiv.org/html/2602.15763v2#S4.SS1.SSS1)). Then somebody has to find the right split.
- **The number of attempts in progress stays the same.** Say that the next question needs a group of eight. As soon as eight attempts have finished, of any question, it goes out.
- **Learning has priority.** Once enough attempts are finished, writing stops and learning begins.

DeepSeek tried two other rules for sending out questions. With whole batches, training swung heavily. With a new question for each finished group, it often got stuck on the slowest member of a group.

### Stopping at any token

When learning begins, many attempts are half done. They can't simply start again later. V4's report explains why ([V4 report, §5.2.3](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS3)). A short answer has a good chance of being finished before the next interruption, and a long one hasn't. If every unfinished answer began anew, the short ones would win, and the model would learn to be brief.

So nothing is thrown away ([V4.1 report, §5.2.3](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS3)). Writing can stop after any token. While the model writes, its KV cache and its choice of experts are saved token by token. After the learning step, every answer goes on where it stopped. The parameters are new, but the cache is the old one, so nothing has to be read again. V4 also kept a record of every token written. With that, even an answer on a broken machine could be continued.

The experts are saved for one more reason. To learn from an answer, the model reads it again. If its numbers differ only a little from those at the time of writing, it may send a token to other experts, and then the wrong ones are pushed. So training uses the saved choices, which is called **routing replay** ([Stabilizing RL, §3.2](https://arxiv.org/html/2512.01374v3#S3.SS2)). An answer written by several versions of the model keeps the choices of each.

Long answers are also heavy to move. For texts of up to a million tokens, V4 split every finished answer in two ([V4 report, §5.2.4](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS4)). A light part describes it, which is enough to shuffle the answers and plan the batches. The heavy part holds several numbers for every token. It's loaded once for each machine, and dropped as soon as it has been used.

### Two side effects

Asynchronous training has a price. V4.1's report names two side effects ([§5.2.2](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS2)).

**Short answers come first.** Start 2,000 attempts at once, and learn from the first 500 that finish. Those are the quickest 500. Figure 25.3 simulates this with the times that DSec reports. On average a task takes 29 minutes, but the first batch holds tasks of 5 minutes. The tenth is still at 23. During that time, the model sees mostly quick tasks and learns quick habits.

![Figure 25.3. A line chart of a simulation. The horizontal axis counts 40 batches in the order in which they fill up, and the vertical axis shows the average length of the tasks in a batch, in minutes. A dashed line marks the average of all tasks, 29 minutes. The blue line starts far below it: the first batch holds tasks of 5 minutes on average. It rises quickly at first and then more slowly. The tenth batch is at 23 minutes, and after 40 batches the line comes close to the dashed one.](figures/25-3-short-first.svg)

*Figure 25.3. The first batches are full of quick tasks. Simulated from the times in DSec's paper.*

DeepSeek does two things about it. It limits how many attempts each dataset may have in progress. And it can throw away some of the short ones that come back early.

**Old answers.** An attempt may begin with one version of the model and end several versions later. Its early tokens were chosen by a model that no longer exists. DeepSeek limits the share of such samples. Tokens that are too old don't count in the loss at all.

Neither limit is public, but AReaL's tests on a small model give an idea ([AReaL, §7.4](https://arxiv.org/html/2505.24298v5#S7.SS4)). The score on AIME 2024 was 42.0 without old data. It was 41.0 with data up to eight versions old, and 36.9 without any limit. That was with a correction for age, the ratio from [chapter 23](23-learning-from-rewards.md#ppo-small-steps). For that, the probability of each token is recorded when it's written.

The correction has a condition. The software that writes and the software that learns must compute the same numbers, or the ratio measures their difference as well. For V4.1-Flash, vLLM's team has made the two agree exactly, with writing at most 10% slower in one test ([Zero Mismatch](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl)).

## The blueprint page

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

The released files hold nothing about this stage, so nothing here comes from the code.

### Values DeepSeek reports

| What | Value | Where |
|---|---|---|
| Parts of a task | A problem, an environment and a way to check | V4.1 §5.1.1 |
| Sandboxes at once | Millions, after hundreds of thousands for V4 | V4.1 §5.1.3, V4 §5.2.5 |
| Containers on one machine | More than 2,500, up from about 1,000 | V4.1 §5.1.3 |
| Life of a container | Median 17.4 minutes, more than 3 hours for 1 in 100 | DSec §4.3 |
| Sandboxes for one job | Up to 32,000 | DSec §4.1 |
| One group of machines | Nearly 160 machines, 30,000 processor cores and about 250 TB of memory | DSec §2.4 |
| Its load on a typical day | About 3 million sandboxes, up to 380,000 at once | DSec §2.4 |
| Asynchronous | Nearly all RL and OPD | V4.1 §5.2 |
| Writing and learning | On the same GPUs, in turns | V4.1 §5.2.1 |
| Interruption | After any token, with KV cache and expert choices kept | V4.1 §5.2.3 |

### Order of steps

1. **Make the tasks** with the five steps of Figure 25.1, and check them again whenever they're used.
2. **Fill up.** Send out groups of attempts until the chosen number is in progress, with a limit for each dataset.
3. **Refill.** Each time as many attempts have finished as the next group needs, send it out.
4. **Drop** some of the short attempts that come back first, until the batches look like the tasks.
5. **Stop** all writing at the next token when enough attempts are finished. Keep the caches and the expert choices.
6. **Learn** with GRPO and the saved experts. Leave out tokens that are too old.
7. **Go on** with the new parameters, each attempt from the token where it stopped.
8. **Clean up** what was saved for an attempt when it finishes.

### Formulas

```text
advantage(j)  = score(j) − average score of its group
age(token)    = current version − version that wrote it
weight(token) = 1 if age ≤ limit, 0 if not                 the limit isn't public
ratio(token)  = probability now / probability recorded     used by AReaL and GLM-5
places in use = time spent writing / (places × time)       1 when nothing waits
```

### Settings from open recipes

These come from comparable projects, and may differ from DeepSeek's own:

| | AReaL | GLM-5 | Olmo 3, 32B |
|---|---|---|---|
| GPUs | Separate for writing and learning | Separate | 160 for writing, 64 for learning |
| Oldest data allowed | 4 versions for code, 8 for maths | A limit, not given | 8 versions |
| Tokens written by an old version | Corrected | Corrected, and dropped if the ratio is far from 1 | Corrected by at most a factor of 2 |
| Attempts that failed through no fault of the model | Not mentioned | Left out | Not mentioned |

*Reported in [AReaL, §7.1](https://arxiv.org/html/2505.24298v5#S7.SS1), [GLM-5, §4.1.2](https://arxiv.org/html/2602.15763v2#S4.SS1.SSS2) and [Olmo 3, Table 49](https://arxiv.org/html/2512.13961v2#Ax2.T49).*

### Changed since V4

| | V4 | V4.1 |
|---|---|---|
| Training | Interruptible, with a record of every token | Asynchronous, and it resumes from the saved state |
| The agent's loop | In the GPU job, rebuilt from a record of commands | In the sandbox platform, frozen and resumed |
| Sandboxes at once | Hundreds of thousands | Millions |

## The reader's check

This check shows both the waste of waiting and the first side effect.

You need:

- ten tasks that take 2, 3, 5, 8, 10, 15, 20, 30, 60 and 120 minutes, all started at once
- a batch of four finished tasks for each learning step

1. Which tasks fill the first batch, and how do they compare with the average task?
2. If training waited for all ten, what share of the time would the ten places be in use?

Try it before reading on.

1. The first four to finish take 2, 3, 5 and 8 minutes, 4.5 on average. All ten average 27.3 minutes. So the first batch shows tasks that are six times shorter than usual.
2. The tasks take 273 minutes together. Ten places for 120 minutes are 1,200. So they'd be in use for 23% of the time, and wait for the rest.

**A second check.** The model changes every 10 minutes, and tokens more than four versions old don't count. How much of the 120-minute task teaches anything? When it ends, a token from its last 10 minutes has an age of 0, and one from the 10 minutes before has an age of 1. Ages 0 to 4 cover the last 50 minutes, or 42%. A tight limit wastes most of a long task. A loose one lets old choices in.

## What isn't public

- **The tasks.** None has been published, nor their number or their mix.
- **The sizes.** The attempts in progress, the group and the batch are missing, and so is the time between two versions of the model.
- **The limits.** It's not known how old a token may be, how many old samples a batch may hold, or how many early ones are dropped.
- **The correction for age.** The report describes only what's left out. Whether the rest is corrected, as in AReaL, isn't said.
- **The cost.** Neither the GPUs nor the ordinary machines used for a run are given.

## Next

That completes the training. [Chapter 26](26-running-the-model.md) opens the part about serving. It shows how the finished model answers many people at once, from the first token of a prompt to the last one of the answer.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib).

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §5.1.1, §5.1.2, §5.1.3, §5.2, §5.2.1, §5.2.2, §5.2.3 | Tasks, sandboxes, asynchronous training and its side effects | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.2.3, §5.2.4, §5.2.5 | The kinds of sandbox, why answers can't start over, and how long ones are moved | `deepseek2026v4` |
| [DeepSeek Elastic Compute (DSec): A Sandbox Infrastructure for Effective Agentic Training at Scale](https://arxiv.org/abs/2609.22978), §2.2, §4.3, §6.2, §6.4 | How sandboxes are used, how long they last, and how agents misbehave | `huang2026dsec` |
| [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298), §1, §7.1, §7.4 | What asynchronous training gains, and how much age harms | `fu2025areal` |
| [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763), §4.1.1, §4.1.2 | A comparable setup with separate GPUs | `zeng2026glm5` |
| [Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374), §3.2 | Routing replay | `zheng2025stabilizing` |
| [Zero Mismatch, Simple Async RL: REINFORCE Zero, DeepSeek-V4.1 and Kimi K3.1](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl) | The same numbers in writing and learning, for V4.1-Flash | `shen2026zeromismatch` |
| [Olmo 3](https://arxiv.org/abs/2512.13961), Table 49 | Comparable settings | `olmo2025olmo3` |
