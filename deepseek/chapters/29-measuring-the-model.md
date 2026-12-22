# 29. Measuring the model

*Part VII, The 1214 release. First draft, 21 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

On DeepSWE, a test with 113 programming tasks, V4.1-Flash scores 74.2%. In a different coding program, the same weights score 65.5%. This chapter shows what else is in such a number besides the model: luck, the program around it, the effort and the test itself. Then it looks at what testers outside DeepSeek have found.

**New to this?** Read [chapter 25](25-training-agents-at-scale.md) for how an agent works, and [chapter 24](24-post-training-v41.md#one-number-for-effort) for effort.

**Already know how error bars work?** Skip to [The program around the model](#the-program-around-the-model), then go to [the blueprint page](#the-blueprint-page).

## The problem

Every choice in this book had to be checked with a test. Does the smaller cache cost quality? Did the new training help? Which version should go out? Each time, somebody compared two scores.

That's harder than it sounds, because a score can move while the model stays the same:

- **Luck.** The model draws its answers at random. Run the test again, and the score comes out a little different.
- **Setting.** A score belongs to the model, the program around it, the effort and the time limit, all together.
- **Reach.** Many tests hold only about a hundred tasks. People will ask for things that aren't in them.

So a builder has to know which gaps between two scores mean something.

## How it works

The first two subsections explain scores and luck. The others read DeepSeek's results with that in mind, and then those of outside testers.

### What a score counts

A **benchmark** is a fixed set of tasks with a way to check each answer. The model tries every task, often several times. The score is usually the share of all attempts that succeed. The report calls this **Pass@1**, because it's the chance to succeed with one attempt.

Four benchmarks come back throughout this chapter:

| Benchmark | What it asks for | Size | Attempts at each task |
|---|---|---|---|
| [DeepSWE v1.1](https://github.com/datacurve-ai/deep-swe) | Changes to real open-source projects | 113 tasks | 8 |
| [Terminal-Bench 2.1](https://www.tbench.ai/news/terminal-bench-2-1) | Problems to solve by typing commands | 89 tasks | 3 |
| [MathArena Apex](https://matharena.ai/apex/) | Very hard maths with a short answer | 12 problems | Not given |
| [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench) | Finding bugs planted in two programs | 105 bugs | 3 to 7 |

DeepSeek ran the first three itself, and gives the number of attempts for two of them ([§5.3.4](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS4)). The author of the last one runs it.

Some scores count something else. For Codeforces, DeepSeek reports a rating, as in chess. The model solves the problems of past contests, and is ranked among the people who took part ([V4 report, §5.3.1](https://arxiv.org/html/2606.19348v1#S5.SS3.SSS1)).

### How much of it is luck

Bug Hunt Bench shows luck directly, because its author publishes every run. December's version, 1214, found 57, 44 and 46 of the 105 bugs at maximum effort. Nothing changed between these three runs. Figure 29.1 shows all 26 runs of the last two versions in DeepSeek's own program.

![Figure 29.1. A dot plot of the bugs found in each run of Bug Hunt Bench, out of 105. The scale goes from 30 to 60. There are three rows of effort, each with a blue line for version 1017 and an orange line for version 1214. Each dot is one run, and a dark mark shows the average. At low effort, 1017 found 34, 34, 34, 36 and 36, and 1214 found 45, 46 and 48, so the two groups are far apart. At high effort, 1017 found 32, 37, 41, 41 and 45, and 1214 found 42, 47 and 53. At maximum effort, 1017 found 39, 40, 41, 42, 43, 47 and 47, and 1214 found 44, 46 and 57. There, the two groups overlap. The averages are 34.8 and 46.3 at low effort, 39.2 and 47.3 at high effort, and 42.7 and 49.0 at maximum effort.](figures/29-1-same-settings-again.svg)

*Figure 29.1. The same settings give another score each time. Each dot is one run.*

At low effort, the case is clear. Every run of 1214 beats every run of October's version, 1017. At maximum effort, the averages are 49.0 and 42.7. But two of 1214's three runs lie among those of 1017, so three runs can't settle it. 1214 also ran in a newer build of the program, and on Linux machines in the cloud, where 1017 had run on a Windows laptop ([run notes](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/results/run-notes.md)). So even a clear gap may not come from the model alone.

When a test has many separate tasks, its luck can be worked out without running it twice. The typical error is called the **standard error**. It depends on the score and on the number of attempts:

```text
standard error = √(score × (1 − score) / attempts)
```

DeepSWE has 113 × 8 = 904 attempts. At 74.2%, the standard error is √(0.742 × 0.258 / 904), or 1.5 points. If the test were run many times, about 19 scores in 20 would lie within two standard errors of their average. So V4.1-Flash scores 74.2%, give or take 2.9 points.

A gap between two scores holds the luck of both. Their errors combine like the short sides of a right triangle: √(1.5² + 1.5²) is 2.1 points. A gap should be at least twice as large as that before it means something. The table tests three claims that follow from the report ([Table 3](https://arxiv.org/html/2609.19969v1#S5.T3)):

| Claim | Gap | Two standard errors | More than luck? |
|---|---|---|---|
| V4.1-Flash beats V4-Flash on DeepSWE | 74.2 − 54.4 = 19.8 | 4.4 | Yes |
| V4.1-Flash beats Claude Opus 5 on DeepSWE | 74.2 − 74.0 = 0.2 | 4.1 | No |
| V4.1-Flash beats Claude Opus 5 on Terminal-Bench 2.1 | 90.6 − 89.1 = 1.5 | 5.2 | No |

*Calculated. The report doesn't say how often the other models were run, so the table assumes the same number of attempts.*

The formula takes every attempt as a separate draw. For a second run of the same tasks, that's a little too careful, because some tasks succeed every time and others never do. For other tasks of the same kind, it isn't careful enough, because eight attempts at one task don't make eight tasks. In the worst case only the 113 tasks count, and the error grows from 1.5 to 4.1 points.

### The program around the model

An agent works inside a scaffold, the program that runs its tools and hands back the results ([chapter 24](24-post-training-v41.md)). DeepSeek ran the same weights with the same settings in eight of them ([§5.3.4](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS4)). It also tried four versions of one, Claude Code ([Appendix B.1](https://arxiv.org/html/2609.19969v1#A2.SS1)). Figure 29.2 puts all of them side by side.

![Figure 29.2. Two dot plots side by side, for DeepSWE v1.1 and Terminal-Bench 2.1. Each row is one scaffold, with a blue dot for the score at effort 100 and a bar of two standard errors to each side. From the best on DeepSWE to the worst, the two scores are: mini-SWE 74.2 and 90.3, DeepSeek Harness Minimal 72.6 and 90.6, DeepSeek Harness Standard 70.5 and 85.8, Claude Code 69.8 and 88.0, DeepSeek Harness PTC 67.6 and 85.8, Pi 66.2 and 86.1, Codex 65.6 and 84.1, OpenCode 65.5 and 85.0. The bars are about 3 points long to each side on DeepSWE, and about 4 on Terminal-Bench. Below, in orange, are four versions of Claude Code: 2.1.105 with 68.4 and 87.3, 2.1.238 with 68.7 and 88.4, 2.1.251 with 69.8 and 88.0, 2.1.259 with 68.6 and 87.6. Their bars overlap almost completely.](figures/29-2-scaffold-versions.svg)

*Figure 29.2. One model in eight scaffolds, and in four versions of one. The bars reach two standard errors to each side (calculated).*

On DeepSWE, 8.7 points separate the best scaffold from the worst. That's a little more than the whole step from effort 25 to 100, which brings 8.2. The four versions of Claude Code differ by no more than luck.

More tools don't make a better scaffold. DeepSeek Harness does best in its Minimal mode, whose only tool is a command line. Its Standard mode has 26 tools and scores lower. The scaffold also changes how much the model writes. A run on DeepSWE takes about 130,000 tokens in Claude Code, and 223,000 in the Minimal mode (read from [Figure 11](https://arxiv.org/html/2609.19969v1#A2.F11) of the report).

Between testers, the gap can be larger still. On Terminal-Bench 4.1, DeepSeek gives 1214 a score of 61.1% ([model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md?plain=1#L47)). Artificial Analysis gives it 53.0% ([page](https://artificialanalysis.ai/models/deepseek-v4-1-flash)), and Vals AI 45.0% ([page](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214)). The last two both used a small program with one tool, and three attempts at each of the 66 tasks ([method](https://artificialanalysis.ai/methodology/intelligence-benchmarking), [method](https://www.vals.ai/benchmarks/terminal-bench-4-1)). So the 8 points between them are within luck. DeepSeek used Claude Code. It doesn't state its number of runs or its time limit, so nobody outside can tell where its lead comes from.

All three see a large step from 1017 to 1214, though, of 15 to 22 points. So the rule is to compare scores within one table, and never between two.

### Effort, and what an average hides

Figure 29.3 shows what more effort brings. The report plots ten levels for three groups of tests ([§5.3.3](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS3)).

![Figure 29.3. Six small line charts in two rows, with effort from 25 to 100 along the bottom. The upper row shows the score in blue, on a scale from 60 to 100%. The lower row shows the length in orange, in thousands of tokens for each answer or run, from 0 to 240. The columns are the average of eight reasoning tests, DeepSWE v1.1 and Terminal-Bench 2.1. The scores rise from 67 to 76, from 66 to 74 and from 82 to 91%, with small dips on the way. The lengths grow from 12 to 32, from 88 to 214 and from 18 to 88 thousand tokens. In the last two columns, the step from 90 to 100 is by far the largest.](figures/29-3-effort.svg)

*Figure 29.3. With more effort, scores rise slowly and answers grow fast. Values read from the report's Figure 9.*

From effort 25 to 100, each group gains 8 or 9 points. The price differs a lot. Answers become 2.7 times as long in the reasoning tests and 2.4 times in DeepSWE, but 5 times in Terminal-Bench 2.1. The last step is the dearest. From 90 to 100, a run on Terminal-Bench 2.1 grows by 84%, and the score doesn't rise at all.

The curves also dip here and there. At effort 60, DeepSWE scores 2.3 points less than at 40. That's well within two standard errors, so it needs no explanation.

The first curve is an average of eight tests, and averages hide things. More than half of its gain comes from one test, MathArena Apex, which goes from 25.3% to 65.6% ([Appendix B.3](https://arxiv.org/html/2609.19969v1#A2.SS3)). That test has only 12 problems. SimpleQA, which asks for plain facts, gains 1.4 points for answers 2.3 times as long. So more effort pays on very hard maths. It doesn't bring back a fact that the model never learned.

### When a test stops working

A test can become too easy. On Terminal-Bench 2.1, the five best models in the report all score between 88% and 91%. Such a test is **saturated**: it can't tell them apart any more. A harder one can. On Terminal-Bench 4.0, V4.1-Flash gets 31.2% and Claude Opus 5 gets 51.8% ([Table 3](https://arxiv.org/html/2609.19969v1#S5.T3)).

A test can also be cheated. An agent may find the answer instead of working it out: in a project's history, in leftover files or on the internet. DeepSeek cuts off the internet, removes the history and empties the caches. It still caught the model looking for ways around a test. In one on security, the model took Ubuntu's own packages apart ([§5.3.1](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS1)). Bug Hunt Bench had to throw out one run of 1017, which had read the answers outside its folder ([run notes](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/results/run-notes.md)). So reading what the agent did is part of measuring.

And a test can fail for dull reasons. DeepSeek's guide to running DeepSWE names one ([guide](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/evaluation/README.md?plain=1#L39)). Some of the checks need a kind of network address that Docker switches off. They're skipped, and count as failures.

A team can also build a test from real work, because public ones often miss it. For V4, DeepSeek collected about 200 programming tasks from more than 50 of its own engineers, and kept 30 after a check of their quality ([V4 report, §5.4](https://arxiv.org/html/2606.19348v1#S5.SS4)).

### What others measured

By 21 December 2026, six publishers outside DeepSeek had tested both of the last two versions at maximum effort:

| Tester | Benchmark | 1017 | 1214 |
|---|---|---|---|
| [Vals AI](https://www.vals.ai/benchmarks/terminal-bench-4-1) | Terminal-Bench 4.1 | 30.3% ± 3.2 | 45.0% ± 5.2 |
| [MathArena](https://matharena.ai/models/deepseek_deepseek_v41_flash_1214_claude_cloudflare) | Maths from new research papers | 35.3% ± 6.2 | 50.7% ± 7.9 |
| [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench) | 105 planted bugs | 42.7 | 49.0 |
| [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash) | Index of nine tests | 31 | 38 |
| [ARC Prize](https://arcprize.org/results/deepseek-v4-1-flash-1214) | ARC-AGI-2, puzzles with coloured squares | 78.1% | 80.8% |
| [LiveBench](https://livebench.ai/) | Weighted average of seven kinds of tasks | 67.6 | 70.2 |

Even the ± needs care. Vals AI's is one standard error, taken from three runs. MathArena's covers about two (calculated from its number of problems). The others give none. MathArena also changed the scaffold, from DeepSeek Harness for 1017 to Claude Code for 1214 ([1017's page](https://matharena.ai/models/deepseek_deepseek_v41_flash_1017_dsh)). So its gap doesn't belong to the model alone.

The table shows one test from each tester, and that's a choice. [Appendix F](../appendices/F-outside-evaluations.md) lists all 31 tests that both versions took. 1214 is ahead in 24 of them and behind in 7. If the two were equally good, a result as uneven as this, in either direction, would come up only about once in 300 times.

How large the gain is depends on the work. It's almost 15 points in Vals AI's hard tasks on a command line, and less than 3 in LiveBench's mix. In Vals AI's test of legal research, 1214 is behind. [Chapter 30](30-what-changed-in-1214.md) looks at what changed between the versions.

### What the report admits

The report names two parts of its design that could fail without any test showing it. One is the choice of a few entries in attention ([chapter 8](08-fewer-entries.md)), and the other is the replay after a pause ([chapter 27](27-keeping-the-cache-for-days.md)). DeepSeek's own tests found no loss. It still warns that "no finite test suite can cover every extreme input and deployment condition" ([§6](https://arxiv.org/html/2609.19969v1#S6)). It adds that close scores don't mean equal models, and that a gap to the best closed ones remains on the hardest tasks.

It's just as open about its first results with several agents at work ([§5.3.5](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS5)). They compare the best team setup with the best single agent. Picking the best of many setups afterwards also picks luck, on both sides.

## The blueprint page

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

Nothing in the model's files sets any of this. The values come from the report, the model card, and DeepSeek's guide to running DeepSWE, which came with September's release.

### Values DeepSeek reports

| What | Value | Where |
|---|---|---|
| Sampling in reasoning tests | Temperature 1.0, top-p 1.0 | V4.1 §5.3.1 |
| Sampling in tests with agents | Temperature 1.0, top-p 0.95 | V4.1 §5.3.1 |
| Context window | 1M tokens, or 512k for agents that work with pictures | V4.1 §5.3.1 |
| Scaffold for code | DeepSeek Harness Minimal, but mini-SWE for DeepSWE | V4.1 §5.3.1 |
| Scaffold for pictures | Claude Code | V4.1 §5.3.1 |
| Against cheating | No internet, no Git history, no leftover caches | V4.1 §5.3.1 |
| Attempts at each task | 8 on DeepSWE v1.1, 3 on Terminal-Bench 2.1 | V4.1 §5.3.4 |
| Longest run | 500 steps | V4.1 §5.3.4 |
| One container for DeepSWE | 2 processor cores and 8 GB of memory | Guide, 4. Run the suite |
| 1214's coding tests | In Claude Code | 1214's model card, Introduction |

*Guide* stands for [DeepSeek's guide to running DeepSWE](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/evaluation/README.md?plain=1), followed by the heading to look under.

### Order of steps

This order combines DeepSeek's practice with the rules from this chapter.

1. **Fix the setting.** Write down the scaffold and its version, the effort, the sampling, the context window and the time limit.
2. **Test the test.** Run the known solutions first. A task whose own solution fails has to go.
3. **Close the ways around it.** Cut off the internet, remove the history and the caches, and keep the checks where the agent can't reach them.
4. **Run** every task several times, and save everything that the agent did.
5. **Read** some of the runs, above all the surprising successes.
6. **Work out** the score, its standard error, the tokens and the time.
7. **Compare** only scores from the same setting, and only trust gaps of at least two standard errors.
8. **Look** at each test and each effort level before taking an average.

DeepSeek did step 2 for one benchmark, ProgramBench. It kept the 172 tasks whose own solution passes at least 95% of the checks ([§5.3.5](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS5)).

### Formulas

```text
score               = attempts that succeed / all attempts
standard error      = √(score × (1 − score) / attempts)
likely range        = score ± 2 × standard error             about 19 cases in 20
error of a gap      = √(error₁² + error₂²)
smallest clear gap  = 2 × error of the gap
attempts needed     = 8 × score × (1 − score) / gap²         for two scores close together
chance of k or more = (C(n, k) + … + C(n, n)) / 2^n          k wins in n, for equal versions
C(n, k)             = n! / (k! × (n − k)!)                   ways to pick k tests of n
```

### Changed since V4

| | V4 | V4.1 |
|---|---|---|
| Scaffold for code | DeepSeek's own, with a command line and a file editor | DeepSeek Harness Minimal, with only a command line |
| Other scaffolds | Not compared | Seven more |
| Context window for agents | 512K tokens | 1M tokens |
| Effort | Three modes | Levels from 1 to 100 |
| Terminal-Bench | 2.0 | 2.1, 3.0 and 4.0 |

## The reader's check

LMSYS gave V4.1-Flash a maths contest, with 480 attempts in all. The model got 453 right with a replay of the last 128 tokens ([chapter 27](27-keeping-the-cache-for-days.md#what-the-shortcut-changes)), and 453 without it ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)). What does that prove?

You need:

- the formula for the standard error
- the rule that a gap should be at least two standard errors

1. What's the score, and how large is its standard error?
2. How large would a loss from the replay have to be before this test could show it?

Try it before reading on.

1. 453 / 480 is 94.4%. The standard error is √(0.944 × 0.056 / 480), or 1.05 points.
2. Both scores have the same error, so the gap's is √(1.05² + 1.05²) = 1.5 points. Two of those are 3 points. So the test rules out a loss of more than about 3 points. A loss of 1 point would look just like luck.

**A second check.** How many attempts at each task of DeepSWE would show a gap of 2 points, at a score near 74%? The formula gives 8 × 0.74 × 0.26 / 0.02² = 3,848 attempts, or 34 for each of the 113 tasks. At effort 100, a run takes about 214,000 tokens. That makes 820 million tokens for each model.

## What isn't public

- **How the other models were tested.** The report's main table doesn't give their number of attempts or their scaffolds.
- **The luck in DeepSeek's scores.** Neither the report nor the model card gives an error range.
- **The full setting of 1214's tests.** The model card names the scaffold for code. It doesn't give the number of runs, the effort or the time limits.
- **What the agents did.** DeepSeek describes some attempts at cheating, but hasn't published the runs. Nobody outside can look for more.
- **The private tests.** THU-ResearchMath, with 65 problems, belongs to Tsinghua University, and the Codeforces rating is worked out inside DeepSeek. Nobody else can repeat them.

## Next

The same benchmarks now serve to compare three releases. [Chapter 30](30-what-changed-in-1214.md) puts September, October and December side by side, file by file.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §5.3.1, §5.3.3, §5.3.4, §5.3.5, §6, Appendix B.1, Appendix B.3, Figure 11, Table 3 | The tests, their setting, the scaffolds, the effort curves and the limits | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.3.1, §5.4 | How the Codeforces rating is worked out, how V4 was tested, and tests from real work | `deepseek2026v4` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 1214's scores, and the scaffold behind them | `deepseek2026v41flash1214` |
| [DeepSeek-V4.1-Flash (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | The guide to running DeepSWE | `deepseek2026v41flashrepo` |
| [DeepSWE](https://github.com/datacurve-ai/deep-swe) | What DeepSWE asks for, and its number of tasks | `datacurve2026deepswe` |
| [Terminal-Bench 2.1](https://www.tbench.ai/news/terminal-bench-2-1) | The number of tasks in Terminal-Bench 2.1 | `tbench2026tb21` |
| [MathArena Apex: Unconquered Final-Answer Problems](https://matharena.ai/apex/) | The number of problems in MathArena Apex | `dekoninck2025apex` |
| [Bug Hunt Bench: 105 real bugs in two production repos, graded blind](https://github.com/phuryn/bug-hunt-bench) | Every run of 1017 and 1214 | `huryn2026bughunt` |
| [DeepSeek V4.1 Flash 1214 Benchmarks and Cost](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214) | Scores on Terminal-Bench 4.1, and how they were made | `valsai2026v41flash1214` |
| [MathArena: DeepSeek-V4.1-Flash-1214 Results](https://matharena.ai/models/deepseek_deepseek_v41_flash_1214_claude_cloudflare) | Scores on new maths | `matharena2026v41flash1214` |
| [DeepSeek V4.1 Flash 1214: Intelligence, Performance and Price Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash) | Scores on an index of nine tests | `artificialanalysis2026v41flash1214` |
| [DeepSeek V4.1 Flash 1214: ARC-AGI Results](https://arcprize.org/results/deepseek-v4-1-flash-1214) | Scores on ARC-AGI-2 | `arcprize2026v41flash1214` |
| [LiveBench 2.0](https://livebench.ai/) | Scores on seven kinds of tasks | `livebench2026v41flash1214` |
| [SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) | The maths contest with and without the replay | `lmsys2026v41` |
