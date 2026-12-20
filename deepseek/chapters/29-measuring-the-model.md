# 29. Measuring the model

*Part VII, The 1214 release. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

On 14 December 2026 DeepSeek published V4.1-Flash-1214 with a short model card, five benchmark rows and no technical report. The September report describes different weights, and at least six independent publishers had posted outside evaluations by 20 December. This chapter takes the measurements apart: who ran each test, at what effort, in which scaffold and over how many samples; where one checkpoint changes its apparent score; and how much luck a percentage can hold.

**New to this?** Read from the top. The chapter uses the effort dial from [chapter 24](24-post-training-v41.md) and the cache-related errors from [chapter 8](08-fewer-entries.md) and [chapter 9](09-reading-with-half-the-network.md), recalling each term where it's first needed.

**Already know benchmark evaluation?** Start at [Bug Hunt Bench](#bug-hunt-bench-105-planted-bugs) or at [the blueprint page](#the-blueprint-page).

## The problem

On 14 December 2026 a team choosing a coding model could read two tables. The September report gives V4.1-Flash 90.6 on Terminal-Bench 2.1, 74.2 on DeepSWE v1.1 and 31.2 on Terminal-Bench 4.0, in a column labelled Max ([V4.1 report, Table 3](https://arxiv.org/html/2609.19969v1#S5.T3)). The December model card gives 1214 61.1 on Terminal-Bench 4.1 and 13.1 on SWE-sweep, against 39.2 and 4.9 for 1017 ([1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L45-L55)). The numbers do not contradict each other; they are not on one scale. Benchmark versions, weights and harnesses differ; the December card states no effort level.

A score is a task set's result under a particular procedure. The procedure includes a **scaffold**, the software around the model that supplies its system prompt, tools, context management and turn-taking, plus effort, attempts, stopping rule and averaging. At Max effort the September checkpoint scores 74.2 on DeepSWE inside mini-SWE and 65.5 inside OpenCode; changing only the Claude Code version moves it from 68.4 to 69.8; lowering effort from 100 to 25 takes Terminal-Bench 2.1 from 90.6 to 82.4 ([Table 4](https://arxiv.org/html/2609.19969v1#S5.T4), [Table 5](https://arxiv.org/html/2609.19969v1#A2.T5), [§5.3.2](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS2)).

The tempting use of such numbers is to pick the highest for each model and subtract. That fails in three ways:

- **One headline can combine several deployments.** The headline agentic scores use whichever scaffold did best: mini-SWE for DeepSWE at 74.2, DeepSeek Harness Minimal for Terminal-Bench 2.1 at 90.6. DeepSeek Harness Standard gives 70.5 and 85.8 in the same table.
- **A score is a sample.** The report prints point estimates without intervals or raw counts. Bug Hunt Bench gets 57, 44 and 46 fixed bugs of 105 from three identical 1214 max runs, a range of 13 points (calculated); the 6.3-point gap between the 1214 and 1017 max means (calculated) is smaller than either run range.
- **The evidence comes from different hands.** The September report and December card are DeepSeek's. The outside evaluations discussed here are not, but neither uses DeepSeek's benchmarks or scoring; Bug Hunt Bench does run through DeepSeek Harness and API, as noted below. They cannot confirm a row of Table 3, only whether the direction of change survives outside DeepSeek's tests.

## How it works

A benchmark score is produced in stages: a checkpoint is fixed, a task set and metric are chosen, a scaffold and decoding settings applied, attempts sampled, answers scored and a mean printed. Figure 29.1 starts with the report's cleanest controlled comparison. One checkpoint, one task set and one scaffold at a time, with only the requested effort changing.

### One dial, two sets of numbers

The report calls *b* a reasoning-effort control; the evaluation sweeps it from 25 to 100 ([§5.3.3](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS3)). Figure 29.1 plots the endpoints that the text prints.

![Figure 29.1. Two stacked panels of endpoints from the V4.1 report; effort 25 is blue and effort 100 is orange, and straight connectors only join the printed endpoints. Panel A plots score from 20 to 100 percent. The eight-benchmark mean Pass@1 rises from 67.1 to 76.3, a gain of 9.2 points. DeepSWE v1.1 with mini-SWE rises from 66.0 to 74.2 on Resolved, a gain of 8.2. Terminal-Bench 2.1 with DeepSeek Harness Minimal rises from 82.4 to 90.6 on Pass@1, a gain of 8.2. MathArena Apex 2025 rises from 25.3 to 65.6 on Pass@1, a gain of 40.3. Panel B plots mean output tokens per response from 0 to 90k. AIME 2026 rises from 4.6k to 11.4k tokens, about 2.5 times; MathArena Apex 2025 from 29.1k to 86.1k, about 3.0 times. A footer says that output tokens grow 2.0 to 3.1 times across the eight reasoning benchmarks, that the three score setups cost roughly 2.5 times more tokens, and that effort 60 to 80 recovers most accuracy at less than half the maximum token budget. Only the endpoints are plotted; intermediate effort levels are not printed as numbers.](figures/29-1-effort-endpoints.svg)

*Figure 29.1. The report's effort endpoints: score and output length both rise, unevenly.*

Raising effort from 25 to 100 lifts the eight-benchmark mean Pass@1 from 67.1% to 76.3%, DeepSWE v1.1 from 66.0% to 74.2% and Terminal-Bench 2.1 from 82.4% to 90.6%: gains of 9.2, 8.2 and 8.2 points (calculated), at roughly 2.5× more output tokens ([§5.3.2](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS2)).

The average hides a range: output grows 2.0 to 3.1× (AIME 2026 4.6k to 11.4k tokens; MathArena Apex 2025 29.1k to 86.1k), and named accuracy gains run from 1.3 (GPQA Diamond) to 40.3 (MathArena Apex 2025) points; AIME 2026 reaches 100% ([Appendix B.3](https://arxiv.org/html/2609.19969v1#A2.SS3)).

Gains are front-loaded: effort 60 to 80 recovers most of the maximum setting's accuracy at less than half its token budget, while the final step to 100 lengthens agent trajectories by 1.6 to 1.8× for marginal improvements ([§5.3.2](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS2)). No intermediate table is printed; the curve appears only in [Figure 9](https://arxiv.org/html/2609.19969v1#S5.F9) and [Figure 12](https://arxiv.org/html/2609.19969v1#A2.F12).

### Who ran each test

The V4.1 report describes V4.1-Flash, the September checkpoint, not 1214. Its post-training evaluation focuses on reasoning and agentic ability; knowledge-intensive performance is largely inherited from pre-training ([§5.3.1](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS1)). The harness changes with the benchmark. Reasoning tasks use temperature and top-p of 1.0. Code agents use DeepSeek Harness Minimal with a 1M-token context and top-p 0.95, except DeepSWE v1.1 (mini-SWE, for its official setup) and SEC-Bench Pro (Claude Code, for session compaction). Visual-agent tasks use Claude Code with a 512k-token context; Agents' Last Exam and AutomationBench use their official scaffolds ([§5.3.1](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS1)).

Table 3 has nineteen rows and six metrics: Pass@1, Resolved, Rating, Almost@1, Score and Pass@5 ([Table 3](https://arxiv.org/html/2609.19969v1#S5.T3)). A Codeforces rating is an Elo estimate; ProgramBench's Almost@1 counts rollouts scoring at least 0.95; ZeroBench-main is Pass@5.

| Evidence, 20 December 2026 | Weights | Run by | Harness | Effort |
|---|---|---|---|---|
| V4.1 report, September | V4.1-Flash, September | DeepSeek | DSH Minimal, mini-SWE, Claude Code and official scaffolds; varies by benchmark | Max in Table 3; 25 to 100 in the effort panels |
| 1214 model card, 14 December | 1214, with 1017 as comparator | DeepSeek | Claude Code for coding-agent rows | Not stated |
| Artificial Analysis, 20 December snapshot | 1214 max and high; 1017 max | Artificial Analysis | Its own harness, nine evaluations | Max and high |
| Bug Hunt Bench, 20 December snapshot | 1214 and 1017 | Paweł Huryn | DeepSeek Harness through the DeepSeek API | Max, high and low |

*Sources: V4.1 report §5.3 and Appendix B.1; the [1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L45-L55); [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash); [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/README.md). Outside rows are the 20 December 2026 snapshots; the rows are not on one scale.*

The last two rows are third-party: someone outside DeepSeek ran the tests. Artificial Analysis uses its own harness for nine evaluations; Bug Hunt Bench is one person's 105-bug set with a private runner and answer key, run through DeepSeek Harness and API. Neither uses DeepSeek's benchmark suites or scoring.

### The same model in eight harnesses

Table 4 changes only the scaffold at Max effort. Checkpoint, tasks, decoding (temperature 1.0, top-p 0.95), Linux containers, 1M-token context and a 500-round limit are fixed; each scaffold keeps its native prompts and tools, with no experimental system prompt ([Table 4](https://arxiv.org/html/2609.19969v1#S5.T4); [Appendix B.1](https://arxiv.org/html/2609.19969v1#A2.SS1)). Eight configurations cover six families: Claude Code, Codex, OpenCode, Pi, mini-SWE and three DeepSeek Harness modes. N = 8 on DeepSWE v1.1 and N = 3 on Terminal-Bench v2.1; Terminal-Bench has no network. Figure 29.2 plots the scores.

![Figure 29.2. Two dot-plot panels for the same V4.1-Flash checkpoint at Max effort, with DeepSWE v1.1 in blue and Terminal-Bench v2.1 in orange; each dot is a reported score. Panel A lists eight scaffold configurations from six families. DeepSWE scores: Claude Code v2.1.251 69.8, Codex v0.147.0 65.6, OpenCode v1.18.15 65.5, Pi v0.84.2 66.2, mini-SWE 74.2, DeepSeek Harness Minimal 72.6, Standard 70.5 and PTC 67.6. Terminal-Bench 2.1 scores: 88.0, 84.1, 85.0, 86.1, 90.3, 90.6, 85.8 and 85.8 in the same order. The DeepSWE span from lowest to highest is 8.7 points; the Terminal-Bench span is 6.5 points. Panel B lists four Claude Code versions at Max effort. DeepSWE scores: v2.1.105 68.4, v2.1.238 68.7, v2.1.251 69.8, v2.1.259 68.6, with the report's average 68.9. Terminal-Bench scores: 87.3, 88.4, 88.0, 87.6, with average 87.8. The four-version span is 1.4 points on DeepSWE and 1.1 on Terminal-Bench. A footer gives the shared run settings and notes that no intervals are printed.](figures/29-2-scaffold-versions.svg)

*Figure 29.2. The same V4.1 checkpoint at Max effort: scaffold and version move the score by different amounts.*

DeepSWE runs from 65.5 (OpenCode) to 74.2 (mini-SWE); Terminal-Bench from 84.1 (Codex) to 90.6 (DeepSeek Harness Minimal). The spans are 8.7 and 6.5 points (calculated). Mini-SWE leads DeepSWE and is second on Terminal-Bench; DeepSeek Harness Minimal the reverse. Table 3's 74.2 and 90.6 are these two best configurations, not one deployment.

Inside DeepSeek Harness the modes differ by 5.0 points on DeepSWE (72.6, 70.5, 67.6) and 4.8 on Terminal-Bench (90.6, 85.8, 85.8) (calculated). Minimal has one bash tool; Standard 26 initial tools including web search and fetch; PTC runs TypeScript through `run_code` with 24 underlying tools; Standard and PTC are version `v0.1.1+custom.202609011522` ([Appendix B.1](https://arxiv.org/html/2609.19969v1#A2.SS1)). The fuller configurations do worse here; the score depends on an interface the reader cannot tune from the report.

Four Claude Code versions at Max span just 1.4 points on DeepSWE (68.4, 68.7, 69.8, 68.6 for v2.1.105, .238, .251 and .259) and 1.1 on Terminal-Bench (87.3, 88.4, 88.0, 87.6) ([Table 5](https://arxiv.org/html/2609.19969v1#A2.T5)). The averages are 68.9 and 87.8 from unrounded scores; Table 4 uses v2.1.251. A pinned version matters for exact reproduction, much less than the family here.

N = 8 and N = 3 count samples per task, not spread across samples or repeated evaluations, so no confidence statement can be attached to these point estimates.

### Effort is not a scaffold-free dial

Appendix B.2 repeats the effort sweep inside three scaffolds, Claude Code, DeepSeek Harness Minimal and mini-SWE, on DeepSWE v1.1 and Terminal-Bench v2.1 from the same checkpoint ([Figure 11](https://arxiv.org/html/2609.19969v1#A2.F11); [Appendix B.2](https://arxiv.org/html/2609.19969v1#A2.SS2)). In all six scaffold-benchmark pairs, mean output tokens per trajectory rise monotonically with effort. Pass@1 improves overall but is not monotone at intermediate settings in most panels: the report describes plateaus and dips. The text prints no per-point scores.

Calibration differs. On DeepSWE, Claude Code is flattest and spends comparatively few extra tokens; DeepSeek Harness Minimal starts lowest and gains most at the largest token cost; mini-SWE lies between. On Terminal-Bench the three are compressed into a narrow band, ordered at maximum effort as DeepSeek Harness Minimal, mini-SWE, Claude Code. The report concludes that scaffold choice matters at least as much as the effort tier once the task is nearly saturated ([Appendix B.2](https://arxiv.org/html/2609.19969v1#A2.SS2)).

This qualifies §5.3.3's statement that accuracy improves monotonically on reasoning-intensive benchmarks and software engineering tasks, and Figure 12's "no benchmark ever degrading as the effort increases" for eight reasoning benchmarks ([§5.3.3](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS3); [Appendix B.3](https://arxiv.org/html/2609.19969v1#A2.SS3)). The panels differ: the eight reasoning benchmarks rise monotonically, while most of the three-scaffold coding panels do not. More effort reliably buys tokens in every pair measured; reliable accuracy gains belong to the setups the report chose. [Chapter 24](24-post-training-v41.md) quoted the same tension.

Costs also differ: the final step to 100 lengthens agent trajectories by 1.6 to 1.8×, while full-range output growth on single-response reasoning benchmarks is 2.0 to 3.1× ([§5.3.2](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS2); [Appendix B.3](https://arxiv.org/html/2609.19969v1#A2.SS3)). A user choosing an API tier on an untested scaffold is extrapolating from three curves.

### A preliminary multi-agent result

Section 5.3.5 changes the unit from one agent to several. In DeepSeek Harness's Agent Team mode a lead creates named, persistent teammates; they share a repository checkout and a durable mailbox, and the lead assigns tasks, reviews changes and answers ([§5.3.5](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS5)). The report calls the experiments preliminary and compares the strongest observed multi-agent configurations with the strongest available single-agent baselines.

ProgramBench is filtered to 172 high-confidence tasks whose reference solutions pass at least 95% of hidden tests; up to three rollouts per task were planned, 516 per configuration. Its metric is Almost@1, the fraction of rollouts scoring at least 0.95. FrontierSWE v2 uses a no-GPU subset of public tasks and reports Mean@5. Deadlines are 1 to 12 hours on ProgramBench and 1 to 20 hours on FrontierSWE v2; each deadline uses outputs available then ([§5.3.5](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS5)).

At every deadline, the report says, multi-agent beats single-agent on both benchmarks ([Figure 10](https://arxiv.org/html/2609.19969v1#S5.F10)). ProgramBench's multi-agent Almost@1 rises from 13.59% at 1 hour to a peak of 30.04% at 8 hours; the text gives 12.79% and 20.39% for single-agent without attaching a deadline to the second number. FrontierSWE v2's Mean@5 rises from 13.50% at 1 hour to 32.90% at 20 hours for multi-agent, against 10.50% and 28.20% for single-agent. For FrontierSWE v2, those explicit endpoints give gaps of 3.0 points at 1 hour and 4.7 at 20 hours (calculated).

The selection rule limits the claim. Comparing the strongest observed multi-agent configuration with the strongest available single-agent baseline compares maxima, not a pair matched for tokens, wall time or agent count. No intervals are given; the two benchmarks use different metrics, Almost@1 and Mean@5. The mode was itself trained with task performance, a collaboration bonus and a derived-latency penalty in its reward ([§5.3.5](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS5)). The result concerns a trained system, not agents added to a fixed policy. "Preliminary" is the report's own word; direction is consistent, size is not yet general.

### The 1214 model card

V4.1-Flash-1214 arrived on 14 December 2026 with a model card and no new technical report ([1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)). Its five benchmark rows are vendor-run, like the report's, but they are not the report's rows and do not extend its tables. The table copies them with the card's 1017 comparator.

| Benchmark | 1214 | 1017 | Note |
|---|---|---|---|
| Terminal-Bench 4.1 | 61.1 | 39.2 | |
| Terminal-Bench Science 0.1 | 46.5 | 11.3 | |
| SWE-sweep | 13.1 | 4.9 | |
| OSWorld V2.1 | 83.3* | 74.9* | offline subset for starred scores |
| THU-ResearchMath | 65.7 | 42.7 | private, 65 research-level maths problems |

*Reported in the [1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L45-L55). The footnote says coding-agent benchmarks for 1214 use the Claude Code harness; the table states no effort level. Starred OSWorld scores use the official offline subset of 82 tasks without internet access; unmarked scores in the card's comparison columns are cited from official reports. THU-ResearchMath is a private benchmark from Tsinghua University.*

Three differences matter. The coding-agent rows use Claude Code, where the report's headline DeepSWE and Terminal-Bench scores use mini-SWE and DeepSeek Harness Minimal. Benchmark versions moved: the report has Terminal-Bench 2.1, 3.0 and 4.0, while the card's first row is 4.1. The card states no effort level, so 61.1 cannot be assigned to max. Even a matching version is not a common yardstick: the October card says its Terminal-Bench 4.0 row used Claude Code and gives 42.3 for 1017 against the September report's 31.2 ([1017 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/README.md#L49-L65)).

The card also claims that against 1017, 1214 keeps output length comparable while parallel tool calls cut round trips and wait time. A Pareto figure on DeepSWE v1.1 and Terminal-Bench 4.1 has no printed timings for its points ([1214 model card, lines 57 to 63](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L57-L63)). Outside tests measure speed differently: Artificial Analysis gives 16.4 minutes per index task for 1214 max against 11.7 for 1017; Bug Hunt Bench's wall time falls from 62 to 49 minutes at max, 53 to 32 at high and 34 to 26 at low. Neither tests the vendor's figure.

### Artificial Analysis: nine tests, one index

Artificial Analysis is an outside evaluator. Its page, read on 20 December 2026, gives Intelligence Index v5.1 scores of 38 for 1214 max, 36 for 1214 high and 31 for 1017 max; time per index task 16.4 minutes against 11.7; and cost per task $0.97 against $0.69 ([Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash)). The index is a composite on its own scale, not a percentage and not a DeepSeek row.

Version 5.1 combines nine evaluations: AA-Briefcase v1.1, AutomationBench-AA v1.5, Terminal-Bench 4.1, FrontierCode-AA 2.0, AA-Omniscience v1.1, GDP.pdf v1.1, HLE-Diamond, FrontierPhysics and Terminal-Bench-Science 0.1 ([Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash)). Two names overlap, but not versions or harness: the report's AutomationBench is v1.0.6 and its Terminal-Bench rows 2.1 to 4.0. A score of 38 is outside evidence that December is stronger overall on someone else's suite. It confirms no row of Table 3, and the seven-point gap over 31 (calculated) is not percentage points.

Cost is reported beside it: 1214 max produces 235k output tokens and 49M input tokens per task (0.48% output to input), which the page calls very verbose against a 141k median for similar open-weight models. Time is roughly 1.4× longer and cost about 1.4× higher than 1017 max (calculated). Higher effort buys two index points, 36 to 38, at a heavier token count; no time is listed for the high row.

The snapshot prints no interval for the index: single values for 38, 36 and 31, with no run count or spread attached. It is a different organisation, on a suite it chose, finding the same direction as DeepSeek's tables. It cannot say by how much 1214 beats 1017 on one task family, and its aggregate cannot be compared numerically with Terminal-Bench or DeepSWE.

### Bug Hunt Bench: 105 planted bugs

Bug Hunt Bench is the second outside evaluation examined here. It is built and run by Paweł Huryn of Product Compass; the README is dated 20 December and this chapter uses commit `24a4f04a6e08d4220d90500e23fb2738ad7870dd` ([Bug Hunt Bench README](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/README.md)).

It plants 105 bugs in two unrelated TypeScript repositories: 45 in a roughly 28,000-line VS Code extension and 60 in a roughly 60,000-line React and TypeScript learning-management system. The second repository's 60 bugs are regressions that shipped and were later fixed, re-introduced from their own fix commits. The tests stayed green when the bugs went in ([README](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/README.md#what-bug-hunt-bench-is)). Every model gets the same prompt: fix as many planted bugs as possible, keep tests green, write a `BUGS_FOUND.md`. One round per model per repository, no network, no Git history; DeepSeek's rows ran in DeepSeek Harness through the DeepSeek API.

The diff, not the model's report, is ground truth. A blind judge compares each diff with a withheld answer key; model names are redacted. OpenAI arms are graded by Grok and all others by GPT-5.5 through Codex, so no model grades itself or a sibling. All six early repo-1 arms reproduced exactly under a second judge from a different vendor ([README](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/README.md#who-grades-and-can-a-model-grade-its-own-work)). Only planted bugs whose fix the judge verified count, with no partial credit; extras and claimed-only fixes are kept out ([README](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/README.md#how-to-read-the-score)).

The blueprint page copies the six rows. At max, 1214 averages 49.0 of 105 over 3 runs and 1017 42.7 over 7, a gap of 6.3 points (calculated); at high the gap is 8.1 and at low 11.5 points (calculated). The direction is the same at every tier. Within 1214, max is only 2.7 points above low; within 1017 it is 7.9 above low (calculated). On this test 1214's low tier is nearly as good as its max.

The run data show the uncertainty. The 1214 max runs were 57, 44 and 46; the 1017 max runs 42, 41, 47, 47, 40, 43 and 39. The ranges are 13 and 8 points (calculated). The three 1214 runs have sample standard deviation 7.0 and standard error 4.0; the seven 1017 runs give 3.2 and 1.2. Treating the sets as independent, the 6.3-point gap has standard error about 4.2, so it is about 1.5 standard errors (all calculated). That is not a published interval.

On configurations run three times, the board reports, the mean moved by a median 1.8 points of 105 from the first run, and it has seen a 9-point range on a fixed configuration ([README](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/README.md#how-noisy-is-a-single-run)). The 1214 range of 13 points is in that territory; a 3-run mean is better than one run but not enough alone to settle a 6-point gap.

One qualification is visible only in the run data. The DeepSeek Harness version changed: the CSV records `dsh 0.2.1-rc.2` for 1017 and `dsh 0.3.0-rc.2` for 1214 ([run data](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/results/runs.csv)). The board's column says only "DeepSeek Harness / DeepSeek API". The release comparison therefore joins new weights to a newer harness; the improvement cannot be assigned wholly to the model. Comparisons among 1214's effort tiers use one harness version.

Cost and wall time point differently from the index. Mean bills are $3.25 for 1214 max against $1.84 for 1017 max; wall times are 49 against 62 minutes. Bills are actual invoices or credits deltas, not list estimates; wall time is agent time on the two repositories, excluding dependency installation ([README](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/README.md)).

The limits are size and ownership. Two repositories, one round per model per repository, 105 bugs and a single maintainer; the seeded repositories and answer key are withheld, so a reader cannot rerun a row. The score is out of 105, not a percentage, because the repositories hold different numbers of bugs. Models run without network or Git history, but repo 1 derives from a public extension; a model may know the fixed code, not which 45 defects were planted, and the README says the field's repo-1 scores (2 to 24 of 45) do not suggest recall ([README](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/README.md#could-a-model-have-seen-the-answers-is-the-benchmark-contaminated)).

### Four more outside evaluations

Four further independent publishers had posted 1214 results by 20 December: LiveBench 2.0 reports overall 70.2 against 67.6 for 1017; Vals AI 61.46% ± 1.30 on its index; ARC Prize 95.5% on ARC-AGI-1 and 80.8% on ARC-AGI-2 at max; and MathArena 50.70% ± 7.89 on ArXivMath. Their suites, harnesses and dates differ; Vals AI and MathArena show no 1017 comparison on the pages read, and ARC Prize's score depends on its harness adapter. [Appendix F](../appendices/F-outside-evaluations.md) records methods, dates and limits.

### Where the uncertainty comes from

Every percentage in the tables is a statistic computed from finite outcomes or scores. Its uncertainty has layers, and most are absent from the two vendor documents. Figure 29.3 separates the layers for the one case where the totals are published.

![Figure 29.3. Two panels on the sampling uncertainty of an AIME 2026 score. Panel A shows 453 correct answers in blue and 27 wrong answers in orange as a grid of 480 cells, forty across and twelve down. The count is 453 of 480, a success rate of 0.94375 or 94.375%. A scale beneath plots the estimate with a two-standard-error band from 92.27% to 96.48% and a 95% normal interval from 92.31% to 96.44%; the binomial standard error is 1.052 percentage points. Panel B is a horizontal bar chart in percentage points from 0 to 10. The largest spans are the DeepSWE scaffold range of 8.7 points, the DeepSWE effort gap of 8.2 points, the Terminal-Bench effort gap of 8.2 points and the Terminal-Bench scaffold range of 6.5 points, shown in blue. The two-standard-error sampling band of 2.1 points is orange. Two Claude Code version spans, 1.4 points on DeepSWE and 1.1 points on Terminal-Bench, are green. A footer notes that the spans are differences between reported point estimates, not standard errors; that the binomial band assumes 480 independent draws at one rate and leaves out run variance, scaffolds, effort and task sampling; and that the three 1214 max runs on Bug Hunt Bench spread over 13 points of 105.](figures/29-3-sampling-band.svg)

*Figure 29.3. A sampling band for 453 of 480 answers, beside the larger shifts that come from setup.*

If *n* independent answers each have success probability *p*, the proportion correct has standard error √(*p*(1 − *p*) ÷ *n*). At 453 of 480, that is 1.052 percentage points; a two-standard-error band is ±2.10 and a 95% normal interval ±2.06 ([SGLang and Miles](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)). The arithmetic is in [the reader's check](#the-readers-check). One answer is 0.21 points (calculated); 94.375% is an estimate from 480 draws.

The binomial layer is only a floor. The answers come from a finite suite, repeated samples share questions, and one model at one setting is used; the post prints only totals. Correlation would make the true error larger. The band also excludes run-to-run variation, prompt or seed changes and benchmark version, so a one-point margin is a minimum.

Where runs are published the contrast is direct. At 49 of 105, Bug Hunt Bench's binomial standard error is about 4.9 points (near five bugs), while the observed standard deviation of its three 1214 max runs is 7.0 bugs (calculated). The first assumes independent equally hard bugs; the second includes nondeterminism and run conditions.

Scores also differ in kind. If one attempt succeeds with probability *p* and attempts are independent, Pass@*k* = 1 − (1 − *p*)^*k*. At *p* = 0.5, Pass@1 is 50% and Pass@5 is 96.875%; at *p* = 0.2, Pass@5 is 67.232% (calculated, illustrative). Table 3 uses Pass@5 for ZeroBench-main, Almost@1 for ProgramBench, a Score for NL2Repo-Bench and a rating for Codeforces; it does not print the attempts behind each Pass@k.

Finally, the spans here are differences between point estimates, not standard errors. The 8.7-point scaffold span, 8.2-point effort span and 1.4-point version span have no interval and cannot be tested from the published data; they dwarf the one computable sampling band. The vLLM team reports its replay comparison as gaps within about 1.5 standard errors ([vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)).

### What the report admits

Section 6 is more candid than the tables. It says standard benchmarks "have increasingly reached saturation", that a narrow margin does not imply parity and that "a performance gap remains on the most challenging tasks". It names Fable-5 and GPT-6 Astra and says parity "does not imply that the model matches the frontier capabilities of leading closed-source systems on complex, high-difficulty reasoning and edge cases" ([§6](https://arxiv.org/html/2609.19969v1#S6)).

On robustness, §6 says internal evaluations covered diverse cases and saw no systematic degradation, but "no finite test suite can cover every extreme input and deployment condition". It names potential selection errors in CSA2 and approximate state reconstruction in SWA Bounded Replay, either of which could degrade capability in untested boundary cases, and promises stress-testing on sparse retrieval over long contexts and reconstruction at cache-resumption boundaries ([§6](https://arxiv.org/html/2609.19969v1#S6)). [Chapter 8](08-fewer-entries.md) and [chapter 9](09-reading-with-half-the-network.md) describe the mechanisms; the admission is that coverage is finite, not that the errors are zero.

Section 5.3.1 adds a measurement caveat. Despite restricting internet access, stripping Git histories and purging caches, DeepSeek still observes "instances of exploit-seeking behavior during testing", such as decompiling core Ubuntu Linux packages to find vulnerabilities in CyberGym. It warns that containers and validation scripts are increasingly gameable ([§5.3.1](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS1)). No rate, task list or score adjustment is given, so a reader cannot tell which scores are affected. The admission is stated and bounded, not quantified.

## The blueprint page

This page covers the evaluation settings and reported values of the September V4.1 report, the December 1214 model card, and the outside evaluations surveyed here and in [appendix F](../appendices/F-outside-evaluations.md). It does not put them on one scale: the report's checkpoint is V4.1-Flash, the card's is V4.1-Flash-1214, and the outside tests use different tasks and setups. Artificial Analysis runs its own harness; Bug Hunt Bench uses DeepSeek Harness and API.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in the V4.1 report | Value | What it sets | Status |
|---|---|---|---|
| Reasoning decoding | temperature 1.0; top-p 1.0 | Sampling for GPQA Diamond, HLE, Codeforces and MathArena Apex | Reported |
| Code-agent default | DeepSeek Harness Minimal; 1M-token context; temperature 1.0; top-p 0.95 | Code-agent runs except the two exceptions | Reported |
| Code-agent exceptions | DeepSWE v1.1: mini-SWE; SEC-Bench Pro: Claude Code | The benchmark-specific harnesses | Reported |
| Visual-agent harness | Claude Code; 512k-token context; temperature 1.0; top-p 0.95 | Chartography, BabyVision and ZeroBench | Reported |
| API effort tiers | low = 50; high = 75; max = 100 | Preset scalar effort values; Table 3 is at Max | Reported |
| Scaffold sampling | N = 8 on DeepSWE v1.1; N = 3 on Terminal-Bench v2.1 | Samples per task in the scaffold tables | Reported |
| Shared scaffold settings | Linux containers; temperature 1.0; top-p 0.95; 1M-token context; max_steps = 500; Terminal-Bench without network | Fixed across the eight configurations | Reported |
| Maximum context | 1,048,576 tokens | Longest sequence the released checkpoint accepts; the reports call this 1M | In the code |

*Reported in V4.1 §5.3.1, §5.3.4, Table 2 and Appendix B.1; the settings belong to the September checkpoint. The maximum context is in the pinned [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json).*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| Eight-benchmark mean Pass@1, effort 25 and 100 | 67.1% and 76.3% | V4.1 §5.3.2 |
| DeepSWE v1.1 (mini-SWE); Terminal-Bench 2.1 (DSH Minimal), effort 25 and 100 | 66.0% to 74.2%; 82.4% to 90.6% | V4.1 §5.3.2 |
| Accuracy gains, effort 25 to 100 | +1.3 GPQA Diamond; +2.6 LiveCodeBench; +11.5 Apex 2025 Shortlist; +40.3 MathArena Apex 2025; AIME 2026 reaches 100% | V4.1 Appendix B.3 |
| Highest and lowest of eight scaffold scores at Max | DeepSWE 74.2 (mini-SWE), 65.5 (OpenCode); Terminal-Bench 2.1 90.6 (DSH Minimal), 84.1 (Codex) | V4.1 Table 4 |
| Multi-agent endpoints | ProgramBench Almost@1 13.59% to 30.04% (multi), 12.79% and 20.39% (single); FrontierSWE v2 Mean@5 13.50% to 32.90% (multi), 10.50% to 28.20% (single) | V4.1 §5.3.5; Figure 10 |

*Reported by DeepSeek in its own runs; none is independently reproduced. The highest and lowest rows select two reported values from Table 4 without arithmetic. [Table 3](https://arxiv.org/html/2609.19969v1#S5.T3) holds the full scores; the 1214 card's five rows are quoted in the sections above.*

### Order of steps

Status: the sequence follows V4.1 §5.3.1, §5.3.4, §5.3.5 and Appendix B.1 to B.3. The report gives no seed or repetition count for Table 3; Table 4 reports N = 8 or 3 samples per task. Steps and formulas are the book's summary; settings, counts and figures are reported.

1. **Fix the checkpoint and benchmark.** V4.1-Flash; each Table 3 row has its own task set and metric.
2. **Choose the scaffold.** Table 3 uses the category settings; Table 4 varies only the scaffold and adds no experimental system prompt.
3. **Apply the sampling rule.** Temperature, top-p, context, step limit and network access; Table 4 holds them fixed while the scaffold changes.
4. **Sample attempts per task.** N = 8 on DeepSWE, N = 3 on Terminal-Bench in the scaffold tables; N is not given for every Table 3 row.
5. **Score each attempt.** A verifier or judge yields a success, score or rating; the metric differs by row.
6. **Average.** A mean over attempts and tasks; no interval, seed, per-run score or raw count is printed.
7. **Select the effort and report.** Table 3 at Max; effort figures 25 to 100; multi-agent results pick the strongest observed configurations. The 1214 card names Claude Code but no effort level.

The same counts as formulas, where *p* is the success probability of one attempt, *n* the number of attempts and *k* the number of independent attempts:

```text
share correct           = successes / n
percentage              = 100 × successes / n
standard error          = 100 × √( p(1 − p) / n )              percentage points
                          with p = successes / n
95% normal interval     = estimate ± 1.96 × standard error
two-standard-error band = estimate ± 2 × standard error
pass@k                  = 1 − (1 − p)^k                       k independent attempts
one item in n           = 100 / n                             percentage points

Worked case: 453 correct of 480
  p = 453 / 480 = 0.94375 = 94.375%
  SE = 100 × √(0.94375 × 0.05625 / 480) = 1.052 points
  95% normal interval = 94.375 ± 2.061 = 92.31% to 96.44%
  two-standard-error band = 94.375 ± 2.103 = 92.27% to 96.48%

Effort gap   = score at effort 100 − score at effort 25
Scaffold gap = highest scaffold score at Max effort − lowest scaffold score at Max effort
```

In the block, *p* is a single-attempt success chance, *n* the number of scored attempts and *k* the number of independent attempts in Pass@*k*. The standard error assumes independent Bernoulli trials. The block omits clustering within a task, variation between runs, changes of scaffold or effort, and the difficulty spread of the task set. Its 95% line is a normal approximation, reasonable near 94% with 480 trials but not exact, and unusable where no *n* is printed. The worked case is the 453 of 480 that [SGLang and Miles](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) report for AIME 2026 with replay off and on.

### At the 20 December snapshot

The outside pages change; these tables copy them as read on 20 December 2026, with the Bug Hunt Bench snapshot pinned to a commit. They are point snapshots, not standing properties.

| Measure, Intelligence Index v5.1 | 1214 max | 1214 high | 1017 max |
|---|---|---|---|
| Index score | 38 | 36 | 31 |
| Time per index task | 16.4 min | not listed | 11.7 min |
| Cost per index task | $0.97 | not listed | $0.69 |
| Output tokens per task | 235k | 224k | not listed |

*Read from the [Artificial Analysis model page](https://artificialanalysis.ai/models/deepseek-v4-1-flash) on 20 December 2026. The index combines nine evaluations: AA-Briefcase v1.1, AutomationBench-AA v1.5, Terminal-Bench 4.1, FrontierCode-AA 2.0, AA-Omniscience v1.1, GDP.pdf v1.1, HLE-Diamond, FrontierPhysics and Terminal-Bench-Science 0.1. Costs are its weighted average per task; time is its per-task measurement; no interval for the index is given.*

| Model and effort | Mean fixed / 105 | Runs | Individual run scores | Mean wall | Mean bill |
|---|---|---|---|---|---|
| 1214 max | 49.0 | 3 | 57, 44, 46 | 49 min | $3.25 |
| 1214 high | 47.3 | 3 | 47, 42, 53 | 32 min | $2.44 |
| 1214 low | 46.3 | 3 | 48, 46, 45 | 26 min | $1.37 |
| 1017 max | 42.7 | 7 | 42, 41, 47, 47, 40, 43, 39 | 62 min | $1.84 |
| 1017 high | 39.2 | 5 | 45, 37, 41, 41, 32 | 53 min | $1.27 |
| 1017 low | 34.8 | 5 | 34, 36, 36, 34, 34 | 34 min | $1.06 |

*Reported in the [Bug Hunt Bench README](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/README.md) and [run data](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/results/runs.csv), snapshot 20 December 2026 at commit `24a4f04a6e08d4220d90500e23fb2738ad7870dd`. Means, walls and bills average the listed runs. Bills are actual invoices or credits deltas; wall is agent time on the two repositories, excluding dependency installation. Both rows say DeepSeek Harness / DeepSeek API; the CSV labels the 1017 runs `dsh 0.2.1-rc.2` and the 1214 runs `dsh 0.3.0-rc.2`.*

### Changed since V4

| | V4 | V4.1 |
|---|---|---|
| Report's code-agent setup | One internal framework: bash and file-edit tools; 500 steps; 512K context ([V4 §5.3.1](https://arxiv.org/html/2606.19348v1#S5.SS3.SSS1)) | Category-specific: DSH Minimal with 1M tokens; mini-SWE for DeepSWE; Claude Code for SEC-Bench Pro ([V4.1 §5.3.1](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS1)) |
| Effort in evaluation | Three modes, Non-think, High and Max; 8K, 128K and 384K context on knowledge and reasoning tasks ([V4 §5.3.1](https://arxiv.org/html/2606.19348v1#S5.SS3.SSS1)) | One scalar 1 to 100; evaluations 25 to 100; API tiers low 50, high 75, max 100 ([V4.1 §5.3.3](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS3); Table 2) |
| Scaffold comparison | Not in §5.3 | Eight configurations from six families at Max (Table 4); four Claude Code versions (Table 5); three-scaffold effort panels (Figure 11) |
| Multi-agent | Not in §5.3 | Preliminary Agent Team results on ProgramBench and FrontierSWE v2 by deadline (Figure 10) |
| Real-world tasks | §5.4 adds proprietary internal metrics: Chinese writing, search, 30 white-collar tasks, an internal coding benchmark ([V4 §5.4](https://arxiv.org/html/2606.19348v1#S5.SS4)) | None; §5.3 covers reasoning and agentic benchmarks, with knowledge in Table 1 |

*Reported in V4 §5.3.1, §5.3.2 and §5.4 and V4.1 §5.3.1 to §5.3.5, Table 2 and Appendix B.1. Cells reading None printed record an absence in both evaluation sections. The 1214 card is later than both and is not part of this comparison.*

## The reader's check

Work out the sampling uncertainty of a score of 453 correct out of 480, and state how wide a two-standard-error band is. You need:

- The totals 453 correct of 480 AIME 2026 samples, the same with SWA bounded replay off and on, measured on four GB300 GPUs ([SGLang and Miles](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)); these are also the totals in [chapter 27](27-keeping-the-cache-for-days.md).
- The success rate *p* = 453 ÷ 480, treated as the chance of one correct answer.
- The binomial standard error of a proportion, √(*p*(1 − *p*) ÷ *n*), with *n* = 480.
- A normal 95% interval uses 1.96 standard errors; a two-standard-error band uses 2.

Try it before reading on.

| Part | Working | Result |
|---|---|---|
| Correct samples | given | 453 |
| All samples | given | 480 |
| Success rate *p* | 453 ÷ 480 | 0.94375 = 94.375% |
| *p*(1 − *p*) | 0.94375 × 0.05625 | 0.0530859 |
| Standard error | √(0.0530859 ÷ 480) | 0.010516 = 1.052 percentage points |
| 95% margin | 1.96 × 1.0516 | 2.061 points |
| Two-standard-error margin | 2 × 1.0516 | 2.103 points |
| 95% normal interval | 94.375 ± 2.061 | 92.31% to 96.44% |
| **Two-standard-error band** | **94.375 ± 2.103** | **92.27% to 96.48%** |

*Calculated from the 453 of 480 totals with the binomial standard error; the 95% line uses the normal approximation with z = 1.96.*

The exact rate is 453 ÷ 480 = 94.375% (calculated); the standard error is 1.052 points. One standard error rounds to 1.1 points, and the conventional two-standard-error band is about 2.1 points on each side; the 95% normal interval is 92.31% to 96.44% (calculated). Identical totals with replay off and on put the observed difference at zero. That is consistent with no effect, not proof of equality: independent samples would have a difference standard error of √2 × 1.052 = 1.49 points, an interval of about ±2.9 points before clustering (calculated).

The band is a floor, not a full error bar: it assumes 480 independent draws at one rate. The same question recurs in the sample, the task set is finite, and one model at one setting is used; clustering generally makes the true error larger. It also omits run-to-run variation, decoding, prompt and benchmark version. [SGLang and Miles](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) give the raw totals, which is why this can be computed; the V4.1 report's own scores lack the counts.

**A second check.** Compare the report's two knobs on DeepSWE v1.1. Mini-SWE's effort endpoints are 66.0% at 25 and 74.2% at 100; the eight scaffold scores at Max run from 65.5 (OpenCode) to 74.2 (mini-SWE); the four Claude Code versions run from 68.4 (v2.1.105) to 69.8 (v2.1.251) ([§5.3.2](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS2); [Table 4](https://arxiv.org/html/2609.19969v1#S5.T4); [Table 5](https://arxiv.org/html/2609.19969v1#A2.T5)). The effort sweep gains 74.2 − 66.0 = 8.2 points; the scaffold range is 74.2 − 65.5 = 8.7; the version range is 69.8 − 68.4 = 1.4 (calculated). On Terminal-Bench 2.1 the same spans are 90.6 − 82.4 = 8.2, 90.6 − 84.1 = 6.5 and 88.4 − 87.3 = 1.1 points (calculated). Effort buys about as much as scaffold; version buys much less. The endpoints agree where tables overlap: mini-SWE's 74.2 and DeepSeek Harness Minimal's 90.6 at Max are the effort-100 endpoints in Figure 9. The report does not say whether the same samples underlie both; this is a consistency check, not a paired test.

## What isn't public

- **The raw runs and sampling counts behind the vendor scores.** The report gives point estimates and, for the scaffold tables only, N = 8 on DeepSWE and N = 3 on Terminal-Bench. It publishes no raw outputs, per-item scores, seeds, run spread, intervals or sample counts for most Table 3 rows ([§5.3.1 to §5.3.4](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS1); [Appendix B.1](https://arxiv.org/html/2609.19969v1#A2.SS1)). Without a numerator, denominator and repetition count, the reader's-check arithmetic cannot be applied to any vendor score. The 1214 card gives none either; the Artificial Analysis snapshot prints a single index value.
- **The evaluation code, prompts and grading details.** The September repository's [evaluation README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/evaluation/README.md#L24-L45) and [reference patch](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/evaluation/dsh-minimal.patch) show how to run DeepSWE with `dsh-minimal` and `mini-swe-agent` through Pier; the README calls the patch a reference. They give no scripts for Tables 3 to 5, Figures 9 to 12 or the multi-agent experiments, and the 1214 repository has no evaluation folder. The report says scaffolds use their native prompts and tools with no experimental system prompt ([Appendix B.1](https://arxiv.org/html/2609.19969v1#A2.SS1)), but task-level prompts and judge prompts are not published. No calibration or agreement statistic is reported for model- or rubric-scored rows; Bug Hunt Bench publishes a judge calibration check.
- **Whether benchmarks overlap the training data.** The report says tasks and environments are synthesised from internal and partner feedback, recorded failures and public GitHub repositories ([§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)). It publishes no benchmark task lists, cut-off date, contamination analysis or canary. Restricting internet access, stripping Git history and purging caches block some test-time shortcuts; they cannot show the model has never seen the tasks. Bug Hunt Bench notes that repo 1 derives from a public extension, so the fixed code may be known, but the 45 planted defects are withheld and field repo-1 scores (2 to 24 of 45) do not suggest recall. That does not settle contamination elsewhere.
- **The effort level and uncertainty of the 1214 model card.** The card says its coding-agent benchmarks use Claude Code; no row, caption or note gives an effort level, run count, seed, sample size or interval ([1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L45-L55)). Its timing claim is illustrated by a Pareto figure without printed coordinates ([lines 57 to 63](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L57-L63)). The repository has no evaluation folder, so 61.1, 46.5, 13.1, 83.3 and 65.7 cannot be checked against a stated protocol. They are not the September report's scores and cannot be added to its tables.
- **A controlled single-agent versus multi-agent comparison.** §5.3.5 calls its results preliminary and compares the strongest observed multi-agent configurations with the strongest available single-agent baselines, not a pre-specified pair at equal tokens, wall time or agent count. It gives the ProgramBench filters and rollouts but not the FrontierSWE v2 subset size, agent count, Mean@5 sample counts or intervals. The benchmarks use different metrics, Almost@1 and Mean@5, and the multi-agent mode was itself trained with collaboration and latency terms in its reward ([§5.3.5](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS5)). Whether a fixed multi-agent configuration beats a fixed single-agent one at equal total budget remains untested.

## Next

September's scores describe September's weights. December's card replaces the report's rows with five new ones, in another harness, and leaves the training method unstated. What exactly changed in the files and in the prompt path between releases? [Chapter 30](30-what-changed-in-1214.md) answers with hashes, changed lines and test cases. It is the other half of the measurement story: before asking whether a change improved a score, establish what changed.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §5.1.1, §5.3.1 to §5.3.5, §6, Tables 2 to 5, Figures 9 to 12, Appendix B.1 to B.3 | Evaluation setup, effort results, scaffold and version tables, multi-agent results, admitted limits, sampling facts | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.3.1, §5.3.2, §5.4 | Earlier evaluation setup, three reasoning modes, internal real-world metrics | `deepseek2026v4` |
| [DeepSeek-V4.1-Flash-1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), model card | December vendor benchmark rows, Claude Code footnote, timing claim | `deepseek2026v41flash1214` |
| [DeepSeek-V4.1-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), `evaluation/README.md`, `evaluation/dsh-minimal.patch` | Scope of the released DeepSWE reproduction and its reference patch | `deepseek2026v41flashrepo` |
| [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash), model and DeepSeek comparison pages, read 20 December 2026 | Independent Intelligence Index v5.1, effort, time, cost and token figures | `artificialanalysis2026v41flash1214` |
| [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench), README and `results/runs.csv` at commit `24a4f04`, snapshot 20 December 2026 | Outside 105-bug scores, run counts, bills, wall time, method, caveats; DeepSeek Harness/API rows | `huryn2026bughunt` |
| [SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) | AIME 2026 totals, 453 of 480 with replay off and on | `lmsys2026v41` |
| [DeepSeek-V4.1-Flash on vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) | Outside example of reporting a difference as standard errors | `vllm2026v41` |
| [DeepSeek-V4.1-Flash-1017 (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), README | October benchmark table and its Claude Code Terminal-Bench 4.0 footnote | `deepseek2026v41flash1017` |
