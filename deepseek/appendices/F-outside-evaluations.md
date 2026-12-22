# Appendix F. Outside evaluations

*Appendix. First draft, 22 December 2026. [The outline](../outline.md) lists all chapters and appendices.*

Six testers outside DeepSeek have measured both 1214 and the version before it, 1017. This appendix lists their results and the conditions behind them. [Chapter 29](../chapters/29-measuring-the-model.md#how-much-of-it-is-luck) explains how to read such numbers. The pages were read on 21 and 22 December 2026, and may have changed since.

## The testers

| Tester | What it tests | Attempts at each task | Program around the model | What ± stands for |
|---|---|---|---|---|
| Artificial Analysis ([1017](https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017), [1214](https://artificialanalysis.ai/models/deepseek-v4-1-flash), [method](https://artificialanalysis.ai/methodology/intelligence-benchmarking)) | Office work, code, science and facts | 1 to 5 | mini-swe-agent for Terminal-Bench 4.1, its own for others | Given for one test only |
| Vals AI ([1017](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1017), [1214](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214), [method](https://www.vals.ai/benchmarks/terminal-bench-4-1)) | Finance, law and programming | 3 on Terminal-Bench 4.1 | mini-swe-agent for Terminal-Bench 4.1 | One standard error |
| [LiveBench 2.0](https://livebench.ai/) | Seven kinds of tasks | 1 | Not given | Not given |
| ARC Prize ([1017](https://arcprize.org/results/deepseek-v4-1-flash-1017), [1214](https://arcprize.org/results/deepseek-v4-1-flash-1214)) | Puzzles and small games with coloured squares | Not given | A standard one, or DeepSeek's adapter | Not given |
| MathArena ([1017](https://matharena.ai/models/deepseek_deepseek_v41_flash_1017_dsh), [1214](https://matharena.ai/models/deepseek_deepseek_v41_flash_1214_claude_cloudflare)) | Maths from new research papers | 1 or 2 (calculated) | DeepSeek Harness for 1017, Claude Code for 1214 | About two standard errors (calculated) |
| [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench) | 105 bugs, planted in two programs | 3 to 7 | DeepSeek Harness, for 1017 on a Windows laptop, for 1214 in a newer build on Linux ([notes](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/results/run-notes.md)) | Not given, but every run is listed |

## Every test that both versions took

All of these ran at maximum effort. A higher number is always better.

| Tester | Test | 1017 | 1214 | Ahead |
|---|---|---|---|---|
| Artificial Analysis | AA-Briefcase v1.1: office projects, as a rating | 1,570 | 1,634 | 1214 |
| | AutomationBench-AA v1.5: steps across office programs | 73.5% | 75.8% | 1214 |
| | GDP.pdf v1.1: long professional documents | 34.6% | 38.8% | 1214 |
| | MLCR-AA: long medical records | 26.7% | 32.2% | 1214 |
| | FrontierCode-AA 2.0: changes to open-source projects | 28.2% | 28.4% | 1214 |
| | Terminal-Bench 4.1: hard tasks on a command line | 32.3% | 53.0% | 1214 |
| | Terminal-Bench-Science 0.1: the same, in science | 12.9% | 30.5% | 1214 |
| | FrontierPhysics: research tasks in physics | 1.1% | 3.1% | 1214 |
| | CritPt v2, the hard part: problems in physics | 25.0% | 42.0% | 1214 |
| | HLE-Diamond: questions for experts | 25.3% | 33.1% | 1214 |
| | AA-Omniscience v1.1: facts, share of right answers | 39.6% | 38.8% | 1017 |
| Vals AI | Terminal-Bench 4.1 | 30.3% ± 3.2 | 45.0% ± 5.2 | 1214 |
| | Finance Agent v2.1: the work of an analyst | 62.9% ± 2.0 | 65.2% ± 2.0 | 1214 |
| | HLAB-Vals 1.1: legal work with documents | 14.2% ± 2.8 | 15.8% ± 3.1 | 1214 |
| | EMB v1.1: financial models in Excel | 69.2% ± 2.4 | 69.3% ± 2.4 | 1214 |
| | Vibe Code Bench v1.1.1: web applications from scratch | 74.6% ± 3.6 | 72.9% ± 4.1 | 1017 |
| | Tax Agent Bench: US company tax | 44.4% ± 3.6 | 41.8% ± 3.6 | 1017 |
| | Legal Research Bench v2: research in US law | 51.0% ± 3.5 | 44.2% ± 3.5 | 1017 |
| LiveBench 2.0 | Long tasks for agents | 38.8 | 45.8 | 1214 |
| | Coding | 64.1 | 67.3 | 1214 |
| | Working in a browser | 67.2 | 70.8 | 1214 |
| | Research | 78.6 | 82.4 | 1214 |
| | Reasoning | 89.1 | 91.1 | 1214 |
| | Data analysis | 79.5 | 79.4 | 1017 |
| | Design | 80.2 | 77.3 | 1017 |
| ARC Prize | ARC-AGI-1: puzzles | 93.5% | 95.5% | 1214 |
| | ARC-AGI-2: harder puzzles | 78.1% | 80.8% | 1214 |
| | ARC-AGI-3: games, in the standard program | 0.2% | 1.2% | 1214 |
| MathArena | ArXivMath: results from new papers | 35.3% ± 6.2 | 50.7% ± 7.9 | 1214 |
| | BrokenArXiv: noticing that a statement is false ([idea](https://matharena.ai/brokenarxiv/)) | 47.3% ± 6.1 | 45.6% ± 7.5 | 1017 |
| Bug Hunt Bench | Bugs found, of 105 | 42.7 | 49.0 | 1214 |

Artificial Analysis also rates the model's personality. Those ratings have no better or worse, so they're left out. On ARC-AGI-3, DeepSeek's own adapter brings far more than the standard program: 5.8% for 1017 and 16.1% for 1214.

Some testers sum up their tests in one number. Artificial Analysis's index went from 31 to 38, Vals AI's from 59.7% to 61.5%, and LiveBench's from 67.6 to 70.2.

## What the list shows

1214 is ahead in 24 of the 31 tests, and 1017 in 7. If the two were equally good, each test would be like a toss of a coin. A result as uneven as this, in either direction, would then come up about once in 300 times (calculated). The real chance is somewhat larger, because some of the tests resemble each other, and Terminal-Bench 4.1 is there twice.

A single gap says less. Six of them are larger than two standard errors, as far as these are given or can be worked out:

| Test | Gap in points | Two standard errors |
|---|---|---|
| Terminal-Bench 4.1, Artificial Analysis | 20.7 | 9.7 |
| Terminal-Bench-Science 0.1 | 17.6 | 7.9 |
| CritPt v2, the hard part | 17.0 | 9.3 |
| ArXivMath | 15.4 | 10.0 |
| Terminal-Bench 4.1, Vals AI | 14.7 | 12.1 |
| HLE-Diamond | 7.8 | 4.0 |

*Calculated from the scores, the number of attempts and the ± above.*

All six are gains, in work on a command line, in science and in maths. For ArXivMath, the program around the model changed as well. Five of the seven losses can be tested in the same way, and none of them passes. So the evidence is good that 1214 is better at some things, and thin that it's worse at any.

## The same test at different testers

DeepSeek's [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md?plain=1#L45-L55) reports two of these tests too:

| Tester | Program around the model | Terminal-Bench 4.1: 1017 | 1214 | Terminal-Bench-Science 0.1: 1017 | 1214 |
|---|---|---|---|---|---|
| DeepSeek | Claude Code | 39.2 | 61.1 | 11.3 | 46.5 |
| Artificial Analysis | mini-swe-agent | 32.3 | 53.0 | 12.9 | 30.5 |
| Vals AI | mini-swe-agent | 30.3 | 45.0 | | |

Everyone sees a large step. The level is another matter. Artificial Analysis and Vals AI use the same small program, and the 8 points between them for 1214 are within luck. DeepSeek's own numbers for 1214 are the highest in both tests. It used a program with more tools, but doesn't state how many runs it made, so the reason stays open.

## Effort, time and cost

Two of the testers also tried lower efforts:

| Test | Version | Low | High | Max |
|---|---|---|---|---|
| ARC-AGI-2 | 1017 | 73.6% | 68.6% | 78.1% |
| | 1214 | 73.2% | 78.9% | 80.8% |
| Bug Hunt Bench | 1017 | 34.8 | 39.2 | 42.7 |
| | 1214 | 46.3 | 47.3 | 49.0 |

In Bug Hunt Bench, 1214 finds more at low effort than 1017 did at maximum. [Chapter 30](../chapters/30-what-changed-in-1214.md#what-got-better) finds the same in DeepSeek's own test of code.

Three testers give the time and the cost, here at maximum effort:

| Tester | Measured for | Minutes: 1017 | 1214 | Cost: 1017 | 1214 |
|---|---|---|---|---|---|
| Artificial Analysis | One task of the index | 11.8 | 16.4 | $0.69 | $0.97 |
| Vals AI | One task, average of the seven tests (calculated) | 26.2 | 16.3 | $0.52 | $0.44 |
| Bug Hunt Bench | One run | 62.1 | 48.7 | $1.84 | $3.25 |

Two of these times need care. Artificial Analysis doesn't time its tests. It divides the length of the answers by the speed of the service, which it measures anew every six hours. The table has its values of 21 December 2026. Bug Hunt Bench ran 1017 on a laptop that some of the runs had to share, and 1214 on cloud machines of its own ([notes](https://github.com/phuryn/bug-hunt-bench/blob/24a4f04a6e08d4220d90500e23fb2738ad7870dd/results/run-notes.md)).

So 1214 isn't simply faster or cheaper. It depends on the work. ARC Prize gives costs as well, but it counted 1214 at a lower price per token than 1017, so the two can't be compared directly.

## What these tests can't tell

- **They test services, not files.** Artificial Analysis, Vals AI and Bug Hunt Bench used DeepSeek's own service. MathArena had other companies run the weights, Together for 1017 and Cloudflare for 1214.
- **They don't say why.** The testers see only the answers. How 1214 was trained isn't public ([appendix E](E-what-is-not-public.md#the-release-of-december)).
- **Some judges are models.** In FrontierPhysics and Bug Hunt Bench, among others, another model grades the work.
- **Tests change.** When Terminal-Bench 4.1 replaced version 4.0, Artificial Analysis and Vals AI didn't run the older models again. They graded the saved work with the new checks.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib).

| Source | Used for | Key |
|---|---|---|
| [DeepSeek V4.1 Flash 1214: Intelligence, Performance and Price Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash) | Eleven tests, the index, time and cost | `artificialanalysis2026v41flash1214` |
| [DeepSeek V4.1 Flash 1214 Benchmarks and Cost](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214) | Seven tests, their errors, time and cost | `valsai2026v41flash1214` |
| [LiveBench 2.0](https://livebench.ai/) | Seven kinds of tasks and their average | `livebench2026v41flash1214` |
| [DeepSeek V4.1 Flash 1214: ARC-AGI Results](https://arcprize.org/results/deepseek-v4-1-flash-1214) | Three tests, by effort and program | `arcprize2026v41flash1214` |
| [MathArena: DeepSeek-V4.1-Flash-1214 Results](https://matharena.ai/models/deepseek_deepseek_v41_flash_1214_claude_cloudflare) | Two tests, their errors and settings | `matharena2026v41flash1214` |
| [Bug Hunt Bench: 105 real bugs in two production repos, graded blind](https://github.com/phuryn/bug-hunt-bench) | Every run on the planted bugs | `huryn2026bughunt` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | DeepSeek's own scores, on the model card | `deepseek2026v41flash1214` |
