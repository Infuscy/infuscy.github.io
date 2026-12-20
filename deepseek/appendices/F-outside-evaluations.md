# Appendix F. Outside evaluations on 20 December

*Part VII reference table. First draft, 20 December 2026.*

The first review described two outside evaluations of DeepSeek-V4.1-Flash-1214: Artificial Analysis and Bug Hunt Bench. A fresh check on 20 December 2026 found four more independent publishers with 1214 results. This appendix records the six directly verified sets. It is a snapshot, not a ranking: the evaluators use different tasks, harnesses and dates, and none reproduces DeepSeek's benchmark rows.

## The six directly verified sets

| Publisher | 1214 result | Does it show 1017? | Method and main caveat |
|---|---|---|---|
| [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash) | Intelligence Index v5.1 **38 at max**, 36 at high; 16.4 minutes and $0.97 per task at max | Yes: 1017 max **31**, 11.7 minutes, $0.69 | Nine-evaluation composite on its own harness. No interval printed in the snapshot. |
| [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench/tree/24a4f04a6e08d4220d90500e23fb2738ad7870dd) | **49.0 of 105** planted bugs at max, mean of 3 runs; 47.3 high, 46.3 low | Yes: 1017 max **42.7**, mean of 7 runs; high 39.2, low 34.8 | Private, single-maintainer set of two TypeScript repositories; blind judge. Models ran through DeepSeek Harness and API; the harness versions differ. |
| [LiveBench 2.0](https://livebench.ai/) | Overall **70.2** in the 16 December release; suite scores 45.8 agentic, 77.3 design, 67.3 coding, 70.8 browser, 79.4 data, 82.4 research, 91.1 reasoning | Yes: 1017 overall **67.6** in the same table | Own long-horizon suites and grading; each suite score is from a single run. Sponsored by Abacus.AI. The weighted mean from the displayed scores is 70.24. |
| [Vals AI](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214) | Vals Index **61.46% ± 1.30** across 10 benchmarks; $0.872 per test | No 1017 result on the 1214 page | Its own finance, legal, coding and tax benchmark suite; the page was modified on 19 December. |
| [ARC Prize](https://arcprize.org/results/deepseek-v4-1-flash-1214) | At max: **95.5%** on ARC-AGI-1 ($0.04/task), **80.8%** on ARC-AGI-2 ($0.11/task); 16.1% on ARC-AGI-3 with the DeepSeek provider adapter, 1.2% with the standard harness | Its chart data include 1017, but no 1017 headline is given here | Semi-private sets; five harness configurations. The adapter difference on ARC-AGI-3 is larger than most quoted gaps and shows how much harness choice matters. |
| [MathArena](https://matharena.ai/models/deepseek_deepseek_v41_flash_1214_claude_cloudflare) | **50.70% ± 7.89** on ArXivMath | No 1017 result on the 1214 page | Recent competition mathematics with a reported 95% interval; added on 15 December. |

## What the additional results do and do not show

The same direction appears in the sets that place both weights together: Artificial Analysis 38 to 31, LiveBench 70.2 to 67.6 and Bug Hunt Bench 49.0 to 42.7. The other three describe 1214 alone. ARC Prize's high numbers are on its own semi-private reasoning puzzles, Vals AI's percentage is on its finance- and law-heavy index, and MathArena's interval is wide on a deliberately hard mathematics suite. None can be substituted for a DeepSeek table row, and their percentages cannot be ranked against one another as though they measured one quantity.

Three cautions apply to all six. First, an outside organisation can still use the vendor's API, and Bug Hunt Bench explicitly runs in DeepSeek Harness; independence of the task and grading is not independence of the harness. Second, a published score may have no interval, one run or a selected configuration. LiveBench reports one run per suite, Vals AI gives an interval, and ARC Prize reports the adapter and standard-harness outcomes separately. Third, these pages are date-bound. Scores can be revised as tasks, harnesses or leaderboard rules change.

## Provenance

Artificial Analysis and Bug Hunt Bench were copied as on 20 December 2026 at the snapshots named in [chapter 29](../chapters/29-measuring-the-model.md). The four additional sets were fetched on the same day: LiveBench's release selector and its data files identify release `20261216` (16 December 2026); Vals AI's page gives `dateModified` 19 December 2026; ARC Prize's model page is dated 14 December 2026; and MathArena's home page announces the addition on 15 December 2026. The surrounding evidence and review method are recorded in the project's second-review notes.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Pages were read on 20 December 2026.

| Source | Used for | Key |
|---|---|---|
| [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash) | Intelligence Index v5.1, time, cost, nine-evaluation composition | `artificialanalysis2026v41flash1214` |
| [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench/tree/24a4f04a6e08d4220d90500e23fb2738ad7870dd) | Planted-bug score, run counts, harness and limits | `huryn2026bughunt` |
| [LiveBench 2.0](https://livebench.ai/) | Release 20261216 overall and seven suite scores, 1214 and 1017 | `livebench2026v41flash1214` |
| [Vals AI](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214) | Vals Index and interval, benchmark scope | `valsai2026v41flash1214` |
| [ARC Prize](https://arcprize.org/results/deepseek-v4-1-flash-1214) | ARC-AGI-1, -2 and -3 scores and harness configurations | `arcprize2026v41flash1214` |
| [MathArena](https://matharena.ai/models/deepseek_deepseek_v41_flash_1214_claude_cloudflare) | ArXivMath score and interval, addition date | `matharena2026v41flash1214` |
