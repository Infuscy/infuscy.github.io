# 30. What changed in 1214

*Part VII, The 1214 release. First draft, 22 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

DeepSeek-V4.1-Flash-1214, the model this book builds towards, came out on 14 December 2026. Its card says what it does better than the versions before it, but not how it was made. This chapter compares the three versions, first file by file and then weight by weight, to find out what changed.

**New to this?** Read [chapter 22](22-what-the-model-reads-and-writes.md) for how a conversation is written as a prompt, and [chapter 29](29-measuring-the-model.md) for what a score can show.

**Already know how releases work?** Skip to [How far the weights moved](#how-far-the-weights-moved), then go to [the blueprint page](#the-blueprint-page).

## The problem

A new version arrives with a card full of higher scores. For a builder, three questions stay open:

- **Is it still the same design?** If a setting or a matrix changed, the counts in chapters 7 to 16 no longer hold.
- **What has to change around it?** A program that ran the old version may need new code for the new one.
- **Is it better for the work at hand?** Scores also move with luck, and with the program around the model ([chapter 29](29-measuring-the-model.md)).

The card answers none of them fully. The files do better. Every version's files are public, down to the last weight.

## How it works

The first three subsections compare what can be read. The fourth measures the weights, and the last looks at results.

### Three versions in three months

September's V4.1-Flash brought the new design, the report and the first weights. The next version, 1017, followed on 17 October, and 1214 on 14 December. The numbers are dates, with the month first.

All three have been served under one name, `deepseek-flash`, with the same calls and at the same price ([changelog](https://api-docs.deepseek.com/updates/)). So a program that uses this name has had three different models behind it, though its own code never changed.

The files don't move like that. Each version has its own page on Hugging Face, and each state of a page has its own number, called a commit. A builder should **pin** the version: write down the commit, and load exactly those files. The comparisons here use pinned versions of [September's](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6), [October's](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) and [December's](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) files. Figure 30.1 sums up what changed between them.

![Figure 30.1. A line of time from September to December 2026 with three dots: V4.1-Flash on 10 September, 1017 on 17 October, which is 37 days later, and 1214 on 14 December, 58 days after that. Below each dot is a column. September brought the new design, the technical report, the guide to the tests, the first weights and the name deepseek-flash. The other two columns compare a version with the one before. In October, the weights are new, with reinforcement learning, and the chat template changed, so that medium effort is now 75. The design, settings, model code, tokeniser, prompt code, name and price stayed the same. In December, the weights are new with no method given, the prompt code changed and remembers the real marks, and the template changed and checks one more place for typed picture marks. Everything else stayed the same.](figures/30-1-release-timeline.svg)

*Figure 30.1. Three versions on one line of time, and what each one changed.*

### Compare the files first

Two versions can be compared without downloading them. For each file, Hugging Face lists a **fingerprint**, a long number worked out from the file's content. If two fingerprints are equal, so are the files.

September's version has 90 files, October's 84 and December's 85. In each, 48 files hold the weights, and 16 hold code and settings. Eleven of these 16 are the same in all three versions (calculated). They hold the model's settings, the code that runs it, and the tokeniser.

So 1214 has the design that chapters 7 to 16 describe. The weight files confirm it. Each one starts with a list of its tensors. All 96,085 tensors have the same name, shape and number format in the three versions (calculated from these lists).

The other five files all deal with writing prompts. They're the subject of the next part.

A new fingerprint doesn't always mean a new model. One example picture got one only because it's now stored in another way. Byte for byte, the picture is the same. And 256 tensors of the vision encoder moved from the first weight file into 32 others.

What's missing counts too. The technical report and the guide to DeepSeek's tests come only with September's version.

### Prompts built more safely

A user can type `<｜Assistant｜>`, the mark that starts the model's turn. In September's and October's example programs, the typed text became the real mark ([chapter 22](22-what-the-model-reads-and-writes.md#text-that-looks-like-a-special-token)). So a user could write a false turn of the model into the conversation.

In December's version, the program remembers which marks it wrote itself. The prompt carries a list of their positions ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L56-L78)). A new function, `tokenize_prompt`, gives only these places their special numbers. It cuts all other text into ordinary tokens ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L156-L187)).

This list is easily lost. It's attached to the prompt in the program's memory, and isn't part of the text. When a prompt is saved, or sent to another program as text, the list stays behind. `tokenize_prompt` then stops with an error ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L163-L164)). But the function that prepares pictures doesn't. It treats plain text in the old, unsafe way, without a warning ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L153-L157)). So the rule for a builder is to send token numbers from program to program, not text.

October's one change to the code is easy to miss. The chat template describes the prompt format to other programs. In September's template, the effort word `medium` meant 62 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/chat_template.jinja#L19)). Since October it has meant 75 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/chat_template.jinja#L27)). The same request now makes the model think harder.

### How far the weights moved

All 48 weight files are new. How new are they? Each version takes 510 GB, so downloading all three would mean 1.5 TB. But the list at the start of each file also says where each tensor lies. So a program can fetch single slices. This chapter compares the same 329 slices of each version, 19 MB for each.

The measure is the **relative change**: the size of the difference, divided by the size of the weights. It's 0% if nothing changed. Two unrelated matrices of the same size would give about 141%.

Figure 30.2 shows it for nine parts of the model. The grey marks give a scale. They show how far V4-Flash moved in its whole post-training, from its public [base model](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) to its [final version](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash). V4.1's base model isn't public.

![Figure 30.2. On the left, a dot plot of the relative change of nine parts of the model, on a scale from 0 to 14%. A blue dot marks the step from September to October, an orange dot the step from October to December, and a grey bar V4's whole post-training. The orange dot is always furthest to the right. Shared experts: 8.5 and 12.8, V4 7.7. Attention: 6.5 and 10.5, V4 5.4. Vision encoder: 4.4 and 6.6, not measured in V4. Word table: 1.8 and 2.4, V4 1.4. Engram tables: 1.3 and 1.7, not measured in V4. On the right, the word table's path is a triangle drawn to scale. September to October measures 1.76%, October to December 2.36%, and September to December 2.94%. The right angle lies at October, where the second step began.](figures/30-2-how-far.svg)

*Figure 30.2. How far each part moved, and the path of the word table drawn to scale. Calculated from slices of the released files.*

Two things stand out:

- **Every part that learns moved,** from the word table to the vision encoder. Even the Engram tables did, with their 768 million rows. All 3,072 rows sampled are different.
- **December's step was the longest.** It was 1.2 to 1.7 times as long as October's, and about 1.5 to 2.5 times as long as V4's whole post-training. Attention, for example, moved by 5.4% in V4, by 6.5% in October and by 10.5% in December.

Three parts moved too far for this scale. The drafter's first layer changed by 70%, and then by 24%. It has to learn to follow each new version of the main network ([chapter 28](28-dspark-drafting-ahead.md#training-the-drafter)). The other two made their longer step in December. The indexer of layer 20, which picks the earlier tokens to read ([chapter 8](08-fewer-entries.md)), changed by 25%, and then by 39%. The projections that turn Engram's rows into keys and values ([chapter 14](14-engram.md#from-rows-to-the-copies)) changed by 24%, and then by 32%. DeepSeek doesn't say why.

One part didn't move at all. The balancing biases spread the tokens evenly over the experts ([chapter 12](12-experts.md#spreading-the-load)). All 80 lists of them are the same in October and December, bit for bit. V4's post-training left its biases alone too, apart from one almost equal shift in each layer. An equal shift changes no choice. So the balancing works in pre-training only. DeepSeek's reports don't say so, but a builder has to know.

**Did December's training start from October's weights, or from September's again?** The distances can tell. Two unrelated changes to millions of numbers are almost exactly at right angles to each other. So the three versions form a triangle, and its right angle lies where the second step began. For the word table, October's step was 1.76%, and the two possible paths give:

```text
from October on:          √(1.76² + 2.36²) = 2.94%      expected from September to December
from September again:     √(1.76² + 2.94²) = 3.43%      expected from October to December
```

September and December are 2.94% apart, just as the first line expects. October and December are only 2.36% apart, not 3.43%. So December's training went on from October's weights, or from weights very close to them.

All this shows how far the model moved, not what moved it. A long training with small steps can cover the same distance as a short one with large steps.

### What got better

On the five tests in its model card, 1214 beats 1017 by wide margins. Terminal-Bench 4.1, for example, rises from 39.2 to 61.1 ([card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md?plain=1#L45-L55)). DeepSeek adds that the model "still trails leading proprietary models" ([card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md?plain=1#L41)).

The [announcement](https://api-docs.deepseek.com/news/news261214/) names one more aim. 1214 should help with its own training, by writing kernels and designing training software. DeepSeek built two tests of its own to measure this. Nobody outside can repeat them.

It's also faster, the card says. 1214 writes about as much as 1017, but asks for several tools at once. So it waits less often for their results. Figure 30.3 redraws DeepSeek's chart of the effect.

![Figure 30.3. Two line charts of the score against the minutes one task takes. Each version has a line with three points, for low, high and maximum effort. On DeepSWE v1.1, 1017 scores 74% in 28, 76% in 34 and 80.5% in 48 minutes, and 1214 scores 80.5% in 14, 83% in 19 and 83% in 21 minutes. On Terminal-Bench 4.1, 1017 scores 33% in 67, 33% in 82, 39% in 88 minutes, and 1214 scores 48% in 39, 51% in 50, 61% in 58 minutes. In both charts, the orange line of 1214 lies above the blue line of 1017 and to its left, so it scores more in less time. The values are read from the chart in the model card.](figures/30-3-score-and-time.svg)

*Figure 30.3. Score against time for one task, at three levels of effort. Values read from the chart in the model card.*

On DeepSWE, 1214 at low effort scores as much as 1017 did at maximum effort. It takes 14 minutes for a task instead of 48.

Do these gains hold elsewhere? Vals AI, an outside tester, has run seven of its tests with both versions ([1017](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1017), [1214](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214)):

| Test | What it asks for | 1017 | 1214 | Time for one task |
|---|---|---|---|---|
| Terminal-Bench 4.1 | Hard tasks on a command line | 30.3 ± 3.2 | 45.0 ± 5.2 | From 41 to 37 minutes |
| Finance Agent | The work of a financial analyst | 62.9 ± 2.0 | 65.2 ± 2.0 | From 15 to 8 minutes |
| HLAB-Vals | Legal work with documents | 14.2 ± 2.8 | 15.8 ± 3.1 | From 22 to 18 minutes |
| EMB | Financial models in Excel | 69.2 ± 2.4 | 69.3 ± 2.4 | From 33 to 12 minutes |
| Vibe Code Bench | Web applications from scratch | 74.6 ± 3.6 | 72.9 ± 4.1 | From 16 to 12 minutes |
| Tax Agent Bench | Questions on US company tax | 44.4 ± 3.6 | 41.8 ± 3.6 | From 21 to 11 minutes |
| Legal Research Bench | Research in US law | 51.0 ± 3.5 | 44.2 ± 3.5 | From 35 to 15 minutes |

*The ± is one standard error. Some names are shortened.*

The gain in speed holds up. 1214 is faster on all seven, by 10% to 64%. Part of that may be the service, which can be faster on one day than on another. The gain in quality is narrower. Only on Terminal-Bench is the gap larger than luck can explain. Of the other six scores, three went up and three went down, all within the reach of luck.

How much the model writes depends on the work. Artificial Analysis counted 235,000 output tokens for each task with 1214, against 156,000 with 1017 ([1214](https://artificialanalysis.ai/models/deepseek-v4-1-flash), [1017](https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017)). At Vals AI, six of the seven tests became cheaper, at the same price per token. So the cost has to be measured on the tasks that matter.

In short, 1214 is September's design with better weights for long work with tools, and with safer prompts.

## The blueprint page

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

No setting changed, so this page lists files and parts instead.

### Changed since September

| Part | October's version | December's version | Status |
|---|---|---|---|
| The 48 weight files | New | New | In the code |
| Names, shapes and formats of the tensors | The same | The same | Calculated |
| Both `config.json` files | The same | The same | In the code |
| `model.py`, `kernel.py`, `engram.py`, `vision.py`, `convert.py` | The same | The same | In the code |
| `tokenizer.json`, `tokenizer_config.json` | The same | The same | In the code |
| `run.sh`, `requirements.txt` | The same | The same | In the code |
| `encoding.py` and its test program | The same | `tokenize_prompt`, and the positions of real marks | In the code |
| `generate.py` | The same | Uses `tokenize_prompt`, and keeps the end mark of each reply | In the code |
| `image_processor.py` | The same | Uses `tokenize_prompt`, except for plain text | In the code |
| `chat_template.jinja` | `medium` effort is 75, and stricter checks of its input | Tool results can hold blocks, and text inside them is now checked for typed picture marks too | In the code |

The old `generate.py` cut the end mark off every reply. Its own reader of replies stops with an error if that mark is missing ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L1106-L1107)).

### Values DeepSeek reports

| What | Value | Where |
|---|---|---|
| Terminal-Bench 4.1 | 61.1, after 39.2 | Card, Introduction |
| Terminal-Bench Science 0.1 | 46.5, after 11.3 | Card, Introduction |
| SWE-sweep | 13.1, after 4.9 | Card, Introduction |
| OSWorld V2.1, 82 tasks without internet | 83.3, after 74.9 | Card, Introduction |
| THU-ResearchMath, 65 problems | 65.7, after 42.7 | Card, Introduction |
| Scaffold for its coding tests | Claude Code | Card, Introduction |
| `temperature` and `top_p` | 1.0 and 1.0 | Card, Minimal Inference |
| Context and output | 1M tokens, of which at least 256K for output | Card, Minimal Inference |

*Card* stands for [1214's model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md?plain=1), followed by the heading to look under. The second score is always 1017's.

### How far each part moved

| Part | V4's post-training | September to October | October to December |
|---|---|---|---|
| Indexer of layer 20 | Not measured | 25% | 39% |
| Engram's projections | Not in V4 | 24% | 32% |
| Drafter, first layer | Not measured | 70% | 24% |
| Shared experts | 7.7% | 8.5% | 12.8% |
| Experts | 7.3% | 7.7% | 10.9% |
| Attention | 5.4% | 6.5% | 10.5% |
| Mixing of the four copies | 4.1% | 5.3% | 8.9% |
| Gate | 3.5% | 4.4% | 7.3% |
| Vision encoder | Not in V4 | 4.4% | 6.6% |
| Word table | 1.4% | 1.8% | 2.4% |
| Output head | 0.9% | 1.4% | 2.2% |
| Engram tables | Not in V4 | 1.3% | 1.7% |
| Balancing biases | One almost equal shift per layer | Rounding only | 0% |

*Calculated from slices. Weights stored in 8 or 4 bits are rounded, which makes small changes look larger. For attention, the experts and Engram's tables, the table corrects for this with a simulation. That leaves an uncertainty of up to half a point. The first three rows are as measured, because rounding adds only about one point to them.*

### Order of steps

1. **Pin** both versions by their commits.
2. **Compare the fingerprints** of all files.
3. **Read** every file that changed, line by line.
4. **Compare the tensors** by name, shape and format, from the start of each weight file.
5. **Sample the weights,** and work out the relative change of each part.
6. **Run your own tasks** on both versions, with the same scaffold, effort and time limit.
7. **Switch together:** the new weights, and the code that writes their prompts.

### Formulas

```text
relative change     = √(Σ(b − a)² / Σa²)            a and b: the same weights in two versions
luck of a gap       = 2 × √(s₁² + s₂²)              s₁, s₂: the standard errors of both scores
from October on     = √(step₁² + step₂²)            expected distance from September to December
from September      = √(step₁² + total²)            expected distance from October to December
```

## The reader's check

You need:

- **The vision encoder's distances,** all measured against the size of September's weights: 4.37% from September to October, 6.44% from October to December, and 8.54% from September to December.
- **The rule of the right angle** from [How far the weights moved](#how-far-the-weights-moved).

Did the vision encoder's training go on from October's version too?

Try it before reading on.

If it went on from October, September and December should be √(4.37² + 6.44²) = 7.78% apart. The measured distance is 8.54%, a tenth more. If it had started from September again, October and December should be √(4.37² + 8.54²) = 9.59% apart. The measured distance is 6.44%, a third less. So it went on from October.

The first path doesn't fit exactly, because the two steps aren't quite unrelated. They lean the same way, with an angle of 77° between them instead of 90°.

**A second check.** On Legal Research Bench, 1017 scores 51.0 ± 3.5 and 1214 scores 44.2 ± 3.5. Has the model become worse at research in law? The gap is 6.7 points before rounding. Its own standard error is √(3.48² + 3.45²) = 4.9 points, so two standard errors are 9.8. The gap is smaller, so this test can't tell. It would need about twice as many runs.

## What isn't public

- **How 1214 was trained.** The method, the tasks, the length and the learning rate are all missing. The weights show only that the training went on from October's version, and how far it went.
- **What self-feedback means.** October's announcement says that 1017 learned to build whole projects by reinforcement learning with *self-feedback* ([announcement](https://api-docs.deepseek.com/news/news261017/)). No paper explains it.
- **How the experts' load changed.** With the biases frozen, the training itself may have shifted tokens between experts. DeepSeek gives no numbers.
- **The conditions of the tests.** The card gives no effort, number of runs or error range for its table. None of the eleven tests in [October's table](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/README.md?plain=1#L49-L61) is in December's.
- **What runs behind the name.** Whether the API builds its prompts with this code isn't stated, nor whether typed marks were already harmless there before December.

## Next

[Chapter 31](31-the-build-plan.md) gathers the blueprint pages of the whole book into one plan. It puts the work in order, and shows how to build a smaller version first.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | December's files, weights and model card | `deepseek2026v41flash1214` |
| [DeepSeek-V4.1-Flash-1017 (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | October's files, weights and table of tests | `deepseek2026v41flash1017` |
| [DeepSeek-V4.1-Flash (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | September's files and weights | `deepseek2026v41flashrepo` |
| [DeepSeek-V4-Flash-Base (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) | V4-Flash before post-training, for the grey marks | `deepseek2026v4flashbase` |
| [DeepSeek-V4-Flash (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | V4-Flash after post-training | `deepseek2026v4flash` |
| [Change Log](https://api-docs.deepseek.com/updates/) | The dates, the one name and the price | `deepseek2026changelog` |
| [DeepSeek-V4.1-Flash-1214: More Autonomy, Less Effort](https://api-docs.deepseek.com/news/news261214/) | The two tests about the model's own training | `deepseek2026news1214` |
| [DeepSeek-V4.1-Flash-1017: Wish-Driven Programming Made Real](https://api-docs.deepseek.com/news/news261017/) | Reinforcement learning with self-feedback | `deepseek2026news1017` |
| [DeepSeek V4.1 Flash 1214 Benchmarks and Cost](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214) | Scores and times of both versions on seven tests | `valsai2026v41flash1214` |
| [DeepSeek V4.1 Flash 1214: Intelligence, Performance and Price Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash) | Output tokens for each task | `artificialanalysis2026v41flash1214` |
