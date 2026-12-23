# 1. The model you're going to build

*Start. First draft, 22 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

DeepSeek-V4.1-Flash-1214 reads text and pictures, and writes text. It can hold a million **tokens** at once, which are words and pieces of words. DeepSeek released it on 14 December 2026, and anyone may download it. This book is a blueprint of the model: how it's designed, how it's trained and how it runs, as far as that's known. This chapter introduces it, and the two ideas that shape it: a very small memory, and a very large network that's mostly idle. It ends with a map of the book.

**New to this?** Read from the top. This chapter needs no more than arithmetic. What it says in a sentence, a later chapter explains from the beginning.

**Already know how language models work?** Read [The memory](#the-memory) and [Size and work](#size-and-work), then find your way on [the map](#a-map-of-the-book). The main numbers are on [the blueprint page](#the-blueprint-page).

## The problem

Picture a program that finds faults in other programs. It hands a language model some tools and lets it work alone. The model opens a file, reads it, opens the next, runs the tests, reads what they print, and changes a line. Such a program is called an **agent**. After an hour, the model may have written a few pages and read hundreds. For its next step, it needs all of them.

Reading everything again before every word would take far too long. So the model keeps notes on each token that it reads, and looks at the notes instead. These notes are large. In V1 67B, a DeepSeek model from 2023, they would take 38.9 GB for a session of 100,000 tokens, or about 74,000 words. The B200, the GPU with which this book calculates, has 180 GB of memory, and the model itself takes 134 of them. So there would be room for one such session (calculated).

DeepSeek-V4.1-Flash keeps the same session in 89 MB. How it does that without losing track is the main story of this book.

There's a second problem, and it's the reader's. DeepSeek publishes the model's weights, code to run it, and a report on how it was made. But the report is written for researchers. It leans on an earlier report, on V4, and cites 99 other works. Some things it doesn't say at all. This book puts together what's known, explains it from the beginning, and marks where the knowledge ends.

## How it works

The next sections introduce the model in the order of the book: what it does, its memory, its size, its versions, and the evidence.

### One token after another

A language model predicts how a text goes on, one token at a time. For the model, every token is a number from 0 to 129,279. It takes the tokens so far and gives each possible token a score. One of them is picked, joins the text, and the next round begins ([chapter 3](03-predicting-the-next-token.md)). Everything the model writes is made this way: answers, programs, and the commands with which an agent uses its tools.

It can take in 1,048,576 tokens at once, as many as 29 copies of [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11) (calculated). Pictures count too. They're cut into tiles, and each group of nine tiles becomes one token of a special kind ([chapter 15](15-images.md)).

Between the tokens and the scores lies arithmetic. Every token becomes a list of 5,120 numbers and passes through 40 **layers**, which change it step by step ([chapter 4](04-the-transformer.md)). They do it with a second kind of number, the model's **parameters**, which stay the same for every text. Nobody chose their values. Training found them, by changing all of them a little, again and again, until the predictions got better ([chapter 2](02-networks-that-learn.md)). The files of 1214 hold 763 billion.

### The memory

To predict well, a layer looks back at the tokens before. The notes that it uses are called entries, and the store that holds them is the **KV cache**. It decides how many sessions fit on a machine, and so what each of them costs. DeepSeek describes V4.1 as "designed for more aggressive KV cache compression" ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1)). Figure 1.1 shows how far it has come.

![Figure 1.1. Four squares stand on one line, and their areas show how many bytes one token leaves in the memory of four DeepSeek models. V1 67B of 2023 takes 389,120 bytes, a square nearly as high as the figure. V3.2 of 2025 takes 48,068 bytes, about an eighth of that area, because each entry got smaller. V4-Flash of April 2026 takes 3,514 bytes, a small square, because there are fewer entries. V4.1-Flash of September 2026 takes 890 bytes, an orange square no larger than a letter, because fewer layers store entries and each number has fewer bits. For 100,000 tokens, this makes 38.9 GB, 4.8 GB, 351 MB and 89 MB.](figures/01-1-four-caches.svg)

*Figure 1.1. What one token leaves in the KV cache of four DeepSeek models. The areas are drawn to scale. The bytes are from [V4.1 report, Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1), and the sessions are calculated from them.*

From V1 to V4.1, the cache became 437 times smaller. Four ideas did it, one after another:

- **Smaller entries.** From V2 to V3.2, a layer stores only a short summary of each token, and rebuilds the rest from it ([chapter 7](07-smaller-entries.md)).
- **Fewer entries.** V4 merges neighbouring tokens, up to 128 of them, into one entry ([chapter 8](08-fewer-entries.md)).
- **Fewer layers that store.** In V4.1, only 4 of the 40 layers make long-range entries, and 34 others read them ([chapter 9](09-reading-with-half-the-network.md), [chapter 10](10-fewer-layers-that-store.md)).
- **Fewer bits.** V4 used 8 bits for most numbers in the cache, and V4.1 uses 4 ([chapter 11](11-fewer-bits.md)).

None of these is free. Each loses something, and the chapters show what it is and how the model makes up for it. One thing keeps the losses small. Every layer also stores the last 128 tokens in full, in a window that moves along with the text. That takes another 2.7 MB for a session, however long it gets.

### Size and work

763 billion parameters would be slow if every token used them all. It doesn't. Most of them belong to **experts**, small networks inside each layer that take on different tokens. Every layer has 384. A token goes to 6 of them, and to one more that serves all tokens ([chapter 12](12-experts.md)). Another 197 billion sit in **Engram**, two tables in which the model looks up short runs of tokens. A token needs 48 rows of them ([chapter 14](14-engram.md)).

Reading also takes less work than writing. Most tokens of a prompt pass through the first 20 layers only. Each token of the answer passes through all 40 ([chapter 9](09-reading-with-half-the-network.md)). So about 8 billion parameters are at work on a token that the model reads, and 16 billion on one that it writes ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)). This suits agents, which read far more than they write. Figure 1.2 shows how little that is.

![Figure 1.2. Small squares, one for each billion parameters of 1214, in four groups. The main network has 552 squares in 23 rows of 24. Engram, two lookup tables, has 197. The drafter has 14, and the path for pictures half a square. Only 16 squares at the top of the main network are coloured. Eight are blue: they are at work on each token that the model reads. The next eight are orange: they are at work as well when it writes a token. All other squares are pale. They are idle for this token, or used by other tokens.](figures/01-2-large-and-idle.svg)

*Figure 1.2. The parameters of 1214. One square stands for a billion. Counted in [chapter 16](16-the-whole-model.md), which also finds that 0.3 of the 16 billion at work belong to Engram.*

The figure also settles how large the model is. DeepSeek says 552 billion, and means the main network. Hugging Face, the site that hosts the files, says 763 billion ([record](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/revision/1589ebaad349c28fa53ee02584ff0b48c1728522)). It counts Engram too, and two helpers: a drafter that guesses the next few tokens ([chapter 28](28-dspark-drafting-ahead.md)), and the path that turns pictures into tokens.

### Three versions

1214 is a date. DeepSeek-V4.1-Flash came out in September 2026, and DeepSeek has replaced its weights twice since ([changelog](https://api-docs.deepseek.com/updates/)):

| Version | Released | What was new |
|---|---|---|
| [V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) | 10 September 2026 | The design, the report and the first weights |
| [V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) | 17 October 2026 | Weights that were trained further, with reinforcement learning |
| [V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | 14 December 2026 | Weights that were trained further still, and safer prompts |

The design never changed. The settings and the code of the network are the same in all three, down to the last byte ([chapter 30](30-what-changed-in-1214.md)). So what the report says about September's design holds for 1214 too. What it says about training and scores holds for September only. How 1214 was trained, DeepSeek hasn't said.

### What is known, and how

Two reports carry this book. V4.1's explains what is new, and V4's explains what stayed. The files of 1214 settle much of what both leave open, because the code has to be exact where a report can be brief. Every number in the book comes with its origin:

| Mark | Meaning | Example |
|---|---|---|
| **Reported** | DeepSeek states it | 552 billion parameters in the main network |
| **In the code** | It's in the released files | 40 layers |
| **Calculated** | This book worked it out from the other two | 763,205,315,794 parameters in all |
| **Comparable** | Somebody else's way, where DeepSeek doesn't tell its own | How Olmo 3 keeps test questions out of its training data ([chapter 17](17-data.md)) |
| **Not public** | Nobody outside DeepSeek knows | The method behind 1214 |

Calculated numbers are there to be checked. Every chapter asks you to rebuild one by hand, and many of them end at a number that DeepSeek has published. If you arrive there too, you have understood how that part works.

### A map of the book

Figure 1.3 shows the other 30 chapters.

![Figure 1.3. A table with a row for each of the seven parts of the book, and a box for each chapter. The first, Foundations, has chapters 2 to 6: networks, tokens, the Transformer, the machine, and training on many machines. Then come A smaller memory, chapters 7 to 11, The rest of the network, 12 to 16, Pre-training, 17 to 21, Post-training, 22 to 25, Serving, 26 to 28, and The release, 29 to 31. Chapters 2 to 6 and 23 are grey, as foundations. Chapters 7 to 16 are dark blue, as the design. The others are light blue: training, running and testing the model.](figures/01-3-map-of-the-book.svg)

*Figure 1.3. The book in seven parts.*

There are three ways through it:

- **New to machine learning?** Read everything in order.
- **At home with Transformers?** Skip the grey chapters. Each opens with three questions that tell you whether you can.
- **Only here for the design?** Read the dark blue ones, 7 to 16.

Most chapters follow the same plan. They start from a problem, explain the idea, and then give all exact values on one page, the blueprint page. At the end, they say what isn't public.

The book has no code to run. For that, there's [Build a DeepSeek Model (From Scratch)](https://www.manning.com/books/build-a-deepseek-model-from-scratch). Its readers write a small model of their own, with ideas from DeepSeek's earlier models. The two books go well together: one shows how it feels to build such a model, and the other what it takes at full size.

## The blueprint page

This is the whole model in a few numbers. Each has its own chapter.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting | Value | What it does | Status |
|---|---|---|---|
| `num_hidden_layers` | 40 | Layers, 20 for reading and 20 more for writing | In the code |
| `hidden_size` | 5,120 | Numbers in the list that stands for a token | In the code |
| `n_routed_experts` | 384 | Experts in each layer | In the code |
| `num_experts_per_tok` | 6 | Experts that a token goes to in each layer | In the code |
| `sliding_window` | 128 | The latest tokens that each layer keeps in full | In the code |
| `vocab_size` | 129,280 | Different tokens | In the code |
| `max_position_embeddings` | 1,048,576 | Tokens that fit in one session | In the code |

*From 1214's [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json).*

### Values DeepSeek reports

| What | Value | Where |
|---|---|---|
| Parameters of the main network | 552 billion | [V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1) |
| Parameters of Engram | 196 billion | [V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1) |
| At work on a token | 8 billion in reading, 16 billion in writing | [V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1) |
| KV cache for a token | 890 bytes, without the windows | [V4.1 report, Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1) |
| Against V4-Flash | About a quarter of the cache in GPU memory, and an eighth of what is kept for later | [V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1) |
| Text and pictures read in training | 45 trillion tokens | [V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1) |

### What the files hold

| Part | Parameters |
|---|---|
| Main network | 551,566,180,464 |
| Engram | 196,928,504,320 |
| Drafter | 14,225,362,530 |
| Path for pictures | 485,268,480 |
| **In all** | **763,205,315,794** |

*Calculated in [chapter 16](16-the-whole-model.md) from the 48 weight files, which take 510 GB.*

### Order of steps

This is how a question becomes an answer:

1. **Encode.** The question, the earlier conversation and the list of tools become one text with marks between its parts, and then tokens ([chapter 22](22-what-the-model-reads-and-writes.md)).
2. **Read.** The tokens pass through layers 0 to 19, and the layers that store make their entries. The last 128 tokens go on through layers 20 to 39 ([chapter 9](09-reading-with-half-the-network.md)).
3. **Pick.** The scores after the last token become chances, and one token is drawn ([chapter 3](03-predicting-the-next-token.md)).
4. **Draft.** The drafter guesses up to 5 tokens that may follow ([chapter 28](28-dspark-drafting-ahead.md)).
5. **Check.** The main network runs on the new token and the guesses together, keeps the guesses that hold, and adds a token of its own. Steps 4 and 5 repeat until the answer is done.
6. **Keep.** The entries are stored, so that the next question in the session doesn't start from nothing ([chapter 27](27-keeping-the-cache-for-days.md)).

### Formulas

```text
cache of a session = 890 bytes × tokens + 2.7 MB
operations to train = 6 × parameters at work × tokens
```

The second formula is explained in [chapter 6](06-training-on-many-machines.md).

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Parameters | 284 billion | 552 billion, and 196 billion in Engram |
| At work on a token | 13 billion | 8 billion in reading, 16 billion in writing |
| KV cache for a token | 3,514 bytes | 890 bytes |
| Tokens read in training | 32 trillion | 45 trillion |
| Pictures | In a separate model | Built in |

*Reported in [V4 report, §1](https://arxiv.org/html/2606.19348v1#S1), [V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1) and [Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1). V4's model for pictures is described in [chapter 15](15-images.md).*

## The reader's check

How much smaller did the cache get, and how much memory does a full session take?

You need:

- the four sizes in Figure 1.1
- a full session of 1,048,576 tokens
- 2.7 MB for the windows

1. How many times smaller is V4.1's cache than V1's? And than V4-Flash's?
2. What would a full session take in V1, and what does it take in V4.1?

Try it before reading on.

1. 389,120 ÷ 890 = 437, and 3,514 ÷ 890 = 3.95. DeepSeek gives the same two numbers, 437 and about 4 ([V4.1 report, Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1)).
2. 389,120 × 1,048,576 = 408 GB, more than two B200s have. For V4.1, 890 × 1,048,576 = 933 MB. The windows add 2.7 MB, so it's 936 MB in all.

**A second check.** Hugging Face counts 763 billion parameters, and DeepSeek speaks of 552 billion. Where are the other 211 billion? Engram has 197, the drafter 14, and the path for pictures 0.5. That makes 211.5, and the small difference is rounding.

## What isn't public

These are the largest gaps. Each chapter lists its own.

- **How 1214 was trained.** Its card and its announcement say what got better, but not what was done ([chapter 30](30-what-changed-in-1214.md)).
- **The training data.** DeepSeek names one source, Common Crawl, and one share: seven tokens of text alone for each one of mixed data ([chapter 17](17-data.md)).
- **Hardware, time and cost.** Two kinds of GPU are named, but not how many ran, or for how long ([chapter 21](21-the-pre-training-run.md)).
- **The settings of post-training.** The formulas are published, most of the values aren't ([chapter 24](24-post-training-v41.md), [chapter 25](25-training-agents-at-scale.md)).
- **The base model.** The weights from before post-training, on which others could build, haven't been released ([chapter 21](21-the-pre-training-run.md)).

## Next

[Chapter 2](02-networks-that-learn.md) starts at the beginning, with a network of six numbers that learns. If you know how networks learn and what a Transformer is, go on with [chapter 7](07-smaller-entries.md), where the cache begins to shrink.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.1, Figure 1 | The sizes, the four caches, the training tokens, and the quotation | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §1 | V4-Flash's size and training tokens | `deepseek2026v4` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | The settings and the files of 1214 | `deepseek2026v41flash1214` |
| [DeepSeek-V4.1-Flash (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | September's files | `deepseek2026v41flashrepo` |
| [DeepSeek-V4.1-Flash-1017 (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | October's files | `deepseek2026v41flash1017` |
| [Change Log](https://api-docs.deepseek.com/updates/) | The dates of the three versions | `deepseek2026changelog` |
| [Build a DeepSeek Model (From Scratch)](https://www.manning.com/books/build-a-deepseek-model-from-scratch) | The nearest existing book | `dandekar2026deepseek` |
| [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11) | A measure for a million tokens | `carroll1865alice` |
