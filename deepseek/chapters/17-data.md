# 17. Data

*Part IV, Pre-training. First draft, 18 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

Parts II and III took the finished model apart. Part IV follows how it was made, starting with what it learnt from. DeepSeek-V4.1-Flash was trained on 45 trillion tokens, with seven tokens of text alone for every token of **mixed data**, text with images in it. This chapter follows that data from the web to the training batch, through six steps: collect, filter, remove duplicates, score, mix and pack. DeepSeek says little about each. So each step is also shown on an open dataset that documents it.

**New to this?** Read [chapter 3](03-predicting-the-next-token.md) first, for what a token is, and why predicting the next one is enough to learn from.

**Already know how web data is cleaned?** Read [What DeepSeek says](#what-deepseek-says), for the parts that are DeepSeek's own. Then skip to [The tokeniser](#the-tokeniser) and [the blueprint page](#the-blueprint-page).

## The problem

The design of chapters 7 to 16 sets what the model can hold. The data sets what it ends up holding. Yet the V4.1 report gives the data one section of about 600 words ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)). DeepSeek describes each step in a sentence or two. That leaves a builder three problems:

- **The sources aren't named.** The section names one, **Common Crawl**, the public archive of web pages that most open datasets start from. It gives no shares. How much of the 45 trillion tokens is web text, code, maths, papers or books? Which languages are in it?
- **The methods come without settings.** It mentions rules, quality models, a relevance threshold for images and deduplication. It names one model, and gives no thresholds and no counts of what each step removed.
- **Few numbers are given.** The total, the ratio of text to mixed data and one figure for packing are about all. [Chapter 21](21-the-pre-training-run.md) adds the batch and the lengths of the sequences.

Open datasets fill the gaps. The teams behind FineWeb, DataComp-LM, Olmo 3 and others publish their pipelines step by step, with the settings and with tests on trained models. This chapter shows each of DeepSeek's steps on one of them, marked as **comparable**. That's a way the step can be done at this scale, not the way DeepSeek did it.

## How it works

The first subsection gathers what DeepSeek has said about its data. The next seven follow the data from the crawl to the packed sequence. The last one is about the tokeniser, which turns text into token numbers.

### What DeepSeek says

Three reports describe DeepSeek's recent data, each building on the last. V3 was trained on 14.8 trillion tokens. It had a larger share of maths and code than V2, and more languages beyond English and Chinese ([V3 report, §4.1](https://arxiv.org/html/2412.19437v2#S4.SS1)).

V4 started from V3's data and largely kept V3's processing ([V4 report, §4.1](https://arxiv.org/html/2606.19348v1#S4.SS1)). It added filters against web text generated in bulk from templates. It kept maths and code at the core, grew the corpus in other languages, and gathered long documents such as scientific papers and technical reports. It also added agentic data in a mid-training phase, to improve coding. V4-Flash was trained on 32 trillion tokens ([V4 report, §1](https://arxiv.org/html/2606.19348v1#S1)).

V4.1-Flash was trained on 45 trillion, 41% more (calculated). Unlike V4-Flash, it learnt from images as well as text ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1)). The report's section on data has three parts ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)):

- **Text.** The aim moved from the quality of single documents to how corpora add to each other. A ladder of smaller runs, growing in model size and data, guides the large ones. New filters remove text written by weaker models and poor machine translation. The report treats that as "implicit duplication", because it mostly restates what other text already says. Domain experts helped define finer measures of quality. The code is more recent, from new repositories, commits, libraries and frameworks.
- **Mixed data.** It comes in three kinds: images with their **alt text**, documents with images in place, and data chosen for particular skills. Alt text is the description a web page gives of an image, for readers who can't see it. DeepSeek cleaned the data it found rather than generating images and text on a large scale.
- **Joining.** The two corpora were built apart and then joined. Where a document is in both, its version with images replaces the text-only one. The result has 7 tokens of text alone for each token of mixed data. The same part says how samples are assigned to steps and how very long documents are split. It also says how documents are packed into sequences with almost no room left over.

Figure 17.1 draws the two pipelines side by side, with a comparable open dataset under each step.

![Figure 17.1. The data pipelines of DeepSeek-V4.1-Flash, as DeepSeek's reports describe them, with a comparable open dataset under each step. Text alone, of web pages, maths, code and long documents, has text from templates and weaker models filtered out, and is deduplicated and scored. Images with text are collected by a crawler bootstrapped again from Common Crawl. Pairs of images and alt text are kept if the text is relevant. Documents with images are checked before and after their images are fetched, then scored by SmolVLM, and data for particular skills is added. Each corpus is tokenised, and the two are joined, a document in both keeping its version with images, into 45 trillion tokens: 39.4 trillion of text alone and 5.6 trillion of mixed data. Then come splitting very long documents, assigning samples to steps, packing by best fit and masking each document.](figures/17-1-two-pipelines.svg)

*Figure 17.1. The text and image pipelines, side by side.*

### Collect

Most open corpora start from Common Crawl, which publishes what it has crawled of the web as a series of snapshots. FineWeb used the 96 snapshots there were when it was built ([FineWeb, §3.3](https://arxiv.org/html/2406.17557v2#S3.SS3)). Olmo 3 used 104, up to the end of 2024 ([Olmo 3, §3.4.1](https://arxiv.org/html/2512.13961v2#S3.SS4.SSS1)).

Each snapshot comes as raw pages, in WARC files, and as text already taken out of them, in WET files. FineWeb found that WET's text keeps too much boilerplate and menu text. Taking the text out of the raw pages itself, with the trafilatura library, trained better models ([FineWeb, §3.2](https://arxiv.org/html/2406.17557v2#S3.SS2)).

DeepSeek runs a crawler of its own. While gathering mixed data, it found that the crawler favoured pages that were mostly text. So it bootstrapped the crawler again from Common Crawl, to reach more sources with images ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)). The report doesn't say what else the crawler covers.

DeepSeek's most detailed account of collecting code is older, from DeepSeek-Coder-V2 ([Coder-V2, §2](https://arxiv.org/html/2406.11931v1#S2)). It took public GitHub repositories created before November 2023. Simple rules decided which files to drop:

- files with an average line over 100 characters, or a longest line over 1,000
- files with fewer than 25% letters
- JSON or YAML files outside 50 to 5,000 characters

Near copies were removed too. That left 821 billion tokens of code in 338 languages, and 185 billion of related text such as Markdown files and issues. A classifier then found 70 billion tokens about code in Common Crawl, and 221 billion about maths. The comparable open set is The Stack v2, built on Software Heritage's archive of source code. It spans 619 languages ([StarCoder 2, §2.1](https://arxiv.org/html/2402.19173v1#S2.SS1)).

What about licences? Neither the V4 report nor the V4.1 report says how they were handled. The Common Pile shows one answer: 8 TB of openly licensed text from 30 sources. Models of 7 billion parameters, trained on 1 and 2 trillion tokens of it, compete with Llama 1 and 2 7B ([Common Pile](https://arxiv.org/abs/2506.05209)).

### Filter

Much of what a crawl holds isn't worth learning from: menus, spam, lists of keywords and text broken in extraction. Filters remove it with rules that are cheap to apply. FineWeb's first pass dropped pages on a list of adult sites. It kept pages that a language classifier scored at 0.65 or more as English. Then it applied the quality and repetition rules of an earlier dataset, MassiveText. That left about 36 trillion tokens from the 96 snapshots ([FineWeb, §3.3](https://arxiv.org/html/2406.17557v2#S3.SS3)).

Then FineWeb looked for rules in the data itself. It compared over 50 statistics between a better and a worse version of one snapshot. It tested the rules they suggested on trained models, and kept three ([FineWeb, §3.6](https://arxiv.org/html/2406.17557v2#S3.SS6)):

| A document is removed when | Tokens removed |
|---|---|
| At most 12% of its lines end in punctuation | 10.14% |
| 10% or more of its characters are in repeated lines | 12.47% |
| 67% or more of its lines are shorter than 30 characters | 3.73% |

*Reported in FineWeb, §3.6.*

Together the three removed about 22% of the tokens and raised the aggregate score of small test models by about 1%.

DeepSeek's own filters target text written by machines. V4 removes web content generated in batches and from templates. The danger is **model collapse**, the decline that follows when models learn from the output of models ([V4 report, §4.1](https://arxiv.org/html/2606.19348v1#S4.SS1)). The paper it cites found that the larger the share of synthetic text in pre-training, the worse the model ([Zhu et al.](https://arxiv.org/abs/2412.14689)).

V4.1 also removes text from less capable models and poor machine translation. Such text mostly restates what is known, and may do harm over a long run. DeepSeek also explores putting models in the loop to improve data, as groundwork for synthetic data at scale later ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)).

### Remove duplicates

The web repeats itself. A page is crawled again for each snapshot, copied across sites, and wrapped in the same headers and footers as its neighbours. Exact copies are easy to find by hashing each document. Near copies need **MinHash**.

FineWeb's version cuts each document into its runs of 5 words and hashes every run with 112 hash functions. For each function, it keeps the smallest hash over the document. So the document gets a signature of 112 numbers ([FineWeb, §3.4](https://arxiv.org/html/2406.17557v2#S3.SS4)). What does that say about two documents? For any one function, they keep the same smallest hash with a chance equal to their **Jaccard similarity** s. That's the number of runs they share, divided by the number of different runs in the two together.

FineWeb splits the 112 numbers into 14 buckets of 8, and two documents are duplicates if all 8 numbers of any bucket agree. A bucket agrees with a chance of s⁸, so two documents are matched with a chance of 1 − (1 − s⁸)¹⁴. That's 77% for documents 75% alike and 98.8% for documents 85% alike ([FineWeb, Appendix E.1](https://arxiv.org/html/2406.17557v2#A5.SS1)). Documents that match, directly or through others, form a group, and one document of each group is kept.

What to compare against matters as much. FineWeb first deduplicated all 96 snapshots against each other, which left 4 trillion tokens. Models trained on them were barely better than on the data with its duplicates in. It had removed as much as 90% of the oldest snapshots. In one of them, the 10% it kept trained worse models than the 90% it removed. Deduplicating each snapshot on its own left 20 trillion tokens and trained better models ([FineWeb, §3.4](https://arxiv.org/html/2406.17557v2#S3.SS4)).

Olmo 3 removes duplicates in three passes ([Olmo 3, §3.4.1](https://arxiv.org/html/2512.13961v2#S3.SS4.SSS1)). Exact copies made up 67% of its documents. Near copies, found by MinHash, took 23% of the rest. Last, passages of 500 bytes or more that occurred more than once were cut, leaving at least one copy of each. That removed 14% of the bytes left. Its web data went from 38.7 billion documents to 9.7 billion.

And DeepSeek? For text, its reports say only that V3's processing was refined to reduce redundancy while keeping the corpus diverse ([V3 report, §4.1](https://arxiv.org/html/2412.19437v2#S4.SS1)). Images with their alt text are deduplicated by what the images show. Documents with images are deduplicated twice: once before their images are fetched, and again after, taking the images into account. When the two corpora are joined, a document found in both keeps only its version with images ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)).

### Score

Rules catch what is broken. How do you find what is worth learning? Open datasets train a **quality classifier**, a small model that scores each document, and keep the documents that score best.

DataComp-LM tried several kinds and found that a fastText classifier worked best ([DataComp-LM, §1](https://arxiv.org/html/2406.11794v4#S1), [§4.4](https://arxiv.org/html/2406.11794v4#S4.SS4)). That's a simple model that looks only at words and pairs of words. It was trained on about 400,000 documents. Half were instructions and answers from OpenHermes 2.5 and well-rated posts from the r/ExplainLikeImFive forum. The other half were random pages from its own copy of RefinedWeb, an earlier filtered web dataset.

Keeping the top 10% beat keeping the top 15% or 20%. The result, DCLM-baseline, holds 3.8 trillion tokens, from a pool of 240 trillion ([DataComp-LM, §2](https://arxiv.org/html/2406.11794v4#S2)).

FineWeb-Edu asks a larger model instead ([FineWeb, §4](https://arxiv.org/html/2406.17557v2#S4)). Llama-3-70B-Instruct scored 460,000 pages from 0 to 5 for how much they teach. A small model trained on 410,000 of its scores learnt to copy them. Pages scoring 3 or more were kept. That's 1.3 trillion tokens of FineWeb's 15 trillion. Running the small model over all of FineWeb took 6,000 hours of H100 GPUs.

Olmo 3 scores every page twice, for its topic among 24 and for its quality. It splits its web data into 480 buckets of topic and quality, so that its mix can be set bucket by bucket ([Olmo 3, §3.4.1](https://arxiv.org/html/2512.13961v2#S3.SS4.SSS1)).

DeepSeek's account of scoring is the shortest. For text, V4.1 says only that domain experts helped define finer measures of quality. Documents with images are scored by unnamed quality models before their images are fetched, and by SmolVLM after ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)).

For code and maths on the web, Coder-V2 used a classifier to find pages rather than to rank them ([Coder-V2, §2](https://arxiv.org/html/2406.11931v1#S2)). It trained fastText on seed pages from StackOverflow, PyTorch's documentation and the mathematics StackExchange. Sites where it found over 10% of the pages counted as about code or maths. Pages there that it had missed, under addresses marked as about code or maths, joined the seeds for the next of three rounds.

### Images with their text

V4.1's mixed data comes in three kinds ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)), and each has an open counterpart.

**Pairs.** An image and its alt text. DeepSeek keeps pairs whose text is relevant enough to the image, and removes images that show the same thing. The encoder of [chapter 15](15-images.md) learnt from about 47 billion pairs from alt text before the main run ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

LAION-5B judged relevance with a public model, CLIP. Of about 50 billion images, it kept English pairs that CLIP scored at 0.28 or more, and others at 0.26 or more. That removed around 90% ([LAION-5B, §3.1](https://arxiv.org/html/2210.08402v1#S3.SS1)). It released three parts: 2.32 billion pairs in English, 2.26 billion in other languages and 1.27 billion in no language in particular ([LAION-5B, §1](https://arxiv.org/html/2210.08402v1#S1)).

**Documents with images.** Web pages and PDFs with their images in place, where text and images run together as in an article. Processing images costs more computing and storage than processing text. So DeepSeek orders its steps from cheap to costly:

1. Filter and deduplicate the text, and score it with quality models.
2. Fetch images, but only for the documents left.
3. Filter and deduplicate again, with the images.
4. Score the whole with SmolVLM ([SmolVLM](https://arxiv.org/abs/2504.05299)), a model whose smallest version has 256 million parameters.

Documents rejected on the way partly become pairs. OBELICS, built in the same order, shows how steep the funnel is:

| Step | Documents | Images |
|---|---|---|
| Pages from Common Crawl, with their main text taken out | 41.2 billion | |
| Kept after filters and deduplication of the text | 1.1 billion | 3.6 billion links |
| Images fetched | | About 2 billion, 55% of the links |
| Kept after filters on images, paragraphs and documents | 365 million | 1.4 billion |
| Released, after removing opted-out and pornographic images and more duplicates | 141 million | 353 million |

*Reported in OBELICS, [§3.1](https://arxiv.org/html/2306.16527v2#S3.SS1), [§3.3](https://arxiv.org/html/2306.16527v2#S3.SS3), [§3.4](https://arxiv.org/html/2306.16527v2#S3.SS4), [§3.5](https://arxiv.org/html/2306.16527v2#S3.SS5) and [§1](https://arxiv.org/html/2306.16527v2#S1). The released documents hold 115 billion tokens of text.*

**Data for particular skills.** To make up for what the web lacks, DeepSeek adds datasets for finding things in images, by grounding and pointing, for reading text in them, and for rare knowledge. It also adds images paired with code, and records of computer use step by step. Answers that point at places in an image use eight tokens of their own, which mark references, boxes, points and polygons ([prompt guide](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md?code=true#L60-L61)).

FineVision, an open collection of this kind, joins more than 200 sources into over 24 million samples ([FineVision, §1](https://arxiv.org/html/2510.17269v2#S1)). It removes duplicates within and across sources and checks the samples against 66 benchmarks.

### Mix

With each corpus cleaned, the mix sets how much of each goes into training, and how often a document may repeat. DeepSeek gives two hints. To improve the mix, a ladder of trial runs, growing in model size and data, guides the large runs. And corpora are judged by what they add to each other, not one by one ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)).

Each of the two corpora came with an **epoch count** for its data, the number of times it's used. A document in both took the larger of its two counts. The counts aren't given.

Olmo 3 sets its mix with a swarm of small runs ([Olmo 3, §3.4.4](https://arxiv.org/html/2512.13961v2#S3.SS4.SSS4)). Models of 30 million parameters are each trained on 3 billion tokens of a different random mix. A regression fitted to their scores predicts how any mix would do. A search then finds the best one that repeats no part of the data more than about 4 to 7 times.

Within each topic, the best documents are repeated most. In one example, the bottom 40% is dropped and the top 5% used 7 times. The final mix has 5.9 trillion tokens, drawn from a pool of 9.3 trillion ([Olmo 3, §3](https://arxiv.org/html/2512.13961v2#S3)).

Adding sources prized for quality doesn't always help. DataComp-LM mixed a third of Wikipedia, books, StackExchange, arXiv and GitHub into filtered web data. That helped weaker web data but hurt its own best ([DataComp-LM, §4.5](https://arxiv.org/html/2406.11794v4#S4.SS5)).

The nearest shares DeepSeek has published are for another model. Coder-V2 continued V2's training on 6 trillion tokens that were 60% code, 10% maths and 30% natural language ([Coder-V2, §1](https://arxiv.org/html/2406.11931v1#S1)). For V4.1, the one share given is between text alone and mixed data, 7 to 1. The report doesn't say how it counts the tokens of mixed data. If the positions that images take count, as they do in the model's sequences, one image adds up to 1,024 ([chapter 15](15-images.md)).

### Pack

Training reads sequences of a fixed length: 64K tokens at first, and 1M from 34 trillion tokens on ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2), [chapter 21](21-the-pre-training-run.md)). Documents rarely fit exactly. There are two plain ways to deal with that:

- **Cut the stream.** Join all documents end to end and cut the stream into sequences. That's the usual way. Nothing is wasted, but documents that would have fitted are cut in two, and the second half loses the context that explains it.
- **Pad.** Give each document its own sequence and fill the rest with **padding**, positions that hold no text but cost as much to process.

**Best-fit packing** keeps almost all the efficiency of the first, and cuts only documents too long for a sequence ([Ding et al., §3](https://arxiv.org/html/2404.10830v2#S3)). Documents longer than a sequence are split into pieces that fit. Then, largest first, each goes into the sequence with the least room left that can still hold it. A new sequence is opened only when none can ([§3.1](https://arxiv.org/html/2404.10830v2#S3.SS1)). Figure 17.2 packs six documents by cutting the stream and by best fit.

![Figure 17.2. Six documents, A to F, of 11, 6, 5, 4, 3 and 2 tokens, packed into sequences of 8 tokens in two ways. Joined end to end and cut every 8 tokens, they fill 4 sequences, the last leaving 1 position open for the next document, but A, B and D are cut in two. Packed by best fit, A is first split into pieces of 8 and 3. Then each piece, largest first, goes into the sequence where it leaves the least room: A's 8 alone, B with F, C with the rest of A, and D with E. That also takes 4 sequences, now with 1 position of padding, and only A, which is longer than a sequence, is cut.](figures/17-2-packing.svg)

*Figure 17.2. Cutting a stream of documents, and packing them by best fit.*

On real data, best fit needed no more than 0.01% more sequences than cutting the stream. That was at contexts of 2K and 8K tokens, for text and for code ([Ding et al., §3](https://arxiv.org/html/2404.10830v2#S3)). Models trained this way did better, by a relative 4.7% in reading comprehension for example ([Ding et al.](https://arxiv.org/abs/2404.10830)). In the programs they wrote, names that had never been defined turned up less often, by up to 58.3% ([§4.6](https://arxiv.org/html/2404.10830v2#S4.SS6)).

V3 already packed documents after Ding et al., but let each token attend across the boundaries between them ([V3 report, §4.1](https://arxiv.org/html/2412.19437v2#S4.SS1)). V4 added **sample-level masking**, so that a token attends only to tokens of its own document ([V4 report, §4.1](https://arxiv.org/html/2606.19348v1#S4.SS1)). V4.1 keeps it ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). V4.1 also improved its best-fit packing until at most one position in 10,000 is padding ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)). In a sequence of 65,536 tokens, that's 6.6 positions at most, on average (calculated).

Two more steps shape the stream. Very long documents are split before mixing, the same way every time. That spreads their tokens evenly over the shards of data and over the steps of training. And the samples for the main run and for the later stretch at a million tokens are fetched and assigned together. That way, the two overlap as little as possible.

One more change can be made to a document before packing. In **fill-in-the-middle**, a document is cut in three and its middle moved to the end, behind markers. The order is `<｜fim▁begin｜>`, the start, `<｜fim▁hole｜>`, the end, `<｜fim▁end｜>`, then the middle. A model that learns to write the middle after seeing both ends can fill gaps in code.

V3 did this to 10% of documents, as part of packing ([V3 report, §4.1](https://arxiv.org/html/2412.19437v2#S4.SS1)). V4 kept it ([V4 report, §4.1](https://arxiv.org/html/2606.19348v1#S4.SS1)), citing Coder-V2, whose smaller model was trained with half its documents rearranged ([Coder-V2, §3.1](https://arxiv.org/html/2406.11931v1#S3.SS1)). The V4.1 report doesn't mention it.

### The tokeniser

Before packing, text becomes token numbers. V4 kept V3's tokeniser, with a vocabulary of 128K, and added a few special tokens for building contexts ([V4 report, §4.1](https://arxiv.org/html/2606.19348v1#S4.SS1)). V3's is a **byte-level BPE** tokeniser ([V3 report, §4.1](https://arxiv.org/html/2412.19437v2#S4.SS1)). It works on the bytes of the text, so it can write anything, and it joins frequent runs of bytes into single tokens.

V3 tuned it to compress many languages well and gave it tokens that join punctuation to line breaks. During training, it split a share of those tokens at random. So a prompt that ends without a line break still looks like something the model has seen. V4 kept this **token-splitting** too.

The files bear this out. `tokenizer.json` in 1214 is byte for byte the September release's ([1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json), [September](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer.json)). Its vocabulary of 128,000 entries and its 127,741 **merges**, the rules that join two tokens into one, are exactly those of V3.2-Exp, a release from before V4 ([V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/194c67e12b1b0d6df0ef373ddcf215bc84027409/tokenizer.json)).

The **pre-tokeniser** first cuts text into pieces by three rules, and bytes are merged only within a piece:

1. **Digits** come in groups of up to three, counted from the left, so 1214 becomes 121 and 4. All 1,110 strings of one to three digits are entries.
2. **Runs of Chinese characters**, hiragana or katakana stand apart from what is around them.
3. **The rest** splits into words, each with the space before it or, for a word in Latin letters, the punctuation mark before it. Runs of punctuation keep any line breaks after them, and any further spaces form pieces of their own.

Each piece then becomes bytes, and the merges are applied, those listed first before those listed later, until none applies. Figure 17.3 cuts one sentence into 20 tokens.

![Figure 17.3. The sentence DeepSeek-V4.1-Flash-1214 was trained on 45 trillion tokens, as the tokeniser of 1214 handles it. The pre-tokeniser cuts it into 17 pieces: digits in groups of up to three, so 1214 becomes 121 and 4, and words or marks, each with the space or mark before it. The merges then turn the pieces into 20 tokens, such as Deep, Se and ek for DeepSeek, each with its number in the vocabulary, from 15 for the hyphen to 64,528 for lash. Below, 1234567 becomes 123, 456 and 7, and the four Chinese characters of DeepSeek's Chinese name stay one piece and become 3 tokens.](figures/17-3-tokens.svg)

*Figure 17.3. One sentence, cut into pieces and then into tokens.*

What text was the tokeniser built from? That isn't public, but what its 128,000 entries hold is a hint. Counted by the letters in them:

| Entries that hold | Count |
|---|---|
| Latin letters | 71,758 |
| Chinese characters | 35,185 |
| Cyrillic letters | 5,251 |
| Arabic letters | 3,133 |
| Letters of other scripts, such as Thai, Korean, Greek, Hebrew and Japanese kana, or of more than one | 6,291 |
| Punctuation, symbols and other characters, 799 of them ending in line breaks | 3,642 |
| Parts of a character, bytes that only make sense together | 1,470 |
| Digits only, one to three of them | 1,110 |
| Spaces and line breaks only | 157 |
| Start, end and padding, stored as text | 3 |
| **In all** | **128,000** |

*Calculated from `tokenizer.json`. An entry counts as Latin if all its letters are Latin, and so on. Chinese characters are Unicode's CJK ideographs, which Japanese also uses.*

Latin letters and Chinese characters take 84% of the entries (calculated). Above them, ids 128,000 to 129,279 hold **added tokens**, which the pre-tokeniser leaves whole. Of these 1,280, 59 have names. The other 1,221 are numbered **placeholders**, which keep ids free for later use without changing the size of the embedding's 129,280 rows ([chapter 16](16-the-whole-model.md)).

V3.2-Exp named ids only up to 128,814. V4 filled every id up to 129,279, with names or placeholders ([V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/tokenizer.json)). Its new names include markers for a repository's name, a file's name and a file's start and end. These fit the report's tokens for building contexts. Tokens for images and the eight grounding markers are new too.

V4.1 changed nine ids, among them the image placeholder of [chapter 15](15-images.md), now `<｜deepseek_image｜>`. The tokens of chats, tools and thinking belong to [chapter 22](22-what-the-model-reads-and-writes.md).

## The blueprint page

This page has the data and the tokeniser: the tokeniser's settings, the values DeepSeek reports, the order of steps, the counts as formulas, what the tokeniser holds, and what changed since V4. The release has no code for preparing data. The tokeniser is `tokenizer.json` with `tokenizer_config.json` ([1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `tokenizer_config.json` | Value | What it sets | Status |
|---|---|---|---|
| `tokenizer_class` | `PreTrainedTokenizerFast` | The class of Hugging Face's Transformers library that loads `tokenizer.json` | In the code |
| `model_max_length` | 1048576 | The longest input the library expects, in tokens | In the code |
| `add_bos_token` | false | The tokeniser adds no start token itself. The prompt template writes it | In the code |
| `add_eos_token` | false | Nor does it add an end token | In the code |
| `bos_token` | `<｜begin▁of▁sentence｜>` | Token 0, the start of a text | In the code |
| `eos_token` | `<｜end▁of▁sentence｜>` | Token 1, the end of a text | In the code |
| `pad_token` | `<｜end▁of▁sentence｜>` | Token 1 again, for padding | In the code |
| `unk_token` | null | No token for unknown text, since bytes can write anything | In the code |
| `clean_up_tokenization_spaces` | false | Decoding gives back the text exactly, with no spaces tidied away | In the code |
| `legacy` | true | A switch for tokenisers built on SentencePiece, which this one isn't | In the code |
| `sp_model_kwargs` | {} | Options for SentencePiece, empty | In the code |

These are all 11 settings in the file, and the file is the same in V4-Flash, September and 1214. The prompt template writes the start token at the beginning of a conversation ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L919)). For padding, `config.json` names another token: token 2, `<｜▁pad▁｜>` ([settings](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). So code that pads with the tokeniser's setting uses a different token from code that reads `config.json`.

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| Tokens trained on | 45 trillion, text and mixed | V4.1 §1 and §4.2.2 |
| Text alone to mixed data | 7 to 1, in tokens | V4.1 §4.1 |
| Padding | At most 1 position in 10,000 | V4.1 §4.1 |
| Attention between documents | Masked, as in V4 | V4.1 §4.2.2 |
| Pairs of images and alt text, for the encoder | About 47 billion | V4.1 §4.2.2 |
| Sequence length | 64K, then 1M from 34 trillion tokens | V4.1 §4.2.2 |
| V4-Flash's tokens | 32 trillion | V4 §1 |
| V3's tokens | 14.8 trillion | V3 §4.1 |
| Fill-in-the-middle | 10% of documents | V3 §4.1, kept by V4 |
| Vocabulary | 128K | V3 §4.1 and V4 §4.1 |

### Order of steps

Status: reported, from the V4.1 report's §4.1 and §4.2.2 and the V4 and V3 reports' §4.1, except step 5, which is in the code. Step 9 comes from the V3 and V4 reports, and the V4.1 report doesn't mention it.

The reports give an order only for documents with images. They also say that very long documents are split before mixing, so that their tokens spread evenly over shards and steps. The rest of the order is a choice made here. Tokenising comes before the join, because the join's ratio is counted in tokens.

1. **Collect** text on top of V3's data, with recent code. Collect images with alt text, and documents with images from web pages and PDFs, through the crawler, bootstrapped again from Common Crawl.
2. **Filter** out text generated in bulk from templates, text from weaker models and poor machine translation. Keep pairs whose alt text is relevant enough, and filter documents with images by rules and quality models before fetching their images.
3. **Remove duplicates** from text by methods not given, from pairs by what the images show, and from documents with images before and after their images are fetched.
4. **Score** text by measures that domain experts helped define, and documents with images with SmolVLM. Turn some rejected documents into pairs.
5. **Tokenise** each corpus. Cut the text by the three rules, turn each piece into bytes, and apply the merges.
6. **Join** the two corpora. A document in both keeps its version with images and the larger of its two epoch counts. The result holds 7 tokens of text alone for each token of mixed data.
7. **Split** very long documents, the same way every time, before mixing.
8. **Assign** samples to steps, for the main run and the stretch to a million tokens together, so that they overlap little.
9. **Rearrange** a share of documents for fill-in-the-middle, 10% in V3.
10. **Pack** documents into sequences of 64K tokens, later 1M, by best fit, with at most 1 position in 10,000 left as padding.
11. **Mask** attention so that each token sees only its own document.

### Formulas

This chapter's counts as formulas:

```text
text    = 45T × 7/8 = 39.375T                     tokens of text alone, if 7:1 held throughout
mixed   = 45T × 1/8 = 5.625T                      tokens of mixed data
step    = 88.0M + 12.6M                           a batch of 100.6M, split 7 to 1
pad     ≤ 10⁻⁴ × 65,536 = 6.6                     most padding in a sequence of 64K, on average
match   = 1 − (1 − s⁸)¹⁴                          chance MinHash pairs two documents s alike
        = 77% at s = 0.75, 98.8% at s = 0.85      with FineWeb's 14 buckets of 8 hashes
ids     = 128,000 + 1,280 = 129,280               the vocabulary's entries, then added tokens
vocab   = 126,527 + 1,470 + 3                     whole characters, parts of one, stored as text
added   = 59 + 1,221                              named tokens, then numbered placeholders
```

### What the tokeniser holds

| Tokens | Ids | Count | Since |
|---|---|---|---|
| Start, end and padding | 0 to 2 | 3 | V3.2-Exp or before |
| Learned entries | 3 to 127,999 | 127,997 | V3.2-Exp or before |
| Fill-in-the-middle markers | 128,800 to 128,802 | 3 | V3.2-Exp or before |
| Repository and file markers | 128,815 to 128,820 | 6 | V4 |
| Chats, tools, thinking, search and others ([chapter 22](22-what-the-model-reads-and-writes.md)) | 128,799 to 128,846, around the two rows above | 39 | V3.2-Exp, V4 and V4.1 |
| Images | 129,262 to 129,264 | 3 | V4, renamed in V4.1 |
| Grounding markers | 129,271 to 129,278 | 8 | V4 |
| Numbered placeholders | The rest of 128,000 to 129,279 | 1,221 | All three |
| **In all** | **0 to 129,279** | **129,280** | |

*In the code, from `tokenizer.json` in 1214, V4-Flash and V3.2-Exp. The count of ids is `vocab_size` in `config.json`.*

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Tokens trained on | 32 trillion, text | 45 trillion, 7 of text alone to 1 of mixed |
| Machine-made text named as removed | Web text generated in bulk from templates | Text from weaker models, and poor machine translation |
| Packing | After Ding et al., to cut fewer documents | Best fit, at most 1 position in 10,000 of padding, very long documents split before mixing |
| Masking between documents | Yes | Yes |
| Fill-in-the-middle and token-splitting | Kept from V3 | Not stated |
| Vocabulary and merges | 128,000 entries and 127,741 merges | The same |
| Named tokens that differ | `<｜image2｜>` at 129,264, `<｜image｜>` at 129,279 and 6 for tables | `<｜deepseek_image｜>` at 129,264 and `<｜System｜>` at 128,799, with the other 7 now placeholders |

*Status: reported, from §4.1 of the two reports and §4.2.2 of V4.1's, and in the code, from `tokenizer.json` in V4-Flash and 1214.*

## The reader's check

What does 7 to 1 mean, for the whole run and for one step? You need:

- 45 trillion tokens in all, with 7 tokens of text alone for each token of mixed data.
- A batch of 100.6 million tokens ([chapter 21](21-the-pre-training-run.md)).
- The assumption that the ratio held in every batch.

Try it before reading on.

| | Text alone | Mixed data |
|---|---|---|
| Share | 7/8 | 1/8 |
| Of 45 trillion tokens | 39.375 trillion | 5.625 trillion |
| Of one batch of 100.6 million | 88.0 million | 12.6 million |

So 39.4 trillion tokens of text and 5.6 trillion of mixed data (calculated). The split of a batch holds only if the mix stayed even through training, which the report doesn't say. And as the ratio counts tokens, it gives neither the number of documents nor the number of images.

**A second check.** Pack six documents of 13, 7, 6, 4, 3 and 2 tokens into sequences of 8 tokens. Do it first by joining them end to end and cutting, then by best fit. How many sequences does each way need, and how many documents does each cut? How much padding does best fit leave?

Both ways need 5 sequences, since the 35 tokens don't fit in 4. Joining and cutting splits the 13, the 7, the 6 and the 3. Best fit splits only the 13, into 8 and 5, and packs 8, 7, 6 with 2, 5 with 3, and 4 (calculated). That leaves 5 positions of padding in 40, 12.5%. With millions of documents to choose from, real packing leaves far less, down to one position in 10,000 for V4.1.

## What isn't public

- **The sources and their shares.** Common Crawl is the only source named. No shares are given for web text, code, maths, papers, books or languages, nor counts of documents or images.
- **How often data repeats.** The corpora have epoch counts, but the counts aren't given. So the 45 trillion tokens may hold far fewer distinct ones.
- **The quality models and their thresholds.** Which models scored the text, what did they learn from, and where were the cut-offs? Only SmolVLM is named, for documents with images.
- **Whether benchmarks were kept out.** Neither the V4 report nor the V4.1 report mentions removing test questions from the training data. Olmo 3 shows how it can be done for its mid-training data ([Olmo 3, §3.5.3](https://arxiv.org/html/2512.13961v2#S3.SS5.SSS3)).
- **What V4.1 kept from V4.** The V4.1 report doesn't mention fill-in-the-middle, token-splitting, the corpus in other languages or V4's mid-training on agentic data. So whether they carried over isn't stated.

## Next

The data is ready: 45 trillion tokens, cleaned, mixed, tokenised and packed into sequences. [Chapter 18](18-optimisers.md) turns to the optimisers, which decide how each batch changes the weights.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §4.1, §4.2.2 | The 45 trillion tokens, the steps for text and for mixed data, the joining, the 7 to 1 ratio, the packing and masking, the 47 billion pairs and the sequence lengths | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §1, §4.1 | V4's data and 32 trillion tokens, its filters, packing and masking, and the tokeniser kept from V3 | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §4.1 | V3's 14.8 trillion tokens, packing without masking, fill-in-the-middle and the byte-level BPE tokeniser | `deepseek2024v3` |
| [DeepSeek-Coder-V2: Breaking the Barrier of Closed-Source Models in Code Intelligence](https://arxiv.org/abs/2406.11931), §1, §2, §3.1 | How DeepSeek collected and filtered code, its classifier for code and maths on the web, its shares, and fill-in-the-middle at half the documents | `deepseek2024coderv2` |
| [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) | Snapshots and text extraction, filters, MinHash and its chances, deduplication per snapshot, and FineWeb-Edu | `penedo2024fineweb` |
| [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794) | The pool, the fastText classifier and its threshold, and mixing in sources prized for quality | `li2024dclm` |
| [Olmo 3](https://arxiv.org/abs/2512.13961) | Snapshots, deduplication in three passes, buckets of topic and quality, the swarm for mixing, repeats of the best documents, and decontamination | `olmo2025olmo3` |
| [Fewer Truncations Improve Language Modeling](https://arxiv.org/abs/2404.10830) | Best-fit packing and what it changes | `ding2024truncations` |
| [How to Synthesize Text Data without Model Collapse?](https://arxiv.org/abs/2412.14689) | Synthetic text and model collapse | `zhu2024synthetic` |
| [StarCoder 2 and The Stack v2: The Next Generation](https://arxiv.org/abs/2402.19173) | An open set of code, from Software Heritage | `lozhkov2024starcoder2` |
| [The Common Pile v0.1: An 8TB Dataset of Public Domain and Openly Licensed Text](https://arxiv.org/abs/2506.05209) | A corpus of openly licensed text | `kandpal2025commonpile` |
| [LAION-5B: An open large-scale dataset for training next generation image-text models](https://arxiv.org/abs/2210.08402) | Pairs of images and alt text, kept by CLIP's scores | `schuhmann2022laion` |
| [OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents](https://arxiv.org/abs/2306.16527) | The funnel for documents with images | `laurencon2023obelics` |
| [SmolVLM: Redefining small and efficient multimodal models](https://arxiv.org/abs/2504.05299) | The model V4.1 uses to score documents with images | `marafioti2025smolvlm` |
| [FineVision: Open Data Is All You Need](https://arxiv.org/abs/2510.17269) | Data for particular skills | `wiedmann2025finevision` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `tokenizer.json`, `tokenizer_config.json`, `config.json`, `encoding/README.md` and `encoding/encoding.py` | `deepseek2026v41flash1214` |
| [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | The same `tokenizer.json` and settings in September's release | `deepseek2026v41flashrepo` |
| [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | V4's added tokens | `deepseek2026v4flash` |
| [V3.2-Exp repository](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) | The same vocabulary and merges, and the added tokens before V4 | `deepseek2025v32exp` |
