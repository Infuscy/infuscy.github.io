# 3. Predicting the next token

*Part I, Foundations. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

A language model writes an answer one token at a time, and every token comes from the same operation: read the text so far, give a probability to every entry in a fixed vocabulary, choose one, and begin again. This chapter explains how text becomes tokens and numbers, how a network's raw scores become those probabilities, and how one training signal and one score in bits per byte fall out of the same arithmetic. By the end, the reader can cut a toy sentence with a merge list, compute a softmax, and turn three token probabilities into bits per token, bits per byte and perplexity.

**Can you answer these three questions?** If you can, skip this chapter.

1. What does a tokeniser do to a sentence, and why can one word become several tokens?
2. How does a list of raw scores become a probability for every token in a 129,280-token vocabulary?
3. When a model gives a text 2 bits per token, what are its perplexity and its bits per byte, and why is the second number the one to compare across tokenisers?

If any answer is missing, read on. [Chapter 2](02-networks-that-learn.md) builds a small network and its loss by hand, and this chapter recalls each term where it first appears.

## The problem

A prompt arrives as text: `The capital of France is`. A reader expects the next word to be `Paris`. A model cannot read words. It receives numbers, multiplies them by weights and returns numbers. Something must turn the letters into a list of numbers the arithmetic can use, and something must turn the last numbers back into a choice of text.

The first object is a **token**: a piece of text that a **tokeniser**, the program that cuts text into pieces, treats as one unit. A token can be a word, part of a word, a punctuation mark, a run of digits or a space attached to the next word. The fixed list of all tokens a model can use is its **vocabulary**, and each token in it has an integer **id**, its row number in that list. DeepSeek-V4.1-Flash-1214, the model this book describes, has 129,280 token ids; `vocab_size` in [its `config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) gives that number.

The second object is a **probability**: a number between 0 and 1 saying how likely the model thinks each candidate continuation is. The model's output at each step is one such number for every token id, all adding to 1. A reader sees only the single token that is chosen. The training signal and the score both come from the whole distribution.

Training uses the same operation as writing. Take a text that already exists. At every position, ask the model to give probabilities for the token that really comes next, and adjust its weights to give that token more probability. No separate labels are needed: the next token is the answer. Writing then repeats the trained operation: predict, choose one token, append it, predict again.

Two questions stay alive through the chapter. How does a tokeniser decide where one token ends and the next begins? And how can a score in bits compare models that cut the same text into different numbers of tokens? The answers lead from a sentence to a vector, from a vector to 129,280 scores, and from a score to one chosen token.

## How it works

Figure 3.1 follows the sentence `DeepSeek predicts the next token.` through the four stages the sections below explain. The text becomes eight tokens; each token becomes an id; each id selects a row of an embedding table, which is the token's starting vector. The tokens and ids in the figure come from running the pinned 1214 tokeniser through Hugging Face's `tokenizers` library, version 1.0.0, on 20 December 2026. The vectors are illustrative sketches, not the model's weights, because each real vector has 5,120 numbers and the figure shows four.

![Figure 3.1. One sentence through four stages, top to bottom. The text row shows the sentence DeepSeek predicts the next token. in a rounded box. The token row cuts it into eight tokens: Deep, Se, ek, Ġpredicts, Ġthe, Ġnext, Ġtoken and ., where Ġ marks a leading space; DeepSeek is three tokens, and the next four word tokens each include the space before the word. The id row gives the 1214 tokeniser's ids: 53091, 4374, 1465, 50635, 270, 2894, 17840 and 16. Tokens and ids are real: they come from running the pinned 1214 tokenizer.json on the sentence, which is 33 UTF-8 bytes. The vector row shows four illustrative numbers beneath each id: Deep +0.2, −0.1, +0.6, +0.3; Se −0.4, +0.2, +0.1, −0.3; ek +0.1, +0.5, −0.2, 0.0; Ġpredicts +0.7, −0.3, +0.4, +0.2; Ġthe 0.0, +0.1, −0.5, +0.1; Ġnext +0.4, +0.2, −0.1, +0.6; Ġtoken +0.3, −0.2, +0.5, −0.4; and . −0.1, 0.0, +0.2, −0.2. Positive cells are blue, negative cells orange and zero cells grey. The vectors are invented sketches, not the model's weights: each real vector has 5,120 numbers, not four. A footer says that each id selects a row of the 129,280 by 5,120 embedding table, 661,913,600 numbers in all (calculated), and that the row is the token's starting vector before later layers mix in earlier tokens; it also notes that the vectors are illustrative and that Ġ marks a leading space.](figures/03-1-text-tokens-ids-vectors.svg)

*Figure 3.1. One sentence as text, eight tokens, eight ids and eight illustrative vector sketches.*

### From text to tokens

A tokeniser does not care about words. In Figure 3.1, `DeepSeek` is cut into three tokens, `Deep`, `Se` and `ek`, while the string ` predicts` is one token. The leading space is part of that token: `tokenizer.json` writes the space as `Ġ`, so its entry is `Ġpredicts`. With the same rules, ` tokenisation` becomes two tokens, `Ġtoken` and `isation`, and a run such as `1214` is cut into `121` and `4` ([chapter 17](17-data.md#the-tokeniser) shows these rules and one sentence cut piece by piece). A token is not a word, a character or a syllable. It is whatever the tokeniser's rules make it.

Subword tokenisation is a compromise between two extremes. A vocabulary of whole words would need an entry for every name, spelling, inflection and code identifier, and would still meet a word it had never seen. A vocabulary of single characters would have no unknown text but would make every sentence long and force the network to build words from letters. A **subword** vocabulary sits between: frequent strings become tokens of their own, while rare words are assembled from shorter pieces the vocabulary already holds. `DeepSeek` has three learned pieces; `tokenisation` uses `token` and `isation`. The result is a mix of whole words, word pieces, punctuation and bytes, and it matches no dictionary.

A byte-level tokeniser can write anything it meets. The 1214 tokeniser is a **byte-level BPE** tokeniser: its base symbols are the 256 possible byte values rather than letters. Any UTF-8 text, from English to Chinese, an emoji or a malformed sequence, has a spelling in those symbols. The V3 report calls it a byte-level BPE tokeniser with an extended vocabulary of 128K tokens ([V3 report, §4.1](https://arxiv.org/html/2412.19437v2#S4.SS1)). There is no unknown-token entry: `unk_token` is null in [the tokeniser's settings](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer_config.json). The vocabulary of 128,000 base entries starts with the three special ids 0, 1 and 2, then the 256 single-byte entries at ids 3 to 258; the first merged entry, `Ġt`, is id 259 ([tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)). Every later id is a string of two or more bytes, or a special marker added on top.

### Byte-pair encoding in miniature

**Byte-pair encoding**, or BPE, is the procedure that builds such a vocabulary. In 2015, Rico Sennrich, Barry Haddow and Alexandra Birch adapted it from data compression to translation: start with a sequence of symbols, find the most frequent adjacent pair, replace every occurrence of that pair with a new symbol, and repeat ([Sennrich et al.](https://arxiv.org/abs/1508.07909)). Each replacement is a **merge**. The merges are recorded in order; together with the starting symbols, they define the tokeniser. The learned vocabulary is the starting symbols plus one new symbol per merge.

Figure 3.2 applies the procedure to a corpus of nine word instances: `token` four times, `tokens` three times, `tokenise` once and `tokeniser` once. It starts each word as its letters and never merges across a space. At the first count, four pairs tie at nine occurrences: `t o`, `o k`, `k e` and `e n`. The toy breaks a tie by taking the pair that starts earliest in this word list, which picks `t o`. That creates `to` in all nine instances. The next merge `to k` creates `tok`, then `tok e` creates `toke`, then `toke n` creates `token`. After four merges the corpus is `token` four times, `token s` three times, `tokenise` and `tokeniser`. The fifth merge joins `token s` in the three copies of `tokens`. The sixth has three pairs tied at two occurrences; the earliest, `token i`, wins, then `tokeni s`, then `tokenis e`. After eight merges, `token`, `tokens` and `tokenise` are one token each, and `tokeniser` is `tokenise` plus `r`, because no merge for that last pair has been learned. A ninth merge would finish the word.

![Figure 3.2. A toy byte-pair encoder, in three bands. The corpus band lists four words and their counts: token four times, tokens three times, tokenise once and tokeniser once, nine word instances in all. At left, a table lists the eight merges in order, with the pair, its count in the corpus and the new symbol: 1, t o, 9, to; 2, to k, 9, tok; 3, tok e, 9, toke; 4, toke n, 9, token; 5, token s, 3, tokens; 6, token i, 2, tokeni; 7, tokeni s, 2, tokenis; 8, tokenis e, 2, tokenise. At right, a ladder builds the word tokenise, with middle dots separating symbols: start t·o·k·e·n·i·s·e; after merge 1, to·k·e·n·i·s·e; after 2, tok·e·n·i·s·e; after 3, toke·n·i·s·e; after 4, token·i·s·e; after 6, tokeni·s·e; after 7, tokenis·e; after 8, tokenise; merge 5 does not change this word. The bottom band shows the four words after eight merges: token is one token, tokens is one token, tokenise is one token, and tokeniser is two tokens, tokenise and r. Notes say that ties go to the pair that starts earliest in the word list; that this toy starts from letters, with no end marker and no bytes; and that the 1214 tokeniser has 256 single-byte tokens and 127,741 merges. A top-right label says toy, not the DeepSeek tokeniser.](figures/03-2-toy-bpe.svg)

*Figure 3.2. A toy byte-pair encoder learns eight merges from four words and leaves tokeniser as tokenise plus r.*

Three simplifications make the toy hand-checkable. It starts from letters, not bytes; it has no end-of-word marker and no pre-tokeniser; and it stops at eight merges. Real BPE begins from bytes, pre-splits the text, and records far more merges: 127,741 in the 1214 tokeniser. Its merge list needs a computer, not the back of an envelope. The idea is the same at both scales: frequency chooses a pair, the pair becomes a symbol, and the order of merges is part of the model's interface to text.

Frequency makes a tokeniser fit the text it was built from. A string that recurs often earns a merge and becomes cheaper in tokens; a rare name splits into pieces. The vocabulary is not neutral: it reflects the languages, scripts and formatting of the corpus and the pre-tokenisation rules. Most entries in DeepSeek's base vocabulary consist of Latin letters or Chinese characters, a mixture that hints at the corpus and is counted in [chapter 17](17-data.md#the-tokeniser). No DeepSeek report gives the counts or corpus from which the merges were learned. The merge list is a record of the result, not a description of the training.

### What DeepSeek's tokeniser does

The tokeniser in the 1214 repository is a BPE tokeniser in the byte-level style that V3 describes. Its [`tokenizer.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json) holds a model of type `BPE` with a `vocab` dictionary of 128,000 entries and a list of 127,741 merges. Above those sit 1,280 added ids, numbered 128,000 to 129,279. The sum is 129,280, the same as `vocab_size` in [the model's `config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) and the number of rows in the embedding and the output head ([chapter 16](16-the-whole-model.md)). The added-token list in the file has 1,283 entries, three more than the added ids, because it also repeats the three base special tokens at ids 0, 1 and 2.

| What the 1214 tokeniser holds | Count | How it is counted |
|---|---|---|
| Base vocabulary entries | 128,000 | Ids 0 to 127,999 in `tokenizer.json` |
| Merges | 127,741 | Entries in the model's `merges` list |
| Added token ids | 1,280 | Ids 128,000 to 129,279 |
| **All token ids** | **129,280** | 128,000 + 1,280, matching `vocab_size` |
| Single-byte tokens | 256 | Ids 3 to 258 |

*In the code, from the pinned 1214 `tokenizer.json` and `config.json`; the total is calculated. The file's added-token list has 1,283 entries because it repeats the three base special tokens at ids 0 to 2.*

Ids 0, 1 and 2 are the beginning-of-sentence, end-of-sentence and padding tokens; `bos_token_id`, `eos_token_id` and `pad_token_id` in `config.json` name them. The added ids hold markers for chats, tools, thinking, images, search and more, along with numbered placeholders for future use; [chapter 22](22-what-the-model-reads-and-writes.md) explains their roles. The base vocabulary and the merges are the same in V4-Flash and V3.2-Exp as in 1214, while the added ids are not identical across the three ([chapter 17](17-data.md#the-tokeniser); [V4-Flash tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/tokenizer.json); [V3.2-Exp tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/194c67e12b1b0d6df0ef373ddcf215bc84027409/tokenizer.json)). V4 says it kept V3's tokeniser and added special tokens for context construction, leaving the vocabulary size at 128K ([V4 report, §4.1](https://arxiv.org/html/2606.19348v1#S4.SS1)). The added context tokens are why the total is 129,280 ids, a little above 128,000.

A **pre-tokeniser** cuts text before the merges run, so no merge crosses its cuts. In the 1214 file, the first rules isolate runs of up to three digits and runs of Chinese characters and Japanese kana; later rules separate words, punctuation and whitespace, keeping a leading space with the word that follows, before each piece becomes byte symbols ([tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json); [chapter 17](17-data.md#the-tokeniser)). That is why `1214` is split into `121` and `4` rather than one token, and why ` predicts` is a single token. It also means the same letters can be cut differently depending on what surrounds them, such as a leading space or a digit.

### IDs and embeddings

A token's id is a name, not a quantity. `Deep` is 53091 and `Se` is 4374 in the 1214 vocabulary; the numbers are the rows used for lookup, and nothing about 53091 says it is larger or closer to 4374. Neighbouring ids have no relation beyond where they happened to be placed in the vocabulary list. The id's only job is to point at one row of a table.

That table is the **embedding**. It has one row per id: 129,280 rows, each a list of 5,120 numbers. Row 53091 is the vector for `Deep`. The two dimensions are `vocab_size` and `hidden_size` in `config.json`; 129,280 × 5,120 = 661,913,600 numbers (calculated), the parameter count of the embedding ([chapter 16](16-the-whole-model.md)). The output head has the same shape and its own 661,913,600 numbers (calculated), because `tie_word_embeddings` is false. A **vector** here is just a list of numbers: 5,120 of them for one token in V4.1. The four numbers under each token in Figure 3.1 stand in for the 5,120; they are made up to show the shape, not read from the weights.

At the start of a pass, the network looks up one row for each input token. Later layers mix into that vector information from the tokens before it, and positions enter through the mechanism called rotary embeddings ([chapter 4](04-the-transformer.md)). The embedding row is the token's starting vector, not a finished meaning, and its numbers are learned rather than written: they begin as initial values and change as training lowers the loss. A 5,120-number vector cannot be read like a definition. Its job is to give the network a starting point from which the layers can compute the next-token scores.

### Logits and softmax

After the last layer has produced a vector for the final position, the output head turns it into 129,280 numbers, one for each vocabulary entry. These raw scores are called **logits**. A logit can be any real number: 2.3, −7.1 or 0. The largest logit belongs to the model's preferred next token, but logits do not add to 1 and need not be positive. A logit of 6.0 does not make a token six times as likely as a logit of 1.0; the conversion is not linear.

**Softmax** turns the logits into probabilities: raise *e* to each logit's power, then divide each result by the sum of all of them. The formula, with a temperature *T* for use later in the chapter, is this:

```text
Softmax, with temperature T
  z_i                           logit for vocabulary entry i
  p_i = exp(z_i ÷ T) ÷ Σ_j exp(z_j ÷ T)      over i, j = 1 … V
```

In the block, *i* and *j* run over the *V* = 129,280 vocabulary entries, *z*_i is the logit for entry *i*, *p*_i is its probability, `exp` is *e* raised to the power, `Σ` adds over all entries and *T* > 0 is the temperature. With *T* = 1 the formula is ordinary softmax. A smaller *T* divides the logits by a smaller number, widening their gaps and sharpening the distribution; a larger *T* narrows the gaps and flattens it. Only differences between logits matter: adding the same constant to every *z*_i multiplies every numerator and denominator by the same factor, which cancels. Implementations usually subtract the largest logit before exponentiating, which changes no probability and avoids overflow; the block leaves that step out.

Three toy candidates make the arithmetic concrete. Suppose the next token must be `mat`, `sofa` or `roof`, with logits 2.0, 1.0 and 0.0 at *T* = 1. Then exp(2.0) = 7.389, exp(1.0) = 2.718 and exp(0.0) = 1.000, with sum 11.107. Dividing gives 66.5%, 24.5% and 9.0% (calculated). The same step runs over all 129,280 entries in V4.1, not over three; nearly all those probabilities are very small, but none is structurally excluded. These logits are a made-up illustration, not a measurement of DeepSeek-V4.1.

| Candidate next token | Logit | exp(logit) | Probability |
|---|---|---|---|
| `mat` | 2.0 | 7.389 | 66.5% |
| `sofa` | 1.0 | 2.718 | 24.5% |
| `roof` | 0.0 | 1.000 | 9.0% |
| **All three** | | **11.107** | **100%** |

*Illustrative logits at T = 1. Probabilities are exp(logit) ÷ 11.107, rounded to one decimal place.*

### Training on the next token

To train, a text is tokenised and divided into positions. At each position the input is the prefix so far and the target is the token that actually comes next. For the sentence in Figure 3.1, the targets are `Se`, `ek`, `Ġpredicts`, `Ġthe`, `Ġnext`, `Ġtoken` and `.`, one for each of the first seven positions. The eighth position has no next token inside the sentence; in a longer document it would predict the first token after the full stop. The same eight tokens also serve as inputs, shifted by one place: the model at position *t* is asked to predict the token at position *t* + 1.

For each position, the model gives some probability *p* to the true token. The loss for that position is −log₂ *p* bits. A high probability costs little; a low probability costs a lot. If the true token has probability 1/2, the loss is 1 bit; at 1/4 it is 2 bits; at 1/1,000 it is 9.97 bits. The table collects a few cases.

| Probability given to the true token | Loss in bits |
|---|---|
| 1/2 | 1.000 |
| 1/4 | 2.000 |
| 1/10 | 3.322 |
| 1/100 | 6.644 |
| 1/1,000 | 9.966 |

*Calculated as −log₂ p. Bits are explained in the next section.*

The training loss for a text is the average of these values over its positions, and this average is the **cross-entropy** of the model on that text. Training lowers it by gradient descent: the loss depends on the weights through the whole network, and backpropagation gives each weight a direction that would lower it ([chapter 2](02-networks-that-learn.md)). The target is free. Every token of every training document supplies one, so the supply of examples is as large as the corpus.

There is one condition on the input: the prediction at position *t* must not see the token at position *t* + 1 or later. Otherwise the target would be visible in the input, and the cheapest way to lower the loss would be to copy it. A **causal mask** enforces the condition inside the network, so that the vector for a position depends only on itself and earlier positions ([chapter 4](04-the-transformer.md)). At the last position of a prompt, the prediction uses no target; its distribution is used for generation. During training, the model computes a prediction at every position in parallel and compares all of them with the shifted targets.

The same loss trains the model on more than words. A target can be a subword, a punctuation mark, a digit or a code symbol; all are entries in the vocabulary. Nothing in the objective mentions grammar, truth or helpfulness. It asks only that the true next token receive high probability.

### Bits per token, bits per byte, perplexity

The loss −log₂ *p* has units of **bits**. One bit is the information in a fair coin toss: a token given probability 1/2 costs one bit, and a token given probability 1/256 costs eight. Averaged over *N* tokens, the loss is the cross-entropy in bits per token. **Perplexity** is 2 raised to that average: a model at 2 bits per token has perplexity 2² = 4; at 6.64 bits it has about 100 (calculated). Perplexity names the number of equally likely choices that would produce the same average surprise. A model that chooses uniformly among four tokens has perplexity 4 and 2 bits per token. The quantity is standard in language modelling ([Jurafsky and Martin](https://web.stanford.edu/~jurafsky/slp3/)).

Perplexity and bits per token both depend on the tokeniser. A tokeniser with longer tokens produces fewer, larger units for the same text, so bits per token can rise even when the model predicts the text better. Text has a fixed number of bytes whatever the tokeniser. **Bits per byte**, or BPB, divides the total bits for a text by its number of UTF-8 bytes. The denominator is the same for two tokenisers, so a lower BPB means the model gave the actual text more probability, regardless of how it was cut. A model that gave every true byte probability 1/256 would score −log₂(1/256) = 8 bits per byte, the baseline of a uniform byte guess.

For a text of *N* tokens and *B* bytes, the quantities are:

```text
Cross-entropy, perplexity and bits per byte
  ℓ_t = −log₂ p(y_t | y_<t)                 bits for the token at position t
  L   = (1 ÷ N) · Σ_t ℓ_t                   bits per token
  PPL = 2^L                                 perplexity
  BPB = (Σ_t ℓ_t) ÷ B = L ÷ (B ÷ N)         bits per byte
```

In the block, *y*_t is the true token at position *t*, *y*_<t the tokens before it, *p*(*y*_t | *y*_<t) the probability the model gave that token, *N* the number of tokens, *B* the number of UTF-8 bytes in the original text, *L* the average bits per token, `PPL` the perplexity and `BPB` the bits per byte. The last equality says BPB is bits per token divided by bytes per token, *B* ÷ *N*. The block omits any weight decay or other training term that is not part of this loss; it is the model's prediction loss on one text.

A pair of toy tokenisers shows why the byte denominator matters. Both encode the same 12-byte text. Tokeniser A makes 3 tokens of 4 bytes each, at 2.4 bits per token; its total is 2.4 × 3 = 7.2 bits, or 0.60 bits per byte. Tokeniser B makes 6 tokens of 2 bytes each, at 1.5 bits per token; its total is 1.5 × 6 = 9.0 bits, or 0.75 bits per byte. B has the lower bits per token but the higher, worse BPB. A's higher bits per token reflect that each of its tokens carries more text, not that A predicts worse.

| Toy tokeniser | Tokens | Bytes per token | Bits per token | Total bits | Bits per byte |
|---|---|---|---|---|---|
| A | 3 | 4 | 2.4 | 7.2 | 0.60 |
| B | 6 | 2 | 1.5 | 9.0 | 0.75 |

*Illustrative values for the same 12-byte text. Total bits = tokens × bits per token; bits per byte = total bits ÷ 12.*

DeepSeek's V4.1 report uses this measure to compare its base models. It says it ran "perplexity tests" on dedicated internal corpora drawn from internal documentation, proprietary code and academic materials, and reports bits per byte in [Figure 6](https://arxiv.org/html/2609.19969v1#S4.F6) for DeepSeek-V4.1-Flash-Base, DeepSeek-V4-Flash-Base and DeepSeek-V4-Pro-Base on held-out sets; lower values are better, and V4.1-Flash-Base is lowest on all tasks ([V4.1 report, §4.3.2](https://arxiv.org/html/2609.19969v1#S4.SS3.SSS2)). The report does not print its formula or the byte-counting convention, and the internal sets are not released, so the comparison cannot be reproduced from the report alone. The definition above is the standard one used in this book.

### Writing one token at a time

Generation starts from the prompt's token ids. Those ids may include special markers for roles and tools, described in [chapter 22](22-what-the-model-reads-and-writes.md). The prompt is run through the network; at its last position the head produces 129,280 logits, softmax turns them into 129,280 probabilities, and a **decoding rule** chooses one id. Its token is appended to the text so far and the longer sequence is run again. Each new choice is conditional on every token before it, including the ones the model itself produced. Earlier tokens are not revised. Generation stops when the chosen id is the end-of-sentence token (id 1 in `config.json`) or a length limit is reached ([`generate`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/generate.py#L78)).

The simplest rule is **greedy decoding**: always take the highest-probability id. Another is **sampling**: draw one id at random, with each token's probability as its chance. Sampling can be reshaped by two common settings. **Temperature** divides every logit by *T* before softmax, as in the formula above. **Top-p**, also called nucleus sampling, sorts the tokens by probability, keeps the smallest set whose cumulative probability reaches *p*, discards the rest and renormalises the kept probabilities to sum to 1. A token outside the kept set cannot be drawn.

With the toy logits 2.0, 1.0 and 0.0, temperature 0.5 gives the scores 4.0, 2.0 and 0.0, and softmax gives 86.7%, 11.7% and 1.6% for `mat`, `sofa` and `roof`; temperature 2.0 gives 50.6%, 30.7% and 18.6% (calculated). With *T* = 1 and top-p 0.9, `mat` alone has 66.5%, which is below 90%, so `sofa` is added and the cumulative 91.0% passes the threshold; `roof` is dropped, and the kept two are renormalised to 73.1% and 26.9% (calculated). Temperature changes how sharply the probabilities are spread; top-p changes how many tokens remain eligible; both precede the draw. They do not change the trained weights. Figure 3.3 draws these three stages of one pass and the loop that appends each chosen token.

![Figure 3.3. Three panels across the top and a loop underneath, all with toy numbers. Panel 1, headed Logits to probabilities, sets the prompt The cat sat on the ___ and shows three candidate next tokens with their logits and a blue probability bar: mat 2.0 and 66.5%; sofa 1.0 and 24.5%; roof 0.0 and 9.0%. Below, exp(2.0) = 7.389, exp(1.0) = 2.718 and exp(0.0) = 1.000 sum to 11.107, and 66.5% = 7.389 ÷ 11.107. Panel 2, Temperature 0.5, divides each logit by 0.5 to give 4.0, 2.0 and 0.0, and softmax gives mat 86.7%, sofa 11.7% and roof 1.6%; a note says lower temperature sharpens and higher temperature flattens. Panel 3, Top-p 0.9, keeps the smallest set whose cumulative probability reaches 0.9: mat plus sofa is 91.0%, roof is dropped, and the kept two renormalise to mat 73.1% and sofa 26.9%. Under a rule headed The generation loop: one token per pass, with a note toy prompt and draw, four boxes form a cycle: 1, Prompt ids, with the toy prompt The cat sat on the; 2, Model run, with 129,280 logits for the next token; 3, Choose one token, with softmax at T, a top-p cut and a draw, here sofa; and 4, Append and repeat, which shows The cat sat on the sofa and sends the longer prefix back to step 2. Arrows are labelled run the model, scores to draw, append the token and next pass. Text in the centre says to stop at the end-of-sentence token (id 1) or at a length limit, and that each pass adds one token. A footer says the logits, probabilities, draw and prompt are toys, not DeepSeek output, and that temperature and top-p change the draw, not the trained weights; a second line says the vocabulary of 129,280 ids and the end-of-sentence id 1 are from the 1214 config.](figures/03-3-logits-to-chosen-token.svg)

*Figure 3.3. A toy next-token distribution, the temperature and top-p dials, and the loop that appends one token at a time.*

DeepSeek's report names both settings in its evaluation setup. Reasoning tasks use temperature 1.0 and top-p 1.0; code agents use temperature 1.0 and top-p 0.95; visual agent tasks also use 1.0 and 0.95 ([V4.1 report, §5.3.1](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS1)). At temperature 1.0 and top-p 1.0 the distribution is the raw softmax over all 129,280 tokens, so a sampled answer varies only with the random draw. These are settings for reported evaluations, not a claim that every request to the service uses them ([chapter 29](29-measuring-the-model.md) collects the evaluation configurations).

### What the next-token objective teaches

The objective is simple, but it touches every token. A pre-training run of 45 trillion tokens supplies one target per token, so the model sees an enormous number of small lessons ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). To lower the average loss across all of them, it must represent spelling, grammar, facts, arithmetic, code, tones and formats. Any regularity that helps predict the next token can lower the loss. This is why one objective can train a general language model, and why the same machinery is at the centre of every later chapter.

The distribution is also the interface the rest of the book uses. Prompts, tool calls and chains of reasoning are all token sequences ([chapter 22](22-what-the-model-reads-and-writes.md)); post-training changes the probabilities of particular continuations ([chapter 23](23-learning-from-rewards.md), [chapter 24](24-post-training-v41.md)); and decoding selects one path through the distribution. The embedding, the softmax and the cross-entropy loss are the fixed parts of that interface. The network between the embedding and the logits is the part that later chapters take apart and change.

The objective does not make a model truthful or helpful. A likely continuation can be false or harmful; pre-training raises the probability of text like its training data, not of text that is correct by some outside standard. The base models compared by bits per byte in the report have been through pre-training only; an assistant that answers a prompt has also been through post-training ([V4.1 report, §4.3.2](https://arxiv.org/html/2609.19969v1#S4.SS3.SSS2), [§5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)). Next-token prediction is enough to train a language model; it is not, by itself, enough to make an assistant.

For a hands-on version, Sebastian Raschka's [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) builds the tokeniser, embedding, loss and sampling in code, and Stanford's [CS336](https://cs336.stanford.edu) asks students to write a byte-level BPE tokeniser and a language model from scratch.

## The reader's check

Cut the sentence `tokens tokenise tokeniser tokens` into tokens with the toy merge list from Figure 3.2. You need:

- The toy corpus and its counts: `token` four times, `tokens` three times, `tokenise` once and `tokeniser` once.
- The eight merges, applied in this order to every occurrence of the pair among the current symbols: `t o` → `to`, `to k` → `tok`, `tok e` → `toke`, `toke n` → `token`, `token s` → `tokens`, `token i` → `tokeni`, `tokeni s` → `tokenis`, `tokenis e` → `tokenise`.
- The rule that the toy never merges across a space, and that ties in the corpus go to the pair that starts earliest in the word list. No further frequency count is needed here: the ordered list is enough.

Try it before reading on.

| Word in the sentence | After merges 1 to 4 | After merge 5 | After merge 6 | After merge 7 | After merge 8 | Tokens |
|---|---|---|---|---|---|---|
| `tokens` | `token s` | `tokens` | `tokens` | `tokens` | `tokens` | 1 |
| `tokenise` | `token i s e` | `token i s e` | `tokeni s e` | `tokenis e` | `tokenise` | 1 |
| `tokeniser` | `token i s e r` | `token i s e r` | `tokeni s e r` | `tokenis e r` | `tokenise r` | 2 |
| `tokens` | `token s` | `tokens` | `tokens` | `tokens` | `tokens` | 1 |
| **All** | | | | | | **5** |

*Toy merge list and symbols from Figure 3.2, not DeepSeek's tokeniser. Spaces inside a word cell separate symbols, not tokens.*

The first and last words become one token each after merge 5. `tokenise` becomes one token at merge 8. `tokeniser` stops as `tokenise` plus `r`, because the list has no merge for that pair. The sentence therefore has **5 tokens**: `tokens`, `tokenise`, `tokenise`, `r` and `tokens`. It has 29 letters, so this toy averages 29 ÷ 5 = 5.8 letters per token. The count is a property of the merge list, not a fact about English: a different list would cut the same sentence differently.

**A second check.** Score the three-token text `the cat sat`. You need: the text has 11 UTF-8 bytes and is cut into 3 tokens, `the`, ` cat` and ` sat` (the spaces belong to the last two tokens); the model gives the true tokens probabilities 1/2, 1/4 and 1/8.

Work out the total bits, the average bits per token, the perplexity and the bits per byte. Then compare with a character-level tokeniser that gives each of the 11 true bytes probability 1/2.

| Token | Bytes | Probability | Loss in bits |
|---|---|---|---|
| `the` | 3 | 1/2 | 1.000 |
| ` cat` | 4 | 1/4 | 2.000 |
| ` sat` | 4 | 1/8 | 3.000 |
| **All** | **11** | | **6.000** |

*Illustrative probabilities, not a model's output. Loss is −log₂ p; bytes are UTF-8 bytes.*

The total is 1 + 2 + 3 = 6 bits, so the average is 6 ÷ 3 = 2 bits per token and the perplexity is 2² = 4. Bits per byte is 6 ÷ 11 = **0.545 bits per byte** (0.5455 to four places). The character-level model gives 11 bytes one bit each: 11 bits in total, 11 ÷ 11 = 1 bit per byte and perplexity 2 per character. The word-token model has the higher bits per token (2 against 1) and the lower, better bits per byte (0.545 against 1.000). Only the second comparison is like for like across the two tokenisers. A uniform byte guess would score 8 bits per byte; both toy models do better.

## What this chapter leaves out

- **The network that mixes context.** A token vector passes through 40 layers before the head scores the next token; this chapter treats that stack as a box. [Chapter 4](04-the-transformer.md) derives attention, the causal mask that hides later tokens, rotary positions, normalisation and the KV cache. Later chapters open the actual V4.1 layers.
- **How DeepSeek chose its vocabulary and merges.** The released `tokenizer.json` lists 128,000 base entries, 127,741 merges and 1,280 added ids, but it does not record the corpus or counts the merges were learned from, and the reports do not give them. The script mix of the entries only hints at the corpus ([chapter 17](17-data.md#the-tokeniser)). The eight-merge toy in Figure 3.2 is invented for hand calculation, not a fragment of DeepSeek's list.
- **The rest of training.** One token's loss, averaged over positions, is the objective used in pre-training, but a real run averages over batches, sequences and documents, masks positions, uses an optimiser and lasts 45 trillion tokens ([chapter 6](06-training-on-many-machines.md), [chapter 18](18-optimisers.md), [chapter 21](21-the-pre-training-run.md)). Post-training, including supervised fine-tuning, reinforcement learning and distillation, changes the distribution further and is the subject of [chapter 23](23-learning-from-rewards.md) and [chapter 24](24-post-training-v41.md).
- **Decoding beyond two dials.** Temperature and top-p are shown as the usual ways to reshape or truncate a distribution before a draw. Greedy search, beam search, top-k, repetition penalties, forced tokens, seeds and speculative drafting are omitted; [chapter 28](28-dspark-drafting-ahead.md) covers one speculative method. The report's evaluation settings are not a full account of a serving system's policy ([chapter 29](29-measuring-the-model.md)).
- **What bits per byte can and cannot say.** The measure is prediction on a particular text, not truthfulness or usefulness. Its value depends on the corpus, and the report's internal evaluation sets are not released, so its Figure 6 comparison cannot be reproduced from the report alone ([V4.1 report, §4.3.2](https://arxiv.org/html/2609.19969v1#S4.SS3.SSS2)). Perplexity is per token and not comparable across tokenisers; bits per byte is the cross-tokeniser form. Benchmark scores are [chapter 29](29-measuring-the-model.md)'s subject.

## Next

Figure 3.1 ends with a starting vector, not an answer. The next step is the stack that mixes the vectors of earlier tokens into each position before the head scores 129,280 candidates. [Chapter 4](04-the-transformer.md) opens it: queries, keys and values, the causal mask previewed here, rotary positions, normalisation and the KV cache.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §4.2.2, §4.3.2, §5.1, §5.3.1, Figure 6 | 45 trillion pre-training tokens, base-model bits per byte, post-training, evaluation decoding settings | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §4.1 | V3 tokeniser kept, added context tokens, 128K estimate | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §4.1 | Byte-level BPE tokeniser, 128K vocabulary | `deepseek2024v3` |
| [DeepSeek-V4.1-Flash-1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), `tokenizer.json`, `tokenizer_config.json`, `config.json`, `inference/generate.py` | Token strings and ids, vocabulary and merge counts, added tokens, special ids, embedding shape, stop token | `deepseek2026v41flash1214` |
| [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), tokenizer.json | Same base vocabulary and merges | `deepseek2026v4flash` |
| [V3.2-Exp repository](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp), tokenizer.json | Same base vocabulary and merges | `deepseek2025v32exp` |
| [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) | Teaching reference for tokenisation, next-token training, cross-entropy and sampling | `raschka2024llm` |
| [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) | Teaching reference for tokens, embeddings and language-model evaluation | `jurafsky2026slp3` |
| [Stanford CS336](https://cs336.stanford.edu) | Teaching reference for a byte-level BPE tokeniser and a language model from scratch | `hashimoto2026cs336` |
| [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) | BPE adapted to subword units | `sennrich2015bpe` |
