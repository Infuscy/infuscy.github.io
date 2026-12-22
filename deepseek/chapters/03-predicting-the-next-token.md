# 3. Predicting the next token

*Part I, Foundations. First draft, 22 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

A language model does one thing: it reads a text and guesses what comes next. This chapter shows how text becomes numbers, how a guess is made and scored, and how guessing again and again turns into writing. The examples are real. They come from the files of DeepSeek-V4.1-Flash-1214.

**Can you skip this chapter?** Yes, if you can answer these three questions:

1. Why does the word *teapot* become three pieces for V4.1, when *thinking* stays whole? ([Cutting text into tokens](#cutting-text-into-tokens))
2. The right token had a probability of 25%. How large is the loss, in bits? ([How good was the guess?](#how-good-was-the-guess))
3. What changes when the temperature is raised from 1 to 2? ([Writing, one token at a time](#writing-one-token-at-a-time))

## The problem

The network of [chapter 2](02-networks-that-learn.md) learned from examples with known answers. Somebody has to supply these answers, and nobody could do that for trillions of examples. But text supplies its own. Cover the end of a sentence, and the sentence itself holds the right answer. So every position in every text is an example, and no one has to label anything.

Guessing the next word sounds like a parlour game. It isn't, because of what it takes to guess well:

- *The capital of France is* takes a fact.
- *17 × 24 =* takes arithmetic.
- *She turned the key, and the door* takes some idea of how the world works.

Nobody tells the model to learn facts or arithmetic. It picks them up because they make its guesses better. That's why this one task is enough to train a model on almost anything that's written down.

Three questions remain. How does text become numbers? What does a guess look like, and how is it scored? And how does a model that only guesses the next piece write a whole answer?

## How it works

The first two parts turn text into numbers, as Figure 3.1 shows for one sentence. The next two turn the network's output into a guess, and score it. The last one lets the model write.

![Figure 3.1. Four rows, joined by arrows. The first holds the sentence The dormouse yawned and fell asleep. The second cuts it into 10 tokens: The, dorm, ouse, ya, wn, ed, and, fell, asleep and the full stop. The words and, fell and asleep are one token each, with the space in front of them. Dormouse takes two tokens and yawned takes three. The third row gives each token's number in the vocabulary, from 671 for The to 16 for the full stop. The fourth row shows the first 12 of the 5,120 numbers in each token's vector as a column of coloured cells, blue for positive and orange for negative. No two columns are alike. The tokens, numbers and colours are real, taken from the files of 1214.](figures/03-1-from-text-to-vectors.svg)

*Figure 3.1. One sentence as text, as tokens, as IDs and as vectors. Tokens, IDs and colours are 1214's own.*

### Cutting text into tokens

A model could read letter by letter. Then texts would be very long, and it would need a step for every letter. It could also read word by word. But the list of words never ends, with all the names, typing errors and languages. So models use pieces in between, called **tokens**. A frequent word is one token. A rare one is put together from several.

The list of all tokens is the **vocabulary**, and each token's number in it is its **ID**. In Figure 3.1, *fell* and *asleep* are one token each, with the space in front of them included. *Dormouse* is rarer, so it becomes `␣dorm` and `ouse`, where ␣ stands for the space. *Yawned* takes three tokens.

The vocabulary comes from a simple method called **byte-pair encoding**, or BPE. It begins with single characters, and looks through a large collection of text for the two that stand side by side most often. These become a new token. Then it looks again, now with the new token in the list, and so on. In this way it can represent "an open vocabulary through a fixed-size vocabulary of variable-length character sequences" ([Sennrich et al.](https://arxiv.org/abs/1508.07909)).

Each of these joins is a rule, called a **merge**. V4.1's list has 127,741 of them, in the order in which they were found ([file](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)). The first joins a space and `t`. The third joins `i` and `n`, and the 30th joins `in` and `g`. To cut a new word, the tokeniser starts from single characters and applies the rules, always the earliest one that fits, until none does. The same text is always cut in the same way.

The characters are really bytes, the units in which a computer stores text. An English letter is one byte, and a Chinese character usually three. So every text in every language can be cut, down to single bytes if need be. [Chapter 17](17-data.md) describes the rest of V4.1's tokeniser.

Three habits of a language model come from its tokens:

- **It doesn't see letters.** To the model, `␣thinking` is just number 6,892. How a word is spelled has to be learned like any other fact.
- **It counts in tokens.** Prices, limits and speeds are all given in tokens. *Alice's Adventures in Wonderland* has 1.36 tokens for each word, so four tokens make about three words of English (calculated).
- **Spaces matter.** `␣cat` and `cat` are two different tokens.

### From tokens to vectors

An ID is only a name. `␣cat` is number 7,539 and `␣father` is 6,369, but that doesn't make a cat larger than a father. So the first thing the network does with an ID is to look it up in a table. V4.1's **word table** has a row for each of its 129,280 IDs, and each row holds 5,120 numbers. This row is the token's vector. The usual name for it is an **embedding**.

The numbers in the table are weights like any others. They start out random, and training moves them, along with the rest. Tokens that are used alike are moved alike, and so they end up with similar vectors.

Figure 3.2 shows this with real rows of 1214's table. It measures how alike two vectors are by their **cosine similarity**. That's their dot product after both are scaled to a length of 1. It's 1 if they point the same way, and about 0 if they have nothing in common. Words of the same group reach 0.53 on average, and words of different groups 0.18. Days are closer to months than to fruit. Nobody told the model what a day is. It follows from the company that these words keep.

![Figure 3.2. A square grid that compares 24 words, four days, four months, four colours, four kinds of fruit, four family members and four numbers. Dark cells mean that two words have similar vectors. Six dark blocks stand out along the diagonal, one for each group, and the days and months are also a little darker where they meet. Bars beside the grid give averages of the cosine similarity: 0.53 within a group, 0.18 between different groups, 0.32 between days and months, and 0.11 between days and fruit.](figures/03-2-words-that-are-alike.svg)

*Figure 3.2. How alike the vectors of 24 words are. Calculated from the word table of 1214.*

This is what makes a network strong. Whatever it learns about `␣Tuesday` also holds, in part, for `␣Thursday`, because its layers get similar numbers to work with.

### From a vector to a guess

Between the word table and the guess lie the network's 40 layers. [Chapter 4](04-the-transformer.md) opens them up. Here it's enough to know what comes out: for each token of the text, a vector of 5,120 numbers that says what should come next.

A guess isn't one token. It's a probability for each of the 129,280. To find them, the network compares its vector with a second table of the same size, the **output head**. It takes the dot product of the vector with every row. The better a row fits, the higher the score of its token. This score is called a **logit**.

Logits can be any numbers, also negative ones. **Softmax** turns them into probabilities:

```text
probability of a token = e^(its logit) / sum of e^(logit) over all tokens
```

The number e is about 2.718. Raising it to a power makes every value positive, and dividing by the sum makes them add up to 1. Only differences count. If one logit is 1 higher than another, its token is 2.718 times as likely.

### How good was the guess?

The simplest model of language only counts. Take the first eleven chapters of [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11), cut into 33,086 of V4.1's tokens. The token `␣said` occurs 406 times. In 184 cases `␣the` comes next, and in 103 cases `␣Alice` does. So after `␣said`, a counting model gives `␣the` a probability of 45% and `␣Alice` 25%.

Now it reads `␣said`, and the next token really is `␣Alice`. How bad was a guess of 25%? A language model's loss is its **surprise**:

```text
surprise in bits = −log₂(probability it gave to the token that came)
```

A probability of 1/2 is a surprise of 1 bit, 1/4 is 2 bits and 1/8 is 3 bits. Every halving adds one. So `␣Alice` was a surprise of 2 bits here. If the model had been certain, and right, it would have been 0. A model that knows nothing and gives all 129,280 tokens the same chance is surprised by 17 bits every time (calculated).

The loss is the average surprise over all tokens. It's also called **cross-entropy**. Training takes the natural logarithm instead of log₂. That makes every surprise 0.69 times as large, and changes nothing else. The slopes are then simple. For the logit of the token that came, the slope is its probability − 1. For every other token, it's just the probability. So a step of training raises the logit of the right token, the more so the less likely it seemed. It lowers all others, the likeliest most.

There's one problem with an average per token. A model with longer tokens makes fewer guesses, but harder ones, so two models with different vocabularies can't be compared. The remedy is to add up all surprises, and divide by the length of the text in bytes. The result is **bits per byte**.

Trained on the first eleven chapters, the counting model needs 1.9 bits per byte for the twelfth. For that, it keeps a small share of its probability for pairs it has never seen (calculated). DeepSeek uses the same measure to compare its base models. V4.1's needs 0.43 bits per byte for academic texts that it hasn't seen ([V4.1 report, Figure 6](https://arxiv.org/html/2609.19969v1#S4.F6)). The texts differ, so this isn't a race. But it shows how much there is to gain.

Counting can't get there, because it runs out of examples. Of the single tokens in the twelfth chapter, 93% had occurred in the first eleven. Of the pairs, 58% had. Of the runs of three, it was 26%, and of the runs of five only 4% (calculated). A longer text before the guess helps a reader, but a counting model has never seen that text. A network gets around this with its vectors. A sentence it has never seen can still be similar to thousands that it has.

### Writing, one token at a time

To write, the model guesses the next token, and one token is chosen. It's added to the text, and the model reads on from there. This repeats until the token that's chosen is a special one, which marks the end of the answer. Whole programs are written in this way.

Which token should be chosen? Always taking the likeliest one is called **greedy** decoding. It gives the same answer every time, and it can get stuck in repetition. The usual way is **sampling**, a draw at random. A token with a probability of 25% is drawn in one case out of four.

Two settings change the draw:

- **Temperature.** All logits are divided by this number before the softmax. Below 1, the likely tokens become likelier still. Above 1, the unlikely ones gain. At 1, the probabilities stay as the model gave them. Figure 3.3 shows it for the token after `␣said`.
- **Top-p.** Only the likeliest tokens stay in the draw, as many as it takes for their probabilities to reach *p* together. With a *p* of 0.8, four tokens stay after `␣said`: `␣the`, `␣Alice`, `␣to` and the comma, with 85% between them (calculated).

![Figure 3.3. Three bar charts of the probabilities for the token after said. At temperature 1 they are the shares counted in the book: the 45%, Alice 25%, to 9%, a comma 5%, this 1% and all others together 14%. At temperature 0.5 the likely tokens gain: the rises to 73% and Alice stays at 23%, while all others together fall below 1%. At temperature 2 the chart is flatter: the falls to 18% and all others together rise to 51%.](figures/03-3-temperature.svg)

*Figure 3.3. The probabilities of the next token at three temperatures. Calculated from counts in the first eleven chapters of Alice.*

For 1214, DeepSeek recommends a temperature of 1.0 and a top-p of 1.0 ([card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md?plain=1)). So its probabilities are used as they are.

Two things about this loop shape the rest of the book:

- **Every new token depends on all tokens before it.** Working them all out again each time would be a great waste. So the model keeps notes on what it has read, the KV cache. [Chapter 4](04-the-transformer.md) explains it, and Part II is about making it small.
- **The tokens come one after another.** The next guess can't begin before the last token is chosen. [Chapter 28](28-dspark-drafting-ahead.md) shows how V4.1 still writes several at once.

To go further, *Speech and Language Processing* treats tokens, counting models and word vectors in its chapters 2, 3 and 5 ([book](https://web.stanford.edu/~jurafsky/slp3/)). [Raschka's book](https://www.manning.com/books/build-a-large-language-model-from-scratch) builds a small language model step by step, and in the first assignment of [Stanford's course](https://cs336.stanford.edu), students write a tokeniser and a model themselves.

## Where V4.1 uses this

| Idea | In V4.1 | Chapter |
|---|---|---|
| Tokens | 129,280 IDs, with a list of merges kept from V3 | [17](17-data.md) |
| Word table and output head | Two tables of 662 million weights each | [16](16-the-whole-model.md) |
| Runs of tokens | Looked up in two very large tables, called Engram | [14](14-engram.md) |
| Surprise | The loss over 45 trillion tokens | [21](21-the-pre-training-run.md) |
| Bits per byte | One of the ways in which its base models are compared | [21](21-the-pre-training-run.md) |
| Special tokens | They mark who is speaking, and when an answer ends | [22](22-what-the-model-reads-and-writes.md) |
| Sampling | A small second network drafts several tokens ahead | [28](28-dspark-drafting-ahead.md) |

## The reader's check

This check cuts a word into tokens in the way that V4.1 does.

You need:

- the word *teapot* with a space in front of it, written ␣teapot
- the merges from V4.1's list that could apply, each with its place in the list:

| Place | Joins | Into |
|---|---|---|
| 1 | ␣ and t | ␣t |
| 89 | o and t | ot |
| 334 | t and e | te |
| 372 | a and p | ap |
| 565 | ␣t and e | ␣te |
| 4,011 | p and o | po |
| 14,873 | ␣te and a | ␣tea |
| 17,586 | e and a | ea |
| 25,602 | p and ot | pot |
| 66,397 | ap and o | apo |
| 88,834 | te and a | tea |

Start with seven single characters. Always apply the merge that stands first in the list, among those whose two parts stand side by side. Which tokens are left?

Try it before reading on.

1. Merge 1 joins the space and the first *t*: ␣t e a p o t.
2. Merge 89 joins the last two characters: ␣t e a p ot.
3. Merge 334 would need a *t* followed by an *e*, but that *t* is now part of ␣t. The next that fits is 372: ␣t e ap ot.
4. Merge 565 follows: ␣te ap ot.
5. Every merge that's left needs an *a*, a *p* or an *o* on its own, and all three are taken.

So V4.1 reads ␣te, ap and ot. It cuts straight across *tea* and *pot*, because the merge of *a* and *p* stands so early in the list. The model has to learn what those three pieces mean together.

**A second check.** After `␣said`, how many bits per byte does the counting model need for `␣the`, and how many for `␣Alice`? The surprises are −log₂(184 ÷ 406) = 1.14 bits and −log₂(103 ÷ 406) = 1.98 bits. With their spaces, the tokens are 4 and 6 bytes long. That makes 0.29 and 0.33 bits per byte. `␣Alice` is the bigger surprise, but it also covers more text.

## Next

[Chapter 4](04-the-transformer.md) opens the part that this chapter left closed: the layers that turn a row of word vectors into a good guess.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) | Byte-pair encoding | `sennrich2015bpe` |
| [Speech and Language Processing (3rd edition draft)](https://web.stanford.edu/~jurafsky/slp3/) | Tokens, counting models and word vectors in more depth | `jurafsky2026slp3` |
| [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) | A small language model, built step by step | `raschka2024llm` |
| [CS336: Language Modeling from Scratch (Spring 2026)](https://cs336.stanford.edu) | Exercises on tokenisers and small models | `hashimoto2026cs336` |
| [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11) | The text behind the counting model | `carroll1865alice` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), Figure 6 | Bits per byte of V4.1's base model | `deepseek2026v41` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | The tokens, the merges, the word table and the advice on sampling | `deepseek2026v41flash1214` |
