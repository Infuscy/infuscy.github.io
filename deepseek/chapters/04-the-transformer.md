# 4. The Transformer

*Part I, Foundations. First draft, 22 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

V4.1 is a **Transformer**, a network made of many layers of the same kind. This chapter opens one of them, and explains each part in the version that DeepSeek-V4.1-Flash-1214 uses. It ends with the notes that a model keeps while it reads. Making these notes smaller is the subject of Part II.

**Can you skip this chapter?** Yes, if you can answer these three questions:

1. How does a token find the earlier tokens that matter to it, and what does it take from them? ([Looking back](#looking-back))
2. Two tokens move 1,000 places further along in a text. Why does the score between them stay the same? ([Where a token stands](#where-a-token-stands))
3. What does a model have to keep of each token it has read, and what can it throw away? ([What can be kept](#what-can-be-kept))

## The problem

*The cat yawned and the dormouse yawned.* V4.1 reads this as 13 tokens, because it cuts *yawned* into three pieces and *dormouse* into two ([chapter 3](03-predicting-the-next-token.md)). Each token starts as a row of the word table. The row of `␣ya`, where ␣ stands for the space, is the same in both places, whoever yawns. It says what this token is like in general, and nothing about the text around it.

To guess what comes next, the model has to put that text to use. This raises four questions:

- **Which tokens matter?** `wn` makes no sense without the `␣ya` before it. In a long text, the token that matters can stand thousands of places back.
- **What should be taken from them?** A vector of 5,120 numbers holds many things, and only some of them help.
- **In which order do they stand?** *The dog bit the man* and *The man bit the dog* are made of the same words.
- **How do many steps add up?** One look back isn't enough. V4.1 has 40 layers, and none of them may spoil what the others have found.

The leading networks before 2017 read one word after the other, and each step built on the one before. So the steps of a text couldn't be worked out at the same time, which made training slow ([Vaswani et al., §1](https://arxiv.org/html/1706.03762v7#S1)). The Transformer was published in that year, for translation. It lets each token look directly at the others, however far away they are, and works on all tokens at once.

## How it works

A layer does two things for each token, called its two **sublayers**. The first is **attention**, which collects information from other tokens. The second is a **feed-forward network**, which works on each token alone. Figure 4.1 shows both, with the chapters that take each part further.

![Figure 4.1. A thick line runs from left to right: the vector of one token, 5,120 numbers. Two sublayers branch off below it, and each one's result is added back to the line at a plus sign. The first is attention. The vector goes through RMSNorm and becomes a query, a key and a value, with the token's position added by RoPE. The key and value are stored in the KV cache. The query is compared with the keys of the tokens before it, softmax gives weights, and the values are collected and the heads joined. The second is the feed-forward network, which works on this token alone: RMSNorm, then SwiGLU. Labels name the chapters that change each part: chapter 13 for the line, which becomes four copies, chapters 7 to 11 for the KV cache, and chapter 12 for the feed-forward network, which becomes 384 small networks, of which each token uses 6, and one that all tokens share.](figures/04-1-one-layer.svg)

*Figure 4.1. One layer of a Transformer. Black labels name the chapters that change a part.*

### Looking back

For attention, each token makes three vectors from its own. Each is made with a matrix of its own:

- The **query** says what this token is looking for.
- The **key** says what it can be found by.
- The **value** is what it hands over to a token that finds it.

A token compares its query with the key of every token before it, and also with its own key. The comparison is a dot product ([chapter 2](02-networks-that-learn.md)): the better the two fit, the higher the score. Softmax turns the scores into weights that add up to 1 ([chapter 3](03-predicting-the-next-token.md)). The result is the sum of all values, each multiplied by its weight:

```text
score  = (query · key) / √(how many numbers a key has)
weight = softmax over all scores
result = sum of weight × value
```

Here is how `ouse` could look back at three tokens, with example numbers. Its query is (1, 2, 0, 1):

| Token | Its key | Dot product | Score | Weight |
|---|---|---|---|---|
| `␣the` | (0, 0, 3, 0) | 0 | 0 | 9% |
| `␣dorm` | (0, 2, 1, 0) | 4 | 2 | 67% |
| `ouse` | (2, 0, 1, 0) | 2 | 1 | 24% |

Two thirds of what `ouse` collects come from `␣dorm`. After this step, its vector doesn't just stand for four letters. It can stand for the whole animal, and the next layer works with that. Nobody writes these queries and keys by hand. The three matrices are weights, and training sets them like all others.

Why the division? A dot product adds up as many products as a key has numbers. In V4.1 that's 512, so the scores would lie far apart, and softmax would give almost everything to the highest one. For random queries and 128 random keys, the highest score typically gets 99.6% of the weight without the division, and 6% with it (medians of a simulation). When one token has everything, small changes no longer make a difference, and training gets no slopes to work with ([§3.2.1](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1)).

### No looking ahead

A token may look at itself and at the tokens before it, but not at those after it. The reason is training. There, all tokens of a text go through the network at once, and each one has to guess the next. If it could see the next one, it would only learn to copy. So the scores of all later tokens are set to minus infinity, and softmax gives them a weight of 0. This is the **causal mask**.

The first Transformer had both kinds of attention. Its **encoder** read the sentence that was to be translated, and every token saw every other. Its **decoder** wrote the translation, and looked back only ([§3.2.3](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS3)). A language model needs only the second kind. V4.1's report also calls the two halves of its network encoder and decoder, but in V4.1 both look back only ([chapter 9](09-reading-with-half-the-network.md)).

### Many heads

One set of weights can only follow one question at a time. So attention runs several times side by side, in **heads**. Each head has queries, keys and values of its own. At the end, the results of all heads are laid next to each other, and a last matrix turns them into one change for the token's vector. The first Transformer had 8 heads ([§3.2.2](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS2)). V4.1 has 64 in each layer ([V4.1 report, §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)).

What do heads look for? For 1214's first layer, this can be worked out from the published weights, by following its [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L766-L792). Figure 4.2 shows three of the 64 heads.

![Figure 4.2. Three triangular grids for the sentence The cat yawned and the dormouse yawned. Each row is one of its 13 tokens, after a start mark, and each cell shows how much of the head's weight goes to one earlier token. Later tokens are not visible. Head 45 has one dark cell in every row, just left of the diagonal: the token before. Head 38 has dark cells only for tokens that continue a word: wn looks at ya with 75%, ed at wn with 90% and ouse at dorm with 85%. Its other rows are pale. Head 48 mostly looks at the token itself and the start, until yawned comes a second time. Then ya, wn and ed look back at their first copies, with 87%, 79% and 60%.](figures/04-2-three-heads.svg)

*Figure 4.2. Three heads of 1214's first layer, counted from 0. Calculated from the released weights.*

Nobody gave these heads their jobs, and they keep them in longer texts. The averages here are for ten passages from [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11), 1,190 tokens in all (calculated):

- **Head 45 looks at the token before.** That token gets 91% of its weight.
- **Head 38 joins the pieces of a word.** If a token continues a word, the piece before it gets 78%. If it starts a word, the token before gets only 14%.
- **Head 48 finds earlier copies.** If the same token has come before, its copies get 41%. The figure shows that it isn't strict about this. For `␣the`, it looks at `The`.

Some of head 38's rows are pale. When there's nothing to join, it leaves much of its weight unused, which V4.1 makes possible with a small addition to softmax ([chapter 8](08-fewer-entries.md#the-sink)).

These are simple jobs, as the first layer has only the rows of the word table to go by. Later layers work with what the earlier ones have collected, so their heads can look for more than a matching token.

### Where a token stands

So far, order doesn't count. The weights depend only on queries and keys, and a sum is the same in any order. If the earlier tokens were shuffled, the last one would collect exactly the same.

The first Transformer added a pattern of numbers to each word's vector, a different one for every position ([§3.5](https://arxiv.org/html/1706.03762v7#S3.SS5)). V4.1 uses **rotary position embedding**, or **RoPE** ([Su et al., §3.2.2](https://arxiv.org/html/2104.09864v5#S3.SS2.SSS2)). It takes the numbers of a query or key in pairs, and treats each pair as an arrow on a sheet of paper. Then it turns the arrow, by an angle that grows with the token's position.

This works because of the dot product. For two arrows, it depends on their lengths and on the angle between them. If both are turned by the same angle, nothing changes. So when two tokens move 1,000 places further along together, the score between them stays the same. Only the distance between them counts, as the left half of Figure 4.3 shows.

![Figure 4.3. Left: two dials with two arrows each, a key in orange and a query in blue. Every position turns an arrow by 25 degrees. In the first dial, the key stands at position 2 and the query at position 5. In the second, both stand seven places further on, at positions 9 and 12. The arrows point elsewhere, but the angle between them is 75 degrees in both. Right: four curves show what a pair of numbers adds to the score, for distances from 0 to 128 tokens. Pair 1 swings between plus and minus every 6.3 tokens, pair 9 every 62.8, pair 17 falls slowly, with a full circle in 628 tokens, and pair 25 stays almost flat, with a full circle in 6,283.](figures/04-3-rotary-positions.svg)

*Figure 4.3. Rotary positions: the same distance, and fast and slow pairs. Calculated for the 32 pairs of V4.1's first two layers, which have only a window.*

One speed isn't enough. A fast arrow is back where it started after a few tokens, so it can't tell near from far. A slow arrow hardly moves from one token to the next. So each pair has a speed of its own, like the hands of a clock:

```text
angle of pair i at position p = p / 10,000^((i − 1) / 32)        in radians, for i = 1 to 32
```

With this base of 10,000, the fastest pair makes a full circle in 6.3 tokens, the slowest in 47,000 (calculated). V4.1 uses it in its first two layers, and a larger base in the other 38 ([chapter 8](08-fewer-entries.md#positions-up-to-a-million-tokens)). It turns only 64 of the 512 numbers this way. The others are compared without regard to position ([chapter 7](07-smaller-entries.md)).

### Working on each token alone

Attention collects, but it can only add up what other tokens hand over. The feed-forward network does something with it. In the first Transformer, it was a network like the one in [chapter 2](02-networks-that-learn.md). One matrix widens the vector from 512 to 2,048 numbers, then comes the bend, and a second matrix brings it back to 512 ([§3.3](https://arxiv.org/html/1706.03762v7#S3.SS3)).

V4.1 uses a relative of it, called **SwiGLU**, with a smoother bend, **SiLU**. It has two matrices on the way in. The result of the first goes through the bend, and then multiplies the result of the second, number by number:

```text
change  = C · (SiLU(A · x) ⊙ (B · x))
SiLU(z) = z / (1 + e^(−z))

x        the token's vector
A, B     two matrices that change its length
C        a matrix that changes it back
⊙        multiplies two vectors number by number
```

So every unit has a gate. Matrix A decides how far it opens, and matrix B what goes through. The gate itself is almost the ReLU of chapter 2. For a sum of 5, SiLU gives 4.97, and for −5 it gives −0.03. But in between it follows a curve without a corner. With ReLU, a unit whose sum is below zero gets no slope at all, and stops learning from that example. With SiLU, a little gets through.

Why does a gate help? Noam Shazeer, who tried several kinds in 2020, kept the number of weights the same and found better predictions ([§2](https://arxiv.org/html/2002.05202v1#S2), [§4](https://arxiv.org/html/2002.05202v1#S4)). The paper gives no reason: "we attribute their success, as all else, to divine benevolence".

Most of a Transformer's weights sit in these networks. In DeepSeek-V1 67B, a model from 2023, they hold 78% of each layer's weights (calculated). That makes them the first place to look for savings. [Chapter 12](12-experts.md) shows how V4.1 replaces each one with hundreds of smaller networks, and runs only a few of them for each token. In most models, A and B make the vector longer. In V4.1's small networks they make it shorter, 2,304 numbers instead of 5,120.

### Adding, not replacing

How can 80 sublayers work one after the other without spoiling each other's results? No sublayer replaces the token's vector. Each one reads it, first scaled by a step called **RMSNorm**, and works out a change. The change is added:

```text
x = x + attention(RMSNorm(x))
x = x + feed-forward(RMSNorm(x))
```

The vector that runs through all layers in this way is the **residual stream**. If a layer has nothing to say about a token, it can add almost nothing. What earlier layers wrote stays there.

This also solves a problem from [chapter 2](02-networks-that-learn.md). A slope that has to pass through every layer can shrink to nothing. If each of 80 sublayers halved it, less than 10⁻²⁴ of it would arrive at the first (calculated). But a sum passes its slope on to both of its parts, unchanged. So the slope can run straight down the stream, from the last layer to the first, and each sublayer only adds its own part to it. [Chapter 13](13-the-residual-stream.md) shows what V4.1 changed here, and how that went wrong at first.

There's one side effect. After many additions, the numbers in the stream can be of any size. That's what RMSNorm is for ([Zhang and Sennrich, §4](https://arxiv.org/html/1910.07467v1#S4)):

```text
RMSNorm(x) = g ⊙ x / √(average of the squares of x)
```

It divides a vector by the typical size of its numbers. Take (1, −7, 7, 1). The squares are 1, 49, 49 and 1. Their average is 25, and its root is 5, so the result is (0.2, −1.4, 1.4, 0.2). A learned weight for each number, g, then makes some of them count more than others. In this way every sublayer gets numbers of the size it was trained for.

The first Transformer had a similar norm, but after each addition, in the stream itself ([§3.1](https://arxiv.org/html/1706.03762v7#S3.SS1)). DeepSeek-V1 already had it in front of each sublayer ([DeepSeek LLM, §2.2](https://arxiv.org/html/2401.02954v1#S2.SS2)), and so has V4.1. There it leaves the stream alone.

### What can be kept

Suppose the model has read a text, and now writes. It writes one token at a time, and each new token looks back at all the others, in every layer. For that, it needs their keys and values.

Do they have to be worked out again each time? No, and the reason is the mask. A token has only looked back, so nothing that comes later can change its vectors. Its keys and values are final once it has been read. So the model stores them. This store is the **KV cache**, the notes mentioned at the start. Everything else can go. A token's query is used once, by the token itself, and its vector isn't needed after the last layer.

The store saves a lot of work. Say the model reads 1,000 tokens and then writes 1,000. Without the store, it would have to read the whole text again for every new token: 1,000 tokens for the first, 1,001 for the second and so on, 1.5 million in all. With the store, each token goes through the network once, which makes 1,999 (calculated). The last one is written, but never read.

The price is memory. The store grows with every token, in every layer. DeepSeek made it 437 times smaller between DeepSeek-V1 and V4.1 ([V4.1 report, Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1)). Part II, [chapters 7](07-smaller-entries.md) to [11](11-fewer-bits.md), explains each step on the way.

The mask has another effect. If a word at the start of a text changes, every token after it has looked at that word, and all their keys and values are out of date. If a word is added at the end, all of them stay valid. So a service that keeps stores between requests can use one again only as far as the two texts begin alike ([chapter 27](27-keeping-the-cache-for-days.md)).

To go further, watch the lecture in which [Karpathy](https://karpathy.ai/zero-to-hero.html) writes a small Transformer in code. Chapter 7 of [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) covers the same parts with more of the maths. In the first assignment of Stanford's [CS336](https://cs336.stanford.edu), you build all of them yourself.

## Where V4.1 uses this

V4.1 is still a Transformer, with the two sublayers of Figure 4.1 in each of its 40 layers. But nearly every part has been changed.

| Idea | In V4.1 | Chapter |
|---|---|---|
| Keys and values | One list of 512 numbers that serves as both, for all 64 heads | [7](07-smaller-entries.md) |
| Looking back | At the last 128 tokens, and at up to 512 chosen entries from anywhere in the store | [8](08-fewer-entries.md) |
| Stores for the distant past | Built by 4 of the 40 layers, and read by 38 | [9](09-reading-with-half-the-network.md), [10](10-fewer-layers-that-store.md) |
| Rotary positions | On 64 of the 512 numbers, with other speeds for distant places | [7](07-smaller-entries.md), [8](08-fewer-entries.md) |
| Feed-forward network | 384 SwiGLU networks, of which each token uses 6, and one that all tokens share | [12](12-experts.md) |
| Residual stream | Four copies of the vector, mixed around each sublayer | [13](13-the-residual-stream.md) |

## The reader's check

This check rebuilds two numbers of DeepSeek-V1 67B from its description ([DeepSeek LLM, §2.2](https://arxiv.org/html/2401.02954v1#S2.SS2)).

You need:

- 95 layers
- vectors of 8,192 numbers, shared out among 64 heads
- keys and values for only 8 heads, which all 64 use together ([chapter 7](07-smaller-entries.md) explains how)
- 2 bytes for each number

1. How many numbers does one key have?
2. How many bytes does a layer store for one token?
3. How many do all layers store for one token? And for 4,096 tokens, the longest text this model could read?

Try it before reading on.

1. 8,192 ÷ 64 = 128 numbers.
2. 8 heads × 2 lists, key and value × 128 numbers × 2 bytes = 4,096 bytes.
3. 4,096 × 95 = 389,120 bytes for one token. That's where the 437 comes from, since V4.1 needs 890. For 4,096 tokens, it's 1.6 GB.

**A second check.** Where does the name *67B* come from? In each layer, the queries need a matrix of 8,192 × 8,192, and so does the step that joins the heads. Keys and values need only 8,192 × 1,024 each, for 8 heads. That makes 151 million weights for attention. The feed-forward network widens the vector to 8/3 of its length, 21,845 numbers, so its three matrices hold 3 × 8,192 × 21,845 = 537 million. The 95 layers come to 65.3 billion. The word table and the output head have 102,400 rows of 8,192 numbers each ([§2.1](https://arxiv.org/html/2401.02954v1#S2.SS1)), which adds 1.7 billion. Together that's 67.0 billion.

## Next

[Chapter 5](05-the-machine.md) looks at the machine that does this arithmetic. It shows what a GPU is good at, and why it often waits for numbers instead of calculating.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §1, §3.1, §3.2.1, §3.2.2, §3.2.3, §3.3, §3.5 | Attention, heads, the mask and the first version of every part | `vaswani2017attention` |
| [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), §3.2.2 | Rotary positions | `su2021rope` |
| [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), §4 | RMSNorm | `zhang2019rmsnorm` |
| [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), §2, §4 | SwiGLU, and the quotation | `shazeer2020glu` |
| [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954), §2.1, §2.2 | The shape of DeepSeek-V1 67B | `deepseek2024llm` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §4.2.1, Figure 1 | V4.1's heads, and how much its store shrank | `deepseek2026v41` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | The code and weights behind Figure 4.2 | `deepseek2026v41flash1214` |
| [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11) | The passages for the averages of three heads | `carroll1865alice` |
| [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) | A small Transformer, built in code | `karpathy2022zero` |
| [Speech and Language Processing (3rd edition draft)](https://web.stanford.edu/~jurafsky/slp3/) | Transformers with more of the maths | `jurafsky2026slp3` |
| [CS336: Language Modeling from Scratch (Spring 2026)](https://cs336.stanford.edu) | An assignment that builds a Transformer | `hashimoto2026cs336` |
