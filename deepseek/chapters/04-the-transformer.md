# 4. The Transformer

*Part I, Foundations. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

A language model has to decide, for every token it writes, which earlier tokens matter and how much. This chapter explains the arithmetic that makes that choice: queries, keys and values, scaled dot products, a causal mask and a softmax. It then adds the pieces around attention that DeepSeek-V4.1 uses: rotary positions, RMSNorm, gated activations and the residual stream. It ends with the KV cache, the stored keys and values that every later token reads, and with the 389,120 bytes per token that DeepSeek-V1 67B needs for it. That number is the starting point for Part II.

**Can you answer these three questions?** If you can, skip this chapter.

1. How does attention turn queries, keys and values into a new vector for a token, and what does the causal mask keep out?
2. How do the residual stream, pre-norm, RMSNorm, RoPE and SwiGLU fit around attention inside a Transformer layer?
3. What is the KV cache, and why does DeepSeek-V1 67B need 389,120 bytes for every token?

If any answer is no, read from the top. The chapter assumes the next-token setting and token vectors of [chapter 3](03-predicting-the-next-token.md) and the network arithmetic of [chapter 2](02-networks-that-learn.md), and recalls each term where it is first needed.

## The problem

The prompt ends with "The capital of France is". The next token is likely "Paris". Nothing in the word "is" says so; the answer is spread across the words before it. A language model writes the next token from a vector of numbers that stands for the last position, and for that vector to be useful it has to have collected what "capital" and "France" say.

A Transformer does this in **layers**. Each layer receives one vector per token. It contains two blocks: **attention**, which lets a token take in information from other tokens, and a **feed-forward network**, which processes each token's vector on its own. Both add their output to the vector that entered, the **residual stream**, so the vector leaves with its old contents plus the additions.

Attention has to be selective. One option is to average all earlier token vectors. Then every query gets the same mixture, and a pronoun such as "it" cannot pick out the word it refers to. Another option is to compare the current token with each earlier token afresh, but attention needs an efficient and learnable form of comparison.

The mechanism is a list of numbers for each role: a **query** for what the current token is looking for, a **key** for what each token offers, and a **value** for what it passes on if chosen. A token's query is compared with its own key and the keys before it; the comparisons become weights; the weights take a mixture of the values. The weights come from a **softmax**, so they are positive and add to 1. A **causal mask** keeps a token from reading anything later than itself. That lets training and prompt reading compute every position at once, because no position sees information that would not yet exist when it is written.

There is a price, and it is storage. Once a token has passed through a layer, its key and value in that layer are fixed; later tokens only read them. They are kept in the **KV cache**. In the plain design the cache grows by two lists per head for every token and every layer. DeepSeek-V1 67B, with 95 layers, is where the book takes its measure: 389,120 bytes per token. At its 4,096-token context that is 1.59 GB for one session (calculated). The rest of Part II exists to shrink that number.

## How it works

Figure 4.1 is the map for this chapter. It reads from the bottom up: a token's vector enters, takes a branch through attention, returns, takes a branch through the feed-forward network, returns, and leaves for the next layer. The colour of each part names the chapters that replace it in DeepSeek-V4.1-Flash-1214. The arithmetic inside each block is the baseline that all those chapters assume. The next sections build that baseline, from scores to heads, positions, the stream, the norms, the feed-forward network, the experts and the cache.

![Figure 4.1. One Transformer layer as a map, not to scale, with the token's residual stream running up the left and two sublayers branching to the right. The stream enters at the bottom as a vector x of 5,120 numbers. At the lower branch a copy passes through an RMSNorm box into the attention block, which lists queries, keys and values; RoPE; scores divided by √dₖ; a causal softmax; the values mixed; and an output projection. A box beside it says the keys and values are kept for every token, the KV cache. The block's output returns to the stream at a plus sign. At the upper branch the stream is normalised and enters the feed-forward block, a SwiGLU network. The text says V4.1 replaces it with 384 routed experts and 1 shared expert, of which 6 plus 1 run for each token. The output returns to the stream at a second plus sign, and the stream leaves at the top for the next layer. The colour legend marks attention and the cache in blue, chapters 7 to 11; the feed-forward block in orange, chapter 12; and the residual stream in green, chapter 13. A note at the bottom right says one layer is repeated 40 times in V4.1.](figures/04-1-one-transformer-layer.svg)

*Figure 4.1. One Transformer layer, with the chapters that change each block.*

### One layer, two jobs

The Transformer was published in 2017 by Ashish Vaswani and colleagues as a translation model ([Transformer paper, §3.1](https://arxiv.org/html/1706.03762#S3.SS1)). Its base version stacked six identical layers on the encoder side and six on the decoder side, each 512 numbers wide. The encoder read the input; the decoder wrote the output and attended to the encoder's result as well as to its own earlier positions. Language models of the kind this book builds keep the decoder's masked self-attention layer and stack it. This chapter calls that stack the Transformer.

Each layer has two sublayers, with the same width entering and leaving. **Self-attention** reads all positions and mixes their vectors. A feed-forward network then treats each position separately. A residual connection carries the input around each sublayer and adds the sublayer's result to it, so the sublayer's output is a change to the stream rather than a replacement. The width is 512 in the 2017 base model; it is 5,120 in DeepSeek-V4.1-Flash-1214, whose 40 layers repeat the structure ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L25-L27); [chapter 16](16-the-whole-model.md)).

The 2017 paper ended each sublayer with a layer normalisation after the addition. The baseline of this chapter uses the later arrangement: normalisation before each sublayer, inside the branch. It is the dense decoder layer as it had settled by 2023: the 2017 attention and feed-forward network, with RoPE, pre-norm RMSNorm and SwiGLU. The sections that follow add the pieces in the order a newcomer needs them, and Figure 4.1 marks where each one sits.

### Queries, keys and values

Attention begins with three learned matrices per head: *W_Q*, *W_K* and *W_V*. Multiplying a token's vector *x* by each gives its query *q*, key *k* and value *v*. Queries and keys have *d_k* numbers, values have *d_v*. In the 2017 base model *d_k* and *d_v* are both 64 ([Transformer paper, §3.2.2](https://arxiv.org/html/1706.03762#S3.SS2.SSS2)). A useful picture is a library. The query is the request brought to the desk. Each stored key is a label on a book's spine. The value is the contents of the book. The request is compared with the labels; a score says how well each label fits; the contents of the best-fitting books are blended in proportion to their scores.

In self-attention the queries, keys and values all come from the same sequence: each token supplies all three lists, through three different matrices. Attention can also run from one sequence to another, as in the encoder-decoder attention of the original paper. The masked self-attention is the part a decoder-only language model needs ([Transformer paper, §3.2.3](https://arxiv.org/html/1706.03762#S3.SS2.SSS3)).

The comparison is a **dot product**. For a query *q_i* and a key *k_j* it is *q_i* · *k_j* = Σ_a *q_i,a* *k_j,a*: multiply the numbers in matching positions and add. A large positive result means the two lists point in similar directions; a negative one means they disagree. With *n* tokens there are *n* rows and *n* columns of scores, one for each ordered pair: *n*² entries. For 100,000 tokens that is 10,000,000,000 entries per head (calculated). The causal mask roughly halves it, and later chapters avoid computing most of the rest.

Those raw scores grow with *d_k*. The paper's footnote makes the case with a simple assumption: if the entries of *q* and *k* are independent random numbers with mean 0 and variance 1, their dot product has variance *d_k*. With *d_k* = 64 its standard deviation is √64 = 8 (calculated). The softmax that follows would then receive large numbers, sit near 0 or 1, and have tiny gradients. Dividing each score by √*d_k* puts that standard deviation back near 1. V4.1 uses the same rule with *d_k* = 512, dividing by √512 ≈ 22.63 ([chapter 7](07-smaller-entries.md)). The scaled score is *s_ij* = *q_i* · *k_j* ÷ √*d_k*.

### The causal mask and softmax

The softmax turns a row of scores into weights. For scores *s_i1*, …, *s_in*, weight *j* is exp(*s_ij*) ÷ Σ_m exp(*s_im*). The exponential makes every weight positive; the division makes the row add to 1. The operation is applied to each row separately, so the row for token *i* has one weight for every key *j* it is allowed to see. When one score is large relative to the others, its weight approaches 1; when the scores are equal, the weights are equal.

A decoder-only model predicts token *t* + 1 from tokens up to *t*. When it processes position *i*, the later positions do not exist yet. The causal mask enforces that in every layer by setting the score of every pair with *j* > *i* to −∞ before the softmax ([Transformer paper, §3.2.3](https://arxiv.org/html/1706.03762#S3.SS2.SSS3)). exp(−∞) is 0, so those keys receive no weight. Setting the weights to zero after the softmax would not do: the future keys would already have been counted in the denominator, and the weights on the legal keys would add to less than 1. The mask goes on before the exponential. It also lets a training run process a whole sequence in parallel, because every row gets the answer it would have had if the tokens had been generated one at a time.

The same steps as formulas, for a head whose queries and keys have *d_k* numbers:

```text
s_ij = q_i · k_j / √d_k                       for each query i and key j
m_ij = s_ij if j ≤ i, and −∞ if j > i          causal mask
a_ij = exp(m_ij) / Σ_{r=1…i} exp(m_ir)        softmax over keys 1 to i
o_i  = Σ_{j=1…i} a_ij v_j                     mixture of the values
```

Here *a_ij* is the weight that query *i* gives to key *j*, and *o_i* is the resulting vector for token *i*, of the same width as a value. The weights in each row add to 1, because the softmax divides by their sum. The next example puts numbers on every line.

Three tokens, two-number queries and keys, two-number values:

- **Queries:** *q₁* = (1, 0), *q₂* = (0, 1), *q₃* = (1, 0).
- **Keys:** *k₁* = (2, 0), *k₂* = (0, 2), *k₃* = (1, 1).
- **Values:** *v₁* = (1, 0), *v₂* = (0, 1), *v₃* = (1, 2).

The divisor is √2 ≈ 1.4142. Figure 4.2 shows the same numbers, from the vectors to the weighted values.

![Figure 4.2. Causal attention for three tokens, with illustrative numbers and dₖ = dᵥ = 2. Across the top are the inputs: q1 = (1, 0), q2 = (0, 1) and q3 = (1, 0); k1 = (2, 0), k2 = (0, 2) and k3 = (1, 1); v1 = (1, 0), v2 = (0, 1) and v3 = (1, 2). Three 3 by 3 grids follow. The first gives the scaled scores qᵢ · kⱼ ÷ √2, each row one query: 1.4142, 0.0000 and 0.7071; 0.0000, 1.4142 and 0.7071; then 1.4142, 0.0000 and 0.7071. The second applies the causal mask, so the cells above the diagonal read −∞ and are shaded orange. The third shows the softmax weights of each row: 1.0000, 0.0000, 0.0000; 0.1956, 0.8044, 0.0000; and 0.5760, 0.1400, 0.2840. A line confirms that each row sums to 1.0000 and the masked weights are exactly zero. The bottom mixes the values: o1 = 1.0000 v1 = (1.0000, 0.0000); o2 = 0.1956 v1 + 0.8044 v2 = (0.1956, 0.8044); and o3 = 0.5760 v1 + 0.1400 v2 + 0.2840 v3 = (0.8600, 0.7080). A footer calls the numbers illustrative and says they are rounded to four decimal places.](figures/04-2-causal-attention.svg)

*Figure 4.2. Causal attention for three tokens: scaled scores, the mask, and softmax weights.*

| Query at | Raw *q_i* · *k_j* for keys 1, 2, 3 | Divided by √2 | After the mask | After softmax | Row sum |
|---|---|---|---|---|---|
| token 1 | 2, 0, 1 | 1.4142, 0.0000, 0.7071 | 1.4142, −∞, −∞ | 1.0000, 0.0000, 0.0000 | 1.0000 |
| token 2 | 0, 2, 1 | 0.0000, 1.4142, 0.7071 | 0.0000, 1.4142, −∞ | 0.1956, 0.8044, 0.0000 | 1.0000 |
| token 3 | 2, 0, 1 | 1.4142, 0.0000, 0.7071 | 1.4142, 0.0000, 0.7071 | 0.5760, 0.1400, 0.2840 | 1.0000 |

*Illustrative numbers, calculated. Weights are rounded to four decimal places. Masked scores are −∞ and their weights are exactly 0; the exact rows sum to 1 and the rounded rows above sum to 1.0000.*

Multiplying each value by its row's weights gives the new vector for each token: *o₁* = 1.0000 × (1, 0) = (1.0000, 0.0000); *o₂* = 0.1956 × (1, 0) + 0.8044 × (0, 1) = (0.1956, 0.8044); *o₃* = 0.5760 × (1, 0) + 0.1400 × (0, 1) + 0.2840 × (1, 2) = (0.8600, 0.7080). The first row can read only token 1, so its output is exactly *v₁*. The second puts about four fifths of its weight on token 2. The third reads all three, with weights that add to 1. The zeros above the diagonal are the mask: no future token contributes to an earlier output.

### Many heads at once

**Multi-head attention** runs *h* of these operations side by side with different learned projections. The 2017 base model uses *h* = 8 heads, each with *d_k* = *d_v* = 64. The 512 numbers of a token are projected to eight sets of 64 by *W_Q*, and likewise for keys and values. Each head compares, weights and mixes on its own. Its 64-number output is put end to end with the others' outputs, giving 512 numbers again, and a learned **output projection** *W_O* mixes those 512 numbers back into the stream ([Transformer paper, §3.2.2](https://arxiv.org/html/1706.03762#S3.SS2.SSS2)).

More than one head lets the layer look for several kinds of relation in the same pass: one head can specialise in a nearby token, another in a name from earlier, another in a repeated pattern. The paper puts it as attending "to information from different representation subspaces at different positions" ([§3.2.2](https://arxiv.org/html/1706.03762#S3.SS2.SSS2)). With a single head, it argues, averaging inhibits this. Its test agrees: a single head scored 0.9 BLEU lower than the best setting, and too many heads also lost quality ([Table 3](https://arxiv.org/html/1706.03762#S6.T3)).

Four 512 × 512 matrices for *W_Q*, *W_K*, *W_V* and *W_O* hold 4 × 512 × 512 = 1,048,576 weights in each layer (calculated), apart from biases. V4.1 changes this picture at every point. It has 64 query heads of 512 numbers each and one 512-number entry shared by all of them, and it projects the heads back in eight groups of eight ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L28-L31); [chapter 7](07-smaller-entries.md)). Its attention is the first thing Part II takes apart. The baseline keeps the general multi-head form: *h* sets of queries, keys and values, then an output projection.

### Position through rotation

Attention as written so far has no sense of order. Its scores depend only on the contents of *q* and *k*; move a token, and only the causal mask's pattern of allowed pairs records the move. The original Transformer added **positional encodings** to the token embeddings at the bottom of the stack, sine and cosine waves of different frequencies ([Transformer paper, §3.5](https://arxiv.org/html/1706.03762#S3.SS5)). Modern DeepSeek models use a different mechanism, rotary position embedding, or **RoPE**.

RoPE, published by Jianlin Su and colleagues in 2021, rotates queries and keys by an angle that depends on the token's position ([RoFormer, §3.2](https://arxiv.org/html/2104.09864#S3.SS2)). Take the *d* numbers of a query or key in pairs: (*a*, *b*) for pair *i*. At position *m*, pair *i* is turned through the angle *mθᵢ*, so it becomes (*a* cos *mθᵢ* − *b* sin *mθᵢ*, *a* sin *mθᵢ* + *b* cos *mθᵢ*). The angle increment *θᵢ* is 10,000 raised to the power −2*i*/*d*, with *i* running from 0 to *d*/2 − 1. The first pair turns fastest and later pairs slower. A token at position *m* uses its own angle; a token at position *n* uses another.

When *q* is rotated by *m* and *k* by *n*, their dot product depends only on the difference *m* − *n*. The rotations are orthogonal, so a common rotation leaves every length and every dot product alone: *R*(*m*)ᵀ*R*(*n*) = *R*(*n* − *m*). The paper gives this identity ([§3.2.2](https://arxiv.org/html/2104.09864#S3.SS2.SSS2)) and shows that with these angles the inner product has a long-term decay property as the distance grows ([§3.3](https://arxiv.org/html/2104.09864#S3.SS3)). It also notes that a rotation preserves the norm of each vector, a property the reader's check uses. In plain attention this is the whole position mechanism: the positions are inside the queries and keys when they meet.

V4.1 keeps RoPE but applies it to only 64 of the 512 numbers in each query and each stored entry ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L30-L31); [chapter 7](07-smaller-entries.md)). Its two window-only layers use `rope_theta` 10,000. The long-range layers use `compress_rope_theta` 160,000, and a YaRN scaling rule extends positions to 1,048,576 ([chapter 8](08-fewer-entries.md)). Chapter 7 then shows how that small rotated part survives the compression of the entry.

### The residual stream and normalisation

Each sublayer is wrapped in a **residual connection**. Instead of replacing the stream with its output, the sublayer adds its output to the stream. With *x* the input and *f* the sublayer, the new value is *x* + *f*(*x*). This gives the original token vector a path through every layer without multiplication: the stream at any point is the sum of the token's embedding and all the earlier sublayer outputs. It is called the residual stream, and every part of a Transformer reads from it or adds to it ([Transformer paper, §3.1](https://arxiv.org/html/1706.03762#S3.SS1); [chapter 13](13-the-residual-stream.md)).

The original paper normalised after this addition: LayerNorm(*x* + Sublayer(*x*)). Most modern models normalise before the sublayer, inside the branch: *x* + Sublayer(Norm(*x*)). This is **pre-norm**. It leaves the stream itself unnormalised, so the addition that joins it to a change is untouched by any rescaling; the normaliser sees only the copy that is about to enter the sublayer. Figure 4.3's top panel compares the two. DeepSeek-V1 67B uses a pre-norm structure with RMSNorm ([V1 report, §2.2](https://arxiv.org/html/2401.02954#S2.SS2)), and V4.1's code normalises before both attention and the expert layer ([`Block`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L986-L994)).

**RMSNorm** is a simpler layer normalisation, introduced by Biao Zhang and Rico Sennrich in 2019 ([RMSNorm paper, §4](https://arxiv.org/html/1910.07467#S4)). LayerNorm subtracts the mean of a vector, divides by its standard deviation, then multiplies by a learned scale and adds a learned shift. RMSNorm drops the mean subtraction and the shift. It divides each entry *aᵢ* by the root mean square of the vector, RMS(*a*) = √((1/*n*) Σ *aᵢ*²), and multiplies by a learned weight *gᵢ*. For the vector (3, 4), the mean square is (9 + 16) ÷ 2 = 12.5, the RMS is √12.5 ≈ 3.5355, and the result before the learned weights is (0.8485, 1.1314) (calculated). The paper's argument is that the benefit of layer normalisation comes from re-scaling, not from re-centring; in its tests RMSNorm matched LayerNorm while cutting running time by 7% to 64%.

V4.1 adds `rms_norm_eps` 10⁻²⁰ to the mean square before taking its reciprocal square root ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L288-L293); [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L37)). Each of its 40 layers has two block-level RMSNorm weight vectors of 5,120 numbers, one before attention and one before the expert layer ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L935-L936); [chapter 16](16-the-whole-model.md)). The baseline has the same norm before each of its two sublayers. V4.1 widens the stream itself from one vector to four and mixes the copies with weights that add to one ([chapter 13](13-the-residual-stream.md)).

### The feed-forward network

The second sublayer of each layer works on each position by itself. The 2017 version is a two-matrix network with a **ReLU** between: FFN(*x*) = max(0, *xW₁* + *b₁*)*W₂* + *b₂*. It first widens the 512-number vector to 2,048, applies max(0, ·), then projects back to 512 ([Transformer paper, §3.3](https://arxiv.org/html/1706.03762#S3.SS3)). The same weights are used at every position. Its job is to transform what attention has gathered; it never compares one token with another.

**SwiGLU**, one of the gated linear units tested by Noam Shazeer in 2020, replaces the first matrix and the activation with two matrices and a product ([GLU Variants, §2](https://arxiv.org/html/2002.05202#S2)). One branch is passed through the **SiLU** function, also called Swish: SiLU(*t*) = *t* ÷ (1 + exp(−*t*)). The other branch is left as it is, and the two are multiplied entry by entry. A third matrix projects the product back to the original width: SwiGLU(*z*) = (SiLU(*zW_g*) ⊙ (*zW_u*))*W_d*. Here *W_g* and *W_u* map the width *d* to a hidden width *m*, *W_d* maps *m* back to *d*, and ⊙ multiplies matching entries. A gated network has three matrices and so 3*dm* weights, against 2*dm* for the dense ReLU network. To keep the count equal, the paper set the hidden width to two thirds of the dense network's. In its T5 test, SwiGLU and GEGLU gave the best held-out log-perplexity: SwiGLU scored 1.944 against 1.997 for the ReLU baseline after 65,536 training steps, and 1.636 against 1.677 after 524,288 ([Table 1](https://arxiv.org/html/2002.05202#S3.T1)).

V4.1 sets `hidden_act` to `silu` and uses a SwiGLU expert with a hidden width of 2,304 ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L26-L35); [`Expert`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L832-L852)). With its width of 5,120, one such expert holds 3 × 5,120 × 2,304 = 35,389,440 parameters (calculated). V4.1 also caps the branch that goes through SiLU at 10 and holds the other between −10 and 10 before the product; [chapter 12](12-experts.md) gives the reason recorded in the code and the evidence from training.

The layer so far, as formulas, with *x* a token's vector and every Norm an RMSNorm:

```text
u = x + Attn(Norm(x))                         pre-norm residual
y = u + MLP(Norm(u))                          second residual

RMSNorm(a) = a / RMS(a) · g                   g is learned, one weight per entry
RMS(a)     = √((1/n) Σ_i a_i²)

SwiGLU(z)  = (SiLU(z W_g) ⊙ (z W_u)) W_d      three matrices
SiLU(t)    = t / (1 + e^−t)

RoPE at position m, pair i of d numbers:
(a, b) → (a cos mθᵢ − b sin mθᵢ,  a sin mθᵢ + b cos mθᵢ),  θᵢ = 10000^(−2i/d)
```

Here *u* and *y* are stream vectors, *n* is the number of numbers passed to RMSNorm, and *g* has one weight per entry. The block summarises one layer for one token; the causal mask and the many heads are still doing their work inside Attn.

### From one network to many experts

The feed-forward network is the natural place to add parameters without adding proportional work. A **mixture of experts** replaces the single network with many small feed-forward networks, called **experts**, and a **gate** that chooses a few experts for each token. The gate is a small learned matrix; it scores the experts for the token and keeps the best few. Each chosen expert runs and its output is weighted and added. Only the chosen experts do work for that token, though all of them occupy memory. Chapter 12 describes the routing and the balancing that keep the load spread.

In V4.1, every one of the 40 layers has a gate with 384 routed experts plus one shared expert. A token runs 6 of the 384 routed experts, chosen by the gate, and the shared expert runs for every token; each expert has hidden width 2,304 ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L52-L54); [chapter 12](12-experts.md)). The shared expert gives common knowledge a place of its own, so it need not be copied across the routed ones. For this chapter the point is structural: the feed-forward block of Figure 4.1 is still one block on the residual stream, but inside it are hundreds of SwiGLU networks and a choice. The dense network of the 2017 paper has been replaced; the rest of the layer is unchanged.

### The KV cache

So far the chapter has followed one token's vector through one layer. With many tokens, attention adds a second use of the same keys and values. For a token at position *j*, its key *k_j* and value *v_j* in a layer depend only on that token's vector and the matrices of the layer. They do not change when later tokens arrive. Every later query that reads them gets the same lists. So the layer can compute them once and store them: the KV cache. Each later token computes only its own query, key and value, compares the query with the stored keys, and mixes the stored values. This book calls what one layer stores for one token an **entry**.

A query is not stored: it is used once by the token that made it. For each layer that stores entries, the cache adds two lists per key-value group for every token: one key and one value. DeepSeek-V1 67B has 64 query heads in 8 key-value groups. Each group's key, and each group's value, has 128 numbers, and each number takes 2 bytes. One layer adds 8 × 128 × 2 × 2 = 4,096 bytes per token (calculated). Across all 95 layers that is 95 × 4,096 = 389,120 bytes per token (calculated). The full calculation is in [the reader's check](#the-readers-check).

Storage grows in two directions: every new token adds a column of entries in every layer, and every layer adds a row of entries for every token. Figure 4.3's bottom panel draws this for six tokens. Reading prompt tokens in one pass fills the cache; each new answer token appends one column ([chapter 26](26-running-the-model.md)). The work of reading also grows, because a new query is compared with every entry the layer reads, but that cost can be reduced by reading fewer entries.

![Figure 4.3. Two panels. The top panel compares where normalisation goes. In the original post-norm lane, the input x passes through a sublayer, is added to x, and the sum then passes through LayerNorm: LayerNorm(x + Sublayer(x)). In the pre-norm lane, x is copied; the copy is normalised and enters the sublayer, and the sublayer's output is added to the unnormalised x: x + Sublayer(RMSNorm(x)). A note says V4.1 keeps four copies of the stream, mixes them with weights that add to one, and normalises before attention and before the expert layer. The bottom panel is a schematic cache table: six token columns and rows for layers 0, 1, 2 and 94 of DeepSeek-V1 67B's 95 layers. Each cell stands for one layer's key and value for one token; the sixth column is orange and marked as the new token whose entries are appended. A calculation beside the table says one cell is 8 groups × 128 numbers × 2 (key and value) × 2 bytes = 4,096 bytes, and all 95 layers give 95 × 4,096 = 389,120 bytes per token. A footer says the drawing is not to scale, that every layer of this baseline stores an entry for every token, and that V4.1 stores far less in four of its 40 layers.](figures/04-3-stream-and-cache.svg)

*Figure 4.3. Where the norm sits around the residual stream, and how the cache grows with layers and tokens.*

Four numbers set the size: the **layers that store**, the **entries per token**, the **numbers per entry** and the **bytes per number**. Part II takes them one at a time. In V4.1 the product is 890 bytes per token, 437 times smaller than V1 67B's 389,120 ([V4.1 report, Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1); calculated: 389,120 ÷ 890 = 437.2). That is the destination of chapters 7 to 11.

### What each later chapter changes

DeepSeek-V4.1-Flash-1214 is 40 layers, each 5,120 numbers wide, with 64 attention heads of 512 numbers ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L25-L31)). The baseline of this chapter would be 40 copies of the same layer, with the same two residual updates. V4.1 keeps that frame and changes what is inside each block and how much is stored. The table lists each change and the chapter that explains it. Every entry is a pointer, not a claim that the mechanism has been taught here.

| Chapter | What it changes in the baseline |
|---|---|
| [7](07-smaller-entries.md) | The attention entry. One 512-number entry shared by the 64 query heads replaces a key and a value for every head. |
| [8](08-fewer-entries.md) | Which entries are read. Every token keeps a 128-token window; from layer 2 on, 512 entries are chosen from a store. Merged entries and position scaling also come here. |
| [9](09-reading-with-half-the-network.md) | Which layers run. Most prompt tokens pass through the first 20 layers only; the last 128 prompt tokens and every written token pass through all 40. |
| [10](10-fewer-layers-that-store.md) | Which layers store. Four of the 40 keep a long-range store; the other long-range layers search an earlier store or reuse a choice already made. |
| [11](11-fewer-bits.md) | The number format of stored entries: FP8 for the windows and FP4 for the long-range store, with shared scales. |
| [12](12-experts.md) | The feed-forward block: 384 routed experts and 1 shared, with 6 plus 1 run for each token. |
| [13](13-the-residual-stream.md) | The residual stream: four copies of 5,120 numbers, mixed by weights that add to one. |
| [14](14-engram.md) | Extra inputs: looked-up Engram rows, added before layers 1 and 14. |
| [15](15-images.md) | Extra inputs: a vision encoder supplies image tokens alongside the text tokens. |
| [16](16-the-whole-model.md) | Everything counted: 763,205,315,794 released parameters and 510,286,023,000 bytes of weights. |

*V4.1 values: in the code ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L25-L54)) and the V4.1 report ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)); each change is described in the chapter named. The parameter total and weight bytes are calculated in [chapter 16](16-the-whole-model.md).*

Read in order, the table is the outline of Part II and the technical core of Part III. [Chapter 7](07-smaller-entries.md) takes the first row, and the reader's check of this chapter is its starting point; [chapter 16](16-the-whole-model.md) adds the parts back up. A reader who has followed the layer in Figure 4.1 can follow any of them: each changes one part while keeping the residual stream, the two sublayers and the causal rule.

## The reader's check

Rebuild the KV cache of DeepSeek-V1 67B, in bytes per token. You need:

- 95 layers, each with a key and a value for every token and every key-value group ([V1 report, Table 2](https://arxiv.org/html/2401.02954#S2.T2)).
- 64 query heads in 8 key-value groups, so each group stores one shared key and one shared value per token ([Table 2](https://arxiv.org/html/2401.02954#S2.T2); [§2.2](https://arxiv.org/html/2401.02954#S2.SS2)).
- A head width of 128 numbers: the model is 8,192 numbers wide and has 64 heads, and 8,192 ÷ 64 = 128.
- Each stored number takes 2 bytes, as in BF16.

Try it before reading on.

| Part | Working | Bytes |
|---|---|---|
| One key or value, one group | 128 × 2 | 256 |
| One group, key and value | 256 × 2 | 512 |
| One layer, 8 groups | 8 × 512 | 4,096 |
| **All 95 layers** | **95 × 4,096** | **389,120** |

*Layout: V1 report, §2.2 and Table 2. Byte count: calculated.*

The whole product is 95 × 8 × 128 × 2 × 2 = 389,120 bytes per token (calculated). [Figure 1 of the V4.1 report](https://arxiv.org/html/2609.19969v1#S0.F1) gives the same number for DeepSeek-V1 67B, and [chapter 7](07-smaller-entries.md) rebuilds it from the same facts. The match is exact. One layer stores 4,096 bytes for each token; 95 layers multiply that by 95. At the model's 4,096-token context length ([V1 report, Table 2](https://arxiv.org/html/2401.02954#S2.T2)), a full session's cache is 389,120 × 4,096 = 1,593,835,520 bytes, about 1.59 GB (calculated).

**A second check.** RoPE should leave the length of a pair unchanged, and a common rotation should leave a dot product unchanged. Take a query pair *q* = (1, 2) and a key pair *k* = (2, 1), and an illustrative rotation with cos = 3/5 and sin = 4/5. Rotating *q* gives ((1 × 3/5) − (2 × 4/5), (1 × 4/5) + (2 × 3/5)) = (−1, 2). Its squared length is 1² + 2² = 5 before and (−1)² + 2² = 5 after. The pair *k*, rotated by the same angle, becomes (2/5, 11/5); its dot product with the rotated query is (−1) × (2/5) + 2 × (11/5) = 4, the same as (1, 2) · (2, 1) = 4. Rotate both pairs alike and nothing changes; tokens at different positions keep only the difference of their angles.

## What this chapter leaves out

- **The whole of V4.1.** The chapter defines a baseline: multi-head attention, a dense feed-forward network, one residual vector per token, RoPE, RMSNorm and 2-byte keys and values. V4.1 replaces or extends each of these. The table at the end of How it works names each replacement and the chapter that explains it; none of the later mechanisms is derived here.
- **Training and the backward pass.** The chapter follows numbers forward through a layer. How gradients are computed, how the model is spread across many GPUs and how these operations are fused into kernels are left to [chapter 18](18-optimisers.md), [chapter 19](19-kernels.md) and [chapter 20](20-splitting-the-model-across-gpus.md). No gradient is derived.
- **Exact arithmetic.** The attention and rotation examples use rounded numbers and leave out dropout, bias and low-precision rounding. Real V4.1 layers run parts of their arithmetic in FP8 and FP4 ([chapter 11](11-fewer-bits.md)); the examples are illustrative and their rows are exact only at full precision.
- **The encoder-decoder and the 2017 choices.** The 2017 paper had an encoder and a decoder, joined by attention from the decoder to the encoder. This book's language models are decoder-only. The other half and the original sinusoidal position encodings appear here only where they explain an idea.

## Next

The baseline cache is a real cost: 389,120 bytes for each token, and 1.59 GB for one 4,096-token session (calculated). Before Part II shrinks it, [chapter 5](05-the-machine.md) follows the numbers into the hardware: what a GPU can calculate, what memory it can reach and how long moving bytes takes. That grounding makes the cache's cost concrete.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.4.1, §4.2.1, Figure 1 | V4.1 widths, heads and layers; the 890-byte cache; four copies of the stream | `deepseek2026v41` |
| [DeepSeek-V4.1-Flash-1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `config.json` settings; `RMSNorm`, `Block` and `Expert` in `inference/model.py` | `deepseek2026v41flash1214` |
| [DeepSeek-V1 report](https://arxiv.org/abs/2401.02954), §2.2, Table 2 | 67B layers, heads, key-value groups, width and context length; pre-norm, RMSNorm, SwiGLU and RoPE | `deepseek2024llm` |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.1 to §3.3, §3.5, Table 3 | Scaled dot-product attention, multi-head attention, causal mask, feed-forward network, residual stream, positional encodings | `vaswani2017attention` |
| [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), §2, §3, Table 1 | SwiGLU formula, its parameter count and the perplexity comparison | `shazeer2020glu` |
| [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), §4 | RMSNorm formula, its argument and its measured speed | `zhang2019rmsnorm` |
| [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), §3.2, §3.3 | RoPE rotation, the relative-position identity and norm preservation | `su2021rope` |
