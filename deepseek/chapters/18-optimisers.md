# 18. Optimisers

*Part IV, Pre-training. First draft, 19 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

[Chapter 17](17-data.md) ended with the data packed into sequences. Training reads them a batch at a time. After each batch, backpropagation gives every weight a **gradient**: how fast the loss would rise if that weight grew a little. An **optimiser** turns the gradients into a change of the weights, once per batch, about 447,000 times in all. DeepSeek-V4.1-Flash uses three optimisers, each for the parameters it suits. This chapter explains each one, the two changes V4.1 made to V4's choices, and the settings.

**New to this?** Read [chapter 2](02-networks-that-learn.md) first, for the loss, gradients and the simplest optimiser, gradient descent.

**Already know how optimisers work?** Skip to the two changes V4.1 made, [Splitting by head](#splitting-by-head) and [Balancing the largest tables](#balancing-the-largest-tables). Then go to [the blueprint page](#the-blueprint-page).

## The problem

Each step gives gradients for nearly all of the model's 763 billion parameters ([below](#who-updates-what)). The simplest rule moves each weight against its gradient by a fixed fraction of it. In a model like V4.1, choosing an optimiser raises three problems:

- **One step size doesn't fit every weight.** Parts of a Transformer differ in how sharply the loss curves around them ([Zhang et al.](https://arxiv.org/abs/2402.16788)). So no single **learning rate**, the fraction of the gradient that each step takes, suits them all. **Adam** gives each number its own step size, set by the typical size of its own gradient. That costs two extra numbers for every weight.
- **A few directions take over.** For a weight matrix, the update that gradients suggest is lopsided. A few directions carry nearly all of it. Directions that matter but are rarely pushed get almost nothing ([Jordan et al.](https://kellerjordan.github.io/posts/muon/)). **Muon** rebuilds each matrix's update so that it pushes equally in every direction.
- **Memory.** Adam's two numbers for each of the 196.6 billion entries in Engram's tables come to 393 billion numbers, 786 GB even in BF16 (calculated).

V4 answered the first two problems with two optimisers ([V4 report, §2.4](https://arxiv.org/html/2606.19348v1#S2.SS4)). Muon takes most of its matrices. **AdamW**, which is Adam with a separate pull towards zero, takes the rest. V4.1 keeps both, and splits Muon's update by attention head. For the third problem, it adds **Sinkhorn balancing**, an update for its largest tables. That keeps one number for each entry instead of Adam's two ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)).

## How it works

The first subsection covers momentum and Adam. The next four explain Muon, and the two after that explain the balanced update for the tables. The last two say which optimiser updates which part of the model, and how the learning rate changes over the run.

### From gradient to step

The simplest optimiser, gradient descent, subtracts the learning rate times the gradient from each weight. But the gradient of a single batch is noisy. So most optimisers keep **momentum**, a running average of recent gradients, and step along that instead. Muon and Sinkhorn balancing keep 95% of the old average each step, and AdamW 90% ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). At 95%, a gradient's weight in the average halves in about 14 steps (calculated).

Muon and Sinkhorn balancing also use **Nesterov momentum** ([Nesterov](https://www.mathnet.ru/eng/dan46009)), which steps along a mix of the average and the newest gradient. The mix nearly doubles the newest gradient's share of the step, from 0.05 to 0.0975 (calculated from the [V4.1 report's Algorithm 1](https://arxiv.org/html/2609.19969v1#S2.SS5)).

Adam keeps a second running average, of each gradient's square. It divides the first average by the square root of the second, number by number. So a weight whose gradients are always tiny moves about as far as one whose gradients are large. A small number, ε, is added to the square root to stop division by zero. V4 and V4.1 set it to 10⁻²⁰, small enough to change nothing else ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

How large is such an update? The usual measure is its **root mean square**, the square root of the average of its squared numbers. For Adam, before the learning rate is applied, that's usually 0.2 to 0.4 ([Liu et al., §2.2](https://arxiv.org/html/2502.16982v1#S2.SS2)).

**Weight decay** shrinks every weight by a small fraction each step, so that weights the gradients don't need drift back towards zero. Added to the gradient, the decay would pass through Adam's division and be distorted by it. AdamW applies it separately, which makes the best amount of decay depend far less on the learning rate ([Loshchilov and Hutter](https://arxiv.org/abs/1711.05101)). V4.1 decays by 0.1 times the learning rate each step.

Adam's price is memory: two averages for every weight, on top of the weights and the master copy that training keeps ([chapter 11](11-fewer-bits.md)).

### Muon: one update for a whole matrix

The singular value decomposition, or SVD, writes any matrix as U S Vᵀ. The columns of V are directions in the input, and the columns of U are the directions in the output that they map to. The **singular values** on the diagonal of S say how strongly each one is pushed.

Muon replaces the update by U Vᵀ: the same directions, with every singular value set to 1. A matrix whose singular values are all 1 is **orthogonal**, so Muon is said to orthogonalise the update. Its name stands for momentum orthogonalised by **Newton-Schulz**, the method of the next section ([Jordan et al.](https://kellerjordan.github.io/posts/muon/)). Figure 18.1 shows one update, before and after.

![Figure 18.1. On the left, a momentum matrix turns a circle of inputs into a long, thin ellipse: it pushes with a strength of 0.97 along one direction and 0.24 along the other. On the right, Muon keeps both directions and turns the ellipse into a circle, so the update pushes with a strength of 1 along each. Below, the strengths of an example update in 16 directions, falling from 0.8 to 0.0004 before, and all within 0.0006 of 1 after V4's 10 Newton-Schulz steps.](figures/18-1-muon-update.svg)

*Figure 18.1. Muon keeps the directions of an update and makes every strength 1.*

Why does that help? Jordan et al. looked at the updates that gradient descent with momentum, and Adam, make for a Transformer's matrices. These are nearly low rank: a few directions dominate them. The authors suggest that orthogonalising scales up rare directions, which are small in the update but matter for learning ([Jordan et al.](https://kellerjordan.github.io/posts/muon/)).

Jeremy Bernstein derives the same update from another start. It's the steepest step downhill when a step's size is measured by how much it can change the layer's outputs ([Bernstein](https://jeremybernste.in/writing/deriving-muon)). Jianlin Su, writing in Chinese, adds two properties. Multiplying the loss by a constant changes nothing. And for a matrix of one column, orthogonalising just divides it by its length ([Su, in machine translation](https://rohin-garg.github.io/kexue-en/translations/translation_10592.html)).

Muon is for the matrices of linear layers, whose inputs are dense vectors of numbers. Vectors such as normalisation weights and biases have nothing to orthogonalise and stay with AdamW. Muon's authors also found it better to train the embedding and the output head with AdamW, though they are matrices ([Jordan et al.](https://kellerjordan.github.io/posts/muon/)). An embedding's input is a single token rather than a dense vector, which puts it outside Bernstein's derivation ([Bernstein](https://jeremybernste.in/writing/deriving-muon)).

### Newton-Schulz: orthogonalising without an SVD

Working out U and V for every matrix at every step would be far too slow. A Newton-Schulz iteration gets close to U Vᵀ with matrix multiplications alone. First, the matrix is divided by the square root of the sum of its squares, which puts every singular value between 0 and 1. Then each step computes aX + b(XXᵀ)X + c(XXᵀ)²X. That leaves the directions alone and turns each singular value σ into aσ + bσ³ + cσ⁵ ([Jordan et al.](https://kellerjordan.github.io/posts/muon/)). Repeating the step pushes them all towards 1.

Muon's authors chose (a, b, c) = (3.4445, −4.7750, 2.0315). The slope at 0 is 3.4445, so small values grow fast: 8 steps multiply a value near 0 by up to 19,816 (calculated). But these coefficients don't settle at 1. The polynomial sends 1 to 0.701 and peaks at 1.202, so values keep bouncing between about 0.7 and 1.2 (calculated).

That's by design. The authors made the slope at 0 as large as they could, asking only that repeated steps end between 0.7 and 1.3. They found 5 steps enough ([Jordan et al.](https://kellerjordan.github.io/posts/muon/)).

V4 runs 10, in two stages: 8 with Jordan's coefficients, then 2 with (2, −1.5, 0.5) ([V4 report, §2.4](https://arxiv.org/html/2606.19348v1#S2.SS4)). The second polynomial sends 1 to 1 with a slope of 0, so a value near 1 lands nearer still: 0.7 goes to 0.970 and then to 1.0004 (calculated). V4 calls this **hybrid Newton-Schulz**. Figure 18.2 follows six starting values through the 10 steps.

![Figure 18.2. Six singular values, starting at 1, 0.1, 0.01, 0.001, 0.0001 and 0.00001, followed through V4's 10 Newton-Schulz steps. In the first 8 steps, with coefficients 3.4445, −4.7750 and 2.0315, small values grow about 3.4 times a step until they near 1, then bounce between about 0.7 and 1.2. The last 2 steps, with 2, −1.5 and 0.5, bring five of them to within 0.3% of 1. The value that starts at 0.00001 ends at 0.69.](figures/18-2-newton-schulz.svg)

*Figure 18.2. Eight fast steps bring singular values near 1, and two settling steps put them there.*

How close do the values get? After the 10 steps, every singular value that started above 2.4 × 10⁻⁵ ends within 1% of 1. Every one that started above 10⁻³ ends within 0.06% (calculated). After Jordan's 5 steps, those above 10⁻³ end anywhere from 0.47 to 1.20.

Does that train a better model? Moonlight, a large model trained with Muon, found that 10 steps orthogonalise more exactly than 5 but don't train better ([Liu et al., §2.2](https://arxiv.org/html/2502.16982v1#S2.SS2)). The V4 report gives each stage's purpose but no measurement of what the change gained.

What does it cost? Each step takes 4nm² + 2m³ operations for an n × m matrix, with m the smaller side ([Jordan et al.](https://kellerjordan.github.io/posts/muon/)). Take every matrix that V4.1-Flash updates with Muon, with the query matrix split by head. For all of them, 10 steps come to 6.2 × 10¹⁶ operations per training step. That's 0.64% of the 9.7 × 10¹⁸ operations of a step's multiplications by weights, leaving out attention's own work (calculated).

The experts take nearly all of it. Each expert sees only about 1.6 million of a step's 100.6 million tokens, so Muon's fixed work weighs more beside the expert's own.

V4 found the iteration stable with multiplications in BF16. Because Muon needs each gradient matrix whole, it also complicates splitting the optimiser's work across GPUs ([V4 report, §3.4.1](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS1), [chapter 20](20-splitting-the-model-across-gpus.md)).

### Steps the size of Adam's

An orthogonal matrix of n × m has a root mean square of 1/√max(n, m) ([Liu et al., §2.2](https://arxiv.org/html/2502.16982v1#S2.SS2)). So an expert's matrix of 2,304 × 5,120 would get updates of 0.014 on average. A block of 512 × 1,280 would get updates of 0.028 (calculated).

V4 multiplies each update by √max(n, m), which brings every matrix to 1. Then it multiplies by 0.18, to match the size of AdamW's updates ([V4 report, §2.4](https://arxiv.org/html/2606.19348v1#S2.SS4)). That way, one learning rate serves both optimisers. Moonlight, which brought in the rule, used 0.2 ([Liu et al., §2.2](https://arxiv.org/html/2502.16982v1#S2.SS2)).

Moonlight also added weight decay to Muon. Without it, weights and layer outputs grew until they left the range that BF16 holds precisely. With it, Muon beat both AdamW and Muon without decay ([Liu et al., §2.2](https://arxiv.org/html/2502.16982v1#S2.SS2)). V4.1 decays Muon's matrices by 0.1 and applies Nesterov momentum with 0.95 ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

Other users of Muon add QK-Clip, to stop attention logits growing. V4 doesn't. Its queries and keys are normalised, which keeps the logits in check ([V4 report, §2.4](https://arxiv.org/html/2606.19348v1#S2.SS4)).

### Splitting by head

The query matrix of each layer, `wq_b`, has 32,768 rows and 1,280 columns. That's 64 heads of 512 rows, all reading the same 1,280 numbers ([chapter 7](07-smaller-entries.md)). One Muon update for the whole matrix shares at most 1,280 directions among 64 heads. **Head-wise Muon** splits the update by head into 64 matrices of 512 × 1,280, and orthogonalises and scales each on its own ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)).

Why split? The report explains this through a **preconditioner**, a transformation of the gradient that sets how far each direction moves. One update for the whole matrix applies one preconditioner to all the heads. Head-wise Muon gives each head its own. Heads differ from each other, and the report cites [Zhang et al.](https://arxiv.org/abs/2402.16788) and Zhang's §3 for that. There, heads working side by side add a block structure to how the loss curves ([Zhang, §3.2](https://arxiv.org/html/2608.16760v2#S3.SS2)).

Kimi K3 gives a plainer reason. In one shared update, heads with larger gradients dominate the directions, and quieter heads get updates that are too small ([Kimi K3, §2.5](https://arxiv.org/html/2607.24653v2#S2.SS5)).

A small case shows it. Two heads read the same input direction, one with the gradient row [6, 8, 0] and the other with [0.6, 0.8, 0]. Stacked, they form a matrix of rank 1. Orthogonalising just divides it by its length, √101 ≈ 10.05. The loud head gets [0.597, 0.796, 0] and the quiet one [0.0597, 0.0796, 0], so it still moves a tenth as far. Split by head, each row is divided by its own length, and both get [0.6, 0.8, 0] (calculated).

What if the quiet head had pointed elsewhere, at [0, 0, 1]? Then one update would already give both rows a length of 1. So the trouble comes from shared directions, and 64 heads that read the same 1,280 numbers share many.

Each head's block is also scaled by √1,280 ≈ 35.8, rather than by √32,768 ≈ 181 for the whole matrix (calculated). Both bring the update to a root mean square of 0.18, but head-wise Muon gives that size to every head, not just on average.

Does it train better? The report says so, without numbers. GLM-5, which calls it Muon Split, reports some. With MLA, it raised 6 of 7 benchmarks, among them C-Eval from 59.7 to 62.1 and HumanEval from 33.5 to 36.7. Attention logits stayed stable without clipping ([GLM-5, §2.1](https://arxiv.org/html/2602.15763v2#S2.SS1)). Kimi K3 splits its query, key and value matrices by head too ([Kimi K3, §2.5](https://arxiv.org/html/2607.24653v2#S2.SS5)).

The report splits query and key weights. But V4.1-Flash has a single key head. Its key matrix `wkv`, of 512 × 5,120, is one head's already, so splitting changes nothing (calculated from the shapes). NVIDIA's open port of V4.1 to Megatron-LM leaves that matrix whole for this reason ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/transformer/experimental_attention_variant/deepseek_v4_hybrid_attention.py#L1175-L1183)). It also splits the indexer's 32 query heads ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/transformer/experimental_attention_variant/csa2.py#L912-L914)), and keeps the 8 groups of the output projection as one matrix ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/transformer/experimental_attention_variant/dsv4_batched_linear.py#L46-L52)). The report doesn't say what DeepSeek splits beyond the queries.

### Balancing the largest tables

Three sets of weights are tables rather than layers. The token embedding and the output head each hold 129,280 rows of 5,120 numbers. Engram's two tables each hold about 384 million rows of 256 ([chapter 14](14-engram.md)). A row belongs to one token or one n-gram, and a column is one feature. Together they hold 197.9 billion parameters, a quarter of the model (calculated). Adam would keep two numbers for each. The report names that memory, for Engram's new tables above all, as the reason for replacing it ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)).

Sinkhorn balancing follows Muon's plan with a different middle. It keeps momentum and takes the Nesterov mix, then balances the result instead of orthogonalising it ([V4.1 report, Algorithm 1](https://arxiv.org/html/2609.19969v1#S2.SS5)):

1. **Mask.** Measure each row's length, the square root of the sum of its squares, and set to zero every row whose length is at most 10⁻³ of the average.
2. **Balance.** Divide each row by its length, then each column by its length, and repeat, 11 divisions in all, ending with rows.
3. **Scale** by √n, the square root of the number of columns, so that each row has a root mean square of 1. That's √5,120 ≈ 71.6 for the embedding and the head, and 16 for Engram's tables.
4. **Step** by the learning rate times 0.18, the same factor as Muon's, without weight decay. Engram's tables take 5 times the learning rate ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

After balancing, every row and every column of the update has a root mean square close to 1 ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)). The row of a common token, whose gradient is large, moves no further than the row of a rare one.

Like Adam, the update sizes each part's step from that part's own gradients. Unlike Adam, it keeps one number for each entry, the momentum. In the report's words, "Like Muon, this approach requires only a momentum buffer while empirically outperforming Adam." Figure 18.3 balances a small update for six tokens and four features.

![Figure 18.3. A small update for six tokens and four features, before and after Sinkhorn balancing. Before, the row of the common token 'the' has a root mean square of 5.48, and that of the rare token 'zebra' 0.031. The row of 'aardvark', a token not seen for many steps, is shorter than 10⁻³ of the average row and is masked to zero. After 11 divisions, by rows and columns in turn, and scaling by √4 = 2, every other row, and every column over the five rows left, has a root mean square of 1.00.](figures/18-3-sinkhorn.svg)

*Figure 18.3. Balancing gives every row and every column of an update the same size, and leaves faded rows at zero.*

The name comes from the Sinkhorn-Knopp algorithm. That scales the rows and columns of a table of positive numbers in turn, until each adds up to what it should ([Scetbon et al., §4](https://arxiv.org/html/2502.06742v1#S4)). Balancing does the same to the squares of the update. mHC uses the original algorithm on its mixing tables ([chapter 13](13-the-residual-stream.md)).

What is the mask for? For rows that have faded. A token that hasn't appeared for a while gets no new gradient, and its row of momentum shrinks by 0.95 each step. Dividing such a row by its tiny length would blow it back up to full size. It would repeat its last direction long after the token was seen. With the mask, the row drops out once it's small enough.

On its own, a row's momentum falls below 10⁻³ of its last size 135 steps after its token last appeared (calculated). The threshold, though, is set against the average row. The open version that Megatron-LM's recipe uses says the mask keeps such rows at zero instead of amplifying their noise ([Emerging-Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/6ea4840300b7a0baea01ae45e04c7cba71f8e665/emerging_optimizers/orthogonalized_optimizers/sinkhorn_utils.py#L74-L91)).

Balancing rows and columns comes from SinkGD, which applies it to the gradients of linear layers with no momentum and no state at all. Training models of up to 1 billion parameters, its authors report a speed-up of 3 times over Adam, with far less memory ([Scetbon et al.](https://arxiv.org/abs/2502.06742)). V4.1 adds momentum and uses balancing on its tables, not its layers ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)).

Engram's 5 times follows the Engram paper, which trained its tables with Adam at 5 times the learning rate and without weight decay ([Engram paper, §4.1](https://arxiv.org/html/2601.07372v2#S4.SS1)). Why do the tables take no weight decay? The V4.1 report doesn't say. But take a number that no gradient touches. At the peak learning rate, decay of 0.1 would halve it every 26,660 steps, about 2.7 trillion tokens. At Engram's rate, that would go five times as fast (calculated). Rows of rare tokens and n-grams would shrink between the batches that use them.

### Relatives of the balanced update

The report names seven related methods and leaves a comparison for later. It notes that they may differ in how well they train and in how much they send between GPUs ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)):

- **Adafactor** replaces Adam's average square for every weight with their sums over each row and each column. It estimates each weight's average from those sums ([Shazeer and Stern](https://arxiv.org/abs/1804.04235)).
- **Adam-mini** gives each block of parameters one learning rate instead of one for each number, which halves Adam's memory ([Zhang et al.](https://arxiv.org/abs/2406.16793)). The report notes that it normalises the rows of the embedding and the head in its own way.
- **SRON** normalises each row of the gradient and keeps no state. Its paper couldn't be checked here, so this comes from its title in the report's list ([SRON](https://openreview.net/forum?id=BtQLBWr6zI)).
- **SCALE** normalises each column of the gradient and keeps momentum only for the output layer. It matches Adam with 35% to 45% of the memory ([Glentis et al.](https://arxiv.org/abs/2506.16659)).
- **RMNP** replaces Muon's Newton-Schulz steps with normalising rows. The work then grows with the size of the matrix, rather than its size times its smaller side ([Deng et al.](https://arxiv.org/abs/2603.20527)).
- **Nora** also works row by row, and keeps the length of each row of weights steady ([Yuan et al.](https://arxiv.org/abs/2605.03769)).
- **MOGA** normalises rows or columns, chosen so that the best learning rate stays the same as a network gets wider ([Xu et al.](https://arxiv.org/abs/2603.09952)).

### Who updates what

Put together, the report's rules give every part of the model one optimiser ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)):

- **Muon** takes every weight matrix of the layers: attention, experts, gates, compressors, indexers and mHC's mixing weights. It also takes Engram's projections and the projector that passes images to the model.
- **Sinkhorn balancing** takes the token embedding, the output head and Engram's tables.
- **AdamW** takes normalisation weights, biases, scaling factors and the other small parameters that aren't matrices.
- **No optimiser** trains the gates' biases. The load-balancing rule of [chapter 12](12-experts.md) adjusts them.
- **The vision encoder** stays frozen until the learning rate starts to fall. Only its final RMSNorm trains from the start, like the projector. After that, the whole encoder trains with a smaller rate, by an optimiser that isn't named ([chapter 15](15-images.md)).
- **The drafter** trains after pre-training ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [chapter 28](28-dspark-drafting-ahead.md)).

How much is that for each? Counted from the shard headers, Muon updates 550.6 billion parameters, 72.1% of the model, and Sinkhorn balancing 197.9 billion, 25.9%. AdamW updates only 602,224 (calculated, [the table below](#what-each-optimiser-updates)). Muon's matrices and the normalisation weights take weight decay. Biases, scaling factors and the tables don't ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)).

The **optimiser state**, the numbers kept from one step to the next, comes to 748.6 billion numbers. With Adam on the tables, the embedding and the head, it would be 946.5 billion.

### The learning rate

All three optimisers follow one schedule ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). The rate rises over the first 2,000 steps to 2.6 × 10⁻⁴ and holds until 28 trillion tokens. It falls along a cosine to 2.6 × 10⁻⁵ by 40 trillion, and holds there until 45 trillion. With a fixed batch of 100.6 million tokens, those points fall at steps 278,330, 397,614 and 447,316 (calculated).

How far does a step move the weights? At the peak, Muon and Sinkhorn balancing move them by 4.7 × 10⁻⁵ on average, and Engram's tables move by 2.3 × 10⁻⁴ (calculated). [Chapter 21](21-the-pre-training-run.md) follows the run itself.

## The blueprint page

This page has the optimisers: the settings that shape them, the values DeepSeek reports, the order of steps, the formulas, what each optimiser updates, and what changed since V4. DeepSeek's training code isn't public. The settings come from `config.json` ([1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)), and the nearest open training code is NVIDIA's port to Megatron-LM ([pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224)).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `vocab_size` | 129280 | Rows of the token embedding and of the output head, each balanced as one table | In the code |
| `hidden_size` | 5120 | Their columns. Their balanced update is multiplied by √5,120 | In the code |
| `tie_word_embeddings` | false | The embedding and the head are separate tables, each with its own momentum | In the code |
| `engram_layer_ids` | [1, 14] | The two layers whose Engram tables are balanced | In the code |
| `engram_num_embeddings` | [384006168, 384016682] | Rows of the two Engram tables | In the code |
| `engram_head_dim` | 256 | Their columns. Their balanced update is multiplied by √256 = 16 | In the code |
| `num_attention_heads` | 64 | Blocks that head-wise Muon splits the query matrix into | In the code |
| `head_dim` | 512 | Rows of each block | In the code |
| `q_lora_rank` | 1280 | Columns of each block | In the code |
| `num_key_value_heads` | 1 | One key head, so splitting the key matrix by head changes nothing | In the code |
| `index_n_heads` | 32 | Query heads of the indexer, which Megatron-LM's port splits too | In the code |
| `n_routed_experts` | 384 | Experts in a layer, each with three matrices that Muon updates one by one | In the code |

*In the code, from `text_config` in `config.json` ([file](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). V4 updates each expert's matrices on their own ([V4 report, §3.4.1](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS1)).*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| AdamW's β₁ and β₂ | 0.9 and 0.95 | V4.1 §4.2.2 |
| AdamW's ε | 10⁻²⁰ | V4.1 §4.2.2 |
| Weight decay | 0.1, for Muon's matrices and normalisation weights, not for biases, scaling factors or the tables | V4.1 §2.5 and §4.2.2 |
| Muon's momentum | 0.95, Nesterov | V4.1 §2.5 and §4.2.2 |
| Size of Muon's update | A root mean square of 0.18 | V4.1 §4.2.2 |
| Newton-Schulz | 8 steps of (3.4445, −4.7750, 2.0315), then 2 of (2, −1.5, 0.5) | V4 §2.4 |
| Split by head | Query and key weights | V4.1 §2.5 |
| Sinkhorn balancing | Momentum 0.95, Nesterov, the factor 0.18, no weight decay | V4.1 §2.5 and §4.2.2 |
| Divisions K, mask τ and ε | 11, 10⁻³ and 10⁻²⁰ | V4.1 §4.2.2 |
| Engram's learning rate | 5 times the base rate | V4.1 §4.2.2 |
| Learning rate | 2,000 steps up to 2.6 × 10⁻⁴, held to 28T tokens, cosine to 2.6 × 10⁻⁵ by 40T, held to 45T | V4.1 §4.2.2 |
| Batch | 100.6 million tokens throughout | V4.1 §4.2.2 |
| Vision encoder | Frozen until the learning rate falls, except its final RMSNorm, then a smaller rate | V4.1 §2.5 |

### Order of steps

Status: reported, from the V4.1 report's §2.5 and §4.2.2 and the V4 report's §2.4. The order of the groups is a choice made here. Each group updates only its own parameters from its own gradients, so the order doesn't change the result.

1. **Gradients.** Run the backward pass over the batch of 100.6 million tokens, and sum each gradient across GPUs ([chapter 20](20-splitting-the-model-across-gpus.md)).
2. **Muon**, for each weight matrix and for each head's block of the query matrix. Update the momentum, take the Nesterov mix, divide it by its length and run 10 Newton-Schulz steps. Multiply by √max(n, m) × 0.18, then decay the weights and step.
3. **Sinkhorn balancing**, for the embedding, the head and Engram's two tables. Update the momentum, take the Nesterov mix and mask faded rows. Divide rows and columns 11 times and multiply by √n. Then step by 0.18 times the learning rate, 5 times more for Engram.
4. **AdamW**, for the rest. Update both averages, step, and decay the normalisation weights.
5. **Balance the experts.** Adjust each gate's biases by the load-balancing rule ([chapter 12](12-experts.md)).
6. **Set the learning rate** for the next step from the schedule.

### Formulas

The same steps again, where `G` and `g` are gradients and `η` is the learning rate:

```text
Muon, for each matrix of n × m, and for each head's block of the query matrix:
M ← 0.95·M + G                                momentum, one number kept per weight
X ← 0.95·M + G                                the Nesterov mix
X ← X / ‖X‖                                   ‖X‖: the root of the sum of squares
X ← a·X + b·(XXᵀ)·X + c·(XXᵀ)²·X              each σ becomes aσ + bσ³ + cσ⁵
(a, b, c) = (3.4445, −4.7750, 2.0315)         steps 1 to 8
(a, b, c) = (2, −1.5, 0.5)                    steps 9 and 10
W ← W − 0.1·η·W − 0.18·√max(n, m)·η·X         decay, then a step of RMS 0.18·η

Sinkhorn balancing, for each table of m rows × n columns:
M ← 0.95·M + 0.05·G                           momentum, one number kept per weight
U ← 0.95·M + 0.05·G                           the Nesterov mix
U[i] ← 0 if ‖U[i]‖ ≤ 10⁻³ × mean ‖U[k]‖       faded rows masked
U ← U by rows, columns, rows, ..., rows       11 divisions by length
W ← W − 0.18·s·η·√n·U                         s = 5 for Engram's tables, else 1

AdamW, for each vector:
m ← 0.9·m + 0.1·g                             the average gradient
v ← 0.95·v + 0.05·g²                          the average square
w ← w − η·m′ / (√v′ + 10⁻²⁰)                  m′, v′: corrected for starting at 0
w ← w − 0.1·η·w                               normalisation weights only

saved = 196,613,849,600 × (2 − 1)             numbers on Engram's tables
      = 393.2 GB in BF16, 786.5 GB in FP32
work  = 10 × (4nm² + 2m³)                     Newton-Schulz on n × m, m ≤ n
      = 0.64% of a step                       for V4.1-Flash, with heads split
```

The two kinds of momentum differ only by a factor of 0.05, which the division by length removes (calculated). The Megatron-LM recipe for V4.1 sets the same optimiser values, with the Newton-Schulz coefficients and Sinkhorn balancing from NVIDIA's library ([recipe](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/moe_recipes/deepseek_v41_flash/gb300/mxfp8_THD64K_128GPU_TP1PP1EP64CP16.yaml#L373-L401), [coefficients](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/6ea4840300b7a0baea01ae45e04c7cba71f8e665/emerging_optimizers/orthogonalized_optimizers/muon_utils.py#L79-L81)). It gives Engram's 5 times to the tables alone ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/models/deepseek_v41/engram.py#L193-L195)), and treats Engram's gate weights as normalisation weights ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/models/deepseek_v41/engram.py#L220-L226)).

### What each optimiser updates

| Optimiser | What it updates | Parameters | Numbers kept for each | Weight decay |
|---|---|---|---|---|
| Muon | Every weight matrix of the 40 layers: attention, experts, gates, compressors, indexers and mHC's mixing weights, plus Engram's projections and the projector | 550,629,801,984 | 1 | 0.1 |
| Sinkhorn balancing | The token embedding, the output head and Engram's two tables | 197,937,676,800 | 1 | None |
| AdamW | Normalisation weights (among them the vision encoder's final RMSNorm), Engram's gate weights, attention sinks, mHC's fixed values and scales, the projector's biases and the image markers | 602,224 | 2 | 0.1, for normalisation weights |
| Load-balancing rule | The gates' biases, for text and for images | 30,720 | None | None |
| Not named | The rest of the vision encoder, frozen until the learning rate falls | 411,841,536 | Not stated | Not stated |
| Trained after pre-training | The drafter | 14,225,362,530 | Not stated | Not stated |
| **In all** | | **763,205,315,794** | | |

*Calculated from the shard headers of 1214, with the rules of V4.1 §2.5 and §4.2.2 and V4 §2.4.*

Three placements are readings of those rules rather than statements. mHC's mixing weights are with Muon. The image markers and Engram's gate weights are with AdamW. The gate weights are stored as 4 × 5,120, but they start at 1 and scale normalised vectors, as normalisation weights do ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L347-L360)). The 1,024 weights of the vision encoder's final RMSNorm are with AdamW because they train from the start (§2.5).

Under this map, the optimisers keep 748,568,683,232 numbers between steps. With Adam on the tables, the embedding and the head, they would keep 946,506,360,032 (calculated).

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Token embedding and output head | AdamW | Sinkhorn balancing, without weight decay |
| Engram's tables | No Engram | Sinkhorn balancing, 5 times the learning rate, without weight decay |
| Engram's projections and the projector | No Engram or images | Muon |
| Query weights | One Muon update for the matrix | One for each of the 64 heads |
| Vision encoder | No images | Frozen until the learning rate falls, except its final RMSNorm, then a smaller rate |
| Peak and final learning rate | 2.7 × 10⁻⁴ and 2.7 × 10⁻⁵ | 2.6 × 10⁻⁴ and 2.6 × 10⁻⁵ |
| Decay | A cosine, near the end | A cosine from 28T to 40T tokens, then held to 45T |
| Batch | Raised to 75.5 million tokens | 100.6 million from the start |
| Tokens | 32 trillion | 45 trillion |
| AdamW's values, Muon's momentum and the factor 0.18 | 0.9, 0.95, 10⁻²⁰, 0.1, 0.95 and 0.18 | The same |
| Newton-Schulz | 8 steps, then 2 | Not restated, as V4.1 builds on V4's settings |

*Status: reported, from the V4 report's [§2.4](https://arxiv.org/html/2606.19348v1#S2.SS4) and [§4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2), and the V4.1 report's [§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5) and [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2).*

## The reader's check

How much memory does Sinkhorn balancing save on Engram's tables? You need:

- 196,613,849,600 parameters in the two tables ([chapter 14](14-engram.md)).
- Adam keeps two numbers for each parameter, and a momentum update keeps one.
- 2 bytes a number in BF16, and 4 in FP32.

Try it before reading on.

| | Adam | Sinkhorn balancing |
|---|---|---|
| Numbers kept for each parameter | 2 | 1 |
| Numbers for the tables | 393,227,699,200 | 196,613,849,600 |
| In BF16 | 786.5 GB | 393.2 GB |
| In FP32 | 1,572.9 GB | 786.5 GB |

So the tables need 196.6 billion fewer numbers: 393.2 GB less in BF16, or 786.5 GB less in FP32 (calculated). The embedding and the head save another 1.3 billion. The format V4.1 keeps its momentum in isn't stated. V3 kept Adam's two averages in BF16 ([V3 report, §3.3.3](https://arxiv.org/html/2412.19437v2#S3.SS3.SSS3)).

**A second check.** Two heads read the same input. Their gradient rows are [6, 8, 0] and [0.6, 0.8, 0]. What does each row become under one Muon update for both heads, and under head-wise Muon? Leave out the scaling by √max(n, m) and 0.18.

The stacked matrix has rank 1, so orthogonalising divides it by its length, √(36 + 64 + 0.36 + 0.64) = √101 ≈ 10.05. One update gives [0.597, 0.796, 0] and [0.0597, 0.0796, 0], so the quiet head still moves a tenth as far as the loud one. Head-wise, each row is divided by its own length, 10 and 1, and both become [0.6, 0.8, 0] (calculated).

## What isn't public

- **The formats of the optimiser state.** V3 kept Adam's averages in BF16 and the master copy of the weights in FP32 ([V3 report, §3.3.3](https://arxiv.org/html/2412.19437v2#S3.SS3.SSS3)). V4 keeps master weights in FP32 for its experts ([V4 report, §5.2.1](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS1)). V4.1 gives no formats. Its state alone could take 1.5 TB in BF16 or 3.0 TB in FP32 (calculated).
- **The optimisers of the encoder and the drafter.** Which optimiser trains the vision encoder once it's unfrozen, and how much smaller is its learning rate? DeepSeek changed the encoder's patch embedding so that Muon could train it ([V4.1 report, §2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1)), which suggests Muon. How the drafter is trained after pre-training isn't stated either.
- **Exactly what is split and balanced.** Are the indexer's queries and the groups of the output projection split by head? Is each layer's Engram table balanced whole, or in its 24 ranges, one for each run length and hash head? Does 5 times the learning rate cover Engram's projections, or only its tables? The report doesn't say.
- **Gradient clipping.** V3 capped the total length of the gradients at 1.0 ([V3 report, §4.2](https://arxiv.org/html/2412.19437v2#S4.SS2)). The V4 and V4.1 reports don't mention clipping. Megatron-LM's benchmark recipe caps it at 1.0, but its schedule is a short test, not DeepSeek's.
- **The evidence.** The report says head-wise Muon beat one update for each matrix and that Sinkhorn balancing beat Adam, without numbers. It doesn't say whether V4.1 changed V4's Newton-Schulz steps. GLM-5's table is the nearest public measurement of splitting by head.

## Next

The optimisers finish the recipe for a training step: a batch in, gradients out, every weight changed. [Chapter 19](19-kernels.md) turns to the kernels, the small programs on the GPUs. They do the work of each step, from the experts' multiplications to Muon's.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.1, §2.1.1, §2.5, §4.2.2 | The three optimisers, head-wise Muon, Sinkhorn balancing and its algorithm, what takes weight decay, the vision encoder's training, the patch embedding changed for Muon, the drafter trained later, the settings and the schedule | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §2.4, §3.4.1, §4.2.2, §5.2.1 | Muon in V4, hybrid Newton-Schulz, the factor 0.18, no QK-Clip, experts updated one by one, BF16 multiplications, V4-Flash's settings and its master weights in FP32 | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §3.3.3, §4.2 | Adam's averages in BF16, and gradients clipped at 1.0 | `deepseek2024v3` |
| [Keller Jordan's post on Muon](https://kellerjordan.github.io/posts/muon/) | Muon, its Newton-Schulz coefficients, why to orthogonalise, its cost, and AdamW for the embedding and the head | `jordan2024muon` |
| [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982), §2.2 | Weight decay for Muon, the size of an orthogonal update, Adam's update size, the factor 0.2, and 10 steps against 5 | `liu2025muon` |
| [Deriving Muon](https://jeremybernste.in/writing/deriving-muon) | Muon as the steepest step under a measure of output change, and why embeddings fall outside it | `bernstein2025muon` |
| [Jianlin Su's post on Muon](https://kexue.fm/archives/10592) | A cross-check, read in machine translation: scaling the loss, and a matrix of one column | `su2024muon` |
| [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | AdamW | `loshchilov2017adamw` |
| [Nesterov's paper of 1983](https://www.mathnet.ru/eng/dan46009) | Nesterov momentum | `nesterov1983` |
| [Why Transformers Need Adam: A Hessian Perspective](https://arxiv.org/abs/2402.16788) | Parts of a Transformer that differ, and one learning rate for all | `zhang2024whyadam` |
| [On the Principles Behind Neural Network Optimizers](https://arxiv.org/abs/2608.16760), §3.2 | Heads as a source of blocks in the curvature | `zhang2026principles` |
| [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653), §2.5 | Muon split by head, and why it helps | `kimi2026k3` |
| [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763), §2.1 | Muon Split and its benchmarks | `zeng2026glm5` |
| [Gradient Multi-Normalization for Stateless and Scalable LLM Training](https://arxiv.org/abs/2502.06742), §4 | SinkGD: balancing rows and columns, with no state | `scetbon2025sinkgd` |
| [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372), §4.1 | Adam at 5 times the learning rate for the tables, without weight decay | `cheng2026engram` |
| [Adafactor: Adaptive Learning Rates with Sublinear Memory Cost](https://arxiv.org/abs/1804.04235) | Sums over rows and columns in place of Adam's average square for every weight | `shazeer2018adafactor` |
| [Adam-mini: Use Fewer Learning Rates To Gain More](https://arxiv.org/abs/2406.16793) | One learning rate for each block | `zhang2024adammini` |
| [SRON: State-free LLM Training via Row-wise Gradient Normalization](https://openreview.net/forum?id=BtQLBWr6zI) | Rows normalised without state, as the report lists it | `wen2025sron` |
| [Memory-Efficient LLM Pretraining via Minimalist Optimizer Design](https://arxiv.org/abs/2506.16659) | SCALE | `glentis2025minimalist` |
| [RMNP: Row-Momentum Normalized Preconditioning for Scalable Matrix-Based Optimization](https://arxiv.org/abs/2603.20527) | Rows instead of Newton-Schulz | `deng2026rmnp` |
| [Nora: Normalized Orthogonal Row Alignment for Scalable Matrix Optimizer](https://arxiv.org/abs/2605.03769) | Rows of steady length | `yuan2026nora` |
| [On the Width Scaling of Neural Optimizers Under Matrix Operator Norms I: Row/Column Normalization and Hyperparameter Transfer](https://arxiv.org/abs/2603.09952) | MOGA | `xu2026width` |
| [Megatron-LM pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224) | NVIDIA's open port: the recipe's settings, the heads it splits, the output projection kept whole, and Engram's rate and gate weights | `megatron2026v41` |
| [Emerging-Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers) | The library the port's recipe uses: V4's coefficients, and Sinkhorn balancing as Algorithm 1 gives it | `nvidia2025emergingopt` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `config.json`, the shapes in the shard headers, and Engram's gate weights in `inference/model.py` | `deepseek2026v41flash1214` |
