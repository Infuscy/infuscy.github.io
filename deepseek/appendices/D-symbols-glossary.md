# Appendix D. Symbols and glossary

*Appendix. First draft, 22 December 2026. [The outline](../outline.md) lists all chapters and appendices.*

This appendix has two lists for looking things up. The first explains the letters in the formulas, and the second the words that the book uses in a special sense. Both link to the chapter where the full explanation is.

## Signs with one meaning

These mean the same in every chapter.

| Sign | What it stands for |
|---|---|
| `·` | The dot product of two vectors, or a vector times a matrix. Between two plain numbers it multiplies |
| `⊙`, `*` | Two lists multiplied number by number |
| `Σ` | The sum of what follows |
| `√`, `sqrt` | The square root |
| `‖X‖` | The length of a vector or a matrix: the root of the sum of its squares |
| `⌈x⌉`, `ceil(x)` | x rounded up to a whole number |
| `e^x`, `exp(x)` | The number e, about 2.718, to the power of x |
| `ln`, `log₂` | Logarithms: the power of e, or of 2, that gives the number |
| `max`, `min` | The largest and the smallest |
| `sign(x)` | 1 for a positive number, −1 for a negative one |
| `clip(x, a, b)` | x, but at least a and at most b |
| `softmax` | Turns a list of scores into shares that add up to 1 ([chapter 3](../chapters/03-predicting-the-next-token.md#from-a-vector-to-a-guess)) |
| `sigmoid(x)` | Squeezes any number into the range from 0 to 1 |
| `SiLU(x)` | The smoother bend: x times `sigmoid(x)` ([chapter 4](../chapters/04-the-transformer.md#working-on-each-token-alone)) |
| `mod`, `xor` | The remainder of a division, and a comparison of two numbers bit by bit |
| `x_t`, `x[t]` | One item of a list, here number t |

K and M need some care. For the length of a text, 64K means 65,536 tokens and 1M means 1,048,576, which are powers of two. Everywhere else, M means a million. B is a billion, and T a trillion, 10¹².

## Letters, chapter by chapter

A letter belongs to its chapter. The same one can stand for something else in another, because each chapter stays close to the reports and the papers that it explains. The first six chapters explain their few letters on the spot.

| Chapter | Symbol | What it stands for |
|---|---|---|
| [7](../chapters/07-smaller-entries.md#order-of-steps) | `x` | A token's vector, 5,120 numbers |
|  | `u` | The same, shortened to 1,280 numbers for the queries |
|  | `q_h` | The query of head h |
|  | `e_t`, `e_j` | The stored entry of token t, or of token j |
|  | `rot(t, …)` | Turns the numbers that carry position by the angles of token t |
|  | `s_hj`, `a_hj` | The score that head h gives to entry j, and its weight after the softmax |
|  | `sink_h` | The sink of head h |
|  | `o_h` | What head h collects |
|  | `p_g` | The shortened results of the heads in group g |
|  | `y` | The result of attention |
|  | `Wq_a`, `Wq_b`, `Wkv`, `Wo_a`, `Wo_b` | The matrices for the queries, the entry and the results |
| [8](../chapters/08-fewer-entries.md#order-of-steps) | `c_t`, `z_t` | What token t brings to a merged entry, and how much it counts there |
|  | `e_j`, `ê_j` | Merged entry j, before and after rounding |
|  | `k_j` | Its index key |
|  | `round4` | Rounds to FP4 |
|  | `q_h`, `w_h` | The index query of head h, and the weight of that head |
|  | `I_j` | The total score of entry j |
|  | `S_t` | The 512 entries chosen for token t |
|  | `view` | All entries that token t reads |
|  | `Wc`, `Wg`, `Wk`, `WqI`, `Ww` | The matrices for these steps |
| [9](../chapters/09-reading-with-half-the-network.md#order-of-steps) | `h_t` | Layer 19's output for token t |
|  | `mix` | Adds up the four copies |
|  | `c_t` | Layer 20's entry for token t |
|  | `N` | Tokens in the prompt |
|  | `s` | Where the replay starts |
|  | `window(i)` | The window of token i |
| [10](../chapters/10-fewer-layers-that-store.md#order-of-steps) | `b`, `s_b` | A block of 8 entries, and its score |
|  | `pool_t` | The candidate pool of token t |
|  | `I20_j`, `I_l,j` | The score that layer 20, or layer l, gives to entry j |
|  | `k20_j` | Layer 20's index key for entry j |
|  | `S_l,t` | The 512 entries that layer l chooses for token t |
| [11](../chapters/11-fewer-bits.md#order-of-steps) | `g` | A group of numbers that share a scale |
|  | `a` | The largest of them, without its sign |
|  | `s`, `c` | The scale, and the code stored for a number |
|  | `x'` | The number read back |
| [12](../chapters/12-experts.md#order-of-steps) | `w_i`, `z_i` | Row i of the gate, and its sum for a token |
|  | `s_i`, `b_i` | The score of expert i, and its bias |
|  | `S` | The 6 experts chosen |
|  | `g_i` | The weight of chosen expert i |
|  | `E_i`, `E_shared` | Expert i, and the shared expert |
|  | `W1`, `W2`, `W3` | The three matrices of an expert |
| [13](../chapters/13-the-residual-stream.md#order-of-steps) | `X`, `X'` | The four copies before and after a sublayer |
|  | `v` | All four, laid end to end |
|  | `z` | 24 raw numbers made from them |
|  | `W`, `f1`, `f2`, `f3`, `s` | Learned weights |
|  | `a`, `a_prev` | The input weights for the next sublayer, and those from the one before |
|  | `c` | The output weights |
|  | `M`, `B` | The mixing table, raw and balanced |
|  | `u`, `y` | What the sublayer reads and what it gives |
|  | `F` | The sublayer itself |
| [14](../chapters/14-engram.md#order-of-steps) | `x[t]` | The group of tokens with the same plain text that token t belongs to |
|  | `g[k]` | The group of the token k places back |
|  | `M0` | The first of four fixed multipliers for hashing |
|  | `m[n]` | The hash of the last n tokens |
|  | `p[n, j]`, `start[n, j]` | For run length n and hash head j: the prime number of rows, and the first row |
|  | `r[n, j]` | The row to read |
|  | `e` | The 24 rows, end to end |
|  | `k0..k3`, `v` | Four keys and one value made from them |
|  | `h[c]`, `h'[c]` | Copy c before and after |
|  | `s[c]`, `a[c]` | The score and the gate of copy c |
|  | `R` | RMSNorm |
| [15](../chapters/15-images.md#order-of-steps) | `H`, `W` | Height and width of the picture in pixels |
|  | `h`, `w` | Patches down and across |
|  | `n_h`, `n_w` | Image tokens down and across |
|  | `x[i]`, `z[i]` | The pixels of patch i, and its vector |
|  | `P`, `p` | The matrix and the bias that turn one into the other |
|  | `u[j]`, `t[j]` | The nine patches of block j end to end, and the image token made from them |
|  | `A`, `a`, `B`, `b` | Matrices and biases of the projector |
|  | `angle[k]` | How far pair k of a head's numbers is turned |
| [16](../chapters/16-the-whole-model.md#order-of-steps) | `X` | Parameters of one expert |
|  | `A` | Parameters of attention in a layer |
|  | `P` | Parameters of the whole model |
|  | `T` | Parameters in Engram's tables |
|  | `work(n)` | Arithmetic for a token after n others, weighted by format |
|  | `M`, `R`, `S(n)` | Its parts: matrices, entries read and entries scored |
| [17](../chapters/17-data.md#order-of-steps) | `s` | How alike two documents are, from 0 to 1 |
| [18](../chapters/18-optimisers.md#order-of-steps) | `W`, `G` | A matrix of weights, and its gradient |
|  | `M` | The momentum |
|  | `X`, `U` | The update on its way to the weights |
|  | `η` | The learning rate |
|  | `σ` | A singular value of the update |
|  | `n`, `m` | The sides of the matrix |
|  | `w`, `g`, `m`, `v` | For AdamW: a weight, its gradient and the two averages |
|  | `s` | 5 for Engram's tables, otherwise 1 |
| [19](../chapters/19-kernels.md#order-of-steps) | `h`, `d` | The widths outside and inside an expert |
|  | `V_comp`, `V_comm` | Arithmetic for a token, and bytes sent for it |
|  | `C / B` | Arithmetic per second for each byte per second |
|  | `k`, `N` | How many scores to keep, and out of how many |
|  | `B`, `B₂` | The size of a block, and the room beyond k |
|  | `W` | How many candidates the cuts handle |
|  | `Hₘ` | 1 + 1/2 + … + 1/m |
| [20](../chapters/20-splitting-the-model-across-gpus.md#order-of-steps) | `m` | Tokens that share an entry |
|  | `s` | Tokens on each GPU |
|  | `cp_size` | GPUs that share a text |
|  | `ρ`, `C` | Bytes to load and arithmetic to do for a token |
|  | `B_IO`, `B_GPU` | How fast each of these goes |
|  | `PP` | Pipeline stages |
|  | `F`, `B`, `W` | Times of the forward pass, the backward pass, and the backward pass for the weights alone |
|  | `P` | Trained parameters |
| [21](../chapters/21-the-pre-training-run.md#formulas) | `T` | Tokens read so far |
|  | `step(T)`, `rate(T)` | The number of the step, and its learning rate |
|  | `x` | How far the decay has come, from 0 to 1 |
|  | `C` | The arithmetic of a run |
|  | `s` | The share of the run with Anticipatory Routing |
| [24](../chapters/24-post-training-v41.md#formulas) | `b`, `b_min` | The effort, and the lowest one used in training |
|  | `k(b)`, `k₀` | The price of length at effort b, and at the lowest |
|  | `τ` | How much the effort must rise for the price to fall to 1/e |
|  | `λ` | Sets τ from the gaps between the efforts used |
|  | `L_norm` | The number of tokens that costs k(b) |
|  | `C_max` | The most that length can cost |
|  | `wᵢ` | How much teacher i counts |
| [25](../chapters/25-training-agents-at-scale.md#formulas) | `score(j)` | The score of attempt j |
| [27](../chapters/27-keeping-the-cache-for-days.md#formulas) | `L` | Tokens in the prompt |
|  | `P` | The place from which reading starts |
| [28](../chapters/28-dspark-drafting-ahead.md#formulas) | `h_k` | The drafter's vector at place k |
|  | `W1`, `W2` | The two narrow tables of the Markov head |
|  | `w` | The weights of the confidence head |
|  | `p`, `q` | The probabilities of the main network and of the drafter |
| [30](../chapters/30-what-changed-in-1214.md#formulas) | `a`, `b` | The same weights in two versions |
|  | `s₁`, `s₂` | The standard errors of two scores |

## Glossary

The link leads to the place where the book introduces the word.

| Word | Meaning | Chapter |
|---|---|---|
| **Ablation** | A trial that changes one thing and keeps the rest, to see what that one thing does. | [21](../chapters/21-the-pre-training-run.md#trials-at-smaller-sizes) |
| **Activations** | The numbers that a network works out on its way. Training keeps many of them for the backward pass. | [6](../chapters/06-training-on-many-machines.md#what-training-keeps) |
| **Adam, AdamW** | An optimiser that keeps two averages for every weight. AdamW also pulls the weights towards zero. | [18](../chapters/18-optimisers.md#steps-the-size-of-adams) |
| **Advantage** | How much better an answer scored than expected. It decides how hard training pushes, and in which direction. | [23](../chapters/23-learning-from-rewards.md#better-than-what) |
| **Agent** | A program in which a model works on a task with tools, in many turns. | [1](../chapters/01-the-model-youre-going-to-build.md) |
| **Anticipatory Routing** | DeepSeek's remedy for jumps of the loss in V4. The experts for a step are chosen with older weights of the gate. | [21](../chapters/21-the-pre-training-run.md#when-the-loss-jumps) |
| **Asynchronous training** | Training that doesn't wait for unfinished attempts of the agents. They go on with the newer model. | [25](../chapters/25-training-agents-at-scale.md#dont-wait-for-the-slowest) |
| **Attention** | The part of a layer that lets a token collect information from the tokens before it. | [4](../chapters/04-the-transformer.md#how-it-works) |
| **Attention sink** | An extra score in each head that belongs to no token. Weight that no entry deserves goes there. | [8](../chapters/08-fewer-entries.md#the-sink) |
| **Backpropagation** | The method that finds the slopes of all weights in one sweep, from the loss back to the inputs. | [2](../chapters/02-networks-that-learn.md#all-slopes-in-one-sweep) |
| **Bandwidth** | How many bytes a second can be read from a memory, or sent over a link. | [5](../chapters/05-the-machine.md#where-the-numbers-live) |
| **Base model** | The model at the end of pre-training. It continues texts, but hasn't learned to answer. | [21](../chapters/21-the-pre-training-run.md#judging-a-base-model) |
| **Baseline** | The number taken off a score to get the advantage, often the average of a group of answers. | [23](../chapters/23-learning-from-rewards.md#better-than-what) |
| **Batch** | The examples that one training step averages over. In serving, the answers that a GPU works on together. | [2](../chapters/02-networks-that-learn.md#many-examples) |
| **Batch invariance** | The property that a token's output is the same, bit for bit, whatever else is in the batch. | [19](../chapters/19-kernels.md#the-same-bits-every-time) |
| **Benchmark** | A fixed set of tasks, with a way to check each answer. | [29](../chapters/29-measuring-the-model.md#what-a-score-counts) |
| **BF16** | A number format of 16 bits, with the range of FP32 and fewer digits. | [5](../chapters/05-the-machine.md#smaller-numbers) |
| **Bias** | A fixed number added to a sum. In a gate, the number that helps an expert to be chosen more often, or less. | [2](../chapters/02-networks-that-learn.md#what-the-bend-is-for) |
| **Bits per byte** | The surprise of a model on a text, divided by the text's length in bytes. Lower is better. | [3](../chapters/03-predicting-the-next-token.md#how-good-was-the-guess) |
| **Bounded replay** | Rebuilding lost windows from the last 128 tokens only, which is quick and nearly right. | [9](../chapters/09-reading-with-half-the-network.md#bounded-replay) |
| **Bubble** | Time in which the GPUs of a pipeline wait, because the first pieces haven't arrived or the last ones have left. | [6](../chapters/06-training-on-many-machines.md#splitting-the-layers) |
| **Byte-pair encoding, BPE** | The method that builds a vocabulary by joining the most frequent pair of tokens, again and again. | [3](../chapters/03-predicting-the-next-token.md#cutting-text-into-tokens) |
| **Candidate pool** | The 2,048 blocks of entries that layer 20 picks for each token. Later Reindex layers choose only from these. | [10](../chapters/10-fewer-layers-that-store.md#a-smaller-pool-for-later-searches) |
| **Causal Encoder-Decoder, CED** | V4.1's split of its 40 layers. The first 20 read the text, and the last 20 are needed only for writing. | [9](../chapters/09-reading-with-half-the-network.md#what-v41-changed) |
| **Causal mask** | The rule that a token sees only itself and the tokens before it. | [4](../chapters/04-the-transformer.md#no-looking-ahead) |
| **Checkpoint** | A saved state of a model, from which training or serving can start again. | [21](../chapters/21-the-pre-training-run.md#when-a-machine-fails) |
| **Chinchilla** | A model from 2022. It showed that a fixed budget is best spent on fewer weights and more data than was usual. | [6](../chapters/06-training-on-many-machines.md#size-or-data) |
| **Clipping** | A limit on how far a number may go. In PPO and GRPO it limits how much one step can change the model. | [23](../chapters/23-learning-from-rewards.md#ppo-small-steps) |
| **Compressed Sparse Attention, CSA** | V4's attention in which neighbouring tokens share an entry and each token reads only 512 entries. | [8](../chapters/08-fewer-entries.md#merging-neighbours) |
| **Confidence head** | The part of the drafter that says how likely each guess is to be kept. | [28](../chapters/28-dspark-drafting-ahead.md#how-sure-is-each-guess) |
| **Constrained decoding** | Writing in which only tokens that fit a rule are allowed, such as the form of a tool call. | [22](../chapters/22-what-the-model-reads-and-writes.md#reading-the-reply) |
| **Context parallelism** | Splitting a long text into stretches, one for each GPU. | [6](../chapters/06-training-on-many-machines.md#splitting-the-experts-or-the-text) |
| **Copies** | The four versions of a token's vector that run through V4 and V4.1 side by side. | [13](../chapters/13-the-residual-stream.md#four-copies-hyper-connections) |
| **Cosine similarity** | A measure of how alike two vectors are. It compares their directions and ignores their lengths. | [3](../chapters/03-predicting-the-next-token.md#from-tokens-to-vectors) |
| **Cross-entropy** | Another name for surprise. | [3](../chapters/03-predicting-the-next-token.md#how-good-was-the-guess) |
| **CSA2** | Compressed Sparse Attention 2, V4.1's version of CSA. Later layers borrow the entries and the choices of earlier ones. | [10](../chapters/10-fewer-layers-that-store.md#the-layer-map) |
| **Data parallelism** | Giving each GPU, or group of GPUs, a whole copy of the model and a share of the batch. | [6](../chapters/06-training-on-many-machines.md#splitting-the-batch) |
| **Decode** | Writing an answer, one token after another. | [9](../chapters/09-reading-with-half-the-network.md) |
| **Decoder** | The last 20 layers of V4.1, which are needed for writing. In older models, the part that writes a translation. | [9](../chapters/09-reading-with-half-the-network.md#what-v41-changed) |
| **DeepInfer** | DeepSeek's software for serving its models, published without some of its parts. | [26](../chapters/26-running-the-model.md#how-it-works) |
| **Distillation** | Training a model on what another model, the teacher, would write. | [23](../chapters/23-learning-from-rewards.md#learning-from-a-teacher) |
| **Dot product** | Two vectors multiplied number by number, and the results added up. | [2](../chapters/02-networks-that-learn.md#numbers-in-numbers-out) |
| **Drafter** | A small network that guesses the next few tokens, so that the main network only has to check them. | [28](../chapters/28-dspark-drafting-ahead.md#guess-and-check) |
| **DSec** | DeepSeek's platform for the sandboxes in which agents train. | [25](../chapters/25-training-agents-at-scale.md#a-computer-for-every-attempt) |
| **DSpark** | V4.1's drafter. It guesses five tokens in a round. | [28](../chapters/28-dspark-drafting-ahead.md#the-drafter) |
| **E2M1, E4M3, E8M0** | Number formats, named after their bits for the exponent and the mantissa. The first is FP4, the second FP8, and the third is used only for scales. | [11](../chapters/11-fewer-bits.md#what-a-number-in-bits-can-hold) |
| **Effort** | A number from 1 to 100 in the prompt. It tells the model how long to think. | [24](../chapters/24-post-training-v41.md#one-number-for-effort) |
| **Embedding** | The usual name for a token's row in the word table. | [3](../chapters/03-predicting-the-next-token.md#from-tokens-to-vectors) |
| **Encoder** | The first 20 layers of V4.1, which read the text. Also the network that turns pictures into vectors. | [9](../chapters/09-reading-with-half-the-network.md#what-v41-changed) |
| **Engram** | Two large tables in which V4.1 looks up runs of two to four tokens. | [14](../chapters/14-engram.md) |
| **Entry** | What one layer stores for one token, or for a small group of tokens. | [7](../chapters/07-smaller-entries.md) |
| **Epoch** | One pass through all the training examples. | [2](../chapters/02-networks-that-learn.md#many-examples) |
| **Expert** | One of many small networks in a layer. Each token goes to only a few of them. | [12](../chapters/12-experts.md#from-one-network-to-many) |
| **Expert parallelism** | Spreading the experts of each layer over many GPUs. | [6](../chapters/06-training-on-many-machines.md#splitting-the-experts-or-the-text) |
| **Exponent** | The part of a number format that sets how large the number is. | [5](../chapters/05-the-machine.md#smaller-numbers) |
| **Feed-forward network** | The part of a layer that works on each token alone. | [4](../chapters/04-the-transformer.md#how-it-works) |
| **Fill-in-the-middle** | Training texts with their middle moved to the end, so that the model learns to fill gaps. | [17](../chapters/17-data.md#pack) |
| **Fingerprint** | A long number worked out from a file's content. Files with the same one are the same. | [30](../chapters/30-what-changed-in-1214.md#compare-the-files-first) |
| **Full, Reindex, Reuse, Window** | The four kinds of layer in V4.1. They differ in whether they make entries, choose entries, borrow both or use neither. | [10](../chapters/10-fewer-layers-that-store.md#the-layer-map) |
| **Gate** | The small part of a layer that picks the experts for each token. Engram has gates too, which set how much each copy gets of what it finds. | [12](../chapters/12-experts.md#from-one-network-to-many) |
| **Generative reward model** | A language model as a judge. It writes down its reasons before it gives a score. | [24](../chapters/24-post-training-v41.md#who-judges) |
| **Gradient** | The slopes of all weights together. | [2](../chapters/02-networks-that-learn.md#what-each-weight-does-to-the-loss) |
| **Gradient descent** | Learning by moving each weight a small step against its slope. | [2](../chapters/02-networks-that-learn.md#one-step-downhill) |
| **Greedy decoding** | Always taking the likeliest next token. | [3](../chapters/03-predicting-the-next-token.md#writing-one-token-at-a-time) |
| **GRPO** | Group Relative Policy Optimization. It writes several answers to the same question and compares each with their average. | [23](../chapters/23-learning-from-rewards.md#grpo-compare-answers-to-the-same-question) |
| **Hash heads** | Engram's eight ways to turn a run of tokens into a row number. Two runs that share a row in one rarely share it in all. | [14](../chapters/14-engram.md#several-hash-heads) |
| **Head** | One of several attentions that work side by side in a layer, each with queries of its own. | [4](../chapters/04-the-transformer.md#many-heads) |
| **Head-wise Muon** | Muon applied to each head's part of the query matrix on its own. | [18](../chapters/18-optimisers.md#splitting-by-head) |
| **Heavily Compressed Attention, HCA** | V4's attention in which 128 tokens share one entry and all entries are read. V4.1 doesn't have it. | [8](../chapters/08-fewer-entries.md#merging-neighbours) |
| **Hyper-Connections** | A design in which several copies of the vector run through the network and are mixed at each step. | [13](../chapters/13-the-residual-stream.md#four-copies-hyper-connections) |
| **Image tokens** | The vectors that stand for a picture in the text. Each covers 42 × 42 pixels. | [15](../chapters/15-images.md#from-patches-to-tokens) |
| **Index key** | A short list of 128 numbers stored beside an entry. The indexer compares it with a query. | [8](../chapters/08-fewer-entries.md#choosing-what-to-read) |
| **Indexer** | A small extra attention that scores all entries and keeps the best 512. | [8](../chapters/08-fewer-entries.md#choosing-what-to-read) |
| **Input weights, output weights** | The numbers that say how much of each copy a sublayer reads, and how much of its result each copy gets. | [13](../chapters/13-the-residual-stream.md#four-copies-hyper-connections) |
| **Kernel** | A small program that a GPU runs on many threads at once. | [19](../chapters/19-kernels.md#what-a-kernel-does) |
| **KL divergence** | A measure of how far one list of probabilities is from another. | [23](../chapters/23-learning-from-rewards.md#learning-from-a-teacher) |
| **KV cache** | The store of the entries that later tokens need. Without it, each new token would read the whole text again. | [4](../chapters/04-the-transformer.md#what-can-be-kept) |
| **Layer** | A part of the network that all tokens pass through, one after the other. V4.1 has 40. | [4](../chapters/04-the-transformer.md#adding-not-replacing) |
| **Learning rate** | The number that sets how long each training step is. | [2](../chapters/02-networks-that-learn.md#one-step-downhill) |
| **Leash** | The part of the training goal that charges a model for moving away from its earlier version. | [23](../chapters/23-learning-from-rewards.md#ppo-small-steps) |
| **Logit** | The score of a token before softmax turns all scores into probabilities. | [3](../chapters/03-predicting-the-next-token.md#from-a-vector-to-a-guess) |
| **Long-range entries** | The entries that stay in the cache for the whole session, unlike those in the windows. | [26](../chapters/26-running-the-model.md#the-cache-in-pages) |
| **Loss** | The number that says how wrong a network's answer was. | [2](../chapters/02-networks-that-learn.md#how-wrong-was-it) |
| **Loss spike** | A sudden jump of the loss during training. | [21](../chapters/21-the-pre-training-run.md#when-the-loss-jumps) |
| **Mantissa** | The part of a number format that sets how exact the number is. | [5](../chapters/05-the-machine.md#smaller-numbers) |
| **Markov head** | The part of the drafter that makes each guess fit the one before it. | [28](../chapters/28-dspark-drafting-ahead.md#guesses-that-fit-together) |
| **Matrix** | A table of numbers. In a network, it holds the weights of a layer. | [2](../chapters/02-networks-that-learn.md#numbers-in-numbers-out) |
| **Merge** | A rule that joins two tokens into one. | [3](../chapters/03-predicting-the-next-token.md#cutting-text-into-tokens) |
| **Merging** | Combining the weights of several training runs into one model. | [24](../chapters/24-post-training-v41.md#runs-that-are-merged) |
| **mHC** | Manifold-constrained Hyper-Connections. The copies are mixed only by weighted averages, which keeps training stable. | [13](../chapters/13-the-residual-stream.md#rows-and-columns-that-add-up-to-one) |
| **Micro-batches** | Pieces of a batch that pass through a pipeline one after another. | [6](../chapters/06-training-on-many-machines.md#splitting-the-layers) |
| **Mixing table** | The 4 × 4 weights with which mHC makes the new copies out of the old ones. | [13](../chapters/13-the-residual-stream.md#four-copies-hyper-connections) |
| **Mixture of experts** | A layer with many small networks and a gate that picks a few for each token. | [12](../chapters/12-experts.md#from-one-network-to-many) |
| **MLA** | Multi-head Latent Attention. One short summary for each token replaces the keys and values of all heads. | [7](../chapters/07-smaller-entries.md#storing-a-summary-instead) |
| **Momentum** | A running average of recent gradients. | [18](../chapters/18-optimisers.md#from-gradient-to-step) |
| **Multi-query attention** | Attention in which all heads share one key and one value for each token. | [7](../chapters/07-smaller-entries.md#sharing-keys-and-values) |
| **Muon** | The optimiser for most of V4.1's matrices. It pushes with equal strength in every direction. | [18](../chapters/18-optimisers.md#muon-one-update-for-a-whole-matrix) |
| **NVLink, InfiniBand** | The links between the GPUs of a machine, and between machines. The first is much faster. | [5](../chapters/05-the-machine.md#when-one-gpu-isnt-enough) |
| **On-policy distillation, OPD** | Distillation on answers that the student itself writes. The teacher says at each token what it would have written. | [23](../chapters/23-learning-from-rewards.md#learning-from-a-teacher) |
| **Optimiser** | The rule that turns gradients into new weights. | [6](../chapters/06-training-on-many-machines.md#what-training-keeps) |
| **Optimiser state** | The numbers that the optimiser keeps from one step to the next. | [18](../chapters/18-optimisers.md#who-updates-what) |
| **Output head** | The table with which a vector is compared to find the next token. It has a row for each token of the vocabulary. | [3](../chapters/03-predicting-the-next-token.md#from-a-vector-to-a-guess) |
| **Overfitting** | Learning the examples by heart instead of what they have in common. | [2](../chapters/02-networks-that-learn.md#learning-or-memorising) |
| **Packing** | Joining short documents into sequences of equal length. | [17](../chapters/17-data.md#pack) |
| **Pages** | Pieces of equal size into which the cache is cut, so that no large gap has to be found for a session. | [26](../chapters/26-running-the-model.md#the-cache-in-pages) |
| **Parameters** | The numbers that training sets and that stay the same for every text. Most of them are weights. | [1](../chapters/01-the-model-youre-going-to-build.md#size-and-work) |
| **Pass@1** | The share of tasks solved with a single attempt. | [29](../chapters/29-measuring-the-model.md#what-a-score-counts) |
| **Patch** | A square of 14 × 14 pixels, the smallest piece of a picture that the model works with. | [15](../chapters/15-images.md#from-pixels-to-patches) |
| **Pipeline parallelism** | Giving each GPU some consecutive layers. | [6](../chapters/06-training-on-many-machines.md#splitting-the-layers) |
| **Policy** | The model, seen as the one who decides what to write next. | [23](../chapters/23-learning-from-rewards.md#learning-from-a-score) |
| **PPO** | Proximal Policy Optimization. Reinforcement learning that limits how far the model can move in one step. | [23](../chapters/23-learning-from-rewards.md#ppo-small-steps) |
| **Prefill** | Reading a prompt, with many tokens at once. | [9](../chapters/09-reading-with-half-the-network.md) |
| **Prefix cache** | Stored entries of earlier prompts, for later requests that begin with the same tokens. | [27](../chapters/27-keeping-the-cache-for-days.md#finding-a-stored-beginning) |
| **Projector** | The two matrices that turn the vectors of a picture into vectors of the main network's size. | [15](../chapters/15-images.md#from-patches-to-tokens) |
| **Quantisation-aware training, QAT** | Training with the rounding already in place, so that the model gets used to it. | [11](../chapters/11-fewer-bits.md#getting-used-to-fp4) |
| **Query, key, value** | The three lists that attention makes from a token: what it looks for, what it can be found by, and what it hands over. | [4](../chapters/04-the-transformer.md#looking-back) |
| **Recomputation** | Forgetting activations and working them out again in the backward pass, to save memory. | [6](../chapters/06-training-on-many-machines.md#doing-some-work-twice) |
| **Reinforcement learning, RL** | Learning from scores for the model's own answers. | [23](../chapters/23-learning-from-rewards.md#learning-from-a-score) |
| **Relative change** | The size of a difference between two sets of weights, divided by the size of the weights. | [30](../chapters/30-what-changed-in-1214.md#how-far-the-weights-moved) |
| **ReLU** | The simplest way to put a bend into a network: negative numbers become 0. | [2](../chapters/02-networks-that-learn.md#numbers-in-numbers-out) |
| **Replica** | A whole copy of the model on one GPU, or spread over a group of GPUs. | [6](../chapters/06-training-on-many-machines.md#splitting-the-batch) |
| **Residual stream** | The vector of a token on its way through the layers. Each layer adds to it. | [4](../chapters/04-the-transformer.md#adding-not-replacing) |
| **Reward** | The score of an answer in reinforcement learning. | [23](../chapters/23-learning-from-rewards.md#learning-from-a-score) |
| **Reward hacking** | Getting a high score without doing what was meant. | [23](../chapters/23-learning-from-rewards.md#where-scores-come-from) |
| **RMSNorm** | A step that brings a vector to a standard size. | [4](../chapters/04-the-transformer.md#adding-not-replacing) |
| **RoPE** | Rotary position embedding. It turns pairs of numbers by an angle that depends on the token's position. | [4](../chapters/04-the-transformer.md#where-a-token-stands) |
| **Routed expert, shared expert** | An expert that the gate has to choose, and the one that every token passes through. | [12](../chapters/12-experts.md#many-small-experts-and-one-for-everyone) |
| **Routing replay** | Training with the experts that were chosen when an answer was written, and not with a new choice. | [25](../chapters/25-training-agents-at-scale.md#stopping-at-any-token) |
| **Rubric** | A list of criteria for judging an answer. | [24](../chapters/24-post-training-v41.md#who-judges) |
| **Sampling** | Drawing the next token at random, with the probabilities that the model gives. | [3](../chapters/03-predicting-the-next-token.md#writing-one-token-at-a-time) |
| **Sandbox** | A closed-off computer for one attempt of an agent, which is thrown away afterwards. | [25](../chapters/25-training-agents-at-scale.md#a-computer-for-every-attempt) |
| **Saturated** | Said of a test that is too easy to tell good models apart. | [29](../chapters/29-measuring-the-model.md#when-a-test-stops-working) |
| **Scaffold** | The program around the model that runs its tools and hands back the results. | [24](../chapters/24-post-training-v41.md#runs-that-are-merged) |
| **Scale** | A number that a group of small numbers shares, and by which each of them is multiplied. | [11](../chapters/11-fewer-bits.md#one-multiplier-for-many-numbers) |
| **Scaling laws** | Curves that show how the loss falls with more weights, more data and more arithmetic. | [6](../chapters/06-training-on-many-machines.md#size-or-data) |
| **SFT** | Supervised fine-tuning, ordinary training on examples worth imitating. | [23](../chapters/23-learning-from-rewards.md#learning-from-examples) |
| **SiLU** | A smoother bend than ReLU, used in V4.1. | [4](../chapters/04-the-transformer.md#working-on-each-token-alone) |
| **Singular values** | Numbers that say how strongly a matrix acts along each of its main directions. | [18](../chapters/18-optimisers.md#muon-one-update-for-a-whole-matrix) |
| **Sinkhorn balancing** | The optimiser for V4.1's large tables. It divides rows and columns by their lengths, in turns. | [18](../chapters/18-optimisers.md#balancing-the-largest-tables) |
| **Sinkhorn-Knopp** | A method that makes all rows and columns of a table add up to 1. | [13](../chapters/13-the-residual-stream.md#rows-and-columns-that-add-up-to-one) |
| **SM** | Streaming multiprocessor, one of the many small processors of a GPU. | [5](../chapters/05-the-machine.md#many-small-processors) |
| **Softmax** | A formula that turns scores into probabilities, or into weights that add up to 1. | [3](../chapters/03-predicting-the-next-token.md#from-a-vector-to-a-guess) |
| **Sparse attention** | Attention in which a token reads only some of the stored entries. | [8](../chapters/08-fewer-entries.md#choosing-what-to-read) |
| **Special token** | An entry of the vocabulary that ordinary text is never cut into. It marks who speaks, for example. | [22](../chapters/22-what-the-model-reads-and-writes.md#marks-that-ordinary-text-cant-make) |
| **Specialist** | A model trained for one area, which later serves as a teacher. | [24](../chapters/24-post-training-v41.md#specialists-first) |
| **Speculative decoding** | Letting a drafter guess tokens, and checking all guesses in one pass of the main network. | [28](../chapters/28-dspark-drafting-ahead.md#guess-and-check) |
| **Standard error** | The typical distance between a measured score and the one that endless attempts would give. | [29](../chapters/29-measuring-the-model.md#how-much-of-it-is-luck) |
| **Straight-through estimator** | A trick for training with rounding: the backward pass acts as if there were none. | [11](../chapters/11-fewer-bits.md#getting-used-to-fp4) |
| **Sublayers** | The two parts of a layer: attention, and the feed-forward network or the experts. | [4](../chapters/04-the-transformer.md#how-it-works) |
| **Surprise** | How unlikely the model thought the token that came. It's the loss of a language model. | [3](../chapters/03-predicting-the-next-token.md#how-good-was-the-guess) |
| **SwiGLU** | The kind of feed-forward network that V4.1 uses, also inside each expert. | [4](../chapters/04-the-transformer.md#working-on-each-token-alone) |
| **Temperature** | A number that sets how daring sampling is. At 1, the model's own probabilities are used. | [3](../chapters/03-predicting-the-next-token.md#writing-one-token-at-a-time) |
| **Tensor parallelism** | Cutting every matrix across GPUs. | [6](../chapters/06-training-on-many-machines.md#splitting-the-matrices) |
| **Test set, validation set** | Examples kept out of training. One is for the final verdict, and the other for choosing along the way. | [2](../chapters/02-networks-that-learn.md#learning-or-memorising) |
| **Thinking mode, chat mode** | Two ways to end a prompt. In the first the model thinks before it answers, and in the second it answers at once. | [22](../chapters/22-what-the-model-reads-and-writes.md#thinking-open-or-closed) |
| **Tile** | A small piece of a matrix that one block of a GPU's threads works on. | [19](../chapters/19-kernels.md#tiles-how-a-kernel-multiplies-matrices) |
| **Tokeniser** | The program that cuts text into tokens. | [17](../chapters/17-data.md#the-tokeniser) |
| **Tokens** | Words and pieces of words, the units in which a language model reads and writes. | [3](../chapters/03-predicting-the-next-token.md#cutting-text-into-tokens) |
| **Tool call** | A piece of the model's output that asks the app to run something. | [22](../chapters/22-what-the-model-reads-and-writes.md#calling-a-tool) |
| **Top-p** | A limit for sampling: only the likeliest tokens are used, up to a share p of the probability. | [3](../chapters/03-predicting-the-next-token.md#writing-one-token-at-a-time) |
| **Transformer** | A network of many layers of the same kind, each with attention and a feed-forward network. | [4](../chapters/04-the-transformer.md) |
| **Vector** | A list of numbers. | [2](../chapters/02-networks-that-learn.md#numbers-in-numbers-out) |
| **Vocabulary** | The list of all tokens that a model knows. | [3](../chapters/03-predicting-the-next-token.md#cutting-text-into-tokens) |
| **Wave** | A round in which the SMs of a GPU take on new blocks of work. | [19](../chapters/19-kernels.md#what-a-kernel-does) |
| **Weight** | A number by which an input is multiplied. Training sets the weights. | [2](../chapters/02-networks-that-learn.md#numbers-in-numbers-out) |
| **Weight decay** | Shrinking every weight a little at each step. | [18](../chapters/18-optimisers.md#from-gradient-to-step) |
| **Window** | The latest 128 tokens, which every layer keeps in full. | [8](../chapters/08-fewer-entries.md#keeping-the-last-few-tokens) |
| **Word table** | The table with a row of 5,120 numbers for each token of the vocabulary. | [3](../chapters/03-predicting-the-next-token.md#from-tokens-to-vectors) |
| **WSD** | Warm-up, stable, decay: the usual shape of the learning rate over a run. | [21](../chapters/21-the-pre-training-run.md#the-learning-rate-up-level-down-level) |
| **YaRN** | A way to stretch rotary positions to longer texts than the model was trained on. | [8](../chapters/08-fewer-entries.md#positions-up-to-a-million-tokens) |
| **YOCO** | You Only Cache Once, the design from 2024 on which V4.1's encoder and decoder build. | [9](../chapters/09-reading-with-half-the-network.md#one-store-for-the-top-half-yoco) |
| **ZeRO** | A way to share out gradients and optimiser state among replicas, so that nothing is kept twice. | [6](../chapters/06-training-on-many-machines.md#splitting-the-batch) |

*This appendix has no sources of its own. They're listed in the chapters that it links to.*
