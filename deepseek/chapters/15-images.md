# 15. Images: DeepSeek-ViT

*Part III, The rest of the network. First draft, 17 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

DeepSeek-V4.1-Flash-1214 reads pictures as well as text. A vision encoder, **DeepSeek-ViT**, cuts a picture into squares of 14 × 14 pixels and turns each into a vector. A small network then merges each 3 × 3 block of those vectors into one vector the size of a token's. The model reads these **image tokens** among the text, through the same 40 layers. This chapter follows a picture from pixels to tokens. Then it explains how the encoder learned to see.

**New to this?** Read [chapter 4](04-the-transformer.md) first, for the Transformer, which the encoder is built from, and [chapter 12](12-experts.md) for the experts that image tokens share with text.

**Already know vision Transformers?** Skip to [Into the sequence](#into-the-sequence), then go to [the blueprint page](#the-blueprint-page).

## The problem

A language model reads tokens, and a picture holds far more numbers than a model can read one by one. A photo from a phone camera has 4,032 × 3,024 pixels, each with three numbers for red, green and blue. That's 36.6 million numbers (calculated). A token for each pixel would make 12.2 million tokens, more than 11 times the 1,048,576 positions of 1214's longest context (calculated). So a model that reads pictures has three problems to solve:

- **Too many tokens.** A picture has to shrink to a number of tokens the model can afford, while keeping the detail that a chart or a page of text needs.
- **Every size and shape.** Pictures come wide, tall, tiny and huge. The original Vision Transformer, or **ViT**, learned a position embedding for each place in a fixed grid. For larger pictures, it had to stretch those embeddings by interpolation ([ViT, §3.2](https://arxiv.org/html/2010.11929v2#S3.SS2)). DeepSeek's earlier VL2 cut each picture into tiles of 384 × 384 pixels, the size its encoder was trained on, plus a small thumbnail of the whole ([VL2, §2](https://arxiv.org/html/2412.10302v1#S2)).
- **Learning to see.** The encoder has to learn what pictures show, down to the small print in a chart, before a language model can make use of its vectors.

## How it works

V4.1's path for pictures has two parts. One is the vision encoder. The other is the **projector**, a network of two layers that maps the encoder's vectors to the model's ([V4.1 report, §2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1)). DeepSeek trained the encoder from scratch, to take pictures at their own size and shape. Its vectors are placed in the prompt where the picture sits, and the language model reads them together with the text. Figure 15.1 follows one photo along the path, and the sections below take each step in turn.

![Figure 15.1. The path of a phone photo of 4,032 by 3,024 pixels, 36.6 million numbers, into the prompt. Scaled by 0.375, it becomes 1,512 by 1,134 pixels, drawn as a grid of 36 by 27 blocks, each of 3 by 3 patches. One block is enlarged: 9 patches, each 14 by 14 pixels and 588 numbers. Below, the steps in order: the patch embedding turns each of the 8,748 patches into 1,024 numbers, DeepSeek-ViT's 32 blocks let every patch attend to every other, the merge lays each block's 9 vectors end to end as 9,216 numbers, and the projector maps them through 5,120 to 5,120, giving 972 image tokens. At the bottom, the span in the prompt: a start marker, then 27 rows, each of 36 image tokens and a line break, then an end marker, 27 times 37 plus 2 equals 1,001 positions, every one carrying token 129,264. A note says that the image tokens fill their positions in reading order and that each marker gets a learned vector of its own.](figures/15-1-pixels-to-tokens.svg)

*Figure 15.1. From pixels, to patches, to image tokens.*

### From pixels to patches

Before the encoder sees a picture, the code plans its size ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L101-L112)). A picture smaller in area than 544 × 544 pixels, the setting `min_pixels`, is scaled up to that area with its shape kept. Each side is then rounded up to a multiple of 14 pixels. If the picture would still take more than 1,024 positions in the prompt, it's scaled down to the largest size of the same shape that fits ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L46-L67)). [Into the sequence](#into-the-sequence) explains how positions are counted.

Take the phone photo. At 4,032 × 3,024 pixels, it's far over the limit, so the code scales it by 0.375, to 1,512 × 1,134 (calculated). The photo is then fitted into the planned size and centred. Any space left over, here none, is filled with grey, 127 on each of the three channels ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L115-L125)). Each value is divided by 255 and mapped to the range from −1 to 1. That puts the grey at about −0.004, close to 0 (calculated, [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L126-L127)).

Then the picture is cut, row by row, into **patches** of 14 × 14 pixels. The photo has 108 across and 81 down, 8,748 in all, each holding 3 × 14 × 14 = 588 numbers (calculated, [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L128-L129)). A matrix of 1,024 × 588, with a bias, turns each patch into a vector of 1,024 numbers ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py#L37-L43)). The original ViT did the same with a learned linear projection ([ViT, §3.1](https://arxiv.org/html/2010.11929v2#S3.SS1)).

Encoders often compute this step as a convolution, with a kernel of 14 × 14 that moves 14 pixels at a time. That comes to the same arithmetic. DeepSeek-ViT uses a plain matrix instead, so that Muon can train it ([V4.1 report, §2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1)). Muon is an optimiser that works on whole weight matrices ([chapter 18](18-optimisers.md)).

### Inside the encoder

The encoder is a stack of 32 blocks, each 1,024 numbers wide, with 16 heads of 64 numbers in its attention ([V4.1 report, §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py#L74-L103)). Each block works as in [chapter 4](04-the-transformer.md): normalise, attend and add the result back, then normalise, pass through a feed-forward network and add again. Every patch attends to every other patch of its picture, ahead as well as behind ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py#L46-L60)). The whole picture is there at once, and nothing has to be predicted in order.

DeepSeek-ViT differs from the original ViT ([§3.1](https://arxiv.org/html/2010.11929v2#S3.SS1)) in four ways. The report names three ([V4.1 report, §2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1)), and the code shows the fourth:

- **RMSNorm instead of LayerNorm**, the same normalisation as in the language model ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py#L24-L34)).
- **SwiGLU instead of two layers with a GELU.** The first layer makes 2 × 2,816 numbers. One half, through a SiLU, scales the other. Then the second layer maps 2,816 numbers back to 1,024 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py#L63-L71)).
- **Rotary positions in two dimensions,** instead of a learned embedding for each place in a fixed grid.
- **No class token.** ViT adds a learned token whose final vector stands for the whole picture. DeepSeek-ViT has none, since the language model reads every part of the picture (in the code).

**2D RoPE** tells each patch its row and column. In each head, the 64 numbers of a query or a key form 32 pairs, numbers k and k + 32. Each pair is turned through an angle. For the first 16 pairs, the angle is the patch's row times a speed. For the other 16, it's the column times a speed ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py#L8-L21)).

The 16 speeds start at 1 radian a patch, and each is 0.562 times the one before, down to about 1.8 × 10⁻⁴. The ratio is 10,000, the setting `rope_theta`, to the power −1/16 (calculated).

What does that achieve? As with the language model's rotary positions, the score between two patches depends on how many rows and columns apart they are, not on where they sit. So pictures of every size and shape use the same weights.

RoPE-ViT calls this split, half of the pairs for each axis, axial frequency ([RoPE-ViT, §3.2](https://arxiv.org/html/2403.13298v2#S3.SS2)). That paper also tried learned mixed frequencies, which can follow diagonals as well. DeepSeek-ViT keeps the axial form (in the code). Figure 15.2 shows the pairs.

![Figure 15.2. The 64 numbers of one head of DeepSeek-ViT, in a query or a key, drawn as a bar. Numbers 0 to 15 and 32 to 47 are turned by the patch's row, and numbers 16 to 31 and 48 to 63 by its column. Arcs join two of the 32 pairs, number 0 with number 32, turned by the row, and number 16 with number 48, turned by the column. Below, on the left, a grid of patches with two marked, a and b, 3 rows and 4 columns apart, with a note that the score between them depends only on that offset. On the right, the 16 speeds on a log scale, from 1 radian a patch down to 1.8 times 10 to the minus 4th, each 0.562 times the one before. The same 16 speeds serve rows and columns.](figures/15-2-two-axis-rope.svg)

*Figure 15.2. How 2D RoPE splits a head between rows and columns.*

### From patches to tokens

After the last block and a final RMSNorm, the projector merges the patches ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py#L106-L119)). The report calls the merge a 3 × 3 **pixel unshuffle** ([§2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1)). The grid of patch vectors is padded with zeros to a multiple of 3 each way. The 9 vectors of each 3 × 3 block are laid end to end, which makes 9 × 1,024 = 9,216 numbers.

Two layers then map them to the model's width: from 9,216 to 5,120, through a GELU, and from 5,120 to 5,120, each with a bias ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)).

Each block becomes one image token. So a picture has a ninth as many image tokens as patches, or a few more when its grid needs padding. The phone photo's 108 × 81 patches become 36 × 27 = 972 image tokens (calculated). VL2 merged blocks of 2 × 2 instead, which took each tile from 27 × 27 vectors to 14 × 14 = 196 ([VL2, §2](https://arxiv.org/html/2412.10302v1#S2)).

### Into the sequence

In a prompt, a picture is written as one placeholder, `<｜deepseek_image｜>`, which the tokeniser reads as token 129,264 ([prompt guide](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md?code=true#L100-L103)). Before the model runs, the code replaces each placeholder with a **span** of positions. That's a start marker, then each row of image tokens followed by a line-break marker, then an end marker ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L1-L10)).

Every position of the span still carries token 129,264. A separate list of token types tells start, image, line break and end apart ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L164-L176)). The model then overwrites the span's vectors. Image positions get the projector's vectors in reading order, and each marker gets a learned vector of 5,120 numbers ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1231-L1242)).

The limit, `max_image_tokens`, counts every position of the span, markers included. So n_h rows of n_w image tokens take n_h × (n_w + 1) + 2 positions ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L35-L36)). The phone photo's 27 rows of 36 take 27 × 37 + 2 = 1,001 positions, just under 1,024 (calculated). The code's search for the largest size solves that count for the picture's own shape ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L46-L57)). So wide pictures and tall ones alike come close to the limit:

| Picture | Planned size | Patches | Image tokens | Positions |
|---|---|---|---|---|
| Phone photo, 4,032 × 3,024 | 1,512 × 1,134 | 108 × 81 | 36 × 27 = 972 | 1,001 |
| The same photo upright, 3,024 × 4,032 | 1,134 × 1,512 | 81 × 108 | 27 × 36 = 972 | 1,010 |
| Screenshot, 1,920 × 1,080 | 1,708 × 966 | 122 × 69 | 41 × 23 = 943 | 968 |
| Page of A4 at 300 dots per inch, 2,480 × 3,508 | 1,092 × 1,540 | 78 × 110 | 26 × 37 = 962 | 1,001 |
| Square, 2,000 × 2,000 | 1,302 × 1,302 | 93 × 93 | 31 × 31 = 961 | 994 |
| Small photo, 400 × 300 | 630 × 476 | 45 × 34 | 15 × 12 = 180 | 194 |
| Icon, 100 × 100 | 546 × 546 | 39 × 39 | 13 × 13 = 169 | 184 |

*Calculated with the image processor's own sizing functions. Sizes are given across × down.*

The report gives the largest size as about 1,344 × 1,344 pixels ([§2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1)). That's 32 × 32 = 1,024 image tokens, with the markers left out. Counting them, the largest square that fits is 31 × 31 image tokens, 1,302 × 1,302 pixels, as [the reader's check](#the-readers-check) shows.

How many tokens does a picture need? That depends on what it shows. In DeepSeek-OCR, an earlier DeepSeek study, a model read back the text of pages. With up to 10 tokens of text for each vision token, its precision was 97%. At 20, it was about 60% ([DeepSeek-OCR](https://arxiv.org/abs/2510.18234)).

Image tokens enter 1214's sequence in reading order, row by row. DeepSeek-OCR 2 argues that this fixed order, from top left to bottom right, isn't the way people look at an image. They follow its logical structure. So that study builds an encoder that reorders visual tokens by what they show ([DeepSeek-OCR 2](https://arxiv.org/abs/2601.20552)). V4.1 keeps reading order.

### In the language model

Inside the language model, an image position goes through the same 40 layers as a text token, with two differences:

- **Expert biases of its own.** When a gate chooses experts for an image position, it adds a set of biases kept for images ([§2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1), [chapter 12](12-experts.md#text-and-images), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L820-L824)). There's a set of 384 for each of the 40 layers. The 3 layers of the drafter ([chapter 28](28-dspark-drafting-ahead.md)) have a set of 128 each, and those biases are all 0. In all, that's 15,744 numbers in FP32 (calculated).
- **No Engram.** Runs of tokens stop at a picture, and its positions get a gate of 0 ([chapter 14](14-engram.md), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1252-L1254)).

Attention treats image positions like text. Each sees the positions before it and none after. So an image token sees the rows above it and the start of its own row, but nothing below (in the code). The whole span has to be read in the first chunk of the prompt ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1257-L1259)). So the reference code answers prompts with pictures one at a time, while it batches prompts of text ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/generate.py#L183-L190)).

### Training the encoder

DeepSeek-ViT was trained on its own before it joined the language model, in two stages ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). Figure 15.3 shows them, together with the main run.

The first stage is **contrastive**: the encoder learns to give each picture a vector that matches its caption's. It uses SigLIP's sigmoid loss, on about 47 billion pairs of pictures and their alt text ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

Take a batch of n pictures and n captions. Each picture's vector and each caption's are scaled to a length of 1, and all n² pairs are compared. Each comparison is a yes-or-no question: is this the picture's own caption? A sigmoid gives the answer. So n pairs should answer yes and the other n² − n no ([SigLIP](https://arxiv.org/abs/2303.15343)).

A pair's score is the dot product of its two vectors, times a learned scale, plus a learned bias. These start at 10 and −10, so that every pair starts close to no, where nearly all of them should end. So training starts near the right answer for most pairs, without large corrections in its first steps ([SigLIP, §3.2 and Algorithm 1](https://arxiv.org/pdf/2303.15343v4)).

Earlier contrastive training compared each picture with every caption in the batch through a softmax, which needs all the batch's scores at once. The sigmoid scores each pair on its own ([SigLIP](https://arxiv.org/abs/2303.15343)). But each GPU still needs the vectors of the whole batch. V4.1's training system gathers the picture vectors while the caption side runs forward, and the caption vectors while it runs backward. That way, the gathering hides behind computation ([V4.1 report, §3.1.1](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS1)).

Pictures in this stage are at most 224 × 224 pixels, scaled down with their shape kept. That's at most 16 × 16 = 256 patches (calculated). Higher resolutions helped this stage, but added little to the final model, because the second stage teaches large pictures anyway ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

The second stage is **autoregressive**. The encoder is joined to a small language model, a mixture of experts of 4 billion parameters. The two learn to predict the next token on 236 billion tokens of captions, alt text, charts and text read from images ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

This stage is meant to sharpen the encoder's grasp of fine detail. So its pictures range from 544 × 544 to 1,344 × 1,344 pixels, scaled into that range when they fall outside. The small language model is then thrown away. The encoder goes on to the main run, which keeps the same range of sizes ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

![Figure 15.3. The encoder's training, from its own two stages to the end of the main run. First, the contrastive stage: SigLIP's sigmoid loss on about 47 billion pairs of pictures and alt text, at up to 224 by 224 pixels. Second, the autoregressive stage: the encoder joined to a 4-billion-parameter mixture of experts, predicting the next token on 236 billion tokens, at 544 by 544 to 1,344 by 1,344 pixels, after which the small model is thrown away. These two are not to scale. Then the main run of 45 trillion tokens, to scale, with the learning rate drawn above: a warm-up, 2.6 times 10 to the minus 4th until 28 trillion tokens, a cosine fall to 2.6 times 10 to the minus 5th by 40 trillion, and flat to 45 trillion. Below it, three lanes: the language model trains throughout, the projector and the encoder's final norm train throughout, and the encoder's blocks are frozen until 28 trillion tokens and train after it, at a smaller learning rate.](figures/15-3-training-stages.svg)

*Figure 15.3. The encoder's two stages, then the main run, where it stays frozen until the learning rate starts to fall.*

### Joining the main network

V4.1 reads pictures from the start of its pre-training ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)). It reads 7 tokens of text-only data for each token of multimodal data ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1), [chapter 17](17-data.md)). For most of the run, though, the encoder doesn't change. In the report's words, "we keep the vision encoder frozen until the learning-rate decay stage" ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)). Its final RMSNorm and the projector train throughout, so the language model learns to read vectors from an encoder that stays fixed.

When the learning rate starts to fall, the encoder is unfrozen and trained with the rest. It gets a smaller learning rate, which the report doesn't give.

The learning rate warms up over 2,000 steps and stays at 2.6 × 10⁻⁴ until 28 trillion tokens. Then it falls along a cosine to 2.6 × 10⁻⁵ by 40 trillion, and stays there until 45 trillion ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). So the encoder was frozen for the first 28 trillion tokens and trained for the last 17 trillion. At 100.6 million tokens a step, it was frozen for about 278,000 of the run's 447,000 steps (calculated, [chapter 21](21-the-pre-training-run.md)).

V4.1 trains the weight matrices of the language model, of Engram's projections and of the projector with Muon. Normalisation weights, biases and other parameters that aren't matrices get AdamW ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)). The encoder's own matrices aren't in the report's list, so which optimiser trains them once they're unfrozen isn't stated.

In training, the encoder runs apart from the language model. It's replicated across the GPUs, and its parameters are kept apart from the language model's. Each step runs in three phases: the encoder's forward pass, the language model's forward and backward passes, then the encoder's backward pass ([§3.1.1](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS1)).

The pictures of each long sequence are shared out evenly among the GPUs that hold its parts, and each picture is loaded only once ([§3.1.1](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS1)). Engram's fetches and gradient transfers overlap with the encoder's work ([§3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3), [chapter 14](14-engram.md)). [Chapter 20](20-splitting-the-model-across-gpus.md) covers the details.

In DeepSeek's service, encoding, prefill and decoding run as separate stages. Each can grow on its own, and they can overlap. The report calls this Encoder-Prefill-Decode disaggregation ([§3.2](https://arxiv.org/html/2609.19969v1#S3.SS2), [chapter 26](26-running-the-model.md)).

The released weights show that the encoder kept changing after the report's run. In 1214, the bias of the patch embedding has moved by 1.9% of its size since September. The weights of the first block's first RMSNorm have moved by 6.3% (calculated, [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/model-00001-of-00048.safetensors), [September](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/model-00001-of-00048.safetensors)). Both stay closely correlated with September's, at 0.9999 and 0.989. Whatever training turned the September model into 1214 also moved its encoder.

### What V4.1 changed from V4's vision model

DeepSeek's first vision model in the V4 family came out at the end of August 2026. V4-Flash-Vision-Exp added visual modules to V4-Flash and continued its training ([model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp)). Its encoder code matches V4.1's apart from spacing, with the same sizes: 32 blocks of 1,024 numbers, and patches of 14 merged 3 × 3 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/blob/6821d6ad3681a4b137b066b76094fa82ebd0a380/inference/vision.py), [settings](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/blob/6821d6ad3681a4b137b066b76094fa82ebd0a380/config.json)). Its projector ends at V4-Flash's width of 4,096 instead of 5,120. Around the encoder, four things changed:

- **A larger budget.** Vision-Exp allowed 384 positions for a picture, and scaled small pictures up only to the area of 384 × 384 pixels. It squeezed pictures more than 8 times as wide as they were tall ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/blob/6821d6ad3681a4b137b066b76094fa82ebd0a380/inference/image_processor.py#L107-L128)). V4.1 allows 1,024 positions, scales up to 544 × 544, and never squeezes.
- **The order of image tokens.** Vision-Exp read each pair of rows column by column, top token then bottom. It padded the span so that groups of 4 positions held 2 × 2 squares of image tokens. The exception is the ends of rows, where line breaks take up places in a group ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/blob/6821d6ad3681a4b137b066b76094fa82ebd0a380/inference/image_processor.py#L135-L155)). The padding constant is named `COMPRESS_PAD_TO`, and it equals the 4 tokens that V4's compressed layers merge ([chapter 8](08-fewer-entries.md)). So most merged entries covered a square of the picture. V4.1 merges 2 tokens or none ([chapter 10](10-fewer-layers-that-store.md)), and reads row by row.
- **Attention within a picture.** In Vision-Exp's sliding window, an image position could see its whole picture, ahead as well as behind ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/blob/6821d6ad3681a4b137b066b76094fa82ebd0a380/inference/model.py#L283-L305)). In V4.1, image positions attend in order, like text.
- **Token numbers.** Vision-Exp gave each position of a span a number beyond the vocabulary, 129,280 plus its type ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/blob/6821d6ad3681a4b137b066b76094fa82ebd0a380/inference/image_processor.py#L181)). V4.1 gives every position the placeholder's number, 129,264, and keeps the types apart.

The weights suggest that Vision-Exp and V4.1 started from the same trained encoder. The biases of the patch embeddings in Vision-Exp and in V4.1's September release differ by 3.2% of their size, with a correlation of 0.9996. That's far closer than encoders trained from separate random starts would be (calculated, [Vision-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/blob/6821d6ad3681a4b137b066b76094fa82ebd0a380/model-00001-of-00048.safetensors)).

Deeper in, they differ more. The weights of the last block's second RMSNorm have a correlation of 0.79. Those of the final RMSNorm, which trains throughout V4.1's run, average 0.69 in Vision-Exp and 0.05 in V4.1 (calculated).

From VL2, DeepSeek's vision model of December 2024, V4.1 keeps the line break at the end of each row of tokens, and little else. VL2 used an existing encoder, SigLIP-SO400M-384, on tiles of 384 × 384 pixels plus a thumbnail ([VL2, §2](https://arxiv.org/html/2412.10302v1#S2)). V4.1 trains its own encoder and reads each picture whole, at its own shape.

## The blueprint page

This page has the path for pictures in DeepSeek-V4.1-Flash-1214: the encoder's settings, the steps from a picture to its span, what the path holds, and what changed since V4-Flash-Vision-Exp. The code is in `inference/vision.py` and `inference/image_processor.py`, with the rest of the image handling in `inference/model.py` ([1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `vision_config` | Value | What it sets | Status |
|---|---|---|---|
| `num_hidden_layers` | 32 | Blocks in the encoder | Reported, and in the code |
| `hidden_size` | 1024 | Numbers in each patch's vector | Reported, and in the code |
| `num_attention_heads` | 16 | Heads in each block, of 64 numbers each | Reported, and in the code |
| `intermediate_size` | 2816 | Width inside each feed-forward network | In the code |
| `patch_size` | 14 | Side of a patch, in pixels | Reported, and in the code |
| `rope_theta` | 10000 | Base of the speeds of 2D RoPE | In the code |
| `downsample_ratio` | 3 | Side of the block of patches merged into one image token | Reported, and in the code |
| `max_image_tokens` | 1024 | Most positions a picture's span may take, markers included | In the code |
| `min_pixels` | 295936 | Smallest area, 544 × 544, below which a picture is scaled up | Reported, and in the code |
| `max_wh_ratio` | null | Widest shape before a picture is squeezed, here no limit | In the code |

These settings sit beside `text_config` in [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json), and the code reads them under names that begin with `vision_` ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L116-L128)). The report gives the encoder's layers, width, heads and patch size, and a projector of 2 layers 5,120 wide ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). The projector's sizes aren't settings: the code takes them from the model's width ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py#L106-L112)). The placeholder's token number, `image_token_id`, is 129,264, one of the token numbers of [chapter 22](22-what-the-model-reads-and-writes.md).

### Order of steps

Status: in the code, from `plan_image_grid`, `load_image` and `prepare_vl_inputs` in `inference/image_processor.py`, `ViT` and `Aligner` in `inference/vision.py`, and `merge_image_embeddings` and `Gate` in `inference/model.py`.

1. **Plan.** If the picture's area is below 295,936 pixels, scale it up to that area. Round each side up to a multiple of 14. If the span would take more than 1,024 positions, find the largest grid of the picture's shape that fits, and scale to it.
2. **Prepare.** Fit the picture into the planned size, centred, and fill the rest with grey, 127 on each channel. Map each value from 0 to 255 onto −1 to 1.
3. **Cut** the picture into patches of 14 × 14 pixels, row by row, 588 numbers each.
4. **Embed** each patch with a 1,024 × 588 matrix and a bias.
5. **Encode** with 32 blocks. Each adds attention over all the patches, with 2D RoPE, and then a SwiGLU network, each after an RMSNorm. End with an RMSNorm.
6. **Merge.** Pad the grid with zeros to multiples of 3, and lay each 3 × 3 block's vectors end to end: 9,216 numbers.
7. **Project** from 9,216 to 5,120, through a GELU, and from 5,120 to 5,120, both with biases: one vector for each image token.
8. **Place.** Replace the placeholder with the span: a start marker, each row of image tokens and a line break, an end marker. Write the image vectors in reading order, and the learned vectors of the markers.
9. **Read** the prompt with the language model, the span inside its first chunk. Image positions choose experts with their own biases, and get nothing from Engram.

### Formulas

The same steps again, for a picture planned at H × W pixels:

```text
h, w       = H / 14, W / 14                      patches down and across
n_h, n_w   = ceil(h / 3), ceil(w / 3)            image tokens down and across
positions  = n_h · (n_w + 1) + 2                 at most 1,024
x[i]       = (pixel / 255 - 0.5) / 0.5           patch i, 588 numbers
z[i]       = P · x[i] + p                        P is 1,024 × 588
z          = z + Attn(R(z))                      in each of 32 blocks: attention,
z          = z + SwiGLU(R(z))                    then the feed-forward network
u[j]       = R(z) of block j's 9 patches         end to end, 9,216 numbers
t[j]       = B · GELU(A · u[j] + a) + b          A is 5,120 × 9,216, B is 5,120 × 5,120

angle[k]   = row · 10,000^(-k/16)                pairs k = 0..15 of a head
angle[k]   = column · 10,000^(-(k - 16)/16)      pairs k = 16..31
pair k     = numbers k and k + 32 of the head's 64, in queries and keys

R(x) = x / sqrt(mean(x²) + 1e-6), times learned weights.
SwiGLU(x) = D · (SiLU(G · x) × (U · x)), where G and U are 2,816 × 1,024 and D is 1,024 × 2,816.
```

### What the path holds

| Part | Shape | Parameters | Stored as |
|---|---|---|---|
| Patch embedding | 1,024 × 588, and a bias | 603,136 | BF16 |
| One block | 3,072 × 1,024 and 1,024 × 1,024, with biases, then 5,632 × 1,024 and 1,024 × 2,816, and 2 norms | 12,851,200 | BF16 |
| 32 blocks | | 411,238,400 | BF16 |
| Final norm | 1,024 | 1,024 | BF16 |
| **Encoder** | | **411,842,560** | |
| Projector | 5,120 × 9,216 and 5,120 × 5,120, with biases | 73,410,560 | BF16 |
| Markers | 3 × 5,120 | 15,360 | BF16 |
| **The path, in all** | | **485,268,480** | |
| Expert biases for images | 40 × 384, and 3 × 128 in the drafter | 15,744 | FP32 |

*Calculated from the shard headers, where the parts are `vision.patch_embed`, `vision.blocks.0` to `vision.blocks.31` and `vision.norm`, then `aligner.w1` and `aligner.w2`, then `image_start`, `image_newline` and `image_end`. The path holds 0.064% of the 763.2 billion parameters in the released files. The expert biases, `ffn.gate.bias_vl`, belong to the gates of [chapter 12](12-experts.md) and aren't in the total ([index](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/model.safetensors.index.json)).*

### Changed since V4-Flash-Vision-Exp

| | V4-Flash-Vision-Exp | V4.1-Flash |
|---|---|---|
| Language model | V4-Flash, 43 layers of 4,096 numbers | 40 layers of 5,120 numbers |
| Encoder | 32 blocks of 1,024, patches of 14 | The same |
| Projector | 9,216 to 4,096 to 4,096 | 9,216 to 5,120 to 5,120 |
| Most positions for a picture | 384 | 1,024 |
| Smallest area | 384 × 384 | 544 × 544 |
| Pictures squeezed | Wider than 8 times their height | None |
| Order of image tokens | Pairs of rows, column by column, in groups of 4 | Row by row |
| Attention among image tokens | The whole picture, in the sliding window | In order, as for text |
| Token numbers in a span | 129,280 plus the type | 129,264, with the types kept apart |
| When pictures join training | Continued training of a finished V4-Flash | From the start of pre-training |

*Status: in the code and settings of each repository, and reported in Vision-Exp's model card and in V4.1's report, §2.1. The projectors' sizes are calculated from each model's width.*

## The reader's check

What's the largest square picture that 1214 reads at full size, and how many patches does the encoder see? You need:

- Patches of 14 × 14 pixels, merged 3 × 3 into one image token.
- A span of n_h rows of n_w image tokens, each row followed by a line break, plus a start and an end marker: n_h × (n_w + 1) + 2 positions.
- At most 1,024 positions, the setting `max_image_tokens`.

Try it before reading on.

| | 32 × 32 image tokens | 31 × 31 image tokens |
|---|---|---|
| Side in pixels, tokens × 3 × 14 | 1,344 | 1,302 |
| Patches | 96 × 96 = 9,216 | 93 × 93 = 8,649 |
| Positions, n × (n + 1) + 2 | 1,058 | 994 |
| Fits in 1,024 | No | Yes |

So the largest square is 1,302 × 1,302 pixels: 8,649 patches, merged into 961 image tokens that take 994 positions (calculated). The report's 1,344 × 1,344 would need 1,024 image tokens, which fit only if the markers aren't counted ([V4.1 report, §2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1)). Wider shapes do slightly better: the phone photo gets 972 image tokens in 1,001 positions.

**A second check.** Count the encoder's parameters and its work on that square. Each block holds 3,145,728 + 3,072 + 1,048,576 + 1,024 + 5,767,168 + 2,883,584 + 2 × 1,024 = 12,851,200 parameters. With 32 blocks, the patch embedding's 603,136 and the final norm's 1,024, the encoder has 411,842,560 (calculated).

Its matrices cost one multiply-add for each weight and patch: 8,649 × 411,643,904 ≈ 3.6 × 10¹². Attention costs 2 × 8,649² × 1,024 multiply-adds in each block, about 4.9 × 10¹² in all 32. So the total is about 8.5 × 10¹². More than half of it is attention, because each of the 8,649 patches attends to all the others.

How does that compare with the language model? It has 8 billion active parameters a position in prefill, so it spends about 994 × 8 × 10⁹ ≈ 8.0 × 10¹² on the span ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [chapter 9](09-reading-with-half-the-network.md)). For a large picture, the encoder does about as much work (calculated).

## What isn't public

- **The contrastive stage.** The text encoder paired with DeepSeek-ViT, the batch size, the learning rates and the number of steps aren't given. Neither is the source of the 47 billion pairs, beyond alt text.
- **The small language model.** The 4-billion-parameter mixture of experts of the second stage isn't described or released.
- **How the encoder is optimised.** The report doesn't say which optimiser trains its matrices, in its two stages or after it's unfrozen, or how much smaller its learning rate is. It names Muon for the projector, not the encoder, though it changed the patch embedding for Muon's sake.
- **Why V4.1 changed the layout.** Vision-Exp had pairs of rows, 384 positions and attention across the whole picture. V4.1 has rows in order, 1,024 positions and attention in order. Nothing explains the move.
- **Where the encoder came from, and how it changed.** The report doesn't say whether Vision-Exp and V4.1 started from the same trained encoder, though their weights suggest they did. How the training after September changed 1214's encoder isn't described either.

## Next

The encoder, the projector and the markers hold 485 million parameters, 0.064% of the model. [Chapter 16](16-the-whole-model.md) puts chapters 7 to 15 together. It counts every part of DeepSeek-V4.1-Flash-1214, from the token embedding to the drafter, until the total matches the 763.2 billion parameters in the released files.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.1, §2.1.1, §2.5, §3.1.1, §3.1.3, §3.2, §4.1, §4.2.1, §4.2.2 | The path for pictures, the encoder's design and sizes, the image biases, the two training stages, freezing and the optimisers, the training and serving systems, the data mix | `deepseek2026v41` |
| [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) | The original ViT: patches, the class token, learned positions and their interpolation | `dosovitskiy2020vit` |
| [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343) | The sigmoid loss of the first stage, with its starting scale and bias | `zhai2023siglip` |
| [Rotary Position Embedding for Vision Transformer](https://arxiv.org/abs/2403.13298) | Axial and mixed frequencies for 2D RoPE | `heo2024ropevit` |
| [DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal Understanding](https://arxiv.org/abs/2412.10302) | Tiles, the 2 × 2 merge and line breaks in DeepSeek's earlier design | `wu2024vl2` |
| [V4-Flash-Vision-Exp repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp) | V4's vision model: its code, settings and weights | `deepseek2026v4vision` |
| [DeepSeek-OCR: Contexts Optical Compression](https://arxiv.org/abs/2510.18234) | How few vision tokens a page of text needs | `wei2025ocr` |
| [DeepSeek-OCR 2: Visual Causal Flow](https://arxiv.org/abs/2601.20552) | The case against reading order | `wei2026ocr2` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Settings, `inference/vision.py`, `inference/image_processor.py`, the image handling in `inference/model.py`, the placeholder, the shard headers | `deepseek2026v41flash1214` |
| [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | September's encoder weights | `deepseek2026v41flashrepo` |
