# 30. What changed in 1214

*Part VII, The 1214 release. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

On 14 December 2026, the model behind the `deepseek-flash` API changed again. The previous public release was V4.1-Flash-1017 on 17 October, and before that came V4.1-Flash in September. The December release is called V4.1-Flash-1214. This chapter compares the three published snapshots file by file. It separates three questions that a model name cannot answer: whether the architecture or settings changed, whether the prompt was built differently, and whether the numbers in the weights are new. The first can be answered exactly from released files. The second is partly visible in code and partly a matter for DeepSeek's hosted service. The third is established only in part.

**New to this?** Read from the top. The chapter uses the prompt format from [chapter 22](22-what-the-model-reads-and-writes.md) and the counts from [chapter 16](16-the-whole-model.md), and recalls each term where it's first needed.

**Already know the September design?** Start at [the eleven files](#the-eleven-files), or at [the blueprint page](#the-blueprint-page). The first shows exactly what was compared; the second gathers the hashes, changed lines and method in one place.

## The problem

A developer's code does not mention a date. It sends a conversation to `deepseek-flash` and receives an answer. In September, October and December that name pointed to three releases, each with different weights and a different model card. The API calls and prices stayed the same ([changelog](https://api-docs.deepseek.com/updates/)). The change therefore happens inside something the caller cannot see.

Three practical questions follow:

- **Does the architecture still match the book?** If a configuration value or a matrix shape changed in December, every count in chapters 7 to 16 would need checking.
- **Must an existing client change?** A prompt encoder that turns user text into model tokens is part of the interface. If the meaning of a token sequence changes, a client that kept its old encoder can send a different prompt from the one it displays.
- **What evidence supports the claimed improvements?** The December model card reports higher scores than October on five benchmarks. Those are measurements made by DeepSeek, using named harnesses. They are not evidence about the training method.

Files can settle the first and second questions in large part. They cannot settle the third beyond recording who reported what. The difficult part is not finding a difference between two releases. It is telling a difference in weights, a difference in code and a difference in the way a score was measured from one another.

The comparison here covers three public Hugging Face snapshots: September at revision `314113f8a7dadb388215396ba5fbee2c610a04d6`, October at `08c8657f02291e11b6f6b63e0e16014f8e748518`, and December at `1589ebaad349c28fa53ee02584ff0b48c1728522`. It does not rely on a moving `main` branch. A fixed revision is a promise that the bytes compared on 20 December will still be the bytes found through the same link later ([September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6), [October repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518), [December repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)).

## How it works

### Three releases on one API name

Figure 30.1 places the three releases on one line. September introduced the design this book describes. The 1017 model card calls October a minor update that improved reasoning, coding, agentic tasks and visual benchmarks ([1017 model card, line 45](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/README.md#L45)); its announcement promoted stronger performance, faster task completion and shorter outputs ([October announcement](https://api-docs.deepseek.com/news/news261017/)). December was presented as a further step in capability and a large cut in task wall-clock time through parallel tool calls ([December announcement](https://api-docs.deepseek.com/news/news261214/)). Nothing in those announcements describes a new attention mechanism, optimiser or layer count.

![Figure 30.1. A timeline from September to December 2026 with three public V4.1-Flash releases. On 10 September, V4.1-Flash introduced the 40-layer Causal Encoder-Decoder design and published the technical report. On 17 October, V4.1-Flash-1017 arrived as a minor update with a new model-card table. On 14 December, V4.1-Flash-1214 arrived with new weight files and a changed prompt encoder. All three share the same config.json and the same inference model, kernel, vision and Engram files. A bar underneath shows that the technical report still describes the September design; no technical report was published with the December weights.](figures/30-1-release-timeline.svg)

*Figure 30.1. Three V4.1-Flash releases between September and December 2026, and the evidence published with each.*

The names carry dates, not architecture versions. V4.1-Flash-1017 and V4.1-Flash-1214 both begin with `V4.1-Flash`. Their model cards link back to September and to each other ([1214 model card, Introduction](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L39-L41)). The December model card calls itself an "upgraded release" and says it builds on both earlier ones ([model card, line 41](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L41)). That wording is a claim about the release. The file comparison below tests which parts of the design it leaves intact.

One asymmetry matters from the start. The technical report was published with the September model. It describes V4.1-Flash, its architecture, training and September evaluation ([V4.1 report, abstract](https://arxiv.org/html/2609.19969v1)). No revised report accompanied October or December. Chapter [29](29-measuring-the-model.md) handles the September evaluation. This chapter keeps September's design and December's files apart.

### Comparing files by their contents

File names and sizes are weak evidence. A configuration file can keep its name and size after a value changes. A Python file can change while its line count stays similar. The comparison therefore hashes the contents of each file and records whether the bytes are identical. A SHA-256 hash is a fingerprint: if two files have the same fingerprint, their bytes agree; if it differs, the bytes differ. The result is deterministic and does not require reading a long diff.

The three trees share 84 files: 48 weight shards and 36 others. Setting aside the shards, the weight index, `tokenizer.json`, `LICENSE`, `.gitattributes` and the two example JPEGs leaves 30 code, settings, fixture, template, documentation and test files. Across those 30, 23 are byte-identical in September and December and seven differ. The seven are `README.md`, `chat_template.jinja`, `encoding/README.md`, `encoding/encoding.py`, `encoding/test_encoding.py`, `inference/generate.py` and `inference/image_processor.py`. Counting all 84 common files instead, 26 are identical and 58 changed: the 48 shards, the weight index, those seven, `.gitattributes` and `inference/examples/images/corn.jpeg`. The narrower 30-file count includes prose and tests. It is not the eleven-file comparison promised in the outline, which restricts the question to code and settings needed to run and encode the model.

The chosen eleven are the two configuration files, the four inference files that define the model's execution, the two inference scripts that call the encoder, the encoder implementation, the tokenizer configuration and the chat template. Figure 30.2 displays their state. Seven have identical contents in all three snapshots. One, `chat_template.jinja`, changed in October and changed again in December. Three more changed in December: `encoding/encoding.py`, `inference/generate.py` and `inference/image_processor.py`. In total, seven never changed and four did.

![Figure 30.2. A three-column comparison matrix for eleven code and settings files at the September, October and December snapshots. Each cell shows the first eight hex digits of the file's SHA-256 hash. Seven rows, for config.json, inference/config.json, inference/model.py, inference/kernel.py, inference/vision.py, inference/engram.py and tokenizer_config.json, have the same hash in all three columns. chat_template.jinja has three different hashes: d959d804 in September, 95b7033a in October and fdcec095 in December. inference/generate.py, inference/image_processor.py and encoding/encoding.py match between September and October and get new hashes in December: 6ebc1484, a7879f4e and bd194ea0 respectively. A summary at the bottom reads seven files unchanged and four changed by December.](figures/30-2-file-changes.svg)

*Figure 30.2. The eleven-file comparison: seven files never changed; four changed by December.*

This is evidence about code and settings, not about weights. The `tensor` files are not among the eleven. Reading their metadata requires a separate comparison, described below. Nor does a changed hash by itself say whether a change is a bug fix, a new feature or a safety measure. Those answers come from the lines inside the four files, and from the encoder's tests.

### Seven files that did not change

The stable group begins with `config.json` and `inference/config.json`. Both are byte-identical in September, October and December. The first is the public model configuration: 40 layers, width 5,120, four residual copies, 384 routed experts per layer, two Engram tables, three DSpark blocks and a 32-block vision encoder ([config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). The second is the smaller configuration used by the reference inference implementation ([inference/config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/config.json)). Since both are unchanged, none of the settings marked "in the code" in chapters 7 to 20 changes in December.

The four inference Python files that define and run the model's operations are also unchanged: `model.py`, `kernel.py`, `vision.py` and `engram.py`. The other two inference Python files in the eleven, `generate.py` and `image_processor.py`, are the callers that changed. The model's attention, compressor and indexer classes therefore describe the same operations, with the same names and calls, in all three releases ([inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py)). The vision encoder and Engram implementation likewise remain fixed ([inference/vision.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py), [inference/engram.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/engram.py)). `tokenizer_config.json` is the eleventh file and is also identical, so the tokenizer's declared special-token setup is unchanged ([tokenizer_config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer_config.json)).

One further file supports the same conclusion without entering the count. The `tokenizer.json` file has the same Git object identifier and the same 6,367,257 bytes in all three trees. The vocabulary and merge rules are therefore the same too. The December change is not a new tokenizer in the ordinary sense. It is a new rule for deciding which pieces of a prompt should be looked up as control tokens.

This result constrains what changed in December. Any improvement claimed for 1214 can come from different learned weights, from changes to how the prompt is tokenised, or from changes in the surrounding agent harness during evaluation. It cannot come from a newly configured layer count, expert count, cache layout or kernel implementation. Those are unchanged files. The comparison does not, of course, prove that the implementation is correct or efficient. It only shows that the same implementation is being used.

### The four files that changed

Figure 30.2 is easiest to read from the bottom up. Three of the four changing files are about turning a conversation into token IDs and turning generated IDs back into a reply. The fourth is the Jinja template supplied alongside the Python encoder.

**The encoder.** `encoding/encoding.py` grows from a program that mostly returns ordinary strings to one that returns a string subclass called `_Prompt`. The subclass adds `special_spans`, a tuple of character ranges that mark pieces of the visible prompt as template controls ([`_Prompt`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L56-L78)). Ordinary text remains an ordinary string. Whenever the encoder inserts a role marker, an end-of-turn marker or a thought delimiter, it wraps that piece with `_special()` so its range is recorded. Whenever it joins pieces, `_join_prompts()` carries their ranges into the joined string. The visible prompt does not gain extra characters. The structure becomes explicit.

The main new function is `tokenize_prompt(prompt, tokenizer)` ([`tokenize_prompt`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L156-L187)). It accepts only an intact `_Prompt`, not a plain string. It builds a temporary copy of the tokenizer's backend with the added-token table removed, then hashes the backend's vocabulary and added-token counts so an old cached copy cannot survive vocabulary changes. It walks the recorded spans: ordinary segments are encoded by the stripped tokenizer, while each special span must exist in the tokenizer's added-token table and is emitted as its own ID. The original tokenizer is not modified.

The details make the purpose clear. `_literal_tokenizer` clears both `padding` and `truncation` on its private copy, because batch settings on the caller's tokenizer should not shorten or pad an individual prompt ([`_literal_tokenizer`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L144-L153)). `_strip_input_spans` removes annotations that a caller may have attached to copied message data before composing a new prompt ([`_strip_input_spans`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L130-L141)). `_assistant_content` marks the eight grounding markers (`polygon`, `point`, `box` and `ref`, with opening and closing forms) when, and only when, they appear in assistant content, reasoning or tool arguments ([`_assistant_content`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L123-L127)). The image placeholder is inserted with `_special` so a real image keeps its image ID ([`process_image_messages`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L506-L528)).

The September encoder could produce the same visible prompt strings. Its golden fixtures are unchanged in December, byte for byte. What it could not do was distinguish a role marker written by the template from exactly the same characters typed by a user. The returned value was a string, so that history was gone before tokenisation. The full test for this is `test_literal_user_tokens_keep_template_boundaries`, which asks the encoder to place `<think>`, `｜DSML｜` and `<｜ref｜>` inside an ordinary user sentence and checks that none becomes a control ID ([test, lines 571 to 581](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L571-L581)).

**The two callers.** `inference/generate.py` now imports `tokenize_prompt` and passes its result to the model instead of calling the tokenizer directly. Both the interactive text path and the multimodal preprocessing path use it. In `generate()`, the line `toks.append(eos_id)` also puts the end-of-sequence ID back after decoding slices it off, so each returned completion includes its terminator ([generate.py, lines 85 to 87](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/generate.py#L85-L87), [lines 154 to 160](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/generate.py#L154-L160)). `inference/image_processor.py` applies the new path only when the prompt is an intact `_Prompt`; a raw preformatted string keeps the old encoding route ([image_processor.py, lines 144 to 159](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L144-L159)). That preserves compatibility for callers who construct a prompt themselves, at the cost of not giving them the new protection.

**The template.** `chat_template.jinja` is a helper for chat systems that render prompts with Jinja. It changed in October and again in December. The October version added aliases for OpenAI-style thinking settings and accepted `thinking=true/false`; the December version fixed how tool-result blocks and assistant content blocks are carried through and rejects an image placeholder hidden inside a text block ([October template](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/chat_template.jinja), [December template](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/chat_template.jinja)). It is not the authority on the format. The December model card says the encoder is authoritative whenever the two disagree ([model card, line 67](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L67)).

One inconsistency sits beside that explanation. The October repository contains a `chat_template.jinja` file, verified against the pinned tree, while its README says the release "does not include a Jinja-format chat template" ([October README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/README.md#L67-L69)). The December README again includes a template, described as reference only. No explanation for October's sentence is given. The comparison uses the file that is present and does not try to guess which statement was intended.

### What the encoder now protects

The change has a simple demonstration. In the September encoder, a user message containing the literal tag `<｜Assistant｜>` comes back inside a plain string. If the whole string is handed to the tokenizer, every occurrence of the tag becomes token ID 128,804, the special ID for an assistant role marker. The model cannot tell that one occurrence was typed by the user and another came from the template.

The December encoder produces the *same visible string* for the same message. It returns a `_Prompt`, not a plain `str`. Passing that object to `tokenize_prompt` gives a different ID sequence. The typed tag is split into ordinary subword pieces, while the real assistant marker at the end stays one special token. Calling `tokenizer.encode()` directly on the displayed text still produces the unsafe sequence; the protection belongs to the intact object and the new function, not to the characters alone.

![Figure 30.3. Two tokenisations of the same visible prompt. The user message is Quote this tag: <｜Assistant｜> and stop, followed by the template's assistant turn header and end-of-thought marker. In the top row, direct tokenization turns both occurrences of the tag into special ID 128804: the user's quoted tag is indistinguishable from the template marker. In the bottom row, the 1214 tokenize_prompt keeps the template's BOS, User, Assistant and end-of-thought IDs as controls and encodes the quoted tag as five ordinary pieces, with the overall sequence extending from 13 to 16 tokens. Both rows decode to the same displayed text.](figures/30-3-literal-tags.svg)

*Figure 30.3. Direct tokenisation treats quoted text as a role marker; the intact 1214 prompt keeps template controls and user text apart.*

The example is produced by the pinned September and December encoders with the December tokenizer, which is also unchanged from September. The message is one user turn, `Quote this tag: <｜Assistant｜> and stop.`, encoded in chat mode. Both encoders display the same 89-character prompt, `<｜begin▁of▁sentence｜><｜User｜>Quote this tag: <｜Assistant｜> and stop.<｜Assistant｜></think>`. A direct call to the tokenizer gives 13 IDs: `[0, 128803, 70404, 566, 14316, 28, 223, 128804, 305, 6409, 16, 128804, 128822]`. Two of them are ID 128,804: the user's quotation and the real role marker. The new function gives 16 IDs: `[0, 128803, 70404, 566, 14316, 28, 818, 28217, 88031, 28217, 32, 305, 6409, 16, 128804, 128822]`. Only the second 128,804 is the template's role marker. The first is replaced by five ordinary tokens that decode to the same fullwidth bars, letters and brackets. The final two IDs are the real assistant marker and `</think>`.

The same rule covers all control-token spellings in user text and tool results, not just the assistant token. The added test covers `<think>`, `｜DSML｜` and `<｜ref｜>`. It also checks that the template's opening BOS ID and closing assistant and thought IDs survive ([test, lines 571 to 581](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L571-L581)). The broader suite checks that a previous prompt quoted inside a new user or tool message receives only one set of role IDs, that real image placeholders keep the image ID while lookalike text does not become a control, and that padding or truncation settings on the caller's tokenizer do not alter the result ([tests, lines 584 to 680](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L584-L680)).

The grounding markers are the deliberate exception. In assistant content, reasoning and tool arguments, the eight polygon, point, box and ref markers remain control tokens, because the model generates them to point at objects or regions. In user text and tool results they are ordinary text. Genuine image placeholders are always controls, because each one corresponds to an actual image in the multimodal input ([README, lines 57 to 66](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L57-L66)).

This is the main substantive change visible in the December Python. It is an interface correction more than a new model feature. The visible prompt did not change for the repository's five golden fixtures. The sequence of IDs can now differ when a prompt contains characters that look like controls, and that difference is the point.

### New weights under the same shapes

A release can change weights without changing the code that runs them. The checks so far establish the stable code. The weight files answer the other half.

All three trees contain `model.safetensors.index.json`. Each index describes 96,085 tensors across 48 shard files and gives a total size of 510,286,023,000 bytes, the same total counted in [chapter 16](16-the-whole-model.md). They have exactly the same set of tensor names. That is what an unchanged architecture predicts: every parameter still exists at the same name and shape. October's index is byte-identical to September's. December's assigns 256 of those names to a different shard, all moved out of the first shard.

The contents are not the same. Each shard has a Git object identifier in the repository tree. All 48 shard identifiers differ between September and December, and all 48 differ between October and December as well. The first shard, for example, has object identifier `ed64b2e00da7669b19a7f0b8244bf87d3ab9980a` in September and `c8aa56b0c331bed492316cd339805e83c2835902` in December (first 40 hex digits as recorded by Hugging Face). Its file size falls from 970,533,624 bytes to 148,030,088 bytes because the tensors were redistributed among shards: the index assigns 256 tensor names to a different shard in December. Fifteen shard sizes happen to be equal in the two months, but none of their hashes is. Equal size is not equal content.

The index also shows that 256 tensor names moved to another shard. The first shard now holds fewer of them. This reshuffling matters to anyone validating a download file by file: the filenames still run from `model-00001-of-00048` to `model-00048-of-00048`, but a September checksum list cannot be reused for December. It does not show a change in tensor shape or count.

Taken together, the frozen configuration, frozen model code and new shard identifiers support a precise statement: V4.1-Flash-1214 uses new trained weights for the same architecture and settings as September and October. They do not show how those weights were obtained. The index records what the model contains, not the process that produced it.

### What DeepSeek says improved

The release note and the model card report scores from DeepSeek's own runs. They should be read as claims with stated harnesses, not as independent measurements.

The changelog lists five headline results for 1214: Terminal-Bench 4.1 at 61.1, Terminal-Bench Science 0.1 at 46.5, SWE-sweep at 13.1, OSWorld V2.1 at 83.3 and THU-ResearchMath at 65.7 ([Change Log, 14 December 2026](https://api-docs.deepseek.com/updates/)). The model card compares all five with October and several other models. Terminal-Bench 4.1 rises from 39.2 for 1017 to 61.1 for 1214, while Terminal-Bench Science 0.1 rises from 11.3 to 46.5. The card's notes say coding-agent benchmarks use the Claude Code harness; OSWorld scores marked with an asterisk use an official offline subset of 82 tasks; THU-ResearchMath is a private 65-problem test from Tsinghua University ([model card, lines 43 to 55](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L43-L55)). Those are different evaluations from the September report's tables. They do not replace them, and a comparison across them is not like for like.

The release note's central operational claim is about time. It says 1214 "keeps total output length comparable" to 1017 while using parallel tool calls to reduce tool-call round trips and wait time, shortening end-to-end task completion ([model card, line 57](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L57); [December announcement](https://api-docs.deepseek.com/news/news261214/)). The claim is not that the model writes fewer tokens. It is that the same work fits into less wall-clock time by overlapping waits for tools. Measuring that needs an agent harness, tool latency and a deadline. It is not visible in a file diff, and the released repository contains no measurements of it beyond the summary charts in the announcement.

Outside evaluations put numbers beside those claims, on different tasks. At least six independent publishers had posted 1214 results by 20 December; [appendix F](../appendices/F-outside-evaluations.md) surveys them. Artificial Analysis publishes an Intelligence Index v5.1 over nine of its own evaluations. Its pages on 20 December scored 1214 at max effort at 38, against 31 for 1017, while reporting 16.4 minutes per index task for 1214 against 11.7 for 1017 ([Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash)). The higher index and longer time are not a contradiction of DeepSeek's wall-clock claim: they measure a different mixture of tasks under a different harness, and do not compare per-task times on Terminal-Bench or DeepSWE.

Paweł Huryn's Bug Hunt Bench offers another narrow check. It plants 105 real bugs across two production TypeScript repositories and has agents find and fix them in one round per repository, with a blind judge scoring only the diff. Both DeepSeek releases ran through DeepSeek Harness and the DeepSeek API. In the board snapshot of 20 December, 1214 fixed 49.0 of 105 on average at max effort over three runs, against 42.7 for 1017 over seven runs. At high effort the figures were 47.3 and 39.2; at low effort, 46.3 and 34.8. The actual bills averaged $3.25 for 1214 at max against $1.84 for 1017 at max ([Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench/tree/24a4f04a6e08d4220d90500e23fb2738ad7870dd)). This is a private, single-maintainer benchmark with withheld repositories. Its score out of 105 cannot be converted into any vendor percentage, and it does not test long context, vision or kernels. It does show the same direction of improvement on a third-party task set.

October's announcement gives one training hint that the reports do not: it says 1017 uses "reinforcement learning with self-feedback" to improve end-to-end project development ([October announcement](https://api-docs.deepseek.com/news/news261017/)). That is a statement about 1017, not a description of 1214's recipe. The 1214 release announcement and model card give benchmark results, computer-use examples and claims about stronger self-training capabilities, but no corresponding training pipeline ([December announcement](https://api-docs.deepseek.com/news/news261214/)).

One further official sentence matters for training. The 14 December changelog entry says "DeepSeek V4.1 Flash was jointly trained on NVIDIA and Ascend 950DT GPUs and has been updated to the latest version DeepSeek-V4.1-Flash-1214" ([Change Log](https://api-docs.deepseek.com/updates/)). It is the only official statement on hardware and does not give counts, a split between vendors, a training duration or a cost. [Chapter 21](21-the-pre-training-run.md) keeps it apart from the September report's training details.

### What the files cannot establish

The files settle the configuration, the weights' identity and the tokenisation path. They do not settle the quality of the change.

A user's old client might call `encode_messages` and then `tokenizer.encode` on the returned text, as the September `generate.py` did. On ordinary messages that contains no control-like strings, the IDs are the same. On a message that quotes `<｜Assistant｜>` or another control token, that client still produces the old sequence, even if it downloads the December tokenizer. The fix is in the encoder and in the two inference callers; it is not a change to the vocabulary that a simple tokenizer update would inherit. Any integration that implements its own prompt assembly needs to apply the same boundary rule or adopt the released encoder.

A user's evaluation also needs more than a model update. Benchmarks in the December card use a fixed harness and sometimes an offline task subset. The scores say something about that setup. They do not separate how much of the gain came from the new weights, how much from changed tool-call behaviour and how much from the harness or task set. The outside evaluations above used their own tasks and methods, so they cannot serve as a replication of DeepSeek's numbers. They add independent evidence that 1214 improved on 1017, not a check on each individual vendor score.

The largest unknown is the training process. The October and December weights differ from September's, but the released code and cards describe neither the data nor the optimiser nor the post-training stages used to produce them. An entire release can therefore be new in its weights while leaving every architecture question in this book's earlier chapters untouched. That is the result of the comparison: continuity of design, a meaningful change to prompt tokenisation, new learned contents, and little evidence about how the new contents were made.

## The blueprint page

This page covers the comparison of the three public V4.1-Flash repositories: the eleven files used in the check, the exact changes to the encoder and its callers, the weight metadata, and the official claims. Unless a different repository is named, commit-pinned links point to the December snapshot at `1589ebaad349c28fa53ee02584ff0b48c1728522`.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

Every field of `config.json` and `inference/config.json` is the same in all three snapshots. The comparison therefore needs one row per file, not one per setting.

| File | September hash | October hash | December hash | Status |
|---|---|---|---|---|
| `config.json` | `8be45ce04760` | `8be45ce04760` | `8be45ce04760` | In the code |
| `inference/config.json` | `2e84f45cf1da` | `2e84f45cf1da` | `2e84f45cf1da` | In the code |
| `inference/model.py` | `e5decd76fe70` | `e5decd76fe70` | `e5decd76fe70` | In the code |
| `inference/kernel.py` | `1236c3507019` | `1236c3507019` | `1236c3507019` | In the code |
| `inference/vision.py` | `5d49edc196a4` | `5d49edc196a4` | `5d49edc196a4` | In the code |
| `inference/engram.py` | `11f35ecbead8` | `11f35ecbead8` | `11f35ecbead8` | In the code |
| `inference/generate.py` | `8668d67f7d10` | `8668d67f7d10` | `6ebc1484a2d5` | In the code |
| `inference/image_processor.py` | `482759e3bcc4` | `482759e3bcc4` | `a7879f4e2459` | In the code |
| `encoding/encoding.py` | `13231c592e95` | `13231c592e95` | `bd194ea0bb5f` | In the code |
| `tokenizer_config.json` | `6ac8c8dc065e` | `6ac8c8dc065e` | `6ac8c8dc065e` | In the code |
| `chat_template.jinja` | `d959d804d510` | `95b7033a693b` | `fdcec095c496` | In the code |

*Calculated: SHA-256 of each pinned file, first 12 hex digits shown. Equal strings mean identical bytes. The full digests can be recomputed from the three commits above.*

The table uses the eleven files that carry this model's settings, execution and prompt format. It excludes READMEs, tests, example files and dependency lists. Across the 30-file working subset defined above, 23 are unchanged and seven change by December; the extra changed files are documentation and tests. Across all 84 common files in the trees, 26 are unchanged and 58 change by December, including the shards and index. The number 7 of 11, and 4 of 11, uses the eleven-file set (calculated).

### What changed in each file

| File | September, October or December change | Effect on a caller |
|---|---|---|
| `encoding/encoding.py` | Returns `_Prompt` with `special_spans`; adds `tokenize_prompt`, `_literal_tokenizer`, `_join_prompts`, `_strip_input_spans` and `_assistant_content` | Must pass the intact prompt to `tokenize_prompt`; plain strings remain unsafe |
| `inference/generate.py` | Calls `tokenize_prompt`; appends EOS after stripping it for decoding | Uses the new path; returned completions include EOS |
| `inference/image_processor.py` | Uses `tokenize_prompt` for a `_Prompt`, legacy encode for raw strings | Multimodal prompts from the encoder get the new path |
| `chat_template.jinja` | October adds thinking aliases; December adjusts content and tool-result blocks and rejects hidden image placeholders | Reference only; encoder wins a discrepancy |
| `tokenizer.json` | Unchanged object identifier and size in all three trees | Vocabulary and merges are not the source of the change |

*Status: in the code, from the pinned files. The tokenizer object identifier is repository metadata.*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| Release dates | 10 September, 17 October and 14 December 2026 | [September](https://api-docs.deepseek.com/news/news260910/), [October](https://api-docs.deepseek.com/news/news261017/) and [December](https://api-docs.deepseek.com/news/news261214/) announcements |
| Training hardware statement | V4.1 Flash "jointly trained on NVIDIA and Ascend 950DT GPUs" | [Change Log](https://api-docs.deepseek.com/updates/), 14 December 2026 |
| Terminal-Bench 4.1 | 61.1 in 1214; 39.2 in 1017 | [Change Log](https://api-docs.deepseek.com/updates/); [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L45-L51) |
| Terminal-Bench Science 0.1 | 46.5 in 1214; 11.3 in 1017 | [Change Log](https://api-docs.deepseek.com/updates/); [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L45-L51) |
| SWE-sweep and OSWorld V2.1 | 13.1 and 83.3 | [Change Log](https://api-docs.deepseek.com/updates/); offline subset of 82 tasks for starred OSWorld scores |
| THU-ResearchMath | 65.7 | [Change Log](https://api-docs.deepseek.com/updates/); private 65-problem set |
| Tool-call claim | Parallel tool calls reduce round trips and wait time at comparable total output length | [December announcement](https://api-docs.deepseek.com/news/news261214/); [model card, line 57](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L57) |
| October training hint | 1017 uses "reinforcement learning with self-feedback" for project development | [October announcement](https://api-docs.deepseek.com/news/news261017/) |

*Reported by DeepSeek. These are vendor-run or vendor-supplied statements, not independent replications. The scores use a different set of benchmarks and harnesses from the September report's Table 3.*

### Order of steps

Status: in the code, from the December `encoding/encoding.py`, `inference/generate.py` and `inference/image_processor.py`.

1. **Compose the visible prompt.** The encoder lays out the system, user, assistant and tool turns using the roles, markers and templates described in [chapter 22](22-what-the-model-reads-and-writes.md). As each template marker is added, it is tagged as a special span.
2. **Tag grounding markers.** In assistant content, reasoning and tool arguments, the eight region markers receive spans. The same characters in user text and tool results do not.
3. **Tag real images.** Each genuine image placeholder receives a span; text that merely spells the placeholder does not.
4. **Return an intact prompt.** The result is a `_Prompt`: a `str` subclass whose displayed text is ordinary text and whose `special_spans` record the tagged character ranges.
5. **Strip the input copy.** Before composing from caller-supplied messages, annotations attached to that data are discarded so a caller cannot promote its own text into controls.
6. **Make a literal tokenizer.** Remove the added-token table from a private copy of the backend, disable padding and truncation on that copy, and keep the special-token table for lookup.
7. **Encode the gaps.** Encode each ordinary segment between spans with the literal tokenizer, without adding special tokens.
8. **Insert controls by lookup.** For each span, require the exact control string in the tokenizer's added-token table and emit its ID. Reject an unknown control token.
9. **Pass the IDs onward.** `generate.py` sends the resulting list to the model. Its returned completion now includes the EOS ID, and the image processor uses the same route for intact multimodal prompts.

The same steps as formulas, for a prompt string *p* with control spans `[(a_1, b_1), …, (a_k, b_k)]`:

```text
literal(segment) = tokenizer without added tokens, padding or truncation
prompt          = _Prompt(text, special_spans)
special_spans   = character ranges tagged as template controls, images or assistant markers

ids = literal(p[0:a_1]) ++ [id(p[a_1:b_1])] ++ literal(p[b_1:a_2])
      ++ ... ++ [id(p[a_k:b_k])] ++ literal(p[b_k:])

direct(p) = tokenizer.encode(p, add_special_tokens=False)
```

The formulas omit what happens when a typed control-like string occurs inside a larger ordinary segment: it simply stays in that segment and is encoded by the literal tokenizer. A direct call to `tokenizer.encode` is shown only for contrast; the new `tokenize_prompt` rejects a plain string and requires the intact `_Prompt`.

### The eleven files

| Group | Files | Better thought of as |
|---|---|---|
| Settings | `config.json`, `inference/config.json`, `tokenizer_config.json` | Shape and interface declarations |
| Model execution | `inference/model.py`, `inference/kernel.py`, `inference/vision.py`, `inference/engram.py` | What computations the weights take part in |
| Prompt path | `encoding/encoding.py`, `inference/generate.py`, `inference/image_processor.py`, `chat_template.jinja` | How text and images become controls, tokens and returned completions |

*The grouping is this book's. The seven unchanged files are the three settings and the four model-execution files. The four changed files are the three remaining prompt-path files and the template. Counting confirms 7 + 4 = 11.*

### Changed from September

| | September V4.1-Flash | December V4.1-Flash-1214 |
|---|---|---|
| Configuration and architecture | 40 layers, width 5,120, four copies, 384 experts | Identical files and values |
| Model and kernel code | `model.py`, `kernel.py`, `vision.py`, `engram.py` at September revision | Byte-identical |
| Tokenizer vocabulary | 6,367,257-byte `tokenizer.json` | Identical object identifier and size |
| Prompt return type | Plain `str` | `_Prompt` with recorded control spans |
| Tokenising text that looks like a control | The tokenizer sees one flat string | Ordinary segments are encoded without the added-token table; only tagged spans become controls |
| Inference calls | `tokenizer.encode(prompt)` | `tokenize_prompt(prompt, tokenizer)` |
| Generated completion | EOS stripped from the returned list | EOS appended back after slicing for decoding |
| Template | Changed in October and again in December | Reference only; encoder authoritative |
| Weights | 96,085 tensors, 48 shards, index total 510,286,023,000 bytes | Same names, count and total; all 48 shard object identifiers differ; 256 tensor names moved to another shard |
| Training report | V4.1 technical report | No report; changelog states joint NVIDIA and Ascend 950DT training |

*Status: in the code and repository metadata, except the last row, which is reported by DeepSeek. All three trees contain an index file with the same 96,085 names and total; October's index is byte-identical to September's and December's reassigns 256 names.*

## The reader's check

Compare the eleven code and settings files across the three releases and state how many are byte-identical in all three and how many changed. You need:

- The three pinned repository commits: September `314113f8a7dadb388215396ba5fbee2c610a04d6`, October `08c8657f02291e11b6f6b63e0e16014f8e748518` and December `1589ebaad349c28fa53ee02584ff0b48c1728522`.
- The eleven files: `config.json`, `inference/config.json`, `inference/model.py`, `inference/kernel.py`, `inference/vision.py`, `inference/engram.py`, `inference/generate.py`, `inference/image_processor.py`, `encoding/encoding.py`, `tokenizer_config.json` and `chat_template.jinja`.
- A checksum function such as SHA-256. The object identifier in each repository tree also suffices when the files are stored as Git blobs.

Try it before reading on.

| File | September to October | October to December | September to December |
|---|---|---|---|
| `config.json` | Same | Same | Same |
| `inference/config.json` | Same | Same | Same |
| `inference/model.py` | Same | Same | Same |
| `inference/kernel.py` | Same | Same | Same |
| `inference/vision.py` | Same | Same | Same |
| `inference/engram.py` | Same | Same | Same |
| `inference/generate.py` | Same | Changed | Changed |
| `inference/image_processor.py` | Same | Changed | Changed |
| `encoding/encoding.py` | Same | Changed | Changed |
| `tokenizer_config.json` | Same | Same | Same |
| `chat_template.jinja` | Changed | Changed | Changed |
| **All eleven** | **1 changed** | **4 changed** | **4 changed** |

*Calculated from the SHA-256 digests in the blueprint table. The seven files unchanged in every comparison are the first six rows and `tokenizer_config.json`; the other four changed by December. The October state matters for the template only.*

The result is exact: seven of the eleven files never changed, and four did. Among the four, three changed only in December and the template changed in both October and December. Across the 30-file working subset, the wider count is 23 unchanged and seven changed, because the READMEs and encoder tests also changed. Across all 84 common files, including shards and index, 26 are unchanged and 58 changed. State which set is being counted before quoting any of these numbers.

**A second check.** Count the special role tokens in the direct and protected tokenisations of `Quote this tag: <｜Assistant｜> and stop.`, shown in Figure 30.3. The direct list has 13 IDs and contains 128,804 twice, at positions 8 and 12 counting from one. The protected list has 16 IDs and contains 128,804 once, at position 15. The prompt contains two copies of the assistant marker: one inside the user's quotation and one added by the template. Only the protected tokenisation matches that split. Both lists decode to the same displayed prompt; the count of control IDs is the difference.

## What isn't public

- **How 1214 was trained.** The model card and announcement report scores, examples and capabilities. The changelog's only training-related sentence names NVIDIA and Ascend 950DT GPUs as joint training hardware. None says what data, optimiser, reinforcement learning or distillation produced the December weights. October's announcement attributes "reinforcement learning with self-feedback" to 1017; that is not a disclosure about 1214.
- **What changed inside the weights.** All 48 shard object identifiers differ between September and December, but DeepSeek publishes no weight-difference analysis, intermediate checkpoint, ablation or data card for 1214. The evidence establishes new contents, not how they were obtained or which capability gains they cause.
- **How the hosted API uses the new encoder.** The released Python shows how the public reference path now protects control-like text. It does not show the code or deployment history of the hosted service, so the date on which every API request began using these boundaries is not public.
- **A replication of the vendor's benchmark scores.** Several outside evaluations appeared within days. Artificial Analysis scored 1214 at 38 on its own nine-test Intelligence Index against 31 for 1017; Bug Hunt Bench recorded 49 of 105 planted bugs against 42.7 on its private task set; LiveBench 2.0 put 1214 at overall 70.2 against 67.6 for 1017 in its 16 December release. Vals AI's index gives 61.46% ± 1.30, ARC Prize reports 95.5% on ARC-AGI-1 and 80.8% on ARC-AGI-2 at max, and MathArena reports 50.70% ± 7.89 on ArXivMath. None replicates DeepSeek's benchmark set or scoring; Bug Hunt Bench runs through DeepSeek Harness and API. [Appendix F](../appendices/F-outside-evaluations.md) records methods and limits. The model card gives no raw trajectories, run-to-run spread or uncertainty intervals for its own scores.
- **Why October's README denies a template it contains.** The pinned October tree includes `chat_template.jinja`, while the October README says the release "does not include a Jinja-format chat template". No erratum or explanation accompanies either file. The December README includes one again and says the encoder controls.

## Next

The design held, the prompt path changed and the weights were replaced. That leaves the practical question for anyone who wants to build or test such a model: which decisions can be made from public evidence, which must be guessed, and in what order should the work proceed? [Chapter 31](31-the-build-plan.md) gathers the blueprint pages into one build plan and sets out what to settle first, what can run in parallel and what a smaller test can still teach.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1-Flash-1214 (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | December files, model card, encoder, inference callers, tests, weight index | `deepseek2026v41flash1214` |
| [DeepSeek-V4.1-Flash (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | September baseline files, weight index and README | `deepseek2026v41flashrepo` |
| [DeepSeek-V4.1-Flash-1017 (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | October files, template change and model card | `deepseek2026v41flash1017` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), abstract, §4.2.1, §5.3 | September design and evaluation; boundary of what the report covers | `deepseek2026v41` |
| [Change Log](https://api-docs.deepseek.com/updates/) | December hardware statement and headline scores | `deepseek2026changelog` |
| [V4.1-Flash-1214: More Autonomy, Less Effort](https://api-docs.deepseek.com/news/news261214/) | December release date and parallel-tool-call claim | `deepseek2026news1214` |
| [V4.1-Flash-1017: Wish-Driven Programming Made Real](https://api-docs.deepseek.com/news/news261017/) | October release date and the self-feedback training hint | `deepseek2026news1017` |
| [DeepSeek-V4.1-Flash: Smarter, Faster, More Efficient](https://api-docs.deepseek.com/news/news260910/) | September release date and scope | `deepseek2026news0910` |
| [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash) | Independent Intelligence Index v5.1 score and time per task for 1214 against 1017 | `artificialanalysis2026v41flash1214` |
| [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench) | Third-party 105-bug coding evaluation: scores by effort, run counts and actual bills; DeepSeek rows use DeepSeek Harness and API; snapshot at commit `24a4f04a` | `huryn2026bughunt` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.1.1 | Baseline V4 prompt format and the changes V4.1 introduced | `deepseek2026v4` |
| [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) | Maintained production prompt encoder and parser named by the model card | `deepseek2026recipe` |
