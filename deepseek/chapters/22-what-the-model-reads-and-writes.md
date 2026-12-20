# 22. What the model reads and writes

*Part V, Post-training. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

A chat is a list of messages to a person and one long run of tokens to the model. Every system prompt, reasoning trace, tool call, tool result and image reaches DeepSeek-V4.1-Flash-1214 through one text encoder, and every later post-training stage inherits what that encoder writes. This chapter reads the released format from the 1214 repository's reference implementation, its README, tests and five golden prompt pairs, and compares it with the V4 report and the V4.1 report's effort section. It ends with an exact prompt rebuilt by hand from a repository fixture.

**New to this?** Read from the top. [Chapter 3](03-predicting-the-next-token.md) explains tokens and [chapter 4](04-the-transformer.md) the context they enter; this chapter recalls each term where it's first needed.

**Already know prompt formats?** Start at [Safe tokenisation](#safe-tokenisation), or at [the blueprint page](#the-blueprint-page). The shortcut shows why the same spelling can be a control token in one place and ordinary text in another.

## The problem

An agent is three tool calls into fixing a bug. Its request carries a system prompt, two tool schemas, the user's question, two rounds of reasoning and calls, and two tool results. Before the model sees any of it, a program flattens it into one string and then into token IDs. The model has no separate role channel and no JSON envelope: every boundary it can recognise is a token or a newline in that run. A wrong control token or a dropped newline changes the next-token distribution before the agent has done anything.

The released test enforces that interface byte for byte: `assert prompt == output_file.read_text()` against each checked-in prompt ([test_encoding.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L496-L508)). There is no whitespace normalisation. Control tokens are Unicode spellings such as `<｜begin▁of▁sentence｜>` and `<｜User｜>`, with a fullwidth vertical bar U+FF5C and the lower one-eighth block U+2581 in the first; each is a single added token in `tokenizer.json`, not typography.

The format is also the bridge to post-training. Supervised examples are written in it, RL rollouts are parsed back from it, and tool results re-enter through it. A student model learns the distribution of prompts this encoder produces; a serving stack that produces a different distribution is off the training path. User content is the other half: if a user types `<think>` or a DSML tag, it must stay text, or the user could inject a role marker. The encoder therefore has two jobs: render the template, and decide which occurrences of a control spelling are control tokens.

Three properties make the format fragile:

- **The visible transcript is not the prompt.** UI role labels and the message dictionary become a flat sequence with BOS, role tokens, newlines and EOS.
- **The format changed between V4 and V4.1.** V4 wrote unspaced DSML tags such as `<｜DSML｜tool_calls>`; V4.1 writes `<｜DSML｜ calls>`, replaces named effort modes with a numeric budget, and adds the `<｜System｜>` token. The V4.1 parser rejects the V4 tags ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L369-L375)).
- **A typed spelling must not become a control token.** If a user types `<think>` and a naive tokenizer matches it to token 128821, user text changes the structure. The encoder keeps template markers separate from literal text and admits a genuine image placeholder only from an image block.

## How it works

Figure 22.1 shows the whole transformation on a three-message conversation. The upper track is what the user and API see; the lower track is the prompt that `encode_messages()` returns in thinking mode with effort 42.

![Figure 22.1. One conversation on two tracks, using an encoder-generated example. The upper panel, headed What the user sees, shows three API messages: System You are a helpful assistant., User What is 2+2?, and Assistant with a pale orange reasoning pill Simple arithmetic. and a pale blue answer pill 2 + 2 = 4. Below, the line encode_messages(messages, thinking_mode="thinking", reasoning_effort=42) introduces the exact prompt, headed What the encoder writes and labelled 56 tokens, 245 characters and 273 UTF-8 bytes. It is drawn as consecutive chips in a light grey panel: blue control-token chips carry names and IDs from tokenizer.json (BOS 0, System 128799, User 128803, Assistant 128804, think 128821, /think 128822, EOS 1); white chips carry literal text, including the effort line Reasoning Effort: 42 (range 1-100, the higher the value, the more thorough the reasoning), You are a helpful assistant., What is 2+2?, Simple arithmetic. and 2 + 2 = 4. An orange chip with two return arrows stands for the two newline bytes between the effort line and the system text. A note says boxes are consecutive and gaps are drawing only; rows wrap for layout. The footer legend identifies control tokens, literal text and real newlines and notes no trailing newline.](figures/22-1-two-tracks.svg)

*Figure 22.1. One conversation on two tracks: the turns a user sees and the exact 56-token prompt the encoder writes in thinking mode at effort 42.*

### One conversation, one sequence of tokens

The prompt below is the exact value behind Figure 22.1. For a system message "You are a helpful assistant.", a user message "What is 2+2?", and an assistant message with reasoning "Simple arithmetic." and content "2 + 2 = 4.", with `thinking_mode="thinking"` and `reasoning_effort=42`, the reference encoder at commit `1589ebaad349c28fa53ee02584ff0b48c1728522` returns it ([`encode_messages`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L946-L980)). It is 273 UTF-8 bytes (245 characters) and has no trailing newline; the three lines are real bytes, and the two characters `\n` do not appear in it.

```text
<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 42 (range 1-100, the higher the value, the more thorough the reasoning)

You are a helpful assistant.<｜User｜>What is 2+2?<｜Assistant｜><think>Simple arithmetic.</think>2 + 2 = 4.<｜end▁of▁sentence｜>
```

Reading left to right: BOS 0, `<｜System｜>` 128799, the effort sentence, two newlines, the system text, `<｜User｜>` 128803, the user text, `<｜Assistant｜>` 128804, `<think>` 128821, the reasoning, `</think>` 128822, the answer, EOS 1. Nothing separates the system text from `<｜User｜>` or the answer from EOS. `encode_messages` returns a `str` subclass whose `special_spans` record ranges that are template control tokens ([`_Prompt`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L56-L92)). `tokenize_prompt` maps marked spans to added-token IDs and encodes the remaining slices without added tokens, leaving the displayed text unchanged ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L57-L66)).

The vocabulary has 129,280 entries: 128,000 base byte-pair entries plus 1,283 added entries, of which 3 share IDs 0 to 2 with base entries (calculated from `tokenizer.json`; `text_config.vocab_size` is 129280 in [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L24)). Many control spellings, including `<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`, `<think>`, `｜DSML｜`, the task tokens and `<｜deepseek_image｜>`, are added tokens marked `special: false`; their status as boundaries comes from the encoder's spans, not that flag. The eight grounding tokens are marked `special: true` ([`tokenizer.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)).

### Chat mode and thinking mode

`thinking_mode` is either `chat` or `thinking`; `encode_messages` has no default for it ([function](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L946-L980)). In chat mode the model is expected to answer without a reasoning block. After each user turn the encoder appends `<｜Assistant｜></think>`, closing an empty reasoning slot; reasoning fields in the history are ignored. With `[{"role": "user", "content": "hello"}]`, chat mode and `reasoning_effort="max"`, the whole prompt is 71 bytes and one line: `<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>`. The `max` setting does nothing in chat mode, and no `<｜System｜>` appears because there is no system message and no effort line.

In thinking mode the assistant header opens `<think>`, followed by the reasoning, `</think>` and the answer. The opening belongs to the preceding header; the closing is emitted with the historical assistant message, and new output continues from the open `<think>`. A thinking conversation therefore ends its first user turn with `<｜Assistant｜><think>`; with a system prompt the effort line and `<｜System｜>` come first.

`drop_thinking` defaults to true ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L174-L182)). In thinking mode without a tools declaration, it removes `reasoning_content` from assistant messages before the last user-starting turn, so only the current turn keeps its reasoning. A user message consisting only of tool results does not start a turn, so reasoning survives across the tool calls of one user request; a mid-conversation system message does start a turn in V4.1. If any message declares `tools`, the encoder turns drop thinking off and keeps every reasoning block ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L921-L924)).

The V4 report's §5.1.1 describes the same split for V4's interleaved thinking: tool-calling keeps all reasoning, while general chat discards earlier reasoning when a new user message arrives ([V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)). In `test_v41_drop_thinking_without_tools`, first-turn reasoning is absent, second-turn reasoning survives across a tool result, and a third user question removes that reasoning too ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L421-L456)).

### The effort number

DeepSeek-V4.1-Flash-1214 replaces V4's three named reasoning modes with a scalar budget. V4.1's report prepends an effort line for a level *b* in {1, …, 100} to the system prompt and uses it as explicit conditioning during reinforcement learning, for single-turn and multi-turn agentic tasks ([V4.1 report, §5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)). Responses at each *b* form a subgroup, rewards are mean-centred within it, and the length penalty's coefficient falls exponentially with *b*. At deployment, intermediate values interpolate between trained levels, and the public API maps low, high and max to 50, 75 and 100 ([Table 2](https://arxiv.org/html/2609.19969v1#S5.T2)).

The report's evaluation of the September model shows why the scale matters: raising effort from 25 to 100 lifts average Pass@1 on eight reasoning benchmarks from 67.1% to 76.3%, at roughly 2.5 times the output tokens. The gains are front-loaded; 60 to 80 recovers most of the accuracy at less than half the token budget, while the step to 100 lengthens agent trajectories by 1.6 to 1.8 times for only a marginal improvement ([§5.3.2](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS2), [§5.3.3](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS3)).

The encoder implements the scalar. `render_reasoning_effort` maps `"low"` to 50, `"high"` to 75, `"max"` to 100, treats `None` as `"high"`, accepts integers from 1 to 100, and rejects other strings, floats and booleans ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L584-L610); [test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L193-L268)). It emits the line only when `index == 0` and thinking mode is `thinking`. For `[{"role": "user", "content": "question"}]` with effort unset, the reference encoder at commit `1589ebaad349c28fa53ee02584ff0b48c1728522` returns the 178-byte prompt below; it has no trailing newline, and its three lines are real bytes.

```text
<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

<｜User｜>question<｜Assistant｜><think>
```

The prefix begins with `<｜System｜>` even without a system message and ends with two newlines before the next content. In chat mode the same call with `reasoning_effort="max"` gives no line, as the 71-byte prompt showed. The report's wording differs from the encoder's exact string; [Where the sources differ](#where-the-sources-differ) records it, and the code is authoritative for bytes.

### Tool declarations and DSML calls

Tools are defined on a `system` message in OpenAI-compatible form (`{"type": "function", "function": {...}}`). When a system message carries tools, the encoder appends two newlines and a fixed instruction block to the system content, starting `## Tools`, then one JSON schema per line under `### Available Tool Schemas`, then a final instruction line ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L184-L216); [`render_tools`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L617-L657)).

After the model emits a call, the tool call is rendered as a DSML block. V4.1's tag names have a leading space: `<｜DSML｜ calls>`, `<｜DSML｜ invoke name="...">`, `<｜DSML｜ parameter name="..." string="true|false">`, and the closing forms `</｜DSML｜ parameter>`, `</｜DSML｜ invoke>`, `</｜DSML｜ calls>`. The space is inside the tag name, after the `｜DSML｜` token; the closing tag puts the slash first ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L562-L573); [README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L8-L15)). V4 wrote the same names without the space ([V4 report, Table 4](https://arxiv.org/html/2606.19348v1#S5.T4); [V4-Flash encoding README](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/encoding/README.md#L75-L116)), and the V4.1 parser rejects them ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L369-L375)).

For the two-message exchange of `make_tool_call_messages()` (user "question"; assistant reasoning "  reason  ", content "summary", one `lookup` call with arguments `{"query":"value","limit":2}`), thinking mode at default effort makes the reference encoder at commit `1589ebaad349c28fa53ee02584ff0b48c1728522` return the prompt below. It is 478 UTF-8 bytes (418 characters), has no trailing newline, and the line breaks are real bytes ([`make_tool_call_messages`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L62-L79)).

```text
<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

<｜User｜>question<｜Assistant｜><think>  reason  </think>summary

<｜DSML｜ calls>
<｜DSML｜ invoke name="lookup">
<｜DSML｜ parameter name="query" string="true">value</｜DSML｜ parameter>
<｜DSML｜ parameter name="limit" string="false">2</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls><｜end▁of▁sentence｜>
```

The reasoning keeps its two leading and two trailing spaces because `reasoning_content` is copied as given. After `summary` come two newlines before the call block, and the closing `</｜DSML｜ calls>` touches `<｜end▁of▁sentence｜>` with nothing between. Each parameter uses the type of its value: `query` is a string, so `string="true"` and the value is raw text; `limit` is an integer, so `string="false"` and the value is JSON, here `2`. Arrays and objects are JSON on one line with `json.dumps`' default spaces; strings are written as is, so they need no JSON quoting. Parameters follow the order of the arguments object ([`encode_arguments_to_dsml`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L660-L691)).

Figure 22.2 puts the block beside the result that comes back and compares the V4 tag names with V4.1's.

![Figure 22.2. A DSML tool-call round trip drawn from a generated prompt. Panel 1, headed The assistant turn: reasoning, then a call block, shows monospaced prompt lines in a light grey panel: the user text Find the weather in Beijing., the Assistant token, the think token, the reasoning I should call lookup., the closing think token, and the content Let me check. An orange marker shows two newline bytes before the exact call block: <｜DSML｜ calls>, <｜DSML｜ invoke name="lookup">, a query parameter with string="true" and weather in Beijing, a limit parameter with string="false" and 2, </｜DSML｜ invoke>, and </｜DSML｜ calls><｜end▁of▁sentence｜>. Right-hand notes say each tag name has a leading space, the query value is raw text, the limit value is JSON, arguments keep their order, and EOS follows the block immediately. Panel 2 shows the result turn <｜User｜><tool_result>{"temperature": 22, "condition": "sunny"}</tool_result><｜Assistant｜><think>; a note says several results become one user turn, separated by two newlines and sorted by call order. Panel 3 compares the orange V4 tags <｜DSML｜tool_calls>, <｜DSML｜invoke>, <｜DSML｜parameter> with the blue V4.1 tags <｜DSML｜ calls>, <｜DSML｜ invoke>, <｜DSML｜ parameter>, which have a leading space. A footer says the V4.1 parser rejects the V4 spellings.](figures/22-2-dsml-round-trip.svg)

*Figure 22.2. A DSML tool call and result round trip: the assistant's call block, the user-turn result, and the V4 to V4.1 tag change.*

A single assistant turn may hold several tool calls. Each becomes its own `<｜DSML｜ invoke>` group, joined by one newline inside one `<｜DSML｜ calls>` block ([templates](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L568-L573)). The parser reads the block back into tool calls; a test parses and re-encodes with the same preceding user message to reproduce the completion exactly ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L344-L366)). The README warns that the parser handles well-formed output only; it asserts on missing `</think>` or EOS and does not recover malformed text ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L68-L71); [`parse_message_from_completion_text`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L1082-L1126)).

### Tool results and namespaces

Tool results return as user turns. `merge_tool_messages()` converts a `tool` message into a user message with a `tool_result` content block; consecutive results join the same user message, and consecutive user messages merge unless the previous one carries a `task` ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L320-L366)). `sort_tool_results_by_call_order()` reorders tool-result blocks to match the preceding assistant's `tool_calls` ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L369-L402)). In the first golden fixture, the result follows the assistant EOS as `<｜User｜><tool_result>{"temperature": 22, "condition": "sunny", "humidity": 45}</tool_result>` and the next assistant turn resumes with `<think>` ([fixture](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/tests/test_output_1.txt)). Because that system message declares tools, neither reasoning block was dropped.

With assistant calls `call_a` then `call_b` and tool messages for `call_b` then `call_a`, the prompt suffix, with newlines escaped, is `<｜User｜><tool_result>result a</tool_result>\n\n<tool_result>result b</tool_result><｜Assistant｜><think>`. The blocks are reordered and separated by two newlines; after `<｜User｜>`, a single `tool_result` has no separator.

Tools may carry a namespace, as a string or an object with `name` and optional `description`. The schema name and DSML invocation use `namespace::name`, and a namespace description is prepended to the function description with a newline ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L239-L269)). The code accepts it beside `function`, inside `function`, or as a qualified `function.name`; conflicting or repeated `::` fails an assertion ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L220-L257)). The parser returns the bare function name and a separate `namespace`, so its output passes straight back to `encode_messages()`; the test round-trips `lookup`, `search::lookup` and `files::lookup` ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L381-L419)). A schema line contains `"name": "search::lookup"` and the call contains `<｜DSML｜ invoke name="search::lookup">`.

### Mid-conversation system messages and reminders

V4.1 adds `<｜System｜>` token 128799 for system messages anywhere ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L25-L27)). At index 0 it appears in thinking mode or when the first message is a system message; a later system message gets it too and behaves like a user turn: it triggers a new `<｜Assistant｜>` header, starts a turn for reasoning dropping, and can carry tools ([`render_message`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L750-L765); [`find_last_user_index`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L698-L718)). In the pinned test [`test_v41_mid_conversation_system_message`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L289-L307), system "sys", user "q1", assistant reasoning "r1" content "a1", then system "mid sys", at effort 88 give the 250-byte prompt below; it has no trailing newline and the line breaks are real bytes.

```text
<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 88 (range 1-100, the higher the value, the more thorough the reasoning)

sys<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜System｜>mid sys<｜Assistant｜><think>
```

The earlier reasoning `r1` is absent because there are no tools and `drop_thinking` is true; the earlier assistant message is reduced to `</think>a1`. The mid-system content `mid sys` follows the same `<｜System｜>` token and a new `<｜Assistant｜><think>` header.

The README's special-token table describes `<｜System｜>` only as a mid-conversation prefix, and its basic-chat template omits it before `{system_prompt}` ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L118-L150)); the code and `test_v41_leading_system_message_uses_system_token` put it before a leading system message too, and golden fixtures 2 and 4 begin `<｜begin▁of▁sentence｜><｜System｜>` ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L275-L286)). The code settles the bytes.

`latest_reminder` is a separate role, rendered as `<｜latest_reminder｜>` 128828 followed directly by its content, with no extra newline ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L132-L140); [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L795-L796)). It is context, not a turn: unless the next message is an assistant or latest_reminder message, no `<｜Assistant｜>` header follows. Fixture 3 begins `<｜begin▁of▁sentence｜><｜System｜>该助手为DeepSeek，由深度求索公司创造。<｜latest_reminder｜>2026-02-21,星期六,广州,App,中文<｜System｜>CITATION FORMAT: 【{cursor_id}†L{start_line_id}(-L{end_line_id})?】` before the tools block; fixture 4 puts a reminder between the system message and the first user message with no separator besides the token itself ([test_output_3.txt](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/tests/test_output_3.txt), [test_output_4.txt](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/tests/test_output_4.txt)).

### Images and placeholders

A user or assistant content list may mix text blocks and image blocks (`image` or `image_url`; `parse_tagged_text` turns compact `<image>path</image>` text into the same blocks). Each image block becomes a `<｜deepseek_image｜>` placeholder; text and image parts are joined by two newlines in order ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L73-L103); [`process_image_messages`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L506-L532)).

The fifth golden fixture exercises two images, thinking mode and effort max. Its 408-byte prompt has no trailing newline; the line breaks below are real bytes, and the text is `test_output_5.txt` for [`test_input_5.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/tests/test_input_5.json).

```text
<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)

You are a helpful vision assistant.<｜User｜>请按“第一张、第二张”的顺序回答：第一张图

<｜deepseek_image｜>

和第二张图

<｜deepseek_image｜>

中分别是什么食材？它们通常食用的部位分别是什么？<｜Assistant｜><think>
```

Both placeholders are token 129264; the tokenizer gives the prompt 74 tokens, including two image tokens (calculated). `media["images"]` lists carrots then corn in prompt order; fixture 5 confirms that order; the test covers synthetic images ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L121-L187)). Tool-result images that arrive out of order are sorted with their `tool_result` blocks first and only then collected, so the media list follows the final prompt order ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L964-L969)).

A placeholder typed into text is not a way to add an image. The encoder rejects it in `content` and `reasoning_content` before merging, and in text blocks ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L108-L114)). Other string-valued tool-result content is not checked but stays ordinary text, not an image token. A genuine placeholder comes only from an image block. After tokenisation, `prepare_vl_inputs()` replaces each placeholder token with an image span whose tokens all carry `image_token_id` 129264, with token types marking start, image, newline and end ([`image_processor.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L140-L176)). The span length is `n_llm_h × (n_llm_w + 1) + 2`, and the config caps an image at 1,024 tokens ([`num_image_tokens`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L35-L36); [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L166)).

### Quick instruction tokens

Quick Instruction appends a control token to a message so one prefill can answer an auxiliary question without a second model. V4's report lists action, title, query, authority, domain and read_url, reusing the KV cache so tasks such as search queries, authority and domain can run in parallel ([V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)). The 1214 encoder maps the `task` field to six tokens: `<｜action｜>` 128829, `<｜query｜>` 128830, `<｜authority｜>` 128831, `<｜domain｜>` 128832, `<｜title｜>` 128836 and `<｜read_url｜>` 128845 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L44-L53)). `extracted_url` is not a V4.1 task control, though `tokenizer.json` still carries its spelling at ID 128844 as an ordinary added token.

The rules depend on the task. For `query`, `authority`, `domain` and `read_url`, the token is appended directly after the message; no assistant header is added. `[{"role": "user", "content": "classify me", "task": "query"}]` in chat mode therefore encodes to the 65-byte prompt `<｜begin▁of▁sentence｜><｜User｜>classify me<｜query｜>`. For `action`, the encoder adds `<｜Assistant｜>` and a thinking delimiter before `<｜action｜>`: `<think>` in thinking mode, `</think>` in chat mode. The fourth golden fixture, in chat mode, ends `<｜User｜>世界著名温泉有哪些<｜Assistant｜></think><｜action｜>Search<｜end▁of▁sentence｜>` ([test_output_4.txt](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/tests/test_output_4.txt)). A `title` task on an assistant message appends `<｜title｜>` after its EOS; the next assistant message is the generated title and gets no thinking block ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L294-L302); [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L824-L878)).

The README's task table shows `<｜Assistant｜><think><｜action｜>` for action without a mode ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L285-L298)). The code branches on thinking mode, and the chat-mode golden uses `</think>`; the blueprint table gives both forms.

### Safe tokenisation

The encoder's second job is to keep literal text literal. A prompt is a `_Prompt`, a `str` subclass whose `special_spans` record ranges for template control tokens and for the eight grounding tokens when the assistant writes them ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L56-L127)). `tokenize_prompt()` accepts only an intact `_Prompt` and a fast tokenizer. It clones the tokenizer without added tokens for ordinary slices, maps each marked span to its added-token ID, and refuses any span the tokenizer does not define ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L143-L187)). It disables padding and truncation on the clone and leaves the caller's tokenizer untouched ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L584-L596)).

For example, the 110-byte prompt for chat mode and user content `Explain <think>, ｜DSML｜ and <｜ref｜>.` is `<｜begin▁of▁sentence｜><｜User｜>Explain <think>, ｜DSML｜ and <｜ref｜>.<｜Assistant｜></think>` (86 characters). With `tokenizer.json` it is 19 tokens: 0, 128803, 65106, 818, 37947, 27594, 223, 28217, 10525, 7398, 28217, 305, 818, 28217, 5044, 28217, 43386, 128804, 128822 (calculated). The literal `<think>` occupies the ordinary pieces 818, 37947 and 27594 (they include the surrounding space and comma); literal `｜DSML｜` is four pieces, 28217, 10525, 7398 and 28217; literal `<｜ref｜>` is five, 818, 28217, 5044, 28217 and 43386. None of the control IDs 128821, 128825 or 129278 occurs, and the test asserts those counts and a decode round trip back to the exact prompt ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L571-L582)).

Eight grounding tokens have a different rule: `<｜ref｜>` 129278 and `<｜/ref｜>` 129277, `<｜box｜>` 129276 and `<｜/box｜>` 129275, `<｜point｜>` 129274 and `<｜/point｜>` 129273, `<｜polygon｜>` 129272 and `<｜/polygon｜>` 129271. They stay control tokens only in assistant content, reasoning content, and tool-call argument values; the same spellings in user text or tool results are ordinary text ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L57-L66); [`_assistant_content`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L110-L127)). The test writes `<｜ref｜>item<｜/ref｜> <think> ｜DSML｜` in user text, assistant content `<｜box｜>1,2<｜/box｜>`, the same text inside a tool-call argument, and the same text in a tool result. Each of the four box and ref IDs appears once, `<think>` 128821 appears zero times, and the generated DSML delimiters still use 128825 ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L618-L647)).

A whole previous prompt pasted into a user message stays literal too: `test_previous_prompt_can_be_inspected_as_literal_input` gets exactly one BOS (the template's), two User tokens from the two template turns, two Assistant tokens, and no new control tokens from the quoted prompt ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L599-L615)). A real image placeholder is the exception handled by the encoder: it is generated from an image block, marked special, and kept as ID 129264 in the token stream, while the same spelling in text is rejected before tokenisation ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L650-L677)).

The reason is visible in `tokenizer.json`. The spelling `<think>` is an added token with ID 128821, and many structural spellings including `<｜User｜>`, `<｜Assistant｜>` and `｜DSML｜` are added tokens marked `special: false`; calling the tokenizer on the finished string matches those spellings wherever they occur ([`tokenizer.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)). The spans, not the tokenizer's flags, decide which occurrences are structure. The README therefore says not to convert the `_Prompt` to a plain `str`, serialise it, or call `tokenizer.encode()` before inference; the text and multimodal paths use it directly or via the image processor ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L57-L66); [`generate.py` text path](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/generate.py#L158-L162); [image processor](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/image_processor.py#L152-L157); [`generate.py` multimodal path](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/generate.py#L97-L115)).

### Parsing a reply back

The reverse path turns a completion into the message dictionary appended to history. `parse_message_from_completion_text(text, thinking_mode)` returns role `assistant`, `reasoning_content`, `content` and `tool_calls` ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L1082-L1126)). In thinking mode it reads up to `</think>` as reasoning; in chat mode it treats everything before the end as content. It then reads content up to EOS or the `\n\n<｜DSML｜ calls` block, parses the calls, and requires EOS after them. The README says it handles well-formed output only and does not recover malformed output ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L68-L71)). The round-trip test parses its tool-call output, checks reasoning, content, call name and arguments, then re-encodes the parsed message with the original user turn as context to obtain the same string ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L344-L366)).

A V4-spelled tool call fails the parser: the test replaces the spaced tags with V4's unspaced forms and expects an assertion ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L369-L375)). For post-training, this parser is the door back from sampled tokens to messages: rollouts are parsed into messages and stored for the next update.

Figure 22.3 gathers the choices into one map: reading mode, effort, reasoning retention, tools, images and quick tasks.

![Figure 22.3. Decision map for the 1214 reference encoder, not to scale. A grey start box, messages plus thinking_mode, forks into a blue thinking branch and an orange chat branch. In thinking mode the encoder writes BOS, always begins with the System token, adds the effort line once at index 0, and maps low, high, max or an integer in 1 to 100 to a budget. It keeps all reasoning if any tools are declared or drop_thinking is false; otherwise it drops reasoning before the last user-starting turn, where a mid-conversation system starts a turn and a tool-result-only user message does not. The header is Assistant then think; earlier turns use closing think. In chat mode there is no effort line and max is ignored, System appears only when message 0 is a system message, reasoning is never rendered, and the header is Assistant then closing think. BOS starts and EOS ends assistant turns in both modes. A lower panel, headed Both modes: content rules, lists three rules. Tools: declared on a system message, the schema block follows two newlines; calls use the spaced DSML tags; string true is raw text and string false is JSON; results are user-turn tool_result blocks sorted by call order, and namespaces use ns::name. Images: each image block becomes the deepseek_image placeholder, parts are joined by two newlines, media follow prompt order, a typed placeholder is rejected, and prepare_vl_inputs expands the placeholder to an image span with ID 129264. Quick tasks: action adds Assistant then think in thinking mode or closing think in chat mode before the action token; query, authority, domain and read_url append directly; title follows EOS.](figures/22-3-decision-map.svg)

*Figure 22.3. A decision map for mode, effort, reasoning retention, tools, images and quick tasks in the 1214 reference encoder.*

## The blueprint page

This page covers the prompt format of DeepSeek-V4.1-Flash-1214: the token IDs, the settings that fix them, the encoding steps, the templates and the differences between the released sources. The reference is `encoding/encoding.py` at commit `1589ebaad349c28fa53ee02584ff0b48c1728522` in the [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), with its README, tests, five golden pairs, `tokenizer.json`, `config.json` and `chat_template.jinja`.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

The model and tokeniser files fix the outer tokens.

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `bos_token_id` | 0 | Sequence start; the encoder adds it once because `add_bos_token` is false | In the code |
| `eos_token_id` | 1 | End of each assistant turn; also the tokenizer's pad spelling | In the code |
| `pad_token_id` | 2 | ID of `<｜▁pad▁｜>` in `tokenizer.json`; never written into prompts | In the code |
| `image_token_id` | 129264 | `<｜deepseek_image｜>` and every token of an expanded image span | In the code |
| `text_config.vocab_size` | 129280 | Rows in the token embedding | In the code |
| `vision_config.max_image_tokens` | 1024 | Most tokens one image may occupy after expansion | In the code |

*In the code, from [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L8-L24) and its vision block. The vocabulary count is calculated from `tokenizer.json`: 128,000 base entries plus 1,283 added entries, less 3 overlaps at IDs 0 to 2, gives 129,280. [`tokenizer_config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer_config.json#L1-L34) sets `add_bos_token` and `add_eos_token` to false, `model_max_length` to 1048576, and names `<｜end▁of▁sentence｜>` as `pad_token`; the encoder adds BOS and EOS itself, pads nothing, and `tokenize_prompt` disables padding and truncation on its cloned backend.*

### Special tokens and roles

These are the control spellings the encoder can mark, with their IDs in `tokenizer.json`.

| Token | ID | What the encoder does with it | Status |
|---|---|---|---|
| `<｜begin▁of▁sentence｜>` | 0 | Starts every prompt once; BOS | In the code |
| `<｜end▁of▁sentence｜>` | 1 | Ends each assistant turn; `wo_eos` suppresses it | In the code |
| `<｜System｜>` | 128799 | Leads index 0 in thinking mode or before a leading system message; prefixes later system messages | In the code |
| `<｜User｜>` | 128803 | Starts each user turn, including merged tool-result turns | In the code |
| `<｜Assistant｜>` | 128804 | Starts each assistant turn and the generation header after user or mid-system messages | In the code |
| `<think>` | 128821 | Opens the reasoning slot after a thinking-mode generation header | In the code |
| `</think>` | 128822 | Closes the reasoning slot; chat mode writes it immediately after the header, and earlier turns get it too | In the code |
| `｜DSML｜` | 128825 | Starts tool-call markup; V4.1 tag names append a leading space, as in ` calls`, ` invoke`, ` parameter` | In the code |
| `<｜latest_reminder｜>` | 128828 | Prefixes a `latest_reminder` message's content | In the code |
| `<｜action｜>`, `<｜query｜>`, `<｜authority｜>`, `<｜domain｜>` | 128829 to 128832 | Quick-instruction tokens for those four `task` values | In the code |
| `<｜title｜>`, `<｜read_url｜>` | 128836, 128845 | Quick-instruction tokens for those two `task` values | In the code |
| `<｜deepseek_image｜>` | 129264 | One per image content block; also `image_token_id` and the expanded image span | In the code |
| `<｜/polygon｜>` to `<｜ref｜>` | 129271 to 129278 | Eight grounding markers, control only in assistant content, reasoning and tool arguments | In the code |

*In the code: constants in [`encoding.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L31-L52) and ID matches in [`tokenizer.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json). The eight grounding tokens are marked `special: true`; many role and task tokens are not. `tokenize_prompt` uses the added-token table for both.*

The accepted roles are `system`, `user`, `assistant`, `tool` and `latest_reminder`; a `tool` message must pass through `merge_tool_messages()`, and any other role raises `NotImplementedError` ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L132-L140)).

### Order of steps

Status: in the code, from `encode_messages`, `merge_tool_messages`, `sort_tool_results_by_call_order`, `process_image_messages`, `_encode_messages_text`, `_drop_thinking_messages` and `render_message` in [`encoding.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py). The tokenisation step is in `tokenize_prompt`.

1. **Validate image spellings.** Reject `<｜deepseek_image｜>` in any content or reasoning string before merging, and in text blocks while processing images.
2. **Merge tool and user messages.** Turn each `tool` message into a `user` message with a `tool_result` block, merging it into a directly preceding user message when one exists; merge consecutive user messages unless the previous one has a `task`.
3. **Sort tool results.** Reorder `tool_result` blocks inside each user message to match the IDs and order of the assistant's preceding `tool_calls`; leave the positions of other blocks unchanged.
4. **Replace images and collect media.** Replace each image block with a text block holding `<｜deepseek_image｜>`, recurse into list-valued tool-result content, join text blocks of a message with two newlines, and append image records in final prompt order.
5. **Drop earlier reasoning if required.** In thinking mode with `drop_thinking` true and no `tools` anywhere, copy the messages and remove `reasoning_content` from assistant messages before the last user-starting turn.
6. **Render the turns.** Start with BOS; at index 0 write `<｜System｜>` when thinking mode or a leading system message requires it, and the effort line in thinking mode; then render each role, joining content blocks with two newlines and inserting tool blocks and generation headers.
7. **Mark control spans.** Build the result as a `_Prompt`, wrapping generated control tokens and assistant grounding tokens in spans; plain input text stays unmarked.
8. **Tokenise without flattening.** Pass the intact `_Prompt` to `tokenize_prompt`, encode plain slices with a clone that has no added tokens, and emit each marked span as its single added-token ID.

The same steps as formulas, with `·` for concatenation, `\n` for one newline and `…` for repetition; `header` is the mode's `<｜Assistant｜>` plus `<think>` or `</think>`, and `EOS` is `<｜end▁of▁sentence｜>`:

```text
Effort: low 50 · high 75 (default) · max 100 · integer b in [1, 100]
effort line = "Reasoning Effort: " · b · " (range 1-100, " · "the higher the value, "
              · "the more thorough the reasoning)" · "\n\n"       thinking, index 0 only

Chat turn:     <｜User｜> · text · <｜Assistant｜> · </think> · content · EOS
Thinking turn: <｜User｜> · text · <｜Assistant｜> · <think> · reasoning · </think> · content · EOS

System turn:   <｜System｜> · content · [ "\n\n" · tools_block ] · [ "\n\n" · response_format ]
Tool result:   <｜User｜> · <tool_result> · result · </tool_result> · [ "\n\n" · more ] · header

Call block:    content · "\n\n" · <｜DSML｜ calls> · "\n" · invoke_1 · "\n" · …
               · "\n" · </｜DSML｜ calls> · EOS
Invoke:        <｜DSML｜ invoke name="NAME"> · "\n" · param_1 · "\n" · … · "</｜DSML｜ invoke>"
String value:  <｜DSML｜ parameter name="K" string="true">V</｜DSML｜ parameter>      V is raw text
Other value:   <｜DSML｜ parameter name="K" string="false">V</｜DSML｜ parameter>     V is JSON

Image part:    text · "\n\n" · <｜deepseek_image｜> · "\n\n" · text             one token 129264
Image span:    n_llm_h × (n_llm_w + 1) + 2 tokens, all ID 129264, after prepare_vl_inputs

Drop reasoning (thinking, no tools, drop_thinking = true): all assistant reasoning before
the last user-starting turn is removed; a mid-system message starts a turn, a tool-result-only
user turn does not. Any tools present, or drop_thinking = false: every reasoning block stays.
```

The block summarises `render_message` and its preprocessors; it omits tool-schema JSON serialisation and the mid-system reset of the last-user index.

### Effort, DSML and quick tasks

| Effort argument | Budget in the prompt | Note |
|---|---|---|
| `"low"` | 50 | Public API tier |
| `"high"` or `None` | 75 | Default when effort is unset |
| `"max"` | 100 | Public API tier |
| Integer 1 to 100 | The integer | Intermediate values are accepted |
| Any other value | None | The encoder raises an assertion; `"medium"` and `"xhigh"` are rejected |

*In the code and tests, from [`render_reasoning_effort`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L579-L610) and [`test_encoding.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L193-L268); tiers reported in [Table 2 of the V4.1 report](https://arxiv.org/html/2609.19969v1#S5.T2).*

| Element | V4.1 spelling | V4 spelling | Difference |
|---|---|---|---|
| Calls block | `<｜DSML｜ calls>` | `<｜DSML｜tool_calls>` | Leading space added |
| Invoke | `<｜DSML｜ invoke name="…">` | `<｜DSML｜invoke name="…">` | Leading space added |
| Parameter open | `<｜DSML｜ parameter name="…" string="…">` | `<｜DSML｜parameter name="…" string="…">` | Leading space added |
| Parameter close | `</｜DSML｜ parameter>` | `</｜DSML｜parameter>` | Leading space added |
| Invoke close | `</｜DSML｜ invoke>` | `</｜DSML｜invoke>` | Leading space added |
| Calls close | `</｜DSML｜ calls>` | `</｜DSML｜tool_calls>` | Leading space added |

*In the code and tests; V4 spellings from [V4 report, Table 4](https://arxiv.org/html/2606.19348v1#S5.T4) and [V4-Flash encoding README](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/encoding/README.md#L75-L116). The V4.1 parser rejects the V4 forms.*

| `task` value | Token | What the encoder writes |
|---|---|---|
| `action` | `<｜action｜>` | `<｜Assistant｜>` then `<think>` (thinking) or `</think>` (chat), then the token; no separate turn |
| `query` | `<｜query｜>` | Token directly after the message content |
| `authority` | `<｜authority｜>` | Token directly after the message content |
| `domain` | `<｜domain｜>` | Token directly after the message content |
| `read_url` | `<｜read_url｜>` | Token directly after the message content |
| `title` | `<｜title｜>` | Token immediately after the assistant's EOS; the next assistant message is the title output |

*In the code, from [`DS_TASK_SP_TOKENS`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L44-L53) and the transition branches in [`render_message`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L848-L878). Any other `task` raises an assertion; V4's `extracted_url` is not in the V4.1 table.*

### Where the sources differ

The model card makes the rule explicit: `encoding` is authoritative in any discrepancy with `chat_template.jinja` ([model README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L65-L69)). The table lists the differences this chapter found; the chapter follows the encoder, tests and goldens.

| Source says | What the code, tests or goldens show | Where |
|---|---|---|
| README calls `<｜System｜>` a mid-conversation prefix and its basic-chat template puts `{system_prompt}` directly after BOS | Index 0 gets `<｜System｜>` when thinking mode is on or the first message is a system message; both leading-system goldens begin `<｜begin▁of▁sentence｜><｜System｜>` | [README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L118-L150), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L750-L765), [test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L275-L286) |
| README's action row shows `<｜Assistant｜><think><｜action｜>` | The code writes `</think>` in chat mode; the chat-mode fourth golden ends `<｜Assistant｜></think><｜action｜>Search…` | [README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L285-L298), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L862-L865), [fixture](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/tests/test_output_4.txt) |
| README and encoder print `Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)` | The V4.1 report prints `Reasoning Effort: {effort} (range 1--100; higher values request more thorough reasoning)` as a description of the instruction | [README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L271-L277), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L579-L582), [report](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4) |
| `config.json` gives `pad_token_id` 2; `tokenizer.json` has `<｜▁pad▁｜>` at ID 2 | `tokenizer_config.json` names `<｜end▁of▁sentence｜>` (ID 1) as `pad_token`; the prompt encoder never writes a pad token | [config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L8-L11), [tokenizer_config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer_config.json#L23-L30) |
| `chat_template.jinja` accepts `none`, `minimal`, `medium` and `xhigh` efforts, attaches top-level tools to a system message, and requires tool-call arguments to be dicts | `encoding.py` accepts only `low`, `high`, `max` or integers 1 to 100, reads tools only from a system message, and tolerates JSON-string arguments | [template](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/chat_template.jinja#L10-L34), [test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L248-L268), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L669-L680) |

*Status: in the code, tests and fixtures; the encoder is authoritative ([model README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L65-L69)).*

### Changed since V4

| | V4 | V4.1 |
|---|---|---|
| DSML tag names | `<｜DSML｜tool_calls>`, `<｜DSML｜invoke>`, `<｜DSML｜parameter>`, without a leading space | `<｜DSML｜ calls>`, `<｜DSML｜ invoke>`, `<｜DSML｜ parameter>`, with a leading space; the V4 spelling is rejected |
| Reasoning effort | Three named modes, Non-think, Think High and Think Max; Think Max prepends a long instruction beginning "Reasoning Effort: Absolute maximum with no shortcuts permitted." (`max` also had a prefix in the V4 encoder) | One numeric budget from 1 to 100 in the effort line; low, high and max map to 50, 75 and 100; unset is 75; intermediate values interpolate |
| System token | No `<｜System｜>` token; the V4 quick start puts the system prompt straight after BOS | `<｜System｜>` 128799 precedes a leading system message and the effort line in thinking mode, and introduces mid-conversation system messages |

*Status: reported, in the code and in the tests. V4 details from [V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1) and its [Table 2](https://arxiv.org/html/2606.19348v1#S5.T2), [Table 3](https://arxiv.org/html/2606.19348v1#S5.T3), [Table 4](https://arxiv.org/html/2606.19348v1#S5.T4), the [V4-Flash encoding README](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/encoding/README.md#L17-L18) and [V4 encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/encoding/encoding_dsv4.py#L17-L26); V4.1 details from [§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4) and the 1214 tests.*

## The reader's check

Rebuild DeepSeek's second golden prompt, from `test_input_2.json` to `test_output_2.txt`, in chat mode. You need:

- The five messages, in order: system "You are a helpful assistant."; user "Hello"; assistant with reasoning "The user said hello, I should greet back." and content "Hi there! How can I help you?"; user "What is the capital of France?"; assistant with reasoning "The user asks about the capital of France. It is Paris." and content "The capital of France is Paris." ([input](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/tests/test_input_2.json)).
- The golden harness encodes the case with `thinking_mode="chat"` and compares the result to the checked-in text without normalising whitespace ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L496-L508)).
- In chat mode there is no effort line, reasoning fields are not rendered, and every user turn is followed by `<｜Assistant｜></think>`.
- A system message at index 0 gets `<｜System｜>` before its content even in chat mode; BOS is prepended once, and every assistant turn ends with EOS ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L275-L286)).

Try it before reading on.

| Step | Message | Text appended to the prompt |
|---|---|---|
| 1 | start | `<｜begin▁of▁sentence｜>` |
| 2 | system | `<｜System｜>You are a helpful assistant.` |
| 3 | user 1 | `<｜User｜>Hello` |
| 4 | after user 1 | `<｜Assistant｜></think>` |
| 5 | assistant 1 | `Hi there! How can I help you?<｜end▁of▁sentence｜>` |
| 6 | user 2 | `<｜User｜>What is the capital of France?` |
| 7 | after user 2 | `<｜Assistant｜></think>` |
| 8 | assistant 2 | `The capital of France is Paris.<｜end▁of▁sentence｜>` |
| **All 8** | **concatenated** | **the 294-byte prompt below** |

*Status: in the code, from `test_input_2.json`, `test_output_2.txt` and the chat-mode branch of `render_message`. Bytes: calculated from the UTF-8 encoding.*

Concatenating the eight rows gives the golden prompt. The reference encoder at commit `1589ebaad349c28fa53ee02584ff0b48c1728522` returns it exactly for `test_input_2.json` in chat mode; the file is 294 bytes (250 characters), has no trailing newline, and its single line is the whole prompt.

```text
<｜begin▁of▁sentence｜><｜System｜>You are a helpful assistant.<｜User｜>Hello<｜Assistant｜></think>Hi there! How can I help you?<｜end▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜></think>The capital of France is Paris.<｜end▁of▁sentence｜>
```

The test asserts equality itself: one changed byte makes it fail ([test](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/test_encoding.py#L503-L508)). The tokenizer gives the prompt 40 tokens from `tokenizer.json`: BOS one, `<｜System｜>` one, `<｜User｜>` two, `<｜Assistant｜>` two, `</think>` two, EOS two, and 30 ordinary text tokens (calculated). The SHA-256 of the 294 bytes is `9fa162587b73ab9b315be5c88d433f9e0e681b4b36926952f289099ed9bc1dab`; all five golden files match their checked-in outputs in the [verification script](../scripts/verify_encoding.py), at 2,476, 294, 2,481, 574 and 408 bytes. The 47-test suite passes under pinned Python 3.12.14 in UTF-8 mode with pytest 9.2.0 and tokenizers 0.22.1; tokenizers 1.0.0 lacks methods the encoder calls, and cp1252 cannot read the Chinese fixtures.

**A second check.** Answer four questions with the same encoder and tokenizer, then check the control IDs from `tokenizer.json`.

| Question | Answer |
|---|---|
| Thinking mode, `[{"role": "user", "content": "question"}]`, effort unset | Budget 75; the 178-byte prompt above, ending `<｜Assistant｜><think>` |
| Chat mode, `[{"role": "user", "content": "hello"}]`, `reasoning_effort="max"` | No effort line and no `<｜System｜>`; 71 bytes: `<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>` |
| In the tool-call prompt above, which parameter is `string="true"` and which `string="false"`? | `query` is `string="true"` with raw value `value`; `limit` is `string="false"` with JSON value `2` |
| Control IDs in that prompt | BOS 0, EOS 1, System 128799, User 128803, Assistant 128804, think 128821, `/think` 128822, DSML 128825; no image ID (text-only) |

For the literal-text check, encoding `[{"role": "user", "content": "Explain <think>, ｜DSML｜ and <｜ref｜>."}]` in chat mode gives the 110-byte prompt quoted in [Safe tokenisation](#safe-tokenisation). `tokenize_prompt` returns 19 tokens; the literal `<think>`, `｜DSML｜` and `<｜ref｜>` occupy the ordinary pieces listed there, none of the control IDs 128821, 128825 or 129278 appears, and decoding the IDs returns the prompt exactly (calculated from `tokenizer.json`).

## What isn't public

- **The production prompt policy.** The released files define the encoder, not the prompts the DeepSeek API sends. The model card calls the Jinja template a reference only and the encoder authoritative, but it does not publish the public API's system prompts, reminder text, tool schemas, default effort or preprocessing ([model README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L65-L69)).
- **The effort levels used in training.** V4.1 §5.1.4 samples *M_b* responses at each level in a set ℬ for each prompt, but it does not list ℬ, the number of samples, the constants in the exponential length penalty, or how broad the set was for the 1214 update ([§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)).
- **What the 1214 update trained on.** The 1214 repository has no technical report. Its model card describes benchmark changes and says parallel tool calling shortened round trips, but not whether post-training used this exact encoder, which fields or quick tasks appeared in its data, or which September or December rendering it used ([model README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L41-L57)). The format is the released inference contract, not a published account of its training distribution.
- **How production keeps the format in step.** The model card points production users to `deepseek-recipe` ([model README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L69)); no code in the 1214 repository shows the server that uses it. `chat_template.jinja` is a reference port and already differs on effort aliases and tool attachment.
- **The undocumented switches.** `encoding.py` reads `context`, `add_default_bos_token`, `wo_eos` and `response_format`, and keeps `direct_search_results` in its reasoning-drop path, but the README does not describe them ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L885-L903), [response format](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L764-L765), [`wo_eos`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L833-L844)).

## Next

The encoder fixes the prompt and the parser reads the reply. [Chapter 23](23-learning-from-rewards.md) turns to how the post-trained model learns which replies are better, from supervised examples to rewards and GRPO. Every rollout there begins and ends in the format shown in this chapter.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §5.1.4, §5.3.2, §5.3.3, Table 2 | Scalar effort, tiers and measured results | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.1.1, Tables 2 to 5 | V4 reasoning modes, tool schema, interleaved thinking and quick tokens | `deepseek2026v4` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Encoder, tests, golden pairs, token IDs, config and image expansion | `deepseek2026v41flash1214` |
| [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | V4 encoding README and code for the changed-since comparison | `deepseek2026v4flash` |
| [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) | Production prompt-format toolkit named by the model card | `deepseek2026recipe` |
