# MICA · Molecular In-Context Adaptation

**Model and episode specification · MICA/3 · 17 December 2026**  
Companion document · [DATA_GENERATION.md](DATA_GENERATION.md)

**One model, two outputs.** MICA uses one shared scalar regression head for every score and a language-model head for generating SMILES. Supply a sparse table of molecules and numbers. No score datatype declaration is required.

| Intent | Example after the history | Supervision or result |
| --- | --- | --- |
| Score two properties | `[MOL]CCOCCOCCO[/MOL] [S1] [S4]` | Read two scalar estimates with the same head in one pass |
| Impute one property | `[MOL]CCOCCOCCO[/MOL] [S1 EQ 1] [S4]` | Predict S4 with S1 known |
| Design within a range | `[S3 GE 0.65] [S3 LE 0.75] [S4 EQ 3] [MOL]` | Generate SMILES one token at a time through `[/MOL]` |

The target is **1,000,000 token positions in one episode**. Examples, query, molecular delimiters, property expressions and generated continuation all count. We want to test whether evidence near the beginning can change both predictions and proposed molecules at the end. Training starts from scratch. Evaluation uses fixed weights and adds measured feedback to the history.

**Migration from MICA/2.** Drop the datatype map and all type-dependent routing. Replace each explicit query expression with a bare slot. Keep one position per expression, rebuild numerical inputs, labels and support caches, and keep the SMILES tokenizer unchanged. Use [prior 0.4](DATA_GENERATION.md#pilot-configuration) for new data.

**Start here.** Build a serializer that reproduces the [worked episode](#worked-episode). Then implement the [model and loss](#model-and-loss) against that fixture. The [data generator](DATA_GENERATION.md) can be developed in parallel. To check the fixture immediately, run the following command in the directory containing this file with Python 3.10 or later. It runs the single Python block at the end of this document using only the standard library.

```sh
awk '/^```python$/{emit=1; next} /^```$/{emit=0} emit' MICA.md | python3 -
```

On systems without `awk`, save the [Python block](#runnable-fixture-check) as `check_mica.py` beside this file and run `python3 check_mica.py`.

Expected last line · `PASS MICA/3 | support=70 | branches=5 | feedback=85 | window=1000000`

**Navigation** · [Episode contract](#episode-contract) · [Numeric operators](#numeric-operators-and-validation) · [Shared regression head](#shared-regression-head) · [SMILES tokens](#smiles-tokens) · [Million-token context](#million-token-context) · [Five requests](#five-requests) · [Feedback](#feedback-and-evaluation) · [Implementation milestones](#first-implementation-milestones)

## Scope and decisions

| Status | Decision |
| --- | --- |
| Frozen interface | Sparse rows, anonymous episode-local slots, operator semantics, parallel score requests, autoregressive SMILES generation, literal token prefixes and measured feedback |
| Research scope | Existing unlabeled molecular structures with synthetic supervision during pretraining. Reserve experimental labels for evaluation. Report where the structures came from |
| Context target | 1,000,000 actual positions in a single task with a stable slot mapping. Validate useful context separately from allocation |
| Reference implementation | One decoder-only transformer, one position per SMILES token or score expression, one numerical encoder, one scalar head, one SMILES head and a shared support cache |
| Experimental choices | SMILES segmentation, attention pattern, model size, normalization fallback, slot capacity, proposal budget and training length mixture |

Keep the interface version separate from the sampler version. Molecular graphs may be used privately for scoring, deduplication and validation. The model receives only the serialized SMILES and score stream. The scientific claim to test is transfer to unseen objectives in both directions. Success on new seeds alone would establish a narrower result.

| Capability | Input after the support | Expected behavior |
| --- | --- | --- |
| Score | Delimited SMILES and one or more requested slots | Return one estimated value per slot in one forward pass |
| Impute | Delimited SMILES, known measurements and disjoint requested slots | Condition on those measurements |
| Design | Compatible goals and `[MOL]` | Sample SMILES tokens until `[/MOL]` |
| Extend | Goals, `[MOL]` and a SMILES token prefix | Complete that literal prefix and validate the resulting molecule |
| Update | A proposed SMILES and newly measured cells | Append or merge the sparse row and issue a new request |

## Episode contract

An episode fixes the scoring rules, units and slot assignment for all rows, requests and feedback rounds. The support comprises the measured rows available before a request. Sample a fresh permutation of distinct slot IDs in the next episode. No property has a permanent output head.

| Object | Required fields | Visibility |
| --- | --- | --- |
| Episode | `format`, `support` | Derive the active slot IDs from the visible records and the request. Serialize only delimiters, SMILES tokens and score expressions |
| Support row | SMILES plus a sparse mapping from slots to raw measured values | Visible. Retain zeros. Omit unobserved values |
| Score request | SMILES, known values and ordered, nonempty `ask` list | Visible. Keep labels for requested slots in a separate target object |
| Design request | Ordered goal triples and optional `prefix_smiles` | Visible. Store the target continuation separately for training |
| Evaluator | Graph IDs, hidden score families, scoring programs, calibration, reporting precision, masks and noise state | Private. An evaluator can score fresh valid graphs under the same rules |
| Audit record | Seeds, difficulty estimates, witness identity, hidden rows and rejected draws | Private. Keep it out of attention, normalization and positional features |

Use a list of goal triples. A dictionary keyed by slot would overwrite one bound of an interval. Keep raw values until the input encoder. The SMILES strings are model content. Graph identity keys, task names, JSON punctuation and field names are bookkeeping.

### Serialization

```text
history       = [BOS] (molecule observed* [SEP])*
molecule      = [MOL] smiles_token+ [/MOL]
score_request = molecule observed* query+
design_prompt = goal* [MOL] prefix_token*
continuation  = new_smiles_token* [/MOL]
observed      = [slot EQ value]
query         = [slot]
goal          = [slot operator value]
```

A star allows zero or more occurrences and a plus requires at least one. A complete molecule must contain at least one SMILES token. Concatenate history and exactly one request for the simplest implementation. Each complete support record ends in `[SEP]`. Begin the next request immediately. There is no `[CTX]`, mode, schema, missing-value or role token.

Every score expression occupies one position. Placement and the presence of a numeric payload determine its meaning.

| Expression | Meaning | Model input |
| --- | --- | --- |
| `[S1 EQ 0]` after a completed molecule | Measured zero | Slot, operator and number |
| `[S1]` at the end of a scoring request | Predict S1 | Slot embedding alone |
| S1 omitted from a support row | Unmeasured | No position |
| `[S1 EQ 0]` before the molecule to generate | Desired zero | Slot, operator and number |
| S1 omitted from the goals | Unconstrained | No position |

A bare slot is legal only in the final scoring suffix. It carries no operator, number, placeholder, missing-value token or datatype. Order known values before bare slots. Query indices and loss masks are derived from the request structure. Keep those masks separate from model embeddings.

Use a separate branch for each request. When scoring a graph already present in support, remove its previous row before normalization and move only the permitted known cells to the request. This prevents an answer from appearing in its own history. Repeated observations of one graph can be merged by slot. For conflicting replicates, use a declared aggregation policy before serialization.

### Numeric operators and validation

The interface accepts one domain of finite real numbers. Parse `3`, `3.0` and `3.00` identically. Never infer a column restriction from decimal places, integer-looking examples or observed extrema. Optional reporting resolution can be retained in the evaluator's audit record. It does not enter the baseline encoder or select a head.

| Design expression | Meaning for the measured outcome y |
| --- | --- |
| `[S1 EQ v]` | Point target v. Exact match by default |
| `[S1 NE v]` | Exclude v |
| `[S1 GT v]` or `[S1 GE v]` | Greater than v or at least v |
| `[S1 LT v]` or `[S1 LE v]` | Less than v or at most v |
| `[S1 GE a] [S1 LE b]` | Both bounds must hold |

Combine goals with AND. Check consistency in the original numerical units. A measured cell always uses `EQ`. In a design request, the same operator gives a desired point. If an experiment needs approximate hit verification, declare an absolute tolerance per property before sampling. The evaluator may then count `abs(y - v) <= tolerance` as an EQ hit. Keep NE and the inequalities literal. To specify a desired interval to the model, send both bounds.

A range test has a yes/no outcome. Keep numerical measurements when available so the same property can be queried at different thresholds. If only pass/fail was measured, record 0 or 1 in an anonymous slot. That observation does not identify the original measurement. The baseline supports point observations. Censored measurements would need a separate extension.

| Input | Public request validator |
| --- | --- |
| `[S1 EQ 0] [S1]` on the same scoring molecule | Reject known and requested overlap |
| Duplicate requests, invalid slot IDs, unsupported operators, nonfinite values | Reject malformed input |
| Bare slot inside a support row, or a bound after the scoring molecule | Reject invalid placement |
| `[S3 GT 0.7] [S3 LE 0.7]` | Reject empty interval |
| `[S3 EQ 0.69] [S3 GE 0.70]` | Reject conflicting point and bound before hit tolerance |
| `[S1 GT 0]` or `[S4 EQ 1.5]` | Valid numeric goals, independent of the visible value history |
| `[S4 GT 2] [S4 LT 3]` | Valid real interval. A private counting rule would make it infeasible |
| A legal slot with no visible examples | Permit and report separately as cold start |

Reject empty intersections of point constraints, bounds and exclusions over the reals. For a known synthetic objective, the generator can additionally check a binary, integer or ordinal domain and reject impossible training witnesses. Keep such checks outside the serving API. For a new user property, feasibility may remain unknown.

## Worked episode

This fixture is intentionally smaller than the training sampler. Preserve the listed order for tests. In the compact JSON each row contains the exact SMILES string to tokenize and its sparse values. The `target` is a private answer key. In a scoring branch, copy only the indicated `known` values into the prompt. In a design branch supply only goals and the specified prefix. Each branch starts from the same six rows.

```json
{
  "format":"MICA/3",
  "support":[
    ["CCO",      {"S1":1,"S2":0,"S3":0.23,"S4":1}],
    ["COC",      {"S1":0,"S3":0.23}],
    ["OCCO",     {"S1":1,"S2":0,"S4":2}],
    ["Oc1ccccc1",{"S2":1,"S3":0.62}],
    ["COc1ccccc1",{"S1":0,"S2":1,"S3":0.68}],
    ["COCCOC",   {"S1":0,"S4":2}]
  ],
  "target":["CCOCCOCCO",{"S1":1,"S2":0,"S3":0.69,"S4":3}],
  "branches":[
    {"name":"score","known":[],"ask":["S1","S2","S3","S4"]},
    {"name":"impute","known":["S1","S4"],"ask":["S2","S3"]},
    {"name":"exact","goals":[["S1","EQ",1],["S2","EQ",0],["S3","EQ",0.69],["S4","EQ",3]]},
    {"name":"interval","goals":[["S3","GE",0.65],["S3","LE",0.75],["S4","EQ",3],["S2","EQ",0],["S1","EQ",1]]},
    {"name":"extend","goals":[["S3","GT",0.65],["S4","EQ",3],["S1","EQ",1]],"prefix_smiles":"CCO"}
  ],
  "feedback":["COCCOCCOC",{"S1":0,"S2":0,"S4":3}]
}
```

For the test, S1 detects an oxygen with one hydrogen, S2 detects an aromatic atom, S3 equals `0.06 × number of carbon atoms + 0.11 × number of oxygen atoms + 0.15 × S2`, and S4 counts oxygens. Keep these definitions hidden. The same encoder and regression weights handle all four properties. None of these slot meanings persists across episodes.

### SMILES tokens

Use one lexical token for each element symbol such as `Cl` or `Br`, a complete bracket atom such as `[C@@H]` or `[nH]`, and a two-digit ring label such as `%12`. Split ordinary atoms, one-digit ring labels, parentheses, bonds and direction symbols individually. This is the pilot choice. It keeps both the source string and every generated token inspectable.

```text
CCO                 -> C C O
Oc1ccccc1           -> O c 1 c c c c c 1
O=C(O)c1c(F)cc(OC)cc1 -> O = C ( O ) c 1 c ( F ) c c ( O C ) c c 1
ClC[C@@H](O)Br      -> Cl C [C@@H] ( O ) Br
```

Recognize delimiters and score expressions through the structured serializer, outside the SMILES lexer. `[MOL]` and `[/MOL]` are two distinct reserved tokens. A bracket atom remains a SMILES token. The spaces between tokens in diagrams are for reading only. The tokenizer must cover the entire input exactly. Check `join(tokenize(s)) == s`. Never delete unrecognized characters.

Use the same vocabulary and tokenization for the support, scoring queries and outputs. Freeze a vocabulary of supported tokens using the training split, record its hash, report unsupported bracket forms separately, and never collapse distinct atoms into an unknown identifier. Use one canonical isomeric spelling per identity for the first run. Randomized valid spellings are a later augmentation. Keep split membership and property values attached to molecular identity across all spellings.

The SMILES output head can emit lexical tokens and `[/MOL]`. Exclude score tokens, separators and `[MOL]` during continuation. At the end, concatenate lexical tokens without spaces, parse the string, sanitize the molecule, verify the connected-component policy and compute its standardized identity. Count invalid, empty, unterminated and duplicate outcomes. The tokenizer only segments text. See the [Daylight SMILES notation reference](https://www.daylight.com/dayhtml/doc/theory/theory.smiles.html) for chemical syntax.

**Prefix completion.** A request may supply a leading sequence of whole SMILES tokens. The final string must begin with those tokens. A partial prefix can contain open rings or branches. Do not require the prefix by itself to parse as a completed molecule. If an experiment requires an arbitrary scaffold, specify the scaffold and verify substructure retention externally. A literal string prefix alone cannot guarantee that requirement.

### Five requests

Here is the complete shared history as it appears to the model. Each line break is only for readability. Each property expression occupies one position. The JSON lists the same values. No score labels are inferred from the order of the fields.

```text
[BOS]
[MOL]CCO[/MOL] [S1 EQ 1] [S2 EQ 0] [S3 EQ 0.23] [S4 EQ 1] [SEP]
[MOL]COC[/MOL] [S1 EQ 0] [S3 EQ 0.23] [SEP]
[MOL]OCCO[/MOL] [S1 EQ 1] [S2 EQ 0] [S4 EQ 2] [SEP]
[MOL]Oc1ccccc1[/MOL] [S2 EQ 1] [S3 EQ 0.62] [SEP]
[MOL]COc1ccccc1[/MOL] [S1 EQ 0] [S2 EQ 1] [S3 EQ 0.68] [SEP]
[MOL]COCCOC[/MOL] [S1 EQ 0] [S4 EQ 2] [SEP]
```

Append just one of these five prompts to the final separator. They are ordered as in the JSON. The last three lines end at the last supplied token.

```text
[MOL]CCOCCOCCO[/MOL] [S1] [S2] [S3] [S4]

[MOL]CCOCCOCCO[/MOL] [S1 EQ 1] [S4 EQ 3] [S2] [S3]

[S1 EQ 1] [S2 EQ 0] [S3 EQ 0.69] [S4 EQ 3] [MOL]

[S3 GE 0.65] [S3 LE 0.75] [S4 EQ 3] [S2 EQ 0] [S1 EQ 1] [MOL]

[S3 GT 0.65] [S4 EQ 3] [S1 EQ 1] [MOL]CCO
```

For the exact and interval prompts the teacher continuation is `C C O C C O C C O [/MOL]`. For the last prompt it is `C C O C C O [/MOL]`. During sampling, the decoder chooses the next token using the history, the goals and all preceding SMILES tokens. Any independently verified solution can succeed, even if it differs from the training witness.

**Expected support.** One start token, 35 SMILES tokens, 12 molecule delimiters, 16 observations and six separators give 70 positions. The separator indices are `10, 18, 28, 42, 58, 69`. Each aromatic example contains two ring digits. The four measured S3 values have mean 0.44 and population standard deviation 0.2110687092. The point 0.69 maps to 1.1844484.

| Branch | Local positions with loss | Total tokens including support and answer |
| --- | --- | --- |
| Score | Read queries 11–14 | 85 |
| Impute | Read queries 13–14 | 85 |
| Exact | Use next-token logits 4–13 | 85 |
| Interval | Use next-token logits 5–14 | 86 |
| Extend | Use next-token logits 6–12 | 84 |

Offsets in the middle column start at zero after support. Both endpoints are included. Add 70 for global positions. At scoring time, read each query at its own position. In teacher forcing, logits at `t` predict token `t+1`. For de novo design the hidden state at `[MOL]` predicts the first `C`. For extension the supplied `O` predicts the next `C`. In both cases the last `O` predicts `[/MOL]`.

## Model and loss

Use one transformer stack with a causal SMILES language-model head and one shared scalar regression head. Both directions consume the same token stream and share all transformer layers. A short debugging model could use six layers, width 256 and eight attention heads. Its initial 8,192-position context limit is only a smoke test. Design the cache, lengths, mask representation and indexing for the [million-token target](#million-token-context) from the outset.

For design with history `H`, goals `g` and literal prefix `p`, let `y` contain only the new SMILES tokens followed by `[/MOL]`. The supervised sequence loss is

```text
loss_design = -mean_t log P(y[t] given H, g, [MOL], p, y[:t])
```

For scoring, return all requested values in one pass. Each bare slot has its own contextual hidden state. The same weights map every such state to a scalar.

### Input encoding

```text
valued expression = E_slot[j] + E_op[op] + f_num(v, stats[j])
bare request      = E_slot[j]
omitted cell      = no token
```

Use one numeric encoder for the entire model. A reference implementation is a two-layer MLP with a SiLU activation taking two features of the same scalar, `asinh(v)` and `z = (v - mu_j) / scale_j`. The first preserves the raw magnitude and sign, while the second describes the value relative to visible examples. This lets two columns with the same standardized pattern still differ in absolute scale. Compare with a one-input linear projection as a simpler ablation.

For **every** slot compute the mean and population standard deviation from that slot's visible initial support. Use mean zero with no examples. Use scale one with fewer than two observations or a standard deviation below `1e-6`. Normalize goals and known values with the same transform. Freeze the transform across feedback rounds or rebuild the entire cache when it changes. Goals, requested answers, query-known values, future rows and private calibration data never enter these statistics.

Index only positions with actual values when applying `E_op` and `f_num`. For a bare slot skip both modules including biases. An observed zero retains its operator and value features. A score ID is episode-local. In the pilot choose IDs without replacement from 32 slots and permute them independently of the score family. A larger table changes the required ID capacity but adds no property-specific head.

### Shared regression head

Let `h_q` be the hidden state at a bare slot and `j` its slot ID. Run the same linear map for all such positions, including multiple positions in a single request.

```text
z_hat[q] = W_score @ h_q + b_score            # W_score has shape [1, d_model]
y_hat[q] = mu_j + scale_j * z_hat[q]          # served in original units
z_true[q] = (y[q] - mu_j) / scale_j           # label buffer only
loss_score = mean_q((z_hat[q] - z_true[q]) ** 2)
```

Gather hidden states of shape `[Q, d_model]`, apply one projection and squeeze the final dimension. Return `Q` scalars in the original `ask` order. At readout, use the local slot ID to look up statistics and associate the prediction with its requested property. A loss on normalized values balances numerical scales. Also log error in original units.

**Interpretation.** The MSE target is a conditional mean. For outcomes known to be 0 or 1 this mean equals the probability of 1. An unconstrained linear estimate may exceed those bounds and needs evaluation before it is treated as calibrated. A predicted count of 3.24 is a valid expectation. An ordinal prediction is the expected numerical code under the chosen spacing. Keep the raw output, with no automatic rounding, clipping, sigmoid or per-type dispatch.

**Limit.** If the only possible measurements are 2 and 4 with equal probability, the mean is 3 and the chance of measuring 3 is zero. A point estimate cannot certify a point target, a range, or joint satisfaction. Use the independent evaluator to check a generated molecule. A shared distributional head capable of representing discrete masses and continuous variation is a later ablation. The baseline has no uncertainty head or datatype-classification loss. See the [identical-history test](DATA_GENERATION.md#identical-histories-can-have-different-answers) for a case where identical prompts have different labels.

### Attention and labels

Use separate branch passes as a reference. When packing, give each request its own suffix. Separate the physical sequence offset, the logical position used by the transformer and the set of permitted attention edges. Isolate episodes and sibling requests at every layer. The following mask is the proposed long-context implementation.

| Position | May attend to | Target |
| --- | --- | --- |
| Support row | `[BOS]` and earlier tokens in the same row, including self | None |
| Scoring SMILES and known values | Every support token and causal request prefix | None |
| Bare slot | Entire support, scoring SMILES, all known cells and itself | Its own normalized scalar value |
| Goals, opening token and supplied SMILES prefix | Entire support and causal suffix including self | Only the last supplied position predicts the first free token |
| Generated SMILES token | Entire support and causal suffix including self | Next lexical token or `[/MOL]` |
| Closing token and padding in a generation branch | No future or sibling information | None |

Exclude attention between peer queries. To make query order irrelevant in the pilot, assign them the same logical position after the last known token, even if they occupy different physical indices. Implement these permissions with structured masks. For generation, `[MOL]` is the last supplied position when there is no forced prefix.

| Output | Reference head | Loss |
| --- | --- | --- |
| Numerical score | One shared linear projection to a scalar | MSE on each requested value under its support transform |
| SMILES | Vocabulary logits over lexical tokens and `[/MOL]` | Next-token cross-entropy including the stop delimiter |

Average over supervised positions within a request, then over requests within an episode, then over episodes. Start with equal weight per request and log both losses separately. The same numerical loss handles every measurement family. Only the private evaluator can break metrics down by family. Exclude support tokens, goals, forced-prefix targets and padding from all denominators. A supplied prefix token may predict a supervised next token. It never has to predict itself.

## Million-token context

**What one million means.** A single request can condition on one long, sparse table encoded as a flat sequence. Use exactly 1,000,000 positions as the experiment ceiling. Reserve room for the entire suffix, including the stop token. Count positions after lexical tokenization. A batch of unrelated short episodes does not qualify as a long context.

```text
row_tokens(i) = len(tokenize(smiles_i)) + observed_cells(i) + 3
history_tokens = 1 + sum_i row_tokens(i)
score_suffix = len(tokenize(query_smiles)) + 2 + known_count + query_count
design_suffix = goal_count + 1 + prefix_tokens + max_new_smiles_tokens + 1
history_tokens + reserved_suffix <= 1_000_000
```

The three row markers are `[MOL]`, `[/MOL]` and `[SEP]`. At 43 SMILES tokens and four observed scores, one row costs 50 positions. Reserving 256 suffix positions leaves room for 19,994 such rows plus `[BOS]`. This is an illustration. Measure the actual row-length distribution and report how many distinct molecules are in each episode.

### Attention proposal

The molecule string is short relative to the history. Exploit that asymmetry inside the model while retaining every SMILES and measurement token.

1. **Encode support rows independently.** Use block-diagonal causal attention inside each row. A measurement can attend to its entire molecule. Each final `[SEP]` can represent the complete row. Keep keys and values for all positions, including individual SMILES and score tokens.
2. **Read the full history from each request.** Goals, query molecules, query positions and generated tokens can attend directly to all support positions, plus their allowed suffix. This lets a query compare many rows across layers. No pooled representation or mandatory retrieval step replaces the input.
3. **Reuse support.** Encode the history once for multiple branches. During autoregressive decoding, append only the newly emitted token to that branch's cache. When a measurement arrives, encode the new record as a support row. Discard its generation cache because it contains goal-conditioned states. Keep history keys valid only while measurements, normalization and positional conventions stay unchanged.
4. **Represent position explicitly.** For unordered examples use row-local position indices reset at `[MOL]` and separate logical suffix positions starting at zero. Distinguish support from suffix through the mask. No million-entry learned absolute position table is required. This design deliberately omits chronology between rows. Compare a position-aware alternative for tasks where time matters.

Let `N` denote the history length, `r_i` individual row lengths and `q` suffix length. The permitted attention pairs scale as `O(sum_i r_i² + N × q + q²)` per branch, with the support work reusable. For multiple branches, count each suffix read separately. Full causal attention at one million positions would contain 500,000,500,000 token pairs per head per layer. A dense boolean mask of that size is also impractical. Implement grouped variable-length row attention and tiled full-history reads with one shared softmax normalization per query and head. Do not separately normalize support and suffix and add the outputs.

The proposed mask removes direct communication between support rows. That can hurt tasks requiring cross-example reasoning before the query. Compare against full causal attention on short episodes at matched compute, then test global mixing layers if needed. [Longformer](https://arxiv.org/abs/2004.05150) gives background on local and global attention. [Ring Attention](https://arxiv.org/abs/2310.01889) describes distributing blockwise attention. Neither paper validates this specific MICA design.

**Cache budget.** For `L` layers, `Hkv` key/value heads, head width `d` and `b` bytes per value, a single unreplicated inference cache uses about `2 × L × N × Hkv × d × b` bytes. At 24 layers, 4 key/value heads, width 64, one million tokens and two bytes per value, that is 24.576 GB (22.89 GiB). Weights, training activations, gradients, work buffers and batch replication are additional. Use 64-bit arithmetic for flattened pair counts and offsets in large kernels. Benchmark actual peak memory and decode latency.

### Verification at scale

- First compare a dense implementation of the **same mask** with the sparse implementation on short examples. Check logits and gradients. Full causal self-attention is a separate baseline and may produce different results.
- Train and evaluate across 8,192, 32,768, 131,072, 524,288 and 1,000,000 positions. Retain shorter requests during long-context training. Measure prefill time, peak memory, supervised tokens per second and decode time per SMILES token.
- At each size run the [long-context evidence tests](DATA_GENERATION.md#e3-long-context-evidence). Separate memory capacity from the distance at which changing an informative measurement changes the correct answer. Include scoring and verified generation.

### Proposed module boundaries

```text
smiles.tokenize(text)                         -> lexical_token_ids
smiles.detokenize(ids)                        -> text
chemistry.validate(text)                      -> identity or invalid_reason
support.prepare(rows)                        -> tokens, row_offsets, statistics
request.validate(request, slot_capacity)      -> validated_request or error
batch.pack(support, branches, targets)        -> inputs, mask_metadata, positions, labels, loss_indices
model.score(support, smiles, known, ask)      -> one scalar per asked slot in original units
model.generate(support, goals, prefix, rng)   -> smiles_tokens, log_probabilities
history.update(smiles, measured_cells)        -> new_support
```

Store arrays for token kind, lexical ID, slot ID, optional operator, numeric payload, value-present bit, row boundaries, branch ID and logical position. Branch IDs control masks only. Presence bits control indexing only. Keep the entire batch free of score-family IDs. Separate label buffers carry requested values and shifted SMILES targets. Never concatenate a million-by-million attention mask.

## Feedback and evaluation

For the interval request in the fixture, suppose the model proposes `COCCOCCOC`. The evaluator measures three properties. Append the following record.

```text
[MOL]COCCOCCOC[/MOL] [S1 EQ 0] [S2 EQ 0] [S4 EQ 3] [SEP]
```

This adds 15 positions, bringing the history to 85. The goal fails because S1 equals zero. The unknown S3 stays absent. A measured violation is enough to declare failure. A verified hit requires every requested condition to pass. Otherwise the outcome remains unresolved.

1. Sample from the support and current goals. Parse and validate the generated SMILES. Check the supplied prefix and any separately specified scaffold.
2. For a model rescore, discard the generation state. Build a fresh scoring request from support, completed SMILES and actual known values. Never expose the desired goals in that branch.
3. Ask the independent evaluator for the selected measurements. Record attempts, invalid samples, duplicates, requested measurements and evaluator calls separately.
4. Append measured cells, including failures. Do not write predictions to support. Keep the original scaling during the rollout. Rebuild the cache if any earlier row, assignment or transform changes.
5. Issue a new request with unchanged model weights. A budget of 32 proposals is a proposed pilot setting. Also cap actual measurements for comparisons between policies.

Training begins with supervised requests sampled from synthetic episodes. Histories containing sequential measurements can also be generated offline. Online reinforcement learning remains a later experiment.

### First implementation milestones

| Stage | Acceptance check |
| --- | --- |
| Serializer | Reproduce the five branches, the offsets and the partial feedback row. Exercise every invalid request above |
| SMILES codec | Round-trip exact strings, test halogens, ring labels, bracket atoms and stereochemistry, then verify molecular identity using a chemical parser |
| Information isolation | Changing hidden targets cannot change scoring inputs. Changing future SMILES tokens cannot change earlier logits. Sibling branches cannot affect each other |
| Shared score path | Changing a private family tag or numeric spelling leaves model inputs unchanged. Reordering requests permutes the corresponding outputs. Verify inverse scaling and gradients to the same score weights |
| Small model | Overfit a fixed batch with both output heads. Check finite gradients for both losses |
| Shared support | Compare separate and cached branch logits with dropout off. Use a documented numerical tolerance for the chosen precision |
| Context length | Verify row packing at exactly one million positions, then independently measure memory, latency and use of remote evidence |
| Transfer | Evaluate genuine, shuffled and empty supports at equal budgets. Test whole held-out function families, scaffold groups and experimental tasks separately |

For scoring report MSE and mean absolute error per task in original units. Group results by hidden family offline. For known binary evaluation tasks also report the fraction of estimates outside [0, 1] and Brier score after a documented evaluation-only projection to [0, 1]. For design report verified joint hits within budget, hit fraction per valid proposal, validity, uniqueness, exact prefix retention and any separately verified scaffold retention. Compare feedback with frozen support at the same proposal and measurement budgets. Bootstrap uncertainty across independent tasks. Prespecify how experimental hits will be verified. Retrospective data can verify only molecules with sufficient measured labels.

## Runnable fixture check

The script reads the JSON above. Its lexer demonstrates a supported SMILES subset. The toy property formulas only apply to the example series. The final check builds exactly one million integer token IDs using synthetic length fixtures. The repeated rows are for a packing test only. The script does not perform neural inference, chemical sanitization or model training.

```python
from pathlib import Path
import json
import math
import operator
import statistics
import re
from array import array

doc = Path("MICA.md").read_text(encoding="utf-8")
data = json.loads(doc.split("```json\n", 1)[1].split("\n```", 1)[0])
assert data["format"] == "MICA/3"
assert set(data) == {"format", "support", "target", "branches", "feedback"}
# Feed this lexer only SMILES payloads. Control tokens are added separately.
lexeme = re.compile(r"Cl|Br|\[[^\[\]\s]+\]|%[0-9]{2}|[BCNOPSFIbcnops0-9()=#$:/\\.*+\-]")
reserved = {"[BOS]", "[SEP]", "[MOL]", "[/MOL]"}

def tokenize(s):
    parts = lexeme.findall(s)
    if not s or "".join(parts) != s or reserved.intersection(parts):
        raise ValueError(f"unrecognized SMILES input {s!r}")
    return parts

def molecule(s):
    return ["[MOL]"] + tokenize(s) + ["[/MOL]"]

assert tokenize("Oc1ccccc1") == list("Oc1ccccc1")
assert tokenize("ClC[C@@H](O)Br") == ["Cl","C","[C@@H]","(","O",")","Br"]
assert tokenize("C%12CCCCC%12") == ["C","%12","C","C","C","C","C","%12"]
for invalid in ("CC?O", "[MOL]", "", "CC O"):
    try:
        tokenize(invalid)
    except ValueError:
        continue
    raise AssertionError(invalid)

def truth(s):
    aromatic = int("c" in s)
    carbon, oxygen = s.upper().count("C"), s.count("O")
    return {"S1": int(s.startswith("O") or s.endswith("O")),
            "S2": aromatic, "S3": (6*carbon + 11*oxygen + 15*aromatic)/100,
            "S4": oxygen}

def expr(k, op, value):
    if op not in {"EQ","NE","GT","GE","LT","LE"} or not math.isfinite(value):
        raise ValueError("invalid numeric expression")
    x = float(value)
    rendered = str(int(x)) if x.is_integer() else repr(x)
    return f"[{k} {op} {rendered}]"

def request_tokens(ask, known=()):
    if not ask or len(ask) != len(set(ask)) or set(ask).intersection(known):
        raise ValueError("invalid request")
    return [f"[{k}]" for k in ask]

def fit(rows, slot):
    xs = [float(c[slot]) for _, c in rows if slot in c]
    mu = statistics.mean(xs) if xs else 0.0
    sd = statistics.pstdev(xs) if len(xs) >= 2 else 0.0
    return mu, sd if sd >= 1e-6 else 1.0

def numeric_features(v, stats):
    mu, scale = stats
    return math.asinh(v), (v - mu) / scale

def unscale(z, stats):
    mu, scale = stats
    return mu + z * scale

assert expr("S1", "EQ", 3) == expr("S1", "EQ", 3.00)
assert request_tokens(["S1"]) == ["[S1]"]
assert request_tokens(["S1"])[0] != expr("S1", "EQ", 0)
assert fit([], "S1") == (0.0, 1.0)
assert fit([("CCO", {"S1": 3})], "S1") == (3.0, 1.0)
assert fit([("CCO", {"S1": 0}), ("COC", {"S1": 0})], "S1") == (0.0, 1.0)
for ask, known in [([], []), (["S1","S1"], []), (["S1"], ["S1"])]:
    try:
        request_tokens(ask, known)
    except ValueError:
        continue
    raise AssertionError("invalid request accepted")

def row(s, cells):
    return molecule(s) + [expr(k, "EQ", v) for k, v in cells.items()] + ["[SEP]"]

support = ["[BOS]"]
for s, cells in data["support"]:
    assert all(truth(s)[k] == val for k, val in cells.items())
    support.extend(row(s, cells))
assert sum(len(c) for _, c in data["support"]) == 16
assert sum(len(tokenize(s)) for s, _ in data["support"]) == 35
assert len(support) == 70
assert [i for i, t in enumerate(support) if t == "[SEP]"] == [10,18,28,42,58,69]
v = [c["S3"] for _, c in data["support"] if "S3" in c]
assert math.isclose(statistics.mean(v), 0.44)
assert math.isclose(statistics.pstdev(v), 0.2110687092)
target, y = data["target"]
assert truth(target) == y
asked = data["branches"][0]["ask"]
stats = {k: fit(data["support"], k) for k in asked}
assert math.isclose(stats["S1"][0], 0.4)
assert math.isclose(stats["S4"][0], 5/3)
assert math.isclose(numeric_features(0.69, stats["S3"])[1], 1.1844484, rel_tol=1e-6)
# Use the same scalar readout for every hidden state. Test arithmetic, no training.
def readout(h):
    return 0.5 * h[0] - 0.25 * h[1]

z_true = [numeric_features(y[k], stats[k])[1] for k in asked]
z_hat = [readout((2*z, 0.0)) for z in z_true]
assert statistics.mean((p-t)**2 for p, t in zip(z_hat, z_true)) == 0
assert all(math.isclose(unscale(p, stats[k]), y[k], abs_tol=1e-12)
           for k, p in zip(asked, z_hat))
assert math.isclose(unscale(numeric_features(3.24, stats["S4"])[1], stats["S4"]), 3.24)
ops = dict(EQ=operator.eq, NE=operator.ne, GE=operator.ge, GT=operator.gt,
           LE=operator.le, LT=operator.lt)
expected = {"score": (11,14,85), "impute": (13,14,85), "exact": (4,13,85),
            "interval": (5,14,86), "extend": (6,12,84)}
assert [b["name"] for b in data["branches"]] == list(expected)
for b in data["branches"]:
    if "ask" in b:
        assert set(b["known"]).isdisjoint(b["ask"])
        prefix = molecule(target) + [expr(k, "EQ", y[k]) for k in b["known"]]
        tokens = prefix + request_tokens(b["ask"], b["known"])
        indices = list(range(len(prefix), len(tokens)))
    else:
        assert all(ops[op](y[k], v) for k, op, v in b["goals"])
        tokens = [expr(*g) for g in b["goals"]] + molecule(target)
        forced = tokenize(b["prefix_smiles"]) if "prefix_smiles" in b else []
        assert tokenize(target)[:len(forced)] == forced
        first = tokens.index("[MOL]") + len(forced)
        assert tokens[first+1:] == tokenize(target)[len(forced):] + ["[/MOL]"]
        indices = list(range(first, len(tokens)-1))
        assert tokens[indices[-1]+1] == "[/MOL]"
        if b["name"] == "extend":
            assert tokens[first+1:] == list("CCOCCO") + ["[/MOL]"]
    result = indices[0], indices[-1], len(tokens) + len(support)
    assert result == expected[b["name"]], result
    print(b["name"], *result)

feedback = support + row(*data["feedback"])
measured = data["feedback"][1]
assert all(truth(data["feedback"][0])[k] == val for k, val in measured.items())
assert len(feedback) == 85 and "S3" not in measured
assert any(k in measured and not ops[op](measured[k], v)
           for k, op, v in data["branches"][3]["goals"])
# A buffer boundary check only. Repeated dummy molecules are never training data.
limit = 1_000_000
vocab = {}
def ids(tokens):
    # Count one position per expression. Values live in a separate numeric buffer.
    keys = (t.split(" ", 1)[0] + "]" if " " in t else t for t in tokens)
    return array("I", (vocab.setdefault(key, len(vocab)) for key in keys))

assert ids(["[S4 EQ 3]"]) == ids(["[S4 EQ 0.3]"]) == ids(["[S4]"])

def dummy_row(n):
    s = "C" * n
    return ids(row(s, truth(s)))

suffix = ids(molecule(target) + request_tokens(asked))
normal = dummy_row(43)
assert len(normal) == 50 and len(suffix) == 15
full, rest = divmod(limit - 1 - len(suffix), len(normal))
assert (full, rest) == (19999, 34)
packed = ids(["[BOS]"]) + normal * full + dummy_row(rest - 7)
assert len(packed) + len(suffix) == limit
assert len(packed) + len(normal) + len(suffix) > limit
assert packed[-1] == vocab["[SEP]"]
packed.extend(suffix)
assert len(packed) == limit and packed[-1] == vocab["[S4]"]
print("PASS MICA/3 | support=70 | branches=5 | feedback=85 | window=1000000")
```
