# MICA data generation and experiments

**Proposed prior 0.3 · Interface MICA/3 · 17 December 2026**  
Companion document · [MICA.md](MICA.md)

**Research question.** Can we choose examples that teach a model to infer a new molecular objective, then use that objective both to predict properties and to generate SMILES? The first experiment measures how much the observations can tell us before any model is trained.

**Training format.** Each episode is one flat stream of SMILES and sparse numerical expressions. Every measured value uses the same encoder. Append a bare slot such as `[S1]` to ask for a scalar. The model sees no datatype label, reporting precision, task name or generating function. Use graphs privately for the chemistry calculations. The [model guide](MICA.md#input-encoding) defines the shared encoder and scalar readout. The longest target is 1,000,000 positions under a single set of hidden properties.

```text
[BOS] [MOL]CCO[/MOL] [S1 EQ 1] [S4 EQ 1] [SEP]
[MOL]COC[/MOL] [S1 EQ 0] [S3 EQ 0.23] [SEP]
[MOL]OCCO[/MOL] [S1 EQ 1] [S4 EQ 2] [SEP]
```

From this shared history, form two independent training examples. For scoring, append `[MOL]CCOCCOCCO[/MOL] [S1] [S4]`. The raw targets are 1 and 3. Transform both with the visible support statistics and apply the same scalar MSE loss. For design, append `[S1 EQ 1] [S4 EQ 3] [MOL]` and supervise `C C O C C O C C O [/MOL]`. These use the [worked episode](MICA.md#worked-episode) rules. Do not feed one branch's answer to the other.

Run the exact experiment from the directory containing this file with Python 3.10 or later. The command executes the single Python block at the end and reads the configuration embedded here. It needs no external data, chemistry package or GPU.

```sh
awk '/^```python$/{emit=1; next} /^```$/{emit=0} emit' DATA_GENERATION.md | python3 -
```

On systems without `awk`, save the [Python block](#runnable-e0-experiment) as `e0.py` beside this file and run `python3 e0.py`.

Expected last line · `PASS E0 | worlds=4 | views=7 | orders=6`

**Navigation** · [Generator contract](#generator-contract) · [Pilot configuration](#pilot-configuration) · [Scoring functions](#sample-scoring-functions) · [Selector](#a-concrete-selector) · [Prefilter](#prefilter-and-difficulty-estimates) · [Requests](#generate-requests-and-feedback) · [Million-token episodes](#e3-long-context-evidence)

## Development plan

| Stage | Question | Deliverable |
| --- | --- | --- |
| [E0](#e0-exact-information-in-a-chain) | Can the proposed difficulty measure detect an informative observation? | Exact answers on a controlled example. Runnable below |
| [E1](#e1-compare-context-selection-policies) | Do function-first examples change how much is learnable at each budget? | Paired episode manifests, prefix learning curves, joint goal frequencies and rejection statistics |
| [E2](#e2-test-transfer) | Does the choice of examples improve a small MICA model? | Compute-matched comparison on unseen functions and scaffolds, followed by separate experimental tasks |
| [E3](#e3-long-context-evidence) | Does evidence still change the answer at a distance approaching 1,000,000 tokens? | Token-budgeted episodes with paired evidence, location controls and measured inference costs |

**Prior 0.4.** The generator knows how each measurement was produced. Its public projection contains only SMILES, anonymous slot IDs, operators and values. Sample binary, count, ordinal, rounded and continuous measurements. Keep the function-first approach and compare with independent molecule-first selection using the same evaluator and reservoir. All mixture weights are pilot choices. A point, threshold or interval can be requested for any numerical property.

Only the supervision is synthetic in the corpus-based experiments. Use existing unlabeled structures. E0 uses a small enumerated molecular series. No experimental labels enter pretraining, calibration, filter selection or hyperparameter tuning.

## E0 exact information in a chain

### Four possible scoring rules

Use a fixed scaffold with two distinguishable sites. One example is benzoic acid with substitutions at positions 2 and 4 relative to the carboxyl group. The runnable test uses site codes so the result is independent of how the SMILES string is tokenized.

| Site | Code 0 | Code +1 | Code −1 |
| --- | --- | --- | --- |
| R1 | H | F | Cl |
| R2 | H | Me | OMe |

Let `x` and `y` be the codes. Draw signs `a` and `b` independently and uniformly from −1 and +1 once per episode. The hidden scoring rule is

```text
S(x, y) = 0.50 + 0.15 × (a × x + b × y)
```

The goal is `S >= 0.75`. Exactly one of the nine possible site combinations meets this goal in each world. The winning combination is `(a, b)` with score 0.80. These are invented scores and carry no empirical chemistry claim.

For `a = +1` and `b = −1`, the fixed observation sequence gives the following result.

| New observation | S | Compatible worlds | Best possible one-proposal hit probability |
| --- | ---: | ---: | ---: |
| No observations | — | 4 | 1/4 |
| H, H | 0.50 | 4 | 1/4 |
| F, H | 0.65 | 2 | 1/2 |
| H, Me | 0.35 | 1 | 1 |

The best design is F, OMe. For the suggested scaffold an example SMILES is `O=C(O)c1c(F)cc(OC)cc1`. The SMILES strings for the three observed compounds are `O=C(O)c1ccccc1`, `O=C(O)c1c(F)cccc1` and `O=C(O)c1ccc(C)cc1`.

### Change the measurement while holding chemistry fixed

Expose one view per episode. In the count view, count sites whose nonzero substitution matches the hidden preferred choice. For ordinal measurements, assign codes 0, 1 and 2 at cuts of 0.45 and 0.60, including the cut in the upper category. For rounded measurements use the nearest tenth with ties rounded up in this positive-valued example. In the three binary views, expose only the indicator. Present every result through the same `[S1 EQ value]` expression.

| Visible measurement | Values for the example | Worlds left after each row |
| --- | --- | --- |
| Exact S | 0.50, 0.65, 0.35 | 4, 2, 1 |
| Preferred-site count | 0, 1, 0 | 4, 2, 1 |
| Ordinal code | 1, 2, 0 | 4, 2, 1 |
| Rounded to 0.1 | 0.5, 0.7, 0.4 | 4, 2, 1 |
| S above 0.50 | 0, 1, 0 | 4, 2, 1 |
| S above 0.75 | 0, 0, 0 | 4, 4, 4 |
| S in [0.60, 0.70] | 0, 1, 0 | 4, 2, 1 |

The diagnostic always asks how well an observer who knows this family could identify the underlying winning design. A binary-only input does not advertise an unobserved continuous slot to MICA. For an actual model request, use a goal defined on available slots, such as a preferred-site count equal to 2 or the high-threshold flag equal to 1. A membership flag for [0.60, 0.70] expresses a different design objective.

This is an exact **information check** under equal prior probabilities, noiseless observations and a known family. With one winner per world and distinct winners, the optimal one-proposal probability for that observer is the reciprocal of the number of compatible worlds. These are conditional results for an observer who knows the measurement rule. MICA must also infer that rule from examples.

### Identical histories can have different answers

For the example above, both the preferred-site count and the above-0.50 indicator report `0, 1, 0` on exactly the same SMILES. Ask `[S1]` for F, OMe. The count equals 2 and the indicator equals 1. Nothing in that prompt distinguishes them.

Under a controlled equal mixture of just those two rules the optimal squared-error prediction is 1.5. This is a legitimate conditional mean. Forcing it to be an integer would hide the ambiguity. Add F, Me to the observed set. It reports 1 for the count and 0 for the indicator, so this new observation separates the two rules. The executable check verifies the identical prompts and the distinguishing measurement.

Use this pair as a leakage test. With dropout disabled the predictions for the identical inputs must agree, even when the private labels differ. An apparently perfect result on both would indicate that hidden information is reaching the model.

### What the control catches

- Change the order of reveals. After two informative measurements, the optimum is identified. If a redundant measurement comes first, three rows are required.
- Mask the final informative score. Two worlds remain compatible. An unobserved value contributes no evidence.
- Reveal Cl at R1 after F at R1. This measurement is redundant under these rules, even though the graph is new.
- Expose only the high-threshold indicator. Every single-site example fails, leaving all four worlds possible. The filter should preserve this case as ambiguous.

For `k` independent sign choices and `r` distinct choices resolved by separate measurements, `2^(k-r)` worlds remain. This shortcut depends on the construction. With noise, interactions or multiple winning designs, compute posterior mass and decision quality separately.

## Generator contract

One sampled episode yields a private evaluator, a model-facing sparse support and independent requests with separate supervision. Keep a full score matrix only for graphs needed in this episode. The model must never see the generating function, measurement family, precision, alternative worlds, scaffolding metadata, probe predictions or hidden cells. A support row stores SMILES and a sparse mapping from slot IDs to finite numbers. Omit a missing cell. Include an observed zero explicitly.

| Component | Inputs | Returns |
| --- | --- | --- |
| `prepare_graphs` | Source manifest and a versioned chemistry policy | Private molecular IDs, scaffold and series groups, SMILES strings, lexical token lengths and cached features |
| `sample_program` | Training calibration panel, function family, private measurement rules, seed | Serializable evaluator and a small set of plausible variants |
| `evaluate` | Program, graph, replicate | Clean values and reproducible noisy observations, including for newly proposed graphs |
| `choose_support` | Reservoir, selection policy, budget | Ordered graph IDs that define a sequence of nested sets |
| `observe` | IDs, observation policy and measurement budget | Sparse rows with source and measurement IDs retained privately |
| `make_request` | Support plus distinct candidate graphs | A MICA/3 prompt, separate answer and verification conditions |
| `pack` | Visible rows, tokenizer, token budget and reserved suffix | Complete SMILES records, row offsets, operator and numeric payloads, bare-slot positions and branch-local loss indices |
| `audit` | Visible rows, hidden probe panel and requests | Quality flags, learning curves and design feasibility statistics |

Sample slot IDs independently of all hidden families. Randomize property order without grouping related types. Parse all scalars as floats, including integer and boolean-derived outcomes. Never embed raw decimal spellings or simulator metadata. If a rounded outcome is reported as 3.00, the model receives the same number as 3. Optional reporting resolution is for audit or evaluation only.

A chain represents successive sets of available measurements. Materialize a separate request for every chosen prefix. Shuffle complete rows within that prefix when training a set-based task. Never allow a shorter prefix to see a later measurement. When testing an explicitly sequential policy, preserve its real acquisition order and log the policy.

## Pilot configuration

The following JSON is private sampler configuration. Do not serialize it into prompts. The script reads E0 as a deterministic test case. The other fields are proposed settings for E1 through E3. E3 lengths are measured in actual serialized token positions. Integer ranges include both endpoints. Sample entries of coefficient lists uniformly, keeping duplicate entries as explicit weights. All probabilities describe proposals before filtering.

```json
{
  "interface": "MICA/3",
  "prior": "0.4",
  "seed": 17,
  "e0": {
    "base": 50, "effect": 15, "target": 75, "middle": 50,
    "interval": [60, 70], "example": [1, -1],
    "ordinal_cuts": [45, 60], "round_step": 10,
    "probes": [[0, 0], [1, 0], [0, 1]]
  },
  "e1": {
    "families": ["compositional", "nonlinear"],
    "panels": ["binary", "count", "ordinal", "rounded", "continuous", "mixed"],
    "pairs_per_cell": 64,
    "policies": ["function_first", "molecule_first"],
    "variants": 8, "reservoir": 256, "probe_graphs": 64,
    "prefixes": [4, 8, 16, 32, 64, 128, 256],
    "reference_graphs": 2048
  },
  "e3": {
    "tokenizer": "smiles-lexical-v1", "max_positions": 1000000,
    "position_budgets": [8192, 32768, 131072, 524288, 1000000],
    "suffix_reserve": 256, "evidence_fractions": [0.01, 0.50, 0.99],
    "targets_per_history": [1, 8, 32]
  },
  "graphs": {
    "heavy_atoms": [4, 64], "calibration": 256, "candidates": 32,
    "structure_prob": {"diverse":0.30,"scaffold":0.25,"neighborhood":0.20,"series":0.15,"pairs":0.10}
  },
  "episode": {
    "slots": [1, 8], "capacity": 32, "requests": 8,
    "measurement_prob": {"continuous":0.20,"count":0.20,"binary":0.20,"ordinal":0.20,"rounded":0.20},
    "raw_context_size_prob": {"8":0.10,"16":0.20,"32":0.30,"64":0.25,"128":0.15}
  },
  "functions": {
    "shared_factors": 3, "variable_root_predicates": 32, "count_max": 64,
    "terms": [1, 4], "rho": [0, 0.5, 0.9], "interaction": [0, 0, 0.5],
    "noise_sd": [0, 0.03, 0.10],
    "ordinal_level_choices": [3, 5, 7], "round_step_choices": [0.01, 0.1, 0.5, 1.0],
    "continuous_transform_prob": {"identity":0.50,"tanh":0.25,"square":0.25},
    "binary_rule_prob": {"presence":0.40,"count_cut":0.25,"latent_cut":0.35},
    "cut_quantile": [0.15, 0.85], "min_minority": 8, "min_clean_sd": 0.000001
  },
  "mask": {
    "policy_prob": {"cells":0.40,"columns":0.25,"blocks":0.20,"follow_up":0.15},
    "cell_keep": [0.40, 0.95], "column_keep": [0.15, 1.0], "block_hide": 0.35,
    "follow_up_keep": [0.85, 0.15], "min_per_slot": 2, "attempts": 8
  },
  "request": {
    "kind_prob": {"score":0.30,"impute":0.20,"design":0.30,"extend":0.20},
    "unconditional_design": 0.05, "prefer_above_support": 0.20,
    "strict_bound": 0.50, "prefix_fraction": [0.30, 0.80],
    "goal_prob": {"point":0.35,"lower":0.20,"upper":0.20,"interval":0.20,"ne":0.05}
  }
}
```

For E1, use equal-sized study cells. For a mixed panel use five to eight slots, include each of the five measurement families once, then draw additional families from `measurement_prob`. The raw context sizes and measurement probabilities describe the initial unconstrained E2 sampler. Count distinct requested slots separately from the number of goal expressions. The private count maximum comes from the molecular size limit. It does not set the dimension of the score head.

## Build the molecular pool

1. **Freeze structure handling.** Record the corpus version, license, checksum, sanitization, charge, tautomer and stereo policies, SMILES tokenizer, vocabulary hash and chemistry toolkit version. Begin with connected graphs containing 4–64 heavy atoms. Log each exclusion. Deduplicate using standardized graph identity before producing alternative SMILES strings. Check stereochemical equivalence when augmenting. Tokenize after choosing the spelling. Retain the same spelling for paired controls whenever the representation is meant to stay fixed.
2. **Split before fitting.** Group by scaffold and assign whole groups to train, validation and test. Give scaffoldless compounds a declared grouping rule, such as a separate partition by connectivity clusters. Check for cross-split identities. Reserve disjoint function templates for evaluating family transfer. Keep the final experimental benchmark sealed.
3. **Separate graph roles.** Fit the hidden rule on a fixed training-only calibration panel of 256 graphs. Within each episode keep calibration, support reservoir, candidate answers, probe holdout and design reference panel disjoint by identity. The reference panel may be shared across episodes of a split. Reuse the same partitions in both selection arms.
4. **Control molecular settings.** Draw a diverse pool, a single scaffold series, neighbors of an anchor, several related series, or matched molecular pairs. For example, use a fixed binary circular fingerprint and Tanimoto similarity for neighborhood sampling. Define matched pairs by a common core with a single changed substituent. Record the grouping algorithm and parameters.
5. **Track shortages.** When a group is small, compare both arms at the same available budgets and record omitted prefixes. Never pad with repeated identities. Report coverage by setting, particularly for rare scaffolds.

A reservoir is a pool of candidate examples. Its creation can happen before choosing a rule for storage efficiency. The critical distinction between policies is whether the rule influences which examples enter the context. The same 256 molecules can support both selections.

## Sample scoring functions

### Chemical features and shared factors

Cache per-graph element counts, topology and sparse counts of rooted local environments. An implementable root key includes atom type, formal charge, aromaticity, degree, hydrogen count and a sorted description of bonded neighbors at a sampled radius. Count distinct matching roots to avoid inflating values through multiple equivalent subgraph matches. Keep the extraction function available for newly generated graphs.

Choose 32 predicates that vary on the calibration panel. Standardize real features using calibration statistics, removing constants. Draw three shared factors. Each factor is a projection of one to four sampled features with independent standard normal weights, standardized again on the calibration panel. When possible, make one shared factor a standardized version of an actual count slot.

**Compositional program.** For a latent numerical property draw a private standardized projection `v`. Pick two distinct shared factors `z_a` and `z_b`, a random sign `s`, a mixing coefficient `rho` and interaction term `h`. Store them once for the episode.

```text
u(graph) = s * rho * z_a(graph)
         + sqrt(1 - rho^2) * v(graph)
         + h * z_a(graph) * z_b(graph)
```

**Nonlinear program.** As a separate study cell, take a fixed subset of standardized input features, pass it through a randomly initialized 16-unit tanh layer, and project to scalar outputs. Draw each weight from a zero-mean normal with variance equal to the reciprocal of fan-in, with zero biases. Share some hidden units across slots. Standardize scalar outputs on the calibration panel. Keep weights fixed. For nonlinear counts, evaluate a small network on per-atom environment features and count roots passing a fixed calibration cutoff. A random graph network can be added later as a held-out family.

### Private measurement families

Sample the underlying relationship and the way it is measured separately where possible. One latent function can be observed through different measurement rules in paired episodes. Fit cutoffs and other parameters on the calibration panel. Freeze them for the episode.

| Hidden family | How to produce the numerical observation | What to check privately |
| --- | --- | --- |
| Count | Count distinct roots satisfying a predicate | An integer from 0 to the number of heavy atoms |
| Binary | Presence, a cut on a count, or a latent cutoff. Draw a cutoff at a calibration quantile in [0.15, 0.85] and randomize polarity | Keep both classes represented. An interval-pass indicator is another binary control |
| Ordinal | Pick K levels, use the K−1 equally spaced interior quantiles of a latent score, and report the number of thresholds met | Codes run from 0 to K−1. Reject tied cutoffs. The regression objective assumes this numerical spacing |
| Rounded | Choose a reporting step, quantize a latent score to the nearest multiple, and record the step privately | Use one fixed tie rule. The pilot rounds half away from zero. Test positive and negative values |
| Continuous | Transform a latent score by identity, tanh or square, then standardize | Preserve the full recorded scalar and its units |

For numeric latent rules, add any configured measurement noise before thresholding, ordinal encoding or rounding. The clean outcome uses the same measurement rule without noise. Keep direct structural counts and predicate presence deterministic in the pilot. Provide targets in the reported units for each rule. A measured interval flag gets a 0 or 1. A design interval on a measured numeric property uses two bounds on that same slot.

Allow independent, correlated and competing scores by varying which factors are shared and how their signs interact. Measure the resulting correlations empirically. Nonlinearities and thresholds can change them substantially.

**Two different normalizations.** Calibration parameters belong to the private scoring function and stay fixed for new graphs. MICA separately computes per-slot statistics from visible initial support, using exactly the same algorithm for all measurement families. Apply [the shared numerical transform](MICA.md#input-encoding) to known values, goals and training labels. Neither a hidden value nor its presentation format can affect input statistics.

### Reproducible evaluation

Use separate random streams for splits, programs, masks, support order, requests, noise and SMILES enumeration. Derive stable keys with a documented hash of the global seed, pair ID and component name. For measurement noise also include canonical graph ID, private property ID and replicate ID. Slot permutation, order of evaluation, worker scheduling and alternative SMILES for the same identity must leave a measurement unchanged. Store the sampled program as well as the seed to support replay across software versions.

For scoring, use an independently measured target replicate with the same reporting rule as support. Compute the shared MSE in normalized units. For the first synthetic design pilot choose clean verification and derive design goals from clean witness values. Generate noisy support measurements independently. Log both conventions because they affect attainable accuracy.

## E1 compare context selection policies

The proposed run has 2 function families × 6 measurement panels × 64 matched draws, giving 768 pairs and 1,536 ordered contexts before exclusions. The prefixes in these contexts are correlated. Treat the pair as the independent unit. Start with one pair per study cell to debug.

### Construct one matched pair

1. Draw the molecular setting, pool, measurement panel, function template and calibration panel. Keep a separate set of 64 query graphs, 32 candidate answers and up to 2,048 reference graphs. Decide the reference distribution before selecting any witnesses.
2. Form eight related versions of the same template. Vary a motif, sign, interaction or cutoff while preserving the private measurement rules and comparable scales. Require the versions to differ on some calibration graphs. Draw one of the versions uniformly as the true evaluator. Keep its identity hidden.
3. **Molecule-first arm.** Commit to a random permutation of reservoir IDs using an independent seed. No scoring outputs determine this order.
4. **Function-first arm.** Use disagreement among the eight versions to select an informative order. The selector sees the family and its possible outputs. It never uses the identity of the true version, its measured outcomes, the query answers or future feedback.
5. Assign the same graph-keyed measurement policy, true evaluator, slot mapping, query panel and evaluation goals to both arms. Reveal observations at nested prefix sizes 4, 8, 16, 32, 64, 128 and 256. Evaluate the identical requests after each reveal. Compare both by row count and by actual number of measured cells.
6. In the first pass expose every cell to isolate selection effects. Repeat using the sparse policies below. Report empty or unobserved slots at a prefix. Preserve the ambiguous cases.

### A concrete selector

For a reservoir of 256 graphs and eight candidate worlds, there are 28 unordered world pairs. For each graph and slot compute a 28-bit mask marking pairs whose expected observations differ. Compare reported outcomes for count, binary, ordinal and rounded controls. For continuous slots use a fixed resolution, initially the larger of twice the noise standard deviation and 0.1 calibration standard deviations, in common output units. Use the same rule across the pair. Keep these private selector settings outside the model input.

```text
uncovered[j] = all world pairs that differ somewhere in slot j
while unselected graphs remain:
    gain(g) = sum over requested slots j of
              popcount(disagreement[g,j] AND uncovered[j]) / max(1, initial_pairs[j])
    choose a graph with maximal gain, breaking ties with a seeded draw
    remove that graph's distinguished pairs from each uncovered[j]
    if every remaining gain is zero, shuffle and append the remaining graphs
```

For the initial order use all active slots with equal weight. In the sparse pass keep the planned order independent of the realized mask, then measure information from the observed cells only. The method is a privileged training-data generator. A deployed model cannot inspect alternative hidden worlds.

To build deliberately difficult chains, reverse the priority for an initial block and then reveal discriminating rows. Include ordinary random sequences and sequences with repeated, redundant evidence. A long prefix before a useful observation tests scarcity of evidence. A complex rule after enough evidence is available tests inference. Log those dimensions separately.

**Sanity check.** At the full reservoir both policies have the same set of rows. A deterministic order-independent probe should give the same answer when it receives identical visible cells. Report earlier gains at fixed budgets. Include a structure-only selector as a control for information accidentally revealed by which molecules are selected.

### Missingness

| Policy | Proposed mechanism |
| --- | --- |
| Random cells | Sample one retention probability in [0.40, 0.95], then draw independent cell masks |
| Unequal columns | Draw per-slot retention probabilities in [0.15, 1.0] |
| Series blocks | Hide a series and slot combination with probability 0.35. Fall back to the cell policy when the grouping is empty |
| Follow-up | Always measure a gate. For each later slot retain with probability 0.85 on pass or 0.15 on failure. Use a fixed calibration cutoff and record it privately. Use a different policy for single-slot episodes |

Omit empty rows and keep real zeros. Record attempted rows, nonempty rows, measurements per slot and co-measurement counts. In the ordinary E2 sampler require at least two observations per selected slot in the initial support. Retry masks up to eight times, then log a rejection. In E1 keep the original nested masks across prefixes. Redrawing until every early prefix is informative would bias the comparison.

## Prefilter and difficulty estimates

Use separate measurements for statistical quality, identifiable information, predictive performance and design rarity. A single scalar cannot distinguish an impossible inference from an easy prediction with a rare target.

| Pass | Measurement | Decision |
| --- | --- | --- |
| Integrity | Molecular identity, lossless SMILES tokenization, disjoint IDs, valid goals, reproducibility, finite outputs | Reject violations and log reasons |
| Calibration | Clean standard deviation below `1e-6`, fewer than two distinct count, ordinal or rounded values, or fewer than eight minority cases among 256 binary observations | Resample the affected function in the ordinary pilot. Keep named hard controls separately |
| Redundancy | Exact duplicate clean output columns on the calibration panel | Redraw accidental duplicates. Keep intentional linked outputs and flag them |
| Evidence | Compatible worlds or disagreement remaining on held-out requests after masking | Record a curve. Use exact counts only for a defined finite family |
| Predictability | Improvement over a constant predictor at each context size | Stratify. Keep examples on which a cheap model fails |
| Design | Joint hit rate, diversity of feasible graphs, and how much each constraint narrows the feasible set | Stratify independently of prediction difficulty |

**Prediction curve.** Evaluate a fingerprint nearest-neighbor and a ridge predictor on the same held-out queries. Fit using only the visible rows for the slot. Use the support mean as the baseline. For a cold slot record a separate missing estimate. Compute squared error for all targets. For nonzero baseline loss report `G(n) = 1 - loss_probe(n) / loss_baseline(n)`. Preserve negative results and mark a zero denominator as undefined. Report per-task curves and paired differences with uncertainty across pairs. Break down mean absolute error by hidden family offline. For binary diagnostics report the out-of-range fraction and evaluation-only Brier score after projection to [0, 1].

**Evidence curve.** On noiseless finite controls, remove a candidate world only for a contradiction with a visible observation. With noise, weight worlds by the declared observation likelihood and normalize. Keep missing cells neutral under ignorable masks. If the absence itself conveys hidden outcomes, incorporate the observation policy or mark the estimate approximate. Random real-valued functions can disagree at the first decimal place. Exact floating-point elimination against unrelated alternatives would exaggerate identifiability.

**Design curve.** Compute the fraction of independent reference graphs satisfying every requested condition, including a separately requested scaffold when required. Report numerator, denominator and the reference distribution. Zero hits is inconclusive. A known training witness is evidence of feasibility even if the reference panel has zero hits. For each goal compare the joint pass rate with and without that goal. Record when one graph succeeds in many possible worlds, because a design can be robust even while the scores remain uncertain.

For scale, run integrity checks on all episodes, compute cheap feature and disagreement summaries in batches, and run expensive learning curves on a seeded stratified sample. Monitor accepted frequencies after every filter. Never let a weak probe determine which kinds of chemistry the model is allowed to see.

## Generate requests and feedback

For the ordinary sampler, choose eight branches sharing a support. Renormalize over legal request kinds. Randomize property IDs once per episode. Preserve the same mapping at every prefix and in all later feedback. Reserve at least one branch with multiple requested slots whenever testing multiple outputs.

| Branch | Construction |
| --- | --- |
| Score | Supply completed held-out SMILES and a nonempty list of bare slots. Read all scalar estimates in one forward pass |
| Impute | Choose disjoint, nonempty known and requested subsets of the same graph. Append the known EQ expressions first and the bare slots last. Disable this branch for single-slot episodes |
| Design | Supply goals and `[MOL]`. Supervise the complete SMILES and `[/MOL]` with next-token loss |
| Extend | Tokenize the witness SMILES and supply its first 30–80% as `prefix_smiles`. Cut only at a token boundary. Leave at least one lexical token to generate and supervise the remainder plus `[/MOL]` |

A text continuation guarantees the given token prefix. Arbitrary scaffold retention requires a separate structural check. Report both metrics separately if a scaffold was requested. Do not treat syntax-level prefix matches as evidence of scaffold preservation.

For supervised design, first pick a candidate graph as a **witness**, meaning a graph known to satisfy the request. Choose a subset of properties. Use a shared distribution over point targets, lower bounds, upper bounds, intervals and exclusions across all families. This reduces operator shortcuts. For EQ use the raw reported value. Record an explicit verification tolerance if approximate evaluation is intended. For NE choose a distinct value. Draw bounds from a calibration quantile grid, for example 0.05, 0.10, …, 0.95. Choose only legal strict or inclusive endpoints. Redraw if an interval collapses or no useful endpoint works. Verify every conjunction with the evaluator before serialization.

The public parser accepts numerical constraints for any slot. A request `[S4 GT 2] [S4 LT 3]` is well formed. If the private rule counts atoms, the generator knows that no integer can satisfy it. Exclude it from positive supervised examples and log the cause. Never derive such a restriction merely by inspecting integer-looking context values. Track operator frequencies after filtering to catch unintended shortcuts.

Keep 5% of de novo training requests unconditional. For 20% of eligible numeric requests, try to select a witness above the visible support maximum. Record separately whether the requested lower bound actually forces extrapolation. For E1 determine goals once for both arms, independently of the visible prefix. Disable support-dependent goal selection for this comparison.

Include independent goals and competing objectives in evaluation. Sample their thresholds before searching for a feasible candidate. Retain requests with unresolved feasibility and report them separately. Witness-derived training requests and independent evaluation requests have different distributions. Report both.

For offline feedback, replay measured rows from a trajectory. Give the model the observations available before each request. Preserve failures and partial measurements. Concatenate the generated SMILES tokens up to `[/MOL]`, parse and sanitize the string, then evaluate the resulting molecule with the same frozen program. Append measured outcomes as a fresh SMILES record. Never add guessed values or leave the request goals in that row. For any finite-domain control, proposals outside the enumerated domain are invalid. For open-ended generation, require the feature extractor to handle any molecule accepted by the structural validation policy. The [feedback contract](MICA.md#feedback-and-evaluation) applies to both.

## E2 test transfer

Train the same small architecture from scratch with random versus function-first support and a mixed policy. Match training tokens, update budget, graph splits, slot counts, request mixture and optimizer. Use multiple seeds. Log episodes and token costs so unequal SMILES lengths are visible. A separate ablation can remove one function family at a time.

| Test | What to keep fixed | What to vary |
| --- | --- | --- |
| Does the model need examples? | Structure pool, query and goals | Genuine, within-slot shuffled and empty context. Shuffle only visible cells |
| Does the model follow reassigned properties? | Molecules, masks and property identities | Permute anonymous slot IDs and remap all corresponding requests and answers |
| Are hidden labels leaking? | Identical prompt, requested slot and input statistics | Change a private measurement-family tag. Predictions must agree with dropout off |
| Does new evidence resolve ambiguity? | Same molecule and matched initial histories | Add the distinguishing observation from the [two-rule control](#identical-histories-can-have-different-answers) |
| Does more evidence help? | Episode, query panel and evaluation goals | Nested prefixes and numbers of observed cells |
| Does feedback help? | Proposal budget and measurement budget | Append measured feedback or hold the original context fixed |
| Does transfer hold? | Same metrics and selection rules | New seeds, unseen scaffolds, held-out function families and finally unseen experimental tasks |

Before scaling, look for a reproducible advantage of genuine evidence in both scoring and verified design on untouched tasks. Check that improvements persist on ordinary random contexts, since real users may have little control over which molecules were measured. Report negative results and failed transfers. A model that succeeds only on the generator's preferred example order needs investigation.

## E3 long-context evidence

**Goal.** Demonstrate both the ability to process a single million-position episode and the ability to use observations far from the request. An isolated capacity check is useful for debugging. It cannot establish the second result. The [model specification](MICA.md#million-token-context) gives the attention pattern, cache budget and a runnable boundary check.

### Packing by token budget

For E3, the token budget replaces the short-context row distribution. Do not stop at the 256-row E1 reservoir. Stream as many distinct training identities as needed for one fixed episode. Use the same rule, property scales, slot assignments and measurement policy across the entire stream. Use sufficiently large groups for long lengths and report the fraction of groups that can support each requested length. Keep shorter, chemically local tasks in the study.

```text
budget = selected position budget
reserve = max(256, longest planned suffix including its answer or stop allowance)
used = 1                                      # [BOS]
for molecule in ordered_distinct_candidates:
    cells = visible_cells(molecule)
    if cells is empty: continue
    ids = tokenize(chosen_smiles(molecule))
    cost = len(ids) + 3 + len(cells)           # [MOL], [/MOL], [SEP]
    if used + cost + reserve > budget: break
    append_complete_row(ids, cells)
    used += cost
assert used + reserve <= budget
```

Reserve the maximum **per branch** when branches reuse a single immutable history and are executed separately. If concatenating branches physically in one allocation, account for the sum of their suffixes and isolate their attention. During generation reserve the worst permitted continuation through the closing token. For feedback, reserve an explicit additional row budget or end the round when the next complete row cannot fit. Never silently evict early evidence.

| Position budget | Rows at exactly 50 tokens each, including row markers | Experiment |
| ---: | ---: | --- |
| 8,192 | 158 | Compare masked reference and optimized kernels |
| 32,768 | 650 | Establish evidence-location controls |
| 131,072 | 2,616 | Measure prefill, decode time and branch reuse |
| 524,288 | 10,480 | Check scaling and memory per device |
| 1,000,000 | 19,994 | Evaluate evidence near the start, middle and end |

The illustrative counts reserve 256 positions plus one `[BOS]`. Log actual token lengths, distinct molecules and measured cells. Padding, repeated molecules and independent packed tasks do not count as additional evidence. The nine E0 structures alone cannot populate a useful million-token experiment.

### Controlled test at distance

1. **Construct paired objectives.** Choose two properties that differ on a specific structural distinction. For example, world A rewards phenolic OH and world B rewards methoxy. Use the same SMILES, masks and measurement families in both.
2. **Hold the evidence fixed.** Choose two diagnostic rows such as p-cresol and anisole. Swap their binary outcomes across worlds. This keeps the score histogram fixed. Fill the intervening context with distinct molecules on which the two functions agree, or hide only the distinguishing cells using an identical mask. Audit other columns for accidental information about the world.
3. **Vary distance independently.** Move the same pair of complete records near 1%, 50% and 99% of the serialized history. Keep other records, query, goal and budget matched. Log actual token distances. For a row-order-invariant implementation, shifts should preserve predictions within numerical tolerance. Also grow the number of distractor rows while holding the informative rows fixed, since placement alone cannot test resistance to dilution.
4. **Test both directions.** Score a held-out fluorocresol under the two worlds. For design, ask for a positive binary score and exactly one oxygen atom, using a count slot demonstrated in the context. This prevents a molecule containing both groups from satisfying both worlds. For a separate, optional structural check, require a fluorinated aromatic scaffold and verify it after parsing.
5. **Run controls.** Remove both distinguishing observations, swap their values, restrict the model to the recent tail, and use the full history. Match token counts with neutral rows when needed. Correct predictions and successful designs should follow the changed evidence. A deterministic answer in the evidence-free case is insufficient to identify either world.
6. **Measure accumulation.** Separately construct tasks where multiple distant measurements are required to infer interacting effects. Compare histories with more informative observations against equally long histories with redundant observations. A successful two-row test alone establishes only a narrow capability.

Report paired changes in raw scalar estimates, prediction losses, verified hit rates under each evaluator, graph uniqueness, invalid SMILES, seed or prefix checks, prefill time, peak device memory and time per decoded token. Compare the effective range of each capability across all budgets. For related evaluation methodology see [RULER](https://arxiv.org/abs/2404.06654).

### Training signal per history

One short answer after a million positions supplies little direct supervision per input token. Compare 1, 8 and 32 isolated requests against the same support. Mix score, imputation, full SMILES generation and prefix completion. Share the support computation with gradients during training. Do not detach cached support states unless testing that approximation explicitly. Preserve per-branch loss averaging. Track both unique history tokens and total query-to-history reads, since additional suffixes still cost compute.

Progress through the configured length ladder while retaining short examples. Keep a fixed evaluation panel at every length. A model reaching the memory limit and a model that consistently changes its answer in response to distant evidence are two separate experimental milestones.

### Scaling to many properties

- **Across episodes.** Store replayable programs and cache structural features. Fingerprint each program by its clean responses on a fixed training reference panel. Flag near-duplicates using response agreement or rank correlation, then inspect on a second panel before discarding.
- **Within one episode.** Use 1–8 active slots initially. Stress-test 16 and 32. More than 32 needs an expanded ID mechanism and a new capacity test. Keep one numeric encoder and one scalar regression head. Track co-observations and per-slot coverage as the number of properties grows.
- **Within a single design.** Vary the number of constrained slots separately from the total number measured. If ten independent conditions each pass half the molecules, their conjunction passes about one in 1,024. Sample a feasible witness for training and track independent joint hit rates at evaluation.

### Minimum run record

Write one private record per pair and prefix with the interface and sampler versions, corpus and split hashes, graph IDs by role, parent pair ID, function family and replay state, selection policy, slot map, mask seed, visible cell counts, request operators, verification tolerances, clean and observed labels, attempt counts, rejection reasons, probe errors and reference hit counts. Keep model inputs in a separate projection. For E3 also record exact token lengths, distinct identities, reserved and consumed suffix lengths, branch count, evidence offsets, mask version, time and memory. Record missing results as null with a reason.

Suggested development order is `features`, `programs`, `selection`, `observations`, `requests`, `audit`, then the MICA batch adapter. Verify that changing a hidden answer leaves scoring inputs unchanged and that every training witness passes all supplied goals. Run a tiny paired batch end to end before launching the proposed E1 matrix.

## Runnable E0 experiment

This block enumerates all four worlds, nine candidate designs, seven measurement views and six orders of the three probes. It checks missing evidence, redundant measurements, the proposed selector and the ambiguity between counts and binary outcomes. Centi-units keep every comparison exact. The helper `mica_case(world)` returns a compact [MICA/3 fixture](MICA.md#worked-episode) with scoring and design requests for the continuous view. Supplying another view returns a scoring-only fixture for a fixed held-out molecule. The view name stays private. Restrict the design evaluator to the nine declared structures. E1 through E3 are experiment designs. This block does not implement the corpus pipeline or train a model.

```python
from itertools import combinations, permutations, product
from pathlib import Path
from statistics import mean
import json
import math

doc = Path("DATA_GENERATION.md").read_text(encoding="utf-8")
cfg = json.loads(doc.split("```json\n", 1)[1].split("\n```", 1)[0])
assert cfg["interface"] == "MICA/3"
for section in cfg.values():
    if isinstance(section, dict):
        for key, dist in section.items():
            if key.endswith("_prob"):
                assert all(0 <= p <= 1 for p in dist.values())
                assert math.isclose(sum(dist.values()), 1), key

lengths = cfg["e3"]
assert lengths["max_positions"] == lengths["position_budgets"][-1] == 1_000_000
row_caps = [(n - 1 - lengths["suffix_reserve"]) // 50
            for n in lengths["position_budgets"]]
assert row_caps == [158, 650, 2616, 10480, 19994]
p = cfg["e0"]
worlds = list(product((-1, 1), repeat=2))
designs = list(product((-1, 0, 1), repeat=2))
probes = [tuple(x) for x in p["probes"]]
example = tuple(p["example"])
orders = list(permutations(probes))
views = ["continuous", "count", "ordinal", "rounded",
         "above_middle", "above_target", "interval"]

def score(w, xy):
    return p["base"] + p["effect"] * sum(a*x for a, x in zip(w, xy))

def observe(w, xy, view):
    s = score(w, xy)
    lo, hi = p["interval"]
    step = p["round_step"]
    return {
        "continuous": s,
        "count": sum(a == x for a, x in zip(w, xy)),
        "ordinal": sum(s >= cut for cut in p["ordinal_cuts"]),
        "rounded": step * ((s + step//2) // step),  # positive E0 scores
        "above_middle": int(s > p["middle"]),
        "above_target": int(s > p["target"]),
        "interval": int(lo <= s <= hi)
    }[view]

def winners(w):
    return [xy for xy in designs if score(w, xy) >= p["target"]]

assert all(winners(w) == [w] for w in worlds)

def smiles(xy):
    x, y = xy
    r1 = {0:"", 1:"(F)", -1:"(Cl)"}[x]
    r2 = {0:"", 1:"(C)", -1:"(OC)"}[y]
    return f"O=C(O)c1c{r1}cc{r2}cc1"

def mica_case(w, view="continuous"):
    def entry(xy):
        raw = observe(w, xy, view)
        number = raw/100 if view in {"continuous", "rounded"} else float(raw)
        return [smiles(xy), {"S1": number}]
    branches = [{"name":"score", "known":[], "ask":["S1"]}]
    target_xy = (1, -1)
    if view == "continuous":
        target_xy = winners(w)[0]
        branches.append({"name":"design", "goals":[["S1","GE",p["target"]/100]]})
    return {
        "format": cfg["interface"],
        "support": [entry(xy) for xy in probes],
        "target": entry(target_xy),
        "branches": branches
    }

# Project out the target label and every private field before comparing prompts.
def score_prompt(case):
    return (case["support"], case["target"][0], case["branches"][0])

def observed_numbers(case):
    return [c["S1"] for _, c in case["support"]]

for w in worlds:
    for view in views:
        sample = mica_case(w, view)
        assert set(sample) == {"format", "support", "target", "branches"}
        assert all(isinstance(x, float) for x in observed_numbers(sample))
        assert sample["branches"][0] == {"name":"score", "known":[], "ask":["S1"]}

count_case = mica_case(example, "count")
flag_case = mica_case(example, "above_middle")
assert score_prompt(count_case) == score_prompt(flag_case)
answers = [c["target"][1]["S1"] for c in (count_case, flag_case)]
assert answers == [2.0, 1.0] and mean(answers) == 1.5
assert observe(example, (1, 1), "count") == 1
assert observe(example, (1, 1), "above_middle") == 0
assert observed_numbers(mica_case(example, "ordinal")) == [1, 2, 0]
assert observed_numbers(mica_case(example, "rounded")) == [0.5, 0.7, 0.4]

assert len({smiles(xy) for xy in designs}) == 9
assert mica_case(example)["target"] == ["O=C(O)c1c(F)cc(OC)cc1", {"S1":0.8}]
for w in worlds:
    case = mica_case(w)
    assert case["target"][0] not in {r[0] for r in case["support"]}
    assert case["target"][1]["S1"] >= case["branches"][1]["goals"][0][2]

def trace(truth, view, order):
    alive = worlds[:]
    sizes = [len(alive)]
    for xy in order:
        if xy is not None:
            value = observe(truth, xy, view)
            alive = [w for w in alive if observe(w, xy, view) == value]
        assert truth in alive
        sizes.append(len(alive))
    return sizes

def greedy(view):
    pairs = set(combinations(worlds, 2))
    remaining, ordered = list(probes), []
    def separated(xy):
        return {(u, v) for u, v in pairs
                if observe(u, xy, view) != observe(v, xy, view)}
    while remaining:
        xy = max(remaining, key=lambda x: len(separated(x)))
        pairs.difference_update(separated(xy))
        ordered.append(xy)
        remaining.remove(xy)
    return ordered

def optimal_curve(view, choices):
    traces = [trace(w, view, order) for w in worlds for order in choices]
    return [mean(1/n for n in group) for group in zip(*traces)]

assert [observe(example, xy, "continuous") for xy in probes] == [50,65,35]
for view in views:
    blind = view == "above_target"
    expected = [4,4,4,4] if blind else [4,4,2,1]
    assert all(trace(w, view, probes) == expected for w in worlds)
    fast = optimal_curve(view, [greedy(view)])
    random_order = optimal_curve(view, orders)
    assert fast == ([0.25]*4 if blind else [0.25,0.5,1.0,1.0])
    reference = [0.25]*4 if blind else [0.25,5/12,2/3,1.0]
    assert all(math.isclose(x, y) for x, y in zip(random_order, reference))
    print(view, "worlds", expected, "greedy", fast,
          "uniform", [round(x, 4) for x in random_order])

assert trace(example, "continuous", [probes[0], probes[1], None])[-1] == 2
assert trace(example, "continuous", [(1,0), (-1,0)]) == [4,2,2]
print(f"PASS E0 | worlds={len(worlds)} | views={len(views)} | orders={len(orders)}")
```

For the six informative views, the optimal one-proposal probability for a known measurement rule after two reveals is 1.0 for the greedy order and 2/3 averaged across all six orders. For the high-threshold flag it remains 1/4 under both policies. These are exact properties of this example, with no learned model involved.


### Export one example

After saving the Python block as `e0.py`, append the two lines below and run `python3 e0.py` again. It writes one JSON record to a fresh local file. The score branch here checks serialization only. Since the target was selected to be a winner, use independently sampled query graphs for an unbiased prediction benchmark.

```text
with Path("e0-example.json").open("x", encoding="utf-8") as out:
    json.dump(mica_case(example), out, indent=2)
```
