# RecFormer from inputs to logits

[Paper v1](https://arxiv.org/html/2612.26106v1) · [Data contracts](data.md) · [Distillation and experiments](experiments.md)

The key boundary in [RecFormer](../src/recformer_rank/model.py) is between `encode_user` and `score`. A request's histories can be processed before the candidate list arrives. Only the initial memory pooling, the updates to that memory and the field-token path need to see a target.

```mermaid
flowchart LR
    P["Primary events"] --> S["Sequence tokens"]
    A["Auxiliary events"] --> S
    S --> D["DASE per domain"]
    S --> M["Segment pooling"]
    C["Candidate fields"] --> M
    C --> N["Non-sequential tokens"]
    U["User and context"] --> N
    N --> T["TASE"]
    M --> T
    T --> R["SeqDecoder"]
    D --> R
    N --> R
    R --> H["Binary head"]
```

The diagram shows the first block. Each later block receives the previous raw sequences, memory and non-sequential tokens. The binary head reads the last block only.

## Tensor map

Let `B` be requests, `C` the total number of candidates, `L_r` the padded length of a domain, `J_r` its segment count, `D` model width and `H` attention heads.

| Quantity | Shape | Shared across candidates of a request |
| --- | --- | --- |
| Domain tokens after LocalMix | `[B,L_r,D]` | Yes |
| Raw key and value per layer and domain | Each `[B,H,L_r,D/H]` | Yes |
| Non-sequential tokens | `[C,4,D]` | No |
| Memory for one domain | `[C,J_r,D]` | No |
| Final tokens and logit | `[C,4,D]` and `[C]` | No |

## Tokenizers and initial memory

**Equations 1–2.** [FieldTokenizer](../src/recformer_rank/model.py) maps four groups to tokens. The groups are user, placement with hour, candidate item, and brand with category. User and item embeddings have width D/2, other fields D/4. Each group has its own MLP. A parallel MLP sees all six embeddings and produces a residual of shape `[C,4,D]`. Each token has one learnable scale initialized to zero. On the first backward pass the scales can receive gradients while gradients into the residual MLP are zero.

**Equations 3–5.** [SequenceTokenizer](../src/recformer_rank/layers.py) projects the three event embeddings to D channels. LocalMix gathers three adjacent positions per channel. A shared 3 → 6 → 1 MLP mixes that axis and returns a scalar. A sigmoid gate interpolates between the center and mixed representations, independently per channel. Padded positions are cleared before and after mixing. This window and MLP are implementation choices for the local mixing operation.

**Equation 6.** Each domain is partitioned into consecutive segments of width 2, 4, 8 and so on from the most recent end. The schedule is a project choice. For seven events the segments cover indices [0,1], [2,3,4,5] and [6]. The target query comes only from the item, brand and category fields. For each segment compute

```text
w = softmax_over_valid_segment_events((Wq query) · (Wk event) / sqrt(D))
memory = sum(w × event)
```

Pooling uses the original sequence tokens after LocalMix, before DASE. A memory token inherits its segment's first ordinal and timestamp. A fully padded segment has zero weights and remains masked. [Inspect the weights](../examples/inspect_memory.py) using the prediction checkpoint.

## Domain-aware encoding

**Equations 7–8.** The primary domain uses all valid keys. The auxiliary domain includes the current event and at most W chronologically older events. In newest-first order this means `i ≤ j ≤ i + W`. This interpretation of preceding events is explicit in [the attention tests](../tests/test_attention.py). W defaults to the paper's 16. Windowed attention uses sliding tensor views with a local score axis of size at most W+1. Full primary attention still requires quadratic scores.

The [rotary implementation](../src/recformer_rank/attention.py) divides heads into ordinal and temporal groups. For four heads, the first two use ordinal positions, the third integer seconds and the fourth whole minutes. Wider temporal groups cycle through second, minute, hour and day units. Frequencies use base 10,000. Integer division precedes double-precision angle calculations so consecutive seconds remain distinct even for large Unix times. Domain projections are independent. The query state supplies a sigmoid gate on the attended context before output projection. DASE uses pre-normalized residual attention and a residual feed-forward layer.

## Target-aware encoding and field interaction

**Equations 9–11.** [TargetEncoder](../src/recformer_rank/layers.py) first lets each domain's memory attend to the four field tokens. Next, each domain projects its own memory queries, keys and values. The keys and values from both domains are concatenated before normalizing attention. A single softmax therefore trades attention between domains. Each domain finishes with its own residual feed-forward layer. Padding remains masked throughout.

**Equation 12.** The decoder reads the updated primary and auxiliary sequences and the combined memory through three separate gated cross-attention paths. Each non-sequential token has independent query, gate and output matrices per path. The keys carry their own positions and times. Field queries use ordinal zero and the request time, making the relative angle in a temporal head reflect the lag to the event. Each path reads the same incoming field state. Their updates are added together with its residual.

**Equations 13–14.** Split each token into four channel groups, transpose the token and group axes, then flatten. This parameter-free permutation gives every token channels from all four groups. A normalized residual is followed by a separate sparse expert module for each token. One shared expert is always active. The router selects the top two of three additional experts by default. A dynamic bias affects selection only. Selected weights come from the original softmax without renormalization. After each optimizer step, underused experts receive a positive bias adjustment and overused experts a negative one. Inference leaves the bias fixed.

## Execution choices

The final four tokens are flattened and passed through an MLP to one binary logit. Training averages binary cross-entropy over candidates, so larger slates carry more total weight. The optional [distillation losses](experiments.md) operate on that same packed order.

Each DASE layer and its raw decoder key/value projections are evaluated once per request batch. The decoder gathers those tensors by candidate owner indices. Chunking caps candidate-side expansion. User-state computation is shared, while each candidate still reads history keys and values. The implementation uses ordinary PyTorch tensors with padded histories. It does not implement the paper's production ragged kernels, fused attention, compiler optimizations or mixed-precision deployment.
