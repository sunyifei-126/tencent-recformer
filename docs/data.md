# Requests, histories and inputs

[Quick run](../README.md) · [Model](method.md) · [Experiments](experiments.md)

## A request is one training unit

Use a UTF-8 JSON Lines file with one request per line. This example is expanded for readability. The [prediction file](../examples/requests.jsonl) has the exact line-oriented format.

```json
{
  "user": "u7",
  "slot": "home",
  "ts": 1800000000,
  "primary": [
    {"item": "shoe2", "brand": "pace", "category": "sport", "ts": 1799999600}
  ],
  "auxiliary": [],
  "candidates": [
    {"item": "shoe1", "brand": "pace", "category": "sport", "label": 1},
    {"item": "book1", "brand": "ink", "category": "books", "label": 0}
  ]
}
```

| Field | Contract |
| --- | --- |
| `user` and `slot` | Nonempty categorical strings. The slot identifies the placement. |
| `ts` | Positive integer Unix seconds less than 10¹². The request hour uses UTC. |
| `primary` | List of prior events directly related to the task, such as clicked ads. |
| `auxiliary` | List of prior supporting events, such as page views. Either or both histories may be empty. |
| History event | Nonempty `item`, `brand` and `category` strings plus a timestamp strictly earlier than the request. |
| `candidates` | At least one object with the same three categorical fields. Each candidate is scored separately. |
| `label` | Integer 0 or 1 per candidate for training, teacher caching and evaluation. Omit for prediction. The model never consumes labels as features. |

Use actual negative observations for zeros. The binary loss expects a label on every training candidate. With click-through data a zero means an observed impression without a click. For a post-click conversion task, define the eligible population and conversion window before creating requests.

## Time and vocabulary boundaries

[The data layer](../src/recformer_rank/data.py) validates all events before truncation, sorts each domain newest first and keeps the first `--history` events per domain. Timestamp ties preserve their order in the supplied list. The default limit is 64. Right padding uses timestamp zero, and a fully empty domain gets one masked placeholder. Full attention over primary events and two-sided LocalMix both see only the history available before the request.

Split by request time before training. Keep every candidate from a request in the same split. Build all input features as of that timestamp. When prior outcomes arrive late, use their availability time for history construction. Fitting uses only the training file. Validation and test splits reuse the checkpoint vocabulary.

Item, brand and category dictionaries are shared across candidates and both kinds of history. User and slot have distinct dictionaries. Hour uses a fixed set of 24 keys. Index zero is reserved for padding, one for unseen categories. An unseen category uses an embedding that may still be at initialization if it received no training examples. No feature statistics are fitted on held-out rows.

## Packed candidate batches

A batch of two requests with three and two candidates has owner indices `[0,0,0,1,1]`. The history tensors have two rows and the feature tensor has five. Each row of `fields` contains user, slot, hour, item, brand and category indices. Packing keeps the supplied order. Prediction sorts each request by decreasing logit with stable ties and retains the zero-based input index, so repeated item IDs remain distinguishable.

The following code uses the same cached state for two successive reads.

```python
import torch
from recformer_rank.data import pack, read
from recformer_rank.pipeline import Ranker

ranker = Ranker.load("artifacts/model.pt")
model = ranker.model
requests = read("examples/requests.jsonl")
batch = pack(requests, ranker.vocab, model.config.history)

with torch.no_grad():
    state = model.encode_user(batch.histories, batch.now)
    first = model.score(state, batch.fields[:3], batch.owner[:3])
    second = model.score(state, batch.fields[3:], batch.owner[3:])
    scores = torch.cat([first.logits, second.logits]).sigmoid()
    print(scores.tolist())
```

Rebuild the state when the request time, histories, vocabulary or weights change. A serving checkpoint contains the vocabulary, configuration, buffers and ranker weights. Training optimizer state and teacher targets stay outside this file. Load checkpoints only from trusted sources.

## TaobaoAd subset

The [TaobaoAd converter](../examples/taobao.py) reads local files. Obtain the three CSVs under the access and usage terms on the [Tianchi dataset page](https://tianchi.aliyun.com/dataset/56). Keep the data and derived checkpoints outside version control. The project includes only synthetic examples.

| Input | Required columns |
| --- | --- |
| `raw_sample.csv` | `user`, `time_stamp`, `adgroup_id`, `pid`, `clk` |
| `ad_feature.csv` | `adgroup_id`, `brand`, `cate_id` |
| `behavior_log.csv` | `user`, `time_stamp`, `btag`, `cate`, `brand` |

The user column can also be named `user_id`. The converter scans the files and keeps the first distinct users encountered in the impression file, limited by `--users`. The behavior file is large, so even a small sample can take time to scan. Input rows may be unsorted.

```bash
python examples/taobao.py data/taobao artifacts/taobao --users 16 --history 64
recformer train --data artifacts/taobao/train.jsonl --checkpoint artifacts/taobao/model.pt
recformer evaluate --checkpoint artifacts/taobao/model.pt --data artifacts/taobao/test.jsonl
```

The adapter groups impressions by user, placement and timestamp as a request proxy. It attaches ad metadata, uses earlier clicked ads as the primary history and takes earlier `pv` or `ipv` events as the auxiliary history. A page view has a category and brand, so its item key is generated from its category with a `view-` prefix. Missing brands use a single placeholder. All slots at one timestamp are assembled before any simultaneous clicks enter history.

At least three distinct impression timestamps are required. The earliest roughly 80% of timestamps form training, the next 10% validation and the rest test. Earlier clicks may enter later histories across split boundaries under an immediate-feedback assumption. Replace that assumption when labels become available later. The script covers a compact subset of the fields and follows its own split protocol. See [the reported validation scope](experiments.md) before comparing AUC with the paper.
