# RecFormer · Multi-domain ad ranking in PyTorch

[简体中文](README.zh-CN.md) · [Data and TaobaoAd](docs/data.md) · [Model equations](docs/method.md) · [Distillation and ablations](docs/experiments.md)

RecFormer encodes a user's history once and ranks multiple ads against it. Each candidate creates its own short memory of past behavior. Candidate feedback updates that memory while the full history remains reusable. This PyTorch project implements the ranking backbone and three-channel distillation from [RecFormer: Unified Feature Interaction and Sequence Modeling from Co-Scaling to Industrial Serving](https://arxiv.org/abs/2612.26106).

## What's included

| Stage | Code | What happens |
| --- | --- | --- |
| Prepare | [Requests and vocabulary](src/recformer_rank/data.py) | Pack variable candidate counts and keep two time-ordered histories per request |
| Encode once | [User state](src/recformer_rank/model.py) · [Gated attention](src/recformer_rank/attention.py) | DASE uses full primary attention, a local auxiliary window and rotary position and time heads |
| Score each ad | [Memory, TASE and SeqDecoder](src/recformer_rank/layers.py) | Pool by candidate, combine domains, then read histories with per-token projections and sparse experts |
| Train and serve | [Ranker](src/recformer_rank/pipeline.py) · [Distillation](src/recformer_rank/distill.py) | Fit a binary head, cache teacher outputs, and export a student without training-only heads |
| Inspect | [Reuse check](examples/check_reuse.py) · [Memory weights](examples/inspect_memory.py) · [Eight variants](examples/compare.py) | Verify logit agreement and see which behavior segments change with the candidate |

## Train and rank

Run these commands at the repository root in a Python 3.12 environment. The example pins the tested PyTorch version. The generated train, validation and test files and checkpoints stay under `artifacts/`.

```bash
python -m pip install 'torch==2.15.0' -e '.[dev]'
recformer generate --out artifacts
recformer train --data artifacts/train.jsonl --checkpoint artifacts/model.pt
recformer evaluate --checkpoint artifacts/model.pt --data artifacts/test.jsonl
recformer predict --checkpoint artifacts/model.pt --data examples/requests.jsonl
```

The [example input](examples/requests.jsonl) contains one request with history and one with empty histories. For the first request, the [seed 19 CPU run](docs/experiments.md) returned the following ranking, rounded to four decimals.

```json
{"ranking":[{"index":1,"item":"book1","p":0.5039},{"index":0,"item":"shoe1","p":0.3692},{"index":2,"item":"lamp2","p":0.2782}]}
```

`index` refers to the original candidate position, starting at zero. `p` is the estimated probability of the binary label. The same checkpoint supports Python inference. Set `chunk` to bound how many candidates read the user state at a time.

```python
from recformer_rank.data import read
from recformer_rank.pipeline import Ranker

ranker = Ranker.load("artifacts/model.pt")
requests = read("examples/requests.jsonl")
print(ranker.predict(requests, chunk=1))
```

## What is shared?

```bash
python examples/check_reuse.py --checkpoint artifacts/model.pt --data examples/requests.jsonl
python examples/inspect_memory.py --checkpoint artifacts/model.pt --data examples/requests.jsonl
```

The two example requests contain five candidates. With two layers and two domains, processing all candidates separately invoked DASE 20 times. Reusing the batched state took four invocations. The largest absolute logit difference was 5.96 × 10⁻⁸. These counts show which computations are shared. Measure latency separately on the intended hardware.

For the first memory segment, the weight assigned to `shoe2` was 0.4468 for the candidate `shoe1` and 0.5327 for `lamp2`. The second script prints those weights before TASE. They describe how the initial memory is pooled. The final prediction also uses the raw-history and non-sequential paths.

## Reproduction scope

The example task is click prediction on synthetic slates. A [local CSV converter](examples/taobao.py) handles a small TaobaoAd subset. The [method guide](docs/method.md) separates paper equations from engineering choices. The [experiment guide](docs/experiments.md) covers the teacher cache, smaller student, model variants and measured CPU results. Industrial-scale training, fused kernels, production conversion metrics and online tests are outside these runs.

Run `python -m pytest -q` to check the mathematics and prediction pipeline.

[Paper citation](CITATION.cff) · [MIT license](LICENSE)
