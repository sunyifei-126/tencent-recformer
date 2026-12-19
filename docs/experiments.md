# Distillation, ablations and verification

[Quick run](../README.md) · [Request format](data.md) · [Backbone](method.md) · [Paper and Appendix A](https://arxiv.org/html/2612.26106v1)

## Fit a smaller model

Start with the synthetic splits and `artifacts/model.pt` from the quick run. Fit the teacher on the training split and create its cache from that same ordered file. The following commands use the default two-block model as the teacher and a one-block model as the student.

```bash
recformer cache --checkpoint artifacts/model.pt --data artifacts/train.jsonl --out artifacts/teacher.pt
recformer train --data artifacts/train.jsonl --width 16 --depth 1 --cache artifacts/teacher.pt --checkpoint artifacts/student.pt
recformer evaluate --checkpoint artifacts/student.pt --data artifacts/test.jsonl
recformer predict --checkpoint artifacts/student.pt --data examples/requests.jsonl --chunk 1
```

The cache stores a logit and a mean-pooled final token vector per candidate. It holds 447 candidates with width 32 in this example. A fingerprint binds targets to the rows, candidate order and labels. Training rejects mismatched rows and uses offsets into the cache to follow shuffled request batches. Rebuild the cache when the teacher changes.

[Distillation](../src/recformer_rank/distill.py) implements equations 15–18 with one binary task per observed impression.

1. The main tower uses binary cross-entropy with logits.
2. A separate tower predicts teacher probabilities. The loss is the Bernoulli KL divergence from teacher to student. Log arguments are clipped at 10⁻⁷ and 1 − 10⁻⁷ in double precision. The project takes the mean across valid examples so the scale is independent of candidate count.
3. A learned query attends to the student's four final tokens twice. Each decoder output is added to their mean and mapped to teacher width through its own LayerNorm and linear projection. The alignment cost is mean Smooth L1 plus 0.5 times the mean cosine distance. The first decoder term receives weight 0.3 and the second weight 1.

The training loss is `BCE + kd × KL + hidden × alignment`. Project defaults are `--kd 0.5 --hidden 0.1`. The auxiliary towers and learned query are optimized with the backbone. Only the student ranker is saved for prediction. A smaller student can read a shorter history by setting `--history` independently of the teacher.

## Run the comparison

```bash
python examples/compare.py --data artifacts --out artifacts/compare
```

[The script](../examples/compare.py) trains each variant from scratch on the same requests and writes one record per variant to `comparison.jsonl`. It creates the full model's offline targets once. The two small variants use the same initialization and request shuffling. Shared-QGO changes parameter count, and variants with a different module structure can draw different initial weights from the same seed.

The following CPU results used Python 3.12.13 and PyTorch 2.15.0 with one PyTorch thread. Seed 19 generated 128 training, 32 validation and 64 test requests. We used a fixed three epochs, batches of 16 requests, AdamW at 0.002, gradient norm cap 5 and router bias step 0.001. There was no validation-based model selection. Test metrics cover 232 candidates.

| Variant | Change | ROC AUC ↑ | Log loss ↓ | Brier ↓ |
| --- | --- | ---: | ---: | ---: |
| full | Two layers at width 32 | 0.5541 | 0.6056 | 0.2029 |
| no memory | Skip the memory readout | 0.5412 | 0.6058 | 0.2030 |
| pool only | Read the initial segment summaries directly | 0.5490 | 0.6071 | 0.2033 |
| no DASE | Read sequence tokens without DASE updates | 0.5435 | 0.6087 | 0.2055 |
| no rotary | Disable both rotary groups | 0.5549 | 0.6054 | 0.2029 |
| shared QGO | Share Q, gate and output matrices across field tokens | 0.5635 | 0.5901 | 0.1999 |
| small | One layer at width 16 | 0.6057 | 0.5658 | 0.1893 |
| small + KD | Same small model with both teacher channels | 0.5767 | 0.5718 | 0.1920 |

The small model trained on labels alone had higher AUC than the distilled student on this fixture. The teacher itself scored below that student. These measurements show the training paths work and illustrate why the undistilled student is a useful control. The sample is too small to conclude which architecture or training strategy performs best on real ads. Repeating the run with the same environment and seed produced identical JSONL reports. For stronger comparisons, vary both the data seed and training seed, keep paired splits fixed within each comparison and reserve the test split for final reporting.

ROC AUC pools all candidates, gives half credit to ties and returns JSON null when either class is absent. Log loss averages binary cross-entropy on logits. Brier score averages squared probability errors. The [generator](../src/recformer_rank/synthetic.py) samples a category preference, histories with different signal strengths, a slate of two to five ads and stochastic click labels. The test data use later request timestamps. Each history is generated for its own request.

## Further controls

Use `recformer train --help` for all options. Give each configuration a separate checkpoint and evaluate on the same held-out requests.

| Option | Effect |
| --- | --- |
| `--no-auto-split` | Retain only the grouped field path |
| `--no-local-mix` | Bypass neighborhood mixing |
| `--dase full` or `--dase window` | Force the same visibility rule in both domains |
| `--dase none` | Bypass the raw encoders while retaining raw readout |
| `--rotary position` or `--rotary time` | Keep one group of rotations, leaving the other group's vectors unchanged |
| `--memory pool` or `--memory none` | Skip TASE updates or remove memory from the decoder entirely |
| `--no-per-token` | Tie field projections within each readout path |
| `--balance 0` | Freeze selection biases at zero |

## Numerical checks

```bash
ruff check src tests examples
ruff format --check src tests examples
python -m pytest -q
python -m build
```

The [attention tests](../tests/test_attention.py) compare windowed attention and its gradients to explicit loops, including empty histories and windows wider than the sequence. They check second-level lags, segment boundaries, inherited timestamps and the joint memory softmax. The [model tests](../tests/test_model.py) cover router counts, selection bias, Auto-Split gradients, candidate permutation, shared-state gradients, padding and chunking. The [pipeline tests](../tests/test_pipeline.py) cover timestamp leakage, CSV conversion, teacher target alignment, checkpoint reloads and CLI execution.

The [reuse check](../examples/check_reuse.py) compares one batched history encoding against separate requests for each candidate. It intentionally combines batching across users with reuse across candidates. Its invocation count cannot be converted into a speedup estimate. The TaobaoAd converter was exercised with synthetic CSV fixtures. Full public benchmarks, production data, sparse embedding resets between epochs, custom GPU kernels and distributed serving were outside these experiments.
