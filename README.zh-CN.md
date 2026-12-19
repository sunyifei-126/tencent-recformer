# RecFormer · 多域行为序列与广告排序

[English](README.md) · [数据与 TaobaoAd](docs/data.md) · [公式与实现](docs/method.md) · [蒸馏与消融实验](docs/experiments.md)

RecFormer 对同一请求的用户历史做一次编码，供多条候选广告共享。每个候选再从历史中提取一组短记忆，候选特征只反馈到记忆中，完整序列的编码仍可复用。这个 PyTorch 项目实现了论文 [RecFormer: Unified Feature Interaction and Sequence Modeling from Co-Scaling to Industrial Serving](https://arxiv.org/abs/2612.26106) 中的排序主干和三通道蒸馏。

## 项目内有什么

| 环节 | 代码 | 功能 |
| --- | --- | --- |
| 数据准备 | [请求与词表](src/recformer_rank/data.py) | 每条请求保留两路历史，支持不同数量的候选广告 |
| 用户编码 | [用户状态](src/recformer_rank/model.py) · [门控注意力](src/recformer_rank/attention.py) | DASE 对主域做全量注意力，对辅助域使用局部窗口，分别编码位置和时间 |
| 候选打分 | [记忆聚合、TASE 与 SeqDecoder](src/recformer_rank/layers.py) | 按候选聚合行为片段，跨域交互，再通过各字段独立的投影和稀疏专家计算表示 |
| 训练与预测 | [排序模型](src/recformer_rank/pipeline.py) · [蒸馏](src/recformer_rank/distill.py) | 训练二分类模型，缓存教师输出，导出学生模型时移除蒸馏分支 |
| 检查与对照 | [复用验证](examples/check_reuse.py) · [记忆权重](examples/inspect_memory.py) · [八组配置](examples/compare.py) | 对比逐候选打分与共享打分，查看不同候选对历史行为的权重 |

## 从训练到排序

在项目根目录使用 Python 3.12 环境。以下命令指定了本次验证过的 PyTorch 版本，生成的训练集、验证集、测试集和检查点都保存在 `artifacts/` 下。

```bash
python -m pip install 'torch==2.15.0' -e '.[dev]'
recformer generate --out artifacts
recformer train --data artifacts/train.jsonl --checkpoint artifacts/model.pt
recformer evaluate --checkpoint artifacts/model.pt --data artifacts/test.jsonl
recformer predict --checkpoint artifacts/model.pt --data examples/requests.jsonl
```

[输入示例](examples/requests.jsonl)有两条请求，一条包含两路历史，另一条历史为空。以下是[随机种子为 19 的 CPU 实验](docs/experiments.md)中第一条请求的预测结果，概率保留四位小数。

```json
{"ranking":[{"index":1,"item":"book1","p":0.5039},{"index":0,"item":"shoe1","p":0.3692},{"index":2,"item":"lamp2","p":0.2782}]}
```

`index` 是候选在原始列表中的位置，从 0 开始。`p` 是二分类标签为 1 的预测概率。也可以在 Python 中加载同一检查点，通过 `chunk` 限制每次读取用户状态的候选数量。

```python
from recformer_rank.data import read
from recformer_rank.pipeline import Ranker

ranker = Ranker.load("artifacts/model.pt")
requests = read("examples/requests.jsonl")
print(ranker.predict(requests, chunk=1))
```

## 哪些计算可以共享？

```bash
python examples/check_reuse.py --checkpoint artifacts/model.pt --data examples/requests.jsonl
python examples/inspect_memory.py --checkpoint artifacts/model.pt --data examples/requests.jsonl
```

示例中两条请求共有五个候选。模型包含两层，每层有两个行为域。逐候选计算时，DASE 模块共调用 20 次。合并请求并复用用户状态后，只调用 4 次。两种方式的最大 logit 绝对差为 5.96 × 10⁻⁸。调用次数反映计算复用情况，实际耗时需要单独测量。

共享同一段历史时，候选 `shoe1` 对行为 `shoe2` 分配的权重为 0.4468，候选 `lamp2` 分配的权重为 0.5327。第二个脚本可以查看这些初始记忆的聚合权重。最终排序还会用到完整历史和非序列字段，单个注意力权重无法解释全部预测结果。

## 复现范围

示例任务是人工数据上的点击率预测，另提供 [TaobaoAd 本地 CSV 转换工具](examples/taobao.py)。[方法文档](docs/method.md)说明论文公式和工程配置，[实验记录](docs/experiments.md)给出教师缓存、学生模型、消融命令和 CPU 实测结果。本次未覆盖工业规模训练、融合算子、生产环境转化率指标和线上实验。

运行 `python -m pytest -q` 检查数值和端到端预测流程。

[论文引用](CITATION.cff) · [MIT 许可](LICENSE)
