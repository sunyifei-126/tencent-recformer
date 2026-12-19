import pytest
import torch

from recformer_rank.data import read, vocabulary
from recformer_rank.model import Config, RecFormer
from recformer_rank.synthetic import generate

torch.set_num_threads(1)


@pytest.fixture
def rows(tmp_path):
    generate(tmp_path, train=9, valid=3, test=4)
    return read(tmp_path / "train.jsonl")


@pytest.fixture
def model(rows):
    torch.manual_seed(19)
    vocab = vocabulary(rows)
    return RecFormer(Config(width=16, depth=2, window=3), vocab), vocab
