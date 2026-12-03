import json

import numpy as np


def test_vocabulary_is_every_distinct_character_sorted(data_dir, corpus):
    vocab = json.loads((data_dir / "meta.json").read_text())["vocab"]
    assert vocab == sorted(set(corpus))


def test_split_is_a_single_90_10_cut(data_dir, corpus):
    train = np.fromfile(data_dir / "train.bin", dtype=np.uint16)
    val = np.fromfile(data_dir / "val.bin", dtype=np.uint16)
    n = int(0.9 * len(corpus))
    assert (len(train), len(val)) == (n, len(corpus) - n)


def test_ids_decode_back_to_the_original_text(data_dir, corpus):
    vocab = json.loads((data_dir / "meta.json").read_text())["vocab"]
    ids = np.concatenate([np.fromfile(data_dir / f, dtype=np.uint16) for f in ("train.bin", "val.bin")])
    assert "".join(vocab[i] for i in ids) == corpus
