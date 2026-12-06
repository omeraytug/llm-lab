"""End-to-end: a few training steps on the small corpus, then generation from the saved checkpoint."""

import csv
import json
import sys

import pytest
import torch

import sample
import train

ARGS = ["--iters", "60", "--eval_every", "20", "--n_layer", "1", "--n_head", "2", "--n_embd", "32",
        "--block", "32", "--batch", "16", "--lr", "3e-3", "--dropout", "0"]


@pytest.fixture(scope="module")
def run(tmp_path_factory, data_dir):
    out = tmp_path_factory.mktemp("out")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train, "DATA", data_dir)
        mp.setattr(train, "OUT", out)
        mp.setattr(sys, "argv", ["train.py", *ARGS])
        train.main()
    return out


def _log(run):
    return list(csv.DictReader((run / "log.csv").read_text().splitlines()))


def test_tiny_flag_overrides_the_size(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", "--tiny"])
    a = train.get_args()
    assert (a.iters, a.n_layer, a.n_head, a.n_embd, a.block, a.batch, a.eval_every) == (300, 2, 2, 64, 64, 32, 100)


def test_log_has_one_row_per_evaluation(run):
    rows = _log(run)
    assert [int(r["step"]) for r in rows] == [0, 20, 40, 60]
    assert float(rows[0]["lr"]) == pytest.approx(3e-3 / 1)              # warmup = max(1, 60 // 50) = 1 step


def test_loss_goes_down(run):
    rows = _log(run)
    first, last = float(rows[0]["val"]), float(rows[-1]["val"])
    assert first > 3.0                                                  # near ln(vocab) before training
    assert last < first - 1.0


def test_samples_start_from_romeo(run):
    lines = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
    assert [s["step"] for s in lines] == [0, 20, 40, 60]
    assert all(s["text"].startswith("ROMEO:\n") and len(s["text"]) == 7 + 200 for s in lines)


def test_checkpoint_keeps_the_best_validation_step(run):
    rows = _log(run)
    best = min(rows, key=lambda r: float(r["val"]))
    ck = torch.load(run / "ckpt.pt", map_location="cpu")
    assert ck["step"] == int(best["step"])
    assert ck["val"] == pytest.approx(float(best["val"]), abs=1e-4)
    assert set(ck) == {"model", "cfg", "vocab", "step", "val", "args"}


def test_sample_generates_from_the_checkpoint(run, monkeypatch, capsys):
    monkeypatch.setattr(sample, "CKPT", run / "ckpt.pt")
    monkeypatch.setattr(sys, "argv", ["sample.py", "--start", "ROMEO:", "--tokens", "50"])
    sample.main()
    header, text = capsys.readouterr().out.split("\n\n", 1)
    assert header.startswith("[checkpoint from step")
    assert text.startswith("ROMEO:") and len(text.rstrip("\n")) >= len("ROMEO:")


def test_sample_ckpt_flag_loads_another_run(run, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sample, "CKPT", tmp_path / "missing.pt")          # the default must not be used
    monkeypatch.setattr(sys, "argv", ["sample.py", "--ckpt", str(run / "ckpt.pt"), "--start", "ROMEO:", "--tokens", "20"])
    sample.main()
    ck = torch.load(run / "ckpt.pt", map_location="cpu")
    header, text = capsys.readouterr().out.split("\n\n", 1)
    assert header == f"[checkpoint from step {ck['step']}, val loss {ck['val']:.3f}]"
    assert text.startswith("ROMEO:")


def test_compare_runs_summarizes_the_run(run, monkeypatch, capsys):
    import compare_runs

    monkeypatch.setattr(compare_runs, "OUT", run.parent)
    monkeypatch.setattr(sys, "argv", ["compare_runs.py", run.name])
    compare_runs.main()
    header, _, row = capsys.readouterr().out.splitlines()
    assert header.split()[:3] == ["run", "settings", "params"]
    assert row.startswith(run.name)
    assert "n_layer=1" in row and "lr=0.003" in row and "dropout=0.0" in row
    ck = torch.load(run / "ckpt.pt", map_location="cpu")
    model = train.GPT(train.GPTConfig(**ck["cfg"]))
    assert f"{model.n_params() / 1e6:.2f}M" in row                    # same count as GPT.n_params()
