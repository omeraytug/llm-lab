import sys
from pathlib import Path

import pytest

# the module folder name starts with a digit, so it is not a package: put it on the path instead
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prepare  # noqa: E402

LINES = [
    "ROMEO:\nBut soft, what light through yonder window breaks?\n\n",
    "JULIET:\nO Romeo, Romeo! wherefore art thou Romeo?\n\n",
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\n",
    "All:\nSpeak, speak.\n\n",
]


@pytest.fixture(scope="session")
def corpus():
    """A small, very repetitive stand-in for Tiny Shakespeare: easy to learn, no download."""
    return "".join(LINES[i % len(LINES)] for i in range(400))


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory, corpus):
    """Run prepare.py on the corpus and return the folder it wrote."""
    out = tmp_path_factory.mktemp("data")
    (out / "input.txt").write_text(corpus, encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(prepare, "OUT", out)
        mp.setattr(prepare.urllib.request, "urlretrieve", _no_network)
        prepare.main()
    return out


def _no_network(*args, **kwargs):
    raise AssertionError("tests must not download anything")
