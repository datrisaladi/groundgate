"""Download the BEIR zips used in the study into data/ (TLS-verified, JSONL/TSV only)."""
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
DATA = Path(__file__).resolve().parents[1] / "data"
HF = "https://huggingface.co/datasets/mteb/{}/resolve/{}/{}"
PINNED = {  # held-out corpora of the confirmatory study
    "scidocs": ("scidocs", "490848228d0a9ca7a7244f5e77d8fe33e6df6974"),
    "android": ("cqadupstack-android", "e03f271e3f4a75f49787c838a62f671b35bc9004"),
    "physics": ("cqadupstack-physics", "9c2faaa08d173bccf24e1cc3fc1e39bf3caea961"),
    "programmers": ("cqadupstack-programmers", "339629ee116f204b54b1cfd50b9084199a6d415c"),
    "mathematica": ("cqadupstack-mathematica", "fc1af0b6c82dfd3a2aabfb4d9606ba7226268f05"),
}
WANTED = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")


def fetch(name: str) -> Path:
    out = DATA / name
    if all((out / Path(w).name).exists() for w in WANTED):
        return out
    out.mkdir(parents=True, exist_ok=True)
    if name in PINNED:
        repo, rev = PINNED[name]
        for w in WANTED:
            with urllib.request.urlopen(HF.format(repo, rev, w), timeout=60) as r, \
                    open(out / Path(w).name, "wb") as f:
                shutil.copyfileobj(r, f)
        return out
    archive = DATA / f"{name}.zip"
    with urllib.request.urlopen(BASE.format(name), timeout=60) as r, open(archive, "wb") as f:
        shutil.copyfileobj(r, f)
    with zipfile.ZipFile(archive) as z:  # copy only the named members, never extractall
        for w in WANTED:
            with z.open(f"{name}/{w}") as src, open(out / Path(w).name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    archive.unlink()
    return out


if __name__ == "__main__":
    for n in sys.argv[1:] or ["scifact", "nfcorpus", "arguana", "fiqa"]:
        print(fetch(n), flush=True)
