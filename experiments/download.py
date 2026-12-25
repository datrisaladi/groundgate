"""Download the BEIR zips used in the study into data/ (TLS-verified, JSONL/TSV only)."""
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
DATA = Path(__file__).resolve().parents[1] / "data"
WANTED = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")


def fetch(name: str) -> Path:
    out = DATA / name
    if all((out / Path(w).name).exists() for w in WANTED):
        return out
    out.mkdir(parents=True, exist_ok=True)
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
