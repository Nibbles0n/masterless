"""Move files between this repo and the Overleaf project (free plan, no Git).

Who owns what (never edit the other side's files):
  owner (Overleaf):  sections/*.tex          Claude (this repo):  figures/*, tables/*.tex
  either, after saying so:  main.tex, refs.bib

  python paper/icml/sync.py pack            -> paper/icml/out/figures-pack.zip  (figures/ + tables/, for Overleaf)
  python paper/icml/sync.py receive ZIP     <- the zip from Overleaf's Menu > Download > Source; copies in
                                               sections/*.tex, main.tex and refs.bib only, then shows what changed
"""
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OWNER_FILES = ("main.tex", "refs.bib")


def pack():
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    dst = out / "figures-pack.zip"
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("figures", "tables"):
            for f in sorted((HERE / folder).glob("*")):
                if f.is_file() and not f.name.startswith("."):
                    z.write(f, f"{folder}/{f.name}")
        print("\n".join(z.namelist()))
    print(f"-> {dst}  (upload: in Overleaf, drag the two folders' contents over the old ones)")


def receive(zip_path):
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        # Overleaf zips may or may not have a top folder; find main.tex to locate the root.
        mains = [n for n in names if n.endswith("main.tex") and n.count("/") <= 1]
        if not mains:
            sys.exit("no main.tex in the zip")
        root = mains[0][: -len("main.tex")]
        wanted = [n for n in names if n.startswith(root) and (
            (n[len(root):].startswith("sections/") and n.endswith(".tex")) or n[len(root):] in OWNER_FILES)]
        for n in wanted:
            rel = n[len(root):]
            if ".." in Path(rel).parts:
                continue
            z.extract(n, tmp)
            (HERE / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(tmp) / n, HERE / rel)
            print("in:", rel)
    subprocess.run(["git", "-C", str(HERE), "diff", "--stat", "--", "."])


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "pack":
        pack()
    elif len(sys.argv) == 3 and sys.argv[1] == "receive":
        receive(sys.argv[2])
    else:
        sys.exit(__doc__)
