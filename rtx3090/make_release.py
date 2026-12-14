"""Assembles the Strata-3090-Qwen4 release folder for Windows.

    python rtx3090/make_release.py --engine ENGINE_DIR --python PYTHON_DIR --cuda-eula EULA.txt --out FOLDER

ENGINE_DIR   the output of tools/packaging/build_cuda_windows.py
PYTHON_DIR   the `python` folder of a Strata Control package whose runtime lock is this tree's (tools/packaging/locks)
EULA.txt     of the CUDA Toolkit the engine was built with: the text in ENGINE_DIR/licenses is that of CUDA 13.0 and 12.9
The server part is laid out by Strata's own tools/packaging/package_terminal.py.  Its `strata` launchers are left out: `strata update` would
replace this version with the official one.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--engine", "--python", "--cuda-eula", "--out"):
        ap.add_argument(name, required=True, type=Path)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists already; name a new folder")
    with tempfile.TemporaryDirectory() as t:
        subprocess.run([sys.executable, "-B", str(REPO / "tools" / "packaging" / "package_terminal.py"), "--out", t, "--target", "windows-x86_64", "--skip-deps"], check=True)
        with zipfile.ZipFile(next(Path(t).glob("*.zip"))) as z:
            z.extractall(Path(t) / "x")
        server = next((Path(t) / "x").rglob("server.py")).parent.parent
        shutil.copytree(server, a.out / "control", ignore=SKIP)
    shutil.rmtree(a.out / "control" / "bin", ignore_errors=True)
    shutil.rmtree(a.out / "control" / "python", ignore_errors=True)   # --skip-deps leaves one without the packages
    shutil.copytree(a.python, a.out / "control" / "python", ignore=SKIP)
    subprocess.run([str(a.out / "control" / "python" / "python.exe"), "-B", "-c", "import jinja2, yaml, regex, psutil, requests, numpy, PIL, tqdm"], check=True)
    shutil.copytree(a.engine, a.out / "engine")
    for f in ("setup.bat", "start.bat", "start.ps1", "stop.bat", "stop.ps1"):
        shutil.copy2(HERE / f, a.out / f)
    shutil.copy2(HERE / "setup_model.py", a.out / "control" / "setup_model.py")
    (a.out / "models").mkdir()
    (a.out / "models" / "PUT THE DOWNLOADED MODEL FILES HERE.txt").write_text("README.md has the links.\n")
    shutil.copy2(REPO / "LICENSE", a.out / "LICENSE")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    head, rest = readme.split("## Build it yourself", 1)   # for the source tree: its links have no target in the download
    (a.out / "README.md").write_text(head + "## Licence" + rest.split("## Licence", 1)[1], encoding="utf-8")
    shutil.copytree(REPO / "notices", a.out / "notices")
    shutil.copy2(a.cuda_eula, a.out / "notices" / "NVIDIA-CUDA-TOOLKIT-EULA.txt")
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
