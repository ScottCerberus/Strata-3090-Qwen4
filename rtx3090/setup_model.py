"""Prepares the model files of Strata-3090-Qwen4.  It downloads nothing: README.md links the files, all on huggingface.co.

    setup.bat                   the downloaded files are in the `models` folder here (subfolders are fine)
    setup.bat "D:\\My models"    they are in another folder, and stay there

Everything it makes goes into the `prepared` folder here.  The downloaded files are only read.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CONTROL = Path(__file__).resolve().parent
ROOT = CONTROL.parent
PREPARED = ROOT / "prepared"
GB = 10 ** 9

# what each tested model needs: part 1 (by size: its repo holds two versions with the same weights, told apart from others by the trunk made from it), part 2, and the trunk
MODELS = {
    "unsloth": dict(title="Unsloth UD-IQ4_XS", name="qwen4-35b-a3b-ud-iq4_xs",
                    part1=("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464),
                    part2=("Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", 11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
                    trunk=(19922402432, "2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7")),
    "daslab": dict(title="ISTA-DASLab GSQ-RCO IQ3_S", name="qwen4-35b-a3b-gsq-rco-iq3_s",
                   part1=("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16613949728),
                   part2=("Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", 21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
                   trunk=(16127163712, "7f255a4dabaa601b32d1fd34e256d01b6df9a03dee2f4ba3baaacb1beaf77e96")),
}
PICTURES = ("mmproj-BF16.gguf", 902822144, "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e")
DRAFT = ("model.safetensors", 790326328, "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1")
DRAFT_PACK = (539374592, "e0657c2fad14119439ad0ba683306ea5a8b4b3f1b0d8082886cdc4cf305e21d6")


def stop(why):
    print("\n" + why)
    sys.exit(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def find(files, want):
    """The downloaded file by its size, its usual name first; None when it is not there."""
    hits = [p for p, size in files.items() if size == want[1]]
    return next((p for p in hits if p.name == want[0]), hits[0] if hits else None)


def missing(files, want):
    part = [p for p in files if p.name == want[0]]
    return f"  {want[0]}" + (f"   (found, but {files[part[0]]:,} of {want[1]:,} bytes: not complete, or another version)" if part else "")


def checked(path, want):
    print(f"Checking {path.name} ...", flush=True)
    if sha256(path) != want[2]:
        stop(f"This file is damaged or not the tested version: {path}\nDownload it again with the link in README.md.")
    return path


def tool(name, *args):
    if subprocess.run([sys.executable, "-B", str(CONTROL / "tools" / name), *map(str, args)]).returncode:
        stop("This step failed; the lines above say why.")


def stored(path):
    """Relative inside this folder, so it can be moved as a whole."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def write(path, data):
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def prepare(key, m, files, pictures):
    print(f"\n{m['title']}", flush=True)
    folder = PREPARED / key
    ready, trunk, pack = folder / "ready.json", folder / "trunk40.gguf", folder / "pack"
    part2 = checked(find(files, m["part2"]), m["part2"])
    if ready.is_file() and trunk.is_file() and trunk.stat().st_size == m["trunk"][0] and (pack / "tokenizer" / "vocab.json").is_file():
        print("Already prepared.")
    else:
        part1 = find(files, m["part1"])
        if not part1:
            stop(f"The prepared model is gone, and so is the download it is made from:\n{missing(files, m['part1'])}\nDownload it again with the link in README.md.")
        shutil.rmtree(folder, ignore_errors=True)               # what an interrupted run left
        folder.mkdir(parents=True)
        need = m["trunk"][0] + 2 * GB
        if shutil.disk_usage(folder).free < need:
            stop(f"Not enough room: preparing this model needs {need / GB:.0f} GB free on {folder.anchor}")
        print("Preparing the model (a few minutes, one time) ...", flush=True)
        tool("qwen4_split_gguf.py", "--gguf", part1, "--out", trunk)
        print("Checking the result ...", flush=True)
        if trunk.stat().st_size != m["trunk"][0] or sha256(trunk) != m["trunk"][1]:
            trunk.unlink()
            stop(f"{m['part1'][0]} is damaged or not the tested version. Download it again with the link in README.md.")
        tool("iq_pack.py", "--gguf", trunk, "--out", pack, "--compat-bf16")
    write(ready, {"name": m["name"], "title": m["title"], "part2": stored(part2), "pictures": stored(pictures) if pictures else None})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT / "models", help="where the downloaded files are")
    folder = Path(os.path.abspath(ap.parse_args().folder))
    if not folder.is_dir():
        stop(f"This folder does not exist: {folder}")
    files = {p: p.stat().st_size for p in folder.rglob("*") if p.is_file() and p.suffix in (".gguf", ".safetensors")}

    here = [k for k, m in MODELS.items() if (PREPARED / k / "ready.json").is_file() or find(files, m["part1"])]
    if not here:
        stop(f"No model was found in {folder}\nDownload one of the two from huggingface.co first (README.md has the links). One model needs both its files:\n"
             + "\n  or\n".join("\n".join(missing(files, m[p]) for p in ("part1", "part2")) for m in MODELS.values()))
    lacks = [missing(files, MODELS[k]["part2"]) for k in here if not find(files, MODELS[k]["part2"])]
    pack, draft = PREPARED / "inco.pack", find(files, DRAFT)
    have_pack = pack.is_file() and pack.stat().st_size == DRAFT_PACK[0]
    if not have_pack and not draft:
        lacks.append(missing(files, DRAFT) + "   (the draft model)")
    elif not have_pack and not (draft.parent / "config.json").is_file():
        lacks.append(f"  config.json   (the draft model's, beside {draft})")
    if lacks:
        stop(f"Still missing in {folder} (README.md has the links):\n" + "\n".join(lacks))

    PREPARED.mkdir(exist_ok=True)
    if have_pack:
        print("The draft model is ready.")
    else:
        checked(draft, DRAFT)
        print("Preparing the draft model ...", flush=True)
        part = pack.with_name("inco.pack.part")
        tool("dflash2_pack.py", draft, draft.parent / "config.json", part)
        if sha256(part) != DRAFT_PACK[1]:
            part.unlink()
            stop("The draft model came out different from the tested one. Download its two files again with the links in README.md.")
        os.replace(part, pack)
    from strata_control import qwen4_family
    qwen4_family.write_uniform_profile(PREPARED / "expert-profile.bin")

    pictures = find(files, PICTURES)
    if pictures:
        checked(pictures, PICTURES)
    for key in here:
        prepare(key, MODELS[key], files, pictures)

    print("\nReady. Start it with start.bat" + (" (or: start.bat -Model daslab)" if len(here) == 2 else ""))
    done = [p for p in [find(files, MODELS[k]["part1"]) for k in here] + [draft] if p]
    if done:
        print("These downloads are no longer needed and can be deleted:\n" + "\n".join(f"  {p}" for p in done))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(CONTROL))
    sys.exit(main())
