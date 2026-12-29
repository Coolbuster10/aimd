"""Downloads the drafter for Qwen4 and converts it for Citron, with the converter that Unsloth installed."""
import hashlib
import os
import shutil
import subprocess
import urllib.request

from . import citron, config, core, engines, gguf, needs

NAME = "DBlaze-FT-Qwen4-35B-A3B"
PAGE = f"https://huggingface.co/nxtlvltech/{NAME}"
ADDRESS = f"{PAGE}/resolve/4f54d2e66098c7875f8a507e6e45e29dc35318e8/"
SOURCE = f"{NAME}-bf16.gguf"
SIZE = 801485568
DIGEST = "ee84cb740c6d3bea4857926177e4abecfeb7fa74801ba7779cc2ff635703010c"
KEPT = 551 * 10**6  # after the conversion
PAPERS = ("LICENSE", "NOTICE")  # they belong with every copy
FOLDER = os.path.join(engines.FOLDER, "drafter")
RESULT = f"{NAME}-Q8_0-{citron.NAME.lower()}.gguf"
# Citron keeps these tensors exact, and knows this drafter's kind of input under its own name.
CONVERT = ("--tensor-type", "selector_.*=bf16", "--override-kv", "dflash.target_feature=str:hc_mixed")


class Failed(ValueError):
    """What went wrong, and what to do."""


def about():
    return f"""The drafter for Qwen4 on {citron.NAME}: {NAME} by nxtlvltech.
It guesses the next words, and Qwen4 checks each guess. On the tested laptop that made writing code 2.4 times as fast.

  Download:  {SIZE / 1e6:.0f} MB from {PAGE}
  Kept:      about {KEPT / 1e6:.0f} MB in {FOLDER}
  License:   Apache 2.0. It is a retrained version of RadixArk's drafter, also Apache 2.0. Both papers are kept beside it.
"""


def download(name, target, digest=None):
    """OSError if it cannot be fetched, Failed if it is not the file that was tested."""
    seen, done, shown = hashlib.sha256(), 0, 0
    with urllib.request.urlopen(ADDRESS + name, timeout=30) as source, open(target, "wb") as file:
        while piece := source.read(1 << 20):
            file.write(piece)
            seen.update(piece)
            done += len(piece)
            if digest and done * 10 // SIZE > shown:
                shown = done * 10 // SIZE
                print(f"  {shown * 10}%", flush=True)
    if digest and seen.hexdigest() != digest:
        raise Failed("the downloaded file is not the one that was tested, so it was deleted. Try again later")


def get(answer):
    """answer() gives the reply to the question whether to go on."""
    now = config.path("drafter")
    if now and os.path.isfile(now):
        print(f"A drafter is already set: {now}\nNothing was changed. To use this one instead, remove \"drafter\" from {config.PATH} and run this again.")
        return 0
    converter = os.path.join(core.folder(), "llama-quantize")
    if not os.access(converter, os.X_OK):
        raise Failed(f"{converter} is missing. Let Unsloth download its llama.cpp first, then run this again")
    print(about())
    if answer().strip().lower() not in ("y", "yes"):
        print("Nothing was downloaded.")
        return 0
    os.makedirs(FOLDER, exist_ok=True)
    if shutil.disk_usage(FOLDER).free < SIZE + KEPT + (1 << 30):
        raise Failed(f"there is too little space in {FOLDER}. It needs about 2.5 GB for a moment")
    source, result = os.path.join(FOLDER, SOURCE + ".part"), os.path.join(FOLDER, RESULT)
    try:
        for paper in PAPERS:
            download(paper, os.path.join(FOLDER, paper))
        print("Downloading:", flush=True)
        download(SOURCE, source, DIGEST)
        print("Converting.", flush=True)
        done = subprocess.run([converter, *CONVERT, source, result + ".part", "q8_0"], env=core.environment(os.environ), capture_output=True, text=True)
        if done.returncode:
            raise Failed(f"the conversion failed: {(done.stdout + done.stderr).strip()[-300:]}")
        header = gguf.Header(result + ".part")
        if header.metadata.get("dflash.target_feature") != "hc_mixed" or not set(header.types) <= citron.DRAFTER_TYPES:
            raise Failed(f"the converted file is not what {citron.NAME} needs. Update Unsloth's llama.cpp and try again")
        os.replace(result + ".part", result)
    except (OSError, gguf.BadModel) as error:
        raise Failed(f"{error}. Nothing was changed. Check the connection, then try again: {needs.command()} drafter") from None
    finally:
        for path in (source, result + ".part"):
            if os.path.exists(path):
                os.unlink(path)
    config.write(drafter=result)
    print("Ready. Load Qwen4 again to use it.")
    return 0
