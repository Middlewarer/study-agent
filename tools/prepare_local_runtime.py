"""Prepare official llama.cpp CPU binaries and official Qwen GGUF model."""

import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = "b13171"
MODEL_REPO = "Qwen/Qwen3-0.6B-GGUF"
MODEL_FILE = "Qwen3-0.6B-Q8_0.gguf"


def get_json(url):
    headers = {"User-Agent": "StudyAgent-runtime"}
    if url.startswith("https://api.github.com/") and os.environ.get("GH_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def download(url, destination, expected=None):
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "StudyAgent-runtime"})
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
    actual = digest.hexdigest()
    if expected and actual != expected.removeprefix("sha256:"):
        raise ValueError("Checksum mismatch: " + destination.name)
    print(json.dumps({"file": destination.name, "bytes": destination.stat().st_size, "sha256": actual}), flush=True)
    return actual


def main():
    windows, linux = ROOT / ".runtime", ROOT / ".runtime-linux"
    windows.mkdir(exist_ok=True)
    linux.mkdir(exist_ok=True)
    release = get_json(f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{TAG}")
    metadata = get_json(f"https://huggingface.co/api/models/{MODEL_REPO}")
    revision = metadata["sha"]
    tree = get_json(f"https://huggingface.co/api/models/{MODEL_REPO}/tree/{revision}")
    item = next(item for item in tree if item.get("path") == MODEL_FILE)
    expected = item.get("lfs", {}).get("oid")
    model_url = f"https://huggingface.co/{MODEL_REPO}/resolve/{revision}/{MODEL_FILE}"
    model_path = windows / MODEL_FILE
    model_sha = download(model_url, model_path, expected)
    shutil.copyfile(model_path, linux / MODEL_FILE)
    for destination, filename in [(windows, f"llama-{TAG}-bin-win-cpu-x64.zip"), (linux, f"llama-{TAG}-bin-ubuntu-x64.tar.gz")]:
        asset = next(asset for asset in release["assets"] if asset["name"] == filename)
        archive = ROOT / filename
        archive_sha = download(asset["browser_download_url"], archive, asset.get("digest"))
        if filename.endswith(".zip"):
            with zipfile.ZipFile(archive) as source:
                for name in source.namelist():
                    if name.endswith((".exe", ".dll")):
                        (destination / Path(name).name).write_bytes(source.read(name))
        else:
            with tarfile.open(archive) as source:
                for member in source.getmembers():
                    if member.isfile() or member.issym() or member.islnk():
                        stream = source.extractfile(member)
                        target = destination / Path(member.name).name
                        target.write_bytes(stream.read())
                        target.chmod(0o755)
        files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in destination.iterdir() if path.is_file()}
        manifest = {"model": "Qwen3-0.6B-Q8_0", "model_file": MODEL_FILE, "model_revision": revision,
                    "model_url": model_url, "model_sha256": model_sha, "runtime_tag": TAG,
                    "runtime_url": asset["browser_download_url"], "runtime_archive_sha256": archive_sha,
                    "executable": "llama-server.exe" if destination == windows else "llama-server",
                    "files": files}
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
