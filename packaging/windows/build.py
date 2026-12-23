"""Make "Robot Brain Lab Setup.exe". Run it on Windows from the project folder:

    uv run python packaging/windows/build.py

Add --same-packages to reuse the packages of the last build, when only our own code changed.

It needs nothing besides uv: the C# compiler and the packer are parts of Windows. Versions come from
uv.lock, so the app uses exactly the packages that were tested.
"""

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import tomllib
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "dist"
WORK = Path.home() / ".robotlab" / "build"  # short, because the packer refuses long paths
CPU, CUDA = "https://download.pytorch.org/whl/cpu", "https://download.pytorch.org/whl/cu132"
WEBVIEW = "1.0.4402.50"
WEBVIEW_HASH = "ce932a5fc2e49a050839434eec3d31f8ff0b7cb8e2ffcc79cb541b256f4b1f2b"
CSC = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"

# Installed with the others, but only for drawing without a page, or for building and compiling
NOT_IN_ENGINE = {"sympy", "mpmath", "networkx", "setuptools", "pyopengl"}
NOT_FROM_PYTHON = ("tcl", "include", "libs", "Scripts", "Lib/test", "Lib/idlelib", "Lib/tkinter", "Lib/turtledemo",
                   "Lib/ensurepip", "Lib/EXTERNALLY-MANAGED", "Lib/pydoc_data")  # fmt: skip


def run(*command, **options) -> str:
    done = subprocess.run(
        [str(c) for c in command],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf8",
        **options,
    )
    if done.returncode:
        sys.exit(f"{command[0]} failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    return done.stdout


def requirements(*options: str) -> dict[str, str]:
    """name -> its pinned line with hashes, for Windows, from uv.lock."""
    text = run(
        "uv",
        "export",
        "--frozen",
        "--no-dev",
        "--no-emit-project",
        "--no-header",
        "--no-annotate",
        *options,
        cwd=ROOT,
    )
    found = {}
    for block in re.split(r"\n(?=\S)", text.strip()):
        name = re.match(r"[\w.-]+", block)[0].lower()
        marker = re.search(r";([^\\\n]*)", block)
        if not marker or _on_windows(marker[1].strip()):
            found[name] = block
    return found


def _on_windows(marker: str) -> bool:
    here = {"sys_platform": "win32", "platform_machine": "AMD64", "implementation_name": "cpython",
            "platform_python_implementation": "CPython", "python_version": "3.12", "python_full_version": "3.12.0",
            "os_name": "nt", "platform_system": "Windows"}  # fmt: skip
    return eval(marker, {"__builtins__": {}}, here)  # from our own lock file


def version(block: str) -> str:
    return re.search(r"==([^\s;\\]+)", block)[1]


def download_size(names: dict[str, str]) -> int:
    """Total size of the Windows files in uv.lock."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text("utf8"))
    total = 0
    for p in lock["package"]:
        if names.get(p["name"]) is None or version(names[p["name"]]) != p["version"]:
            continue
        fits = [
            w
            for w in p.get("wheels", [])
            if re.search(r"-(win_amd64|any)\.whl", w["url"])
            and re.search(r"-(cp312|py3|py2\.py3|cp3\d+-abi3)", w["url"])
        ]
        if not fits:
            continue
        best = next((w for w in fits if "cp312-win" in w["url"]), fits[0])
        size = best.get("size")
        if size is None:
            with urllib.request.urlopen(urllib.request.Request(best["url"], method="HEAD")) as r:
                size = int(r.headers["Content-Length"])
        total += size
    return total


def make_engine(engine: Path, core: dict[str, str]) -> None:
    site = engine / "Lib/site-packages"
    run("uv", "python", "install", "3.12")
    python = (
        Path(run("uv", "python", "find", "--managed-python", "--no-project", "3.12").strip())
        .resolve()
        .parent
    )
    skip = shutil.ignore_patterns("__pycache__")
    shutil.copytree(python, engine, ignore=skip)
    for part in NOT_FROM_PYTHON:
        path = engine / part
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    for dll in ("tcl86t.dll", "tk86t.dll", "_tkinter.pyd"):
        (engine / "DLLs" / dll).unlink(missing_ok=True)

    # The same PyTorch version, without the graphics card parts
    names = {n: b for n, b in core.items() if n not in NOT_IN_ENGINE and n != "torch"}
    listed = engine.parents[1] / "core.txt"
    listed.write_text("\n".join(names.values()), encoding="utf8")
    into = ("--target", site, "--python", engine / "python.exe", "--no-deps", "--link-mode", "copy")
    run("uv", "pip", "install", *into, "--require-hashes", "-r", listed)
    torch = version(core["torch"]).partition("+")[0]
    run("uv", "pip", "install", *into, "--index", CPU, f"torch=={torch}+cpu")
    # For compiling with PyTorch, MuJoCo's own unfinished viewer, tests, and hints for code editors
    tests = [p for name in ("numpy", "absl", "fsspec") for p in (site / name).rglob("tests")]
    for part in (
        "torch/include",
        "torch/bin",
        "torch/_inductor",
        "mujoco/experimental",
        "bin",
        *tests,
    ):
        shutil.rmtree(site / part, ignore_errors=True)
    for end in ("*.lib", "*.pyi", "*.h", "*.pdb"):
        for file in site.rglob(end):
            file.unlink()


def add_our_code(engine: Path) -> None:
    site = engine / "Lib/site-packages"
    for old in site.glob("robotlab*"):
        shutil.rmtree(old)
    into = ("--target", site, "--python", engine / "python.exe", "--no-deps", "--link-mode", "copy")
    run("uv", "pip", "install", *into, "--no-cache", ROOT)
    shutil.rmtree(site / "bin", ignore_errors=True)
    for file in site.glob("*/direct_url.json"):  # says where on this computer it was built
        file.unlink()
    for folder in list(engine.rglob("__pycache__")):
        shutil.rmtree(folder)


def make_training_list(files: Path, core: dict[str, str]) -> None:
    """Only what the engine doesn't already have in the same version."""
    train = requirements("--group", "train")
    there = {
        n
        for n, b in core.items()
        if n not in NOT_IN_ENGINE and n != "torch" and version(train[n]) == version(b)
    }
    needed = {n: b for n, b in train.items() if n not in there}
    lines = [re.sub(r" ;[^\\\n]*", "", b) for b in needed.values()]
    disk = 2_600_000_000  # measured after it is stored compressed
    text = f"# download {download_size(needed)} disk {disk}\n" + "\n".join(lines) + "\n"
    (files / "training.txt").write_text(text, encoding="utf8", newline="\n")
    print(f"  training: {len(needed)} packages, {download_size(needed) / 1e9:.2f} GB")


def webview(files: Path, work: Path) -> None:
    package = work / "webview2.zip"
    name = "microsoft.web.webview2"
    urllib.request.urlretrieve(
        f"https://api.nuget.org/v3-flatcontainer/{name}/{WEBVIEW}/{name}.{WEBVIEW}.nupkg", package
    )
    if hashlib.sha256(package.read_bytes()).hexdigest() != WEBVIEW_HASH:
        sys.exit("The WebView2 download isn't the expected file.")
    with zipfile.ZipFile(package) as z:
        for source in ("lib/net462/Microsoft.Web.WebView2.Core.dll", "lib/net462/Microsoft.Web.WebView2.WinForms.dll",
                       "runtimes/win-x64/native/WebView2Loader.dll"):  # fmt: skip
            (files / Path(source).name).write_bytes(z.read(source))
        (files / "LICENSES.txt").write_bytes(
            b"Robot Brain Lab includes free software. The licence of each Python package is in\r\n"
            b"engine\\Lib\\site-packages, in the folder ending in .dist-info, and Python's own in engine\\LICENSE.txt.\r\n"
            b"The robot models keep their licences in engine\\Lib\\site-packages\\robotlab\\robots.\r\n\r\n"
            b"Microsoft WebView2\r\n\r\n" + z.read("LICENSE.txt")
        )


def icon(path: Path) -> None:
    """The dog from the page's tab, drawn at every size Windows asks for."""
    from PIL import Image, ImageDraw

    k = 64
    big = Image.new("RGBA", (16 * k, 16 * k))
    d = ImageDraw.Draw(big)
    d.rounded_rectangle((0, 0, 16 * k - 1, 16 * k - 1), 3 * k, fill="#1f6153")
    for x, y, w, h in ((3, 6, 10, 3), (4, 9, 2, 4), (10, 9, 2, 4), (11, 4, 3, 3)):
        d.rectangle((x * k, y * k, (x + w) * k - 1, (y + h) * k - 1), fill="#f7b733")
    big.save(path, sizes=[(s, s) for s in (16, 20, 24, 32, 40, 48, 64, 128, 256)])


def compile_app(files: Path, work: Path) -> Path:
    exe, ico = work / "app.exe", work / "app.ico"
    icon(ico)
    run(CSC, "/nologo", "/target:winexe", "/platform:x64", "/optimize+", f"/out:{exe}", f"/win32icon:{ico}",
        f"/win32manifest:{HERE / 'app.manifest'}", "/r:Microsoft.CSharp.dll", "/r:System.Core.dll",
        *(f"/r:{files / f'Microsoft.Web.WebView2.{n}.dll'}" for n in ("Core", "WinForms")), HERE / "App.cs")  # fmt: skip
    return exe


def pack(files: Path, work: Path, name: str, chosen: list[Path]) -> Path:
    """Some of the files in a cabinet, a kind of archive that every Windows can open."""
    lines = [".OPTION EXPLICIT", f".Set CabinetNameTemplate={name}.cab", f'.Set DiskDirectoryTemplate="{work}"',
             ".Set MaxDiskSize=0", ".Set Cabinet=on", ".Set Compress=on", ".Set CompressionType=LZX",
             ".Set CompressionMemory=21", ".Set FolderSizeThreshold=0", f'.Set RptFileName="{work / name}.rpt"',
             f'.Set InfFileName="{work / name}.inf"', ".Set UniqueFiles=OFF"]  # fmt: skip
    # Similar files next to each other compress better
    for file in sorted(chosen, key=lambda f: (f.suffix, str(f))):
        lines.append(f'"{file}" "{file.relative_to(files)}"')
    ddf = work / f"{name}.ddf"
    ddf.write_text("\n".join(lines), encoding="mbcs")
    run("makecab.exe", "/V0", "/F", ddf, cwd=work)
    return work / f"{name}.cab"


def pack_all(files: Path, work: Path) -> list[Path]:
    """At the same time, and only what changed: the big packages are the same in most builds.

    Never one file alone in a cabinet: Windows' expand.exe then loses it without an error.
    """
    everything = [f for f in files.rglob("*") if f.is_file() and f.name != "files.txt"]
    listed = [f"{f.stat().st_size} {f.relative_to(files)}" for f in everything]
    (files / "files.txt").write_text("\n".join(listed), encoding="utf8")  # setup checks against it
    parts: dict[str, list[Path]] = {"ours": [], "torch": [], "packages": []}
    for file in (f for f in files.rglob("*") if f.is_file()):
        inside = file.relative_to(files)
        ours = inside.parts[0] != "engine" or any(p.startswith("robotlab") for p in inside.parts)
        parts["ours" if ours else "torch" if inside.match("torch/lib/*") else "packages"].append(
            file
        )
    with ThreadPoolExecutor() as pool:
        jobs = [
            pool.submit(pack, files, work, name, chosen)
            for name, chosen in parts.items()
            if name == "ours" or not (work / f"{name}.cab").exists()
        ]
        for job in jobs:
            job.result()
    return [work / f"{name}.cab" for name in parts]


def main() -> None:
    start = time.time()

    def say(text: str) -> None:
        print(f"{time.time() - start:5.0f} s  {text}", flush=True)

    work, files = WORK, WORK / "files"
    core = requirements("--no-group", "train")
    if "--same-packages" not in sys.argv or not (files / "engine/python.exe").exists():
        say("Packages")
        shutil.rmtree(work, ignore_errors=True)
        files.mkdir(parents=True)
        make_engine(files / "engine", core)
    OUT.mkdir(exist_ok=True)
    say("Our code")
    add_our_code(files / "engine")
    make_training_list(files, core)
    say("Window")
    webview(files, work)
    exe = compile_app(files, work)
    total = sum(f.stat().st_size for f in files.rglob("*") if f.is_file())
    say(f"Packing {total / 1e6:.0f} MB")
    cabinets = pack_all(files, work)
    setup = OUT / "Robot Brain Lab Setup.exe"
    with setup.open("wb") as out:
        out.write(exe.read_bytes())
        for cabinet in cabinets:
            with cabinet.open("rb") as f:
                shutil.copyfileobj(f, out, 1 << 20)
        lengths = [c.stat().st_size for c in cabinets]
        out.write(struct.pack(f"<{len(lengths) + 1}q", *lengths, len(lengths)) + b"RBLSETUP")
    say(f"Done: {setup.relative_to(ROOT)}, {setup.stat().st_size / 1e6:.0f} MB")
    print(json.dumps({"sha256": hashlib.sha256(setup.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
