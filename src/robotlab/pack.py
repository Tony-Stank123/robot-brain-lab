"""The training parts of the Windows app: about 3 GB from NVIDIA and PyTorch that only training needs.

The app is small because it leaves them out. They are fetched once, when someone asks for them, into a
folder of their own that is put in front of the app's other packages. Every file must match the hash
in the list that came with the app.
"""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .doctor import driver_version

NEEDED_DRIVER = 580
LIST = "training.txt"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MISSING = "Training needs an extra download first. Open Train to get it."
_CHECK = "import torch, mjlab, rsl_rl; raise SystemExit(0 if torch.cuda.is_available() else 9)"


class PackError(RuntimeError):
    pass


def can_train() -> bool:
    return importlib.util.find_spec("mjlab") is not None


def sizes(text: str) -> tuple[int, int]:
    """Bytes to download and bytes on disk, from the first line of the list."""
    found = re.match(r"# download (\d+) disk (\d+)", text)
    return (int(found[1]), int(found[2])) if found else (0, 0)


def follow(lines: Iterable[str], total: int) -> Iterator[tuple[float, str]]:
    """Turn what pip prints into (share done, what it is doing)."""
    done, now, size = 0, 0, 0
    for line in lines:
        if m := re.match(r"Progress (\d+) of (\d+)", line):
            if int(m[2]) != size or int(m[1]) < now:
                done, size = done + size, int(m[2])
            now = int(m[1])
            yield min(1.0, (done + now) / total) if total else 0.0, "Downloading"
        elif line.startswith("Installing"):
            yield 1.0, "Unpacking"


class TrainingPack:
    def __init__(self, app: Path | None):
        self.app = app
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state, self._note, self._share, self._problem = "missing", "", 0.0, ""

    @classmethod
    def of_this_app(cls) -> "TrainingPack":
        folder = os.environ.get("ROBOTLAB_APP")
        return cls(Path(folder) if folder else None)

    def state(self) -> dict[str, Any]:
        if can_train():
            return {"state": "there"}
        download, disk = sizes(self._list()) if self.app else (0, 0)
        return {
            "state": self._state,
            "note": self._note,
            "share": self._share,
            "problem": self._problem or self._cannot(disk),
            "download_gb": round(download / 1e9, 1),
            "disk_gb": round(disk / 1e9, 1),
        }

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            if can_train() or self._state == "ready":
                return
            if problem := self._cannot(sizes(self._list())[1] if self.app else 0):
                raise PackError(problem)
            self._state, self._share, self._problem = "working", 0.0, ""
            self._note = "Starting"
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()

    # Details

    def _list(self) -> str:
        return (self.app / LIST).read_text(encoding="utf8")

    def _cannot(self, disk: int) -> str:
        if self.app is None:
            return "The training parts are missing. Install them with: uv sync"
        driver = driver_version()
        if driver is None:
            return "Training needs an NVIDIA graphics card, and none was found. Everything else works without one."
        if driver < NEEDED_DRIVER:
            return f"Update your NVIDIA driver first. You have version {driver} and training needs {NEEDED_DRIVER} or newer."
        if self._state != "missing":
            return ""
        room = shutil.disk_usage(self.app).free
        if room < 2 * disk:  # the download and the unpacked files are both there for a while
            return f"Free up some disk space first. {room / 1e9:.0f} GB is free, and this needs {2 * disk / 1e9:.0f} GB for a moment."
        return ""

    def _work(self) -> None:
        new, temporary = self.app / "training.new", self.app / "tmp"
        try:
            for folder in (new, temporary):
                shutil.rmtree(folder, ignore_errors=True)
            temporary.mkdir()
            self._download(new, temporary)
            self._note = "Checking that it works"
            self._check(new)
            self._note = "Making it smaller"
            tidy(new)
            (new / LIST).write_text(self._list(), encoding="utf8")  # which app version it is for
            shutil.rmtree(self.app / "training", ignore_errors=True)
            new.rename(self.app / "training")
            self._state, self._note = "ready", ""
            if os.name == "nt":  # thousands of small files take minutes, so nobody waits for them
                _compress(self.app / "training", "*.py")
        except (OSError, PackError) as e:
            self._state, self._note, self._problem = "failed", "", str(e)
            shutil.rmtree(new, ignore_errors=True)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    def _download(self, target: Path, temporary: Path) -> None:
        command = [
            *(sys.executable, "-m", "pip", "install", "--no-deps", "--require-hashes", "--no-cache-dir"),
            *("--only-binary", ":all:", "--no-compile", "--disable-pip-version-check", "--no-input"),
            *("--extra-index-url", "https://download.pytorch.org/whl/cu132"),
            *("--progress-bar", "raw", "--target", str(target), "-r", str(self.app / LIST)),
        ]  # fmt: skip
        env = os.environ | {"TEMP": str(temporary), "TMP": str(temporary), "PIP_CONFIG_FILE": "nul"}
        env["PYTHONUNBUFFERED"] = "1"
        last: list[str] = []

        def lines() -> Iterator[str]:
            for line in process.stdout:
                if not line.startswith("Progress"):
                    last[:] = [*last, line][-15:]
                yield line

        with subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            text=True, encoding="utf8", errors="replace", creationflags=NO_WINDOW,
        ) as process:  # fmt: skip
            for share, note in follow(lines(), sizes(self._list())[0]):
                self._share, self._note = share, note
        if process.returncode:
            print("".join(last), flush=True)  # for the log
            raise PackError(
                "The download didn't finish. Check your internet connection, then try again."
            )

    def _check(self, folder: Path) -> None:
        done = subprocess.run(
            [sys.executable, "-c", _CHECK], env=os.environ | {"PYTHONPATH": str(folder)}, check=False,
            capture_output=True, text=True, creationflags=NO_WINDOW, cwd=folder,
        )  # fmt: skip
        if done.returncode == 9:
            raise PackError(
                "PyTorch can't use this graphics card. Update your NVIDIA driver, then try again."
            )
        if done.returncode:
            print(done.stderr[-2000:], flush=True)
            raise PackError(
                "The training parts don't start on this computer. The log file has the details."
            )


def tidy(folder: Path) -> None:
    """Drop what is only for building PyTorch add-ons, then let Windows store the big files compressed."""
    for part in ("torch/include", "torch/bin", "bin"):
        shutil.rmtree(folder / part, ignore_errors=True)
    for file in (folder / "torch" / "lib").glob("*.lib"):
        file.unlink()
    if os.name == "nt":
        _compress(folder, "*.dll", "*.pyd", "*.exe").wait()


def _compress(folder: Path, *kinds: str) -> subprocess.Popen:
    """Files open as usual afterwards. Disks that can't do it say no, and that is fine."""
    return subprocess.Popen(
        ["compact.exe", "/c", "/s", "/a", "/i", "/q", "/exe:lzx", *kinds],
        cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=NO_WINDOW | getattr(subprocess, "IDLE_PRIORITY_CLASS" if kinds == ("*.py",) else "NORMAL_PRIORITY_CLASS", 0),
    )  # fmt: skip
