"""Check that this computer can train, before trying."""

import os
import subprocess

GPU_MB_NEEDED = 2300  # measured with 4096 robots, plus a little room
RAM_MB_NEEDED = 3000

_known: str | None = None  # the card's name. It stays the same, and every question wakes the card


def find_problems(gpu: str | None, gpu_free_mb: int | None, ram_free_mb: int | None) -> list[str]:
    problems = []
    if gpu is None:
        problems.append("Training needs an NVIDIA graphics card, and none was found.")
    elif gpu_free_mb is not None and gpu_free_mb < GPU_MB_NEEDED:
        problems.append(
            f"The graphics card is busy: {gpu_free_mb / 1000:.1f} GB is free and training needs "
            f"about {GPU_MB_NEEDED / 1000:.1f} GB. Close games and other 3D programs first."
        )
    if ram_free_mb is not None and ram_free_mb < RAM_MB_NEEDED:
        problems.append(
            f"This computer is low on memory: {ram_free_mb / 1000:.1f} GB is free and training needs "
            f"about {RAM_MB_NEEDED / 1000:.0f} GB. Close some programs or browser tabs first."
        )
    return problems


def _gpu() -> tuple[str | None, int | None]:
    global _known
    try:
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
            creationflags=flags,
        ).stdout.splitlines()[0]
        name, free = out.rsplit(",", 1)
        _known = name.strip()
        return _known, int(free)
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None, None


def gpu_name() -> str | None:
    return _known or _gpu()[0]


def driver_version() -> int | None:
    """The first number of the NVIDIA driver version, or None without an NVIDIA card."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        ).stdout
        return int(out.split(".")[0])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _free_ram_mb() -> int | None:
    if os.name != "nt":
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2**20
    import ctypes

    class Memory(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "free", "tp", "fp", "tv", "fv", "ev")
        ]

    m = Memory(size=ctypes.sizeof(Memory))
    return m.free // 2**20 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else None


def training_problems() -> list[str]:
    return find_problems(*_gpu(), _free_ram_mb())
