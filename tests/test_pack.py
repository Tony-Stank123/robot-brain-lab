"""The Windows app's optional training parts, without downloading them."""

import shutil
import subprocess
import sys
import time

import pytest

from robotlab import jobs, pack
from robotlab.pack import PackError, TrainingPack, follow, sizes


@pytest.fixture
def app(tmp_path, monkeypatch):
    (tmp_path / "training.txt").write_text("# download 1000 disk 2000\ntorch==1\n")
    monkeypatch.setattr(pack, "can_train", lambda: False)
    monkeypatch.setattr(pack, "driver_version", lambda: 591)
    return tmp_path


def finished(p: TrainingPack) -> dict:
    p._thread.join(20)
    return p.state()


def test_sizes_come_from_the_list():
    assert sizes("# download 12 disk 34\nabc") == (12, 34)
    assert sizes("abc") == (0, 0)


def test_progress_adds_up_over_several_files():
    lines = ["Collecting a", "Progress 50 of 100", "Progress 100 of 100", "Progress 0 of 300"]
    lines += ["Progress 300 of 300", "Installing collected packages: a, b"]
    shares = [s for s, _ in follow(lines, 400)]
    assert shares == [0.125, 0.25, 0.25, 1.0, 1.0]
    assert [n for _, n in follow(lines, 400)][-1] == "Unpacking"


def test_two_files_of_the_same_size_both_count():
    lines = ["Progress 100 of 100", "Progress 10 of 100", "Progress 100 of 100"]
    assert [s for s, _ in follow(lines, 200)] == [0.5, 0.55, 1.0]


@pytest.mark.parametrize(
    ("driver", "words"), [(None, "NVIDIA graphics card"), (550, "Update your")]
)
def test_says_so_before_downloading_when_it_could_never_work(app, monkeypatch, driver, words):
    monkeypatch.setattr(pack, "driver_version", lambda: driver)
    p = TrainingPack(app)
    assert words in p.state()["problem"]
    with pytest.raises(PackError, match=words):
        p.start()


def test_says_so_when_the_disk_is_too_full(app, monkeypatch):
    monkeypatch.setattr(pack.shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(9, 9, 3999))
    with pytest.raises(PackError, match="disk space"):
        TrainingPack(app).start()


def test_parts_only_appear_once_they_are_complete(app, monkeypatch):
    def download(self, target, temporary):
        assert temporary.exists() and not (app / "training").exists()
        (target / "torch" / "include").mkdir(parents=True)
        (target / "torch" / "code.py").write_text("1")

    monkeypatch.setattr(TrainingPack, "_download", download)
    monkeypatch.setattr(TrainingPack, "_check", lambda self, folder: None)
    p = TrainingPack(app)
    p.start()
    assert finished(p)["state"] == "ready"
    assert (app / "training" / "torch" / "code.py").exists()
    assert (app / "training" / "training.txt").read_text() == (app / "training.txt").read_text()
    assert not (app / "training" / "torch" / "include").exists()
    assert sorted(f.name for f in app.iterdir()) == ["training", "training.txt"]


def test_a_failed_download_leaves_nothing_and_can_be_tried_again(app, monkeypatch):
    real = subprocess.Popen

    def broken_pip(command, **options):
        return real([sys.executable, "-c", "print('no internet'); raise SystemExit(1)"], **options)

    monkeypatch.setattr(pack.subprocess, "Popen", broken_pip)
    p = TrainingPack(app)
    p.start()
    state = finished(p)
    assert state["state"] == "failed" and "internet" in state["problem"]
    assert [f.name for f in app.iterdir()] == ["training.txt"]
    p.start()
    assert finished(p)["state"] == "failed"


def test_training_is_refused_without_the_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "can_train", lambda: False)
    with pytest.raises(RuntimeError, match="extra download"):
        jobs.TrainingJobs(tmp_path)._check_free()


def test_the_engine_stops_when_its_window_closes(tmp_path):
    """The window deletes a file. The engine must then stop by itself, without an error."""
    file = tmp_path / "running"
    file.touch()
    command = [sys.executable, "-m", "robotlab.cli", "serve", "--no-open", "--port", "8791"]
    process = subprocess.Popen([*command, "--until-gone", str(file)], cwd=tmp_path)
    try:
        time.sleep(1)
        assert process.poll() is None
        file.unlink()
        assert process.wait(40) == 0
    finally:
        process.kill()
