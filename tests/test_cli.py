import socket
import time

from robotlab import cli
from robotlab.cli import main


def test_stand_runs_headless_and_reports_success(capsys):
    assert main(["stand", "--seconds", "2"]) == 0
    out = capsys.readouterr().out
    assert "Still standing" in out and "touching the ground 4 of 4" in out


def test_busy_port_gives_advice_instead_of_a_crash(capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert main(["serve", "--port", str(port), "--no-open"]) == 1
    assert f"--port {port + 1}" in capsys.readouterr().out


def test_eval_reports_failure_in_plain_words_and_exit_code(capsys, tmp_path):
    import torch

    from robotlab.learned import LearnedBrain, brain_from_actor

    lazy = {  # always answers zero: it just stands there
        "mlp.0.weight": torch.zeros(12, 48),
        "mlp.0.bias": torch.zeros(12),
        "obs_normalizer._mean": torch.zeros(1, 48),
        "obs_normalizer._std": torch.ones(1, 48),
    }
    LearnedBrain(brain_from_actor(lazy, robot="unitree_go1")).save(tmp_path / "lazy.pt")
    assert main(["eval", str(tmp_path / "lazy.pt")]) == 1
    out = capsys.readouterr().out
    assert "0 of 10" in out and "NOT PASSED" in out
    saved = (tmp_path / "lazy.walk-flat@1.json").read_text()
    assert '"successes": 0' in saved


def test_eval_of_a_missing_file_is_explained(capsys):
    assert main(["eval", "nope.pt"]) == 1
    assert "nope.pt" in capsys.readouterr().out


def test_torture_prints_a_score_and_saves_it(capsys, tmp_path):
    import shutil

    from robotlab.robots import load_robot

    shutil.copy(load_robot("unitree_go1").pretrained_path, tmp_path / "dog.pt")
    assert main(["torture", str(tmp_path / "dog.pt")]) == 0
    out = capsys.readouterr().out
    assert "out of 100" in out and "limp rear left" in out
    assert (tmp_path / "dog.torture@1.json").exists()


def test_a_free_port_is_known_at_once():
    """Windows takes 2 seconds to refuse a connection, and that made every start of the app slower."""
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert not cli._port_is_free(port)
    start = time.perf_counter()
    assert cli._port_is_free(port)
    assert time.perf_counter() - start < 0.5
