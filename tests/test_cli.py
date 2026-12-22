import socket

from robotlab.cli import main


def test_stand_runs_headless_and_reports_success(capsys):
    assert main(["stand", "--seconds", "2"]) == 0
    out = capsys.readouterr().out
    assert "Still standing" in out and "feet down 4 of 4" in out


def test_busy_port_gives_advice_instead_of_a_crash(capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert main(["serve", "--port", str(port), "--no-open"]) == 1
    assert f"--port {port + 1}" in capsys.readouterr().out
