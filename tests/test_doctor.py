from types import SimpleNamespace

from robotlab import doctor


def test_the_name_of_the_card_is_asked_once(monkeypatch):
    """Every question wakes a sleeping graphics card, and costs a laptop its battery."""
    asked = []
    monkeypatch.setattr(doctor, "_known", None)
    monkeypatch.setattr(
        doctor.subprocess,
        "run",
        lambda *a, **k: asked.append(a) or SimpleNamespace(stdout="Some card, 5000\n"),
    )
    doctor.training_problems()
    assert [doctor.gpu_name(), doctor.gpu_name()] == ["Some card"] * 2
    assert len(asked) == 1
