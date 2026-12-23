import json

import pytest

from robotlab.runs import ConfigError
from robotlab.study import MEASURES, Study, interval, run_study, summary, table


def test_the_shipped_study_is_fair():
    study = Study.load("configs/instinct-study.toml")
    by_name = {m.name: m.config for m in study.methods}
    assert by_name["instinct"] is None and len(study.seeds) >= 5
    a, b = by_name["learning"], by_name["hybrid"]
    assert b.instinct and not a.instinct
    for same in ("steps", "goals", "rhythm", "robots", "save_every", "sensors", "real_senses"):
        assert getattr(a, same) == getattr(b, same)


def test_interval_matches_a_textbook_example():
    mean, low, high = interval([1, 2, 3, 4, 5])
    assert mean == 3 and (low, high) == pytest.approx((1.0368, 4.9632), abs=1e-3)


def made(method, seed, steps, success=1.0):
    return {"method": method, "seed": seed, "steps_to_walk": steps, "success": success}


def test_summary_pairs_seeds_and_never_hides_failures():
    entries = [made("learning", s, x) for s, x in enumerate([10e6, 12e6, 11e6, None])]
    entries += [made("hybrid", s, x) for s, x in enumerate([3e6, 4e6, 3e6, 3e6])]
    done = {
        "settings": {"methods": {"learning": {}, "hybrid": {}}},
        "entries": {str(i): e for i, e in enumerate(entries)},
    }
    row = summary(done)[0]
    assert row["methods"]["learning"]["never"] == 1
    pair = row["pairs"][0]
    assert pair["seeds"] == 3 and pair["clearly_better"] == "hybrid"
    assert "never in 1 of 4" in table(done)
    same = summary(done)[1]["pairs"][0]
    assert same["clearly_better"] is None  # no difference is not a win


def test_a_tiny_study_runs_and_goes_on_where_it_was(tmp_path):
    pytest.importorskip("mjlab")
    (tmp_path / "s.toml").write_text(
        'name = "tiny"\nseeds = [0]\n[base]\nrobot = "rover"\nrobots = 4\nsteps = 96\n'
        '[methods.learning]\n[retrain]\ninjury = "any"\nsteps = 96\n'
    )
    study = Study.load(tmp_path / "s.toml")
    folder = tmp_path / "runs" / "studies"
    done = run_study(study, folder, "cpu", say=lambda _: None)
    entry = done["entries"]["learning/0"]
    known = set(MEASURES) - {"steps_to_walk", "recovery", "work_per_metre"}
    assert all(entry[m] is not None for m in known)
    again = run_study(study, folder, "cpu", say=lambda t: pytest.fail(t))
    assert json.dumps(again) == json.dumps(done)
    (tmp_path / "s.toml").write_text((tmp_path / "s.toml").read_text().replace("[0]", "[0, 1]"))
    with pytest.raises(ConfigError, match="new name"):
        run_study(Study.load(tmp_path / "s.toml"), folder, "cpu")


@pytest.mark.parametrize("kind", ["svg", "pdf"])
def test_curves_can_be_saved_for_a_paper(tmp_path, kind):
    from robotlab.plot import plot

    entries = {}
    for method in ("learning", "hybrid"):
        for seed in (0, 1, 2):
            run = tmp_path / f"{method}{seed}"
            run.mkdir()
            rows = [{"steps": s * 10**6, "speed": s / 10 + seed / 50} for s in range(1, 6)]
            (run / "tests.jsonl").write_text("\n".join(map(json.dumps, rows)))
            entries[f"{method}/{seed}"] = {
                "method": method,
                "seed": seed,
                "run": run.name,
                "curve": [],
            }
    (tmp_path / "results.json").write_text(json.dumps({"entries": entries}))
    plot([tmp_path], tmp_path / f"curves.{kind}")
    data = (tmp_path / f"curves.{kind}").read_bytes()
    assert len(data) > 5000 and data[:4] in (b"<?xm", b"%PDF")
