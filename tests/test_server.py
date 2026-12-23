import io
import json
import shutil
import threading
import time
import zipfile

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from robotlab import designs, server
from robotlab.blocks import starter
from robotlab.jobs import EXAMPLES
from robotlab.play import PlaySession
from robotlab.server import create_app
from robotlab.view import unpack_frame

BASE = "http://127.0.0.1:8000"
LIVE = "ws://127.0.0.1:8000/ws/view"  # in full, or the test client calls itself "testserver"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    server.WORLDS = tmp_path_factory.mktemp("worlds")
    designs.BRAINS = tmp_path_factory.mktemp("brains")
    designs.SENSORS = tmp_path_factory.mktemp("sensors")
    designs.REWARDS = tmp_path_factory.mktemp("rewards")
    web = tmp_path_factory.mktemp("web")
    (web / "index.html").write_text("<title>Robot Brain Lab</title>")
    return create_app(port=8000, web_dir=web, runs_dir=tmp_path_factory.mktemp("runs"))


@pytest.fixture(scope="module")
def client(app):
    with TestClient(app, base_url=BASE) as c:
        c.get("/")  # opening the page sets the session cookie
        yield c


def test_page_opens(client):
    assert "Robot Brain Lab" in client.get("/").text


def test_the_licences_of_the_page_can_be_read(tmp_path):
    (tmp_path / "NOTICES.txt").write_text("three 0.188.0 – MIT", encoding="utf8")
    with TestClient(create_app(port=8000, web_dir=tmp_path), base_url=BASE) as c:
        answer = c.get("/NOTICES.txt")
        assert answer.status_code == 200 and answer.text == "three 0.188.0 – MIT"
        assert answer.headers["content-type"].startswith("text/plain")


def test_scene_and_mesh(client):
    scene = client.get("/api/scene").json()
    assert scene["robot"]["name"] == "Unitree Go1"
    mesh = client.get(f"/api/mesh/{scene['parts'][0]['mesh']}")
    assert mesh.status_code == 200 and len(mesh.content) % 72 == 0
    assert client.get("/api/mesh/999").status_code == 404


def test_api_without_the_cookie_is_refused(app):
    assert TestClient(app, base_url=BASE).get("/api/scene").status_code == 403


def test_wrong_host_name_is_refused(client):
    """Stops DNS rebinding: a website pointing its own name at 127.0.0.1."""
    assert client.get("/", headers={"host": "evil.example:8000"}).status_code == 403


def close_code(client, headers):
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect(LIVE, headers=headers),
    ):
        pass
    return refused.value.code


def test_other_websites_cannot_connect(client):
    assert close_code(client, {"origin": "https://evil.example"}) == 1008


def test_socket_without_the_cookie_is_refused(app):
    assert close_code(TestClient(app, base_url=BASE), {"origin": BASE}) == 1008


def receive(ws, kind):
    for _ in range(500):
        message = ws.receive()
        if message.get(kind) is not None:
            return message[kind]
    raise AssertionError(f"no {kind} message")


def connect(client):
    return client.websocket_connect(LIVE, headers={"origin": BASE})


def test_live_frames_move_forward_in_time(client):
    with connect(client) as ws:
        a, b = (unpack_frame(receive(ws, "bytes")) for _ in range(2))
        assert b["seq"] > a["seq"]


def test_every_frame_arrives_at_50_per_second(client):
    """Short sleeps are rounded up on Windows, which once dropped a third of the frames."""
    with connect(client) as ws:
        frames = [unpack_frame(receive(ws, "bytes")) for _ in range(100)]
    skipped = frames[-1]["seq"] - frames[0]["seq"] + 1 - len(frames)
    assert skipped <= 5


def test_pause_command_reaches_the_simulation(client):
    with connect(client) as ws:
        ws.send_text(json.dumps({"command": "pause"}))
        for _ in range(50):
            if json.loads(receive(ws, "text"))["paused"]:
                break
        else:
            raise AssertionError("never paused")
        ws.send_text(json.dumps({"command": "resume"}))


def test_bad_message_does_not_break_the_connection(client):
    with connect(client) as ws:
        ws.send_text("not json")
        ws.send_text(json.dumps({"command": "explode"}))
        assert receive(ws, "text")


def test_missing_web_build_explains_what_to_do(tmp_path):
    with TestClient(create_app(port=8000, web_dir=tmp_path / "none"), base_url=BASE) as c:
        r = c.get("/")
        assert r.status_code == 503 and "npm run build" in r.text


def test_opens_with_the_pretrained_dog_walking(client):
    with connect(client) as ws:
        for _ in range(100):
            status = json.loads(receive(ws, "text"))
            if status["state"] == "walking":
                break
        assert status["brain"]["id"] == "walker" and "Pre-trained" in status["brain"]["label"]


def test_steering_and_brain_choice_over_the_socket(client):
    with connect(client) as ws:
        ws.send_text(json.dumps({"steer": [0, 0, 0.5]}))
        ws.send_text(json.dumps({"brain": "stand"}))
        ws.send_text(json.dumps({"brain": "../../secret"}))  # ignored
        ws.send_text(json.dumps({"steer": "fast"}))  # ignored
        for _ in range(100):
            status = json.loads(receive(ws, "text"))
            if (
                status["brain"]
                and status["brain"]["id"] == "stand"
                and status["asked"] == [0, 0, 0.5]
            ):
                return
    raise AssertionError(status)


def test_goals_describe_their_own_sliders(client):
    goals = client.get("/api/goals").json()["goals"]
    assert {"name", "plain", "help", "technical", "min", "max", "step", "default"} <= goals[
        0
    ].keys()


def test_training_with_bad_settings_is_explained(client):
    r = client.post("/api/runs", json={"goals": {"obey": 99}, "steps": 5_000_000})
    assert r.status_code == 422 and "obey" in r.json()["detail"]
    r = client.post("/api/runs", json={"robots": 10**9})
    assert r.status_code == 422


def test_runs_list_and_missing_run(client):
    assert [r["id"] for r in client.get("/api/runs").json()] == [
        "example-flag",
        "example-walk",
    ]
    assert client.get("/api/runs/nope").status_code == 404
    assert client.post("/api/runs/nope/continue").status_code == 404


def test_other_websites_cannot_start_training(client):
    r = client.post("/api/runs", json={}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403


def test_machines_are_listed_with_what_can_break(client):
    machines = {m["id"]: m for m in client.get("/api/machines").json()}
    assert machines["unitree_go1"]["limbs"][0] == "front right"
    assert machines["drone"]["kind"] == "rotors"


def test_worlds_can_be_built_saved_and_refused(client):
    assert "obstacles" in client.get("/api/worlds").json()["presets"]
    before = client.get("/api/scene").json()["version"]
    ball = {"objects": [{"kind": "ball", "x": 1, "y": 0, "movable": True}]}
    assert client.post("/api/world", json=ball).status_code == 202
    scene = client.get("/api/scene").json()
    assert scene["version"] > before and scene["bodies"][-1] == "object0"
    assert client.post("/api/worlds/My world", json=ball).status_code == 201
    assert client.get("/api/worlds").json()["saved"]["My world"]["objects"][0]["kind"] == "ball"
    bad = client.post("/api/world", json={"objects": [{"kind": "dragon", "x": 0, "y": 0}]})
    assert bad.status_code == 422 and "dragon" in bad.json()["detail"]
    assert client.post("/api/worlds/..%2Fescape", json=ball).status_code in (404, 422)
    client.post("/api/world", json={})


def test_torture_test_runs_and_is_remembered(client, app):
    import time

    assert client.post("/api/torture", json={"brains": ["nope/1"]}).status_code == 404
    assert client.post("/api/torture", json={"brains": ["walker"]}).status_code == 202
    end = time.monotonic() + 60
    while (state := client.get("/api/torture").json())["running"]:
        assert time.monotonic() < end
        time.sleep(0.2)
    assert 0 < state["results"]["unitree_go1:walker"]["score"] < 100


def wait_until(condition, seconds=20):
    import time

    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end
        time.sleep(0.05)


def test_blocks_can_be_drawn_shown_as_code_saved_and_run(client, app):
    editor = client.get("/api/editor").json()
    assert "trot" in editor["blocks"] and "fly" not in editor["blocks"]
    design = {"robot": "unitree_go1", "kind": "blocks", "blocks": editor["starter"]}
    code = client.post("/api/code", json=design | {"name": "x"}).json()["code"]
    assert "def act_all" in code
    assert client.put("/api/designs/My trot", json=design).json() == {"problem": None}
    ids = [b["id"] for b in client.get("/api/brains").json()]
    assert "design:My trot" in ids
    with client.websocket_connect(LIVE) as ws:
        ws.send_text('{"brain": "design:My trot"}')
        status = {}
        for _ in range(400):
            message = ws.receive()
            if message.get("text"):
                status = json.loads(message["text"])
                if (status.get("brain") or {}).get("label") == "My trot":
                    break
        assert status["brain"]["label"] == "My trot"
        ws.send_text('{"brain": "walker"}')


def test_a_wrong_drawing_names_the_block(client):
    editor = client.get("/api/editor").json()
    blocks = editor["starter"] | {"links": [{"from": "gone", "to": "move", "port": "forward"}]}
    design = {"robot": "unitree_go1", "kind": "blocks", "blocks": blocks, "name": "x"}
    answer = client.post("/api/code", json=design)
    assert answer.status_code == 422 and "gone" in answer.json()["detail"]


def test_code_is_tried_out_somewhere_safe_and_mistakes_come_back(client):
    design = {"robot": "unitree_go1", "kind": "code", "code": "def act(senses, memory):\n    oops"}
    problem = client.put("/api/designs/oops", json=design).json()["problem"]
    assert "Line 2" in problem["message"]
    assert client.get("/api/designs/oops").json()["code"] == design["code"]  # kept anyway
    text = "NAMES = ['one']\ndef read(world):\n    return world.gravity[:, :1]"
    assert client.put("/api/sensors/mine", json={"text": text}).json() == {"problem": None}
    assert "mine.0" in client.get("/api/editor").json()["senses"]
    assert client.delete("/api/designs/oops").status_code == 204
    assert client.get("/api/designs/oops").status_code == 404


def test_brains_can_be_exported_and_imported(client):
    from robotlab.robots import load_robot

    data = client.get("/api/export/walker").content
    assert data == load_robot("unitree_go1").pretrained_path.read_bytes()
    new = client.post("/api/import?name=friend", content=data).json()
    assert new == {"id": "file:friend", "robot": "unitree_go1", "code": False}
    assert client.post("/api/import?name=friend", content=data).status_code == 409
    assert client.post("/api/import?name=bad", content=b"nonsense").status_code == 422
    assert "file:friend" in [b["id"] for b in client.get("/api/brains").json()]
    code = {"robot": "rover", "kind": "code", "code": "import os", "name": "x"}
    assert client.post("/api/import?name=code", content=json.dumps(code)).json()["code"] is True


def test_an_endless_loop_is_stopped():
    from robotlab.workbench import try_out

    design = {"name": "x", "robot": "rover", "kind": "code", "sensors": {}}
    _, problem = try_out("brain", design | {"code": "while True:\n    pass"}, seconds=8)
    assert "never ends" in problem["message"]


def test_a_hybrid_with_sensors_and_an_injury_can_be_asked_for(client, monkeypatch):
    from robotlab import jobs

    asked = []
    monkeypatch.setattr(
        jobs.TrainingJobs, "start", lambda self, config: asked.append(config) or "x"
    )
    editor = client.get("/api/editor").json()
    design = {"robot": "unitree_go1", "kind": "blocks", "blocks": editor["starter"]}
    client.put("/api/designs/base", json=design)
    what = {
        "instinct": "base",
        "sensors": ["radar"],
        "injury": "any",
        "rhythm": 2,
        "real_senses": True,
    }
    assert client.post("/api/runs", json=what).status_code == 201
    config = asked[0]
    assert "act_all" in config.instinct["code"] and "def read" in config.sensors["radar"]
    assert config.injury == "any" and config.real_senses
    slow = {
        "robot": "unitree_go1",
        "kind": "code",
        "code": "def act(senses, memory):\n    return [0] * 12",
    }
    client.put("/api/designs/slow", json=slow)
    refused = client.post("/api/runs", json={"instinct": "slow"})
    assert refused.status_code == 422 and "one robot at a time" in refused.json()["detail"]
    assert client.post("/api/runs", json={"start_from": "gone"}).status_code == 404


def test_only_goals_that_fit_the_machine_are_offered(client, app):
    names = [g["name"] for g in client.get("/api/goals").json()["goals"]]
    assert "high_steps" in names


def test_a_pack_for_a_real_robot_can_be_downloaded(client):
    import io
    import zipfile

    editor = client.get("/api/editor").json()
    code = "def act(senses, memory):\n    return [0] * 12"
    client.put("/api/designs/still", json={"robot": editor["robot"], "kind": "code", "code": code})
    answer = client.get("/api/deploy/design:still")
    names = zipfile.ZipFile(io.BytesIO(answer.content)).namelist()
    assert {"README.md", "deploy.json", "run_on_robot.py", "experience.npz"} <= {
        n.split("/")[1] for n in names
    }
    assert client.get("/api/deploy/stand").status_code == 404
    assert client.get("/api/deploy/nothing/brain.pt").status_code == 404


def test_the_lab_starts_runs_with_everything_open(client, monkeypatch):
    from robotlab import jobs

    asked = []
    monkeypatch.setattr(
        jobs.TrainingJobs, "start", lambda self, config: asked.append(config) or "x"
    )
    what = {"rewards": ["stay level"], "world": "ice", "expert": {"ppo.algorithm.gamma": 0.98}}
    assert client.post("/api/lab/runs", json=what).status_code == 201
    assert "def reward" in asked[0].rewards["stay level"] and asked[0].world["objects"]
    for wrong in ({"colour": 1}, {"steps": "many"}, {"rewards": ["nothing"]}, {"world": "nowhere"}):
        assert client.post("/api/lab/runs", json=wrong).status_code == 422, wrong


def test_rewards_are_tried_out_when_saved(client):
    text = "WEIGHT = 1.0\ndef reward(world):\n    return world.gravity.mean().expand(len(world.gravity))"
    problem = client.put("/api/lab/rewards/mixed", json={"text": text}).json()["problem"]
    assert "mixes robots up" in problem["message"]
    assert "mixed" in client.get("/api/lab/rewards").json()
    good = client.get("/api/lab/rewards/stay level").json()
    assert client.put("/api/lab/rewards/mine", json=good).json() == {"problem": None}
    assert client.get("/api/lab/studies").json() == []


def test_every_brain_can_be_read_as_code(client):
    files = client.get("/api/program/walker").json()["files"]
    assert [f["name"] for f in files] == ["train.py", "brain.py", "watch.py"]
    assert all(f["about"] and f["text"] for f in files)
    assert client.get("/api/program/stand").status_code == 404
    assert client.get("/api/program/design:nobody").status_code == 404


def test_a_brain_is_described_without_running_it(client):
    about = client.get("/api/brain/walker").json()
    assert about["kind"] == "network" and about["layers"] == [48, 512, 256, 128, 12]
    assert about["numbers"] == 190_860 and about["steps"] == 30_081_024
    assert ["What you ask for", 3] in about["senses"]
    assert client.get("/api/brain/stand").json()["kind"] == "rest"


def test_a_project_can_be_downloaded_with_a_picture(client):
    picture = b"\xff\xd8\xff" + b"0" * 100
    answer = client.post("/api/project/walker?title=My dog", content=picture)
    assert answer.status_code == 200, answer.text
    assert 'filename="My-dog.zip"' in answer.headers["content-disposition"]
    files = zipfile.ZipFile(io.BytesIO(answer.content))
    names = {n.split("/", 1)[1] for n in files.namelist()}
    assert {"README.md", "brain.py", "train.py", "picture.jpg", "robot/robot.xml"} <= names
    readme = files.read("my-dog/README.md").decode()
    assert readme.startswith("# My dog") and "picture.jpg" in readme
    assert client.post("/api/project/walker", content=b"<script>").status_code == 422


def test_a_drawing_can_practise_by_itself(client):
    editor = client.get("/api/editor").json()
    design = {"name": "x", "robot": "unitree_go1", "kind": "blocks", "blocks": editor["starter"]}
    assert client.get("/api/tune").json()["state"] == "idle"
    assert client.post("/api/tune?tries=2", json=design).status_code == 202
    assert client.post("/api/tune?tries=2", json=design).status_code == 409  # one at a time
    for _ in range(400):
        now = client.get("/api/tune").json()
        if now["state"] != "running":
            break
        time.sleep(0.1)
    assert now["state"] == "done" and len(now["tries"]) == 3 and now["blocks"]["nodes"]
    code = {"name": "x", "robot": "unitree_go1", "kind": "code", "code": "def act(s, m): return []"}
    assert client.post("/api/tune", json=code).status_code == 422
    assert client.delete("/api/tune").status_code == 204


def test_a_reward_can_be_judged(client):
    text = "WEIGHT = 1.0\n\ndef reward(world):\n    return -world.body_velocity[:, 0].abs()\n"
    verdict = client.post("/api/lab/judge", json={"name": "still", "text": text}).json()
    assert verdict["problem"] is None and verdict["good"] is False and len(verdict["rows"]) == 5
    broken = client.post("/api/lab/judge", json={"name": "still", "text": "x"}).json()
    assert broken["problem"]


def test_progress_is_kept_in_a_file(client, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "PROGRESS", tmp_path / "progress.json")
    assert client.get("/api/progress").json() == {}
    assert client.put("/api/progress", json={"done": ["steer"]}).status_code == 204
    assert client.get("/api/progress").json() == {"done": ["steer"]}
    assert client.put("/api/progress", json={"x": "y" * 100_000}).status_code == 413
    (tmp_path / "progress.json").write_text("{broken")
    assert client.get("/api/progress").json() == {}


def test_about_says_what_is_installed(client, monkeypatch):
    about = client.get("/api/about").json()
    assert about["version"] and about["packages"]["mujoco"] == "3.11.0"
    opened = []
    monkeypatch.setattr(server, "open_folder", opened.append)
    assert client.post("/api/folder").status_code == 204 and len(opened) == 1


def test_an_example_run_comes_with_the_app(client):
    runs = client.get("/api/runs").json()
    assert runs[-1]["id"] == "example-walk" and runs[-1]["example"]
    assert client.delete("/api/runs/example-walk").status_code == 409
    assert client.delete("/api/runs/nothing").status_code == 404


def test_a_computer_without_an_nvidia_card_is_told_apart(client, monkeypatch):
    monkeypatch.setattr("robotlab.server.training_problems", lambda: ["No card."])
    monkeypatch.setattr("robotlab.server.gpu_name", lambda: None)
    assert client.get("/api/computer").json() == {"problems": ["No card."], "can_train": False}
    monkeypatch.setattr("robotlab.server.gpu_name", lambda: "Some card")
    assert client.get("/api/computer").json()["can_train"] is True


def test_the_example_run_is_not_called_yours(client):
    assert not any(b["id"].startswith("example-") for b in client.get("/api/brains").json())
    with connect(client) as ws:
        ws.send_text('{"brain": "example-walk/5013504"}')
        brain = {}
        for _ in range(400):
            message = ws.receive()
            brain = (
                (json.loads(message["text"]).get("brain") or {}) if message.get("text") else brain
            )
            if brain.get("id", "").startswith("example-"):
                break
    assert brain["label"] == "Example, 5.0 million steps"


def test_a_torture_score_says_when_the_brain_has_changed_since(tmp_path, monkeypatch):
    """Or someone would believe that their newest numbers earned an old score."""
    monkeypatch.setattr(designs, "BRAINS", tmp_path / "brains")
    drawing = starter("unitree_go1")
    design = {"name": "Tested", "robot": "unitree_go1", "kind": "blocks", "blocks": drawing}
    designs.save_design(design, designs.BRAINS)
    tested = {"score": 35, "groups": []}
    (tmp_path / "torture.json").write_text(json.dumps({"unitree_go1:design:Tested": tested}))
    (tmp_path / "index.html").write_text("<title>Robot Brain Lab</title>")
    app = create_app(port=8000, web_dir=tmp_path, runs_dir=tmp_path)
    with TestClient(app, base_url=BASE) as client:
        client.get("/")

        def result():
            results = client.get("/api/torture").json()["results"]
            return results.get("unitree_go1:design:Tested")

        drawing["nodes"][0]["x"] = 999  # moved on the canvas, which changes nothing it does
        client.put("/api/designs/Tested", json=design)
        assert result() == tested

        trot = next(n for n in drawing["nodes"] if n["kind"] == "trot")
        trot["settings"] = trot.get("settings", {}) | {"speed": 2.5}
        assert client.put("/api/designs/Tested", json=design).json() == {"problem": None}
        assert result() == tested | {"changed": True}

        client.delete("/api/designs/Tested")
        assert result() is None


def test_a_brain_says_where_it_was_trained(tmp_path, monkeypatch):
    monkeypatch.setattr(designs, "BRAINS", tmp_path / "brains")
    shutil.copytree(EXAMPLES / "example-walk", tmp_path / "runs/mine")
    app = create_app(port=8000, web_dir=tmp_path, runs_dir=tmp_path / "runs")
    (tmp_path / "index.html").write_text("<title>Robot Brain Lab</title>")
    with TestClient(app, base_url=BASE) as client:
        client.get("/")
        client.post("/api/import?name=friend", content=client.get("/api/export/walker").content)
        places = {
            "walker": "app",
            "example-walk/5013504": "example",
            "mine/5013504": "here",
            "file:friend": "file",
        }
        assert {id: client.get(f"/api/brain/{id}").json()["origin"] for id in places} == places


def test_the_simulation_can_start_before_the_page(tmp_path):
    """Loading takes seconds, so the app starts the robot first and the rest at the same time."""
    session = PlaySession("unitree_go1")
    session.start()
    early = session.process
    app = create_app(port=8000, web_dir=tmp_path, runs_dir=tmp_path, session=session)
    with TestClient(app, base_url=BASE):
        assert session.process is early
    assert not early.is_alive()


def test_closing_the_app_ends_an_export_that_is_still_running(tmp_path):
    with TestClient(create_app(port=8000, web_dir=tmp_path), base_url=BASE) as c:
        c.get("/")
        export = threading.Thread(target=c.get, args=["/api/deploy/walker"])
        export.start()
        time.sleep(1.5)  # the other program has started, but can't have finished
        closing = time.monotonic()
    # Python itself waits for every one of these before the program ends
    for thread in threading.enumerate():
        if thread is not threading.current_thread() and not thread.daemon:
            thread.join(20)
    assert time.monotonic() - closing < 3


FLAG_WORLD = {"objects": [], "flag": [3.0, 0.5]}


def flag_brain(path):
    """The pre-trained walker, saved as a brain that heads for a flag."""
    import torch

    from robotlab.learned import graft, read_brain
    from robotlab.robots import load_robot
    from robotlab.runs import FLAG_SENSES

    robot = load_robot("unitree_go1")
    brain = graft(read_brain(robot.pretrained_path), robot.senses | {"flag": 3, "feelers": 16})
    brain["extras"] = {"sensors": FLAG_SENSES}
    brain["info"] = {"robot": "unitree_go1", "task": "flag", "world": FLAG_WORLD, "steps": 1}
    torch.save(brain, path)


def on_show(ws):
    return (json.loads(receive(ws, "text"))["brain"] or {}).get("id")


def test_the_way_to_the_flag_is_measured_for_the_machine_on_show(client, app):
    client.post("/api/machine/unitree_go1")
    client.post("/api/world", json={"objects": []})
    assert client.get("/api/way").json() == {"flag": None}
    client.post("/api/world", json=FLAG_WORLD)
    way = client.get("/api/way").json()
    assert way["flag"] == [3.0, 0.5] and way["reachable"]
    assert 3.0 < way["length"] < 3.4 and way["seconds"] >= 10
    assert client.get("/api/scene").json()["flag"] == [3.0, 0.5, 0.0]
    refused = client.post("/api/world", json={"flag": [0.1, 0]})
    assert refused.status_code == 422 and "metres" in refused.json()["detail"]
    client.post("/api/world", json={"objects": []})


def test_choosing_a_flag_brain_brings_its_course(client, app):
    client.post("/api/world", json={"objects": []})
    flag_brain(designs.BRAINS / "racer.pt")
    try:
        brains = {b["id"]: b for b in client.get("/api/brains").json()}
        assert brains["file:racer"]["task"] == "flag"
        with connect(client) as ws:
            ws.send_text(json.dumps({"brain": "file:racer"}))
            wait_until(lambda: on_show(ws) == "file:racer", 30)
            flag = json.loads(receive(ws, "text"))["flag"]
            assert flag["seeks"] and flag["allowed"] >= 10
            assert client.get("/api/worlds").json()["now"]["flag"] == [3.0, 0.5]
            client.post("/api/world", json={"flag": [5.0, 0.0]})  # your own flag stays
            ws.send_text(json.dumps({"brain": "file:racer"}))
            time.sleep(0.5)
            assert client.get("/api/worlds").json()["now"]["flag"] == [5.0, 0.0]
            ws.send_text(json.dumps({"brain": "walker"}))
            wait_until(lambda: on_show(ws) == "walker", 30)
    finally:
        (designs.BRAINS / "racer.pt").unlink()
        client.post("/api/world", json={"objects": []})


def test_flag_training_can_be_asked_for(client, monkeypatch):
    from robotlab.jobs import TrainingJobs

    asked = []
    monkeypatch.setattr(TrainingJobs, "start", lambda self, config: asked.append(config) or "a")
    new = {"task": "flag", "world": FLAG_WORLD, "start_from": "walker", "goals": {"hurry": 2}}
    assert client.post("/api/runs", json=new).status_code == 201
    assert asked[0].task == "flag" and asked[0].start_from == "walker"
    assert asked[0].goals["hurry"] == 2 and "feelers" in asked[0].sensors
    refused = client.post("/api/runs", json={"task": "flag"})
    assert refused.status_code == 422 and "flag" in refused.json()["detail"]
    goals = {g["name"]: g["task"] for g in client.get("/api/goals").json()["goals"]}
    assert goals["obey"] == "steer" and goals["hurry"] == "flag" and goals["smooth"] == ""


def test_the_torture_test_says_that_a_flag_brain_has_its_own_test(client):
    flag_brain(designs.BRAINS / "racer.pt")
    try:
        answer = client.post("/api/torture", json={"brains": ["file:racer"]})
        assert answer.status_code == 422 and "flag" in answer.json()["detail"]
    finally:
        (designs.BRAINS / "racer.pt").unlink()


# Bringing in a machine


def parcel(files):
    names = json.dumps([[n, len(d)] for n, d in files.items()]).encode()
    return len(names).to_bytes(4, "little") + names + b"".join(files.values())


def test_bringing_in_a_machine(tmp_path, monkeypatch):
    from test_importer import cart

    monkeypatch.chdir(tmp_path)
    (tmp_path / "index.html").write_text("page")
    app = create_app(port=8000, web_dir=tmp_path, runs_dir=tmp_path / "runs")
    with TestClient(app, base_url=BASE) as client:
        client.get("/")
        found = client.post("/api/machines", content=parcel({"cart.urdf": cart()}))
        assert found.status_code == 201, found.text
        id = found.json()["id"]
        assert (tmp_path / "machines" / id / "machine.toml").exists()

        def now():
            return next(m for m in client.get("/api/machines").json() if m["id"] == id)

        assert now()["imported"] and now()["kind"] == "wheels" and now()["notes"]
        assert now()["settings"]["front"] == 0
        with connect(client) as ws:
            wait_until(lambda: json.loads(receive(ws, "text")).get("robot") == id, 30)

        changed = client.post(f"/api/machines/{id}", json={"name": "Digger", "strength": 2})
        assert changed.json()["id"] == id and now()["name"] == "Digger"
        assert client.post("/api/machines/other", json={}).status_code == 409

        assert client.delete("/api/machine/rover").status_code == 409
        assert client.delete("/api/machine/nothing").status_code in (404, 422)
        assert client.delete(f"/api/machine/{id}").status_code == 204
        assert not (tmp_path / "machines" / id).exists()
        with connect(client) as ws:
            wait_until(lambda: json.loads(receive(ws, "text")).get("robot") == "unitree_go1", 30)


def test_a_bad_machine_is_explained_and_changes_nothing(client):
    before = client.get("/api/machines").json()
    answer = client.post("/api/machines", content=parcel({"a.step": b"x"}))
    assert answer.status_code == 422 and "drawing" in answer.json()["detail"]
    for broken in (b"", b"\x05\0\0\0[[1,2]", parcel({"a.urdf": b"abc"})[:-1]):
        assert client.post("/api/machines", content=broken).status_code == 422
    assert client.get("/api/machines").json() == before
