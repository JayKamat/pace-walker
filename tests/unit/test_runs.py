import json

import yaml

from pace.runs import finish_run, start_run


def test_run_folder_records_config_and_provenance(tmp_path):
    run = start_run("demo", {"seeds": 2, "loads": [0.0]}, seeds=[0, 1], root=tmp_path)
    assert run.parent == tmp_path and run.name.endswith("_demo")
    assert yaml.safe_load((run / "config.yaml").read_text()) == {"seeds": 2, "loads": [0.0]}
    m = json.loads((run / "manifest.json").read_text())
    assert m["seeds"] == [0, 1] and m["label"] == "simulation only"
    assert {"git_commit", "git_dirty", "packages", "python", "platform"} <= set(m)

    (run / "out.csv").write_text("x\n")
    finish_run(run, {"table": run / "out.csv"}, rows=1)
    m = json.loads((run / "manifest.json").read_text())
    assert m["outputs"]["table"].endswith("out.csv") and m["rows"] == 1 and "finished" in m


def test_two_runs_in_the_same_second_get_different_folders(tmp_path):
    a = start_run("same", {}, root=tmp_path)
    b = start_run("same", {}, root=tmp_path)
    assert a != b
