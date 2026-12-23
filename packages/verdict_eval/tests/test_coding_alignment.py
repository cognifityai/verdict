import json
import subprocess
import sys
from pathlib import Path


def run_alignment(tmp_path, labels, predictions):
    paths = []
    for name, items in (("labels", labels), ("predictions", predictions)):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in items))
        paths.append(str(path))
    return subprocess.run([sys.executable, str(Path(__file__).resolve().parents[3] /
                           "scripts/verify_coding_alignment.py"), *paths], capture_output=True, text=True)


def test_disjoint_reference_labels_abstentions_and_missing_results(tmp_path):
    labels, predictions = [], []
    for index, (truth, prediction) in enumerate([
        ("PASS", "PASS"), ("FAIL", "PASS"), ("PASS", "FAIL"),
        ("FAIL", "UNCLEAR"), ("PASS", "ERROR"), ("FAIL", None),
    ]):
        key = {"taskId": f"task-{index}", "taskFingerprint": str(index) * 64,
               "evidenceFingerprint": str(index + 1)*64, "checkFingerprint": "a"*64}
        labels.append({**key, "split": "development" if index == 0 else "held_out",
                       "labelSource": "synthetic", "labels": {"coverage": truth}})
        if prediction:
            predictions.append({**key, "evaluatorFingerprint": "b"*64, "predictions": {"coverage": prediction}})
    result = run_alignment(tmp_path, labels, predictions)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    held = report["splits"]["held_out"]["coverage"]
    assert held["n"] == 5 and held["evaluable"] == 2
    assert held["falsePasses"] == held["falseFailures"] == 1
    assert held["unclear"] == held["missing"] == held["errors"] == 1
    assert held["agreement"]["interval95"][1] < 1
    assert report["splits"]["development"]["coverage"]["ac1"] is None
    labels[0]["taskId"] = labels[-1]["taskId"]
    assert run_alignment(tmp_path, labels, predictions).returncode != 0
    labels[0]["taskId"] = "task-0"
    predictions[0]["evaluatorFingerprint"] = "f"*64
    assert run_alignment(tmp_path, labels, predictions).returncode != 0
