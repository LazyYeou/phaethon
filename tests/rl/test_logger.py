from pathlib import Path

from phaethon.rl.logger import JSONLLogger, read_jsonl


def test_round_trip_and_append(tmp_path: Path) -> None:
    path = tmp_path / "run" / "log.jsonl"
    with JSONLLogger(path) as log:
        log.log(0, loss=1.5)
        log.log(10, loss=0.5, ret=3)
    with JSONLLogger(path) as log:
        log.log(20, loss=0.25)
    rows = read_jsonl(path)
    assert rows == [
        {"step": 0, "loss": 1.5},
        {"step": 10, "loss": 0.5, "ret": 3.0},
        {"step": 20, "loss": 0.25},
    ]
