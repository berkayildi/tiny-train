import importlib.util

from conftest import ROOT

spec = importlib.util.spec_from_file_location("make_table", ROOT / "bench" / "make_table.py")
make_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_table)


def test_table_rows():
    rows = [
        {
            "name": "a",
            "setup": "ddp",
            "precision": "bf16",
            "model": "gpt-124m",
            "gpus": 2,
            "tokens_per_s": 1234567.0,
            "mfu": 0.4512,
            "peak_mem_gb": 20.5,
            "final_loss": 3.21,
        },
        {
            "name": "b",
            "setup": "ddp",
            "precision": "bf16",
            "model": "gpt-6b",
            "gpus": 2,
            "result": "OOM",
        },
    ]
    out = make_table.table(rows).splitlines()
    assert out[2] == "| ddp | bf16 | gpt-124m | 2 | 1,234,567 | 45.1% | 20.5 | 3.210 |"
    assert out[3] == "| ddp | bf16 | gpt-6b | 2 | OOM | - | - | - |"


def test_load_keeps_last_row(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('{"name": "a", "x": 1}\n{"name": "a", "x": 2}\n')
    assert make_table.load(path) == [{"name": "a", "x": 2}]
