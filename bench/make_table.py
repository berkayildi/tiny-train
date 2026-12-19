"""Make the README results table and the loss chart from bench/results.jsonl."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results.jsonl"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def load(path: Path) -> list[dict]:
    """Read the rows and keep the last row for each run name."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return list({r["name"]: r for r in rows}.values())


def fmt(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def table(rows: list[dict]) -> str:
    """Return the Markdown table for the benchmark rows."""
    lines = [
        "| Setup | Precision | Model | GPUs | Tokens/s | MFU | Peak memory (GB) | Loss |",
        "| ----- | --------- | ----- | ---- | -------- | --- | ---------------- | ---- |",
    ]
    for r in rows:
        head = f"| {r['setup']} | {r['precision']} | {r['model']} | {r['gpus']} "
        if r.get("result") == "OOM":
            lines.append(head + "| OOM | - | - | - |")
            continue
        lines.append(
            head + f"| {fmt(r['tokens_per_s'], ',.0f')} | {fmt(r['mfu'], '.1%')} "
            f"| {fmt(r['peak_mem_gb'], '.1f')} | {fmt(r['final_loss'], '.3f')} |"
        )
    return "\n".join(lines)


def update_readme(text: str) -> None:
    readme = ROOT / "README.md"
    s = readme.read_text()
    if START not in s or END not in s:
        raise SystemExit(f"README has no {START} or {END} marker")
    head, rest = s.split(START, 1)
    tail = rest.split(END, 1)[1]
    readme.write_text(f"{head}{START}\n\n{text}\n\n{END}{tail}")


def loss_chart(rows: list[dict]) -> None:
    """Plot the loss curves of the loss runs to docs/loss.png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for r in rows:
        path = ROOT / "bench" / "loss" / f"{r['name']}.json"
        if path.exists():
            points = json.loads(path.read_text())
            ax.plot([p["step"] for p in points], [p["loss"] for p in points], label=r["name"])
    if not ax.lines:
        return
    ax.set_xlabel("Step")
    ax.set_ylabel("Training loss")
    ax.set_ylim(top=6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "loss.png", dpi=150)


def main() -> None:
    rows = load(RESULTS)
    bench = [r for r in rows if not r.get("tag")]
    update_readme(table(bench))
    loss_chart([r for r in rows if r.get("tag") == "loss"])
    print(table(bench))


if __name__ == "__main__":
    main()
