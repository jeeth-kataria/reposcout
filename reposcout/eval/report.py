import json
from pathlib import Path

COLUMNS = (
    "file_hit@1",
    "file_hit@3",
    "file_hit@5",
    "file_all@5",
    "func_recall@5",
    "func_recall@10",
    "MRR",
    "mean_tokens",
    "mean_cost_usd",
    "median_latency_s",
    "error_rate",
)


def report(results: Path = Path("results")) -> str:
    labels = {"mean_cost_usd": "Mean cost (USD)", "error_rate": "error %"}
    rows = [
        "| Run | Split | n | Scored | Target | "
        + " | ".join(labels.get(k, k) for k in COLUMNS)
        + " |",
        "|" + "---|" * (5 + len(COLUMNS)),
    ]
    for path in sorted(results.glob("*/metrics.json")):
        config = json.loads(path.with_name("config.json").read_text())
        metrics = json.loads(path.read_text())
        input_rate = config.get("input_usd_per_million", 0)
        output_rate = config.get("output_usd_per_million", 0)
        mean_input = metrics.get("mean_prompt_tokens")
        mean_output = metrics.get("mean_completion_tokens")
        cost = None
        if metrics.get("mean_tokens") == 0 and not config.get("localizer", "").startswith("agent"):
            cost = 0.0
        elif (input_rate or output_rate) and mean_input is not None and mean_output is not None:
            cost = (mean_input * input_rate + mean_output * output_rate) / 1_000_000
        cells = []
        for k in COLUMNS:
            value = cost if k == "mean_cost_usd" else metrics[k]
            if value is None:
                cells.append("—")
            elif k == "mean_cost_usd":
                cells.append(f"{value:.4f}")
            else:
                cells.append(f"{value * 100:.1f}" if k == "error_rate" else f"{value:.3f}")
        rows.append(
            "| "
            + " | ".join(
                [
                    path.parent.name,
                    config["split"],
                    str(metrics["instances"]),
                    str(
                        metrics.get(
                            "scored_instances",
                            metrics["instances"] - metrics.get("unavailable_gold", 0),
                        )
                    ),
                    str(metrics.get("target_instances", metrics["instances"])),
                    *cells,
                ]
            )
            + " |"
        )
    markdown = "\n".join(rows) + "\n"
    results.mkdir(parents=True, exist_ok=True)
    (results / "LEADERBOARD.md").write_text(markdown)
    return markdown
