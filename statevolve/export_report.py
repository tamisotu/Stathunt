"""Export StatEvolve results for the LaTeX report."""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE.parent / "docs" / "data"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    records = [json.loads(line) for line in (RESULTS / "evolution_log.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [("0", 0.19033351646929703, 0.25739544995383645, 0.14562556081293757, "seed")]
    for record in records:
        rows.append(
            (
                str(record["generation"]),
                record["child_score"],
                record["normal_score"],
                record["heavy_score"],
                record["valid"],
            )
        )
    with (OUT / "statevolve_history.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["generation", "score", "normal", "heavy", "valid"])
        writer.writerows(rows)

    held = json.loads((RESULTS / "heldout.json").read_text(encoding="utf-8"))
    with (OUT / "statevolve_heldout.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["estimator", "mean_log_ratio_vs_median"])
        for key, value in held.items():
            writer.writerow([key, f"{value['mean_log_ratio_vs_median']:.6f}"])
    print(f"wrote {OUT / 'statevolve_history.csv'}")
    print(f"wrote {OUT / 'statevolve_heldout.csv'}")


if __name__ == "__main__":
    main()
