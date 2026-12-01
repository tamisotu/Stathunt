"""A compact OpenEvolve-style loop for robust-estimator discovery.

This is a deliberately small adaptation of the OpenEvolve idea:
* a mutable program with a fixed entry point;
* an external evaluator that returns a scalar score;
* LLM mutation + selection + a small population.

It is not the full OpenEvolve package (MAP-Elites, islands, cascades), but the
interface and the feedback loop are the same.  The attribution is in NOTICE.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from statevolve.llm import LLMClient, LLMConfig, load_dotenv
from statevolve.evaluate import evaluate_candidate

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CANDIDATES = RESULTS / "candidates"
INITIAL = HERE / "initial_program.py"
GENERATIONS = 12
POPULATION = 6

SYSTEM = """You are an evolutionary coding agent for robust statistics.
You mutate a Python location estimator.  The evaluator is hidden and returns a
score; you only see the parent code, its metrics, and the per-case log MSE
ratios.  Your goal is to improve the combined score while keeping the estimator
location-equivariant and numerically stable.

Return JSON only:
{"code": "the complete executable Python code", "reason": "one short paragraph"}

The code must:
- define exactly `def robust_location(x):` returning a float;
- use only numpy (imported as np) and standard math;
- handle n >= 5, including ties and outliers;
- avoid file/network access, printing, global state, or randomness;
- be at most 4000 characters.
"""


def extract_code(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:python)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    if "def robust_location" not in text:
        raise ValueError("no robust_location definition")
    if "import numpy" not in text:
        text = "import numpy as np\n\n" + text
    return text


def mutate(client: LLMClient, parent: dict, generation: int) -> tuple[str, str]:
    user = json.dumps(
        {
            "generation": generation,
            "parent_score": parent["metrics"].get("combined_score"),
            "parent_normal_score": parent["metrics"].get("normal_score"),
            "parent_heavy_score": parent["metrics"].get("heavy_score"),
            "parent_per_case": parent["metrics"].get("per_case"),
            "parent_code": parent["code"],
            "suggestions": [
                "adaptive trimming based on MAD or IQR",
                "Huber-type clipping with a data-driven threshold",
                "convex combination of median and trimmed mean",
                "winsorized mean with an adaptive fraction",
                "keep the change small and interpretable",
            ],
        },
        ensure_ascii=False,
    )
    data = client.complete_json(SYSTEM, user, temperature=0.8, max_tokens=2200)
    return extract_code(str(data["code"])), str(data.get("reason", ""))[:500]


def tournament(population: list[dict], k: int = 3) -> dict:
    import random

    pool = random.sample(population, min(k, len(population)))
    return max(pool, key=lambda item: item["metrics"].get("combined_score", -10))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=GENERATIONS)
    args = parser.parse_args()
    generations = args.generations

    load_dotenv(".env")
    config = LLMConfig.from_env()
    if not config.api_key:
        raise SystemExit("No API key. Put DEEPSEEK_API_KEY in .env at the repository root")
    client = LLMClient(config)

    RESULTS.mkdir(parents=True, exist_ok=True)
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    initial_code = INITIAL.read_text(encoding="utf-8")
    initial_path = CANDIDATES / "gen_000.py"
    initial_path.write_text(initial_code, encoding="utf-8")
    initial_metrics = evaluate_candidate(initial_path)
    print(f"[gen 000] score={initial_metrics.get('combined_score'):.4f} (seed)")

    population = [
        {
            "generation": 0,
            "code": initial_code,
            "metrics": initial_metrics,
            "reason": "20% trimmed-mean seed",
        }
    ]
    log_path = RESULTS / "evolution_log.jsonl"
    with log_path.open("w", encoding="utf-8") as log:
        for generation in range(1, generations + 1):
            parent = tournament(population)
            start = time.time()
            try:
                child_code, reason = mutate(client, parent, generation)
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                print(f"[gen {generation:03d}] mutation failed: {exc}")
                continue
            child_path = CANDIDATES / f"gen_{generation:03d}.py"
            child_path.write_text(child_code, encoding="utf-8")
            metrics = evaluate_candidate(child_path)
            child = {
                "generation": generation,
                "code": child_code,
                "metrics": metrics,
                "reason": reason,
            }
            population.append(child)
            population.sort(key=lambda item: item["metrics"].get("combined_score", -10), reverse=True)
            population = population[:POPULATION]
            record = {
                "generation": generation,
                "parent_generation": parent["generation"],
                "parent_score": parent["metrics"].get("combined_score"),
                "child_score": metrics.get("combined_score"),
                "valid": metrics.get("valid"),
                "normal_score": metrics.get("normal_score"),
                "heavy_score": metrics.get("heavy_score"),
                "equivariance_error": metrics.get("equivariance_error"),
                "per_case": metrics.get("per_case"),
                "reason": reason,
                "code": child_code,
                "elapsed_s": round(time.time() - start, 3),
            }
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            print(
                f"[gen {generation:03d}] score={metrics.get('combined_score'):.4f} "
                f"normal={metrics.get('normal_score'):.3f} heavy={metrics.get('heavy_score'):.3f} "
                f"eq={metrics.get('equivariance_error'):.2g} | {reason[:80]}"
            )

    best = max(population, key=lambda item: item["metrics"].get("combined_score", -10))
    (RESULTS / "best_program.py").write_text(best["code"], encoding="utf-8")
    summary = {
        "generations": generations,
        "population": len(population),
        "best_generation": best["generation"],
        "best_metrics": best["metrics"],
        "best_code": best["code"],
        "best_reason": best["reason"],
        "history": [
            {
                "generation": item["generation"],
                "score": item["metrics"].get("combined_score"),
                "normal": item["metrics"].get("normal_score"),
                "heavy": item["metrics"].get("heavy_score"),
            }
            for item in sorted(population, key=lambda x: x["generation"])
        ],
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["best_metrics"], ensure_ascii=False, indent=2))
    print(f"best program -> {RESULTS / 'best_program.py'}")


if __name__ == "__main__":
    main()
