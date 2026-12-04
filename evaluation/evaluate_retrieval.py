from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backend.config import Settings
from backend.schemas import SearchRequest
from backend.services.retriever import retrieve
from evaluation.common import CASES, RESULTS, build, relevant


def evaluate():
    rows = []
    with TemporaryDirectory() as temporary:
        for size, overlap in product((128, 500), (32, 100)):
            settings = Settings(database=Path(temporary) / f"{size}-{overlap}.db",
                                chunk_size=size, chunk_overlap=overlap)
            model, store = build(settings)
            for k in (1, 3, 5):
                for case in CASES:
                    result = retrieve("evaluation", SearchRequest(question=case["question"], top_k=k),
                                      settings, model, store)
                    matches = [rank for rank, source in enumerate(result.sources, 1) if relevant(case, source)]
                    # Each case has one annotated relevant passage. Overlap may reproduce it.
                    hit = int(bool(matches))
                    rows.append({"chunk_size": size, "overlap": overlap, "k": k,
                                 "question": case["question"], "precision": hit / k,
                                 "recall": hit, "hit_rate": hit, "mrr": 1 / matches[0] if hit else 0,
                                 "latency_ms": result.retrieval_ms})
    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    results = evaluate()
    metrics = ["precision", "recall", "hit_rate", "mrr", "latency_ms"]
    summary = results.groupby(["chunk_size", "overlap", "k"])[metrics].agg(mean)
    results.to_csv(RESULTS / "retrieval_cases.csv", index=False)
    summary.to_csv(RESULTS / "retrieval_summary.csv")
    chart = summary["mrr"].unstack("k").plot.bar(rot=0, ylim=(0, 1), ylabel="Mean reciprocal rank",
                                                xlabel="Requested chunk size and overlap")
    chart.figure.tight_layout()
    chart.figure.savefig(RESULTS / "retrieval_mrr.png", dpi=160)
    plt.close(chart.figure)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
