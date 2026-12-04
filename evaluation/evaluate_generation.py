import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd

from backend.config import Settings
from backend.schemas import QueryRequest
from backend.services.llm_service import LLM
from backend.services.rag_pipeline import answer_from_context
from backend.services.retriever import retrieve
from evaluation.common import CASES, RESULTS, build, relevant

RATINGS = ("answer_relevance", "faithfulness", "context_precision", "context_recall", "hallucination")


def generate():
    records = []
    with TemporaryDirectory() as temporary:
        settings = Settings(database=Path(temporary) / "eval.db")
        if settings.llm_provider == "retrieval":
            raise SystemExit("Configure Ollama, Groq or Gemini to evaluate generation.")
        model, store = build(settings)
        llm = LLM(settings)
        for case in CASES:
            request = QueryRequest(question=case["question"])
            started = perf_counter()
            retrieved = retrieve("evaluation", request, settings, model, store)
            grounded = answer_from_context(request, retrieved, llm, started)
            started = perf_counter()
            baseline = llm.complete("Answer the question directly and concisely.", case["question"])
            elapsed = 1000 * (perf_counter() - started)
            samples = [
                ("rag", grounded.answer, grounded.response_ms, grounded.sources),
                ("baseline", baseline, elapsed, []),
            ]
            for arm, answer, latency, sources in samples:
                row = {"arm": arm, "question": case["question"], "reference": case["answer"],
                       "reference_passage": case["passage"], "answer": answer,
                       "sources": json.dumps([source.model_dump() for source in sources]),
                       "latency_ms": latency, "passed_citation_id_check": int(grounded.mode == "generated")
                       if arm == "rag" else None}
                row.update(dict.fromkeys((*RATINGS, "citation_correctness")))
                if arm == "rag":
                    hits = sum(relevant(case, source) for source in sources)
                    row.update(context_precision=hits / len(sources) if sources else 0, context_recall=int(hits > 0))
                records.append(row)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "generation_review.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    print(f"Review the generated answers and fill the rating columns in {path}.")


def summarize(path: Path):
    table = pd.read_csv(path)
    fields = [*RATINGS, "citation_correctness"]
    for field in fields:
        values = pd.to_numeric(table[field], errors="raise")
        if not values.dropna().between(0, 1).all():
            raise SystemExit(f"{field} ratings must be between 0 and 1.")
        table[field] = values
    for arm, rows in table.groupby("arm"):
        needed = ["answer_relevance", "faithfulness", "hallucination"]
        if arm == "rag":
            needed.extend(["context_precision", "context_recall", "citation_correctness"])
        if rows[needed].isna().any().any():
            raise SystemExit(f"Complete the human ratings for {arm} before reporting scores.")
    RESULTS.mkdir(exist_ok=True)
    summary = table.groupby("arm")[[*fields, "latency_ms"]].mean()
    summary.to_csv(RESULTS / "generation_summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewed", type=Path, help="Aggregate a human-reviewed evaluation CSV.")
    args = parser.parse_args()
    if args.reviewed:
        summarize(args.reviewed)
    else:
        generate()
