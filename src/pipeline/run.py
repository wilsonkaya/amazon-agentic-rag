"""CLI entry point: python -m src.pipeline.run [--config config.yaml]"""
import argparse
import json
import logging
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable

import yaml
from pydantic import BaseModel

from src.pipeline.clean import clean_records
from src.pipeline.documents import build_documents
from src.pipeline.load import load_records
from src.pipeline.split import split_questions, to_eval_question

logger = logging.getLogger("pipeline")


def _write_jsonl(path: Path, items: Iterable[BaseModel]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.model_dump(), ensure_ascii=False) + "\n")
            n += 1
    return n


def run_pipeline(raw_path: Path, output_dir: Path, split_cfg: Dict[str, Any]) -> Dict[str, Any]:
    start = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_records(raw_path)
    cleaned = clean_records(loaded.records)
    index_qs, test_qs = split_questions(
        cleaned.questions,
        test_fraction=split_cfg["test_fraction"],
        min_questions_per_asin=split_cfg["min_questions_per_asin"],
        seed=split_cfg["seed"],
    )
    docs = build_documents(cleaned.products, index_qs)

    _write_jsonl(output_dir / "documents.jsonl", docs)
    _write_jsonl(output_dir / "eval_questions.jsonl", (to_eval_question(q) for q in test_qs))

    report = {
        "raw_path": str(raw_path),
        "load": {
            "total_lines": loaded.total_lines,
            "valid": len(loaded.records),
            "rejected": loaded.rejected,
            "error_samples": loaded.error_samples,
        },
        "clean": {
            **asdict(cleaned.stats),
            "inconsistent_asins_count": len(cleaned.stats.inconsistent_asins),
            "products": len(cleaned.products),
            "questions_after_dedupe": len(cleaned.questions),
        },
        "split": {
            **split_cfg,
            "index_questions": len(index_qs),
            "test_questions": len(test_qs),
            "test_by_question_type": dict(Counter(q.question_type for q in test_qs)),
            "test_by_answer_label": dict(Counter(q.answer_aggregated for q in test_qs)),
        },
        "documents": {
            "total": len(docs),
            "by_doc_type": dict(Counter(d.doc_type for d in docs)),
        },
        "seconds": round(time.time() - start, 1),
    }
    with open(output_dir / "pipeline_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build index documents and eval set from raw PQA data.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = yaml.safe_load(Path(args.config).read_text())["pipeline"]
    report = run_pipeline(Path(cfg["raw_path"]), Path(cfg["output_dir"]), cfg["split"])
    logger.info("Done in %ss -> %s", report["seconds"], cfg["output_dir"])
    logger.info("Documents: %s | test questions: %d",
                report["documents"]["by_doc_type"], report["split"]["test_questions"])


if __name__ == "__main__":
    main()
