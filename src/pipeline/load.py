"""Stream the raw JSONL file and validate every row."""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Union

from pydantic import ValidationError

from src.pipeline.models import RawRecord

logger = logging.getLogger(__name__)

MAX_ERROR_SAMPLES = 20


@dataclass
class LoadResult:
    records: List[RawRecord]
    total_lines: int = 0
    rejected: int = 0
    error_samples: List[str] = field(default_factory=list)


def load_records(path: Union[str, Path]) -> LoadResult:
    """Read one JSON object per line. Bad rows are counted and skipped, never fatal."""
    result = LoadResult(records=[])
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            result.total_lines += 1
            try:
                result.records.append(RawRecord.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValidationError) as e:
                result.rejected += 1
                if len(result.error_samples) < MAX_ERROR_SAMPLES:
                    first_error = str(e).splitlines()[0:3]
                    result.error_samples.append(f"line {line_no}: {' | '.join(first_error)}")

    logger.info("Loaded %d valid rows, rejected %d", len(result.records), result.rejected)
    return result
