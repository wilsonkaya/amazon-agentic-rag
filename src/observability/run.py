"""CLI: python -m src.observability.run {replay,stats}

replay  send the pilot questions through the answering service once, in-process, and keep its log lines
stats   outcomes, latency per step, tokens and cost from a file of log lines, against the targets
"""
import argparse
import json
import logging
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.generation.generate import run_tag

STEPS = ("input_check", "search", "embed_query", "bm25", "dense", "fusion", "rerank", "generation", "output_guard")
GUARD_REASONS = ("fake_citation", "no_citation", "empty_answer", "contact_details")


def read_events(path: Path) -> List[Dict]:
    """The JSON log lines of a file; anything else a server printed is skipped."""
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and "event" in row:
            events.append(row)
    return events


def spread(values: List[float]) -> Dict[str, float]:
    s = sorted(values)
    if not s:
        return {}
    return {"n": len(s), "median": statistics.median(s), "p95": s[max(0, int(round(0.95 * len(s))) - 1)]}


def offline_rates(results_path: Path) -> Dict[str, float]:
    """The same shares on the held-out test set (feature 4), to compare live traffic against."""
    if not results_path.exists():
        return {}
    r = json.loads(results_path.read_text())
    n = r["n_questions"]
    return {"n": n, "answered": r["answered"] / n, "withdrawn": sum(r.get("guards", {}).values()) / n}


def summarize(events: List[Dict], targets: Optional[Dict[str, float]] = None,
              offline: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    asks = [e for e in events if e["event"] == "ask"]
    new = [e for e in asks if "generation" in e.get("steps_ms", {})]
    statuses = Counter(e["status"] for e in asks)
    withdrawn = sum(e.get("withdrawn_reason") in GUARD_REASONS for e in new)
    out: Dict[str, Any] = {
        "requests": len(events),
        "asks": len(asks),
        "status": dict(statuses),
        "blocked_by_reason": dict(Counter(e["withdrawn_reason"] for e in asks if e["status"] == "blocked")),
        "rejected": dict(Counter(e["reason"] for e in events if e["event"] == "ask_rejected")),
        "failed": sum(e["event"] == "ask_failed" for e in events),
        "cache_hit_rate": sum(e["cached"] for e in asks) / len(asks) if asks else 0.0,
        "new_answers": len(new),
        "total_ms": spread([e["total_ms"] for e in new]),
        "steps_ms": {name: spread([e["steps_ms"][name] for e in new if name in e["steps_ms"]]) for name in STEPS},
        "mean_input_tokens": statistics.mean(e["input_tokens"] for e in new) if new else 0.0,
        "mean_output_tokens": statistics.mean(e["output_tokens"] for e in new) if new else 0.0,
        "mean_cost_usd": statistics.mean(e["cost_usd"] for e in new) if new else 0.0,
        "total_cost_usd": sum(e.get("cost_usd", 0.0) for e in asks),
        "live": {"answered": sum(e["status"] == "answered" for e in new) / len(new) if new else 0.0,
                 "withdrawn": withdrawn / len(new) if new else 0.0},
        "offline": offline or {},
    }
    out["steps_ms"] = {name: s for name, s in out["steps_ms"].items() if s}
    measured = {"p95_total_ms": out["total_ms"].get("p95"), "mean_cost_usd": out["mean_cost_usd"] if new else None}
    out["targets"] = {name: {"value": measured.get(name), "limit": limit,
                             "pass": measured.get(name) is not None and measured[name] <= limit}
                      for name, limit in (targets or {}).items() if limit is not None}
    return out


def report(s: Dict[str, Any]) -> str:
    lines = [f"{s['requests']} log lines: {s['asks']} questions, {sum(s['rejected'].values())} rejected, "
             f"{s['failed']} model failures",
             "Outcome: " + ", ".join(f"{k} {v}" for k, v in sorted(s["status"].items()))]
    if s["blocked_by_reason"]:
        lines.append("Blocked: " + ", ".join(f"{k} {v}" for k, v in sorted(s["blocked_by_reason"].items())))
    if s["rejected"]:
        lines.append("Rejected: " + ", ".join(f"{k} {v}" for k, v in sorted(s["rejected"].items())))
    lines.append(f"Served from the cache: {s['cache_hit_rate']:.1%}")
    if not s["new_answers"]:
        return "\n".join(lines + ["No new answers in this file."])
    lines += ["", f"New answers (search and model both ran): {s['new_answers']}",
              f"{'step':<14}{'median ms':>12}{'p95 ms':>12}"]
    for name, v in s["steps_ms"].items():
        indent = "  " if name in ("embed_query", "bm25", "dense", "fusion", "rerank") else ""
        lines.append(f"{indent + name:<14}{v['median']:>12.1f}{v['p95']:>12.1f}")
    lines.append(f"{'total':<14}{s['total_ms']['median']:>12.1f}{s['total_ms']['p95']:>12.1f}")
    lines += ["", f"Tokens per answer: {s['mean_input_tokens']:.0f} in, {s['mean_output_tokens']:.0f} out",
              f"Cost: ${s['mean_cost_usd']:.5f} per new answer, ${s['total_cost_usd']:.4f} in total", ""]
    live, off = s["live"], s["offline"]
    for key, label in (("answered", "Answered"), ("withdrawn", "Withdrawn by the guard")):
        against = f" (test set: {off[key]:.1%} of {off['n']})" if off else ""
        lines.append(f"{label}: {live[key]:.1%}{against}")
    for name, t in s["targets"].items():
        lines.append(f"Target {name}: {t['value']:.5g} (limit {t['limit']:g}) {'PASS' if t['pass'] else 'FAIL'}")
    return "\n".join(lines)


def cmd_replay(config_path: str, full: Dict[str, Any], limit: int) -> Path:
    from src.api.service import InvalidQuestion, ModelUnavailable, UnknownProduct, load_service
    from src.evaluation.pool import load_questions, pilot_questions
    from src.observability.trace import setup_tracing, stop_tracing

    eval_cfg = full["evaluation"]
    out = Path(full["observability"]["dir"]) / "replay.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    questions = pilot_questions(load_questions(Path(eval_cfg["questions_path"])), eval_cfg["pilot_questions"],
                                eval_cfg["seed"], eval_cfg.get("pilot_include", []))
    if limit:
        questions = questions[:limit]
    service = load_service(config_path)
    traced = setup_tracing()
    handler = logging.FileHandler(out, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("api")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    print(f"Replaying {len(questions)} pilot questions, traces {'exported' if traced else 'not exported'}")
    for i, q in enumerate(questions, start=1):
        try:
            service.ask(q.asin, q.question_text, source="replay")
        except InvalidQuestion:
            service.log_rejected("invalid_question", q.asin)
        except UnknownProduct:
            service.log_rejected("unknown_product", q.asin)
        except ModelUnavailable:
            pass
        if i % 20 == 0:
            print(f"  {i}/{len(questions)}")
    stop_tracing()
    handler.close()
    logger.removeHandler(handler)
    return out


def cmd_stats(full: Dict[str, Any], log: Path) -> Dict[str, Any]:
    gen_cfg = full["generation"]
    offline = offline_rates(Path(gen_cfg["dir"]) / f"results_test_{run_tag(gen_cfg)}.json")
    summary = summarize(read_events(log), full["observability"].get("targets"), offline)
    log.with_name(f"{log.stem}_stats.json").write_text(json.dumps(summary, indent=2))
    print(report(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay questions through the service and report what it recorded.")
    parser.add_argument("step", choices=["replay", "stats"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--log", help="file of log lines for stats (default: the replay file)")
    parser.add_argument("--limit", type=int, default=0, help="replay only the first N questions")
    args = parser.parse_args()
    full = yaml.safe_load(Path(args.config).read_text())
    if args.step == "replay":
        log = cmd_replay(args.config, full, args.limit)
        print(f"Log lines -> {log}\n")
    else:
        log = Path(args.log) if args.log else Path(full["observability"]["dir"]) / "replay.jsonl"
        if not log.exists():
            raise SystemExit(f"No log file at {log}. Run: python -m src.observability.run replay")
    cmd_stats(full, log)


if __name__ == "__main__":
    main()
