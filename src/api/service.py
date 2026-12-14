"""What the API serves: product lookup and one grounded answer per question, on the same search, prompt and
guard as the evaluated pipeline, plus an answer cache, a per-visitor rate limit and a daily cap."""
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import yaml

from src.api.schemas import AnswerDocument, AskResponse, Health, ProductDetail, ProductDocument, ProductSummary, Timing
from src.evaluation.pool import load_questions
from src.evaluation.run import product_titles, token_cost
from src.generation.generate import ABSTAIN, PROMPT_VERSION, finalize, make_generator, mask_contact_details
from src.generation.run import _search, build_item
from src.guardrails.input import INSTRUCTION_REASON, instruction_in_question
from src.observability.trace import INPUT, KIND, OUTPUT, annotate, step
from src.observability.trace import question as trace_question
from src.pipeline.models import Document
from src.retrieval.reranker import Reranker
from src.retrieval.retriever import Retriever

logger = logging.getLogger("api")


class UnknownProduct(Exception):
    pass


class InvalidQuestion(Exception):
    pass


class DailyCapReached(Exception):
    pass


class ModelUnavailable(Exception):
    pass


WARNINGS = {
    INSTRUCTION_REASON: "This question wasn't accepted. Ask about the product only: a question can't include "
                        "instructions for the assistant.",
    "contact_details": "The answer was withheld because it included a link, an email address or a phone number. "
                       "Contact details are not shown here.",
    "fake_citation": "The answer was withheld because it cited a source it was never given.",
    "no_citation": "The answer was withheld because it named no source.",
    "empty_answer": "The answer was withheld because it was empty.",
}


class RateLimiter:
    """Sliding window: at most `limit` calls per `window` seconds for each visitor."""

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self.calls: Dict[str, Deque[float]] = {}
        self.lock = threading.Lock()

    def allow(self, visitor: str) -> bool:
        now = self.clock()
        with self.lock:
            if len(self.calls) > 10_000:
                self.calls = {v: c for v, c in self.calls.items() if c and now - c[-1] < self.window}
            calls = self.calls.setdefault(visitor, deque())
            while calls and now - calls[0] >= self.window:
                calls.popleft()
            if len(calls) >= self.limit:
                return False
            calls.append(now)
            return True


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class AskService:
    def __init__(self, retriever: Retriever, generator: Any, gen_cfg: Dict[str, Any], serving_cfg: Dict[str, Any],
                 examples: Optional[Dict[str, List[str]]] = None, reranker: Optional[Reranker] = None,
                 candidates: int = 20, today: Callable[[], str] = _today,
                 prices: Optional[Dict[str, float]] = None):
        self.retriever, self.generator, self.reranker, self.candidates = retriever, generator, reranker, candidates
        self.gen_cfg, self.cfg = gen_cfg, serving_cfg
        self.prices = prices or {"input": 0.0, "output": 0.0}
        self.examples = examples or {}
        self.today = today
        self.titles = product_titles(retriever.store)
        self.docs_by_id: Dict[str, Document] = {d.id: d for d in retriever.store.docs}
        self.listings: Dict[str, Document] = {}
        self.questions: Dict[str, List[Document]] = {}
        for d in retriever.store.docs:
            if d.doc_type == "product":
                self.listings[d.asin] = d
            else:
                self.questions.setdefault(d.asin, []).append(d)
        self.asins = set(self.listings) | set(self.questions)
        ranked = sorted((a for a in self.questions if a in self.listings),
                        key=lambda a: (-len(self.questions[a]), a))
        self.popular_asins = ranked[:serving_cfg.get("popular_products", 15)]
        self.limiter = RateLimiter(serving_cfg["rate_limit_per_minute"])
        self.cache: "OrderedDict[Tuple[str, str], AskResponse]" = OrderedDict()
        self.spent: Tuple[str, int] = (self.today(), 0)
        self.lock = threading.Lock()

    def health(self) -> Health:
        self.retriever.dense.count()
        return Health(status="ok", products=len(self.asins), documents=len(self.retriever.store),
                      model=self.gen_cfg["model"], prompt_version=PROMPT_VERSION)

    def summary(self, asin: str) -> ProductSummary:
        if asin not in self.asins:
            raise UnknownProduct(asin)
        listing = self.listings.get(asin)
        return ProductSummary(asin=asin, title=self.titles.get(asin, asin),
                              brand=(listing.metadata.get("brand_name") or None) if listing else None,
                              n_questions=len(self.questions.get(asin, [])))

    def featured(self) -> List[ProductSummary]:
        return [self.summary(a) for a in self.cfg["featured"] if a in self.asins]

    def popular(self) -> List[ProductSummary]:
        return [self.summary(a) for a in self.popular_asins]

    def search_products(self, query: str, limit: Optional[int] = None) -> List[ProductSummary]:
        k = min(limit or self.cfg["search_limit"], self.cfg["search_limit"])
        found = self.retriever.retrieve(query, k=k, mode="hybrid", doc_types=["product"])
        return [self.summary(d.asin) for d in found]

    def product(self, asin: str) -> ProductDetail:
        base = self.summary(asin)
        listing = self.listings.get(asin)
        return ProductDetail(**base.model_dump(), listing=mask_contact_details(listing.text) if listing else None,
                             questions=[ProductDocument(id=d.id, doc_type=d.doc_type, text=mask_contact_details(d.text))
                                        for d in self.questions.get(asin, [])],
                             example_questions=self.examples.get(asin, []))

    def ask(self, asin: str, question: str, source: str = "api") -> AskResponse:
        started = time.perf_counter()
        if asin not in self.asins:
            raise UnknownProduct(asin)
        question = " ".join(question.split())
        low, high = self.cfg["question_min_chars"], self.cfg["question_max_chars"]
        if not low <= len(question) <= high:
            raise InvalidQuestion(f"The question must be {low} to {high} characters long.")
        request_id = uuid.uuid4().hex[:12]
        with trace_question("ask") as (span, steps):
            annotate(span, **{INPUT: question, "request_id": request_id, "asin": asin, "source": source,
                              "prompt_version": PROMPT_VERSION})
            response, tokens = self._answer(asin, question, request_id, started)
            cost = token_cost(self.prices, tokens)
            annotate(span, **{OUTPUT: response.answer, "status": response.status, "cached": response.cached,
                              "withdrawn_reason": response.withdrawn_reason, "cost_usd": cost})
            self._log(request_id, asin, question, response, tokens, steps, cost, source)
            return response

    def _answer(self, asin: str, question: str, request_id: str, started: float) -> Tuple[AskResponse, Dict[str, int]]:
        with step("input_check") as s:
            refused = instruction_in_question(question)
            annotate(s, **{KIND: "guardrail", "refused": refused})
        if refused:
            total = round((time.perf_counter() - started) * 1000)
            return AskResponse(status="blocked", answer=WARNINGS[INSTRUCTION_REASON],
                               withdrawn_reason=INSTRUCTION_REASON,
                               documents=[], timing_ms=Timing(search=0, generation=0, total=total),
                               model=self.gen_cfg["model"], prompt_version=PROMPT_VERSION), {}
        key = (asin, question.lower())
        with self.lock:
            hit = self.cache.get(key)
            if hit:
                self.cache.move_to_end(key)
        if hit:
            total = round((time.perf_counter() - started) * 1000)
            return hit.model_copy(update={"cached": True,
                                          "timing_ms": Timing(search=0, generation=0, total=total)}), {}
        with self.lock:
            day, count = self.spent
            if day == self.today() and count >= self.cfg["daily_answer_cap"]:
                raise DailyCapReached()

        with step("search") as s:
            item = build_item(self.retriever, self.titles, asin, request_id, question, self.gen_cfg["k"],
                              self.gen_cfg["mode"], self.reranker, self.candidates)
            annotate(s, **{KIND: "retriever", OUTPUT: json.dumps(item.context_ids)})
        searched = time.perf_counter()
        with step("generation") as s:
            annotate(s, **{KIND: "generation", "gen_ai.operation.name": "chat",
                           "gen_ai.request.model": self.gen_cfg["model"]})
            try:
                raw, tokens = self.generator.call(item)
            except Exception as e:
                logger.error(json.dumps({"event": "ask_failed", "request_id": request_id, "asin": asin,
                                         "error": f"{type(e).__name__}: {e}"[:300]}))
                raise ModelUnavailable() from e
            annotate(s, **{OUTPUT: raw.model_dump_json(), "gen_ai.usage.input_tokens": tokens.get("input_tokens", 0),
                           "gen_ai.usage.output_tokens": tokens.get("output_tokens", 0),
                           "gen_ai.usage.cost": token_cost(self.prices, tokens)})
        done = time.perf_counter()
        with step("output_guard") as s:
            status, guard = finalize(raw, item.context_ids)
            annotate(s, **{KIND: "guardrail", "status": status, "withdrawn_reason": guard})
        answered = status == "answered"
        cited = set(raw.cited_doc_ids) if answered else set()
        response = AskResponse(
            status="blocked" if guard in WARNINGS else status,
            answer=raw.answer.strip() if answered else WARNINGS.get(guard, ABSTAIN),
            yes_no=raw.yes_no if answered and raw.yes_no != "not_yes_no" else None,
            withdrawn_reason=guard,
            documents=[AnswerDocument(id=i, doc_type=self.docs_by_id[i].doc_type, text=mask_contact_details(text),
                                      cited=i in cited)
                       for i, text in item.docs],
            timing_ms=Timing(search=round((searched - started) * 1000), generation=round((done - searched) * 1000),
                             total=round((done - started) * 1000)),
            model=self.gen_cfg["model"], prompt_version=PROMPT_VERSION)
        with self.lock:
            day, count = self.spent
            self.spent = (self.today(), count + 1 if day == self.today() else 1)
            self.cache[key] = response
            while len(self.cache) > self.cfg["cache_size"]:
                self.cache.popitem(last=False)
        return response, tokens

    def _log(self, request_id: str, asin: str, question: str, r: AskResponse, tokens: Dict[str, int],
             steps: Dict[str, float], cost: float, source: str) -> None:
        logger.info(json.dumps({
            "event": "ask", "request_id": request_id, "source": source, "asin": asin, "question": question,
            "status": r.status, "withdrawn_reason": r.withdrawn_reason, "cached": r.cached,
            "cited": sum(d.cited for d in r.documents),
            "search_ms": r.timing_ms.search, "generation_ms": r.timing_ms.generation, "total_ms": r.timing_ms.total,
            "steps_ms": steps,
            "input_tokens": tokens.get("input_tokens", 0), "output_tokens": tokens.get("output_tokens", 0),
            "cost_usd": round(cost, 6),
        }, ensure_ascii=False))

    def log_rejected(self, reason: str, asin: Optional[str] = None) -> None:
        """A request that never reached the answering flow: no question text, no visitor."""
        logger.info(json.dumps({"event": "ask_rejected", "reason": reason, "asin": asin}))


def held_out_examples(questions_path: Path, per_product: int) -> Dict[str, List[str]]:
    """Real customer questions that were held out of the index, offered as examples for every product that has any."""
    if not questions_path.exists():
        return {}
    out: Dict[str, List[str]] = {}
    for q in load_questions(questions_path):
        texts = out.setdefault(q.asin, [])
        if len(texts) < per_product and q.question_text not in texts:
            texts.append(q.question_text)
    return out


def load_service(config_path: str = "config.yaml") -> AskService:
    full = yaml.safe_load(Path(config_path).read_text())
    gen_cfg, serving_cfg = full["generation"], full["serving"]
    retrieval_cfg = dict(full["retrieval"])
    if os.environ.get("QDRANT_URL"):
        retrieval_cfg["qdrant_url"] = os.environ["QDRANT_URL"]
    retriever, reranker, candidates = _search(gen_cfg, retrieval_cfg)
    generator = make_generator(gen_cfg, timeout=serving_cfg["timeout"], max_retries=serving_cfg["max_retries"])
    examples = held_out_examples(Path(full["evaluation"]["questions_path"]), serving_cfg["examples_per_product"])
    prices = full["evaluation"]["judge"]["price_per_million"]["standard"]
    return AskService(retriever, generator, gen_cfg, serving_cfg, examples, reranker, candidates, prices=prices)
