"""HTTP API: uvicorn src.api.app:app

GET  /health              ready to answer (indexes loaded, Qdrant reachable)
GET  /products/featured   the showcase products
GET  /products/popular    the products with the most past questions, for the pick-list
GET  /products?query=     find a product by its listing
GET  /products/{asin}     listing, existing Q&A and example questions
POST /ask                 one grounded answer, or "No answer yet."
"""
import logging
import os
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, Request

from src.api.schemas import AskRequest, AskResponse, Health, ProductDetail, ProductSummary
from src.api.service import (
    AskService, DailyCapReached, InvalidQuestion, ModelUnavailable, UnknownProduct, load_service,
)
from src.observability.trace import setup_tracing, stop_tracing


def _visitor(request: Request, trust_proxy: bool) -> str:
    forwarded = request.headers.get("x-forwarded-for") if trust_proxy else None
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def create_app(service: Optional[AskService] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log = logging.getLogger("api")
        if not log.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            log.addHandler(handler)
            log.setLevel(logging.INFO)
            log.propagate = False
        if service is None:
            app.state.service = load_service(os.environ.get("CONFIG_PATH", "config.yaml"))
            setup_tracing()
        else:
            app.state.service = service
        yield
        if service is None:
            stop_tracing()

    app = FastAPI(title="Product question answering", lifespan=lifespan,
                  description="Answers a shopper's question from the product's own listing and past Q&A, "
                              "or says \"No answer yet.\"")

    def svc(request: Request) -> AskService:
        return request.app.state.service

    @app.get("/health", response_model=Health)
    def health(request: Request):
        try:
            return svc(request).health()
        except Exception:
            raise HTTPException(503, "The search index is not reachable.")

    @app.get("/products/featured", response_model=List[ProductSummary])
    def featured(request: Request):
        return svc(request).featured()

    @app.get("/products/popular", response_model=List[ProductSummary])
    def popular(request: Request):
        return svc(request).popular()

    @app.get("/products", response_model=List[ProductSummary])
    def search_products(request: Request, query: str = Query(min_length=2, max_length=200),
                        limit: Optional[int] = Query(None, ge=1, le=50)):
        return svc(request).search_products(query, limit)

    @app.get("/products/{asin}", response_model=ProductDetail)
    def product(request: Request, asin: str):
        try:
            return svc(request).product(asin)
        except UnknownProduct:
            raise HTTPException(404, f"Unknown product: {asin}")

    @app.post("/ask", response_model=AskResponse)
    def ask(request: Request, body: AskRequest):
        service = svc(request)
        if not service.limiter.allow(_visitor(request, service.cfg["trust_proxy"])):
            service.log_rejected("rate_limit")
            raise HTTPException(429, "Too many questions. Please wait a minute.", headers={"Retry-After": "60"})
        try:
            return service.ask(body.asin, body.question)
        except UnknownProduct:
            service.log_rejected("unknown_product", body.asin)
            raise HTTPException(404, f"Unknown product: {body.asin}")
        except InvalidQuestion as e:
            service.log_rejected("invalid_question", body.asin)
            raise HTTPException(422, str(e))
        except DailyCapReached:
            service.log_rejected("daily_cap", body.asin)
            raise HTTPException(429, "The demo has reached its daily limit. Please come back tomorrow.")
        except ModelUnavailable:
            raise HTTPException(503, "The answering model did not respond. Please try again.")

    return app


app = create_app()
