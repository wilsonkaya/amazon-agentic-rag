"""Turn clean products and questions into labeled index documents."""
from typing import Dict, Iterable, List

from src.pipeline.models import Document, Product, Question


def product_text(p: Product) -> str:
    parts = [f"Product: {p.item_name}" if p.item_name else ""]
    if p.brand_name:
        parts.append(f"Brand: {p.brand_name}")
    if p.bullet_points:
        parts.append("Features:\n" + "\n".join(f"- {b}" for b in p.bullet_points))
    if p.description:
        parts.append(f"Description: {p.description}")
    return "\n".join(x for x in parts if x)


def qa_text(q: Question) -> str:
    answers = "\n".join(f"Answer: {a}" for a in q.answers)
    return f"Question: {q.question_text}\n{answers}"


def build_product_doc(p: Product) -> Document:
    return Document(
        id=f"product:{p.asin}",
        doc_type="product",
        asin=p.asin,
        text=product_text(p),
        metadata={"item_name": p.item_name, "brand_name": p.brand_name},
    )


def build_qa_doc(q: Question, product: Product) -> Document:
    return Document(
        id=f"qa:{q.question_id}",
        doc_type="qa",
        asin=q.asin,
        text=qa_text(q),
        metadata={
            "item_name": product.item_name,
            "brand_name": product.brand_name,
            "question_type": q.question_type,
            "answer_aggregated": q.answer_aggregated,
            "n_answers": len(q.answers),
        },
    )


def build_documents(products: Dict[str, Product], index_questions: Iterable[Question]) -> List[Document]:
    """One product doc per ASIN, then one qa doc per question that stays in the index."""
    docs = [build_product_doc(p) for p in products.values()]
    docs.extend(build_qa_doc(q, products[q.asin]) for q in index_questions)
    return docs
