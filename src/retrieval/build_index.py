"""CLI: python -m src.retrieval.build_index [--config config.yaml]"""
import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import yaml

from src.retrieval.dense_index import make_client
from src.retrieval.embedder import SentenceTransformerEmbedder
from src.retrieval.retriever import MANIFEST, Retriever, file_sha256
from src.retrieval.store import DocumentStore

logger = logging.getLogger("build_index")


def build_index(cfg: dict) -> dict:
    start = time.time()
    docs_path = Path(cfg["documents_path"])
    index_dir = Path(cfg["index_dir"])
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True)

    store = DocumentStore.load(docs_path)
    emb_cfg = cfg["embedding"]
    embedder = SentenceTransformerEmbedder(
        emb_cfg["model_name"], emb_cfg.get("query_prompt", ""), emb_cfg.get("batch_size", 64), emb_cfg.get("device")
    )
    logger.info("Embedding %d documents with %s (dim %d)", len(store), embedder.name, embedder.dim)

    client = make_client(cfg.get("qdrant_url"), str(index_dir / "qdrant"))
    retriever = Retriever.build(store, embedder, client, cfg["collection"], show_progress=True)
    retriever.bm25.save(index_dir / "bm25")
    n_vectors = retriever.dense.count()
    client.close()

    manifest = {
        "model_name": embedder.name,
        "dim": embedder.dim,
        "collection": cfg["collection"],
        "qdrant": cfg.get("qdrant_url") or "local",
        "n_documents": len(store),
        "n_vectors": n_vectors,
        "documents_path": str(docs_path),
        "documents_sha256": file_sha256(docs_path),
        "seconds": round(time.time() - start, 1),
    }
    (index_dir / MANIFEST).write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed documents and build the BM25 + Qdrant indexes.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = yaml.safe_load(Path(args.config).read_text())["retrieval"]
    manifest = build_index(cfg)
    logger.info("Indexed %d documents in %ss -> %s", manifest["n_documents"], manifest["seconds"], cfg["index_dir"])


if __name__ == "__main__":
    main()
