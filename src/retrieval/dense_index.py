"""Dense (embedding) search with Qdrant, with asin / doc_type filters applied inside the search."""
import warnings
from typing import List, Optional, Sequence, Tuple

import numpy as np
from qdrant_client import QdrantClient, models

UPLOAD_BATCH = 1024
FILTER_FIELDS = ("asin", "doc_type")


def make_client(qdrant_url: Optional[str], local_path: str) -> QdrantClient:
    """Qdrant server when a URL is configured, otherwise embedded local mode (files on disk)."""
    if qdrant_url:
        return QdrantClient(url=qdrant_url, timeout=60)
    return QdrantClient(path=local_path)


def build_filter(
    asins: Optional[Sequence[str]] = None,
    exclude_asins: Optional[Sequence[str]] = None,
    doc_types: Optional[Sequence[str]] = None,
) -> Optional[models.Filter]:
    must, must_not = [], []
    if asins is not None:
        must.append(models.FieldCondition(key="asin", match=models.MatchAny(any=list(asins))))
    if doc_types is not None:
        must.append(models.FieldCondition(key="doc_type", match=models.MatchAny(any=list(doc_types))))
    if exclude_asins:
        must_not.append(models.FieldCondition(key="asin", match=models.MatchAny(any=list(exclude_asins))))
    if not must and not must_not:
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


class DenseIndex:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    @classmethod
    def build(
        cls,
        client: QdrantClient,
        collection: str,
        vectors: np.ndarray,
        asins: Sequence[str],
        doc_types: Sequence[str],
    ) -> "DenseIndex":
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.create_collection(
            collection,
            vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Payload indexes have no effect in the local Qdrant")
            for field in FILTER_FIELDS:
                client.create_payload_index(collection, field, field_schema=models.PayloadSchemaType.KEYWORD)
        for start in range(0, len(vectors), UPLOAD_BATCH):
            end = min(start + UPLOAD_BATCH, len(vectors))
            client.upload_points(
                collection,
                points=[
                    models.PointStruct(
                        id=i,
                        vector=vectors[i].tolist(),
                        payload={"asin": asins[i], "doc_type": doc_types[i]},
                    )
                    for i in range(start, end)
                ],
            )
        return cls(client, collection)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def vector(self, point_id: int) -> np.ndarray:
        point = self.client.retrieve(self.collection, ids=[point_id], with_vectors=True)[0]
        return np.asarray(point.vector, dtype=np.float32)

    def search(
        self, vector: np.ndarray, limit: int, query_filter: Optional[models.Filter] = None
    ) -> List[Tuple[int, float]]:
        result = self.client.query_points(
            self.collection, query=vector.tolist(), query_filter=query_filter, limit=limit
        )
        return [(int(p.id), float(p.score)) for p in result.points]
