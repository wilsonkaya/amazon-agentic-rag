import type { ProductDetail } from "../api";
import DocText from "./DocText";

export default function ProductPanel({ product }: { product: ProductDetail }) {
  return (
    <section className="card">
      <div className="product-head">
        <h2 title={product.title}>{product.title}</h2>
        <span className="badge neutral">{product.n_questions} Q&amp;A</span>
      </div>
      {product.brand && <p className="muted small">{product.brand}</p>}
      {product.listing && (
        <details>
          <summary>Show listing</summary>
          <DocText text={product.listing} />
        </details>
      )}
      {product.questions.length > 0 && (
        <details>
          <summary>Show the {product.questions.length} past questions and answers</summary>
          <div className="doc-list">
            {product.questions.map((d) => (
              <div key={d.id} className="doc">
                <DocText text={d.text} />
              </div>
            ))}
          </div>
        </details>
      )}
    </section>
  );
}
