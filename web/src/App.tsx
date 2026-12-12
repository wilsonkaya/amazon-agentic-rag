import { useEffect, useRef, useState } from "react";
import { ApiError, ask, getFeatured, getProduct, type AskResponse, type ProductDetail, type ProductSummary } from "./api";
import AnswerCard from "./components/AnswerCard";
import AskBox from "./components/AskBox";
import Footer from "./components/Footer";
import ProductPanel from "./components/ProductPanel";
import ProductPicker from "./components/ProductPicker";

interface Asked {
  question: string;
  response: AskResponse;
}

export default function App() {
  const [featured, setFeatured] = useState<ProductSummary[]>([]);
  const [product, setProduct] = useState<ProductDetail | null>(null);
  const [question, setQuestion] = useState("");
  const [asked, setAsked] = useState<Asked | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const latest = useRef(0);

  async function selectProduct(asin: string) {
    const turn = ++latest.current;
    setAsked(null);
    setError(null);
    setQuestion("");
    try {
      const detail = await getProduct(asin);
      if (turn === latest.current) setProduct(detail);
    } catch (e) {
      if (turn === latest.current) setError(messageOf(e));
    }
  }

  useEffect(() => {
    getFeatured()
      .then((items) => {
        setFeatured(items);
        if (items.length) void selectProduct(items[0].asin);
      })
      .catch((e) => setError(messageOf(e)));
  }, []);

  async function submit(text: string) {
    const trimmed = text.trim();
    if (!product || loading || !trimmed) return;
    const turn = ++latest.current;
    setQuestion(trimmed);
    setLoading(true);
    setError(null);
    setAsked(null);
    try {
      const response = await ask(product.asin, trimmed);
      if (turn === latest.current) setAsked({ question: trimmed, response });
    } catch (e) {
      if (turn === latest.current) setError(messageOf(e));
    } finally {
      if (turn === latest.current) setLoading(false);
    }
  }

  return (
    <div className="page">
      <header className="card">
        <h1>Product question answering</h1>
        <p className="lede">
          Ask about one product. The answer comes only from its own listing and past customer Q&amp;A, with the
          sources shown. When they don't answer the question, it says so.
        </p>
        <ProductPicker featured={featured} selected={product?.asin ?? null} onSelect={selectProduct} />
      </header>

      {product && (
        <>
          <ProductPanel product={product} />
          <AskBox
            question={question}
            onChange={setQuestion}
            onSubmit={submit}
            loading={loading}
            examples={product.example_questions}
          />
        </>
      )}

      {error && (
        <div className="card error" role="alert">
          {error}
        </div>
      )}
      {loading && (
        <div className="card muted" aria-live="polite">
          Searching this product's documents and writing an answer…
        </div>
      )}
      {asked && <AnswerCard question={asked.question} response={asked.response} />}

      <Footer />
    </div>
  );
}

function messageOf(e: unknown): string {
  return e instanceof ApiError ? e.message : "Something went wrong. Try again.";
}
