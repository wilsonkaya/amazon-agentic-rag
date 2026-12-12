import { useEffect, useState } from "react";
import { searchProducts, type ProductSummary } from "../api";

interface Props {
  featured: ProductSummary[];
  selected: string | null;
  onSelect: (asin: string) => void;
}

export default function ProductPicker({ featured, selected, onSelect }: Props) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<ProductSummary[] | null>(null);

  useEffect(() => {
    const text = query.trim();
    if (text.length < 2) {
      setResults(null);
      return;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      searchProducts(text, controller.signal)
        .then(setResults)
        .catch(() => {
          if (!controller.signal.aborted) setResults([]);
        });
    }, 300);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [query]);

  function pick(asin: string) {
    setQuery("");
    setResults(null);
    onSelect(asin);
  }

  return (
    <div className="picker">
      <div className="picker-row">
        {featured.map((p) => (
          <button
            key={p.asin}
            type="button"
            className={p.asin === selected ? "choice selected" : "choice"}
            aria-pressed={p.asin === selected}
            onClick={() => pick(p.asin)}
          >
            {shortTitle(p.title)}
          </button>
        ))}
        <input
          type="search"
          className="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search 13,384 products"
          aria-label="Search products"
        />
      </div>
      {results && (
        <ul className="results">
          {results.length === 0 && <li className="muted">No products match.</li>}
          {results.map((p) => (
            <li key={p.asin}>
              <button type="button" className="result" onClick={() => pick(p.asin)}>
                <span>{p.title}</span>
                <span className="count">{p.n_questions} Q&amp;A</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function shortTitle(title: string): string {
  const head = title.split(/[,\-–(]/)[0].trim();
  return head.length > 32 ? head.slice(0, 32).trimEnd() + "…" : head;
}
