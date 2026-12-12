import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { getPopular, searchProducts, type ProductSummary } from "../api";

interface Props {
  featured: ProductSummary[];
  selected: string | null;
  onSelect: (asin: string) => void;
}

export default function ProductPicker({ featured, selected, onSelect }: Props) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<ProductSummary[] | null>(null);
  const [popular, setPopular] = useState<ProductSummary[]>([]);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const box = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLUListElement>(null);

  const searching = query.trim().length >= 2;
  const options = searching ? results ?? [] : popular;

  useEffect(() => {
    getPopular()
      .then(setPopular)
      .catch(() => setPopular([]));
  }, []);

  useEffect(() => {
    const text = query.trim();
    setActive(-1);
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

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);

  useEffect(() => {
    list.current?.querySelector(".active")?.scrollIntoView({ block: "nearest" });
  }, [active]);

  function pick(asin: string) {
    setQuery("");
    setResults(null);
    setOpen(false);
    setActive(-1);
    onSelect(asin);
  }

  function onKeyDown(e: KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Escape") {
      setOpen(false);
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!open) return setOpen(true);
      if (options.length === 0) return;
      const step = e.key === "ArrowDown" ? 1 : -1;
      setActive((i) => (i + step + options.length) % options.length);
    } else if (e.key === "Enter" && open && options[active]) {
      e.preventDefault();
      pick(options[active].asin);
    }
  }

  const waiting = searching && results === null;
  const placeholder = "Choose a product or search 13,384";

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
        <div className="combo" ref={box}>
          <input
            type="search"
            className="search"
            role="combobox"
            aria-expanded={open}
            aria-controls="product-options"
            aria-autocomplete="list"
            aria-activedescendant={active >= 0 ? `product-option-${active}` : undefined}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setOpen(true);
            }}
            onFocus={() => setOpen(true)}
            onClick={() => setOpen(true)}
            onKeyDown={onKeyDown}
            placeholder={placeholder}
            aria-label="Choose or search a product"
          />
          {open && (
            <ul className="results" id="product-options" role="listbox" ref={list}>
              <li className="heading" role="presentation">
                {searching ? "Search results" : "Products with the most questions"}
              </li>
              {waiting && <li className="muted">Searching…</li>}
              {searching && results?.length === 0 && <li className="muted">No products match.</li>}
              {options.map((p, i) => (
                <li
                  key={p.asin}
                  id={`product-option-${i}`}
                  role="option"
                  aria-selected={i === active}
                  className={["result", i === active && "active", p.asin === selected && "current"]
                    .filter(Boolean)
                    .join(" ")}
                  onMouseDown={(e) => e.preventDefault()}
                  onMouseEnter={() => setActive(i)}
                  onClick={() => pick(p.asin)}
                >
                  <span>{p.title}</span>
                  <span className="count">{p.n_questions} Q&amp;A</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}

function shortTitle(title: string): string {
  const head = title.split(/[,\-–(]/)[0].trim();
  return head.length > 32 ? head.slice(0, 32).trimEnd() + "…" : head;
}
