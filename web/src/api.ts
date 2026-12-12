export interface ProductSummary {
  asin: string;
  title: string;
  brand: string | null;
  n_questions: number;
}

export interface ProductDocument {
  id: string;
  doc_type: "product" | "qa";
  text: string;
}

export interface ProductDetail extends ProductSummary {
  listing: string | null;
  questions: ProductDocument[];
  example_questions: string[];
}

export interface AnswerDocument extends ProductDocument {
  cited: boolean;
}

export interface AskResponse {
  status: "answered" | "not_answered" | "blocked";
  answer: string;
  yes_no: "yes" | "no" | "mixed" | "unclear" | null;
  withdrawn_reason: string | null;
  documents: AnswerDocument[];
  timing_ms: { search: number; generation: number; total: number };
  cached: boolean;
  model: string;
  prompt_version: string;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

const BASE = import.meta.env.VITE_API_BASE ?? "/api";

const FALLBACK: Record<number, string> = {
  404: "That product isn't in the dataset.",
  422: "The question must be 3 to 300 characters long.",
  429: "Too many questions. Wait a minute and try again.",
  503: "The answering model didn't respond. Try again.",
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(BASE + path, init);
  } catch {
    throw new ApiError(0, "Can't reach the server. Check that the API is running.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : null;
    throw new ApiError(response.status, detail ?? FALLBACK[response.status] ?? "Something went wrong. Try again.");
  }
  return response.json() as Promise<T>;
}

export const getFeatured = () => request<ProductSummary[]>("/products/featured");

export const getPopular = () => request<ProductSummary[]>("/products/popular");

export const searchProducts = (query: string, signal?: AbortSignal) =>
  request<ProductSummary[]>(`/products?query=${encodeURIComponent(query)}&limit=8`, { signal });

export const getProduct = (asin: string) => request<ProductDetail>(`/products/${encodeURIComponent(asin)}`);

export const ask = (asin: string, question: string) =>
  request<AskResponse>("/ask", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ asin, question }),
  });
