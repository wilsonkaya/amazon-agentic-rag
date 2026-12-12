interface Props {
  question: string;
  onChange: (text: string) => void;
  onSubmit: (text: string) => void;
  loading: boolean;
  examples: string[];
}

export default function AskBox({ question, onChange, onSubmit, loading, examples }: Props) {
  const length = question.trim().length;
  const tooShort = length > 0 && length < 3;
  return (
    <section className="card">
      <form
        className="ask-row"
        onSubmit={(e) => {
          e.preventDefault();
          if (length >= 3) onSubmit(question);
        }}
      >
        <input
          type="text"
          value={question}
          maxLength={300}
          onChange={(e) => onChange(e.target.value)}
          placeholder="Does it work with 220V?"
          aria-label="Your question about this product"
        />
        <button type="submit" className="primary" disabled={loading || length < 3}>
          {loading ? "Asking…" : "Ask"}
        </button>
      </form>
      {tooShort && <p className="muted small">Enter at least 3 characters.</p>}
      {examples.length > 0 && (
        <div className="examples">
          <span className="muted small">Real customer questions the system has never seen:</span>
          <div className="chips">
            {examples.map((text) => (
              <button key={text} type="button" className="chip" disabled={loading} onClick={() => onSubmit(text)}>
                {text}
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
