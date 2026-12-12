import type { AnswerDocument, AskResponse } from "../api";
import DocText from "./DocText";

const YES_NO: Record<string, { label: string; tone: string }> = {
  yes: { label: "Yes", tone: "good" },
  no: { label: "No", tone: "neutral" },
  mixed: { label: "Customers disagree", tone: "warn" },
  unclear: { label: "Unclear", tone: "neutral" },
};

const seconds = (ms: number) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

const plural = (n: number) => `${n} ${n === 1 ? "document" : "documents"}`;

function Documents({ docs, cited = false }: { docs: AnswerDocument[]; cited?: boolean }) {
  return (
    <div className="doc-list">
      {docs.map((d) => (
        <div key={d.id} className={cited ? "doc cited" : "doc"}>
          <DocText text={d.text} />
        </div>
      ))}
    </div>
  );
}

export default function AnswerCard({ question, response }: { question: string; response: AskResponse }) {
  const { status, documents } = response;
  const questionRefused = response.withdrawn_reason === "instruction_in_question";
  const cited = documents.filter((d) => d.cited);
  const others = documents.filter((d) => !d.cited);
  const yesNo = response.yes_no ? YES_NO[response.yes_no] : null;
  const t = response.timing_ms;
  const timing = questionRefused
    ? "Stopped before search"
    : response.cached
    ? "Served from the cache"
    : `${seconds(t.total)} · search ${seconds(t.search)} · model ${seconds(t.generation)}`;

  return (
    <section className="card" aria-live="polite">
      <p className="asked">{question}</p>
      <div className="badges">
        {status === "answered" && <span className="badge good">Answered</span>}
        {status === "not_answered" && <span className="badge neutral">No answer yet</span>}
        {status === "blocked" && (
          <span className="badge warn">{questionRefused ? "Question not accepted" : "Answer withheld"}</span>
        )}
        {yesNo && <span className={`badge ${yesNo.tone}`}>{yesNo.label}</span>}
      </div>

      {status === "answered" && <p className="answer">{response.answer}</p>}
      {status === "not_answered" && (
        <p className="answer plain">
          This product's listing and past questions don't answer this. The seller or other buyers can.
        </p>
      )}
      {status === "blocked" && (
        <p className="warning" role="alert">
          {response.answer}
        </p>
      )}
      <p className="muted small">
        {timing} · {response.model}
      </p>

      {status === "answered" && (
        <>
          <h3>Sources ({cited.length} cited)</h3>
          <Documents docs={cited} cited />
          {others.length > 0 && (
            <details>
              <summary>Show the other {plural(others.length)} it read</summary>
              <Documents docs={others} />
            </details>
          )}
        </>
      )}
      {status === "not_answered" && documents.length > 0 && (
        <>
          <h3>What it read ({plural(documents.length)})</h3>
          <Documents docs={documents} />
        </>
      )}
      {status === "blocked" && documents.length > 0 && (
        <details>
          <summary>Show the {plural(documents.length)} it read</summary>
          <Documents docs={documents} />
        </details>
      )}
    </section>
  );
}
