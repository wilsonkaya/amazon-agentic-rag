import type { AskResponse } from "../api";
import DocText from "./DocText";

const WITHDRAWN: Record<string, string> = {
  not_settled: "the model judged that the documents don't settle the main question",
  empty_answer: "the answer was empty",
  no_citation: "it cited no document",
  fake_citation: "it cited a document it was never given",
  contact_details: "it contained a link, an email address or a phone number",
};

const YES_NO: Record<string, { label: string; tone: string }> = {
  yes: { label: "Yes", tone: "good" },
  no: { label: "No", tone: "neutral" },
  mixed: { label: "Customers disagree", tone: "warn" },
  unclear: { label: "Unclear", tone: "neutral" },
};

const seconds = (ms: number) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

export default function AnswerCard({ question, response }: { question: string; response: AskResponse }) {
  const answered = response.status === "answered";
  const refused = response.withdrawn_reason === "instruction_in_question";
  const cited = response.documents.filter((d) => d.cited);
  const others = response.documents.filter((d) => !d.cited);
  const yesNo = response.yes_no ? YES_NO[response.yes_no] : null;
  const t = response.timing_ms;

  return (
    <section className="card" aria-live="polite">
      <p className="asked">{question}</p>
      <div className="badges">
        <span className={answered ? "badge good" : "badge neutral"}>{answered ? "Answered" : "No answer yet"}</span>
        {yesNo && <span className={`badge ${yesNo.tone}`}>{yesNo.label}</span>}
      </div>

      <p className="answer">{response.answer}</p>
      {!answered && !refused && (
        <p className="muted">
          This product's listing and past questions don't answer this. The seller or other buyers can.
        </p>
      )}
      {refused && (
        <p className="withdrawn">
          Ask about the product only. Questions can't include instructions for the assistant.
        </p>
      )}
      {response.withdrawn_reason && !refused && (
        <p className="withdrawn">
          An answer was written and then withdrawn by the safety check:{" "}
          {WITHDRAWN[response.withdrawn_reason] ?? response.withdrawn_reason}.
        </p>
      )}
      <p className="muted small">
        {refused
          ? "Stopped before search"
          : response.cached
          ? "Served from the cache"
          : `${seconds(t.total)} · search ${seconds(t.search)} · model ${seconds(t.generation)}`}{" "}
        · {response.model}
      </p>

      {answered ? (
        <>
          <h3>Sources ({cited.length} cited)</h3>
          <div className="doc-list">
            {cited.map((d) => (
              <div key={d.id} className="doc cited">
                <DocText text={d.text} />
              </div>
            ))}
          </div>
          {others.length > 0 && (
            <details>
              <summary>
                Show the other {others.length} {others.length === 1 ? "document" : "documents"} it read
              </summary>
              <div className="doc-list">
                {others.map((d) => (
                  <div key={d.id} className="doc">
                    <DocText text={d.text} />
                  </div>
                ))}
              </div>
            </details>
          )}
        </>
      ) : response.documents.length === 0 ? null : (
        <>
          <h3>
            What it read ({response.documents.length} {response.documents.length === 1 ? "document" : "documents"})
          </h3>
          <div className="doc-list">
            {response.documents.map((d) => (
              <div key={d.id} className="doc">
                <DocText text={d.text} />
              </div>
            ))}
          </div>
        </>
      )}
    </section>
  );
}
