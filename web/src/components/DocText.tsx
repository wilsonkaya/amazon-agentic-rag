const LABEL = /^(Question|Answer|Product|Brand|Features|Description):\s*/;

export default function DocText({ text }: { text: string }) {
  return (
    <div className="doc-text">
      {text.split("\n").map((line, i) => {
        const match = line.match(LABEL);
        if (!match) return <p key={i}>{line}</p>;
        return (
          <p key={i}>
            <span className="doc-label">{match[1]}</span> {line.slice(match[0].length)}
          </p>
        );
      })}
    </div>
  );
}
