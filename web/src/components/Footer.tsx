export default function Footer() {
  return (
    <footer>
      <p>
        Answers summarise what the seller's listing and other customers wrote. They are not advice, and they can be
        wrong.
      </p>
      <p>
        Data: <a href="https://registry.opendata.aws/amazon-pqa/">Amazon-PQA</a>, masks category, under the{" "}
        <a href="https://cdla.dev/permissive-1-0/">CDLA-Permissive 1.0</a> licence. The data was cleaned and
        deduplicated for this project. Rozen et al.,{" "}
        <a href="https://www.aclweb.org/anthology/2021.naacl-main.23">
          Answering Product-Questions by Utilizing Questions from Other Contextually Similar Products
        </a>
        , NAACL 2021.
      </p>
      <p>
        An independent project, not affiliated with or endorsed by Amazon. Questions and answers are logged to improve
        the system and stored with a tracing service (Langfuse), without your address.
      </p>
    </footer>
  );
}
