import TokenVisualizer from "./TokenVisualizer";

export default function ComparisonPanel({ comparison }) {
  if (!comparison) {
    return null;
  }

  const { custom, tiktoken, token_ratio: ratio, byte_count, char_count } = comparison;

  return (
    <section className="panel comparison-panel" aria-label="Comparison with tiktoken">
      <div className="section-head">
        <h2>Comparison: {custom.model} vs. {tiktoken.encoding}</h2>
        <span className="model-tag">
          Ratio (custom / {tiktoken.encoding}): <strong>{ratio.toFixed(2)}x</strong>
        </span>
      </div>

      <div className="compare-grid">
        <div className="compare-card">
          <h3>{custom.model}</h3>
          <p className="compare-vocab">Vocab size: {custom.vocab_size.toLocaleString()}</p>
          <dl className="compare-metrics">
            <div>
              <dt>Tokens</dt>
              <dd>{custom.token_count.toLocaleString()}</dd>
            </div>
            <div>
              <dt>Bytes / Token</dt>
              <dd>{custom.bytes_per_token.toFixed(2)}</dd>
            </div>
            <div>
              <dt>Chars / Token</dt>
              <dd>{custom.chars_per_token.toFixed(2)}</dd>
            </div>
          </dl>
        </div>

        <div className="compare-card compare-card-ref">
          <h3>tiktoken ({tiktoken.encoding})</h3>
          <p className="compare-vocab">Vocab size: {tiktoken.vocab_size.toLocaleString()}</p>
          <dl className="compare-metrics">
            <div>
              <dt>Tokens</dt>
              <dd>{tiktoken.token_count.toLocaleString()}</dd>
            </div>
            <div>
              <dt>Bytes / Token</dt>
              <dd>{tiktoken.bytes_per_token.toFixed(2)}</dd>
            </div>
            <div>
              <dt>Chars / Token</dt>
              <dd>{tiktoken.chars_per_token.toFixed(2)}</dd>
            </div>
          </dl>
        </div>
      </div>

      <div className="compare-visuals">
        <div className="compare-visual-box">
          <TokenVisualizer
            tokens={custom.tokens}
            title={custom.model}
            subtitle={`${custom.token_count.toLocaleString()} tokens · vocab ${custom.vocab_size.toLocaleString()}`}
          />
        </div>
        <div className="compare-visual-box compare-visual-ref">
          <TokenVisualizer
            tokens={tiktoken.tokens}
            title={`tiktoken (${tiktoken.encoding})`}
            subtitle={`${tiktoken.token_count.toLocaleString()} tokens · vocab ${tiktoken.vocab_size.toLocaleString()}`}
          />
        </div>
      </div>

      <p className="compare-note">
        Input size: <strong>{char_count.toLocaleString()}</strong> chars,{" "}
        <strong>{byte_count.toLocaleString()}</strong> UTF-8 bytes. This compares
        tokenization efficiency on the given input only—not language-model quality—and
        reflects very different vocabulary sizes and training corpora.
      </p>
    </section>
  );
}

