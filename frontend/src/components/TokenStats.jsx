import TokenVisualizer from "./TokenVisualizer";

function formatDisplay(display) {
  if (display === " ") return "· (space)";
  if (display === "\n") return "↵ (newline)";
  if (display === "\t") return "→ (tab)";
  return display;
}

export default function TokenStats({ result }) {
  if (!result) {
    return (
      <section className="panel placeholder-panel">
        <p>Click <strong>Tokenize</strong> or <strong>Compare with cl100k_base</strong> to inspect tokens and statistics.</p>
      </section>
    );
  }

  return (
    <section className="panel" aria-label="Tokenization results">
      <div className="section-head">
        <h2>Tokenization Result</h2>
        <span className="model-tag">
          {result.model} · vocab {result.vocab_size.toLocaleString()}
        </span>
      </div>

      <div className="stats-grid">
        <div className="stat-card">
          <span className="stat-label">Tokens</span>
          <span className="stat-value">{result.token_count.toLocaleString()}</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">UTF-8 Bytes</span>
          <span className="stat-value">{result.byte_count.toLocaleString()}</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Characters</span>
          <span className="stat-value">{result.char_count.toLocaleString()}</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Bytes / Token</span>
          <span className="stat-value">{result.bytes_per_token.toFixed(2)}</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Chars / Token</span>
          <span className="stat-value">{result.chars_per_token.toFixed(2)}</span>
        </div>
      </div>

      <div className="subsection">
        <TokenVisualizer
          tokens={result.tokens}
          title="Colored Token View"
          subtitle={`${result.tokens.length} token${result.tokens.length === 1 ? "" : "s"}`}
        />
      </div>

      <div className="subsection">
        <h3 className="subsection-title">Token IDs</h3>
        <pre className="ids-block">{JSON.stringify(result.token_ids)}</pre>
      </div>

      <div className="subsection">
        <h3 className="subsection-title">
          Tokens ({result.tokens.length})
        </h3>
        {result.tokens.length === 0 ? (
          <p className="empty-note">Empty input produces 0 tokens.</p>
        ) : (
          <div className="table-wrap">
            <table className="token-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>ID</th>
                  <th>Display</th>
                  <th>Raw Bytes (hex)</th>
                  <th>Flags</th>
                </tr>
              </thead>
              <tbody>
                {result.tokens.map((tok, index) => (
                  <tr key={`${tok.id}-${index}`}>
                    <td className="mono muted">{index}</td>
                    <td className="mono">{tok.id}</td>
                    <td className="mono token-display">{formatDisplay(tok.display)}</td>
                    <td className="mono muted">{tok.bytes_hex.join(" ")}</td>
                    <td>
                      {tok.is_special && <span className="flag flag-special">special</span>}
                      {tok.is_valid_utf8 ? (
                        <span className="flag flag-utf8">UTF-8</span>
                      ) : (
                        <span className="flag flag-byte">partial bytes</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}

