export default function Header({ health, healthError }) {
  let statusClass = "status-checking";
  let statusLabel = "Connecting…";

  if (healthError) {
    statusClass = "status-offline";
    statusLabel = "API offline";
  } else if (health) {
    statusClass = "status-online";
    statusLabel = `API online · ${health.models_loaded} models`;
  }

  return (
    <header className="header">
      <div>
        <div className="eyebrow">bpe-from-scratch</div>
        <h1>BPE Tokenizer Playground</h1>
        <p className="subtitle">
          Experiment with byte-level BPE models on English, Hindi, and mixed-language text,
          and compare tokenization efficiency against <code>cl100k_base</code>.
        </p>
      </div>
      <div className={`status-pill ${statusClass}`} role="status" aria-live="polite">
        <span className="status-dot" />
        <span>{statusLabel}</span>
      </div>
    </header>
  );
}

