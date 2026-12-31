const SAMPLES = [
  {
    label: "English",
    text: "The quick brown fox jumps over the lazy dog. Tokenization turns raw text into IDs.",
  },
  {
    label: "Hindi",
    text: "नमस्ते दुनिया, आप कैसे हैं? हिंदी और देवनागरी टोकनाइज़ेशन का परीक्षण।",
  },
  {
    label: "Mixed",
    text: "Python में hello_world और नमस्ते दुनिया को एक साथ tokenize करें!",
  },
  {
    label: "Emoji & Code",
    text: "def greet(user_name): return f\"Hi {user_name}! 😀🚀 2026\"",
  },
];

const encoder = new TextEncoder();

export default function TextInput({
  text,
  onChange,
  onTokenize,
  onCompare,
  loadingAction,
  disabled,
}) {
  const charCount = [...text].length;
  const byteCount = encoder.encode(text).length;
  const isBusy = Boolean(loadingAction);

  return (
    <section className="panel" aria-label="Text input">
      <div className="section-head">
        <label htmlFor="tokenizer-input" className="field-label">
          Input text
        </label>
        <div className="sample-buttons" aria-label="Sample inputs">
          {SAMPLES.map((sample) => (
            <button
              key={sample.label}
              type="button"
              className="btn-ghost"
              onClick={() => onChange(sample.text)}
              disabled={isBusy}
            >
              {sample.label}
            </button>
          ))}
          <button
            type="button"
            className="btn-ghost"
            onClick={() => onChange("")}
            disabled={isBusy || text.length === 0}
          >
            Clear
          </button>
        </div>
      </div>

      <textarea
        id="tokenizer-input"
        className="text-area"
        rows={5}
        value={text}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Enter English, Hindi, code, punctuation, or emoji text…"
        spellCheck={false}
      />

      <div className="input-footer">
        <div className="live-counts">
          <span>
            <strong>{charCount.toLocaleString()}</strong> chars
          </span>
          <span className="dot-sep">·</span>
          <span>
            <strong>{byteCount.toLocaleString()}</strong> UTF-8 bytes
          </span>
        </div>

        <div className="action-buttons">
          <button
            type="button"
            className="btn-primary"
            onClick={onTokenize}
            disabled={disabled || isBusy}
          >
            {loadingAction === "tokenize" ? "Tokenizing…" : "Tokenize"}
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={onCompare}
            disabled={disabled || isBusy}
          >
            {loadingAction === "compare" ? "Comparing…" : "Compare with cl100k_base"}
          </button>
        </div>
      </div>
    </section>
  );
}

