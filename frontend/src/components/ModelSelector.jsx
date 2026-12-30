export default function ModelSelector({ models, selectedModelId, onChange, disabled }) {
  const activeModel = models.find((m) => m.id === selectedModelId) || null;

  return (
    <section className="panel model-panel" aria-label="Model selection">
      <div className="model-row">
        <div className="field-group">
          <label htmlFor="model-select" className="field-label">
            BPE Model
          </label>
          <select
            id="model-select"
            className="select-input"
            value={selectedModelId}
            onChange={(e) => onChange(e.target.value)}
            disabled={disabled || models.length === 0}
          >
            {models.length === 0 ? (
              <option value="">No models loaded</option>
            ) : (
              models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label} — {m.vocab_size.toLocaleString()} tokens ({m.id})
                </option>
              ))
            )}
          </select>
        </div>

        {activeModel && (
          <div className="model-meta">
            <span className="meta-chip">
              <strong>Selected:</strong> {activeModel.id}
            </span>
            <span className="meta-chip">
              <strong>Vocab:</strong> {activeModel.vocab_size.toLocaleString()}
            </span>
            <span className="meta-chip">
              <strong>Merges:</strong> {activeModel.merges_count.toLocaleString()}
            </span>
            <span className="meta-chip">
              <strong>Special:</strong> {Object.keys(activeModel.special_tokens || {}).length}
            </span>
          </div>
        )}
      </div>
    </section>
  );
}

