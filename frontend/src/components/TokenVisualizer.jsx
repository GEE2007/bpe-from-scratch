import { useEffect, useState } from "react";

const PALETTE_COUNT = 6;

function visualizeWhitespace(display) {
  return display
    .replace(/ /g, "·")
    .replace(/\t/g, "→")
    .replace(/\n/g, "↵");
}

function formatInspectorDisplay(tok) {
  if (!tok.is_valid_utf8) {
    return tok.display;
  }
  if (tok.display === " ") return "· (space)";
  if (tok.display === "\n") return "↵ (newline)";
  if (tok.display === "\t") return "→ (tab)";
  return visualizeWhitespace(tok.display);
}

export default function TokenVisualizer({
  tokens = [],
  title,
  subtitle,
  emptyMessage = "Empty input produces 0 tokens.",
}) {
  const [selectedIndex, setSelectedIndex] = useState(null);

  useEffect(() => {
    setSelectedIndex(null);
  }, [tokens]);

  const selectedToken =
    selectedIndex !== null && selectedIndex < tokens.length
      ? tokens[selectedIndex]
      : null;

  return (
    <div className="visualizer">
      {(title || subtitle) && (
        <div className="visualizer-head">
          {title && <h3 className="subsection-title">{title}</h3>}
          {subtitle && <span className="visualizer-sub">{subtitle}</span>}
        </div>
      )}

      {tokens.length === 0 ? (
        <p className="empty-note">{emptyMessage}</p>
      ) : (
        <>
          <div className="token-strip" role="list" aria-label={title || "Tokenized output"}>
            {tokens.map((tok, index) => {
              const isSelected = selectedIndex === index;
              const paletteClass = tok.is_special
                ? "pill-special"
                : !tok.is_valid_utf8
                  ? "pill-partial"
                  : `pill-c${index % PALETTE_COUNT}`;
              const label = tok.is_valid_utf8
                ? visualizeWhitespace(tok.display)
                : tok.display;
              const endsWithNewline = tok.is_valid_utf8 && tok.display.endsWith("\n");

              return (
                <span key={`${tok.id}-${index}`} className="token-item" role="listitem">
                  <button
                    type="button"
                    className={`token-pill ${paletteClass}${isSelected ? " pill-selected" : ""}`}
                    aria-pressed={isSelected}
                    title={`#${index} | ID ${tok.id} | ${tok.bytes_hex.join(" ")}`}
                    onClick={() =>
                      setSelectedIndex((prev) => (prev === index ? null : index))
                    }
                  >
                    {label}
                  </button>
                  {endsWithNewline && <span className="token-break" aria-hidden="true" />}
                </span>
              );
            })}
          </div>

          <div className="token-legend" aria-label="Token legend">
            <span className="legend-item">
              <span className="legend-swatch pill-c0" /> Ordinary UTF-8
            </span>
            <span className="legend-item">
              <span className="legend-swatch pill-partial" /> Partial UTF-8 bytes
            </span>
            <span className="legend-item">
              <span className="legend-swatch pill-special" /> Special token
            </span>
            <span className="legend-item muted">
              Whitespace: <code>·</code> space · <code>↵</code> newline · <code>→</code> tab
            </span>
          </div>

          {selectedToken ? (
            <div className="token-inspector" role="region" aria-label="Selected token details">
              <div className="inspector-grid">
                <div>
                  <span className="inspector-label">Index</span>
                  <span className="inspector-val mono">#{selectedIndex}</span>
                </div>
                <div>
                  <span className="inspector-label">Token ID</span>
                  <span className="inspector-val mono">{selectedToken.id}</span>
                </div>
                <div>
                  <span className="inspector-label">Display Text</span>
                  <span className="inspector-val mono">
                    {formatInspectorDisplay(selectedToken)}
                  </span>
                </div>
                <div>
                  <span className="inspector-label">UTF-8 Validity</span>
                  <span className="inspector-val">
                    {selectedToken.is_valid_utf8 ? "Valid UTF-8" : "Partial bytes (invalid standalone)"}
                  </span>
                </div>
                <div>
                  <span className="inspector-label">Raw Bytes (hex)</span>
                  <span className="inspector-val mono">
                    {selectedToken.bytes_hex.join(" ")}
                  </span>
                </div>
                <div>
                  <span className="inspector-label">Special Token</span>
                  <span className="inspector-val">
                    {selectedToken.is_special ? "Yes" : "No"}
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <p className="inspector-hint">Click any token pill to inspect its ID, UTF-8 validity, and raw bytes.</p>
          )}
        </>
      )}
    </div>
  );
}
