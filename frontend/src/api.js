const rawBaseUrl = (import.meta.env.VITE_API_BASE_URL || "").trim()
  || (import.meta.env.DEV ? "http://127.0.0.1:8000" : "");
export const API_BASE_URL = rawBaseUrl.replace(/\/+$/, "");

async function requestJson(path, options = {}) {
  if (!API_BASE_URL) {
    throw new Error("VITE_API_BASE_URL is not configured for this production build.");
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const errBody = await response.json();
      if (errBody && typeof errBody.detail === "string") {
        detail = errBody.detail;
      }
    } catch {
      // Keep default status message when body is not JSON.
    }
    throw new Error(detail);
  }

  return response.json();
}

export function fetchHealth() {
  return requestJson("/api/health");
}

export function fetchModels() {
  return requestJson("/api/models");
}

export function tokenizeText(text, model) {
  return requestJson("/api/tokenize", {
    method: "POST",
    body: JSON.stringify({ text, model }),
  });
}

export function compareTokenizers(text, model) {
  return requestJson("/api/compare", {
    method: "POST",
    body: JSON.stringify({ text, model }),
  });
}

