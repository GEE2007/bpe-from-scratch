import { useEffect, useState } from "react";
import { compareTokenizers, fetchHealth, fetchModels, tokenizeText } from "./api";
import Header from "./components/Header";
import ModelSelector from "./components/ModelSelector";
import TextInput from "./components/TextInput";
import TokenStats from "./components/TokenStats";
import ComparisonPanel from "./components/ComparisonPanel";

const DEFAULT_TEXT = "the cat नमस्ते दुनिया! hello_world 😀";

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);
  const [models, setModels] = useState([]);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [text, setText] = useState(DEFAULT_TEXT);
  const [tokenResult, setTokenResult] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [loadingAction, setLoadingAction] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let active = true;

    async function loadInitial() {
      try {
        const [healthData, modelsData] = await Promise.all([
          fetchHealth(),
          fetchModels(),
        ]);
        if (!active) return;
        setHealth(healthData);
        setHealthError(null);
        const list = modelsData.models || [];
        setModels(list);
        if (list.length > 0) {
          const preferred = list.find((m) => m.id === "bpe_v4096") || list[0];
          setSelectedModelId(preferred.id);
        }
      } catch (err) {
        if (!active) return;
        setHealthError(err.message);
        setError(`Could not connect to backend API: ${err.message}`);
      }
    }

    loadInitial();
    return () => {
      active = false;
    };
  }, []);

  async function runTokenize(modelId = selectedModelId, inputText = text) {
    if (!modelId) return;
    setLoadingAction("tokenize");
    setError(null);
    try {
      const data = await tokenizeText(inputText, modelId);
      setTokenResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingAction(null);
    }
  }

  async function runCompare(modelId = selectedModelId, inputText = text) {
    if (!modelId) return;
    setLoadingAction("compare");
    setError(null);
    try {
      const data = await compareTokenizers(inputText, modelId);
      setComparison(data);
      setTokenResult(data.custom);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingAction(null);
    }
  }

  function handleModelChange(nextModelId) {
    setSelectedModelId(nextModelId);
    if (comparison) {
      runCompare(nextModelId, text);
    } else if (tokenResult) {
      runTokenize(nextModelId, text);
    }
  }

  return (
    <div className="app-shell">
      <Header health={health} healthError={healthError} />

      {error && (
        <div className="error-banner" role="alert">
          <strong>Error:</strong> {error}
        </div>
      )}

      <main className="main-stack">
        <ModelSelector
          models={models}
          selectedModelId={selectedModelId}
          onChange={handleModelChange}
          disabled={Boolean(loadingAction)}
        />

        <TextInput
          text={text}
          onChange={setText}
          onTokenize={() => runTokenize()}
          onCompare={() => runCompare()}
          loadingAction={loadingAction}
          disabled={!selectedModelId}
        />

        <ComparisonPanel comparison={comparison} />
        <TokenStats result={tokenResult} />
      </main>
    </div>
  );
}

