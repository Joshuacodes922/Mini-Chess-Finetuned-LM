import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Chess } from "chess.js";
import { Chessboard } from "react-chessboard";
import "./styles.css";

const API_BASE = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");
const PIECE_GLYPHS = {
  wk: "♔",
  wq: "♕",
  wr: "♖",
  wb: "♗",
  wn: "♘",
  wp: "♙",
  bk: "♚",
  bq: "♛",
  br: "♜",
  bb: "♝",
  bn: "♞",
  bp: "♟",
};

function copyGame(game) {
  const copy = new Chess();
  for (const move of game.history({ verbose: true })) {
    copy.move({ from: move.from, to: move.to, promotion: move.promotion });
  }
  return copy;
}

function gameStatus(game, thinking) {
  if (thinking) return { title: "ChessLM is thinking", detail: "Finding a legal reply…", tone: "thinking" };
  if (game.isCheckmate()) {
    const winner = game.turn() === "w" ? "Black" : "White";
    return { title: "Checkmate", detail: `${winner} wins the game.`, tone: "finished" };
  }
  if (game.isStalemate()) return { title: "Draw", detail: "Stalemate — no legal moves remain.", tone: "finished" };
  if (game.isThreefoldRepetition()) return { title: "Draw", detail: "Threefold repetition.", tone: "finished" };
  if (game.isInsufficientMaterial()) return { title: "Draw", detail: "Insufficient material to checkmate.", tone: "finished" };
  if (game.isDrawByFiftyMoves()) return { title: "Draw", detail: "The fifty-move rule applies.", tone: "finished" };
  if (game.isCheck()) {
    const side = game.turn() === "w" ? "White" : "Black";
    return { title: `${side} is in check`, detail: `${side} must respond to check.`, tone: "check" };
  }
  return game.turn() === "w"
    ? { title: "Your move", detail: "Play as White.", tone: "active" }
    : { title: "ChessLM to move", detail: "You play White.", tone: "active" };
}

function MoveHistory({ moves }) {
  const rows = [];
  for (let index = 0; index < moves.length; index += 2) {
    rows.push({
      number: Math.floor(index / 2) + 1,
      white: moves[index],
      black: moves[index + 1],
    });
  }
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "nearest" });
  }, [moves.length]);

  if (rows.length === 0) {
    return <p className="empty-history">The opening position. Your first move starts the game.</p>;
  }

  return (
    <div className="move-list" role="table" aria-label="Move history">
      {rows.map((row, index) => (
        <div className={`move-row${index === rows.length - 1 ? " latest" : ""}`} role="row" key={row.number}>
          <span className="move-number" role="cell">{row.number}.</span>
          <span className="move-san" role="cell">{row.white.san}</span>
          <span className="move-san" role="cell">{row.black?.san || "·"}</span>
        </div>
      ))}
      <div ref={endRef} />
    </div>
  );
}

function Captures({ moves }) {
  const capturedBy = (color) => moves
    .filter((move) => move.color === color && move.captured)
    .map((move) => PIECE_GLYPHS[`${color === "w" ? "b" : "w"}${move.captured}`]);

  const whiteCaptures = capturedBy("w");
  const blackCaptures = capturedBy("b");

  return (
    <div className="captures">
      <div className="capture-row">
        <span className="capture-label">You</span>
        <span className="capture-pieces" aria-label={`Captured ${whiteCaptures.length} pieces`}>
          {whiteCaptures.length ? whiteCaptures.join(" ") : <span className="capture-empty">—</span>}
        </span>
      </div>
      <div className="capture-row">
        <span className="capture-label">ChessLM</span>
        <span className="capture-pieces" aria-label={`Captured ${blackCaptures.length} pieces`}>
          {blackCaptures.length ? blackCaptures.join(" ") : <span className="capture-empty">—</span>}
        </span>
      </div>
    </div>
  );
}

function App() {
  const [game, setGame] = useState(() => new Chess());
  const [thinking, setThinking] = useState(false);
  const [aiResponse, setAiResponse] = useState(null);
  const [promotion, setPromotion] = useState(null);
  const [apiStatus, setApiStatus] = useState("checking");
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("");
  const [modelsError, setModelsError] = useState("");
  const requestId = useRef(0);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      fetch(`${API_BASE}/api/health`, { signal: controller.signal }),
      fetch(`${API_BASE}/api/models`, { signal: controller.signal }),
    ])
      .then(([healthResponse, modelsResponse]) => {
        if (!healthResponse.ok || !modelsResponse.ok) throw new Error("ChessLM API is unavailable.");
        return modelsResponse.json();
      })
      .then((availableModels) => {
        if (!Array.isArray(availableModels)) throw new Error("ChessLM returned an invalid model list.");
        const available = availableModels.filter((model) => model.available);
        setModels(availableModels);
        setSelectedModel((current) => (
          available.some((model) => model.id === current)
            ? current
            : available.find((model) => model.id === "qwen2.5-1.5b-qlora")?.id || available[0]?.id || ""
        ));
        setModelsError(available.length ? "" : "No fine-tuned model adapters are available.");
        setApiStatus("online");
      })
      .catch((error) => {
        if (error.name !== "AbortError") {
          setApiStatus("offline");
          setModelsError(error.message || "Could not load the model list.");
        }
      });
    return () => controller.abort();
  }, []);

  const requestAiMove = async (position, modelId) => {
    const activeRequest = ++requestId.current;
    setThinking(true);
    try {
      const response = await fetch(`${API_BASE}/api/ai-move`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fen: position.fen(), model_id: modelId }),
      });
      setApiStatus("online");
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "ChessLM could not make a move.");
      if (typeof payload.move !== "string" || !/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(payload.move)) {
        throw new Error("ChessLM returned a move in an invalid format.");
      }

      const next = copyGame(position);
      const move = next.move({
        from: payload.move.slice(0, 2),
        to: payload.move.slice(2, 4),
        promotion: payload.move[4],
      });
      if (!move) throw new Error("ChessLM returned an illegal move.");
      if (activeRequest !== requestId.current) return;
      setGame(next);
      setAiResponse(payload);
    } catch (error) {
      if (activeRequest !== requestId.current) return;
      if (error instanceof TypeError) setApiStatus("offline");
      setAiResponse({ source: "error", detail: error.message || "ChessLM request failed." });
    } finally {
      if (activeRequest === requestId.current) setThinking(false);
    }
  };

  const playHumanMove = (from, to, promotionPiece = "q") => {
    if (!selectedModel || thinking || game.isGameOver() || game.turn() !== "w") return false;
    const next = copyGame(game);
    try {
      const move = next.move({ from, to, promotion: promotionPiece });
      if (!move) return false;
    } catch {
      return false;
    }
    setGame(next);
    setAiResponse(null);
    if (!next.isGameOver()) requestAiMove(next, selectedModel);
    return true;
  };

  const onPieceDrop = (from, to, piece) => {
    if (piece === "wP" && to[1] === "8") {
      const legalPromotion = game.moves({ square: from, verbose: true })
        .some((move) => move.to === to && move.promotion);
      if (!legalPromotion) return false;
      setPromotion({ from, to });
      return false;
    }
    return playHumanMove(from, to);
  };

  const restart = () => {
    requestId.current += 1;
    setGame(new Chess());
    setAiResponse(null);
    setPromotion(null);
    setThinking(false);
  };

  const history = game.history({ verbose: true });
  const status = gameStatus(game, thinking);
  const selectedModelInfo = models.find((model) => model.id === selectedModel);
  const responseModelInfo = models.find((model) => model.id === aiResponse?.model_id);
  const lastMove = history[history.length - 1];
  const squareHighlights = lastMove
    ? {
        [lastMove.from]: { backgroundColor: "rgba(246, 205, 91, 0.42)" },
        [lastMove.to]: { backgroundColor: "rgba(246, 205, 91, 0.58)" },
      }
    : {};

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="ChessLM home">
          <span className="brand-mark" aria-hidden="true">♞</span>
          <span>Chess<span className="brand-light">LM</span></span>
        </a>
        <div className={`connection ${apiStatus}`} aria-live="polite">
          <span className="connection-dot" />
          {apiStatus === "checking" ? "Connecting to API" : apiStatus === "online" ? "API connected" : "API unavailable"}
        </div>
      </header>

      <section className="intro">
        <div>
          <p className="eyebrow">A language model at the board</p>
          <h1>Play a game.<br /><span>See what it learns.</span></h1>
        </div>
        <p className="intro-note">
          You take White. ChessLM predicts Black’s next move from the current position using your fine-tuned model.
        </p>
      </section>

      <section className="game-layout" aria-label="Chess game">
        <div className="board-column">
          <div className="board-card">
            <div className="board-topline">
              <div className="player-tag">
                <span className="player-piece white-piece">♔</span>
                <span><strong>You</strong><small>White</small></span>
              </div>
              <span className="vs">VS</span>
              <div className="player-tag opponent">
                <span className="player-piece black-piece">♚</span>
                <span><strong>ChessLM</strong><small>{selectedModelInfo?.name || "Choose a model"}</small></span>
              </div>
            </div>
            <div className="board-wrap">
              <Chessboard
                id="ChessLM-board"
                position={game.fen()}
                onPieceDrop={onPieceDrop}
                boardOrientation="white"
                arePiecesDraggable={Boolean(selectedModel) && !thinking && !game.isGameOver() && game.turn() === "w"}
                customSquareStyles={squareHighlights}
                customBoardStyle={{ borderRadius: "5px", overflow: "hidden" }}
                customDarkSquareStyle={{ backgroundColor: "#74927b" }}
                customLightSquareStyle={{ backgroundColor: "#e8eadf" }}
              />
              {promotion && (
                <div className="promotion" role="dialog" aria-modal="true" aria-label="Choose promotion piece">
                  <p className="promotion-title">Promote your pawn</p>
                  <p className="promotion-subtitle">Choose a piece for the final rank.</p>
                  <div className="promotion-options">
                    {["q", "r", "b", "n"].map((piece) => (
                      <button
                        key={piece}
                        aria-label={`Promote to ${({ q: "queen", r: "rook", b: "bishop", n: "knight" })[piece]}`}
                        onClick={() => {
                          playHumanMove(promotion.from, promotion.to, piece);
                          setPromotion(null);
                        }}
                      >
                        {({ q: "♕", r: "♖", b: "♗", n: "♘" })[piece]}
                      </button>
                    ))}
                  </div>
                  <button className="promotion-cancel" onClick={() => setPromotion(null)}>Cancel</button>
                </div>
              )}
            </div>
            <div className="board-footer">
              <span className={`turn-indicator ${status.tone}`}><span className="turn-dot" />{status.title}</span>
              <span className="board-hint">{thinking ? "Waiting for the model…" : "Drag a piece to make your move"}</span>
            </div>
          </div>
          <div className="capture-card">
            <div>
              <p className="section-label">Pieces captured</p>
              <p className="capture-caption">A running tally for this game</p>
            </div>
            <Captures moves={history} />
          </div>
        </div>

        <aside className="side-column">
          <section className="panel model-select-panel">
            <label className="section-label" htmlFor="opponent-model">Opponent model</label>
            <select
              id="opponent-model"
              className="model-select"
              value={selectedModel}
              disabled={thinking || !models.some((model) => model.available)}
              onChange={(event) => setSelectedModel(event.target.value)}
            >
              {!selectedModel && (
                <option value="" disabled>
                  {modelsError && models.length === 0 ? "Could not load models" : "No available models"}
                </option>
              )}
              {models.map((model) => (
                <option key={model.id} value={model.id} disabled={!model.available}>
                  {model.name} — {model.description}{model.available ? "" : " (not found)"}
                </option>
              ))}
            </select>
            <p className={`model-select-hint${modelsError ? " warning-text" : ""}`}>
              {modelsError || "Applies to your next turn. Switching models may take a moment to load."}
            </p>
          </section>

          <section className={`status-card ${status.tone}`} aria-live="polite">
            <div className="status-heading">
              <span className="status-icon" aria-hidden="true">{status.tone === "finished" ? "✦" : status.tone === "check" ? "!" : "♟"}</span>
              <div><p className="section-label">Game status</p><h2>{status.title}</h2></div>
            </div>
            <p className="status-detail">{status.detail}</p>
            <button className="new-game" onClick={restart}>
              <span aria-hidden="true">↻</span> New game
            </button>
          </section>

          <section className="panel model-panel">
            <div className="panel-heading">
              <div><p className="section-label">Last response</p><h2>{responseModelInfo?.name || "Model move"}</h2></div>
              <span className={`response-badge ${aiResponse?.source || "idle"}`}>
                {aiResponse?.source === "model" ? "MODEL" : aiResponse?.source === "fallback" ? "FALLBACK" : aiResponse?.source === "error" ? "ERROR" : "READY"}
              </span>
            </div>
            {!aiResponse && <p className="panel-copy">ChessLM’s move and generated text will appear here after you play.</p>}
            {aiResponse?.source === "model" && (
              <>
                <p className="response-detail">{aiResponse.detail}</p>
                <div className="generated-text"><span>Generated text</span><code>{aiResponse.generated_text || "(empty)"}</code></div>
              </>
            )}
            {aiResponse?.source === "fallback" && (
              <>
                <p className="response-detail warning-text">{aiResponse.detail}</p>
                <div className="generated-text"><span>Model candidates</span><code>{aiResponse.generated_text || "(no text generated)"}</code></div>
              </>
            )}
            {aiResponse?.source === "error" && <p className="response-detail warning-text">{aiResponse.detail}</p>}
          </section>

          <section className="panel history-panel">
            <div className="panel-heading history-heading">
              <div><p className="section-label">The game so far</p><h2>Move history</h2></div>
              <span className="move-count">{history.length} {history.length === 1 ? "move" : "moves"}</span>
            </div>
            <div className="history-column-labels" aria-hidden="true"><span>#</span><span>White</span><span>Black</span></div>
            <MoveHistory moves={history} />
          </section>
          <p className="fine-print"><span aria-hidden="true">◈</span> Every model move is checked for legality before it reaches the board.</p>
        </aside>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
