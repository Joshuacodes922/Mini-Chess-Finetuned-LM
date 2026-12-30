# ChessLM

**ChessLM: Fine-Tuning a Pre-Trained Language Model for AI-Based Chess Playing** is a small college project where a causal language model will learn to predict UCI chess moves from FEN positions. It is deliberately not presented as a professional chess engine.

**Published model:** [Heave123/qwen-chess](https://huggingface.co/Heave123/qwen-chess/tree/main)

## Screenshots

### Play interface

![ChessLM play interface](docs/images/chesslm-play-interface.png)

The React interface combines an interactive chessboard with opponent selection, game status, model response details, and move history.

### Opponent model selector

![ChessLM opponent model selector](docs/images/chesslm-model-selector.png)

Choose from the available fine-tuned DistilGPT2 and Qwen2.5-1.5B adapters.

### Game in progress

![ChessLM game in progress](docs/images/chesslm-game-in-progress.png)

During play, the app shows the current position, model-generated move, move history, and any newly generated text.

## Installation

Use Python 3.10 or newer, Node.js/npm, and an NVIDIA driver compatible with CUDA for GPU training/inference. Data preparation and tests can run on CPU.

### Python environment

Create and activate the virtual environment from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a CUDA-enabled PyTorch build (only `torch` is installed here; no torchvision or torchaudio is required), then install the remaining Python packages:

```powershell
python -m pip install --upgrade "torch>=2.6" --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

For CPU-only use, install normal PyTorch instead:

```powershell
python -m pip install --upgrade "torch>=2.6"
python -m pip install -r requirements.txt
```

`requirements.txt` includes the project/runtime and test packages: `python-chess`, PyTorch, Transformers, PEFT, Accelerate, bitsandbytes, FastAPI, Uvicorn, pytest, HTTPX, and safetensors. Pydantic is installed automatically with FastAPI.

Recent Transformers releases may try to load optional Hub kernels automatically. ChessLM disables those kernels explicitly in [train.py](/C:/Users/JoshuaS/Documents/chessLM/train.py) and [src/model_player.py](/C:/Users/JoshuaS/Documents/chessLM/src/model_player.py), so Triton is not required for this project. Do not install Triton solely to work around this traceback unless you intentionally configure and support a separate optional-kernel workflow.

Verify the environment:

```powershell
python -c "import chess, torch, transformers, peft, accelerate, fastapi, uvicorn, safetensors; print('imports OK'); print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())"
nvidia-smi
```

On Windows, `bitsandbytes`/QLoRA support can depend on the installed Python, Windows, and package versions; if QLoRA is unavailable, use the DistilGPT2 LoRA path or a supported Linux/WSL environment. To use only CPU data preparation or tests, bitsandbytes still may need to install successfully because it is in the requirements file.

### Frontend

Install the React/Vite dependencies:

```powershell
cd frontend
npm install
cd ..
```

## Planned stages

1. **Completed:** convert public PGN game sources into `FEN -> UCI` training examples.
2. **Implemented and data-ready:** fine-tune a pretrained causal language model with Transformers, PyTorch, LoRA, or 4-bit QLoRA.
3. **Implemented:** evaluate exact next-move accuracy, legal-model-move coverage, and fallback rate on a held-out split.
4. **Implemented:** serve the fine-tuned model through FastAPI and play through the React interface.

## Project layout

```text
ChessLM/
├── api.py                 # FastAPI React backend
├── src/data_prep.py       # PGN-to-training-example conversion
├── prepare_data.py         # Stage 2 command-line script
├── data/                  # future source PGNs and processed examples
├── models/                # future fine-tuned checkpoints
├── train.py               # LoRA and QLoRA fine-tuning
├── evaluate.py            # held-out accuracy and legal-move evaluation
└── tests/                 # focused data, training, API, and evaluation checks
```

## Stage 2: prepare training data

Before running this section, complete [Installation](#installation) and make sure `python-chess` is available (`python -c "import chess; print(chess.__version__)"`).

The model does **not** receive PGN. PGN is only a convenient public source of chess games. `prepare_data.py` walks through each game and, before every played move, writes one JSONL record such as:

```json
{"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "move_uci": "e2e4", "prompt": "FEN: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\\nMove:"}
```

Download a public PGN collection from a source whose licence permits your intended use, or export your own games, and save it under `data/raw/`. For a first two-day experiment, use a small `.pgn` or `.pgn.gz` file and limit conversion to roughly 10,000–50,000 examples. The script streams the source file, so it does not load the full PGN collection into memory.

```powershell
New-Item -ItemType Directory -Force data/raw
# Place your downloaded file at data/raw/games.pgn (or games.pgn.gz)
python prepare_data.py --input data/raw/games.pgn --max-examples 20000
```

For a no-download smoke test, the repository includes two tiny games:

```powershell
python prepare_data.py --input data/sample_games.pgn --output-dir data/processed/sample
```

This creates `data/processed/train.jsonl`, `validation.jsonl`, `test.jsonl`, and `metadata.json`. Entire games—not individual positions—are assigned deterministically to one split, preventing positions from a game appearing in both training and evaluation data.

To test the data pipeline:

```powershell
pytest -q
```

## Stage 3: fine-tune ChessLM

`train.py` fine-tunes a pretrained causal language model. The loss is masked over the FEN prompt, so it learns to generate only the UCI target move. With `--use-lora`, PEFT trains small adapter weights instead of all model weights.

The downloaded Lichess PGNs in this project are large. Start with 50,000 examples from one file; this is enough to demonstrate the full pipeline without an unnecessarily long first training run:

```powershell
python prepare_data.py `
  --input data/lichess_db_standard_rated_2014-08.pgn/lichess_db_standard_rated_2014-08.pgn `
  --output-dir data/processed/lichess_50k `
  --max-examples 50000
```

Install the Stage 3 packages and train on a Google Colab GPU (recommended) or a local CUDA-enabled environment. On a Windows NVIDIA machine, install a CUDA-enabled PyTorch build first; confirm that `CUDA: True` is printed before training:

```powershell
python -m pip uninstall -y torch
python -m pip install --upgrade "torch>=2.6" --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'); print('PyTorch CUDA:', torch.version.cuda)"
python -m pip install transformers peft accelerate
python train.py --data-dir data/processed/lichess_50k --use-lora
```

Use the CUDA 12.4 PyTorch index and confirm `torch.__version__` is 2.6 or newer and `PyTorch CUDA` is not `None`. If `torch.cuda.is_available()` remains `False`, run `nvidia-smi` first. If the NVIDIA driver is not shown, update/install the NVIDIA GPU driver and reboot before reinstalling PyTorch. If `nvidia-smi` works but PyTorch does not detect CUDA, make sure PyTorch was installed from the CUDA index above (not the CPU/default package), then restart the terminal and virtual environment.

The existing DistilGPT2 adapter remains at `models/chesslm-distilgpt2/`. Its `training_config.json` records its validation loss. Do not treat loss alone as chess strength: use the held-out evaluation described below.

## RTX 4050 experiment: QLoRA on Qwen2.5-1.5B

The QLoRA path is intended for the 6 GB RTX 4050 Laptop GPU in this machine. It loads the base model in 4-bit NF4 with double quantization, uses float16 computation, gradient checkpointing, and LoRA on all eligible linear layers. The example uses rank 8, alpha 16, dropout 0.05, batch size 1, gradient accumulation 16, sequence length 128, learning rate `2e-4`, three epochs, and seed 42. The effective training batch size is 16.

The completed run at `models/chesslm-qwen2.5-1.5b-qlora/` has three epoch checkpoints at steps 2462, 4924, and 7386. Its held-out test evaluation reports exact-match accuracy of 6.49%, with 60.82% model-generated legal moves and 39.18% fallback moves.

The fine-tuned adapter is published on Hugging Face:

- [Heave123/qwen-chess](https://huggingface.co/Heave123/qwen-chess/tree/main)

Install the requirements into the project virtual environment and confirm CUDA is available:

```powershell
.\.venv\Scripts\Activate.ps1
nvidia-smi
python -m pip uninstall -y torch
python -m pip install --upgrade "torch>=2.6" --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('PyTorch CUDA:', torch.version.cuda)"
```

The command sequence intentionally removes any CPU-only or too-old PyTorch build and installs a CUDA 12.4 build with PyTorch 2.6 or newer, then installs the remaining dependencies. If `nvidia-smi` does not list the RTX 4050 Laptop GPU, fix/update the NVIDIA GPU driver or Windows GPU configuration before troubleshooting PyTorch.

Train the new adapter:

```powershell
python train.py `
  --data-dir data/processed/lichess_50k `
  --model-name Qwen/Qwen2.5-1.5B `
  --model-revision 8faed761d45a263340a0528343f099c05c9a4323 `
  --use-qlora `
  --batch-size 1 `
  --gradient-accumulation-steps 16 `
  --epochs 3 `
  --learning-rate 2e-4 `
  --max-length 128 `
  --seed 42
```

When `--use-qlora` is selected, the default output is `models/chesslm-qwen2.5-1.5b-qlora/`. This is a separate directory; training it does not overwrite or delete `models/chesslm-distilgpt2/`. Specify `--output-dir` to choose another destination. For a short hardware/dependency smoke test before a full run, add `--max-train-examples 16 --max-validation-examples 8 --epochs 1 --output-dir models/chesslm-qwen2.5-1.5b-qlora-smoke`.

Each completed run writes `training_config.json` beside its adapter. It records the base-model revision, dataset metadata and split sizes, fine-tuning and quantization settings, seed, key hyperparameters, package versions, GPU, runtime, training log, and train/validation metrics. Keep this file with the experiment results; it is the run record, not a substitute for reporting the held-out test metrics.

## Held-out evaluation for research

`data/processed/lichess_50k/metadata.json` records the source PGN, 50,000-position total, and game-level train/validation/test splits (39,386 / 4,438 / 6,176 examples). Run the exact same held-out test split against all three adapters:

```powershell
python evaluate.py `
  --model-dir models/chesslm-distilgpt2 `
  --data-dir data/processed/lichess_50k `
  --split test

python evaluate.py `
  --model-dir models/chesslm-distilgpt2-matched `
  --data-dir data/processed/lichess_50k `
  --split test

python evaluate.py `
  --model-dir models/chesslm-qwen2.5-1.5b-qlora `
  --data-dir data/processed/lichess_50k `
  --split test
```

Each run writes its metrics to `<model-dir>/test_evaluation.json`; optional per-position predictions can be saved with `--predictions-output`. Use `exact_match_accuracy` as the primary next-move imitation score: it counts exact predictions over every test position, so random fallbacks do not count as correct. Also compare `model_legal_move_rate` (how often the model supplies a legal candidate) and `fallback_rate` (how often the random fallback was needed). Do not choose a winner based only on `exact_match_accuracy_on_model_moves`, since that conditional metric excludes fallbacks. Beam search matches the app's five-candidate move selection.

These scores measure how well each model imitates the recorded move in historical games, not general chess strength: a different but equally good move still counts as incorrect. To compare playing strength, run controlled matches against the same engine and settings. Do not tune on the held-out test split.

For a research write-up, report the model identifier/revision and license from its upstream model card, the data source and license, split metadata, hardware/software versions, all settings recorded in `training_config.json`, and the test metrics. The Lichess examples are positions from historical rated games, so results measure next-move imitation on this dataset—not general chess strength or engine-level play. Avoid tuning on the test split.

## React app — play against the fine-tuned model

The React client uses `react-chessboard` for an interactive board; FastAPI runs the Python model and chess rules. The 3-epoch Qwen2.5-1.5B QLoRA adapter is selected by default, with the original DistilGPT2 adapter and the matched 0.5-epoch DistilGPT2 adapter also available in the **Opponent model** selector. The selected adapter is loaded on demand, and only one adapter is cached at a time to limit GPU memory use. The first reply after switching models may take longer while it loads. The API validates generated UCI text against `python-chess` before returning it. If no generated candidate is legal, it chooses a random legal fallback and labels it visibly; the fallback is never presented as a model prediction. `CHESSLM_MODEL_DIR` remains available for legacy API requests without a `model_id` and otherwise defaults to the 3-epoch Qwen adapter.

Vite may choose another local port if `5173` is already in use; the API permits browser requests from `localhost` and `127.0.0.1` on local development ports.

In one terminal:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn api:app --reload --port 8000
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.
