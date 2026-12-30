"""Fine-tune a pretrained causal language model to predict UCI moves from FEN.

Example (GPU/Colab):
    python train.py --data-dir data/processed/lichess_50k --use-lora

This trains a language model; it does not call a chess engine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from src.training import read_jsonl, target_text


class ChessMoveDataset(Dataset):
    """Tokenized prompts whose loss is computed only over the UCI target tokens."""

    def __init__(self, records: list[dict[str, str]], tokenizer, max_length: int) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        prompt_ids = self.tokenizer(record["prompt"], add_special_tokens=False)["input_ids"]
        answer_ids = self.tokenizer(
            target_text(record["move_uci"], self.tokenizer.eos_token), add_special_tokens=False
        )["input_ids"]
        input_ids = (prompt_ids + answer_ids)[-self.max_length :]
        prompt_length = min(len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_length + input_ids[prompt_length:]
        return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels)}


class ChessDataCollator:
    """Pad input IDs and mask padding from causal-LM loss."""

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_size = max(item["input_ids"].shape[0] for item in features)
        batch_input_ids, batch_labels, batch_attention = [], [], []
        for item in features:
            size = item["input_ids"].shape[0]
            padding = max_size - size
            batch_input_ids.append(torch.cat((item["input_ids"], torch.full((padding,), self.tokenizer.pad_token_id))))
            batch_labels.append(torch.cat((item["labels"], torch.full((padding,), -100))))
            batch_attention.append(torch.cat((torch.ones(size, dtype=torch.long), torch.zeros(padding, dtype=torch.long))))
        return {
            "input_ids": torch.stack(batch_input_ids),
            "labels": torch.stack(batch_labels),
            "attention_mask": torch.stack(batch_attention),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a causal LM on FEN-to-UCI examples.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/lichess_50k"))
    parser.add_argument("--model-name", default="distilgpt2", help="Hugging Face pretrained causal model")
    parser.add_argument("--model-revision", default=None, help="Optional Hugging Face revision or commit SHA")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (auto-named when omitted)")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-lora", action="store_true", help="Train LoRA adapters instead of all model weights")
    parser.add_argument(
        "--use-qlora",
        action="store_true",
        help="Load the base model in 4-bit NF4 and train LoRA adapters (requires CUDA and bitsandbytes)",
    )
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-train-examples", type=int, default=None, help="Optional debugging cap")
    parser.add_argument("--max-validation-examples", type=int, default=None, help="Optional debugging cap")
    return parser.parse_args()


def _output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    if args.use_qlora:
        model_name = args.model_name.rstrip("/").split("/")[-1].lower()
        return Path("models") / f"chesslm-{model_name}-qlora"
    return Path("models/chesslm-distilgpt2")


def _load_model(args: argparse.Namespace, tokenizer):
    from peft import LoraConfig, TaskType, get_peft_model

    quantization = None
    if args.use_qlora:
        if not torch.cuda.is_available():
            raise SystemExit("QLoRA requires a CUDA-enabled NVIDIA GPU.")
        try:
            import bitsandbytes  # noqa: F401
            from peft import prepare_model_for_kbit_training
            from transformers import BitsAndBytesConfig
        except ImportError as error:
            raise SystemExit("QLoRA requires bitsandbytes. Install it with: pip install bitsandbytes") from error

        quantization = {
            "load_in_4bit": True,
            "quant_type": "nf4",
            "double_quantization": True,
            "compute_dtype": "float16",
        }
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            revision=args.model_revision,
            quantization_config=quantization_config,
            device_map={"": torch.cuda.current_device()},
            use_kernels=False,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        target_modules = "all-linear"
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            revision=args.model_revision,
            use_kernels=False,
        )
        target_modules = ["c_attn", "c_proj"]
        if args.use_lora:
            model.config.use_cache = False

    model.config.pad_token_id = tokenizer.pad_token_id
    if args.use_lora or args.use_qlora:
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
        )
        model = get_peft_model(model, config)
        model.print_trainable_parameters()
    return model, target_modules, quantization


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.use_lora and args.use_qlora:
        raise SystemExit("Choose either --use-lora or --use-qlora, not both.")
    if args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise SystemExit("Batch size and gradient accumulation steps must be positive.")
    if args.lora_r < 1 or args.lora_alpha < 1:
        raise SystemExit("LoRA rank and alpha must be positive.")

    train_path = args.data_dir / "train.jsonl"
    validation_path = args.data_dir / "validation.jsonl"
    if not train_path.is_file() or not validation_path.is_file():
        raise SystemExit(f"Expected train.jsonl and validation.jsonl in {args.data_dir}. Run prepare_data.py first.")
    dataset_checksums = {
        f"{split}.jsonl": _sha256_file(args.data_dir / f"{split}.jsonl")
        for split in ("train", "validation", "test")
        if (args.data_dir / f"{split}.jsonl").is_file()
    }

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, revision=args.model_revision)
    # GPT-2-family tokenizers have no native pad token. EOS is safe for padding
    # because its labels and attention positions are masked by ChessDataCollator.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model, target_modules, quantization = _load_model(args, tokenizer)

    train_records = read_jsonl(train_path, args.max_train_examples)
    
    validation_records = read_jsonl(validation_path, args.max_validation_examples)
    if not train_records or not validation_records:
        raise SystemExit("Training and validation splits must both contain at least one example.")

    output_dir = _output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing or args.use_qlora,
        learning_rate=args.learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ChessMoveDataset(train_records, tokenizer, args.max_length),
        eval_dataset=ChessMoveDataset(validation_records, tokenizer, args.max_length),
        data_collator=ChessDataCollator(tokenizer),
    )
    start_time = time.perf_counter()
    train_result = trainer.train()
    training_seconds = time.perf_counter() - start_time
    metrics = trainer.evaluate()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)

    dataset_metadata_path = args.data_dir / "metadata.json"
    dataset_metadata = (
        json.loads(dataset_metadata_path.read_text(encoding="utf-8"))
        if dataset_metadata_path.is_file()
        else None
    )
    gpu = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        gpu = {"name": properties.name, "total_memory_bytes": properties.total_memory}

    run_record = {
        "base_model": args.model_name,
        "base_model_revision": getattr(model.config, "_commit_hash", None),
        "fine_tuning_method": "qlora" if args.use_qlora else "lora" if args.use_lora else "full",
        "quantization": quantization,
        "lora": {
            "rank": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": target_modules,
        } if args.use_lora or args.use_qlora else None,
        "data_dir": str(args.data_dir),
        "dataset_metadata": dataset_metadata,
        "dataset_sha256": dataset_checksums,
        "train_examples": len(train_records),
        "validation_examples": len(validation_records),
        "hyperparameters": {
            "epochs": args.epochs,
            "per_device_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "seed": args.seed,
            "gradient_checkpointing": args.gradient_checkpointing or args.use_qlora,
            "optimizer": "adamw_torch",
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "peft": _package_version("peft"),
            "bitsandbytes": _package_version("bitsandbytes"),
            "accelerate": _package_version("accelerate"),
            "huggingface_hub": _package_version("huggingface-hub"),
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu": gpu,
            "training_seconds": training_seconds,
        },
        "training_metrics": train_result.metrics,
        "evaluation_metrics": metrics,
        "training_log_history": trainer.state.log_history,
    }
    (output_dir / "training_config.json").write_text(
        json.dumps(run_record, indent=2, default=float) + "\n",
        encoding="utf-8",
    )
    print(f"Saved fine-tuned model to {output_dir}")
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
