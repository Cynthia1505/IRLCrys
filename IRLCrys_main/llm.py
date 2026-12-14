"""Train a conditional text generator or sample CIF proposals from it."""
import argparse
import os
import sys
import json
from pathlib import Path
from inspect import signature
from time import perf_counter

if __name__ == "__main__" and "--scout-balanced" in sys.argv:
    import unsloth

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

from crystal import DEFAULT_FIELDS, crystal_text, parse_cif, parse_text, read_rows, write_rows


def prompt(row, fields):
    conditions = "\n".join(f"{field}: {row[field]}" for field in fields)
    return f"Generate a crystal structure.\n{conditions}\nStructure:\n"


def check_balanced_map(model, name):
    locations = {str(device) for device in getattr(model, "hf_device_map", {}).values()}
    if locations & {"cpu", "disk", "meta"}:
        raise RuntimeError(f"{name} weights spilled outside the available GPUs")
    if len(locations) < 2:
        raise RuntimeError(f"{name} was not split across two GPUs")


def load_scout(args, training):
    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(
        model_name=args.model, load_in_4bit=True, dtype=torch.bfloat16,
        max_seq_length=args.max_length, device_map="balanced", local_files_only=True,
        use_gradient_checkpointing=True, random_state=args.seed,
    )
    check_balanced_map(model, "Scout")
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if training:
        model.config.use_cache = False
        model = FastVisionModel.get_peft_model(
            model, finetune_vision_layers=False, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=False,
            target_modules=args.targets, r=args.lora_rank, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, random_state=args.seed,
        )
        model.print_trainable_parameters()
    else:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
        model.eval()
    return model, tokenizer


def load(args, training):
    if getattr(args, "scout_balanced", False):
        return load_scout(args, training)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cuda = torch.cuda.is_available()
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    prequantized = getattr(config, "quantization_config", None)
    llama_balanced = getattr(args, "llama_balanced", False)
    if llama_balanced and (config.model_type != "llama" or not prequantized):
        raise ValueError("--llama-balanced requires a prequantized text-only Llama checkpoint")
    if (args.nf4 or prequantized) and not cuda:
        raise ValueError("NF4 requires CUDA in this entry point")
    device = torch.cuda.current_device() if cuda else 0
    kwargs = {"torch_dtype": torch.bfloat16 if cuda else torch.float32}
    if prequantized:
        kwargs["device_map"] = {"": device}
    elif args.nf4:
        kwargs.update(
            device_map={"": device},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            ),
        )
    if config.model_type == "llama4":
        from transformers import Llama4ForConditionalGeneration
        model_class = Llama4ForConditionalGeneration
    elif config.model_type == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration
        model_class = Qwen3_5ForConditionalGeneration
    else:
        model_class = AutoModelForCausalLM
    if config.model_type == "qwen3_5" and prequantized:
        # Keep the multimodal prefix for this published NF4 checkpoint.
        # The text-only conversion otherwise rewrites its nested quantized keys.
        import bitsandbytes as bnb
        from transformers.conversion_mapping import (
            get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping,
        )

        text_type = config.text_config.model_type
        old_mapping = get_checkpoint_conversion_mapping(text_type)
        register_checkpoint_conversion_mapping(text_type, [], overwrite=True)
        try:
            model, loading = model_class.from_pretrained(
                args.model, local_files_only=True, output_loading_info=True, **kwargs,
            )
        finally:
            register_checkpoint_conversion_mapping(text_type, old_mapping or [], overwrite=True)
        broken = [name for name, layer in model.named_modules()
                  if isinstance(layer, bnb.nn.Linear4bit)
                  and (not isinstance(layer.weight, bnb.nn.Params4bit)
                       or layer.weight.quant_state is None)]
        if broken or loading.get("missing_keys") or loading.get("mismatched_keys"):
            raise RuntimeError(f"Incomplete Qwen NF4 load: {broken[:8]}, {loading}")
        print("Qwen NF4 checkpoint loaded with quantization metadata intact", flush=True)
    else:
        if llama_balanced:
            kwargs["device_map"] = "balanced"
            kwargs["max_memory"] = {
                device: torch.cuda.mem_get_info(device)[0] - 4 * 1024**3
                for device in range(torch.cuda.device_count())
            }
        model = model_class.from_pretrained(args.model, local_files_only=True, **kwargs)
        if llama_balanced:
            check_balanced_map(model, "Llama")
    if training:
        model.config.use_cache = False
        if args.nf4 or getattr(model, "is_loaded_in_4bit", False):
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not getattr(args, "ddp", False))
        if args.command == "train-correction":
            model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True, local_files_only=True)
        else:
            model = get_peft_model(model, LoraConfig(
                task_type="CAUSAL_LM", r=args.lora_rank, lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout, target_modules=args.targets,
                exclude_modules=r".*(?:vision_model|visual|multi_modal_projector)\..*",
            ))
    else:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
        if cuda and not getattr(model, "is_loaded_in_4bit", False):
            model.to("cuda")
        model.eval()
    return model, tokenizer


class CorrectionTrainer(Trainer):
    """Avoid allocating vocabulary logits for prompt positions with masked labels."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        base = self.accelerator.unwrap_model(model).get_base_model()
        if "logits_to_keep" not in signature(base.forward).parameters:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

        labels = inputs["labels"][:, 1:]
        positions = (labels != -100).any(dim=0).nonzero(as_tuple=True)[0]
        inference_inputs = {key: value for key, value in inputs.items() if key != "labels"}
        outputs = model(**inference_inputs, logits_to_keep=positions)
        logits = outputs.logits
        targets = labels.index_select(1, positions).to(logits.device)
        reduction = "mean" if num_items_in_batch is None else "sum"
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
            ignore_index=-100, reduction=reduction,
        )
        if num_items_in_batch is not None:
            loss = loss / (num_items_in_batch.to(loss.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch)
            if self.args.average_tokens_across_devices:
                loss = loss * self.accelerator.num_processes
        loss = loss.to(labels.device)
        return (loss, outputs) if return_outputs else loss


def encode_rows(args, rows, tokenizer):
    examples = []
    correction = args.command == "train-correction"
    if correction:
        from correction import prompt as correction_prompt

    for row in rows:
        if correction:
            current = parse_text(row["current"])
            answers = [
                row["corrected"],
                json.dumps(row["diagnosis"], separators=(",", ":")) + "\n" + row["corrected"],
            ]
            pairs = [
                (correction_prompt(current, row["conditions"], row["evidence"], bool(i)), answer)
                for i, answer in enumerate(answers)
            ]
        else:
            pairs = [(prompt(row, args.fields), crystal_text(parse_cif(row["cif"])))]
        encoded = []
        for query, answer in pairs:
            start = tokenizer.encode(query, add_special_tokens=True)
            end = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
            encoded.append({"input_ids": start + end, "labels": [-100] * len(start) + end})
        if all(len(item["input_ids"]) <= args.max_length for item in encoded):
            examples.extend(encoded)
        elif correction:
            raise ValueError(f"Correction pair {row['target_id']}/{row['sample_id']} exceeds --max-length")
    if not examples:
        raise ValueError("No complete training sequences fit --max-length")
    print(f"Using {len(examples)} complete sequences from {len(rows)} input rows")
    return examples



def train(args, rows):
    from transformers import set_seed

    set_seed(args.seed)
    model, tokenizer = load(args, training=True)
    examples = encode_rows(args, rows, tokenizer)
    validation = None
    if args.val_csv:
        # Use a deterministic subset for checkpoint selection and keep the test set untouched.
        import random

        val_rows = read_rows(args.val_csv, required=(*args.fields, "cif"))
        if args.val_limit and args.val_limit < len(val_rows):
            val_rows = random.Random(args.seed).sample(val_rows, args.val_limit)
        validation = encode_rows(args, val_rows, tokenizer)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if not args.ddp or int(os.environ["RANK"]) == 0:
        (output / "training_config.json").write_text(json.dumps(config, indent=2) + "\n")
    correction = args.command == "train-correction"
    def collate(batch):
        width = max(len(item["input_ids"]) for item in batch)
        lengths = [len(item["input_ids"]) for item in batch]
        return {
            "input_ids": torch.tensor([item["input_ids"] + [tokenizer.pad_token_id] * (width-length) for item, length in zip(batch, lengths)]),
            "labels": torch.tensor([item["labels"] + [-100] * (width-length) for item, length in zip(batch, lengths)]),
            "attention_mask": torch.tensor([[1]*length + [0]*(width-length) for length in lengths]),
        }

    trainer_class = CorrectionTrainer if correction or args.selective_logits else Trainer
    trainer = trainer_class(
        model=model, train_dataset=examples, eval_dataset=validation, data_collator=collate,
        args=TrainingArguments(
            output_dir=args.output, num_train_epochs=args.epochs, max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=args.warmup_steps,
            bf16=torch.cuda.is_available(),
            gradient_checkpointing=args.nf4 or getattr(model, "is_loaded_in_4bit", False),
            gradient_checkpointing_kwargs={"use_reentrant": False} if args.ddp else None,
            ddp_find_unused_parameters=False if args.ddp else None,
            save_strategy="steps", save_steps=args.save_steps, save_total_limit=3,
            eval_strategy="steps" if validation is not None else "no", eval_steps=args.save_steps,
            load_best_model_at_end=validation is not None, metric_for_best_model="eval_loss",
            label_names=["labels"], report_to="none", seed=args.seed, logging_steps=args.logging_steps,
        ),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output)


@torch.inference_mode()
def sample(args, rows):
    model, tokenizer = load(args, training=False)
    torch.manual_seed(args.seed)
    results = []
    for index, row in enumerate(rows):
        inputs = tokenizer(prompt(row, args.fields), return_tensors="pt").to(model.device)
        for sample_id in range(args.samples):
            started = perf_counter()
            tokens = model.generate(
                **inputs, max_new_tokens=args.max_length, do_sample=True, temperature=args.temperature,
                top_p=args.top_p, pad_token_id=tokenizer.pad_token_id,
            )[0, inputs.input_ids.shape[-1]:]
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            try:
                cif = parse_text(text).to(fmt="cif")
                error = ""
            except (ValueError, TypeError) as exc:
                cif, error = "", str(exc)
            results.append({
                "target_id": row.get("material_id") or str(index), "sample_id": sample_id,
                "cif": cif, "raw_text": text, "error": error,
                "generation_seconds": perf_counter() - started,
                "conditions_json": json.dumps({field: row[field] for field in args.fields}),
            })
    write_rows(args.output, results, ("target_id", "sample_id", "cif", "raw_text", "error", "generation_seconds", "conditions_json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "train-correction", "sample"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fields", nargs="+", default=DEFAULT_FIELDS)
    parser.add_argument("--nf4", action="store_true")
    parser.add_argument("--cuda-memory-limit-mib", type=int, help="Cap the CUDA allocator for a single GPU")
    parallel = parser.add_mutually_exclusive_group()
    parallel.add_argument("--scout-balanced", action="store_true")
    parallel.add_argument("--llama-balanced", action="store_true")
    parallel.add_argument("--ddp", action="store_true", help="Run correction training with one torchrun process per GPU")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--val-csv")
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--selective-logits", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--adapter")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()
    if args.cuda_memory_limit_mib is not None:
        if args.cuda_memory_limit_mib <= 0 or torch.cuda.device_count() != 1:
            parser.error("--cuda-memory-limit-mib requires a positive value and one visible GPU")
        limit_bytes = args.cuda_memory_limit_mib * 1024**2
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        if limit_bytes > total_bytes:
            parser.error("--cuda-memory-limit-mib exceeds the GPU capacity")
        torch.cuda.set_per_process_memory_fraction(limit_bytes / total_bytes, device=0)
    if args.command in ("sample", "train-correction") and not args.adapter:
        parser.error(f"{args.command} requires --adapter")
    if args.command == "train-correction":
        if Path(args.adapter).resolve() == Path(args.output).resolve():
            parser.error("Use a new output directory for the correction adapter")
    if args.ddp:
        rank = int(os.environ.get("LOCAL_RANK", "-1"))
        world = int(os.environ.get("WORLD_SIZE", "1"))
        if args.command != "train-correction" or not 0 <= rank < world or not 2 <= world == torch.cuda.device_count():
            parser.error("--ddp requires train-correction with one torchrun process per visible CUDA device")
        torch.cuda.set_device(rank)
    elif args.scout_balanced or args.llama_balanced:
        if torch.cuda.device_count() != 2 or args.command == "train-correction":
            parser.error("Model parallelism requires two visible GPUs and stage-one training or sampling")
    elif torch.cuda.device_count() > 1:
        parser.error("Expose one GPU with CUDA_VISIBLE_DEVICES for this LLM entry point")
    if args.command == "train-correction":
        from itertools import islice

        with open(args.csv, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in islice(handle, args.limit)]
    else:
        required = (*args.fields, "cif") if args.command == "train" else args.fields
        rows = read_rows(args.csv, args.limit, required)
    if not rows:
        parser.error("Empty input CSV")
    (sample if args.command == "sample" else train)(args, rows)


if __name__ == "__main__":
    main()
