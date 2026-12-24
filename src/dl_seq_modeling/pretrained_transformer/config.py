"""Configuration presets for pre-trained Transformer fine-tuning."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Literal

from dl_seq_modeling.dataset import DEFAULT_COMBINED_CSV, DEFAULT_SEED, PROJECT_ROOT

PrecisionMode = Literal["auto", "bf16", "fp16", "fp32"]

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "saved_models" / "pretrained_transformer"

DEFAULT_BENCHMARK_PROMPTS: List[str] = [
    "Today",
    "The Democrats",
    "FAKE NEWS",
    "We are going to",
    "Thank you to",
    "",
]


@dataclass
class RunConfig:
    """Hyperparameters and paths for one fine-tuning experiment."""

    run_name: str
    model_id: str
    # Data
    csv_path: str = str(DEFAULT_COMBINED_CSV)
    seed: int = DEFAULT_SEED
    max_seq_len: int = 512
    pack_sequences: bool = False
    # Optimization
    num_epochs: float = 3.0
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4  # effective batch size = 32
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"
    gradient_checkpointing: bool = False
    precision: PrecisionMode = "auto"
    # Optional LoRA (requires `peft`)
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    # Evaluation & checkpointing
    eval_steps: int = 250
    save_steps: int = 250
    logging_steps: int = 50
    save_total_limit: int = 2
    output_dir: str = ""
    # Generation defaults
    gen_prompts: List[str] = field(default_factory=lambda: list(DEFAULT_BENCHMARK_PROMPTS))
    gen_temperatures: List[float] = field(default_factory=lambda: [0.4, 0.7, 0.9])
    gen_top_p: float = 0.9
    gen_repetition_penalty: float = 1.1
    gen_max_new_tokens: int = 120

    def __post_init__(self) -> None:
        if not self.output_dir:
            self.output_dir = str(DEFAULT_OUTPUT_ROOT / self.run_name)

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    def to_dict(self) -> Dict:
        return asdict(self)


MODEL_PRESETS: Dict[str, RunConfig] = {
    # Fast 2019 control — zero pre-training leakage on 2020-2025 Truth Social posts.
    "distilgpt2": RunConfig(
        run_name="distilgpt2",
        model_id="distilbert/distilgpt2",
        max_seq_len=512,
        num_epochs=3.0,
        learning_rate=5e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,
        eval_steps=250,
        save_steps=250,
        lora_target_modules=["c_attn", "c_proj"],
    ),
    # Modern English-focused base model — fits full fine-tuning comfortably on Kaggle/Colab T4 (16 GB).
    # fp32 avoids fp16 overflow on bf16-pretrained SmolLM2 weights and is faster than emulated bf16 on T4.
    "smollm2_360m": RunConfig(
        run_name="smollm2_360m",
        model_id="HuggingFaceTB/SmolLM2-360M",
        max_seq_len=512,
        num_epochs=1.0,
        learning_rate=3e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        precision="fp32",
        eval_steps=450,
        save_steps=450,
        save_total_limit=1,
    ),
    # Optional higher-capacity upgrade (recommended with use_lora=True on 16 GB T4).
    "smollm2_1.7b": RunConfig(
        run_name="smollm2_1.7b_lora",
        model_id="HuggingFaceTB/SmolLM2-1.7B",
        max_seq_len=512,
        num_epochs=2.0,
        learning_rate=2e-4,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        use_lora=True,
        eval_steps=250,
        save_steps=250,
    ),
}


def get_preset(name: str) -> RunConfig:
    """Return a fresh copy of a named preset."""
    if name not in MODEL_PRESETS:
        available = ", ".join(sorted(MODEL_PRESETS))
        raise ValueError(f"Unknown preset '{name}'. Available presets: {available}")
    base = MODEL_PRESETS[name]
    return RunConfig(**base.to_dict())


def detect_precision(mode: PrecisionMode = "auto") -> Dict[str, bool]:
    """Select safe fp16/bf16 flags for the active accelerator.

    - Ampere+ CUDA (L4/A100/RTX 30+/40+): ``bf16``
    - Turing/Volta CUDA (T4): ``fp16``
    - Older CUDA (P100, compute capability < 7.0) or MPS/CPU: ``fp32``
    """
    if mode == "bf16":
        return {"bf16": True, "fp16": False}
    if mode == "fp16":
        return {"bf16": False, "fp16": True}
    if mode == "fp32":
        return {"bf16": False, "fp16": False}

    import torch

    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False}
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8:
        return {"bf16": True, "fp16": False}
    if major >= 7:
        return {"bf16": False, "fp16": True}
    # P100 (sm_60) has no native fp16/bf16 tensor cores; fp32 is safer.
    return {"bf16": False, "fp16": False}
