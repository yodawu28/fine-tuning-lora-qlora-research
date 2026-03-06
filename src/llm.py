"""Model loading and inference utilities."""

import os
import time
from typing import Dict, Optional, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from peft import PeftModel


# Global model cache to avoid reloading
_tokenizer = None
_base_model = None
_fine_tuned_model = None
_lora_model = None
_qlora_model = None


def get_device() -> str:
    """Get the best available device (MPS for Mac M1, CUDA for GPU, CPU otherwise)."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_models(
    base_model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    artifacts_dir: str = "./artifacts",
) -> Dict[str, any]:
    """
    Load all model variants once and cache them.

    This function loads:
    - Tokenizer (shared across all models)
    - Base model (raw TinyLlama)
    - Fine-tuned merged model (if available)
    - LoRA adapter model
    - QLoRA adapter model

    CRITICAL: Each adapter gets its own model instance to prevent conflicts.

    Args:
        base_model_name: Hugging Face model ID for base model
        artifacts_dir: Directory containing fine-tuned models and adapters

    Returns:
        Dictionary with loaded models and tokenizer
    """
    global _tokenizer, _base_model, _fine_tuned_model, _lora_model, _qlora_model

    device = get_device()
    print(f"Using device: {device}")

    # Load tokenizer (shared)
    if _tokenizer is None:
        print("Loading tokenizer...")
        _tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token

    # Load base model
    if _base_model is None:
        print("Loading base model...")
        _base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
            device_map="auto" if device == "cuda" else None,
        )
        if device == "mps":
            _base_model = _base_model.to(device)
        _base_model.eval()

    # Load fine-tuned merged model (if exists)
    fine_tuned_path = os.path.join(artifacts_dir, "fine_tuned_merged")
    if _fine_tuned_model is None and os.path.exists(fine_tuned_path):
        print("Loading fine-tuned merged model...")
        try:
            _fine_tuned_model = AutoModelForCausalLM.from_pretrained(
                fine_tuned_path,
                torch_dtype=torch.float16 if device != "cpu" else torch.float32,
                device_map="auto" if device == "cuda" else None,
            )
            if device == "mps":
                _fine_tuned_model = _fine_tuned_model.to(device)
            _fine_tuned_model.eval()
        except Exception as e:
            print(f"Warning: Could not load fine-tuned model: {e}")
            _fine_tuned_model = None

    # Load LoRA adapter (separate instance)
    lora_path = os.path.join(artifacts_dir, "lora_adapter")
    if _lora_model is None and os.path.exists(lora_path):
        print("Loading LoRA adapter...")
        try:
            # Create a fresh copy of base model for LoRA
            base_for_lora = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16 if device != "cpu" else torch.float32,
                device_map="auto" if device == "cuda" else None,
            )
            if device == "mps":
                base_for_lora = base_for_lora.to(device)

            _lora_model = PeftModel.from_pretrained(base_for_lora, lora_path)
            _lora_model.eval()
        except Exception as e:
            print(f"Warning: Could not load LoRA adapter: {e}")
            _lora_model = None

    # Load QLoRA adapter (separate instance)
    qlora_path = os.path.join(artifacts_dir, "qlora_adapter")
    if _qlora_model is None and os.path.exists(qlora_path):
        print("Loading QLoRA adapter...")
        try:
            # Create a fresh copy of base model for QLoRA
            base_for_qlora = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16 if device != "cpu" else torch.float32,
                device_map="auto" if device == "cuda" else None,
            )
            if device == "mps":
                base_for_qlora = base_for_qlora.to(device)

            _qlora_model = PeftModel.from_pretrained(base_for_qlora, qlora_path)
            _qlora_model.eval()
        except Exception as e:
            print(f"Warning: Could not load QLoRA adapter: {e}")
            _qlora_model = None

    return {
        "tokenizer": _tokenizer,
        "base": _base_model,
        "fine_tuned": _fine_tuned_model,
        "lora": _lora_model,
        "qlora": _qlora_model,
        "device": device,
    }


def generate_with_stats(
    model: any,
    tokenizer: any,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True,
) -> Tuple[str, Dict[str, float]]:
    """
    Generate text from a model and collect statistics.

    Args:
        model: The model to use for generation
        tokenizer: The tokenizer for encoding/decoding
        prompt: Input prompt text
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        do_sample: Whether to use sampling or greedy decoding

    Returns:
        Tuple of (generated_text, stats_dict)
        stats_dict contains: latency, tokens_generated, tokens_per_sec, input_tokens
    """
    device = next(model.parameters()).device

    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    input_length = input_ids.shape[1]

    # Start timing
    start_time = time.time()

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
        )

    # End timing
    end_time = time.time()
    latency = end_time - start_time

    # Decode output
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Calculate statistics
    total_tokens = outputs.shape[1]
    tokens_generated = total_tokens - input_length
    tokens_per_sec = tokens_generated / latency if latency > 0 else 0

    stats = {
        "latency": latency,
        "tokens_generated": tokens_generated,
        "tokens_per_sec": tokens_per_sec,
        "input_tokens": input_length,
    }

    return generated_text, stats


def generate_all_variants(
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True,
) -> Dict[str, Dict[str, any]]:
    """
    Generate responses from all available model variants.

    Args:
        prompt: Input prompt text
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        do_sample: Whether to use sampling

    Returns:
        Dictionary mapping model variant name to {text, stats}
    """
    models = load_models()
    results = {}

    # Base model
    if models["base"] is not None:
        print("Generating with base model...")
        text, stats = generate_with_stats(
            models["base"],
            models["tokenizer"],
            prompt,
            max_new_tokens,
            temperature,
            top_p,
            do_sample,
        )
        results["base"] = {"text": text, "stats": stats}

    # Fine-tuned model
    if models["fine_tuned"] is not None:
        print("Generating with fine-tuned model...")
        text, stats = generate_with_stats(
            models["fine_tuned"],
            models["tokenizer"],
            prompt,
            max_new_tokens,
            temperature,
            top_p,
            do_sample,
        )
        results["fine_tuned"] = {"text": text, "stats": stats}

    # LoRA model
    if models["lora"] is not None:
        print("Generating with LoRA model...")
        text, stats = generate_with_stats(
            models["lora"],
            models["tokenizer"],
            prompt,
            max_new_tokens,
            temperature,
            top_p,
            do_sample,
        )
        results["lora"] = {"text": text, "stats": stats}

    # QLoRA model
    if models["qlora"] is not None:
        print("Generating with QLoRA model...")
        text, stats = generate_with_stats(
            models["qlora"],
            models["tokenizer"],
            prompt,
            max_new_tokens,
            temperature,
            top_p,
            do_sample,
        )
        results["qlora"] = {"text": text, "stats": stats}

    return results


if __name__ == "__main__":
    # Test model loading
    print("Testing model loading...")
    models = load_models()
    print(f"\nLoaded models:")
    print(f"- Tokenizer: {models['tokenizer'] is not None}")
    print(f"- Base: {models['base'] is not None}")
    print(f"- Fine-tuned: {models['fine_tuned'] is not None}")
    print(f"- LoRA: {models['lora'] is not None}")
    print(f"- QLoRA: {models['qlora'] is not None}")
    print(f"- Device: {models['device']}")
