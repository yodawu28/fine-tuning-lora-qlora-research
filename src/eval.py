"""Evaluation metrics and utilities."""

import json
import re
from typing import Dict, List, Tuple
from src.prompts import build_prompt, extract_response
from src.llm import generate_all_variants


def check_format_pass(text: str) -> bool:
    """
    Check if the output follows the required format:
    - Contains "Trả lời:"
    - Has at least 2 bullet points

    Args:
        text: Generated text to check

    Returns:
        True if format is correct, False otherwise
    """
    # Check for "Trả lời:"
    if "Trả lời:" not in text and "Tra loi:" not in text.lower():
        return False

    # Count bullet points (•, -, *, numbered lists)
    bullet_patterns = [
        r'[•\-\*]\s+',  # Bullet points with •, -, *
        r'\d+[\.\)]\s+',  # Numbered lists like 1. or 1)
    ]

    total_bullets = 0
    for pattern in bullet_patterns:
        total_bullets += len(re.findall(pattern, text))

    return total_bullets >= 2


def load_eval_dataset(file_path: str) -> List[Dict]:
    """
    Load evaluation dataset from JSONL file.

    Expected format per line:
    {"id": "1", "question": "...", "reference": "... (optional)"}

    Args:
        file_path: Path to JSONL file

    Returns:
        List of evaluation examples
    """
    examples = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples


def compute_rouge_score(prediction: str, reference: str) -> Dict[str, float]:
    """
    Compute ROUGE-L score between prediction and reference.

    Args:
        prediction: Generated text
        reference: Reference text

    Returns:
        Dictionary with ROUGE scores
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
        scores = scorer.score(reference, prediction)
        return {
            'rougeL_precision': scores['rougeL'].precision,
            'rougeL_recall': scores['rougeL'].recall,
            'rougeL_f1': scores['rougeL'].fmeasure,
        }
    except ImportError:
        return {'rougeL_f1': 0.0}


def evaluate_single_example(
    example: Dict,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> Dict[str, Dict]:
    """
    Evaluate a single example on all model variants.

    Args:
        example: Dict with 'question' and optionally 'reference'
        max_new_tokens: Max tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter

    Returns:
        Dictionary mapping variant name to results
    """
    question = example['question']
    reference = example.get('reference', None)

    # Build prompt
    prompt = build_prompt(question)

    # Generate from all variants
    results = generate_all_variants(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
    )

    # Process results for each variant
    processed_results = {}
    for variant_name, result in results.items():
        text = extract_response(result['text'])
        stats = result['stats']

        # Check format
        format_pass = check_format_pass(text)

        # Compute ROUGE if reference available
        rouge_scores = {}
        if reference:
            rouge_scores = compute_rouge_score(text, reference)

        processed_results[variant_name] = {
            'text': text,
            'format_pass': format_pass,
            'latency': stats['latency'],
            'tokens_generated': stats['tokens_generated'],
            'tokens_per_sec': stats['tokens_per_sec'],
            **rouge_scores,
        }

    return processed_results


def evaluate_dataset(
    dataset_path: str,
    max_examples: int = None,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> Dict[str, Dict]:
    """
    Evaluate all model variants on a dataset.

    Args:
        dataset_path: Path to JSONL evaluation file
        max_examples: Maximum number of examples to evaluate (None for all)
        max_new_tokens: Max tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter

    Returns:
        Dictionary with aggregate metrics for each variant
    """
    # Load dataset
    examples = load_eval_dataset(dataset_path)
    if max_examples:
        examples = examples[:max_examples]

    print(f"Evaluating {len(examples)} examples...")

    # Collect results per variant
    variant_results = {
        'base': [],
        'fine_tuned': [],
        'lora': [],
        'qlora': [],
    }

    # Evaluate each example
    for i, example in enumerate(examples):
        print(f"Processing example {i+1}/{len(examples)}...")
        results = evaluate_single_example(
            example,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        # Store results
        for variant_name, result in results.items():
            variant_results[variant_name].append(result)

    # Compute aggregate metrics
    aggregate_metrics = {}
    for variant_name, results in variant_results.items():
        if not results:
            continue

        # Format pass rate
        format_pass_rate = sum(r['format_pass'] for r in results) / len(results) * 100

        # Average speed metrics
        avg_latency = sum(r['latency'] for r in results) / len(results)
        avg_tokens_per_sec = sum(r['tokens_per_sec'] for r in results) / len(results)
        avg_tokens_generated = sum(r['tokens_generated'] for r in results) / len(results)

        # ROUGE scores (if available)
        rouge_scores = {}
        if 'rougeL_f1' in results[0]:
            rouge_scores['avg_rougeL_f1'] = sum(r.get('rougeL_f1', 0) for r in results) / len(results)

        aggregate_metrics[variant_name] = {
            'format_pass_rate': format_pass_rate,
            'avg_latency': avg_latency,
            'avg_tokens_per_sec': avg_tokens_per_sec,
            'avg_tokens_generated': avg_tokens_generated,
            'num_examples': len(results),
            **rouge_scores,
        }

    return aggregate_metrics


def format_eval_results(metrics: Dict[str, Dict]) -> str:
    """Format evaluation results as markdown table."""
    rows = []
    rows.append("| Variant | Format Pass % | Avg Latency (s) | Avg Speed (tok/s) | Avg Tokens | ROUGE-L F1 |")
    rows.append("|---------|---------------|-----------------|-------------------|------------|------------|")

    for variant_name in ['base', 'fine_tuned', 'lora', 'qlora']:
        if variant_name not in metrics:
            continue

        m = metrics[variant_name]
        rouge = m.get('avg_rougeL_f1', 0.0)
        rows.append(
            f"| {variant_name.upper()} | "
            f"{m['format_pass_rate']:.1f}% | "
            f"{m['avg_latency']:.2f} | "
            f"{m['avg_tokens_per_sec']:.2f} | "
            f"{m['avg_tokens_generated']:.0f} | "
            f"{rouge:.3f} |"
        )

    return "\n".join(rows)


if __name__ == "__main__":
    # Test format checking
    test_cases = [
        ("Trả lời:\n• Point 1\n• Point 2", True),
        ("Trả lời:\n- Item 1\n- Item 2\n- Item 3", True),
        ("Trả lời:\n1. First\n2. Second", True),
        ("Some text without format", False),
        ("Trả lời:\n• Only one point", False),
    ]

    print("Testing format checker:")
    for text, expected in test_cases:
        result = check_format_pass(text)
        status = "✓" if result == expected else "✗"
        print(f"{status} Expected: {expected}, Got: {result}")
        print(f"   Text: {text[:50]}...")
        print()
