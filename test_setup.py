#!/usr/bin/env python3
"""
Test script to verify project setup and model loading.
Run this before starting the full Gradio app.
"""

import os
import sys


def test_imports():
    """Test that all required packages are installed."""
    print("=" * 80)
    print("Testing imports...")
    print("=" * 80)

    required_packages = [
        "torch",
        "transformers",
        "peft",
        "gradio",
        "accelerate",
    ]

    failed = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - NOT INSTALLED")
            failed.append(package)

    if failed:
        print(f"\n❌ Missing packages: {', '.join(failed)}")
        print("Install with: pip install -r requirements.txt")
        return False

    print("\n✓ All required packages installed\n")
    return True


def test_artifacts():
    """Test that model artifacts exist."""
    print("=" * 80)
    print("Checking artifacts...")
    print("=" * 80)

    artifacts_dir = "./artifacts"
    if not os.path.exists(artifacts_dir):
        print(f"✗ Artifacts directory not found: {artifacts_dir}")
        return False

    adapters = {
        "LoRA": "lora_adapter",
        "QLoRA": "qlora_adapter",
        "Fine-tuned": "fine_tuned_merged",
    }

    found = []
    for name, path in adapters.items():
        full_path = os.path.join(artifacts_dir, path)
        if os.path.exists(full_path):
            print(f"✓ {name} adapter found: {full_path}")
            found.append(name)
        else:
            print(f"⚠ {name} adapter not found: {full_path}")

    if not found:
        print("\n❌ No model artifacts found")
        return False

    print(f"\n✓ Found {len(found)} model variant(s)\n")
    return True


def test_data():
    """Test that evaluation data exists."""
    print("=" * 80)
    print("Checking evaluation data...")
    print("=" * 80)

    data_file = "./data/eval.jsonl"
    if not os.path.exists(data_file):
        print(f"⚠ Evaluation file not found: {data_file}")
        print("  (This is optional - create it to use evaluation features)")
    else:
        print(f"✓ Evaluation file found: {data_file}")

        # Count examples
        try:
            with open(data_file, 'r', encoding='utf-8') as f:
                num_examples = sum(1 for line in f if line.strip())
            print(f"  Contains {num_examples} examples")
        except Exception as e:
            print(f"  ⚠ Could not read file: {e}")

    print()
    return True


def test_prompt_builder():
    """Test prompt building."""
    print("=" * 80)
    print("Testing prompt builder...")
    print("=" * 80)

    try:
        from src.prompts import build_prompt, extract_response

        test_question = "Triệu chứng của bệnh tiểu đường là gì?"
        prompt = build_prompt(test_question)

        if len(prompt) > 0 and test_question in prompt:
            print("✓ Prompt builder working")
            print(f"  Sample prompt length: {len(prompt)} characters")
        else:
            print("✗ Prompt builder produced unexpected output")
            return False

    except Exception as e:
        print(f"✗ Error testing prompt builder: {e}")
        return False

    print()
    return True


def test_format_checker():
    """Test format checking."""
    print("=" * 80)
    print("Testing format checker...")
    print("=" * 80)

    try:
        from src.eval import check_format_pass

        test_cases = [
            ("Trả lời:\n• Point 1\n• Point 2", True),
            ("Trả lời:\n- Item 1\n- Item 2", True),
            ("No format", False),
            ("Trả lời:\n• Only one", False),
        ]

        passed = 0
        for text, expected in test_cases:
            result = check_format_pass(text)
            if result == expected:
                passed += 1

        if passed == len(test_cases):
            print(f"✓ Format checker working ({passed}/{len(test_cases)} tests passed)")
        else:
            print(f"⚠ Format checker partial: {passed}/{len(test_cases)} tests passed")

    except Exception as e:
        print(f"✗ Error testing format checker: {e}")
        return False

    print()
    return True


def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("PROJECT SETUP TEST")
    print("=" * 80 + "\n")

    results = []

    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("Artifacts", test_artifacts()))
    results.append(("Data", test_data()))
    results.append(("Prompt Builder", test_prompt_builder()))
    results.append(("Format Checker", test_format_checker()))

    # Summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for name, passed in results:
        status = "✓" if passed else "✗"
        print(f"{status} {name}")

    all_passed = all(passed for _, passed in results)

    print()
    if all_passed:
        print("✓ All tests passed! You can now run: python app.py")
    else:
        print("⚠ Some tests failed. Please fix the issues above before running the app.")

    print("=" * 80 + "\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
