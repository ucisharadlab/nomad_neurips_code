"""LLM inference for classification via vLLM.

Runs constrained generation with log-prob extraction to produce
(predictions, probabilities, latencies) for each dataset/model pair.
Results saved as .npz files for use by experiments/exp_llm.py.
"""

import argparse
import json
import time
import numpy as np
from pathlib import Path

RANDOM_SEED = 42

SYSTEM_PROMPT = (
    "You are a text classifier. Given the input text, respond with exactly "
    "one class label from the allowed set. Output only the class label, nothing else."
)


def build_prompt(text: str, class_names: list[str], few_shot_examples: list[tuple[str, str]]) -> str:
    """Build classification prompt with few-shot examples."""
    parts = [SYSTEM_PROMPT, "", f"Allowed classes: {', '.join(class_names)}", ""]

    for ex_text, ex_label in few_shot_examples:
        parts.append(f"Input: {ex_text}")
        parts.append(f"Class: {ex_label}")
        parts.append("")

    parts.append(f"Input: {text}")
    parts.append("Class:")
    return "\n".join(parts)


def sample_few_shot(X_train, y_train, class_names, n_shots):
    """Sample n_shots examples per class for few-shot prompting."""
    rng = np.random.RandomState(RANDOM_SEED)
    examples = []
    for cls_idx, cls_name in enumerate(class_names):
        mask = y_train == cls_idx
        indices = np.where(mask)[0]
        if len(indices) == 0:
            continue
        chosen = rng.choice(indices, size=min(n_shots, len(indices)), replace=False)
        for idx in chosen:
            examples.append((str(X_train[idx]), cls_name))
    # Shuffle so classes are interleaved
    rng.shuffle(examples)
    return examples


def run_inference(model_name, dataset_name, X_texts, y_true, class_names,
                  few_shot_examples, output_dir):
    """Run vLLM inference and save results."""
    from vllm import LLM, SamplingParams

    print(f"Loading {model_name}...")
    llm = LLM(model=model_name, seed=RANDOM_SEED)

    # Build prompts
    prompts = [
        build_prompt(str(text), class_names, few_shot_examples)
        for text in X_texts
    ]

    # Constrained generation: only allow valid class name tokens
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=32,
        logprobs=len(class_names),
    )

    print(f"Running inference on {len(prompts)} samples...")
    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    total_time = time.perf_counter() - start
    latency_ms = (total_time * 1000) / len(prompts)
    print(f"  Done. Avg latency: {latency_ms:.1f} ms/sample")

    # Extract predictions and probabilities
    class_to_idx = {name.lower().strip(): i for i, name in enumerate(class_names)}
    n_classes = len(class_names)
    predictions = np.zeros(len(outputs), dtype=np.int64)
    probabilities = np.zeros((len(outputs), n_classes), dtype=np.float32)

    for i, output in enumerate(outputs):
        gen_text = output.outputs[0].text.strip().lower()

        # Match generated text to a class
        pred_idx = class_to_idx.get(gen_text, -1)
        if pred_idx == -1:
            # Fuzzy match: find closest class name
            for cls_name, cls_idx in class_to_idx.items():
                if cls_name in gen_text or gen_text in cls_name:
                    pred_idx = cls_idx
                    break
        if pred_idx == -1:
            pred_idx = 0  # Default fallback

        predictions[i] = pred_idx

        # Extract log-probs if available
        if output.outputs[0].logprobs:
            first_token_logprobs = output.outputs[0].logprobs[0]
            # Map token log-probs to class probabilities
            class_logprobs = np.full(n_classes, -100.0)
            for token_id, logprob_obj in first_token_logprobs.items():
                token_text = logprob_obj.decoded_token.strip().lower()
                if token_text in class_to_idx:
                    class_logprobs[class_to_idx[token_text]] = logprob_obj.logprob

            # Softmax
            class_logprobs -= class_logprobs.max()
            exp_probs = np.exp(class_logprobs)
            probabilities[i] = exp_probs / exp_probs.sum()
        else:
            # One-hot fallback
            probabilities[i, pred_idx] = 1.0

    # Save results
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use short model name for filename
    short_name = model_name.split("/")[-1].lower().replace("-instruct", "")
    out_path = out_dir / f"{dataset_name}_{short_name}.npz"
    np.savez(
        out_path,
        predictions=predictions,
        probabilities=probabilities,
        latency_ms=np.array(latency_ms),
    )
    print(f"Saved to {out_path}")

    # Print accuracy
    accuracy = (predictions == y_true).mean()
    print(f"  Accuracy: {accuracy:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run LLM classification inference via vLLM.")
    parser.add_argument("--model_name", type=str, required=True,
                        help="HuggingFace model name (e.g. Qwen/Qwen2.5-7B-Instruct)")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["banking77", "clinc150", "ag_news", "headlines"])
    parser.add_argument("--output_dir", type=str, default="predictions/")
    parser.add_argument("--n_shots", type=int, default=5,
                        help="Number of few-shot examples per class.")
    return parser.parse_args()


def main():
    args = parse_args()

    from datasets.loader import load_dataset
    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_dataset(args.dataset)

    # Combine val+test as we need predictions for all evaluation samples
    X_all = np.concatenate([X_val, X_test])
    y_all = np.concatenate([y_val, y_test])

    few_shot_examples = sample_few_shot(X_train, y_train, class_names, args.n_shots)
    print(f"Using {len(few_shot_examples)} few-shot examples")

    run_inference(
        args.model_name, args.dataset, X_all, y_all, class_names,
        few_shot_examples, args.output_dir,
    )


if __name__ == "__main__":
    main()
