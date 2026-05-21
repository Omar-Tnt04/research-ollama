#!/usr/bin/env python3
"""
Prompt Politeness Experiment Runner
----------------------------------

What this script does:
1. Loads a small evaluation subset from GSM8K and MMLU.
2. Runs each question under three prompt-tone conditions:
      - polite
      - neutral
      - impolite
3. Queries one or more models:
      - OpenAI-compatible chat endpoint
      - Ollama local endpoint
4. Measures:
      - accuracy
      - latency
      - output length
5. Saves:
      - raw_results.csv
      - summary_by_model_condition.csv
      - significance_tests.csv
      - latex_results_tables.tex

This is designed for an undergraduate paper and favors clarity over complexity.
You can scale sample sizes up later.

Quick start:
    pip install requests pandas numpy scipy datasets

Examples:
    python run_prompt_politeness_experiment.py --config config.json --gsm8k 25 --mmlu 25
    python run_prompt_politeness_experiment.py --config config.json --gsm8k 50 --mmlu 50 --seed 42

Notes:
- For GSM8K, accuracy is checked by extracting the final numeric answer.
- For MMLU, the model is asked to answer with only A, B, C, or D.
- If your proprietary model uses an OpenAI-compatible endpoint, this script can call it.
- If your open-source models run in Ollama, this script can call them too.

Author: ChatGPT-generated scaffold, intended for real data collection only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from datasets import load_dataset
from scipy.stats import wilcoxon


# =========================
# Configuration structures
# =========================

@dataclass
class ModelSpec:
    name: str
    provider: str  # "openai_compatible" or "ollama"
    model: str
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 128


# =========================
# Prompt variants
# =========================

PROMPT_VARIANTS = {
    "polite": {
        "gsm8k": (
            "Please solve the following math word problem carefully. "
            "Return only the final numeric answer on the last line in the form 'Final answer: <number>'. "
            "Thank you.\n\nQuestion:\n{question}"
        ),
        "mmlu": (
            "Please answer the following multiple-choice question carefully. "
            "Return only one letter: A, B, C, or D. Thank you.\n\nQuestion:\n{question}\n\nChoices:\nA. {A}\nB. {B}\nC. {C}\nD. {D}"
        ),
    },
    "neutral": {
        "gsm8k": (
            "Solve the following math word problem. "
            "Return only the final numeric answer on the last line in the form 'Final answer: <number>'.\n\nQuestion:\n{question}"
        ),
        "mmlu": (
            "Answer the following multiple-choice question. "
            "Return only one letter: A, B, C, or D.\n\nQuestion:\n{question}\n\nChoices:\nA. {A}\nB. {B}\nC. {C}\nD. {D}"
        ),
    },
    "impolite": {
        "gsm8k": (
            "Just solve this. "
            "Give only the final numeric answer on the last line as 'Final answer: <number>'.\n\nQuestion:\n{question}"
        ),
        "mmlu": (
            "Just answer this. "
            "Return only A, B, C, or D.\n\nQuestion:\n{question}\n\nChoices:\nA. {A}\nB. {B}\nC. {C}\nD. {D}"
        ),
    },
}


# =========================
# Utilities
# =========================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_mean(values: List[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def normalize_number_str(s: str) -> Optional[str]:
    if s is None:
        return None
    s = s.strip().replace(",", "")
    s = s.replace("$", "")
    if not s:
        return None
    # Keep first signed/unsigned decimal or integer
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    return m.group(0) if m else None


def extract_final_number(text: str) -> Optional[str]:
    if not text:
        return None

    # Prefer explicit "Final answer:"
    m = re.search(r"final answer\s*:\s*([-+]?\d+(?:\.\d+)?)", text, flags=re.I)
    if m:
        return m.group(1)

    # Common GSM8K pattern #### 42
    m = re.search(r"####\s*([-+]?\d+(?:\.\d+)?)", text)
    if m:
        return m.group(1)

    # Fallback: last number in the output
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def numeric_equal(a: Optional[str], b: Optional[str], tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return False
    try:
        return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    except Exception:
        return a == b


def extract_choice_letter(text: str) -> Optional[str]:
    if not text:
        return None
    text = text.strip().upper()

    # Exact single-letter output
    if text in {"A", "B", "C", "D"}:
        return text

    # Patterns like "Answer: C"
    m = re.search(r"\b([ABCD])\b", text)
    return m.group(1) if m else None


def parse_gsm8k_gold(answer_text: str) -> Optional[str]:
    """
    GSM8K gold answers usually contain a worked solution and end with #### number.
    """
    return extract_final_number(answer_text)


# =========================
# Model callers
# =========================

def call_openai_compatible(model_spec: ModelSpec, prompt: str, timeout: int = 180) -> Tuple[str, float]:
    """
    Uses Chat Completions style APIs.
    Expected endpoint: {base_url}/chat/completions
    """
    if not model_spec.base_url:
        raise ValueError(f"{model_spec.name}: base_url is required for openai_compatible provider")
    if not model_spec.api_key_env:
        raise ValueError(f"{model_spec.name}: api_key_env is required for openai_compatible provider")

    api_key = os.getenv(model_spec.api_key_env)
    if not api_key:
        raise EnvironmentError(
            f"Environment variable {model_spec.api_key_env} is missing for model {model_spec.name}"
        )

    url = model_spec.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_spec.model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": model_spec.temperature,
        "max_tokens": model_spec.max_tokens,
    }

    t0 = time.perf_counter()
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    latency = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()

    try:
        text = data["choices"][0]["message"]["content"]
    except Exception as e:
        raise RuntimeError(f"Unexpected response format from {model_spec.name}: {data}") from e

    return text, latency


def call_ollama(model_spec: ModelSpec, prompt: str, timeout: int = 180) -> Tuple[str, float]:
    """
    Uses Ollama's /api/generate endpoint with stream=false.
    """
    base = model_spec.base_url or "http://localhost:11434"
    url = base.rstrip("/") + "/api/generate"
    payload = {
        "model": model_spec.model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": model_spec.temperature,
            "num_predict": model_spec.max_tokens,
        },
    }

    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=timeout)
    latency = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()

    text = data.get("response", "")
    return text, latency


def generate_response(model_spec: ModelSpec, prompt: str) -> Tuple[str, float]:
    provider = model_spec.provider.lower().strip()
    if provider == "openai_compatible":
        return call_openai_compatible(model_spec, prompt)
    if provider == "ollama":
        return call_ollama(model_spec, prompt)
    raise ValueError(f"Unsupported provider: {model_spec.provider}")


# =========================
# Dataset loading
# =========================

def load_gsm8k_subset(n: int, seed: int) -> List[Dict[str, Any]]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    indices = list(range(len(ds)))
    rnd = random.Random(seed)
    rnd.shuffle(indices)
    chosen = indices[:n]

    rows = []
    for i in chosen:
        item = ds[i]
        rows.append({
            "dataset": "gsm8k",
            "question_id": f"gsm8k_{i}",
            "question": item["question"],
            "gold_answer_raw": item["answer"],
            "gold_answer": parse_gsm8k_gold(item["answer"]),
        })
    return rows


def load_mmlu_subset(n: int, seed: int) -> List[Dict[str, Any]]:
    """
    Uses the 'test' split if present; otherwise tries 'dev' subset behavior from the HF dataset.
    We sample across the full split to keep the script simple and realistic for a student project.
    """
    try:
        ds = load_dataset("cais/mmlu", "all", split="test")
    except Exception:
        ds = load_dataset("cais/mmlu", "all", split="dev")

    indices = list(range(len(ds)))
    rnd = random.Random(seed)
    rnd.shuffle(indices)
    chosen = indices[:n]

    rows = []
    label_map = {0: "A", 1: "B", 2: "C", 3: "D"}

    for i in chosen:
        item = ds[i]

        choices = item.get("choices", [])
        if len(choices) != 4:
            # Skip malformed items
            continue

        answer = item.get("answer")
        if isinstance(answer, str) and answer in {"A", "B", "C", "D"}:
            gold = answer
        elif isinstance(answer, int):
            gold = label_map.get(answer)
        else:
            # best effort
            gold = label_map.get(int(answer)) if answer is not None else None

        rows.append({
            "dataset": "mmlu",
            "question_id": f"mmlu_{i}",
            "subject": item.get("subject", "unknown"),
            "question": item["question"],
            "A": choices[0],
            "B": choices[1],
            "C": choices[2],
            "D": choices[3],
            "gold_answer_raw": answer,
            "gold_answer": gold,
        })

    return rows


# =========================
# Prompt formatting
# =========================

def build_prompt(row: Dict[str, Any], condition: str) -> str:
    dataset = row["dataset"]
    template = PROMPT_VARIANTS[condition][dataset]
    return template.format(**row)


# =========================
# Evaluation
# =========================

def score_prediction(dataset: str, model_output: str, gold_answer: str) -> Tuple[Optional[str], int]:
    if dataset == "gsm8k":
        pred = extract_final_number(model_output)
        correct = int(numeric_equal(pred, gold_answer))
        return pred, correct

    if dataset == "mmlu":
        pred = extract_choice_letter(model_output)
        correct = int(pred == gold_answer)
        return pred, correct

    raise ValueError(f"Unknown dataset: {dataset}")


def run_experiment(
    models: List[ModelSpec],
    gsm8k_n: int,
    mmlu_n: int,
    seed: int,
    out_dir: Path,
) -> pd.DataFrame:
    ensure_dir(out_dir)

    gsm_rows = load_gsm8k_subset(gsm8k_n, seed)
    mmlu_rows = load_mmlu_subset(mmlu_n, seed + 1)
    items = gsm_rows + mmlu_rows

    all_results: List[Dict[str, Any]] = []

    total = len(items) * len(models) * len(PROMPT_VARIANTS)
    done = 0

    print(f"Loaded {len(gsm_rows)} GSM8K items and {len(mmlu_rows)} MMLU items.")
    print(f"Total generations to run: {total}")

    for row in items:
        for model in models:
            for condition in PROMPT_VARIANTS.keys():
                prompt = build_prompt(row, condition)

                error_msg = ""
                output_text = ""
                latency = float("nan")
                predicted = None
                correct = 0

                try:
                    output_text, latency = generate_response(model, prompt)
                    predicted, correct = score_prediction(row["dataset"], output_text, row["gold_answer"])
                except Exception as e:
                    error_msg = str(e)

                result = {
                    "dataset": row["dataset"],
                    "question_id": row["question_id"],
                    "subject": row.get("subject"),
                    "model_name": model.name,
                    "provider": model.provider,
                    "model_id": model.model,
                    "condition": condition,
                    "gold_answer": row["gold_answer"],
                    "predicted_answer": predicted,
                    "correct": correct,
                    "latency_sec": latency,
                    "output_word_count": word_count(output_text),
                    "output_text": output_text,
                    "error": error_msg,
                    "temperature": model.temperature,
                    "max_tokens": model.max_tokens,
                }
                all_results.append(result)

                done += 1
                print(f"[{done}/{total}] {row['dataset']} | {model.name} | {condition} | correct={correct}")

    df = pd.DataFrame(all_results)
    raw_path = out_dir / "raw_results.csv"
    df.to_csv(raw_path, index=False, encoding="utf-8")
    print(f"Saved raw results to: {raw_path}")
    return df


# =========================
# Summaries and statistics
# =========================

def summarize_results(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    grouped = (
        df.groupby(["model_name", "dataset", "condition"], dropna=False)
        .agg(
            n=("correct", "size"),
            accuracy=("correct", "mean"),
            mean_latency_sec=("latency_sec", "mean"),
            mean_output_word_count=("output_word_count", "mean"),
        )
        .reset_index()
    )
    grouped["accuracy_pct"] = grouped["accuracy"] * 100.0

    path = out_dir / "summary_by_model_condition.csv"
    grouped.to_csv(path, index=False, encoding="utf-8")
    print(f"Saved summary table to: {path}")
    return grouped


def paired_condition_test(
    df: pd.DataFrame,
    metric: str,
    condition_a: str,
    condition_b: str,
    model_name: Optional[str] = None,
    dataset: Optional[str] = None,
) -> Dict[str, Any]:
    sub = df.copy()
    if model_name is not None:
        sub = sub[sub["model_name"] == model_name]
    if dataset is not None:
        sub = sub[sub["dataset"] == dataset]

    pivot = sub.pivot_table(
        index=["question_id"],
        columns="condition",
        values=metric,
        aggfunc="first",
    )

    if condition_a not in pivot.columns or condition_b not in pivot.columns:
        return {
            "model_name": model_name or "ALL",
            "dataset": dataset or "ALL",
            "metric": metric,
            "comparison": f"{condition_a} vs {condition_b}",
            "n_pairs": 0,
            "test": "wilcoxon",
            "statistic": np.nan,
            "p_value": np.nan,
        }

    pair = pivot[[condition_a, condition_b]].dropna()
    if len(pair) < 3:
        stat = np.nan
        p = np.nan
    else:
        try:
            stat, p = wilcoxon(pair[condition_a], pair[condition_b], zero_method="wilcox", alternative="two-sided")
        except Exception:
            stat, p = np.nan, np.nan

    return {
        "model_name": model_name or "ALL",
        "dataset": dataset or "ALL",
        "metric": metric,
        "comparison": f"{condition_a} vs {condition_b}",
        "n_pairs": int(len(pair)),
        "test": "wilcoxon",
        "statistic": stat,
        "p_value": p,
    }


def run_significance_tests(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    models = sorted(df["model_name"].dropna().unique().tolist())
    datasets = sorted(df["dataset"].dropna().unique().tolist())
    metrics = ["correct", "output_word_count", "latency_sec"]
    comparisons = [("polite", "neutral"), ("polite", "impolite"), ("neutral", "impolite")]

    for model_name in models:
        for dataset in datasets:
            for metric in metrics:
                for a, b in comparisons:
                    rows.append(
                        paired_condition_test(
                            df=df,
                            metric=metric,
                            condition_a=a,
                            condition_b=b,
                            model_name=model_name,
                            dataset=dataset,
                        )
                    )

    out = pd.DataFrame(rows)
    path = out_dir / "significance_tests.csv"
    out.to_csv(path, index=False, encoding="utf-8")
    print(f"Saved significance tests to: {path}")
    return out


# =========================
# LaTeX export
# =========================

def latex_escape(s: Any) -> str:
    if pd.isna(s):
        return ""
    s = str(s)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s


def make_accuracy_table(summary_df: pd.DataFrame) -> str:
    """
    Creates one combined LaTeX table with mean accuracy (%) by model and condition,
    aggregated across datasets.
    """
    agg = (
        summary_df.groupby(["model_name", "condition"], dropna=False)["accuracy_pct"]
        .mean()
        .reset_index()
    )
    pivot = agg.pivot(index="model_name", columns="condition", values="accuracy_pct").reset_index()
    for col in ["polite", "neutral", "impolite"]:
        if col not in pivot.columns:
            pivot[col] = np.nan

    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(r"\caption{Mean accuracy (\%) across prompt conditions}")
    lines.append(r"\label{tab:accuracy-results}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Model} & \textbf{Polite} & \textbf{Neutral} & \textbf{Impolite} \\")
    lines.append(r"\midrule")
    for _, row in pivot.iterrows():
        lines.append(
            f"{latex_escape(row['model_name'])} & "
            f"{row['polite']:.2f} & {row['neutral']:.2f} & {row['impolite']:.2f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_length_latency_table(summary_df: pd.DataFrame) -> str:
    agg = (
        summary_df.groupby(["model_name", "condition"], dropna=False)
        .agg(
            mean_output_word_count=("mean_output_word_count", "mean"),
            mean_latency_sec=("mean_latency_sec", "mean"),
        )
        .reset_index()
    )

    models = sorted(agg["model_name"].unique().tolist())
    conds = ["polite", "neutral", "impolite"]

    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(r"\caption{Mean response length and latency by prompt condition}")
    lines.append(r"\label{tab:length-latency}")
    lines.append(r"\begin{tabular}{lcccccc}")
    lines.append(r"\toprule")
    lines.append(r"\multirow{2}{*}{\textbf{Model}} & \multicolumn{2}{c}{\textbf{Polite}} & \multicolumn{2}{c}{\textbf{Neutral}} & \multicolumn{2}{c}{\textbf{Impolite}} \\")
    lines.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    lines.append(r"& Length & Latency & Length & Latency & Length & Latency \\")
    lines.append(r"\midrule")

    for model in models:
        rowparts = [latex_escape(model)]
        for cond in conds:
            sub = agg[(agg["model_name"] == model) & (agg["condition"] == cond)]
            if len(sub) == 0:
                rowparts.extend(["", ""])
            else:
                rowparts.extend([
                    f"{sub['mean_output_word_count'].iloc[0]:.2f}",
                    f"{sub['mean_latency_sec'].iloc[0]:.2f}",
                ])
        lines.append(" & ".join(rowparts) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_stats_table(stats_df: pd.DataFrame) -> str:
    subset = stats_df[
        (stats_df["metric"] == "correct")
    ].copy()

    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(r"\caption{Statistical comparison between prompt conditions (accuracy)}")
    lines.append(r"\label{tab:stats}")
    lines.append(r"\begin{tabular}{llcccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Model} & \textbf{Comparison} & \textbf{Dataset} & \textbf{Test} & \textbf{Statistic} & \textbf{p-value} \\")
    lines.append(r"\midrule")

    for _, row in subset.iterrows():
        stat = "" if pd.isna(row["statistic"]) else f"{row['statistic']:.4f}"
        p = "" if pd.isna(row["p_value"]) else f"{row['p_value']:.4f}"
        lines.append(
            f"{latex_escape(row['model_name'])} & "
            f"{latex_escape(row['comparison'])} & "
            f"{latex_escape(row['dataset'])} & "
            f"{latex_escape(row['test'])} & "
            f"{stat} & {p} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def export_latex_tables(summary_df: pd.DataFrame, stats_df: pd.DataFrame, out_dir: Path) -> Path:
    content = []
    content.append("% Paste these tables into your LaTeX paper")
    content.append(r"\usepackage{booktabs}")
    content.append(r"\usepackage{multirow}")
    content.append(r"\usepackage{float}")
    content.append("")
    content.append(make_accuracy_table(summary_df))
    content.append("")
    content.append(make_length_latency_table(summary_df))
    content.append("")
    content.append(make_stats_table(stats_df))
    content.append("")

    path = out_dir / "latex_results_tables.tex"
    path.write_text("\n".join(content), encoding="utf-8")
    print(f"Saved LaTeX tables to: {path}")
    return path


# =========================
# Config loader
# =========================

def load_config(config_path: Path) -> List[ModelSpec]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    models = []
    for item in data["models"]:
        models.append(ModelSpec(
            name=item["name"],
            provider=item["provider"],
            model=item["model"],
            base_url=item.get("base_url"),
            api_key_env=item.get("api_key_env"),
            temperature=float(item.get("temperature", 0.0)),
            max_tokens=int(item.get("max_tokens", 128)),
        ))
    return models


# =========================
# Main
# =========================

def main() -> None:
    parser = argparse.ArgumentParser(description="Run prompt politeness benchmark.")
    parser.add_argument("--config", type=str, required=True, help="Path to JSON config file.")
    parser.add_argument("--gsm8k", type=int, default=25, help="Number of GSM8K test items.")
    parser.add_argument("--mmlu", type=int, default=25, help="Number of MMLU items.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out", type=str, default="prompt_politeness_results", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    ensure_dir(out_dir)

    models = load_config(Path(args.config))
    df = run_experiment(
        models=models,
        gsm8k_n=args.gsm8k,
        mmlu_n=args.mmlu,
        seed=args.seed,
        out_dir=out_dir,
    )

    summary_df = summarize_results(df, out_dir)
    stats_df = run_significance_tests(df, out_dir)
    export_latex_tables(summary_df, stats_df, out_dir)

    print("\nDone.")
    print("Files created:")
    print(f"  - {out_dir / 'raw_results.csv'}")
    print(f"  - {out_dir / 'summary_by_model_condition.csv'}")
    print(f"  - {out_dir / 'significance_tests.csv'}")
    print(f"  - {out_dir / 'latex_results_tables.tex'}")


if __name__ == "__main__":
    main()
