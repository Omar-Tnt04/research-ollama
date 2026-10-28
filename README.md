# Does prompt politeness change LLM answers?

A small, reproducible experiment that measures whether the **tone of a prompt** (polite, neutral, impolite) changes how local language models answer: their **accuracy**, **latency**, and **output length**.

Models run locally through [Ollama](https://ollama.com). Questions come from two standard benchmarks: **GSM8K** (math word problems) and **MMLU** (multiple-choice knowledge). Each question is asked in all three tones, so conditions are compared on the same items with a paired test.

## Setup at a glance

| | |
|---|---|
| Models | Llama 3.2, Qwen 2.5 3B, Qwen 2.5 7B (via Ollama) |
| Benchmarks | GSM8K, MMLU |
| Conditions | polite · neutral · impolite (same question, different tone) |
| Metrics | accuracy, latency (s), output word count |
| Statistics | Wilcoxon signed-rank test for each pair of conditions |
| Decoding | temperature 0, max 128 tokens |

## Pilot results

The results in [`prompt_politeness_results_99/`](prompt_politeness_results_99) are a **pilot run with a small sample: 5 GSM8K and 6 MMLU questions per model and condition.** At that size, accuracy differences are not statistically significant, so they should not be read as an effect of tone.

What the pilot does show:

- **Latency:** polite prompts were slower for every model, which is consistent with longer prompts taking longer to process. For Llama 3.2 on MMLU, the paired test gives p ≈ 0.03 for polite vs. neutral and polite vs. impolite.
- **Accuracy:** no consistent direction across models. The sample is far too small to conclude anything.

The script defaults to 25 questions per benchmark; a larger run is the next step.

## Repository contents

```text
.
├── run_prompt_politeness_experiment.py     # Experiment runner
├── prompt_politeness_config_example.json   # Models and generation settings
├── requirements.txt                        # Python dependencies
└── prompt_politeness_results_99/           # Pilot run outputs
    ├── raw_results.csv                     # One row per model × question × tone
    ├── summary_by_model_condition.csv      # Accuracy, latency, length per condition
    ├── significance_tests.csv              # Wilcoxon tests between tones
    └── latex_results_tables.tex            # Tables ready to paste into a LaTeX report
```

## Reproducing the experiment

**1. Install Ollama and pull the models**

```bash
ollama pull llama3.2
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
```

**2. Install the Python dependencies** (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

GSM8K and MMLU are downloaded automatically from Hugging Face on the first run.

**3. Run**

```bash
python run_prompt_politeness_experiment.py \
  --config prompt_politeness_config_example.json \
  --gsm8k 25 --mmlu 25 --seed 42 \
  --out prompt_politeness_results
```

| Argument | Default | Meaning |
|---|---|---|
| `--config` | *(required)* | JSON file listing the models |
| `--gsm8k` | 25 | Number of GSM8K questions |
| `--mmlu` | 25 | Number of MMLU questions |
| `--seed` | 42 | Random seed for question sampling |
| `--out` | `prompt_politeness_results` | Output folder |

Model names in the config must match `ollama list`.

## How answers are scored

- **GSM8K:** the final number is extracted from the answer and compared with the reference.
- **MMLU:** the model is asked to answer with a single letter (A–D), which is compared with the key.

## Limitations

- Pilot sample sizes are small; treat the included results as a test of the pipeline, not a finding.
- Latency depends on hardware and the Ollama version, so compare latency only within one machine.
- Even at temperature 0, local generation is not always perfectly deterministic.

## Author

Omar Tentouch · [GitHub](https://github.com/Omar-Tnt04) · [LinkedIn](https://www.linkedin.com/in/omar-tentouch)
