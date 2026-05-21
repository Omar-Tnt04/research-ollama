# Prompt Politeness Evaluation with Ollama

This repository contains a reproducible experiment that measures how prompt politeness affects responses from local large language models served through Ollama.

The experiment compares model behavior across prompt conditions and reports response length, latency, accuracy, and statistical significance tests.

## Repository contents

```text
.
├── prompt_politeness_config_example.json   # Experiment configuration
├── run_prompt_politeness.py                # Main experiment runner
├── raw_results.csv                         # Raw model responses and measurements
├── summary_by_model_condition.csv          # Aggregated metrics by model and prompt condition
├── significance_tests.csv                  # Statistical comparison results
└── latex_results_tables.tex                # LaTeX tables generated from the results
```

Some filenames may vary slightly depending on the export settings, but the workflow remains the same.

## Requirements

- Python 3.10 or later
- Ollama installed locally
- At least one Ollama model pulled and available
- The Python packages listed below

Install the required Python packages:

```bash
pip install pandas numpy scipy requests
```

Install Ollama, then pull the models used in the experiment:

```bash
ollama pull llama3.2
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
```

Check that Ollama is available:

```bash
ollama list
```

## Setup

Clone the repository:

```bash
git clone https://github.com/Omar-Tnt04/research-ollama.git
cd research-ollama
```

Create and activate a virtual environment.

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install pandas numpy scipy requests
```

## Configuration

The experiment is controlled by:

```text
prompt_politeness_config_example.json
```

This file defines the models, prompt conditions, test questions, and evaluation settings.

Before running the experiment, make sure the model names in the configuration file match the models installed in Ollama:

```bash
ollama list
```

## Reproducing the results

Run the experiment from the repository root:

```bash
python run_prompt_politeness.py
```

If the script supports an explicit configuration argument, use:

```bash
python run_prompt_politeness.py --config prompt_politeness_config_example.json
```

The run produces the result files used in the analysis:

```text
raw_results.csv
summary_by_model_condition.csv
significance_tests.csv
latex_results_tables.tex
```

## Output files

### `raw_results.csv`

Contains the raw experiment records, including the model, prompt condition, response, response length, latency, and correctness score.

### `summary_by_model_condition.csv`

Contains aggregated results by model and prompt condition, including mean response length, mean latency, and accuracy.

### `significance_tests.csv`

Contains statistical comparisons between prompt conditions.

### `latex_results_tables.tex`

Contains LaTeX tables generated from the experiment results for use in reports or papers.

## Reproducibility notes

Results may vary slightly between runs because local LLM generation is not always perfectly deterministic. Hardware, Ollama version, model version, and generation parameters can affect latency and output quality.

For the most consistent reproduction:

1. Use the same Ollama model versions.
2. Keep the same configuration file.
3. Run the experiment on the same machine when comparing latency.
4. Avoid running other heavy processes during benchmarking.

## Project goal

The goal of this experiment is to test whether polite prompt phrasing changes measurable response characteristics in local instruction-tuned language models.

The repository keeps the workflow transparent by including the configuration, runner script, raw outputs, statistical summaries, and LaTeX-ready reporting tables.

## Author

Omar Tentouch  
GitHub: [Omar-Tnt04](https://github.com/Omar-Tnt04)
