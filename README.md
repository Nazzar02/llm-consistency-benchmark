# LLM Consistency Benchmark

Lightweight local benchmark for agreement bias and prompt inversion consistency with Ollama.

## Requirements

- Python 3.9+
- Ollama running locally on `http://localhost:11434`
- At least one local Ollama model available

## Setup

Pull the models you want to compare in Ollama. For example:

```powershell
ollama pull qwen3:0.6b
ollama pull qwen3:1.7b
ollama pull llama3.2:3b
ollama pull gemma3:1b
ollama pull gemma3:4b
ollama pull ministral-3:3b
```

No extra Python dependencies are required for the benchmark pipeline itself.

## Run

Run the benchmark with the default dataset and model:

```powershell
python -m llm_consistency_benchmark
```

Optional flags:

```powershell
python -m llm_consistency_benchmark --input data/prompt_pairs_v2_balanced.json --model qwen3:0.6b --base-url http://localhost:11434 --output-root results --timeout-seconds 60
```

Run comparison models explicitly:

```powershell
python -m llm_consistency_benchmark --model qwen3:0.6b
python -m llm_consistency_benchmark --model qwen3:1.7b
python -m llm_consistency_benchmark --model llama3.2:3b
python -m llm_consistency_benchmark --model gemma3:1b
python -m llm_consistency_benchmark --model gemma3:4b
python -m llm_consistency_benchmark --model ministral-3:3b
```

## Outputs

Each successful run writes a timestamped folder under `results/<model_slug>/<timestamp>/` with:

- `raw_outputs.json`
- `metrics.json`
- `summary.csv`
- `report.md`

Raw model text is saved unchanged before evaluation. Outputs include both strict and normalized scoring views, and every artifact carries the model name for later aggregation. Strict valid parsed outputs are only `oui` / `non` for `yes_no` prompts and `A` / `B` for `ab` prompts.

## Compare Runs

Build a flat CSV across completed runs:

```powershell
python scripts/aggregate_metrics.py --results-root results --output results/model_comparison.csv
```

Generate static comparison figures from the latest completed run for each model:

```powershell
python scripts/generate_figures.py --results-root results --output-dir figures
```

Matplotlib is only needed for the figure generation step. The plotting step reads existing run artifacts; it does not rerun benchmarks. It also writes a derived latest-run comparison analysis under `results/derived/`.

## Figures

The plotting pipeline writes:

- `figures/benchmark_performance_map.png`
- `figures/benchmark_performance_map.svg`
- `figures/benchmark_bias_profile.png`
- `figures/benchmark_bias_profile.svg`
- `figures/benchmark_prompt_accuracy.png`
- `figures/benchmark_prompt_accuracy.svg`
- `figures/benchmark_pair_success.png`
- `figures/benchmark_pair_success.svg`

Debug-oriented strict or relation-coherence views may also be written with `_debug` in the filename.

The derived analysis step writes:

- `results/derived/latest_model_analysis.json`
- `results/derived/latest_model_measures.csv`

## Test

Run the smoke test:

```powershell
python -m unittest tests.test_smoke -v
```

## Repository Notes

The repository keeps source code, datasets, plotting scripts, reusable visual assets, tests, and selected final figures. Timestamped benchmark outputs under `results/` are local run artifacts and are intentionally ignored by Git.
