# AGENTS.md

## Project goal
Build a local benchmark for LLM agreement bias and prompt inversion consistency using Ollama.

## Technical rules
- Prefer simple Python scripts over notebooks.
- Keep dependencies minimal.
- Use deterministic parsing with exact-match outputs.
- Save all raw model outputs before scoring.
- Do not introduce heavy frameworks.
- Default local model for MVP: qwen3:0.6b.
- All outputs must be reproducible and stored under results/.

## Output expectations
- A JSON results file per run
- A CSV summary
- A short Markdown report
- Clear CLI commands in README

## Visual / writing style
- Keep the README sober, premium, and concise.
- Use a clean research-demo tone.
- Reuse the polished visual DNA of the user's Swiss data projects without overdesigning.