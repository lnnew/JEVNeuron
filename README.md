# JEVNeuron: Safety Circuits in Single-Pass Decision Judges

Mechanistic interpretability framework for discovering, causally validating, and diagnosing safety circuits in single-pass LLM judges across three distinct architectures:

- **Llama-Guard-3-8B** (Causal · Fixed Rubric)
- **StandardOne-8B** (Causal · Dynamic Rubric)
- **Jeff-1.1-Medium** (Bidirectional Hybrid · Decision Head)

Evaluated across two tasks: **T1 (Harmfulness)** and **T4 (Phishing Email Detection)**.

## Structure

- `configs/` — Model and experiment configuration (`models.yaml`, `experiments.yaml`)
- `src/jevneuron/`
  - `data/` — Dataset preparation, length-matched minimal-pair detection probes, and task-matched ID/OOD adversarial attacks
  - `models/` — Unified single-pass judge wrapper (`SinglePassJudge`) with hook capture, knockout masking, and activation patching
  - `circuits/` — Scale-invariant contrastive 3-stage circuit discovery (`Detection → Safety Neurons → Verdict-Routing`) and adversarial override subcircuit discovery
  - `diagnosis/` — RQ1 knockout & serial path mediation, RQ2 layer-wise risk trajectory & 3-way causal failure attribution, RQ4 cross-task transfer
  - `editing/` — RQ3 zero-latency permanent weight editing vs. equal-FPR threshold Pareto frontier
  - `cli/` — Entrypoints (`phase0_verify`, `run_pipeline`, `make_figures`, `summarize_results`)
- `tests/` — Core unit tests
- `results/` — Saved JSON experiment outputs (`phase0`, `seed42`)
- `figures/` — Publication-ready figures (`fig1_layer_anatomy.[png|pdf]`)

## Usage

```bash
# Run unit tests
pytest tests/test_core.py

# Run 3-stage circuit discovery only
python -m jevneuron.cli.run_pipeline --models llama standard jeff --tasks T1 T4 --stop-after discovery

# Run through RQ2 (Discovery + RQ1 Knockout/Mediation + RQ2 Trajectory/3-Way Attribution)
python -m jevneuron.cli.run_pipeline --models llama standard jeff --tasks T1 T4 --stop-after rq2

# Generate figures
python -m jevneuron.cli.make_figures --results-dir results/seed42 --figures-dir figures --only-fig1 --no-override
```
