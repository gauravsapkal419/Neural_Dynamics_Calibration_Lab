# Neural Dynamics Calibration Lab

**Benchmarking how well optimization methods can recover the parameters of a brain-inspired dynamical model from limited simulations.**

This project creates a controlled “inverse problem”: a Wilson–Cowan neural-mass model generates a synthetic brain signal using known parameters. An optimization method is then given only the resulting signal and must find parameter values that reproduce its statistical features.

The central question is:

> Under a fixed simulation budget, which search strategy most reliably recovers the hidden model parameters?

## Why this matters

Scientific and engineering models often contain parameters that cannot be measured directly. Instead, researchers tune those parameters until the model reproduces observed data.

This is called **model calibration** or an **inverse problem**.

For example, in neuroscience, a model may describe interactions between excitatory and inhibitory neural populations. Researchers can simulate its activity, but they may not know the exact connection strengths or time constants. Calibration searches for parameter values that make the simulated activity resemble real or target activity.

This project turns that idea into a small, reproducible experiment.

## What the model does

The project uses a two-population Wilson–Cowan model:

- An **excitatory** neural population
- An **inhibitory** neural population

Their activity evolves over time according to coupled differential equations. By changing the connection strengths, external drive, inhibition time constant, and noise level, the model can produce different kinds of activity, including stable activity and oscillations.

The Wilson–Cowan model is a classic mathematical description of interacting excitatory and inhibitory neural populations. [Wilson & Cowan, 1972]

## The calibration task

Each task works like this:

1. The system chooses hidden “true” parameters.
2. It simulates neural activity using those parameters.
3. It calculates summary statistics from the activity, such as mean activity, variability, dominant rhythm, and rhythm strength.
4. It hides the true parameters.
5. An optimization method receives only the target statistics and a limited number of allowed simulations.
6. The method proposes parameter values, receives an error score, and tries to improve.

A method succeeds when its best parameter set produces statistics close enough to the target statistics.

```text
Hidden parameters
        |
        v
Wilson-Cowan simulator
        |
        v
Synthetic neural activity
        |
        v
Summary statistics
        |
        v
Target statistics
        |
        v
Optimizer tries parameters -> error score -> improves
```

## What is compared

The benchmark compares several search strategies under the same simulation budget:

| Method | Idea |
|---|---|
| Random search | Samples parameter combinations randomly |
| Nelder–Mead | A local, derivative-free optimization method |
| TPE | A Bayesian-style method that learns from previous trials |
| CMA-ES | An evolutionary strategy that adapts its search distribution |
| Heuristic agent | A simple automated baseline that can later be replaced by an LLM agent |

The important comparison is not only the final error. The project also records how quickly each method improves, how many simulations it used, and whether it found an acceptable solution within the budget.

## What you can explore

Use the interactive notebook if you want to learn by changing sliders and pressing buttons.

- Change the seven model parameters and observe the simulated activity.
- Create a target signal from hidden parameters.
- Run a search method and watch it try to recover the parameters.
- Compare methods using the same simulation budget.
- Check that saved results can be reproduced exactly.
- Change the tolerance, parameter bounds, or simulation budget and see how difficulty changes.

Use the editable notebook if you want to understand the code line by line.

## Project structure

```text
src/simfit/
  wilson_cowan.py       Neural-mass simulator
  scoring.py            Converts signals into target statistics
  tasks.py              Creates calibration tasks
  harness.py            Runs methods under a fixed simulation budget
  optimizers.py         Random, Nelder-Mead, TPE, and CMA-ES methods
  agent.py              Placeholder for an AI/LLM-based search agent
  replay.py             Re-scores saved attempts without searching again
  stats.py              Bootstrap confidence intervals
  runcard.py            Records software versions and code hash

scripts/
  first_run.py          Quick demonstration
  make_tasks.py         Creates the benchmark tasks
  run_benchmark.py      Runs the full comparison
  report.py             Creates tables and plots
  replay_check.py       Checks result reproducibility

notebooks/
  simfit_arena_interactive.ipynb  Slider/button interface
  simfit_arena_editable.ipynb     Editable learning interface

tests/
  Automatic checks for the simulator and experiment harness
```

## Getting started

Create and activate the environment:

```bash
conda create -n wc_env python=3.11
conda activate wc_env
```

Install the project:

```bash
pip install -e ".[dev]"
```

Run the tests:

```bash
pytest
```

Run the interactive notebook:

```bash
jupyter lab
```

Then open:

```text
notebooks/simfit_arena_interactive.ipynb
```

For the full benchmark:

```bash
python scripts/make_tasks.py
python scripts/run_benchmark.py 60 24
python scripts/report.py
python scripts/replay_check.py
```

## Reproducibility

Every experiment records:

- The random seed
- The method name
- The simulation budget
- Every proposed parameter set
- Every error score
- The best result
- Software versions
- A hash of the project code

The replay script re-scores saved attempts without running a new search. If the scores match the original results, the experiment is reproducible.

## Current limitation

With the current scoring tolerances, random search may solve many tasks. That means the benchmark may not clearly distinguish between methods.

To make the task harder:

- Tighten the tolerance scales in `src/simfit/scoring.py`
- Widen the parameter bounds in `src/simfit/sims/wilson_cowan.py`
- Reduce the simulation budget
- Add more target statistics
- Use more difficult target regimes

This is intentional: benchmark design is part of the project. A benchmark is useful only when it can separate methods that perform differently.

##  What I will learn:

This project helps one to get hands on experience with:

- Scientific computing in Python
- Dynamical systems and neural-mass modeling
- Signal processing and feature extraction
- Simulation-based model calibration
- Black-box optimization
- Benchmark design and fair comparison
- Experiment logging and reproducibility
- Statistical reporting with confidence intervals
- Automated testing
- Interactive data-science interfaces
- Software engineering practices such as modular code and documentation

## References

- Wilson, H. R., & Cowan, J. D. (1972). *Excitatory and inhibitory interactions in localized populations of model neurons.* Biophysical Journal, 12(1), 1–24. https://doi.org/10.1016/S0006-3495(72)86068-5
- Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). *Algorithms for hyper-parameter optimization.* Advances in Neural Information Processing Systems 24.
- Hansen, N., & Ostermeier, A. (2001). *Completely derandomized self-adaptation in evolution strategies.* Evolutionary Computation, 9(2), 159–195. https://doi.org/10.1162/106365601750190398
- Optuna documentation: https://optuna.org/