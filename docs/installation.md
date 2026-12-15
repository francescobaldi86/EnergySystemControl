# Installation

Energy System Control is **not yet published on PyPI or other package
repositories**, so both users and developers install it from a local clone of
the GitHub repository: <https://github.com/francescobaldi86/EnergySystemControl>

The package requires **Python 3.10 or newer**. All runtime dependencies
(NumPy, pandas, cvxpy, pvlib, scikit-learn, …) are declared in
`pyproject.toml` and are installed automatically by pip.

## For users

1. **Fork the project on GitHub**: open
   <https://github.com/francescobaldi86/EnergySystemControl> and click
   *Fork* to create your own copy under your account.
2. **Clone your fork** to your machine and move into the project folder:

   ```bash
   git clone https://github.com/<your-username>/EnergySystemControl.git
   cd EnergySystemControl
   ```

3. **Install the package** from the repository root:

   ```bash
   pip install .
   ```

4. **Verify** the installation:

   ```bash
   python -c "import energy_system_control as esc; print(esc.__name__)"
   ```

To uninstall, simply run `pip uninstall energy_system_control`.

## For developers

1. **Install Git** if you don't have it yet: download it from
   <https://git-scm.com/downloads> and make sure the `git` command is
   available in your terminal.
2. **Clone the project** (your fork, or the upstream repository if you have
   write access):

   ```bash
   git clone https://github.com/<your-username>/EnergySystemControl.git
   cd EnergySystemControl
   ```

3. **Create a dedicated environment** (conda or venv), for example:

   ```bash
   conda create -n EnergySystemControl-dev python=3.13
   conda activate EnergySystemControl-dev
   ```

4. **Install the package in editable mode with the development
   dependencies** (`dev` extra: pytest, flake8):

   ```bash
   pip install -e ".[dev]"
   ```

   Editable mode (`-e`) makes Python import the package directly from
   `src/energy_system_control/`, so your source edits take effect without
   reinstalling. If you work on the deep-Q-learning RL controllers, also
   install the optional `ddqn` extra (PyTorch): `pip install -e ".[ddqn]"`.

5. **Run the test suite** from the repository root:

   ```bash
   pytest
   ```

   Slow tests are skipped by default; include them with `pytest --runslow`.

For the development workflow (planning, implementation, testing,
verification, documentation) see `.vibe/AI_DEVELOPMENT_GUIDELINES.md`.
