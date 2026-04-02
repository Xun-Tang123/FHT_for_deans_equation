# Getting started

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,docs]"
```

## Run tests

```bash
python -m pytest tests/ -v
```

Useful focused runs:

```bash
python -m pytest tests/test_core.py -v
python -m pytest tests/test_integration.py -v
python -m pytest tests/test_wavelet_fht.py -v
python -m pytest tests/test_docs_content.py -v
```

## Reproduce the paper pipeline

```bash
./reproduce.sh
./reproduce.sh --quick
./reproduce.sh --scripts
```

## Build the doc-site

```bash
./scripts/build_docs.sh
```

This writes both HTML and XML outputs under `docs/_build/` and also copies the raw `llms.txt` packet into both build directories.

## Reading order for a new contributor

If the goal is general familiarity:

1. `README.md`
2. `DEVELOPER.md`
3. [About](about.md)
4. [Architecture](architecture.md)
5. [Reference index](reference/index.md)

If the goal is binary-tree migration work:

1. [Binary-tree model](binary-tree-model.md)
2. `src/fht_deans/core/tree.py`
3. `src/fht_deans/tensors/wavelet_fht.py`
4. `src/fht_deans/algorithms/wavelet_fht_sketch.py`
5. `src/fht_deans/algorithms/wavelet_fht_interpolation.py`
6. `tests/test_core.py` and `tests/test_integration.py`

## Next

Read [Testing](testing.md) for the current test layers, or use [llms.txt](llms.txt) for a compact agent reading route.
