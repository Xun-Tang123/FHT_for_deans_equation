# Contributing to FHT-Deans

Thank you for your interest in contributing to FHT-Deans! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/Xun-Tang123/FHT_for_deans_equation.git
   cd FHT_for_deans_equation
   ```
3. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -e ".[dev]"
   ```

## Development Workflow

### Running Tests

Before submitting changes, ensure all tests pass:

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_core.py -v

# Run with coverage
python -m pytest tests/ --cov=src/fht_deans --cov-report=html
```

### Code Style

We follow PEP 8 guidelines. Key points:
- Use 4 spaces for indentation (no tabs)
- Maximum line length of 100 characters
- Use descriptive variable names
- Add docstrings to all public functions and classes

### Docstring Format

Use NumPy-style docstrings:

```python
def function_name(param1, param2):
    """
    Brief description of the function.

    Longer description if needed.

    Parameters
    ----------
    param1 : type
        Description of param1.
    param2 : type
        Description of param2.

    Returns
    -------
    return_type
        Description of return value.

    Examples
    --------
    >>> function_name(1, 2)
    3
    """
    pass
```

## Types of Contributions

### Bug Reports

When reporting bugs, please include:
- Python version and operating system
- Minimal code example that reproduces the issue
- Full error traceback
- Expected vs actual behavior

### Feature Requests

For new features:
- Describe the use case
- Explain why existing functionality doesn't suffice
- Propose an implementation approach (optional)

### Code Contributions

1. Create a branch for your feature:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes with clear commit messages:
   ```bash
   git commit -m "Add feature: brief description"
   ```

3. Add tests for new functionality

4. Update documentation if needed

5. Push to your fork and submit a pull request

### Pull Request Guidelines

- Keep PRs focused on a single feature or fix
- Include tests for new code
- Update relevant documentation
- Ensure all tests pass
- Reference related issues in the PR description

## Project Structure

When adding new code, place it in the appropriate location:

```
src/fht_deans/
├── core/           # Core utilities (linalg, basis functions, tree ops)
├── simulation/     # SDE simulation code
├── wavelets/       # Wavelet transform code
├── tensors/        # Tensor network classes (WaveletFHT, FHT, TT)
└── algorithms/     # Sketching and interpolation algorithms
```

## Testing Guidelines

### Test Organization

- `tests/test_core.py` - Unit tests for core utilities
- `tests/test_simulation.py` - Tests for SDE simulation
- `tests/test_wavelets.py` - Tests for wavelet transforms
- `tests/test_integration.py` - Pipeline integration tests
- `tests/test_regression.py` - Numerical reproducibility tests
- `tests/test_paper_validation.py` - Validation against paper results

### Writing Tests

```python
import pytest
import numpy as np

class TestMyFeature:
    """Tests for my new feature."""

    def test_basic_functionality(self):
        """Test that basic case works."""
        result = my_function(input_data)
        expected = expected_output
        np.testing.assert_array_almost_equal(result, expected)

    def test_edge_case(self):
        """Test edge case handling."""
        with pytest.raises(ValueError):
            my_function(invalid_input)
```

## Questions?

If you have questions about contributing, please open an issue on GitHub or contact the maintainers directly.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
