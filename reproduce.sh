#!/bin/bash
# reproduce.sh - Automated reproduction script for FHT Dean-Kawasaki experiments
# SISC Reproducibility Badge Submission
#
# This script runs all experiments from the paper:
# "Solving the Fokker-Planck equation of discretized Dean-Kawasaki models
#  with functional hierarchical tensor"
#
# Authors: Xun Tang, Lexing Ying
# arXiv:2503.22816, 2025

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Print usage information
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Reproduce the numerical experiments from the FHT Dean-Kawasaki paper."
    echo ""
    echo "Options:"
    echo "  --help, -h     Show this help message"
    echo "  --quick        Run quick validation only (skip full experiments)"
    echo "  --scripts      Use Python scripts instead of Jupyter notebooks"
    echo "  --tests-only   Run only the test suite"
    echo "  --no-install   Skip package installation step"
    echo ""
    echo "Examples:"
    echo "  $0                    # Full reproduction using notebooks"
    echo "  $0 --scripts          # Full reproduction using Python scripts"
    echo "  $0 --quick            # Quick validation (reduced parameters)"
    echo "  $0 --tests-only       # Run test suite only"
    echo ""
    echo "Expected runtime:"
    echo "  --quick:    ~5-10 minutes"
    echo "  --scripts:  ~1-2 hours"
    echo "  full:       ~2-4 hours"
    exit 0
}

# Parse arguments
QUICK_MODE=false
USE_SCRIPTS=false
TESTS_ONLY=false
SKIP_INSTALL=false

for arg in "$@"; do
    case $arg in
        --help|-h)
            usage
            ;;
        --quick)
            QUICK_MODE=true
            ;;
        --scripts)
            USE_SCRIPTS=true
            ;;
        --tests-only)
            TESTS_ONLY=true
            ;;
        --no-install)
            SKIP_INSTALL=true
            ;;
        *)
            echo -e "${RED}Unknown option: $arg${NC}"
            usage
            ;;
    esac
done

echo "=========================================="
echo "FHT Dean-Kawasaki Reproduction Script"
echo "=========================================="
echo ""
echo "Paper: Solving the Fokker-Planck equation of discretized"
echo "       Dean-Kawasaki models with functional hierarchical tensors"
echo ""

if [ "$QUICK_MODE" = true ]; then
    echo -e "${YELLOW}Running in QUICK mode (validation only)${NC}"
fi
if [ "$USE_SCRIPTS" = true ]; then
    echo -e "${YELLOW}Using Python scripts instead of notebooks${NC}"
fi
if [ "$TESTS_ONLY" = true ]; then
    echo -e "${YELLOW}Running tests only${NC}"
fi
echo ""

# Create output directory
OUTPUT_DIR="reproduction_output"
mkdir -p "$OUTPUT_DIR"
mkdir -p "Saved_Figures"

echo "Output will be saved to: $OUTPUT_DIR/"
echo ""

# Function to run a notebook
run_notebook() {
    local notebook=$1
    local output_name=$(basename "$notebook" .ipynb)
    echo "Running: $notebook"
    if [ -f "$notebook" ]; then
        jupyter nbconvert --to notebook --execute "$notebook" \
            --output "$OUTPUT_DIR/${output_name}_executed.ipynb" \
            --ExecutePreprocessor.timeout=3600 \
            2>&1 | tee "$OUTPUT_DIR/${output_name}.log"
        echo -e "${GREEN}  Completed: $notebook${NC}"
    else
        echo -e "${RED}  Warning: $notebook not found${NC}"
    fi
    echo ""
}

# Step 1: Install package
if [ "$SKIP_INSTALL" = false ]; then
    echo "Step 1: Installing package in development mode..."
    echo "-------------------------------------------"
    pip install -e ".[all]" 2>&1 | tee "$OUTPUT_DIR/install.log" || {
        echo -e "${YELLOW}Warning: Package installation may have issues. Check install.log${NC}"
    }
    echo ""
else
    echo "Step 1: Skipping installation (--no-install)"
    echo ""
fi

# Step 2: Run tests
echo "Step 2: Running test suite..."
echo "-------------------------------------------"
python -m pytest tests/ -v 2>&1 | tee "$OUTPUT_DIR/test_results.log" || {
    echo -e "${YELLOW}Warning: Some tests may have failed. Check test_results.log${NC}"
}
echo ""

# If tests-only mode, exit here
if [ "$TESTS_ONLY" = true ]; then
    echo "=========================================="
    echo -e "${GREEN}Test suite completed!${NC}"
    echo "=========================================="
    echo "Results saved to: $OUTPUT_DIR/test_results.log"
    exit 0
fi

# Step 3: Data generation
echo "Step 3: Data Generation..."
echo "-------------------------------------------"

if [ "$QUICK_MODE" = false ]; then
    if [ "$USE_SCRIPTS" = true ]; then
        echo "Generating 1D data..."
        python scripts/generate_data.py --model 1d --samples 6000 2>&1 | tee "$OUTPUT_DIR/generate_1d.log"
        echo ""
        echo "Generating 2D data..."
        python scripts/generate_data.py --model 2d --samples 6000 2>&1 | tee "$OUTPUT_DIR/generate_2d.log"
    else
        run_notebook "Data_deposit_script/1D_Deans_FVM.ipynb"
        run_notebook "Data_deposit_script/2D_Dean_FVM.ipynb"
    fi
else
    echo "  Skipping data generation in quick mode"
fi
echo ""

# Step 4: Sketching
echo "Step 4: Sketching and Density Estimation..."
echo "-------------------------------------------"
if [ "$QUICK_MODE" = false ]; then
    if [ "$USE_SCRIPTS" = true ]; then
        echo "Running sketching..."
        python scripts/run_sketching.py --all --deg 25 --rank 15 2>&1 | tee "$OUTPUT_DIR/sketching.log"
    else
        run_notebook "notebooks/Sketching_script_deans.ipynb"
    fi
else
    echo "  Running paper validation test (quick mode)..."
    python -m pytest tests/test_paper_validation.py -v 2>&1 | tee "$OUTPUT_DIR/validation.log"
fi
echo ""

# Step 5: Figure generation
echo "Step 5: Figure Generation..."
echo "-------------------------------------------"
if [ "$QUICK_MODE" = false ]; then
    if [ "$USE_SCRIPTS" = true ]; then
        echo "Generating figures..."
        python scripts/generate_figures.py --all --no-show 2>&1 | tee "$OUTPUT_DIR/figures.log"
    else
        run_notebook "notebooks/Plotting_code_dean.ipynb"
    fi
else
    echo "  Skipping figure generation in quick mode"
fi
echo ""

# Summary
echo "=========================================="
echo -e "${GREEN}Reproduction Complete!${NC}"
echo "=========================================="
echo ""
echo "Output files are in: $OUTPUT_DIR/"
echo ""
echo "Key outputs:"
echo "  - test_results.log           : Unit test results"
if [ "$QUICK_MODE" = true ]; then
    echo "  - validation.log             : Paper validation test results"
elif [ "$USE_SCRIPTS" = true ]; then
    echo "  - generate_*.log             : Data generation logs"
    echo "  - sketching.log              : Sketching algorithm output"
    echo "  - Saved_Figures/             : Generated PDF figures"
else
    echo "  - *_executed.ipynb           : Executed notebooks with outputs"
fi
echo "  - Data_deposit_script/       : Generated .npz data files"
echo ""
echo "To verify results:"
echo "  1. Check that all steps completed without errors"
echo "  2. Compare generated figures with those in the paper"
echo "  3. Verify numerical values match Table 1 parameters"
echo ""
