#!/usr/bin/env bash

################################################################################
# Entity Resolution Inference Pipeline Script
#
# This script runs the inference pipeline for unsupervised Entity Resolution:
#
# Usage: ./predict_pipeline.sh [OPTIONS]
# Run ./predict_pipeline.sh --help for detailed usage information
################################################################################

set -e  # Exit on error
set -o pipefail  # Exit on pipe failure

# Set PYTHONPATH to project root to ensure imports work
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

################################################################################
# Default Configuration
################################################################################

# Pipeline arguments
K_NEIGHBORS=50
RESOLUTION=15
THRESH=0.85
FRAC=1.0
USE_LOUVAIN=false

# General Options
SILENT=false
HUMAN_READABLE=false
DISABLE_TQDM=false
SKIP_GENERATE=false
SKIP_DATASET=false
SKIP_TRAIN=false
VERBOSE=true

################################################################################
# Color Output
################################################################################

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

################################################################################
# Helper Functions
################################################################################

print_header() {
    echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
    echo -e "${CYAN}$1${NC}"
    echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
}

print_step() {
    echo -e "${GREEN}▶ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ ERROR: $1${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

show_help() {
    cat << EOF
Entity Resolution Inference Pipeline Script

This script runs the inference pipeline for Entity Resolution:

USAGE:
    ./predict_pipeline.sh [OPTIONS]

OPTIONS:
    --k-neighbors NUM       Number of nearest neighbors in k-NN (default: 50)
    --resolution NUM        Resolution parameter in community detection algorithm (default: 15)
    --thresh FLOAT          Cosine similarity threshold for similar pairs generation (default: 0.87)
    --frac FLOAT            Sample a fraction of synthetic names for faster inference (default: 0.25)
    --use-louvain           Use Louvain or Leiden method for community detection (default: Leiden)
    
    General Options:
    -s, --silent            Enable INFO logging (less verbose)
    -hr, --human-readable   Pretty-print report
    -dt, --disable-tqdm     Disable progress bars
    -q, --quiet             Quiet mode (suppress script output, not Python output)
    -h, --help              Show this help message

EXAMPLES:
    # Run full pipeline with defaults:
    ./predict_pipeline.sh

    # Run pipeline with less neighbors and use higher threshold:
    ./predict_pipeline.sh --k-neighbors 25 --thresh 0.95

    # Run in quiet mode:
    ./predict_pipeline.sh --quiet

PREREQUISITES:
    - Python environment with required packages installed
    
OUTPUT:
    - data/processed/names_canonical.xlsx               Output resolved (canonical) names
    - models/network_ent_resolution.graphml          GraphML format of the generated graph
    - reports/networks/graph_ent_resolution.html        Network visualization of the generated graph
    - reports/figures/                                  Performance plots

EOF
}

check_prerequisites() {
    print_step "Checking prerequisites..."

    # Check if Python is available
    if ! command -v python &> /dev/null; then
        print_error "Python is not installed or not in PATH"
        exit 1
    fi
    print_info "Python: $(python --version)"

    # Create necessary directories
    mkdir -p data/raw data/processed models reports/figures reports/networks
    print_info "Directory structure verified"

    print_success "Prerequisites check passed!"
}

################################################################################
# Main Pipeline Functions
################################################################################

run_predict_model() {
    print_header "Run Entity Resolution (ER) Predictor"

    # Check if training pairs exist
    if [ ! -f "data/raw/synth_names.csv" ]; then
        print_error "Synthetic names not found!"
        exit 1
    fi

    local cmd="python -m name_matching.models.predict_unsupervised"
    cmd="$cmd --k-neighbors $K_NEIGHBORS"
    cmd="$cmd --resolution $RESOLUTION"
    cmd="$cmd --thresh $THRESH"
    cmd="$cmd --frac $FRAC"
    [ "$USE_LOUVAIN" = true ] && cmd="$cmd --use-louvain"
    [ "$SILENT" = true ] && cmd="$cmd --silent"
    [ "$HUMAN_READABLE" = true ] && cmd="$cmd --human-readable"
    [ "$DISABLE_TQDM" = true ] && cmd="$cmd --disable-tqdm"

    print_info "Command: $cmd"

    if eval "$cmd"; then
        print_success "ER inference completed"
        if [ -f "models/network_ent_resolution.graphml" ]; then
            print_info "Network saved: models/network_ent_resolution.graphml"
        fi
        if [ -f "reports/networks/graph_ent_resolution.html" ]; then
            print_info "Visualization saved: reports/networks/graph_ent_resolution.html"
        fi
        if [ -f "data/processed/names_canonical.xlsx" ]; then
            print_info "Resolved names saved: data/processed/names_canonical.xlsx"
        fi
        if [ -d "reports/figures" ]; then
            local fig_count=$(find reports/figures -type f -name "*.png" 2>/dev/null | wc -l)
            print_info "Performance plots: reports/figures/ ($fig_count files)"
        fi
    else
        print_error "ER inference failed"
        exit 1
    fi
}

################################################################################
# Argument Parsing
################################################################################

while [[ $# -gt 0 ]]; do
    case $1 in
        # Help
        -h|--help)
            show_help
            exit 0
            ;;
        # Pipeline control
        --k-neighbors)
            K_NEIGHBORS="$2"
            shift 2
            ;;
        --resolution)
            RESOLUTION="$2"
            shift 2
            ;;
        --thresh)
            THRESH="$2"
            shift 2
            ;;
        --frac)
            FRAC="$2"
            shift 2
            ;;
        --use-louvain)
            USE_LOUVAIN=true
            shift
            ;;
        # General options
        -s|--silent)
            SILENT=true
            shift
            ;;
        -hr|--human-readable)
            HUMAN_READABLE=true
            shift
            ;;
        -dt|--disable-tqdm)
            DISABLE_TQDM=true
            shift
            ;;
        -q|--quiet)
            VERBOSE=false
            shift
            ;;
        *)
            print_error "Unknown option: $1"
            echo "Run './predict_pipeline.sh --help' for usage information"
            exit 1
            ;;
    esac
done

################################################################################
# Main Execution
################################################################################

main() {
    local start_time=$(date +%s)

    if [ "$VERBOSE" = true ]; then
        print_header "Entity Resolution (ER) Inference Pipeline"
        echo ""
        echo "Configuration:"
        echo "  k-NN Graph:  $K_NEIGHBORS neighbors, $THRESH similarity"
        echo "  Communities: resolution=$RESOLUTION, use_louvain=$USE_LOUVAIN"
        echo ""
    fi

    # Check prerequisites
    check_prerequisites
    echo ""
    run_predict_model
    echo ""

    # Summary
    local end_time=$(date +%s)
    local duration=$((end_time - start_time))
    local minutes=$((duration / 60))
    local seconds=$((duration % 60))

    if [ "$VERBOSE" = true ]; then
        print_header "Pipeline Completed Successfully"
        print_success "Total runtime: ${minutes}m ${seconds}s"
        echo ""
    fi
}

# Run main function
main