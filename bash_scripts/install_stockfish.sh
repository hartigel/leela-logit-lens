#!/bin/bash
# Builds Stockfish 17.1: game adjudication in the tournament, and the move
# evaluations of Appendices M and P and the case-study tables. The notebooks
# call `stockfish` from your PATH.

set -e

echo "Installing Stockfish 17.1..."

# Clone Stockfish 17.1
git clone --branch sf_17.1 --depth 1 https://github.com/official-stockfish/Stockfish.git

# Build with default settings
cd Stockfish/src
make -j build

echo "Stockfish installed at: $(pwd)/stockfish"
