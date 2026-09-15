#!/bin/bash
# Compile the HGLE results presentation
echo "=== FIRST BUILD ==="
pdflatex -interaction=nonstopmode main.tex >/dev/null
echo "=== SECOND BUILD ==="
pdflatex -interaction=nonstopmode main.tex >/dev/null
