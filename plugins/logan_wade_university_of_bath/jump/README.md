# Jump Plugin

Author: Logan Wade, University of Bath

This movement plugin detects jumps and calculates movement-specific measures.
Its V3 entrypoint adapts the results to typed Analysis outputs.

## Files

- `jump_analysis.py`: jump event detection and movement-specific analysis.
- `main.py`: jump result calculation and result dictionary creation.

The V3 entrypoint is `recapture_biomechanics.jump.entrypoint:run` in the package
root. The files in this directory contain the movement analysis and result map
adapted by that entrypoint.
