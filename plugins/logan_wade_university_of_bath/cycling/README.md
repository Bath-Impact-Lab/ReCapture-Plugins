# Cycling Plugin

Author: Logan Wade, University of Bath

This movement plugin detects ergometer cycling revolutions and calculates
movement-specific measures. Its V3 entrypoint adapts the results to typed
Analysis outputs.

## Files

- `ergo_cycling_analysis.py`: cycling event detection and movement-specific analysis.
- `main.py`: cycling result calculation and result dictionary creation.

The V3 entrypoint is `recapture_biomechanics.cycling.entrypoint:run` in the
package root. The files in this directory contain the movement analysis and
result map adapted by that entrypoint.
