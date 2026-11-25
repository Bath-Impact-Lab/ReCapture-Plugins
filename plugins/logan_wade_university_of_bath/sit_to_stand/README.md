# Sit-To-Stand Plugin

Author: Logan Wade, University of Bath

This movement plugin detects sit-to-stand cycles and calculates
movement-specific measures. Its V3 entrypoint adapts the results to typed
Analysis outputs.

## Files

- `sit_to_stand_analysis.py`: sit-to-stand event detection and movement-specific analysis.
- `main.py`: sit-to-stand result calculation and result dictionary creation.

The V3 entrypoint is `recapture_biomechanics.sit_to_stand.entrypoint:run` in the
package root. The files in this directory contain the movement analysis and
result map adapted by that entrypoint.
