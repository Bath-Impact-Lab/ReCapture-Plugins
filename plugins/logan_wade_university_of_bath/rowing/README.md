# Rowing Plugin

Author: Logan Wade, University of Bath

This movement plugin detects ergometer rowing strokes and calculates
movement-specific measures. Its V3 entrypoint adapts the results to typed
Analysis outputs.

## Files

- `ergo_rowing_analysis.py`: rowing event detection and movement-specific analysis.
- `main.py`: rowing result calculation and result dictionary creation.

The V3 entrypoint is `recapture_biomechanics.rowing.entrypoint:run` in the
package root. The files in this directory contain the movement analysis and
result map adapted by that entrypoint.
