"""FlatValue PL - apartment price estimation with an MLOps retraining pipeline.

The code is split into three layers that depend on each other in one direction
only: ``data`` -> ``model`` -> ``app``. ``monitoring`` and ``pipeline`` sit on
top of ``data`` and ``model`` and orchestrate retraining.
"""

__version__ = "0.0.0"
