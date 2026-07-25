"""Phase-A sweep package for the GraphSAGE model.

Mirrors the layout of the sibling ``gcn/`` and ``gat/`` packages so
the model-agnostic tuning harness can drive all three without
modification. The only model-specific axis added to the GCN search
space is ``aggr`` (neighbor aggregator); everything else is held
constant for a controlled GCN-vs-GAT-vs-SAGE comparison.
"""
