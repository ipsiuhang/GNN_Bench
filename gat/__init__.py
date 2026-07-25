"""Phase-A sweep package for the GAT model.

Mirrors the layout of the sibling ``gcn/`` package so the
model-agnostic tuning harness can drive both without modification.
The only model-specific axis added to the GCN search space is
``heads``; everything else is held constant for a controlled
GAT-vs-GCN comparison.
"""
