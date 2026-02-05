#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  5 11:10:34 2026

@author: rabbiyayounas
"""

# -----------------------------
# STEP 1: Generate SBM Graph + Advertisementness
# -----------------------------

import numpy as np
import networkx as nx


def generate_sbm_graph(
    n_block1=20,      # Number of nodes (PhD students) in Building 1 (Skaidrite Darius)
    n_block2=25,      # Number of nodes (PhD students) in Building 2 (Hanna Neumann)
    p_in=0.2,         # Probability that two students in the SAME building know each other
    p_out=0.05,       # Probability that two students in DIFFERENT buildings know each other
    seed=42,          # Base random seed for reproducibility
    max_tries=2000,   # Maximum attempts to avoid isolated nodes (degree 0)
):
    """
    Generate an SBM (Stochastic Block Model) graph with 2 communities:
      - Community 0: size n_block1
      - Community 1: size n_block2

    Edge probabilities:
      - within community: p_in
      - across communities: p_out

    Assignment requirement:
      - each student must be connected to at least one other student (no isolated nodes)
    So we regenerate until every node has degree >= 1.
    """
    rng = np.random.default_rng(seed)

    sizes = [n_block1, n_block2]
    probs = [
        [p_in,  p_out],
        [p_out, p_in ],
    ]

    for _ in range(max_tries):
        attempt_seed = int(rng.integers(0, 1_000_000_000))
        G = nx.stochastic_block_model(sizes, probs, seed=attempt_seed)

        degrees = dict(G.degree())
        if min(degrees.values()) >= 1:
            for node in G.nodes():
                building = "Skaidrite Darius" if node < n_block1 else "Hanna Neumann"
                community = 0 if node < n_block1 else 1
                G.nodes[node]["building"] = building
                G.nodes[node]["community"] = community
            return G

    raise RuntimeError(f"Failed to generate a graph with no isolated nodes in {max_tries} tries.")


def assign_advertisementness_long_tail(
    G,                 # Graph to annotate with advertisementness
    seed=42,            # Seed for reproducibility
    pareto_alpha=2.2    # Lower => heavier tail (more extreme influencers)
):
    """
    Assign each node an 'advertisementness' value in [0,1] using a long-tail distribution.
    We sample from a Pareto (heavy-tailed) distribution, clip extreme outliers, then
    normalize to [0,1] (as required by the assignment).
    """
    rng = np.random.default_rng(seed)
    n = G.number_of_nodes()

    # Long-tail samples (many small, few large)
    raw = rng.pareto(a=pareto_alpha, size=n)

    # Robust clipping to avoid one extreme outlier dominating everything
    lo = np.percentile(raw, 1)
    hi = np.percentile(raw, 99)
    clipped = np.clip(raw, lo, hi)

    # Min-max normalize to [0,1]
    scaled = (clipped - clipped.min()) / (clipped.max() - clipped.min() + 1e-12)

    # Store on nodes
    for node, val in zip(G.nodes(), scaled):
        G.nodes[node]["advertisementness"] = float(val)

    return G


if __name__ == "__main__":
    # 1) Generate SBM graph
    G = generate_sbm_graph()

    # 2) Assign long-tail advertisementness
    G = assign_advertisementness_long_tail(G)

    # ----- Sanity checks -----
    n1 = sum(1 for _, d in G.nodes(data=True) if d["community"] == 0)
    n2 = sum(1 for _, d in G.nodes(data=True) if d["community"] == 1)
    min_deg = min(dict(G.degree()).values())
    ad_vals = [d["advertisementness"] for _, d in G.nodes(data=True)]

    print("Nodes:", G.number_of_nodes(), "| Edges:", G.number_of_edges())
    print("Community sizes:", n1, n2)
    print("Min degree (should be >=1):", min_deg)
    print("Advertisementness range:", (min(ad_vals), max(ad_vals)))
