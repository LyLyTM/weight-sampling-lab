"""Toy simulation of weight-space sampling (arXiv:2612.27227)."""

from .core import (entropy, kl, majority_vote_accuracy, make_head,
                   match_sigma_for_entropy, match_temperature,
                   norm_layer_factor, pairwise_win_prob,
                   pairwise_win_prob_softmax, relative_scales,
                   sequence_choices, softmax, top1_dist_factor,
                   top1_dist_iid, top1_dist_scales, tv)

__all__ = [
    "entropy", "kl", "majority_vote_accuracy", "make_head",
    "match_sigma_for_entropy", "match_temperature", "norm_layer_factor",
    "pairwise_win_prob", "pairwise_win_prob_softmax", "relative_scales",
    "sequence_choices", "softmax", "top1_dist_factor", "top1_dist_iid",
    "top1_dist_scales", "tv",
]
