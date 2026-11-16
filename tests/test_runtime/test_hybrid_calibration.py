"""Exact replay and source isolation for n-gram calibration."""

import random

import numpy as np
import pytest
import torch

from specforge.hybrid.calibration import fit_calibrator, reliability, source_groups
from specforge.hybrid.ngram import scan_reference
from specforge.hybrid.replay import replay_chains, scan_visible


def test_vectorized_scan_matches_independent_reference():
    rng = random.Random(42)
    for case in range(400):
        size, vocab = rng.randrange(1, 420), rng.choice((2, 3, 9, 40))
        visible = [rng.randrange(vocab) for _ in range(size)]
        if size > 40 and case % 2:
            span = rng.randrange(16, size // 2)
            visible[-span:] = visible[:span]
        minimum, maximum, horizon = rng.choice(((5, 15, 15), (1, 8, 7), (3, 20, 31)))
        actual = scan_visible(np.asarray(visible), min_match=minimum, max_match=maximum, max_draft=horizon)
        expected = scan_reference(torch.tensor([visible]), torch.tensor([size]), torch.tensor([0]),
                                  minimum, maximum, horizon)
        assert actual.tokens.tolist() == expected.tokens[0, :int(expected.lengths[0])].tolist()
        assert (actual.match_len, actual.agreement, actual.copy_len) == (
            int(expected.match_len[0]), int(expected.agreement[0]), int(expected.copy_len[0]))


def test_replay_labels_stop_at_first_rejection_and_do_not_read_future():
    prompt = list(range(1, 40)) * 3
    traces = [{"input_ids": prompt, "output_ids": [1, 2, 3, 4, 5, 99, 7, 8]}]
    chain = next(replay_chains(traces))
    assert chain[1] == 1
    assert chain[4].tolist() == [1, 1, 1, 1, 0]
    assert len(chain[3]) == 7  # candidate horizon is censored by the observed output
    assert chain[2] == 15


def test_fit_keeps_context_prefixes_of_one_task_in_one_split():
    traces = [{"sample_id": f"{group}-{prefix}", "provenance": {"instance_id": group},
               "input_ids": list(range(1, 40)) * prefix,
               "output_ids": list(range(1, 40)) + [99]}
              for group in ("a", "b", "c", "d") for prefix in (2, 3)]
    fit = fit_calibrator(traces, stride=4, max_iter=5)["fit"]
    valid = set(fit["validation_trace_indices"])
    for first in range(0, len(traces), 2):
        assert (first in valid) == (first + 1 in valid)
    assert fit["source_groups"] == 4
    assert fit["group_fields_used"] == ["provenance.instance_id"]
    assert fit["training"]["reliability"] and fit["validation"]["reliability"]
    with pytest.raises(ValueError, match="missing calibration group"):
        source_groups(traces, "unavailable")
    with pytest.raises(ValueError, match="independent source groups"):
        fit_calibrator(traces[:2])


def test_reliability_uses_the_observed_horizon_and_s5_population():
    features = np.eye(3, 22)
    table = reliability([(15, features, np.array([1, 1, 0]))], np.zeros(22))["15"]
    assert table["predicted_expected_accept"] == 0.875
    assert table["observed_mean_accept"] == 2
    assert table["chains_with_rejection"] == 1
    assert table["s5_chains"] == 0 and table["observed_s5"] is None
