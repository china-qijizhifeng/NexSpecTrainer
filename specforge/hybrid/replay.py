"""Vectorized CPU replay of the exact request-local GPU n-gram rules."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NgramMatch:
    tokens: np.ndarray
    match_len: int = 0
    agreement: int = 1
    copy_len: int = 0


def scan_visible(visible, *, min_match=5, max_match=15, max_draft=15):
    """Longest then most recent match, with the same runner-up and copy cap.

    ``visible`` is a view of prompt + committed output + anchor, never the
    future output. Candidate filtering avoids a Python loop over the context.
    ``ngram.scan_reference`` remains the independent differential oracle.
    """
    size = len(visible)
    empty = NgramMatch(np.empty(0, dtype=np.int64))
    if size <= min_match:
        return empty
    ends = np.flatnonzero(visible[:-1] == visible[-1])
    if not ends.size:
        return empty
    lengths = np.ones(ends.size, dtype=np.int32)
    live = np.arange(ends.size)
    for offset in range(1, min(max_match, size)):
        live = live[ends[live] >= offset]
        live = live[visible[ends[live] - offset] == visible[-1 - offset]]
        if not live.size:
            break
        lengths[live] += 1
    matches = np.flatnonzero(lengths >= min_match)
    if not matches.size:
        return empty
    order = matches[np.lexsort((ends[matches], lengths[matches]))]
    best = int(order[-1])
    end, match = int(ends[best]), int(lengths[best])
    tokens = visible[end + 1:min(size, end + 1 + max_draft)]
    agreement = int(order.size == 1 or visible[ends[order[-2]] + 1] == tokens[0])
    copy = match
    if match == max_match:
        limit = min(256, end + 1)
        if limit > copy:
            previous = visible[end - limit + 1:end - copy + 1][::-1]
            suffix = visible[size - limit:size - copy][::-1]
            mismatch = np.flatnonzero(previous != suffix)
            copy = copy + int(mismatch[0]) if mismatch.size else limit
    return NgramMatch(tokens, match, agreement, copy)


def replay_chains(traces, *, stride=1):
    """Yield observed candidate features and labels through the first mismatch."""
    if type(stride) is not int or stride < 1:
        raise ValueError("calibration stride must be a positive integer")
    for sample, trace in enumerate(traces):
        prompt, output = trace["input_ids"], trace["output_ids"]
        if not prompt or not output or any(type(v) is not int or v < 0 for v in prompt + output):
            raise ValueError("calibration traces require nonempty integer input_ids/output_ids")
        tokens = np.asarray(prompt + output, dtype=np.int64)
        for emitted in range(1, len(output), stride):
            result = scan_visible(tokens[:len(prompt) + emitted])
            count = min(len(result.tokens), len(output) - emitted)
            if not count:
                continue
            features = np.zeros((count, 22), dtype=np.float64)
            positions = np.arange(count)
            later = (positions > 0).astype(np.int64)
            features[positions, positions] = 1
            features[positions, 15 + later] = result.match_len - 5
            features[:, 17] = result.agreement
            full = result.match_len == 15
            features[positions, 18 + later] = full
            features[positions, 20 + later] = full * np.log(max(15, result.copy_len) / 15)
            truth = tokens[len(prompt) + emitted:len(prompt) + emitted + count]
            mismatch = np.flatnonzero(result.tokens[:count] != truth)
            accepted = int(mismatch[0]) if mismatch.size else count
            labels = np.ones(min(accepted + 1, count), dtype=np.float64)
            if accepted < count:
                labels[-1] = 0
            yield sample, emitted, result.match_len, features, labels
