"""Host lookahead metadata carried by the scheduler's existing request header."""

from dataclasses import dataclass
import pickle

import torch


# cycle, request-pool slot, pool generation, retraction count, n-gram length.
# Unknown lengths are deliberately too large to authorize the six-row graph.
UNKNOWN_HINT = (0, 0, 0, 0, 16)
# Exact-prefix key, relay generation, then the fifteen FP32 confidence words.
# Integer transport preserves the source bits and the CPU planner stays native.
# A separate validity word keeps the entire header nonnegative for the native
# shared-memory transport (40 value bits per field).
UNKNOWN_CONFIDENCE = (0,) * 21


def confidence_snapshot(relay, key, *, lag):
    """Read only a completed pinned CPU row; never wait for a GPU copy."""
    if relay is None or not relay.initialized or relay.ring_pos < lag:
        return UNKNOWN_CONFIDENCE
    index = (relay.ring_pos - lag) % len(relay.copy_done)
    if not relay.copy_done[index].query():
        return UNKNOWN_CONFIDENCE
    slot = key[1]
    confidence = relay.conf_ring[index, slot]
    return (1, *key, int(relay.gen_ring[index, slot]),
            *(word & 0xFFFFFFFF for word in confidence.view(torch.int32).tolist()))


@dataclass
class LookaheadPlan:
    owner: object
    prefix: object
    key: tuple[int, int, int, int]
    ready: object = None
    length: torch.Tensor | None = None


def broadcast_requests_and_hint(requests, hint, *, group, exchange=None):
    """Replace the request-size header, without adding a TP collective.

    Only the source polls GPU readiness. Peers use its published decision even
    when their own D2H events have a different completion time. The optional
    native shared-memory exchange carries the very same header.
    """
    source = group.rank == group.ranks[0]
    if len(group.ranks) == 1:
        return requests, hint
    payload = pickle.dumps(requests) if source and requests else b""
    header = (len(payload), *hint) if source else (0,) * (1 + len(hint))
    if exchange is not None:
        header = exchange.allgather(header)[0]
    else:
        values = torch.tensor(header, dtype=torch.int64)
        torch.distributed.broadcast(values, src=group.ranks[0], group=group.cpu_group)
        header = values.tolist()
    size, *hint = header
    if size:
        data = (torch.frombuffer(bytearray(payload), dtype=torch.uint8) if source
                else torch.empty(size, dtype=torch.uint8))
        torch.distributed.broadcast(data, src=group.ranks[0], group=group.cpu_group)
        if not source:
            requests = pickle.loads(data.numpy().tobytes())
    return requests if source or size else [], tuple(hint)
