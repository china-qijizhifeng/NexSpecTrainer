"""Recover one split log line, requiring the original archive and file hashes."""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile


HERE = Path(__file__).resolve().parent
log = HERE / "control-combined.log"
lines = log.read_text().splitlines()
metadata = [json.loads(line.split("DENOVO_CTX8K_RECEIPTS_METADATA ", 1)[1])
            for line in lines if "DENOVO_CTX8K_RECEIPTS_METADATA " in line]
assert len(metadata) == 1
metadata = metadata[0]
assert metadata["bytes"] <= 2 * 1024 ** 3 and metadata["archive_bytes"] <= 1024 ** 3
chunks, counts = {}, set()
for line in lines:
    match = re.search(r"DENOVO_CTX8K_RECEIPT_CHUNK (\d+) (\d+) ([A-Za-z0-9+/=]+)", line)
    if match:
        index, count = int(match[1]), int(match[2])
        assert index not in chunks
        chunks[index] = match[3]
        counts.add(count)
assert len(counts) == 1
count = counts.pop()
assert set(chunks) == set(range(count))
short = [index for index in range(count - 1) if len(chunks[index]) != 3000]
orphans = [line for line in lines if re.fullmatch(r"[A-Za-z0-9+/=]{1000,}", line)]
assert len(short) == len(orphans) == 1
index, orphan = short[0], orphans[0]
assert len(chunks[index]) + len(orphan) == 3000
raw = None
orientation = None
for order, candidate in (("prefix_then_orphan", chunks[index] + orphan),
                         ("orphan_then_prefix", orphan + chunks[index])):
    joined = "".join(candidate if key == index else chunks[key] for key in range(count))
    assert len(joined) == (metadata["archive_bytes"] + 2) // 3 * 4
    decoded = base64.b64decode(joined, validate=True)
    if len(decoded) == metadata["archive_bytes"] and hashlib.sha256(decoded).hexdigest() == metadata["sha256"]:
        assert raw is None
        raw, orientation = decoded, order
assert raw is not None, "split-line recovery must reproduce the exact original archive"
output = HERE / "artifacts"
assert not output.exists()
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
    members = archive.getmembers()
    assert len(members) == metadata["files"]
    assert sum(member.size for member in members) == metadata["bytes"]
    assert len({member.name for member in members}) == len(members)
    for member in members:
        path = output / member.name
        assert member.isfile() and path.resolve().is_relative_to(output.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.extractfile(member).read())
inventory = json.loads((output / "control/artifact-index.json").read_text())["files"]
assert set(inventory) | {"control/artifact-index.json"} == {member.name for member in members}
for name, expected in inventory.items():
    content = (output / name).read_bytes()
    assert len(content) == expected["bytes"]
    assert hashlib.sha256(content).hexdigest() == expected["sha256"], name
(HERE / "receipts.tar.gz").write_bytes(raw)
(HERE / "transfer-receipt.json").write_text(json.dumps(metadata, indent=2) + "\n")
receipt = dict(reason="one 3000-character stdout line was split and its suffix reordered by log transport",
    chunk_index=index, original_fragment_chars=len(chunks[index]), orphan_chars=len(orphan),
    recovered_order=orientation, original_log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
    archive_sha256=metadata["sha256"], exact_archive_hash_verified=True,
    per_file_sha256_verified=len(inventory), original_logs_unchanged=True)
(HERE / "transport-recovery/recovery-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
