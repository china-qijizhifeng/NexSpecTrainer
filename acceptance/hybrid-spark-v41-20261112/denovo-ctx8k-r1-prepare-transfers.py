"""Freeze hashed, admission-sized CPU-only input transport payloads."""
import base64
import copy
import hashlib
import json
from pathlib import Path
import tarfile


base = Path(__file__).resolve().parent
data = base / "denovo8k-inputs-r2"
expected = {
    "measured-prompts.jsonl": dict(bytes=24061017, sha256="7025eadee5d29e9de4739d87d334038e63467e5e28c8859d1e52beefe823a161"),
    "inputs.json": dict(bytes=1022819, sha256="9fcf2ef16163eba1b9c0c9aa1e644cfdfa5b996757861fb437e4aea6851bf8c8"),
}
for name, receipt in expected.items():
    content = (data / name).read_bytes()
    assert len(content) == receipt["bytes"] and hashlib.sha256(content).hexdigest() == receipt["sha256"]
archive_path = base / "denovo-ctx8k-r1-inputs-r2.tar.gz"
assert not archive_path.exists(), "existing frozen archive requires inspection before regeneration"
with tarfile.open(archive_path, "w:gz", compresslevel=6) as bundle:
    for name in expected:
        bundle.add(data / name, arcname=name, recursive=False)
archive = archive_path.read_bytes()
template = json.loads((base / "denovo64k-r1-small-data-transfer-00-payload.json").read_text())
script = """import base64,hashlib,json,sys
from pathlib import Path
target=Path(sys.argv[1]);expected=sys.argv[2];raw=base64.b64decode(''.join(sys.argv[3:]),validate=True)
assert hashlib.sha256(raw).hexdigest()==expected
target.parent.mkdir(parents=True,exist_ok=True)
if target.exists():
 assert target.read_bytes()==raw,'existing transfer differs'
else:
 with target.open('xb') as output:output.write(raw)
print('TRANSFER_PART_RECEIPT',json.dumps(dict(path=str(target),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())),flush=True)
"""
parts = []
for index, offset in enumerate(range(0, len(archive), 131072)):
    raw = archive[offset:offset + 131072]
    name = "denovo-ctx8k-r1-inputs-r2.part" + str(index).zfill(3)
    path = "/mnt/work/shom/hybrid-spark-denovo-ctx8k-inputs-r2-20261113/" + name
    digest = hashlib.sha256(raw).hexdigest()
    (base / name).write_bytes(raw)
    payload = copy.deepcopy(template)
    payload["Name"] = "hybrid-v41-denovo-ctx8k-transfer-" + str(index).zfill(3)
    encoded = base64.b64encode(raw).decode()
    spec = payload["TaskSpecs"]["t0"]
    spec["Command"] = ["python3", "-c", script, path, digest,
                       *[encoded[i:i + 60000] for i in range(0, len(encoded), 60000)]]
    assert [spec[key] for key in ("GPU", "CPU", "Memory", "Replicas")] == ["0", "1", "2Gi", 1]
    payload_path = base / ("denovo-ctx8k-r1-data-transfer-" + str(index).zfill(3) + "-payload.json")
    text = json.dumps(payload, indent=2) + "\n"
    assert len(text.encode()) < 190000 and max(len(arg.encode()) for arg in spec["Command"]) <= 60000
    payload_path.write_text(text)
    parts.append(dict(part=index, local_file=name, path=path, bytes=len(raw), sha256=digest,
                      payload_file=payload_path.name, payload_bytes=len(text.encode()), job_name=payload["Name"]))
assert hashlib.sha256(b"".join((base / p["local_file"]).read_bytes() for p in parts)).hexdigest() == hashlib.sha256(archive).hexdigest()
plan = dict(input_version="denovo8k-inputs-r2", frozen_files=expected, archive_file=archive_path.name,
            archive_bytes=len(archive), archive_sha256=hashlib.sha256(archive).hexdigest(), parts=parts,
            admission_bound=dict(raw_part_bytes=131072, maximum_payload_bytes=190000, maximum_argv_bytes=60000))
(base / "denovo-ctx8k-r1-input-transfer-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
print(json.dumps({key: value for key, value in plan.items() if key != "parts"}, indent=2))
print("CPU_ONLY_TRANSFER_PARTS", len(parts))
