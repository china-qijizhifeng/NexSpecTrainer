"""Build smaller infrastructure-only transport payloads after admission audit."""
import base64
import copy
import hashlib
import json
from pathlib import Path


base = Path(__file__).resolve().parent
prior = json.loads((base / "denovo64k-r1-input-transfer-plan.json").read_text())
archive = (base / prior["archive_file"]).read_bytes()
assert len(archive) == prior["archive_bytes"] and hashlib.sha256(archive).hexdigest() == prior["archive_sha256"]
template = json.loads((base / "denovo64k-r1-data-transfer-02-payload.json").read_text())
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
payloads = []
for index in range(8):
    raw = archive[index * 131072:(index + 1) * 131072]
    assert len(raw) == 131072
    name = "denovo64k-r1-inputs-r2.chunk" + str(index).zfill(2)
    path = "/mnt/work/shom/hybrid-spark-denovo64k-inputs-r2-20261113/" + name
    digest = hashlib.sha256(raw).hexdigest()
    (base / name).write_bytes(raw)
    parts.append(dict(local_file=name, path=path, bytes=len(raw), sha256=digest))
    payload = copy.deepcopy(template)
    payload["Name"] = "hybrid-v41-denovo-r2-small-transfer-" + str(index).zfill(2)
    encoded = base64.b64encode(raw).decode()
    spec = payload["TaskSpecs"]["t0"]
    spec["Command"] = ["python3", "-c", script, path, digest,
                       *[encoded[offset:offset + 60000] for offset in range(0, len(encoded), 60000)]]
    assert spec["GPU"] == "0" and spec["CPU"] == "1" and spec["Memory"] == "2Gi" and spec["Replicas"] == 1
    assert max(len(arg.encode()) for arg in spec["Command"]) <= 60000
    payload_path = base / ("denovo64k-r1-small-data-transfer-" + str(index).zfill(2) + "-payload.json")
    text = json.dumps(payload, indent=2) + "\n"
    assert len(text.encode()) < 190000
    payload_path.write_text(text)
    payloads.append(dict(part=index, name=payload["Name"], payload=str(payload_path), payload_bytes=len(text.encode()),
                         largest_argv_bytes=max(len(arg.encode()) for arg in spec["Command"]), path=path, bytes=len(raw), sha256=digest))
parts.append(prior["parts"][2])
assert hashlib.sha256(b"".join((base / p["local_file"]).read_bytes() for p in parts)).hexdigest() == prior["archive_sha256"]
plan = dict(prior, parts=parts, prior_oversized_jobs=["j-1794499845-350762", "j-1794499847-829211"],
            admission_failure="Replica metadata.annotations exceeds 262144 bytes", replacement_payloads=payloads)
(base / "denovo64k-r1-small-input-transfer-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
print(json.dumps(dict(archive_sha256=plan["archive_sha256"], parts=payloads), indent=2))
