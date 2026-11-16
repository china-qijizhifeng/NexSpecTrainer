import hashlib,json,os,sys
from pathlib import Path
source=Path(sys.argv[1]);control=Path(sys.argv[2])
model=Path('/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017')
index=model/'model.safetensors.index.json'
raw=index.read_bytes();weights=json.loads(raw)['weight_map']
confidence={name:shard for name,shard in weights.items() if 'confidence_head.' in name}
receipt=dict(model=str(model),model_index_sha256=hashlib.sha256(raw).hexdigest(),confidence_weights=confidence,confidence_weight_count=len(confidence),read_scope='index keys and referenced shard paths only; no model weights loaded')
(control/'confidence-index-preflight.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('CONFIDENCE_INDEX_PREFLIGHT',json.dumps(receipt),flush=True)
if not confidence:raise RuntimeError('official checkpoint index contains no confidence_head weights; GPU submission withheld')
for shard in set(confidence.values()):
 if not (model/shard).is_file():raise FileNotFoundError('confidence shard is unavailable: '+shard)
preflight=control/'baseline-preflight';preflight.mkdir()
sys.path[:0]=[str(source/'acceptance/hybrid-spark-v41-20261112'),str(source)]
from full_model_acceptance import prepare_prompts
from baseline_reuse import reuse_baseline
prepare_prompts(model,preflight)
outputs,results,calibrator=reuse_baseline(Path('/mnt/work/shom/training_runs/hybrid-v41-full-d834b94-r4/full-model'),Path('/mnt/work/shom/hybrid-spark-native-v41-20261112-full-r4/source'),preflight,source,source/'patches/sglang/v41-hybrid-spark-38d9e4a3fe',model)
receipt=dict(passed=True,variants=sorted(outputs),request_counts={key:len(rows) for key,rows in outputs.items()},calibrator=str(calibrator),calibrator_sha256=hashlib.sha256(calibrator.read_bytes()).hexdigest(),baseline_reuse_sha256=hashlib.sha256((preflight/'baseline-reuse.json').read_bytes()).hexdigest())
(control/'baseline-preflight-summary.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('BASELINE_REUSE_CPU_PREFLIGHT',json.dumps(receipt),flush=True)
