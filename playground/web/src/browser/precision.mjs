// Weight storage precision is part of artifact identity, not a sampling setting.
export const precisions=Object.freeze(['fp32','fp16','int8','int4']);
export function precisionOf(record){const p=record?.precision===undefined?'fp32':record.precision;if(!precisions.includes(p))throw Error('Unsupported weight precision');return p;}
export function variantKey(id,p='fp32'){if(!precisions.includes(p))throw Error('Unsupported weight precision');return p==='fp32'?id:`${id}@${p}`;}
export function recordKey(record){return variantKey(record.model_id,precisionOf(record));}
export function availableVariant(s,id,p='fp32'){const k=variantKey(id,p);return !!s.assets[k]||s.catalog.some(m=>recordKey(m)===k);}

export function validatePrecisionManifest(manifest){const p=precisionOf(manifest);if(p!=='fp32'){const q=manifest.quantization;if(manifest.compute_precision!=='fp32'||manifest.kv_cache_precision!=='fp32'||q?.method!==(p==='fp16'?'fp16_cast':'symmetric_weight_only')||q.block_size!==(p==='fp16'?null:64)||!Array.isArray(q.converted_matrices)||!q.converted_matrices.length||!Array.isArray(manifest.source_fp32_files)||manifest.source_fp32_files.length!==2)throw Error('Reduced precision manifest lacks weight storage provenance');}return p;}
