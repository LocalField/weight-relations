-- What are the most spectrally concentrated folded QK heads at Delta=0?
SELECT model_id, layer, query_head, kv_head, normalization,
       effective_rank, stable_rank, structural_rank_bound
FROM circuits WHERE kind='qk' AND normalization='folded'
ORDER BY effective_rank ASC LIMIT 20;

-- Quantitative QK/OV comparison at matching layer/head:
SELECT q.model_id, q.layer, q.query_head, q.normalization,
       q.spectral_norm AS qk_norm, o.spectral_norm AS ov_norm
FROM circuits q JOIN circuits o
 ON q.model_id=o.model_id AND q.layer=o.layer AND q.query_head=o.query_head
 AND q.normalization=o.normalization
WHERE q.kind='qk' AND o.kind='ov'
ORDER BY q.layer, q.query_head, q.normalization;

-- Folded vs unfolded spectra are distinct measurements of one checkpoint.
SELECT f.model_id, f.layer, f.kind, f.query_head,
       f.effective_rank AS folded_effective_rank,
       u.effective_rank AS unfolded_effective_rank
FROM circuits f JOIN circuits u
 ON f.model_id=u.model_id AND f.layer=u.layer AND f.kind=u.kind
 AND f.query_head=u.query_head
WHERE f.normalization='folded' AND u.normalization='unfolded'
ORDER BY f.layer, f.kind, f.query_head;

-- Per-frequency diagnostics; these statistics are not complete invariants.
SELECT model_id, layer, query_head, plane_index, frequency, component,
       spectral_norm, frobenius_norm, effective_rank
FROM rope_sectors WHERE normalization='folded'
ORDER BY model_id, layer, query_head, plane_index, component;

-- Which MLP neurons have the largest basis-dependent gate input norms?
SELECT model_id, layer, neuron, normalization,
       gate_in_norm, up_in_norm, down_out_norm
FROM neurons WHERE normalization='folded'
ORDER BY gate_in_norm DESC LIMIT 20;
