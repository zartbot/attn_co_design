(function () {
  'use strict';

  // Universal loader for both Node.js and macOS JavaScriptCore (jsc)
  var PRESETS, Engine, Latex, katexLib, readTextFile;
  if (typeof require === 'function' && typeof module !== 'undefined') {
    var fs = require('fs');
    var pathMod = require('path');
    katexLib = require('../vendor/katex/katex.min.js');
    globalThis.katex = katexLib;
    Latex = require('../js/latex.js');
    PRESETS = require('../js/presets.js');
    Engine = require('../js/engine.js');
    readTextFile = function (relPath) {
      return fs.readFileSync(pathMod.join(__dirname, '..', relPath), 'utf8');
    };
  } else if (typeof load === 'function') {
    var base = (typeof __DIR__ !== 'undefined') ? __DIR__ : '';
    load(base + 'vendor/katex/katex.min.js');
    load(base + 'js/latex.js');
    load(base + 'js/presets.js');
    load(base + 'js/engine.js');
    katexLib = globalThis.katex;
    Latex = globalThis.AttnCodesign.Latex;
    PRESETS = globalThis.AttnCodesign.PRESETS;
    Engine = globalThis.AttnCodesign.Engine;
    readTextFile = function (relPath) {
      return readFile(base + relPath);
    };
  } else {
    throw new Error('Unsupported JS runtime');
  }

  var log = (typeof console !== 'undefined' && console.log) ? console.log.bind(console) : print;
  var passed = 0;
  var failed = 0;
  var failures = [];

  function assert(cond, msg) {
    if (cond) {
      passed++;
    } else {
      failed++;
      failures.push('FAIL: ' + msg);
      log('  [FAIL] ' + msg);
    }
  }

  function assertClose(actual, expected, relTol, label) {
    var tol = Math.max(Math.abs(expected) * relTol, 1e-4);
    var ok = typeof actual === 'number' && isFinite(actual) && Math.abs(actual - expected) <= tol;
    if (ok) {
      passed++;
    } else {
      failed++;
      var m = label + ' | got=' + actual + ', expected=' + expected + ' (tol=' + tol.toFixed(5) + ')';
      failures.push('FAIL: ' + m);
      log('  [FAIL] ' + m);
    }
  }

  function hw(id) { return PRESETS.getHardwareById(id); }
  function arch(id, overrides) {
    var cfg = PRESETS.getArchById(id).config;
    return Object.assign({}, cfg, overrides || {});
  }

  log('=== AttnCodesign Core Physics Engine Verification Suite ===');

  // -------------------------------------------------------------------------
  // 1. Presets completeness & sanity
  // -------------------------------------------------------------------------
  var nonCustomHw = PRESETS.HARDWARE_PRESETS.filter(function (p) { return !p.is_custom; });
  assert(PRESETS.HARDWARE_PRESETS.length === 24, 'Exactly 24 HARDWARE_PRESETS entries (23 GPUs/NPUs + 1 custom template)');
  assert(nonCustomHw.length === 23, 'Exactly 23 non-custom GPUs/NPUs present');
  assert(PRESETS.ARCH_PRESETS.length === 11, 'Exactly 11 ARCH_PRESETS present');
  assert(hw('nonexistent_gpu_id').id === 'h800_sxm', 'getHardwareById unknown ID falls back to h800_sxm');
  assert(PRESETS.getArchById('nonexistent_arch_id').id === 'msa2', 'getArchById unknown ID falls back to msa2 by ID');
  var expectedArchOrder = ['mha_64', 'gqa_8', 'swa_hybrid', 'mla_v3', 'dsa_v32', 'msa_v1', 'msa2', 'v4_csa', 'v4_hca', 'csa2', 'custom'];
  assert(PRESETS.ARCH_PRESETS.map(function (p) { return p.id; }).join(',') === expectedArchOrder.join(','), 'All 11 ARCH_PRESETS match canonical family order');

  var H800 = hw('h800_sxm');
  var B200 = hw('b200_sxm');
  var A950 = hw('ascend_950dt');
  var H20 = hw('h20_sxm');
  var L40S = hw('l40s_pcie');
  var R4090 = hw('rtx_4090');
  var A910 = hw('ascend_910b2');
  var A10 = hw('a10_pcie');
  var L4 = hw('l4_pcie');

  // -------------------------------------------------------------------------
  // 2. 1M & 128K Memory Calibration (attn.md Sec 4.2 & v1v2.md Sec 6.5)
  // -------------------------------------------------------------------------
  var rMha = Engine.computeAll(arch('mha_64'), H800);
  assertClose(rMha.memory_storage.kv_gib_bin, 1920.0, 1e-4, 'MHA-64 60L BF16 1M KV (GiB)');
  assertClose(rMha.fwd_decode.ai_asym, 1.0, 1e-4, 'MHA-64 BF16 Decode AI_asym');

  var rGqa = Engine.computeAll(arch('gqa_8'), H800);
  assertClose(rGqa.memory_storage.kv_gib_bin, 136.0, 1e-4, 'GQA-8 68L FP8 1M KV (GiB)');
  assertClose(rGqa.memory_storage.bytes_per_tok_model, 139264, 1e-4, 'GQA-8 68L FP8 B/tok');
  assertClose(rGqa.fwd_decode.ai_asym, 16.0, 1e-4, 'GQA-8 FP8 Decode AI_asym');
  assertClose(Engine.computeAll(arch('gqa_8', { N: 131072 }), H800).memory_storage.kv_gib_bin, 17.0, 1e-4, 'GQA-8 128K KV (GiB)');

  var rMlaFp8 = Engine.computeAll(arch('mla_v3'), H800);
  var rMlaBf16 = Engine.computeAll(arch('mla_v3', { fwd_prec: 'BF16', kv_prec: 'BF16' }), H800);
  assertClose(rMlaFp8.memory_storage.kv_gib_bin, 34.3125, 1e-4, 'MLA V3 61L FP8 1M KV (GiB)');
  assertClose(rMlaBf16.memory_storage.kv_gib_bin, 68.625, 1e-4, 'MLA V3 61L BF16 1M KV (GiB)');

  var rV1 = Engine.computeAll(arch('msa_v1'), H800);
  assertClose(rV1.memory_storage.kv_gib_bin, 92.25, 1e-4, 'MSA v1 41L BF16 1M KV (GiB)');
  assertClose(Engine.computeAll(arch('msa_v1', { N: 131072 }), H800).memory_storage.kv_gib_bin, 11.53125, 1e-4, 'MSA v1 128K KV (GiB)');

  // MSA2 defaults to MFlashKV SSD Offload ON (2.211 GiB HBM resident, 18.195 GiB logical, 16.500 GiB SSD)
  var rMsa2 = Engine.computeAll(arch('msa2'), H800);
  var rMsa2Hbm = Engine.computeAll(arch('msa2', { ssd_offload: false }), H800);
  assert(rMsa2.cfg.ssd_offload === true, 'MSA2 preset enables MFlashKV ssd_offload by default');
  assertClose(rMsa2.memory_storage.kv_gib_bin, 2.2109375, 1e-3, 'MSA2 default MFlashKV 1M HBM resident (2.211 GiB)');
  assertClose(rMsa2.memory_storage.kv_gib_full_single, 18.1953125, 1e-4, 'MSA2 default 1M full logical KV (18.195 GiB)');
  assertClose(rMsa2.memory_storage.kv_gib_ssd_single, 16.5, 1e-4, 'MSA2 default 1M SSD offloaded cold KV (16.500 GiB)');
  assertClose(rMsa2.memory_storage.bytes_per_tok_model_full, 18632, 1e-4, 'MSA2 default full logical B/tok (18632)');
  assert(rMsa2.memory_storage.L_resident === 2 && rMsa2.memory_storage.L_offloaded === 66 && rMsa2.memory_storage.q_hot_tokens === 32768, 'MSA2 MFlashKV L_resident=2, L_offloaded=66, Q_hot=32768');
  assertClose(rMsa2.memory_storage.resident_breakdown_gib.l0_l1_main, 0.5, 1e-4, 'MSA2 MFlashKV L0-L1 resident (0.500 GiB)');
  assertClose(rMsa2.memory_storage.resident_breakdown_gib.indexer, 1.1953125, 1e-4, 'MSA2 MFlashKV 68L 4x FP4s indexer resident (1.195 GiB)');
  assertClose(rMsa2.memory_storage.resident_breakdown_gib.hot_lru_pool, 0.515625, 1e-4, 'MSA2 MFlashKV 66L LRU hot pool (0.516 GiB)');
  assertClose(rMsa2.memory_storage.ssd_dwpd_100k, 0.891, 2e-3, 'MSA2 MFlashKV 66L SSD 5yr DWPD @ 100K tok/s (0.891 < 1.0)');
  assert(rMsa2.memory_storage.bs_max_vram === 7, 'MSA2 default MFlashKV 1M B_max @ 16 GiB === 7');

  assertClose(rMsa2Hbm.memory_storage.kv_gib_bin, 18.1953125, 1e-4, 'MSA2 pure-HBM 1M KV (18.195 GiB)');
  assertClose(rMsa2Hbm.memory_storage.bytes_per_tok_model, 18632, 1e-4, 'MSA2 pure-HBM B/tok (18632)');
  assertClose(rMsa2Hbm.memory_storage.kv_gib_ssd_single, 0.0, 1e-4, 'MSA2 pure-HBM SSD footprint (0.0 GiB)');
  assert(rMsa2Hbm.memory_storage.ssd_dwpd_100k === 0.0, 'MSA2 pure-HBM (ssd_offload=false) actual DWPD === 0');
  assertClose(rMsa2Hbm.memory_storage.ssd_dwpd_if_offloaded_100k, rMsa2.memory_storage.ssd_dwpd_100k, 1e-6, 'MSA2 counterfactual DWPD strictly matches ceteris-paribus ssd_offload=true (0.891 < 1.0)');

  var rMsa2Off1M = rMsa2;
  var rMsa2Off128K = Engine.computeAll(arch('msa2', { ssd_offload: true, N: 131072 }), H800);
  assertClose(rMsa2Off128K.memory_storage.kv_gib_bin, 0.7275, 2e-3, 'MSA2 + MFlashKV 128K HBM (0.728 GiB)');
  assert(rMsa2Off128K.memory_storage.bs_max_vram === 21, 'MSA2 + MFlashKV 128K B_max @ 16 GiB === 21');

  // True DeepSeek-V4.1-Flash CSA2 (H_q=64, 512/512 Shared-KV VO-RoPE, 890 B/tok global = 720+170 + 2.58 MiB SWA)
  var rCsa2 = Engine.computeAll(arch('csa2'), H800);
  var rCsa2_128K = Engine.computeAll(arch('csa2', { N: 131072 }), H800);
  assertClose(rCsa2.memory_storage.bytes_per_tok_global, 890.0, 1e-4, 'CSA2 true V4.1-Flash global B/tok (2.5*(288+68)=890)');
  assertClose(rCsa2.memory_storage.kv_gib_global_single, 0.86914, 1e-3, 'CSA2 1M global KV (0.86914 GiB)');
  assertClose(rCsa2.memory_storage.kv_gib_swa_single, 0.002518, 2e-3, 'CSA2 40L 128-tok FP8 SWA local KV (2.58 MiB)');
  assertClose(rCsa2.memory_storage.kv_gib_bin, 0.87166, 1e-3, 'CSA2 true V4.1-Flash 1M total KV (0.8717 GiB)');
  assert(rCsa2.memory_storage.bs_max_vram === 18, 'CSA2 1M B_max @ 16 GiB === 18');
  assertClose(rCsa2_128K.memory_storage.kv_gib_bin, 0.11116, 2e-3, 'CSA2 128K total KV (0.1112 GiB)');
  assert(rCsa2_128K.memory_storage.bs_max_vram === 143, 'CSA2 128K B_max @ 16 GiB === 143');

  // -------------------------------------------------------------------------
  // 3. Decode AI, MMA Tile, SFU & Combined Roofline (v1v2.md Sec 6.1 & attn.md Sec 4.3)
  // -------------------------------------------------------------------------
  assertClose(Engine.computeAll(arch('mla_v3', { N: 131072 }), H800).fwd_decode.ai_exact, 482.25, 2e-3, 'MLA V3 FP8 Decode AI @ 128K');
  assertClose(Engine.computeAll(arch('mla_v3', { N: 2048 }), H800).fwd_decode.ai_exact, 412.02, 2e-3, 'MLA V3 FP8 Decode AI @ T=2048');
  assertClose(rMlaFp8.fwd_decode.flops_per_exp, 2176, 1e-4, 'MLA Absorbed FLOPs/exp');

  assertClose(rV1.fwd_decode.ai_exact, 15.88, 2e-3, 'MSA v1 BF16 Decode AI_exact');
  var rV1Fp8 = Engine.computeAll(arch('msa_v1', { fwd_prec: 'FP8', kv_prec: 'FP8', idx_prec: 'FP8' }), A950);
  assertClose(rV1Fp8.fwd_decode.ai_exact, 31.63, 2e-3, 'MSA v1 FP8+BF16_O Decode AI_exact');
  assertClose(rV1Fp8.fwd_decode.mma_util, 0.125, 1e-4, 'MSA v1 MMA util on M=128 (12.5%)');
  assertClose(rV1Fp8.fwd_decode.attainable_tflops, 125.0, 1e-3, 'MSA v1 Ascend 950DT attainable TF (125 TF MMA_Pad)');

  var rMsa2A950 = Engine.computeAll(arch('msa2'), A950);
  assertClose(rMsa2A950.fwd_decode.ai_exact, 387.46, 1e-3, 'MSA2 FP8+BF16_O Decode AI_exact');
  assertClose(rMsa2A950.fwd_decode.ai_asym, 448.0, 1e-4, 'MSA2 FP8+BF16_O Decode AI_asym');
  assertClose(rMsa2A950.fwd_decode.mma_util, 1.0, 1e-4, 'MSA2 MMA util on M=128 (100%)');
  assertClose(rMsa2A950.fwd_decode.attainable_tflops, 1000.0, 1e-3, 'MSA2 Ascend 950DT attainable TF (1000 TF Peak)');
  assertClose(rMsa2A950.fwd_decode.attainable_tflops / rV1Fp8.fwd_decode.attainable_tflops, 8.0, 1e-3, 'MSA2 vs MSA v1 Ascend 950DT FP8 Decode 8.00x calibration');

  var rMsa2B200 = Engine.computeAll(arch('msa2'), B200);
  assertClose(rMsa2B200.fwd_decode.flops_per_exp, 896, 1e-4, 'MSA2 FLOPs/exp (896)');
  assertClose(rMsa2B200.fwd_decode.sfu_util_cap, 0.875, 1e-4, 'MSA2 B200 FP8 SFU cap (87.5%)');
  assertClose(Engine.computeAll(arch('msa_v1', { fwd_prec: 'FP8', kv_prec: 'FP8' }), B200).fwd_decode.sfu_util_cap, 0.5, 1e-4, 'MSA v1 B200 FP8 SFU cap (50.0%)');

  // Speculative N_q = 4 and N_q = 8 AI calibration (v1v2.md Sec 6.1)
  assertClose(Engine.computeAll(arch('msa2', { N_q: 4 }), B200).fwd_decode.ai_exact, 733.47, 2e-3, 'MSA2 N_q=4 Speculative Decode AI (733.47)');
  assertClose(Engine.computeAll(arch('msa2', { N_q: 8 }), B200).fwd_decode.ai_exact, 990.91, 2e-3, 'MSA2 N_q=8 Speculative Decode AI (990.91)');
  assertClose(Engine.computeAll(arch('msa2', { fwd_prec: 'BF16', kv_prec: 'BF16' }), H800).fwd_decode.ai_exact, 201.92, 2e-3, 'MSA2 BF16 Decode AI (201.92)');

  // True DeepSeek-V4.1-Flash CSA2 Decode AI (H_q=64, 512/512 Shared-KV, 40L layer_topology: 2L SWA + 38L 512+128)
  assertClose(rCsa2.fwd_decode.ai_exact, 263.20, 2e-3, 'CSA2 V4.1-Flash 40L layer_topology Decode AI_exact (263.20)');
  assertClose(rCsa2.fwd_decode.ai_asym, 455.11, 2e-3, 'CSA2 V4.1-Flash FP4s Decode AI_asym (455.11)');
  assertClose(rCsa2.fwd_decode.mma_util, 0.5, 1e-4, 'CSA2 V4.1-Flash G=64 MMA util on M=128 (50.0%)');
  assertClose(rCsa2.fwd_decode.flops_per_exp, 2048, 1e-4, 'CSA2 V4.1-Flash 512/512 FLOPs/exp (2048)');

  // Multi-chip 1M Iso-Layer Decode Latencies (attn.md Table 4.3A)
  assertClose(Engine.computeAll(arch('mla_v3'), H800).fwd_decode.t_main_layer_ms * 1000, 180.4, 5e-3, 'MLA H800 1M layer us');
  assertClose(Engine.computeAll(arch('mla_v3'), H20).fwd_decode.t_main_layer_ms * 1000, 986.7, 5e-3, 'MLA H20 1M layer us');
  assertClose(Engine.computeAll(arch('mla_v3'), A910).fwd_decode.t_main_layer_ms * 1000, 912.7, 5e-3, 'MLA 910B2 1M layer us');
  assertClose(Engine.computeAll(arch('mla_v3'), A10).fwd_decode.t_main_layer_ms * 1000, 2336.5, 5e-3, 'MLA A10 1M layer us');
  assertClose(Engine.computeAll(arch('mla_v3'), L4).fwd_decode.t_main_layer_ms * 1000, 2013.9, 5e-3, 'MLA L4 1M layer us');

  var rMsa2H800 = Engine.computeAll(arch('msa2'), H800);
  var rMsa2H20_1 = Engine.computeAll(arch('msa2', { B: 1 }), H20);
  var rMsa2H20_8 = Engine.computeAll(arch('msa2', { B: 8 }), H20);
  var rMsa2L40S = Engine.computeAll(arch('msa2'), L40S);
  var rMsa2A910 = Engine.computeAll(arch('msa2'), A910);
  var rMsa2A10 = Engine.computeAll(arch('msa2'), A10);
  var rMsa2L4_1 = Engine.computeAll(arch('msa2', { B: 1 }), L4);
  var rMsa2L4_8 = Engine.computeAll(arch('msa2', { B: 8 }), L4);

  assertClose((rMsa2H800.fwd_decode.t_main_layer_ms + rMsa2H800.fwd_decode.t_idx_layer_ms) * 1000, 8.9, 0.02, 'MSA2 H800 BS=1 layer us');
  assertClose((rMsa2H20_1.fwd_decode.t_main_layer_ms + rMsa2H20_1.fwd_decode.t_idx_layer_ms) * 1000, 58.8, 0.01, 'MSA2 H20 BS=1 layer us');
  assertClose((rMsa2H20_8.fwd_decode.t_main_layer_ms + rMsa2H20_8.fwd_decode.t_idx_layer_ms) * 1000, 470.67, 0.01, 'MSA2 H20 BS=8 independent-K default layer us (470.67)');
  assertClose((rMsa2H20_8.fwd_decode.t_main_layer_ms + rMsa2H20_8.fwd_decode.t_idx_layer_shared_k_ms) * 1000, 64.39, 0.01, 'MSA2 H20 BS=8 shared-prefix-K MMA bonus layer us (64.39)');
  assertClose((rMsa2L40S.fwd_decode.t_main_layer_ms + rMsa2L40S.fwd_decode.t_idx_layer_ms) * 1000, 22.6, 0.015, 'MSA2 L40S BS=1 layer us');
  assertClose((rMsa2A910.fwd_decode.t_main_layer_ms + rMsa2A910.fwd_decode.t_idx_layer_ms) * 1000, 27.6, 0.015, 'MSA2 910B2 BS=1 layer us');
  assertClose((rMsa2A10.fwd_decode.t_main_layer_ms + rMsa2A10.fwd_decode.t_idx_layer_ms) * 1000, 36.3, 0.015, 'MSA2 A10 BS=1 layer us');
  assertClose((rMsa2L4_1.fwd_decode.t_main_layer_ms + rMsa2L4_1.fwd_decode.t_idx_layer_ms) * 1000, 64.9, 0.015, 'MSA2 L4 BS=1 layer us');
  assertClose((rMsa2L4_8.fwd_decode.t_main_layer_ms + rMsa2L4_8.fwd_decode.t_idx_layer_ms) * 1000, 519.6, 0.015, 'MSA2 L4 BS=8 layer us');

  var rCsa2H20_1 = Engine.computeAll(arch('csa2', { B: 1 }), H20);
  var rCsa2H20_8 = Engine.computeAll(arch('csa2', { B: 8 }), H20);
  var rCsa2L4_1 = Engine.computeAll(arch('csa2', { B: 1 }), L4);
  var rCsa2L4_8 = Engine.computeAll(arch('csa2', { B: 8 }), L4);
  assertClose(rCsa2.fwd_decode.t_total_serial_ms, 0.09263, 2e-3, 'CSA2 32H H800 full-backbone 40L Decode (0.09263 ms)');
  assertClose(rCsa2.fwd_decode.decoder_only_ms, 0.03877, 2e-3, 'CSA2 32H H800 decoder-only 20L Decode (0.03877 ms)');
  assertClose(rCsa2H20_1.indexer.topo_breakdown.t_reindex_layer_ms * 1000, 3.628, 0.02, 'CSA2 32H H20 BS=1 Reindex single-call us (3.63)');
  assertClose(rCsa2H20_8.indexer.topo_breakdown.t_reindex_layer_shared_k_ms * 1000, 7.255, 0.02, 'CSA2 32H H20 BS=8 shared-K Reindex single-call us (7.26)');
  assertClose(rCsa2L4_1.indexer.topo_breakdown.t_reindex_layer_ms * 1000, 3.741, 0.02, 'CSA2 32H L4 BS=1 Reindex single-call us (3.74)');
  assertClose(rCsa2L4_8.indexer.topo_breakdown.t_reindex_layer_ms * 1000, 29.928, 0.02, 'CSA2 32H L4 BS=8 independent-K Reindex single-call us (29.93)');

  // -------------------------------------------------------------------------
  // 4. Prefill FLOPs, Speedup & Asymptotic Cap (attn.md Sec 4.4 & v1v2.md Sec 6.4)
  // -------------------------------------------------------------------------
  assertClose(rGqa.fwd_prefill.pflops_total, 1224.98, 1e-3, 'GQA-8 68L 1M Prefill PFLOPs');
  assertClose(Engine.computeAll(arch('gqa_8', { N: 131072 }), H800).fwd_prefill.pflops_total, 19.140, 1e-3, 'GQA-8 128K Prefill PFLOPs');
  assertClose(rMlaFp8.fwd_prefill.pflops_total, 2747.20, 1e-3, 'MLA V3 61L Non-Absorbed 1M Prefill PFLOPs');
  // ENG-BUG-2 regression: dense causal preAiMain includes causalFactor=0.5 on KV reads
  assertClose(rMha.fwd_prefill.ai_main, 128.0, 2e-3, 'MHA-64 dense causal preAiMain === 128.0 (ENG-BUG-2 fix)');
  assert(rGqa.fwd_prefill.ai_main > 2000.0 && rMlaFp8.fwd_prefill.ai_main > 250.0, 'GQA-8 & MLA dense causal preAiMain properly reflects causalFactor');

  assertClose(rV1.fwd_prefill.pflops_total, 25.871, 1e-3, 'MSA v1 41L 1M Prefill PFLOPs (exact blockSparseEdgesCausal)');
  assertClose(rV1.fwd_prefill.idx_share_pct, 89.20, 2e-3, 'MSA v1 1M Indexer Prefill Share (%)');
  assertClose(rV1.fwd_prefill.speedup_vs_dense_flops, 28.549, 2e-3, 'MSA v1 1M FLOPs speedup (28.55x)');
  assertClose(rV1.fwd_prefill.asymptotic_prefill_cap, 32.0, 1e-4, 'MSA v1 Asymptotic Prefill cap (32x)');

  assertClose(rMsa2.fwd_prefill.pflops_total, 54.950, 1e-3, 'MSA2 68L 1M Prefill PFLOPs (exact blockSparseEdgesCausal)');
  assertClose(rMsa2.fwd_prefill.idx_share_pct, 69.66, 2e-3, 'MSA2 1M Indexer Prefill Share (%)');
  assertClose(rMsa2.fwd_prefill.speedup_vs_dense_flops, 78.024, 2e-3, 'MSA2 1M FLOPs speedup (78.02x)');
  assertClose(rMsa2.fwd_prefill.asymptotic_prefill_cap, 112.0, 1e-4, 'MSA2 C=4 Asymptotic Prefill cap (112x)');
  assertClose(rMsa2.fwd_prefill.t_comp_lower_ms / 1000, 27.77, 2e-3, 'MSA2 H800 1M Prefill compute lower bound (27.77 s)');
  assertClose(rMsa2.fwd_prefill.t_total_eff_ms / 1000, 51.54, 2e-3, 'MSA2 H800 1M Prefill 3-wall Roofline (51.54 s: BW main + BF16 idx)');
  assertClose(rMsa2H20_1.fwd_prefill.t_total_eff_ms / 1000, 314.97, 2e-3, 'MSA2 H20 1M Prefill Roofline (314.97 s)');
  assertClose(rMsa2L4_1.fwd_prefill.t_total_eff_ms / 1000, 459.87, 2e-3, 'MSA2 L4 1M Prefill Roofline (459.87 s)');

  // True DeepSeek-V4.1-Flash CSA2 Prefill (20E layer_topology, 32H idx, zero k===64 magic cliff!)
  assertClose(rCsa2.fwd_prefill.pflops_total, 8.3732, 2e-3, 'CSA2 true V4.1-Flash 20E layer_topology 1M Prefill PFLOPs (8.373)');
  assertClose(rCsa2.fwd_prefill.idx_share_pct, 80.68, 3e-3, 'CSA2 true V4.1-Flash 1M Indexer Prefill Share (80.68%)');
  assertClose(rCsa2.fwd_prefill.speedup_vs_dense_flops, 344.23, 2e-3, 'CSA2 true V4.1-Flash 1M Prefill speedup vs 40L dense (344.23x)');
  assertClose(rCsa2.fwd_prefill.asymptotic_prefill_cap, 426.67, 2e-3, 'CSA2 true V4.1-Flash 32H asymptotic Prefill cap (426.67x)');
  assertClose(rCsa2_128K.fwd_prefill.pflops_total, 0.3072, 3e-3, 'CSA2 true V4.1-Flash 128K Prefill PFLOPs (0.3072)');
  assertClose(rCsa2.fwd_prefill.t_total_eff_ms / 1000, 8.276, 5e-3, 'CSA2 true V4.1-Flash H800 1M Prefill Roofline (8.28 s, Br-amortized 528 B local SWA)');
  assertClose(rCsa2H20_1.fwd_prefill.t_total_eff_ms / 1000, 51.11, 5e-3, 'CSA2 true V4.1-Flash H20 1M Prefill Roofline (51.11 s)');
  assertClose(rCsa2L4_1.fwd_prefill.t_total_eff_ms / 1000, 72.01, 5e-3, 'CSA2 true V4.1-Flash L4 1M Prefill Roofline (72.01 s, Br-amortized 528 B local SWA)');
  assert(rCsa2.fwd_prefill.local_swa_prefill_amort === 128 && rCsa2.fwd_prefill.t_main_bw_unamort_local_ms > rCsa2.fwd_prefill.t_main_bw_ms, 'CSA2 exports local_swa_prefill_amort=Br and unamortized local SWA reference time');
  assert(Engine.computeAll(arch('csa2', { k: 65 }), H800).fwd_prefill.pflops_total > rCsa2.fwd_prefill.pflops_total, 'CSA2 Prefill FLOPs strictly monotonic across k=64->65 (no cliff)');

  // -------------------------------------------------------------------------
  // 5. Training Backward, Traversal Crossover, Shared-KV Atomic & SMEM/RF
  // -------------------------------------------------------------------------
  assertClose(rV1.bwd_train.flops_tok_layer_m, 162.417, 1e-3, 'MSA v1 Bwd FLOPs/tok/L (M, exact causal block edges)');
  assertClose(rMsa2.bwd_train.flops_tok_layer_m, 601.183, 1e-3, 'MSA2 Bwd FLOPs/tok/L (M, exact causal block edges)');
  assertClose(rMsa2.bwd_train.flops_tok_layer / rV1.bwd_train.flops_tok_layer, 3.7015, 1e-3, 'MSA2 vs v1 Bwd FLOPs density ratio (3.701x exact causal)');
  assertClose(rV1.bwd_train.bwd_to_fwd_ratio, 2.50, 1e-4, 'MSA v1 Bwd/Fwd FLOPs ratio (2.50x)');
  assertClose(rMsa2.bwd_train.bwd_to_fwd_ratio, 2.5714, 1e-3, 'MSA2 Bwd/Fwd FLOPs ratio (2.571x)');

  // Forward G* crossovers (v1v2.md Eq 4.4)
  assertClose(rV1.bwd_train.g_star_fwd, 87.11, 2e-3, 'Forward G* BF16 (87.11)');
  assertClose(Engine.computeAll(arch('msa_v1', { fwd_prec: 'FP8', kv_prec: 'FP8', obuf_prec: 'BF16' }), H800).bwd_train.g_star_fwd, 51.82, 2e-3, 'Forward G* FP8+BF16_O (51.82)');
  assertClose(Engine.computeAll(arch('msa_v1', { fwd_prec: 'FP8', kv_prec: 'FP8', obuf_prec: 'FP32' }), H800).bwd_train.g_star_fwd, 28.63, 2e-3, 'Forward G* FP8+FP32_O (28.63)');

  // Backward (G/B_k)* crossovers (v1v2.md Eq 4.5)
  assertClose(rMsa2.bwd_train.g_over_bk_star_shared, 0.8696, 1e-3, 'Backward (G/B_k)* Shared-KV (0.8696)');
  assertClose(rMsa2.bwd_train.g_over_bk_star_sep, 1.5217, 1e-3, 'Backward (G/B_k)* Sep-KV (1.5217)');
  assert(rV1.bwd_train.recommended_traversal === 'KV-Outer', 'MSA v1 recommends KV-Outer');
  assert(rMsa2.bwd_train.recommended_traversal === 'Q-Outer', 'MSA2 recommends Q-Outer');

  // Backward AI_inner & IO (v1v2.md Table 6.3b, exact causal edges & exact sparse query-block pairings S)
  assertClose(rV1.bwd_train.ai_kv_inner, 103.356, 1e-3, 'MSA v1 KV-Outer Bwd AI_inner (exact S pairings)');
  assertClose(rV1.bwd_train.io_kv_total_mib, 1.5025, 1e-3, 'MSA v1 KV-Outer Bwd IO (1.503 MiB, exact S pairings)');
  assertClose(rV1.bwd_train.ai_q_inner, 8.00, 1e-3, 'MSA v1 Q-Outer Bwd AI_inner');
  assertClose(rMsa2.bwd_train.ai_q_inner, 115.20, 1e-3, 'MSA2 Q-Outer Shared-KV Bwd AI_inner');
  assertClose(rMsa2.bwd_train.ai_q_total, 111.37, 1e-3, 'MSA2 Q-Outer Shared-KV Bwd AI_total');
  assertClose(rMsa2.bwd_train.io_q_total_mib, 5.1487, 1e-3, 'MSA2 Q-Outer Shared-KV Bwd IO (5.149 MiB)');
  assertClose(rMsa2.bwd_train.ai_kv_inner, 12.476, 2e-3, 'MSA2 KV-Outer Bwd AI_inner (exact S pairings)');
  assertClose(rMsa2.bwd_train.traversal_io_ratio, 8.926, 2e-3, 'MSA2 Q-Outer vs KV-Outer IO reduction (8.93x, exact S pairings)');
  assertClose(rMsa2.bwd_train.atomic_savings_pct, 42.857, 1e-3, 'MSA2 Shared-KV atomic write savings (-42.86%)');
  assertClose(rMsa2.bwd_train.sink_block_kib, 16.0, 1e-4, 'MSA2 Sink Block 0 FP32 footprint (16 KiB)');
  assertClose(rMsa2.bwd_train.sink_reduction_x, 7.0, 1e-4, 'MSA2 Sink Block 0 total atomic tx reduction (7.0x)');

  var rMsa2Sep = Engine.computeAll(arch('msa2', { shared_kv: false }), H800);
  assertClose(rMsa2Sep.bwd_train.ai_q_inner, 65.83, 1e-3, 'MSA2 Sep-KV ablation Bwd AI_inner (65.83)');
  assertClose(rMsa2Sep.bwd_train.io_q_total_mib, 8.8814, 1e-3, 'MSA2 Sep-KV ablation Bwd IO (8.881 MiB)');

  // O_buf wall
  assertClose(rV1.bwd_train.o_buf_active_gib, 256.0, 1e-4, 'MSA v1 1M BF16 O_buf (256 GiB)');
  assertClose(Engine.computeAll(arch('msa_v1', { obuf_prec: 'FP32' }), H800).bwd_train.o_buf_active_gib, 512.0, 1e-4, 'MSA v1 1M FP32 O_buf (512 GiB)');
  assertClose(Engine.computeAll(arch('msa_v1', { chunk_Nc: 32768 }), H800).bwd_train.o_buf_active_gib, 8.0, 1e-4, 'MSA v1 chunked Nc=32K O_buf (8 GiB)');
  assertClose(rMsa2.bwd_train.o_buf_active_gib, 0.0, 1e-4, 'MSA2 Q-Outer O_buf (0 GiB)');

  // On-chip SMEM & RF (v1v2.md Table 6.2 & attn.md Sec 4.5)
  assertClose(rV1.bwd_train.smem.smem_tight_kib, 144.0, 1e-4, 'MSA v1 (128,64) tight SMEM (144 KiB)');
  assertClose(rV1.bwd_train.smem.smem_cons_kib, 160.0, 1e-4, 'MSA v1 (128,64) cons SMEM (160 KiB)');
  assertClose(rV1.bwd_train.smem_low_tile.smem_tight_kib, 68.0, 1e-4, 'MSA v1 (64,32) tight SMEM (68 KiB)');

  assertClose(rMsa2.bwd_train.smem.smem_tight_kib, 192.0, 1e-4, 'MSA2 (128,64) tight SMEM (192 KiB)');
  assertClose(rMsa2.bwd_train.smem.smem_cons_kib, 208.0, 1e-4, 'MSA2 (128,64) cons SMEM (208 KiB)');
  assertClose(rMsa2.bwd_train.smem.rf_cons_kib, 224.0, 1e-4, 'MSA2 (128,64) cons RF (224 KiB)');
  assert(rMsa2.bwd_train.smem_status === 'PASS', 'MSA2 passes 228 KiB SMEM on H800');
  assert(rMsa2.bwd_train.needs_fake_accumulator === true, 'MSA2 needs Fake Accumulator (+20 < 64 KiB TMA)');
  assertClose(rMsa2.bwd_train.smem_low_tile.smem_tight_kib, 92.0, 1e-4, 'MSA2 (64,32) tight SMEM (92 KiB <= 100 KiB)');
  assert(rMsa2.bwd_train.low_tile_fits_100kib === true, 'MSA2 (64,32) fits 100 KiB low-SMEM card');

  assertClose(rMsa2Sep.bwd_train.smem.smem_tight_kib, 240.0, 1e-4, 'MSA2 Sep-KV (128,64) tight SMEM (240 KiB)');
  assert(rMsa2Sep.bwd_train.smem_status === 'SPILL', 'MSA2 Sep-KV SPILLs 228 KiB SMEM');
  assertClose(rMsa2Sep.bwd_train.smem_low_tile.smem_tight_kib, 116.0, 1e-4, 'MSA2 Sep-KV (64,32) SPILLs 100 KiB (116 KiB)');

  assertClose(rMlaFp8.bwd_train.smem.smem_tight_kib, 176.0, 1e-4, 'MLA V3 Training Unfolded (192,128) (128,64) tight SMEM (176 KiB)');
  assertClose(rMlaFp8.bwd_train.smem_low_tile.smem_tight_kib, 84.0, 1e-4, 'MLA V3 Training Unfolded (64,32) tight SMEM (84 KiB)');
  assert(rMlaFp8.bwd_train.smem_status === 'PASS' || rMlaFp8.bwd_train.smem_status === 'WARN', 'MLA V3 Training Unfolded fits H800 228 KiB SMEM');
  assert(rMlaFp8.bwd_train.smem_absorbed_counterfactual && Math.abs(rMlaFp8.bwd_train.smem_absorbed_counterfactual.smem_tight_kib - 432.0) < 1e-4, 'MLA V3 preserves Absorbed (576,512) counterfactual SMEM (432 KiB)');
  assertClose(rMlaFp8.bwd_train.smem_non_absorbed.smem_tight_kib, 176.0, 1e-4, 'MLA Non-Absorbed (128,64) tight SMEM (176 KiB)');

  // ENG-BUG-1 regression: Dense FlashAttention-2/3 tiled Backward AI (>50 FLOPs/B, not 0.50/4.00/0.52)
  assertClose(rMha.bwd_train.ai_active_total, 64.0, 2e-3, 'MHA-64 dense tiled FA2/3 Bwd AI (64.0 FLOPs/B)');
  assert(rGqa.bwd_train.ai_active_total > 400.0 && rMlaFp8.bwd_train.ai_active_total > 60.0, 'GQA-8 & MLA dense tiled FA2/3 Bwd AI > 60 FLOPs/B');

  // True DeepSeek-V4.1-Flash CSA2 Backward: Q-Outer, zero phantom O_buf, 400-416K SMEM, VO-RoPE fail
  assert(rCsa2.bwd_train.effective_traversal === 'Q-Outer' && rCsa2.bwd_train.o_buf_active_gib === 0.0, 'CSA2 V4.1-Flash uses Q-Outer with zero phantom O_buf');
  assertClose(rCsa2.bwd_train.smem.smem_tight_kib, 400.0, 1e-4, 'CSA2 V4.1-Flash (512,512) Shared-KV tight SMEM (400 KiB)');
  assertClose(rCsa2.bwd_train.smem.smem_cons_kib, 416.0, 1e-4, 'CSA2 V4.1-Flash (512,512) Shared-KV cons SMEM (416 KiB)');
  assert(rCsa2.bwd_train.vo_rope_analysis.status === 'fail', 'CSA2 V4.1-Flash flags VO-RoPE low-precision error risk');

  // Shared-KV Rotary-Free d_R validation
  assert(rMsa2.bwd_train.rotary_free_ok === true, 'MSA2 (256,192,d_R=64) satisfies d_v <= d_k - d_R');
  var rRotaryViol = Engine.computeAll(arch('msa2', { d_v: 224, vo_rope: false }), H800);
  assert(rRotaryViol.bwd_train.rotary_free_ok === false && rRotaryViol.constraints_check[4].status === 'warn', 'Shared-KV d_v > d_k - d_R triggers rotary_free_ok=false and C5 warn');

  // VO-RoPE error amplification
  var rVoRope = Engine.computeAll(arch('msa2', { vo_rope: true, d_v: 256 }), H800);
  assertClose(rMsa2.bwd_train.vo_rope_analysis.bf16_err_at_1e3_pct, 0.1659, 5e-3, 'Rotary-Free BF16 err (0.166%)');
  assertClose(rMsa2.bwd_train.vo_rope_analysis.fp8_err_at_1e3_pct, 2.654, 5e-3, 'Rotary-Free FP8 err (2.654%)');
  assertClose(rVoRope.bwd_train.vo_rope_analysis.bf16_err_at_1e3_pct, 165.88, 5e-3, 'VO-RoPE BF16 err @ rho=1000 (165.9%)');
  assertClose(rVoRope.bwd_train.vo_rope_analysis.fp8_err_at_1e3_pct, 2654.1, 5e-3, 'VO-RoPE FP8 err @ rho=1000 (2654%)');

  // -------------------------------------------------------------------------
  // 6. 32-bit TopK 2^16, SSD 4 KiB RAF, PCIe Gen4, TP vs CP (attn.md Sec 4.5 & v1v2.md Sec 6.5)
  // -------------------------------------------------------------------------
  assert(rMsa2.indexer.blocks_total === 65536 && rMsa2.indexer.packed_32bit_ok === true, 'MSA2 1M_bin fits 2^16 32-bit TopK');
  var rMsa2_2M = Engine.computeAll(arch('msa2', { N: 2097152 }), H800);
  assert(rMsa2_2M.indexer.blocks_total === 131072 && rMsa2_2M.indexer.packed_32bit_ok === false, 'MSA2 2M_bin overflows 16-bit TopK');
  assertClose(rMsa2.indexer.idx_decode_ai, 56.49, 5e-3, 'MSA2 FP4s Indexer Decode AI (56.49)');

  assertClose(rMsa2.memory_storage.ssd_raf, 1.0, 1e-4, 'MSA2 B_k=16 SSD RAF (1.00x)');
  assertClose(Engine.computeAll(arch('msa2', { B_k: 1 }), H800).memory_storage.ssd_raf, 16.0, 1e-4, 'Token-sparse B_k=1 SSD RAF (16.0x)');
  assertClose(rMlaFp8.memory_storage.ssd_raf, 1.3333, 1e-3, 'MLA B_k=16 SSD RAF (1.333x)');

  // PCIe Gen4 (25 GB/s on L40S) offload latencies + BUG-SSD-1..5 regressions
  var rMsa2Gen4Cold = Engine.computeAll(arch('msa2', { ssd_offload: true, lru_hit_rate: 0.0 }), L40S);
  var rMsa2Gen4Hot = Engine.computeAll(arch('msa2', { ssd_offload: true, lru_hit_rate: 0.938 }), L40S);
  assertClose(rMsa2Gen4Cold.memory_storage.pcie_step_mb, 34.60, 2e-3, 'MSA2 66L 0% LRU PCIe MB (34.60)');
  assertClose(rMsa2Gen4Cold.memory_storage.pcie_step_ms, 1.384, 2e-3, 'MSA2 66L 0% LRU PCIe4 ms (1.384)');
  assertClose(rMsa2Gen4Hot.memory_storage.pcie_step_mb, 2.145, 5e-3, 'MSA2 66L 93.8% LRU PCIe MB (2.15)');
  assertClose(rMsa2Gen4Hot.memory_storage.pcie_step_ms, 0.0858, 5e-3, 'MSA2 66L 93.8% LRU PCIe4 ms (0.086)');
  var rV1L40s = Engine.computeAll(arch('msa_v1'), L40S);
  var rV1L40sOff = Engine.computeAll(arch('msa_v1', { ssd_offload: true }), L40S);
  assert(rV1L40s.memory_storage.pcie_step_mb === 0.0, 'MSA v1 (ssd_offload=false) actual PCIe MB === 0');
  assertClose(rV1L40s.memory_storage.pcie_if_offloaded_mb, rV1L40sOff.memory_storage.pcie_step_mb, 1e-6, 'MSA v1 ceteris-paribus pcie_if_offloaded_mb matches ssd_offload=true (10.662 MB)');
  assertClose(rV1L40s.memory_storage.pcie_cold_miss_if_offloaded_mb, 171.97, 2e-3, 'MSA v1 41L BF16 100%-cold-miss counterfactual PCIe MB (171.97)');
  assertClose(Engine.computeAll(arch('csa2'), L40S).memory_storage.pcie_step_mb, 0.0, 1e-4, 'CSA2 pure HBM PCIe MB (0.00)');

  // BUG-SSD-1: sparse B_k=1 PCIe offload includes 16x RAF penalty
  var rMsa2Bk1Off = Engine.computeAll(arch('msa2', { B_k: 1, k: 2048 }), L40S);
  assertClose(rMsa2Bk1Off.memory_storage.pcie_step_mb, 34.326, 2e-3, 'BUG-SSD-1: MSA2 B_k=1 PCIe MB reflects 16x SSD RAF (34.33 MB)');
  // BUG-SSD-2: N <= Q_hot (32,768) fits 100% in HBM hot pool -> 0 PCIe misses & 0 NVMe latency
  var rMsa2ShortHot = Engine.computeAll(arch('msa2', { N: 16384 }), L40S);
  assert(rMsa2ShortHot.memory_storage.pcie_step_mb === 0.0 && rMsa2ShortHot.memory_storage.nvme_lat_us === 0.0, 'BUG-SSD-2: N<=Q_hot incurs 0 MB PCIe & 0 us NVMe latency');
  // BUG-SSD-3: NVMe random-read latency (100 us PCIe4, 80 us PCIe5) + full lookahead vs fetch-only B_max_prefetch
  assert(rMsa2Gen4Hot.memory_storage.nvme_lat_us === 100.0 && rMsa2Gen4Hot.hw_envelope.operating_bounds.b_max_fetch_only === 547 && rMsa2Gen4Hot.hw_envelope.operating_bounds.b_max_prefetch_zero_stall === 30, 'BUG-SSD-3: L40S PCIe4 nvme_lat_us=100, B_max_fetch_only=547, B_max_prefetch_zero_stall=30');
  assert(rMsa2.memory_storage.nvme_lat_us === 80.0 && rMsa2.hw_envelope.operating_bounds.b_max_fetch_only === 1125 && rMsa2.hw_envelope.operating_bounds.b_max_prefetch_zero_stall === 78 && rMsa2.hw_envelope.operating_bounds.b_max_prefetch_shared_k === 115, 'BUG-SSD-3: H800 PCIe5 nvme_lat_us=80, B_max_fetch_only=1125, indep=78, shared-K=115');
  assert(rMsa2.memory_storage.t_fetch_layer_us > 80.0 && rMsa2.indexer.lookahead_total_per_layer_us > 88.0, 'BUG-SSD-3: lookahead_total_per_layer_us includes NVMe random-read floor');
  // BUG-SSD-5: lookahead window scaling m=1/2/3 -> 406/812/1624 us (attn_bound.md Table 5.1)
  assertClose(Engine.computeAll(arch('msa2', { lookahead_layers: 1 }), H800).indexer.lookahead_window_us, 406.0, 1e-4, 'BUG-SSD-5: m=1 lookahead window === 406 us');
  assertClose(Engine.computeAll(arch('msa2', { lookahead_layers: 2 }), H800).indexer.lookahead_window_us, 812.0, 1e-4, 'BUG-SSD-5: m=2 lookahead window === 812 us');
  assertClose(Engine.computeAll(arch('msa2', { lookahead_layers: 3 }), H800).indexer.lookahead_window_us, 1624.0, 1e-4, 'BUG-SSD-5: m=3 lookahead window === 1624 us');

  // TP=8 vs CP=8 (pure-HBM logical baseline + BUG-SSD-4 MFlashKV CP=8 linear hot-pool sharding)
  var rMsa2Tp8 = Engine.computeAll(arch('msa2', { tp_size: 8 }), H800);
  var rV1Tp8 = Engine.computeAll(arch('msa_v1', { tp_size: 8 }), H800);
  var rMsa2Cp8 = Engine.computeAll(arch('msa2', { ssd_offload: false, cp_size: 8 }), H800);
  var rMsa2Cp8Off = Engine.computeAll(arch('msa2', { cp_size: 8 }), H800);
  assertClose(rMsa2Tp8.memory_storage.tp_cluster_kv_gib, 145.5625, 1e-3, 'MSA2 TP=8 logical cluster KV (145.563 GiB)');
  assertClose(rMsa2Tp8.memory_storage.tp_replication_overhead_pct, 700.0, 1e-3, 'MSA2 TP=8 overhead (+700%)');
  assertClose(rMsa2Tp8.inference_parallel.active.kv_cluster_hbm_gib, 17.6875, 1e-3, 'MSA2 MFlashKV TP=8 cluster HBM KV (8*2.211=17.688 GiB)');
  assertClose(rV1Tp8.memory_storage.tp_cluster_kv_gib, 205.0, 1e-3, 'MSA v1 TP=8 cluster KV under constructive indexer head placement (205.0 GiB)');
  assertClose(rV1Tp8.memory_storage.tp_replication_overhead_pct, 122.2222, 1e-3, 'MSA v1 TP=8 overhead under constructive indexer head placement (+122.22%)');
  assertClose(rMsa2Cp8.memory_storage.cp_per_gpu_kv_gib, 2.2744, 1e-3, 'MSA2 pure-HBM CP=8 per-GPU KV (2.274 GiB)');
  assertClose(rMsa2Cp8Off.memory_storage.cp_per_gpu_kv_gib, 0.276367, 1e-3, 'BUG-SSD-4: MSA2 MFlashKV CP=8 cp_per_gpu_kv_gib (0.2764 GiB)');
  assertClose(rMsa2Cp8Off.inference_parallel.active.kv_per_gpu_gib, rMsa2Cp8Off.memory_storage.cp_per_gpu_kv_gib, 1e-6, 'BUG-SSD-4: par.kv_per_gpu_gib === mem.cp_per_gpu_kv_gib under CP+SSD');
  assertClose(rMsa2Cp8Off.inference_parallel.active.kv_cluster_hbm_gib, 2.2109375, 1e-3, 'BUG-SSD-4: MSA2 MFlashKV CP=8 cluster HBM stays 2.211 GiB');

  // -------------------------------------------------------------------------
  // 7. Helper APIs, Constraints, Edge Cases & Punctuation Lint
  // -------------------------------------------------------------------------
  assert(rMsa2.constraints_check.length === 7, 'All 7 hardware constraints returned');
  assert(rCsa2.indexer.blocks_total === 2048 && rCsa2.indexer.packed_32bit_hsi_ok === true && rCsa2.indexer.packed_32bit_full_ok === false && rCsa2.indexer.packed_32bit_ok === false, 'CSA2 HSI 16K pool has 2048 bounded blocks (packed_32bit_hsi_ok=true) while Full-scan 131072 blocks exceeds 2^16 (packed_32bit_full_ok=false)');
  assert(rCsa2L4_1.constraints_check[5].status === 'warn' && rCsa2L4_1.constraints_check[6].status === 'pass', 'CSA2 warns C6 (80.7% Prefill idx share decoupled from Decode HSI pool) and passes C7 (pure HBM no offload) on L4');
  assert(rMsa2A950.meta.pass_count === 6 && rMsa2A950.meta.warn_count === 1 && rMsa2A950.meta.fail_count === 0 && rMsa2A950.constraints_check[5].status === 'warn' && rMsa2A950.bwd_train.needs_fake_accumulator === false, 'MSA2 on Ascend 950DT passes 6/7 + C6 warn (69.7% Prefill idx) and gates TMA Fake-Acc off');
  assertClose(Engine.computeAll(arch('msa2', { kl_bwd_enabled: true }), H800).bwd_train.kl_bwd_ratio_pct, 22.130, 1e-3, 'MSA2 Sparse KL backward recompute overhead excl. forced local block (22.13%)');

  var sweep = Engine.sweepContext(arch('msa2'), H800);
  assert(sweep.length === 8 && sweep[6].label === '1M' && sweep[7].packed_32bit_ok === false, 'sweepContext returns 8 calibrated points');

  var matrix = Engine.compareHardwareMatrix(arch('msa2'));
  assert(matrix.length === 23 && matrix.length === nonCustomHw.length, 'compareHardwareMatrix evaluates all 23 non-custom GPUs/NPUs');

  // -------------------------------------------------------------------------
  // 8. New GPU Presets Calibration & Microarch Regression (8 Added GPUs)
  // -------------------------------------------------------------------------
  var B300 = hw('b300_sxm');
  var MI355X = hw('mi355x_oam');
  var H200 = hw('h200_sxm');
  var MI300X = hw('mi300x_oam');
  var PRO6000 = hw('rtx_pro_6000_bw');
  var PRO5000 = hw('rtx_pro_5000_bw');
  var PRO4500 = hw('rtx_pro_4500_bw');
  var A100 = hw('a100_sxm');

  // B300 SXM (Blackwell Ultra: 288GB, 15 PF NVFP4, 2x SFU, PCIe6)
  assert(B300.vram_gb === 288 && B300.fp4_tflops === 15000 && B300.r_hw_fp4 === 1600 && B300.pcie_gbs === 100, 'B300 SXM core specs verified');
  var rGqaB300 = Engine.computeAll(arch('gqa_8'), B300);
  assertClose(rGqaB300.fwd_decode.sfu_util_cap, 1.0, 1e-4, 'B300 2x SFU unlocks 100% FP8 SFU cap for d=128/128');
  var rMsa2B300Fp4 = Engine.computeAll(arch('msa2', { fwd_prec: 'FP4', kv_prec: 'FP4s' }), B300);
  assertClose(rMsa2B300Fp4.meta.ridge_fwd, 1875.0, 1e-4, 'B300 NVFP4 Roofline ridge (1875.0)');
  assertClose(rMsa2B300Fp4.fwd_decode.sfu_util_cap, 0.56, 1e-4, 'B300 NVFP4 exposes SFU wall on MSA2 (896/1600 = 56.0%)');
  var rMlaB300Fp4 = Engine.computeAll(arch('mla_v3', { fwd_prec: 'FP4', kv_prec: 'FP4s' }), B300);
  assertClose(rMlaB300Fp4.fwd_decode.sfu_util_cap, 1.0, 1e-4, 'B300 NVFP4 MLA absorbed (2176 FLOPs/exp) immune to SFU wall');

  // RTX PRO 6000 / 5000 / 4500 Blackwell (sm_120 full-rate FP32-acc, 100 KiB SMEM, no NVLink)
  assert(PRO6000.vram_gb === 96 && PRO6000.bw_gbs === 1792 && PRO6000.native_fp4 === true && PRO6000.smem_kib === 100 && PRO6000.has_nvlink === false, 'RTX PRO 6000 Blackwell specs verified');
  var rMsa2Pro6000 = Engine.computeAll(arch('msa2'), PRO6000);
  assertClose(rMsa2Pro6000.meta.ridge_fwd, 562.28, 1e-3, 'RTX PRO 6000 Blackwell FP8 ridge (562.28)');
  assert(rMsa2Pro6000.bwd_train.smem_status === 'SPILL' && rMsa2Pro6000.bwd_train.low_tile_fits_100kib === true, 'RTX PRO 6000 Blackwell 100 KiB SMEM spills (128,64) but fits (64,32)');
  var rMsa2Pro6000Tp8 = Engine.computeAll(arch('msa2', { tp_size: 8 }), PRO6000);
  assert(rMsa2Pro6000Tp8.constraints_check[6].status === 'fail', 'RTX PRO 6000 Blackwell without NVLink fails C7 under TP=8');

  assert(PRO5000.vram_gb === 72 && PRO5000.bw_gbs === 1344 && PRO5000.fp8_tflops === 516.0 && PRO5000.fp4_tflops === 1032.0, 'RTX PRO 5000 Blackwell (72GB) specs verified');
  var rMsa2Pro5000 = Engine.computeAll(arch('msa2'), PRO5000);
  assertClose(rMsa2Pro5000.meta.ridge_fwd, 383.93, 1e-3, 'RTX PRO 5000 Blackwell FP8 ridge (383.93)');
  assert(rMsa2Pro5000.fwd_decode.meets_ridge === true, 'MSA2 (AI 387.5) crosses RTX PRO 5000 FP8 ridge (383.9)');

  assert(PRO4500.vram_gb === 32 && PRO4500.bw_gbs === 896 && PRO4500.fp4_tflops === 811.2 && PRO4500.smem_kib === 100 && PRO4500.has_nvlink === false, 'RTX PRO 4500 Blackwell specs verified');
  var rMsa2Pro4500Fp4 = Engine.computeAll(arch('msa2', { fwd_prec: 'FP4', kv_prec: 'FP4s' }), PRO4500);
  assertClose(rMsa2Pro4500Fp4.meta.ridge_fwd, 905.36, 1e-3, 'RTX PRO 4500 Blackwell FP4 ridge (905.36)');

  // H200 SXM (141GB HBM3e, 4800 GB/s, FP8 ridge 412.3, no native FP4)
  assert(H200.vram_gb === 141 && H200.bw_gbs === 4800 && H200.native_fp4 === false, 'H200 SXM specs verified');
  var rMlaH200 = Engine.computeAll(arch('mla_v3'), H200);
  assertClose(rMlaH200.meta.ridge_fwd, 412.29, 1e-3, 'H200 SXM FP8 ridge (412.29)');
  assert(rMlaH200.fwd_decode.meets_ridge === true, 'MLA V3 crosses H200 SXM FP8 ridge at BS=1');

  // A100 80GB SXM (no native FP8 fallback, intermediate 164 KiB SMEM)
  assert(A100.vram_gb === 80 && A100.bw_gbs === 2039 && A100.native_fp8 === false && A100.smem_kib === 164, 'A100 80GB SXM specs verified');
  var rMsa2A100 = Engine.computeAll(arch('msa2'), A100);
  assert(rMsa2A100.meta.effective_fwd_prec === 'BF16' && rMsa2A100.meta.fwd_prec_fallback === true && rMsa2A100.meta.effective_kv_prec === 'BF16', 'A100 SXM falls back FP8 compute and KV to BF16');
  assertClose(rMsa2A100.meta.ridge_fwd, 153.02, 1e-3, 'A100 SXM BF16 ridge (153.02)');
  assert(rMsa2A100.bwd_train.smem_status === 'SPILL', 'MSA2 (128,64) Bwd spills A100 164 KiB SMEM');

  // AMD Instinct MI300X (64 KiB LDS SMEM wall) & MI355X (160 KiB LDS + native MXFP4)
  assert(MI300X.vram_gb === 192 && MI300X.bw_gbs === 5300 && MI300X.smem_kib === 64 && MI300X.rf_kib === 512 && MI300X.has_nvlink === true && MI300X.native_fp4 === false, 'AMD MI300X specs verified');
  var rMsa2Mi300x = Engine.computeAll(arch('msa2'), MI300X);
  assertClose(rMsa2Mi300x.meta.ridge_fwd, 493.38, 1e-3, 'AMD MI300X FP8 ridge (493.38)');
  assert(rMsa2Mi300x.bwd_train.smem_status === 'SPILL', 'MI300X 64 KiB LDS triggers SMEM spill on MSA2 (128,64)');

  assert(MI355X.vram_gb === 288 && MI355X.bw_gbs === 8000 && MI355X.fp4_tflops === 10066.0 && MI355X.smem_kib === 160 && MI355X.native_fp4 === true, 'AMD MI355X specs verified');
  var rMsa2Mi355xFp4 = Engine.computeAll(arch('msa2', { fwd_prec: 'FP4', kv_prec: 'FP4s' }), MI355X);
  assertClose(rMsa2Mi355xFp4.meta.ridge_fwd, 1258.25, 1e-3, 'AMD MI355X MXFP4 ridge (1258.25)');
  assertClose(rMsa2Mi355xFp4.fwd_decode.sfu_util_cap, 0.875, 1e-4, 'AMD MI355X 2x v_exp SFU holds MSA2 FP4 at 87.5%');

  var trav = Engine.sweepTraversalG(arch('msa2'), H800);
  assert(trav.points.length === 10 && isFinite(trav.g_star_fwd), 'sweepTraversalG returns 10 valid points');

  var diff = Engine.compareConfigs(arch('msa_v1'), H800, arch('msa2'), H800);
  assert(diff.deltas.kv_mem_reduction_x > 5.0 && diff.deltas.decode_ai_ratio > 20.0, 'compareConfigs produces valid A/B deltas');

  // Extreme / malformed input guard (zero NaN/Infinity)
  var edgeRes = Engine.computeAll({ L: -5, H_q: 0, H_kv: 99, d_k: 0, d_v: NaN, N: 0, B: 0, B_k: 0, k: 0 }, { bw_gbs: 0, bf16_tflops: -1 });
  assert(isFinite(edgeRes.fwd_decode.ai_exact) && isFinite(edgeRes.bwd_train.ai_active_total) && isFinite(edgeRes.memory_storage.kv_gib_bin), 'Sanitizes malformed inputs with zero NaN/Infinity');

  // Check zero forbidden full-width Chinese punctuation & short_name length guard
  var forbiddenRe = /[\uFF0C\u3002\uFF1B\uFF1A\uFF08\uFF09\u201C\u201D\u2018\u2019]/;
  var allStrings = [];
  PRESETS.HARDWARE_PRESETS.forEach(function (p) {
    allStrings.push(
      p.name, p.short_name, p.quadrant_label, p.interconnect, p.notes,
      p.arch_gen, p.fa_gen, p.sram_label, p.scale_up_proto, p.envelope_note
    );
    assert(typeof p.short_name === 'string' && p.short_name.length > 0 && p.short_name.length <= 10, 'short_name <= 10 chars for ' + p.id);
  });
  PRESETS.ARCH_PRESETS.forEach(function (p) {
    allStrings.push(p.name, p.short_name, p.badge, p.description);
    assert(typeof p.short_name === 'string' && p.short_name.length > 0 && p.short_name.length <= 12, 'arch short_name <= 12 chars for ' + p.id);
    var rArch = Engine.computeAll(p.config, H800);
    rArch.constraints_check.forEach(function (c) {
      allStrings.push(
        c.name, c.short_name, c.actual_str, c.limit_str, c.margin_str, c.recommendation,
        c.kicker, c.formula, c.formula_latex, c.formula_live_latex, c.bottleneck_cause, c.ref_doc
      );
      if (Array.isArray(c.hw_context)) allStrings = allStrings.concat(c.hw_context);
      if (Array.isArray(c.hw_mitigation)) allStrings = allStrings.concat(c.hw_mitigation);
    });
  });
  matrix.forEach(function (row) {
    row.constraints_check.forEach(function (c) {
      allStrings.push(
        c.name, c.short_name, c.actual_str, c.limit_str, c.margin_str, c.recommendation,
        c.kicker, c.formula, c.formula_latex, c.formula_live_latex, c.bottleneck_cause, c.ref_doc
      );
      if (Array.isArray(c.hw_context)) allStrings = allStrings.concat(c.hw_context);
      if (Array.isArray(c.hw_mitigation)) allStrings = allStrings.concat(c.hw_mitigation);
    });
    if (row.full_result && row.full_result.inference_parallel) {
      var ip = row.full_result.inference_parallel;
      allStrings.push(ip.active.link_label, ip.active.feasible_label, ip.active.verdict_note);
      ip.strategy_matrix.forEach(function (sr) {
        allStrings.push(sr.label, sr.with_scale_up.link_label, sr.with_scale_up.feasible_label, sr.with_scale_up.verdict_note, sr.without_scale_up.link_label, sr.without_scale_up.feasible_label, sr.without_scale_up.verdict_note);
      });
    }
    if (row.full_result && row.full_result.scale_up_compare) {
      var sc = row.full_result.scale_up_compare;
      allStrings.push(sc.active_pair.deltas.verdict, sc.tp_pair.deltas.verdict, sc.cp_pair.deltas.verdict);
    }
  });
  var badStr = allStrings.find(function (s) { return s && forbiddenRe.test(s); });
  assert(!badStr, 'Zero forbidden full-width Chinese punctuation found' + (badStr ? (' -> ' + badStr) : ''));

  // -------------------------------------------------------------------------
  // 9. Microarch Preset Fields (12 New Fields x 24 GPUs + 11 Arch Defaults)
  // -------------------------------------------------------------------------
  PRESETS.HARDWARE_PRESETS.forEach(function (p) {
    var ok = typeof p.arch_gen === 'string' && p.arch_gen.length > 0 &&
      typeof p.fa_gen === 'string' && p.fa_gen.length > 0 &&
      typeof p.tmem_kib === 'number' && p.tmem_kib >= 0 &&
      typeof p.cta2_smem_kib === 'number' && p.cta2_smem_kib >= 0 &&
      typeof p.sfu_texps === 'number' && p.sfu_texps > 0 &&
      typeof p.sram_label === 'string' && p.sram_label.length > 0 &&
      typeof p.has_tma === 'boolean' &&
      typeof p.has_2cta_mma === 'boolean' &&
      typeof p.scale_up_proto === 'string' && p.scale_up_proto.length > 0 &&
      typeof p.scale_up_lat_us === 'number' && p.scale_up_lat_us >= 0 &&
      typeof p.pcie_lat_us === 'number' && p.pcie_lat_us > 0 &&
      typeof p.envelope_note === 'string' && p.envelope_note.length > 0;
    assert(ok, 'All 12 microarch fields populated for ' + p.id);
  });
  PRESETS.ARCH_PRESETS.forEach(function (ap) {
    var cfg = ap.config;
    var ok = typeof cfg.cp_scheme === 'string' &&
      typeof cfg.scale_up_mode === 'string' &&
      typeof cfg.swa_enabled === 'boolean' &&
      typeof cfg.swa_window === 'number' &&
      typeof cfg.swa_layer_ratio === 'number' &&
      typeof cfg.kv_seq_compress === 'number' &&
      typeof cfg.local_swa_window === 'number' &&
      typeof cfg.kv_record_extra_bytes === 'number' &&
      typeof cfg.idx_record_extra_bytes === 'number';
    assert(ok, 'Arch preset ' + ap.id + ' includes cp_scheme, scale_up_mode & all 7 Wave-2 SWA/Compression fields');
  });

  // -------------------------------------------------------------------------
  // 10. Hardware Envelopes, 2D Feasible Polytope & FA Generation (#22 Sec 5)
  // -------------------------------------------------------------------------
  var envH800 = Engine.computeHwEnvelope(arch('msa2'), H800);
  assert(envH800.polytope_2d.empty_set_sep_kv === true && envH800.polytope_2d.sep_1cta.area === 0, 'H800 FP8 Theorem 2.1: Sep-KV 1-CTA is empty set');
  assertClose(envH800.polytope_2d.shared_1cta.area, 4481.1, 0.01, 'H800 FP8 Shared-KV 1-CTA wedge area (~4481)');
  assert(envH800.polytope_2d.current_point.in_1cta_feasible === true, 'MSA2 (256,192) lies inside H800 FP8 1-CTA Shared-KV polytope');
  assert(envH800.fa_kernel.fa_gen === 'FA3' && envH800.fa_kernel.mma_inst === 'wgmma.mma_async', 'H800 maps to FA3 wgmma');

  var envPro6 = Engine.computeHwEnvelope(arch('msa2'), PRO6000);
  var envL40s = Engine.computeHwEnvelope(arch('msa2'), L40S);
  assertClose(envPro6.polytope_2d.shared_low64.area, 4423.7, 0.01, 'RTX PRO 6000 FP8 (64,32) Shared-KV survival wedge (~4424)');
  assertClose(envL40s.polytope_2d.shared_low64.area, 4423.7, 0.01, 'L40S FP8 (64,32) Shared-KV survival wedge (~4424)');
  assert(envPro6.polytope_2d.current_point.in_low64_feasible === true, 'MSA2 (256,192) lies inside 100 KiB survival wedge');

  var envB300Mla = Engine.computeHwEnvelope(arch('mla_v3', { fwd_prec: 'FP4', kv_prec: 'FP4s' }), B300);
  var envB300Dsa = Engine.computeHwEnvelope(arch('dsa_v32', { fwd_prec: 'FP4', kv_prec: 'FP4s' }), B300);
  assert(envB300Mla.onchip.tmem_1cta_kib === 256 && envB300Mla.onchip.cta2_smem_kib === 456 && envB300Mla.onchip.cta2_tmem_kib === 512, 'B300 exposes 256K TMEM + 2-CTA 456K SMEM / 512K TMEM');
  assert(envB300Mla.onchip.bwd_1cta_fits === true && envB300Mla.onchip.bwd_2cta_fits === true, 'B300 MLA V3 Training Unfolded (192,128) fits both 1-CTA and 2-CTA');
  assertClose(envB300Mla.onchip.bwd_2cta_per_sm_smem_kib, 88.0, 1e-4, 'B300 2-CTA MLA V3 Unfolded per-SM SMEM (88 KiB)');
  assertClose(envB300Mla.onchip.bwd_2cta_per_sm_tmem_kib, 104.0, 1e-4, 'B300 2-CTA MLA V3 Unfolded per-SM TMEM (104 KiB)');
  assert(envB300Dsa.onchip.bwd_1cta_fits === false && envB300Dsa.onchip.bwd_2cta_fits === true, 'B300 DSA V3.2 Absorbed (576,512) spills 1-CTA (432>228) yet fits 2-CTA (216<=228, 232<=256)');
  assertClose(envB300Dsa.onchip.bwd_2cta_per_sm_smem_kib, 216.0, 1e-4, 'B300 2-CTA DSA V3.2 Absorbed per-SM SMEM (216 KiB)');
  assertClose(envB300Dsa.onchip.bwd_2cta_per_sm_tmem_kib, 232.0, 1e-4, 'B300 2-CTA DSA V3.2 Absorbed per-SM TMEM (232 KiB)');
  assertClose(envB300Mla.sfu.dk_dv_star_fp4, 800.0, 1e-4, 'B300 NVFP4 SFU balance floor dk_dv_star_fp4 === 800');
  assertClose(envB300Mla.sfu.dk_dv_star_fp8, 240.0, 1e-4, 'B300 FP8 2x SFU balance floor dk_dv_star_fp8 === 240');
  assert(envB300Mla.polytope_2d.shared_2cta.area > 80000, 'B300 2-CTA NVFP4 Shared-KV polytope unlocks wide-head area > 80K');

  var envB200 = Engine.computeHwEnvelope(arch('msa2'), B200);
  assert(envB200.sfu.poly_exp2_applicable === true && envB200.fa_kernel.fa_gen === 'FA4', 'B200 flags FA4 + poly_exp2_applicable');
  var env950 = Engine.computeHwEnvelope(arch('msa2'), A950);
  assert(env950.polytope_2d.empty_set_sep_kv === false, 'Ascend 950DT 256K UB/L1 + R_HW=512 yields non-empty Sep-KV FP8 polytope');

  var dimSweep = Engine.sweepEnvelopeDim(arch('msa2'), B300);
  assert(dimSweep.points.length === 14 && dimSweep.cutoffs.shared_2cta > dimSweep.cutoffs.shared_1cta, 'sweepEnvelopeDim returns 14 calibrated points with valid cutoffs');

  // -------------------------------------------------------------------------
  // 11. Enriched 7-Constraints Showcase Fields (Normal + Malformed Edge Guard)
  // -------------------------------------------------------------------------
  var expectedDirs = ['lower_safer', 'higher_better', 'higher_better', 'higher_better', 'lower_safer', 'lower_safer', 'lower_safer'];
  [rMsa2, rCsa2L4_1, edgeRes].forEach(function (resObj, idx) {
    resObj.constraints_check.forEach(function (c, i) {
      var valid = typeof c.kicker === 'string' && c.kicker.length > 0 &&
        c.direction === expectedDirs[i] &&
        typeof c.util_pct === 'number' && isFinite(c.util_pct) &&
        typeof c.headroom_pct === 'number' && isFinite(c.headroom_pct) &&
        typeof c.formula === 'string' && c.formula.length > 0 &&
        typeof c.bottleneck_cause === 'string' && c.bottleneck_cause.length > 0 &&
        Array.isArray(c.hw_context) && c.hw_context.length >= 3 &&
        Array.isArray(c.hw_mitigation) && c.hw_mitigation.length >= 2 &&
        typeof c.ref_doc === 'string' && c.ref_doc.length > 0;
      assert(valid, 'Enriched constraint C' + (i + 1) + ' fields finite & non-empty (case ' + idx + ')');
    });
  });

  // -------------------------------------------------------------------------
  // 12. Inference Parallelism (TP/CP/Hybrid) & Scale-Up vs PCIe-Only (#23)
  // -------------------------------------------------------------------------
  // Alias reconciliation
  assert(Engine.computeAll(arch('msa2', { scale_up_mode: 'hw_default' }), H800).cfg.scale_up_mode === 'auto', 'scale_up_mode alias hw_default -> auto');
  assert(Engine.computeAll(arch('msa2', { scale_up_mode: 'force_scale_up' }), PRO6000).inference_parallel.effective_has_scale_up === true, 'scale_up_mode alias force_scale_up -> force_on');
  assert(Engine.computeAll(arch('msa2', { scale_up_mode: 'force_pcie_only' }), H800).inference_parallel.effective_has_scale_up === false, 'scale_up_mode alias force_pcie_only -> force_off');

  // TP KV replication + MMA collapse vs CP linear sharding on MSA2 (H_kv=1, H_Ik=1)
  var pMsa2Tp8 = rMsa2Tp8.inference_parallel.active;
  assert(pMsa2Tp8.kv_dup_main === 8 && pMsa2Tp8.kv_dup_idx === 8, 'MSA2 TP=8 replicates Main KV & Indexer KV 8x');
  assertClose(pMsa2Tp8.kv_waste_pct, 87.5, 1e-3, 'MSA2 TP=8 wastes 87.5% cluster KV HBM');
  assert(pMsa2Tp8.g_loc === 16 && pMsa2Tp8.g_collapse_x === 8 && Math.abs(pMsa2Tp8.mma_util_loc - 0.125) < 1e-6, 'MSA2 TP=8 collapses G_local 128->16 and MMA util 100%->12.5%');
  assert(pMsa2Tp8.dec_net_speedup < 1.0 && pMsa2Tp8.d_model_used === 7168 && Math.abs(pMsa2Tp8.pre_net_speedup - 1.93135) < 0.01, 'MSA2@H800 TP=8 (split Q+O vs replicated KV BW) triggers Decode slowdown (<1x) and Prefill 1.931x');

  var pMsa2Cp8 = rMsa2Cp8.inference_parallel.active;
  assert(pMsa2Cp8.kv_dup_main === 1 && pMsa2Cp8.kv_waste_pct === 0, 'MSA2 CP=8 has 0% KV waste');
  assertClose(pMsa2Cp8.kv_per_gpu_gib, 2.2744, 1e-3, 'MSA2 CP=8 linear per-GPU KV (2.274 GiB)');
  assert(pMsa2Cp8.g_loc === 128 && pMsa2Cp8.mma_util_loc === 1.0 && pMsa2Cp8.decode_hbm_bw_agg_gbs === 8 * 3350, 'MSA2 CP=8 preserves G=128 / 100% MMA and aggregates 8x HBM BW');
  assertClose(pMsa2Cp8.pre_net_speedup, 8.0, 0.01, 'MSA2@H800 CP=8 Ring achieves 8.0x Prefill scaling');
  assert(pMsa2Cp8.pre_ring_r_hide > 10.0, 'MSA2@H800 CP=8 Ring fully hides Pass-KV (R_hide > 10)');

  // Hybrid TP=4 x CP=2 on MSA v1 (H_kv=4): zero Main KV dup + 2x CP sharding
  var rV1Hyb = Engine.computeAll(arch('msa_v1', { tp_size: 4, cp_size: 2 }), H800);
  assert(rV1Hyb.inference_parallel.active.kv_dup_main === 1 && rV1Hyb.inference_parallel.active.kv_dup_idx === 4 && rV1Hyb.inference_parallel.active.world_size === 8, 'MSA v1 Hybrid TP=4xCP=2 achieves 1x Main KV dup on 8 GPUs');

  // Scale-Up vs PCIe-Only BW & latency cliffs (B300, H800, RTX PRO 6000)
  var cmpB300 = Engine.computeAll(arch('mla_v3', { cp_size: 8 }), B300).scale_up_compare.cp_pair;
  assertClose(cmpB300.with_scale_up.bw_eff_gbs, 765.0, 1e-3, 'B300 NVLink 5 effective unidir BW (765 GB/s)');
  assertClose(cmpB300.without_scale_up.bw_eff_gbs, 42.0, 1e-3, 'B300 PCIe6-Only P=8 effective BW (42 GB/s)');
  assert(cmpB300.deltas.bw_ratio_x > 18.0 && cmpB300.deltas.latency_ratio_x > 9.0, 'B300 Scale-Up vs PCIe6 exposes >18x BW cliff & >9x latency cliff');
  assert(cmpB300.with_scale_up.n_breakeven < 150000 && cmpB300.without_scale_up.n_breakeven > 900000, 'B300 MLA CP=8 N_breakeven jumps ~114K (NVLink5) -> ~1.0M (PCIe6-Only)');

  var cmpMlaH800 = Engine.computeAll(arch('mla_v3', { cp_size: 8 }), H800).scale_up_compare.cp_pair;
  assert(cmpMlaH800.with_scale_up.n_breakeven > 55000 && cmpMlaH800.with_scale_up.n_breakeven < 85000, 'H800 MLA CP=8 NVLink (scale_up_lat_us=2.8) N_breakeven ~68K');
  assert(cmpMlaH800.without_scale_up.n_breakeven > 400000 && cmpMlaH800.without_scale_up.n_breakeven < 550000, 'H800 MLA CP=8 PCIe5-Only N_breakeven ~477K');
  assert(cmpMlaH800.with_scale_up.dec_net_speedup > 4.5 && cmpMlaH800.without_scale_up.dec_net_speedup < 2.2, 'H800 MLA 1M CP=8 Decode speedup ~5.0x NVLink vs ~1.9x PCIe');

  var rPro6Cmp = Engine.computeAll(arch('msa2'), PRO6000);
  assert(rPro6Cmp.inference_parallel.effective_has_scale_up === false && rPro6Cmp.scale_up_compare.cp_pair.with_scale_up.is_synthetic_scale_up === true, 'RTX PRO 6000 defaults to PCIe-Only and tags synthetic Scale-Up reference');
  assert(rPro6Cmp.scale_up_compare.tp_pair.without_scale_up.dec_net_speedup < 0.25 && rPro6Cmp.scale_up_compare.tp_pair.without_scale_up.feasible_status === 'fail' && rPro6Cmp.scale_up_compare.tp_pair.without_scale_up.pre_comm_overhead_pct > 70.0 && rPro6Cmp.scale_up_compare.tp_pair.without_scale_up.pre_net_speedup < 1.0, 'RTX PRO 6000 MSA2 TP=8 PCIe-Only collapses Decode <0.25x & Prefill >70% comm wall (<1.0x)');

  // CSA2 32H layer_topology has 4 full-scan layers -> finite (multi-M) N_breakeven, DP still beats CP at 1M
  var rCsa2Cp8L4 = Engine.computeAll(arch('csa2', { cp_size: 8 }), L4);
  assert(isFinite(rCsa2Cp8L4.inference_parallel.active.n_breakeven) && rCsa2Cp8L4.inference_parallel.active.n_breakeven > 1048576, 'CSA2 32H full-backbone CP=8 has finite multi-M N_breakeven (DP still wins at 1M)');

  // MSA v1 Ring CP=8 (with Forward KV-Outer O/LSE HBM traffic) vs MagiSparse (-68.7% causal pruning)
  var rV1RingFull = Engine.computeAll(arch('msa_v1', { cp_size: 8, cp_scheme: 'ring_splitkv' }), H800);
  var rV1Ring = rV1RingFull.inference_parallel.active;
  var rV1Magi = Engine.computeAll(arch('msa_v1', { cp_size: 8, cp_scheme: 'magisparse' }), H800).inference_parallel.active;
  assert(rV1Ring.pre_ring_r_hide > 2.5 && isFinite(rV1Ring.n_hide) && rV1RingFull.scale_up_compare.active_pair.without_scale_up.pre_ring_r_hide < 1.0, 'MSA v1 Ring CP=8 hides on NVLink under KV-Outer O/LSE HBM traffic yet stays unhidden on PCIe-Only');
  assert(rV1Magi.pre_ring_r_hide > 3.1 * rV1Ring.pre_ring_r_hide && isFinite(rV1Magi.n_hide), 'MSA v1 MagiSparse CP=8 (-68.7% causal pruning) boosts R_hide by >3.1x over Ring');

  // Ulysses feasibility (H_q_loc >= cp) & H_kv=1 KV replication penalty
  var rMsa2Uly = Engine.computeAll(arch('msa2', { cp_size: 8, cp_scheme: 'ulysses' }), H800);
  var rMsa2Uly128K = Engine.computeAll(arch('msa2', { N: 131072, cp_size: 8, cp_scheme: 'ulysses' }), H800);
  assert(rMsa2Uly.inference_parallel.active.kv_dup_ulysses === 8 && rMsa2Uly.inference_parallel.active.ulysses_decode_fallback === true, 'MSA2 CP-Ulysses=8 triggers 8x KV dup in All-to-All and Decode fallback');
  assert(rMsa2Uly.scale_up_compare.active_pair.without_scale_up.pre_comm_overhead_pct > 70.0 && rMsa2Uly.scale_up_compare.active_pair.without_scale_up.pre_net_speedup < 1.0 && rMsa2Uly128K.scale_up_compare.active_pair.without_scale_up.pre_net_speedup < 1.0, 'MSA2 CP-Ulysses=8 on PCIe-Only hits >70% comm wall (73.0%) & <1.0x slowdown @ 1M (0.861x) & 128K');

  var rUlyInfeas = Engine.computeAll(arch('gqa_8', { tp_size: 8, cp_size: 16, cp_scheme: 'ulysses' }), H800);
  assert(rUlyInfeas.inference_parallel.active.ulysses_prefill_feasible === false && rUlyInfeas.inference_parallel.active.feasible_status === 'fail' && rUlyInfeas.constraints_check[6].status === 'fail', 'Ulysses flags infeasible & fails C7 when H_q_loc < CP (8 < 16)');

  // Sweep Parallelism APIs + Canonical EvalPoint key check
  var swParCtx = Engine.sweepParallelContext(arch('mla_v3'), H800);
  assert(swParCtx.p_ref === 8 && swParCtx.points.length === 9 && isFinite(swParCtx.n_breakeven_su) && swParCtx.n_breakeven_pcie > swParCtx.n_breakeven_su, 'sweepParallelContext returns 9 calibrated 4K..2M points with valid N_breakeven');

  var swParDeg = Engine.sweepParallelism(arch('mla_v3'), H800);
  assert(swParDeg.points.length === 5 && swParDeg.points[4].P === 16 && swParDeg.points[4].cp_ring_su.kv_per_gpu_gib < swParDeg.points[0].cp_ring_su.kv_per_gpu_gib / 15.9, 'sweepParallelism sweeps P=[1,2,4,8,16] with exact 1/P CP KV sharding');

  var canonicalEvalKeys = [
    'tp', 'cp', 'world_size', 'cp_scheme', 'use_scale_up', 'link_label', 'is_synthetic_scale_up',
    'bw_eff_gbs', 'bw_eff_a2a_gbs', 'alpha_ar_us', 'alpha_p2p_us', 'alpha_a2a_us',
    'kv_dup_main', 'kv_dup_idx', 'kv_dup_ulysses', 'kv_per_gpu_gib', 'kv_cluster_gib', 'kv_cluster_hbm_gib', 'kv_waste_pct', 'kv_overhead_pct',
    'weight_shard_factor', 'bs_max_per_gpu', 'h_q_loc', 'h_kv_loc', 'g_loc', 'g_collapse_x', 'ai_dec_loc', 'mma_util_loc',
    'decode_hbm_bw_agg_gbs', 'dec_local_layer_us', 'dec_comm_lat_layer_us', 'dec_comm_bw_layer_us', 'dec_comm_layer_us',
    'dec_comm_share_pct', 'dec_total_model_ms', 'dec_net_speedup', 'dec_comm_regime', 'n_breakeven',
    'idx_kv_per_gpu_gib', 'idx_comm_topk_us', 'idx_lookahead_ok', 'pre_local_layer_ms', 'pre_comm_lat_ms', 'pre_comm_bw_ms',
    'pre_comm_layer_ms', 'pre_ring_r_hide', 'pre_ring_r_hide_step', 'n_hide', 'pre_net_speedup',
    'ulysses_prefill_feasible', 'ulysses_decode_fallback', 'ulysses_idx_head_short',
    'feasible_status', 'feasible_label', 'verdict_note'
  ];
  var missingEvalKeys = canonicalEvalKeys.filter(function (k) { return !(k in pMsa2Cp8); });
  assert(missingEvalKeys.length === 0, 'EvalPoint implements all 55 canonical keys' + (missingEvalKeys.length ? (' missing: ' + missingEvalKeys.join(',')) : ''));

  // -------------------------------------------------------------------------
  // 13. Wave-2 New Attention Paradigms (SWA, DSA, V4 CSA, V4 HCA) & Dual-KV Sweep
  // -------------------------------------------------------------------------
  // 13a. SWA Hybrid (3:1) & Pure SWA + Adjustable W up to 8192 + Clamping
  var rSwa4K = Engine.computeAll(arch('swa_hybrid', { N: 4096 }), H800);
  var rSwa128K = Engine.computeAll(arch('swa_hybrid', { N: 131072 }), H800);
  var rSwa1M = Engine.computeAll(arch('swa_hybrid'), H800);
  assertClose(rSwa4K.memory_storage.kv_gib_bin, 0.53125, 1e-4, 'SWA Hybrid 3:1 @ 4K matches GQA-8 (0.53125 GiB)');
  assertClose(rSwa128K.memory_storage.kv_gib_swa_single, 0.3984375, 1e-4, 'SWA Hybrid 3:1 @ 128K flat SWA KV (0.3984 GiB)');
  assertClose(rSwa128K.memory_storage.kv_gib_global_single, 4.25, 1e-4, 'SWA Hybrid 3:1 @ 128K Full-layer KV (4.25 GiB)');
  assertClose(rSwa128K.memory_storage.kv_gib_bin, 4.6484375, 1e-4, 'SWA Hybrid 3:1 @ 128K total KV (4.6484 GiB)');
  assertClose(rSwa128K.fwd_prefill.pflops_total, 5.6683, 1e-3, 'SWA Hybrid 3:1 @ 128K Prefill (5.668 PFLOPs)');
  assertClose(rSwa128K.fwd_prefill.speedup_vs_dense_flops, 3.377, 2e-3, 'SWA Hybrid 3:1 @ 128K speedup (3.38x)');
  assertClose(rSwa1M.memory_storage.kv_gib_bin, 34.3984375, 1e-4, 'SWA Hybrid 3:1 @ 1M total KV (34.3984 GiB)');
  assertClose(rSwa1M.fwd_prefill.pflops_total, 313.408, 1e-3, 'SWA Hybrid 3:1 @ 1M Prefill (313.41 PFLOPs)');
  assertClose(rSwa1M.fwd_prefill.speedup_vs_dense_flops, 3.909, 2e-3, 'SWA Hybrid 3:1 @ 1M speedup (3.91x)');
  assertClose(rSwa1M.fwd_prefill.asymptotic_prefill_cap, 4.0, 1e-4, 'SWA Hybrid 3:1 asymptotic Prefill cap (4.0x)');

  var rSwaPure1M = Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0 }), H800);
  var rSwaPure2M = Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, N: 2097152 }), H800);
  assertClose(rSwaPure1M.memory_storage.kv_gib_bin, 0.53125, 1e-4, 'Pure SWA @ 1M flat O(W) KV (0.53125 GiB)');
  assertClose(rSwaPure2M.memory_storage.kv_gib_bin, 0.53125, 1e-4, 'Pure SWA @ 2M stays flat O(W) KV (0.53125 GiB)');
  assertClose(rSwaPure1M.fwd_prefill.pflops_total, 9.5515, 1e-3, 'Pure SWA @ 1M Prefill (9.551 PFLOPs)');
  assertClose(rSwaPure1M.fwd_prefill.speedup_vs_dense_flops, 128.25, 2e-3, 'Pure SWA @ 1M speedup (128.25x)');
  assert(rSwaPure1M.fwd_prefill.asymptotic_prefill_cap === Infinity && rSwaPure1M.constraints_check[5].status === 'pass', 'Pure SWA has unbounded Prefill cap & passes C6');
  assert(Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, cp_size: 8 }), H800).inference_parallel.active.n_breakeven === Infinity, 'Pure SWA CP=8 has infinite Decode N_breakeven');

  // Adjustable SWA window up to 8192 & clamping > 8192 (#59)
  var rSwa8kHyb = Engine.computeAll(arch('swa_hybrid', { swa_window: 8192 }), H800);
  var rSwa8kPure = Engine.computeAll(arch('swa_hybrid', { swa_window: 8192, swa_layer_ratio: 1.0 }), H800);
  var rSwaClamp = Engine.computeAll(arch('swa_hybrid', { swa_window: 16384, local_swa_window: 16384 }), H800);
  assertClose(rSwa8kHyb.memory_storage.kv_gib_swa_single, 0.796875, 1e-4, 'SWA Hybrid 3:1 W=8192 SWA KV (0.796875 GiB)');
  assertClose(rSwa8kPure.memory_storage.kv_gib_swa_single, 1.0625, 1e-4, 'Pure SWA W=8192 SWA KV (1.0625 GiB)');
  assert(rSwaClamp.cfg.swa_window === 8192 && rSwaClamp.cfg.local_swa_window === 8192, 'swa_window and local_swa_window clamp >8192 to 8192');

  // 13b. DSA (DeepSeek-V3.2 61L MLA + B_k=1 Top-2048 + 64H FP8 ReLU Indexer)
  var rDsa128K = Engine.computeAll(arch('dsa_v32', { N: 131072 }), H800);
  var rDsa1M = Engine.computeAll(arch('dsa_v32'), H800);
  var rDsaB300 = Engine.computeAll(arch('dsa_v32'), B300);
  assertClose(rDsa1M.memory_storage.bytes_per_tok_model, 48068, 1e-4, 'DSA V3.2 B/tok (61*(656+132)=48068)');
  assertClose(rDsa128K.memory_storage.kv_gib_bin, 5.86768, 1e-3, 'DSA V3.2 128K KV (5.868 GiB)');
  assertClose(rDsa1M.memory_storage.kv_gib_bin, 46.94141, 1e-3, 'DSA V3.2 1M KV (46.941 GiB)');
  assertClose(rDsa1M.fwd_decode.ai_exact, 368.42, 1e-3, 'DSA V3.2 Decode AI_exact (368.42)');
  assertClose(rDsa1M.fwd_decode.ai_asym, 424.59, 1e-3, 'DSA V3.2 Decode AI_asym (424.59)');
  assertClose(rDsa1M.indexer.idx_bw_share_decode_pct, 98.91, 2e-3, 'DSA V3.2 1M Indexer Decode BW share (98.91%)');
  assertClose(rDsa128K.fwd_prefill.pflops_total, 13.110, 1e-3, 'DSA V3.2 128K Prefill (13.110 PFLOPs exact causal tokenCapEdges)');
  assertClose(rDsa128K.fwd_prefill.idx_share_pct, 65.48, 2e-3, 'DSA V3.2 128K Indexer Prefill share (65.48%)');
  assertClose(rDsa128K.fwd_prefill.speedup_vs_dense_flops, 3.274, 2e-3, 'DSA V3.2 128K Prefill speedup vs dense MLA (3.274x)');
  assertClose(rDsa1M.fwd_prefill.pflops_total, 585.925, 1e-3, 'DSA V3.2 1M Prefill (585.925 PFLOPs)');
  assertClose(rDsa1M.fwd_prefill.idx_share_pct, 93.77, 2e-3, 'DSA V3.2 1M Indexer Prefill share (93.77%)');
  assertClose(rDsa1M.fwd_prefill.asymptotic_prefill_cap, 5.0, 1e-4, 'DSA V3.2 asymptotic Prefill cap (5.0x)');
  assert(rDsa1M.memory_storage.block_bytes === 656 && rDsa1M.indexer.blocks_total === 1048576 && rDsa1M.indexer.packed_32bit_ok === false, 'DSA V3.2 B_k=1 block=656 B & 20-bit TopK overflow @ 1M');
  assertClose(rDsa1M.memory_storage.ssd_raf, 6.2439, 1e-3, 'DSA V3.2 B_k=1 SSD 4 KiB RAF (6.244x)');
  assert(rDsa1M.bwd_train.effective_traversal === 'Q-Outer' && rDsa1M.bwd_train.o_buf_active_gib === 0.0, 'DSA V3.2 MQA-mode absorbed sparse Bwd uses Q-Outer with 0 O_buf');
  assertClose(rDsa1M.bwd_train.smem.smem_tight_kib, 432.0, 1e-4, 'DSA V3.2 Bwd SMEM tight (432 KiB 1-CTA SPILL)');
  assert(rDsaB300.hw_envelope.onchip.bwd_1cta_fits === false && rDsaB300.hw_envelope.onchip.bwd_2cta_fits === true, 'DSA V3.2 spills 1-CTA but fits B300 2-CTA (216K/232K)');

  // 13c. DeepSeek-V4 CSA (m=4 Shared-KV d=512 VO-RoPE + MXFP4 Idx + 128-tok SWA)
  var rV4Csa128K = Engine.computeAll(arch('v4_csa', { N: 131072 }), H800);
  var rV4Csa1M = Engine.computeAll(arch('v4_csa'), H800);
  var rV4CsaB300 = Engine.computeAll(arch('v4_csa'), B300);
  assertClose(rV4Csa1M.memory_storage.bytes_per_tok_global, 9943, 1e-4, 'V4 CSA 61L global B/tok (61*163=9943)');
  assertClose(rV4Csa128K.memory_storage.kv_gib_bin, 1.2180, 1e-3, 'V4 CSA 61L 128K KV (1.218 GiB)');
  assertClose(rV4Csa1M.memory_storage.kv_gib_bin, 9.7142, 1e-3, 'V4 CSA 61L 1M KV (9.714 GiB)');
  assertClose(rV4Csa1M.memory_storage.kv_gib_swa_single, 0.004248, 2e-3, 'V4 CSA 61L local SWA KV (4.35 MiB)');
  assertClose(rV4Csa1M.fwd_decode.ai_exact, 347.36, 1e-3, 'V4 CSA Decode AI_exact @ T=1152 (347.36)');
  assertClose(rV4Csa1M.fwd_decode.ai_asym, 448.88, 1e-3, 'V4 CSA Decode AI_asym (448.88)');
  assertClose(rV4Csa1M.fwd_prefill.pflops_total, 156.676, 1e-3, 'V4 CSA 61L 1M Prefill (156.676 PFLOPs)');
  assertClose(rV4Csa1M.fwd_prefill.idx_share_pct, 87.67, 2e-3, 'V4 CSA 1M Indexer Prefill share (87.67%)');
  assertClose(rV4Csa1M.fwd_prefill.asymptotic_prefill_cap, 64.0, 1e-4, 'V4 CSA asymptotic Prefill cap (64.0x)');
  assert(rV4Csa128K.indexer.blocks_total === 32768 && rV4Csa128K.indexer.packed_32bit_ok === true, 'V4 CSA 128K compressed entries (32768) fit 32-bit TopK');
  assert(rV4Csa1M.indexer.blocks_total === 262144 && rV4Csa1M.indexer.packed_32bit_ok === false, 'V4 CSA 1M compressed entries (262144) overflow 16-bit TopK');
  assertClose(rV4Csa1M.memory_storage.ssd_raf, 7.0137, 1e-3, 'V4 CSA B_k=1 (584 B) SSD RAF (7.014x)');
  assertClose(rV4Csa1M.bwd_train.smem.smem_tight_kib, 400.0, 1e-4, 'V4 CSA (512,512) Shared-KV Bwd SMEM tight (400 KiB)');
  assertClose(rV4Csa1M.bwd_train.smem_low_tile.smem_tight_kib, 196.0, 1e-4, 'V4 CSA (64,32) low-tile SMEM (196 KiB)');
  assert(rV4Csa1M.bwd_train.vo_rope_analysis.status === 'fail' && rV4CsaB300.hw_envelope.onchip.bwd_2cta_fits === true, 'V4 CSA flags VO-RoPE & unlocks B300 2-CTA (200K/208K)');

  // 13d. DeepSeek-V4 HCA (m'=128 Heavily Compressed Dense + Zero Indexer)
  var rV4Hca128K = Engine.computeAll(arch('v4_hca', { N: 131072 }), H800);
  var rV4Hca1M = Engine.computeAll(arch('v4_hca'), H800);
  assertClose(rV4Hca1M.memory_storage.bytes_per_tok_global, 278.3125, 1e-4, 'V4 HCA 61L global B/tok (61*4.5625=278.3125)');
  assertClose(rV4Hca128K.memory_storage.kv_gib_bin, 0.03822, 1e-3, 'V4 HCA 61L 128K KV (0.03822 GiB)');
  assertClose(rV4Hca1M.memory_storage.kv_gib_bin, 0.27604, 1e-3, 'V4 HCA 61L 1M KV (0.27604 GiB)');
  assert(rV4Hca1M.memory_storage.bs_max_vram === 57, 'V4 HCA 61L 1M B_max @ 16 GiB === 57');
  assertClose(rV4Hca128K.fwd_decode.ai_exact, 347.36, 1e-3, 'V4 HCA 128K Decode AI (347.36 @ T=1152)');
  assertClose(rV4Hca1M.fwd_decode.ai_exact, 431.42, 1e-3, 'V4 HCA 1M Decode AI (431.42 @ T=8320)');
  assertClose(rV4Hca1M.meta.T_active, 8320, 1e-4, 'V4 HCA 1M active entries (8192 global + 128 SWA = 8320)');
  assertClose(rV4Hca1M.fwd_prefill.pflops_total, 70.826, 1e-3, 'V4 HCA 61L 1M Prefill (70.826 PFLOPs, zero indexer)');
  assert(rV4Hca1M.fwd_prefill.idx_share_pct === 0 && rV4Hca1M.constraints_check[5].status === 'warn' && rV4Hca128K.constraints_check[5].status === 'pass', 'V4 HCA zero indexer, passes C6 @ 128K, warns @ 1M');
  assertClose(rV4Hca1M.fwd_prefill.speedup_vs_dense_flops, 124.12, 2e-3, 'V4 HCA 1M Prefill speedup (124.1x)');
  assertClose(rV4Hca1M.fwd_prefill.asymptotic_prefill_cap, 128.0, 1e-4, 'V4 HCA asymptotic Prefill cap (128.0x)');

  // 13e. Exact DeepSeek-V4-Pro (30 CSA + 31 HCA) & V4-Flash (21 CSA + 20 HCA) Compositions (update.md Sec 7.4)
  var v4ProCsa = Engine.computeAll(arch('v4_csa', { L: 30 }), H800);
  var v4ProHca = Engine.computeAll(arch('v4_hca', { L: 31 }), H800);
  assertClose(v4ProCsa.memory_storage.kv_gib_bin + v4ProHca.memory_storage.kv_gib_bin, 4.91776, 1e-3, 'V4-Pro 30 CSA + 31 HCA 1M KV (4.918 GiB)');
  assertClose(v4ProCsa.memory_storage.bytes_per_tok_global + v4ProHca.memory_storage.bytes_per_tok_global, 5031.4375, 1e-4, 'V4-Pro 30 CSA + 31 HCA global B/tok (5031.4375)');
  var v4FlCsa = Engine.computeAll(arch('v4_csa', { L: 21, k: 512 }), H800);
  var v4FlHca = Engine.computeAll(arch('v4_hca', { L: 20 }), H800);
  assertClose(v4FlCsa.memory_storage.kv_gib_global_single + v4FlHca.memory_storage.kv_gib_global_single, 3.43188, 1e-3, 'V4-Flash 21 CSA + 20 HCA 1M global KV (3.432 GiB)');
  assertClose(v4FlCsa.memory_storage.bytes_per_tok_global + v4FlHca.memory_storage.bytes_per_tok_global, 3514.25, 1e-4, 'V4-Flash 21 CSA + 20 HCA global B/tok (3514.25)');

  // 13f. sweepContext Dual-KV (MFlashKV) & SWA O(W) Plateau Fields
  assertClose(sweep[6].kv_gib_full, 18.1953125, 1e-4, 'sweepContext MSA2 1M kv_gib_full (18.195 GiB)');
  assertClose(sweep[6].kv_gib_resident, 2.2109375, 1e-3, 'sweepContext MSA2 1M kv_gib_resident (2.211 GiB)');
  assertClose(sweep[6].kv_gib, sweep[6].kv_gib_resident, 1e-6, 'sweepContext MSA2 kv_gib tracks active resident HBM');
  var sweepSwa = Engine.sweepContext(arch('swa_hybrid'), H800);
  assertClose(sweepSwa[0].kv_gib_swa, 0.3984375, 1e-4, 'sweepContext SWA 4K kv_gib_swa (0.3984 GiB)');
  assertClose(sweepSwa[6].kv_gib_swa, 0.3984375, 1e-4, 'sweepContext SWA 1M kv_gib_swa stays flat (0.3984 GiB)');
  assertClose(sweepSwa[6].kv_gib_global, 34.0, 1e-4, 'sweepContext SWA 1M kv_gib_global (34.0 GiB)');

  // -------------------------------------------------------------------------
  // 14. Flagship NVL72 / Rubin Presets Regression (Vera Rubin, Rubin, GB300, GB200)
  // -------------------------------------------------------------------------
  var VERA = hw('vera_rubin_nvl72');
  var RUBIN = hw('rubin_sxm');
  var GB300 = hw('gb300_nvl72');
  var GB200 = hw('gb200_nvl72');

  // 14a. NVIDIA Vera Rubin NVL72 (sm_107, 288G HBM4, 19.2 TB/s, 328K SMEM + 288K TMEM, NVLink 6)
  assert(
    VERA.vram_gb === 288 && VERA.bw_gbs === 19200 &&
    VERA.bf16_tflops === 4000 && VERA.fp8_tflops === 17500 && VERA.fp4_tflops === 35000 &&
    VERA.smem_kib === 328 && VERA.tmem_kib === 288 && VERA.cta2_smem_kib === 656 &&
    VERA.nvlink_gbs === 3000 && VERA.fa_gen === 'FA4+',
    'Vera Rubin NVL72 core dense specs & sm_107 on-chip envelope verified'
  );
  var rMsa2Vera = Engine.computeAll(arch('msa2'), VERA);
  var rMsa2VeraFp4 = Engine.computeAll(arch('msa2', { fwd_prec: 'FP4', kv_prec: 'FP4s' }), VERA);
  var rMsa2VeraSep = Engine.computeAll(arch('msa2', { shared_kv: false }), VERA);
  var rMsa2VeraCp8 = Engine.computeAll(arch('msa2', { cp_size: 8 }), VERA);
  var envVera = rMsa2Vera.hw_envelope;
  assertClose(rMsa2Vera.meta.ridge_fwd, 911.4583, 1e-3, 'Vera Rubin NVL72 FP8 Roofline ridge (911.46)');
  assertClose(rMsa2VeraFp4.meta.ridge_fwd, 1822.9167, 1e-3, 'Vera Rubin NVL72 NVFP4 Roofline ridge (1822.92)');
  assertClose(rMsa2VeraFp4.fwd_decode.sfu_util_cap, 0.4375, 1e-4, 'Vera Rubin NVFP4 SFU cap on MSA2 (896/2048 = 43.75%)');
  assert(envVera.fa_kernel.fa_gen === 'FA4+' && envVera.fa_kernel.mma_inst === 'tcgen05+ UMMA (sm_107)', 'Vera Rubin resolves FA4+ & tcgen05+ UMMA (sm_107)');
  assert(envVera.operating_bounds.recommended_tile.mode_label.indexOf('FA4+') === 0, 'Vera Rubin recommended tile uses dynamic FA4+ label');
  assert(envVera.onchip.acc_store_1cta_kib === 288 && envVera.onchip.cta2_tmem_kib === 576, 'Vera Rubin on-chip TMEM 288K / 2-CTA 576K');
  assert(envVera.polytope_2d.empty_set_sep_kv === false && envVera.polytope_2d.sep_1cta.area > 30000, 'Vera Rubin 328K SMEM breaks Theorem 2.1 Sep-KV empty-set at r_hw_fp8=1024');
  assert(envVera.sfu.poly_exp2_applicable === true, 'Vera Rubin enables FA4+ poly exp2 guidance at r_hw_fp8=1024');
  assert(rMsa2VeraSep.bwd_train.smem_status === 'PASS' && rMsa2VeraSep.bwd_train.rf_headroom_kib > 0, 'Vera Rubin 328K SMEM + 288K TMEM fits MSA2 Sep-KV (256,192) 1-CTA without false RF spill');
  assertClose(rMsa2VeraCp8.inference_parallel.active.bw_eff_gbs, 1275.0, 1e-3, 'Vera Rubin NVLink 6 CP=8 effective unidirectional BW (1275.0 GB/s)');
  assertClose(rMsa2VeraCp8.inference_parallel.active.alpha_ar_us, 5.325, 1e-3, 'Vera Rubin NVLink 6 CP=8 AllReduce latency (5.325 us from scale_up_lat_us=1.5)');
  assertClose(rMsa2VeraCp8.inference_parallel.active.alpha_p2p_us, 1.5, 1e-3, 'Vera Rubin NVLink 6 P2P latency (1.5 us from scale_up_lat_us)');
  assert(rMsa2VeraCp8.inference_parallel.active.link_label.indexOf('NVLink 6') >= 0, 'Vera Rubin CP=8 reports NVLink 6 link label');

  // 14b. NVIDIA Rubin (HGX NVL8) (sm_107, 252G HBM4, 16.25 TB/s, NVLink 6 NVL8)
  assert(
    RUBIN.vram_gb === 252 && RUBIN.bw_gbs === 16250 &&
    RUBIN.bf16_tflops === 3850 && RUBIN.fp8_tflops === 16250 && RUBIN.fp4_tflops === 33750 &&
    RUBIN.nvlink_gbs === 3000 && RUBIN.fa_gen === 'FA4+',
    'Rubin HGX NVL8 core dense specs verified'
  );
  var rMsa2Rubin = Engine.computeAll(arch('msa2'), RUBIN);
  var rMsa2RubinFp4 = Engine.computeAll(arch('msa2', { fwd_prec: 'FP4', kv_prec: 'FP4s' }), RUBIN);
  assertClose(rMsa2Rubin.meta.ridge_fwd, 1000.0, 1e-3, 'Rubin HGX NVL8 FP8 Roofline ridge (1000.0)');
  assertClose(rMsa2RubinFp4.meta.ridge_fwd, 2076.9231, 1e-3, 'Rubin HGX NVL8 NVFP4 Roofline ridge (2076.92)');
  assert(rMsa2Rubin.hw_envelope.fa_kernel.mma_inst === 'tcgen05+ UMMA (sm_107)' && rMsa2Rubin.hw_envelope.polytope_2d.empty_set_sep_kv === false, 'Rubin HGX NVL8 shares sm_107 UMMA & non-empty Sep-KV polytope');

  // 14c. NVIDIA GB300 NVL72 (sm_103a 1400W, 288G HBM3e, 2.5/5/15 PF dense, 2x SFU 11.9 TExp/s)
  assert(
    GB300.vram_gb === 288 && GB300.bw_gbs === 8000 &&
    GB300.bf16_tflops === 2500 && GB300.fp8_tflops === 5000 && GB300.fp4_tflops === 15000 &&
    GB300.r_hw_fp4 === 1440 && GB300.sfu_texps === 11.9 && GB300.nvlink_gbs === 1800,
    'GB300 NVL72 core dense specs & 1400W 2x SFU verified'
  );
  var rMsa2Gb300 = Engine.computeAll(arch('msa2'), GB300);
  var rMsa2Gb300Fp4 = Engine.computeAll(arch('msa2', { fwd_prec: 'FP4', kv_prec: 'FP4s' }), GB300);
  var rGqaGb300 = Engine.computeAll(arch('gqa_8'), GB300);
  assertClose(rMsa2Gb300.meta.ridge_fwd, 625.0, 1e-3, 'GB300 NVL72 FP8 Roofline ridge (625.0)');
  assertClose(rMsa2Gb300Fp4.meta.ridge_fwd, 1875.0, 1e-3, 'GB300 NVL72 NVFP4 Roofline ridge (1875.0)');
  assertClose(rGqaGb300.fwd_decode.sfu_util_cap, 1.0, 1e-4, 'GB300 NVL72 2x SFU unlocks 100% FP8 SFU cap for GQA-8');
  assertClose(rMsa2Gb300Fp4.fwd_decode.sfu_util_cap, 896 / 1440, 1e-4, 'GB300 NVL72 NVFP4 SFU cap on MSA2 (896/1440 = 62.22%)');

  // 14d. NVIDIA GB200 NVL72 (sm_100 1200W, 192G HBM3e, 2.5/5/10 PF dense, 1x SFU 5.5 TExp/s)
  assert(
    GB200.vram_gb === 192 && GB200.bw_gbs === 8000 &&
    GB200.bf16_tflops === 2500 && GB200.fp8_tflops === 5000 && GB200.fp4_tflops === 10000 &&
    GB200.r_hw_fp8 === 1024 && GB200.pcie_gbs === 50 && GB200.sfu_texps === 5.5,
    'GB200 NVL72 core dense specs verified'
  );
  var rMsa2Gb200 = Engine.computeAll(arch('msa2'), GB200);
  var rMsa2Gb200Fp4 = Engine.computeAll(arch('msa2', { fwd_prec: 'FP4', kv_prec: 'FP4s' }), GB200);
  assertClose(rMsa2Gb200.meta.ridge_fwd, 625.0, 1e-3, 'GB200 NVL72 FP8 Roofline ridge (625.0)');
  assertClose(rMsa2Gb200Fp4.meta.ridge_fwd, 1250.0, 1e-3, 'GB200 NVL72 NVFP4 Roofline ridge (1250.0)');
  assertClose(rMsa2Gb200.fwd_decode.sfu_util_cap, 0.875, 1e-4, 'GB200 NVL72 FP8 SFU cap on MSA2 (896/1024 = 87.5%)');
  assert(rMsa2Gb200.hw_envelope.sfu.poly_exp2_applicable === true && rMsa2Gb200.hw_envelope.polytope_2d.empty_set_sep_kv === true, 'GB200 NVL72 preserves Blackwell Theorem 2.1 Sep-KV empty-set & poly exp2 guidance');

  // -------------------------------------------------------------------------
  // 15. Offline LaTeX (KaTeX 0.16.11 + MathML Core Fallback) Verification
  // -------------------------------------------------------------------------
  assert(katexLib && typeof katexLib.renderToString === 'function', 'Vendored KaTeX 0.16.11 loaded with renderToString');
  assert(Latex && Latex.isKatexAvailable() === true, 'AttnCodesign.Latex loaded and detects vendored KaTeX');

  // 15a. Strict KaTeX (throwOnError: true) across Engine C1..C7 (11 arch x 5 GPUs + edge branches)
  var latexGpuIds = ['vera_rubin_nvl72', 'b300_sxm', 'h800_sxm', 'rtx_pro_6000_bw', 'l4_pcie'];
  var latexCases = [];
  PRESETS.ARCH_PRESETS.forEach(function (ap) {
    latexGpuIds.forEach(function (gid) {
      latexCases.push({ label: ap.id + '@' + gid, res: Engine.computeAll(ap.config, hw(gid)) });
    });
  });
  latexCases.push(
    { label: 'msa2_offload_off@h800', res: Engine.computeAll(arch('msa2', { ssd_offload: false }), H800) },
    { label: 'msa2_tp8@h800', res: Engine.computeAll(arch('msa2', { tp_size: 8 }), H800) },
    { label: 'msa2_tp8@pro6000', res: Engine.computeAll(arch('msa2', { tp_size: 8 }), PRO6000) },
    { label: 'msa2_cp8@vera', res: Engine.computeAll(arch('msa2', { cp_size: 8 }), VERA) },
    { label: 'msa2_hyb2x4@b300', res: Engine.computeAll(arch('msa2', { tp_size: 2, cp_size: 4 }), B300) },
    { label: 'swa_pure_8k@h800', res: Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, swa_window: 8192 }), H800) },
    { label: 'msa2_2M_overflow@h800', res: Engine.computeAll(arch('msa2', { N: 2097152 }), H800) },
    { label: 'malformed_edge', res: edgeRes }
  );

  var engTexTotal = 0;
  var engTexErrors = [];
  var engAsciiIntact = true;
  latexCases.forEach(function (tc) {
    tc.res.constraints_check.forEach(function (c) {
      if (typeof c.formula !== 'string' || c.formula.length === 0 || c.formula.indexOf('\\') >= 0) {
        engAsciiIntact = false;
      }
      [
        { key: 'formula_latex', val: c.formula_latex, disp: true },
        { key: 'formula_live_latex', val: c.formula_live_latex, disp: false }
      ].forEach(function (item) {
        engTexTotal++;
        var t = item.val;
        if (typeof t !== 'string' || t.length === 0) {
          engTexErrors.push(tc.label + ' ' + c.id + '.' + item.key + ': empty');
          return;
        }
        if (t.indexOf('$') >= 0 || t.indexOf('NaN') >= 0 || t.indexOf('Infinity') >= 0 || forbiddenRe.test(t)) {
          engTexErrors.push(tc.label + ' ' + c.id + '.' + item.key + ': invalid token in ' + t);
          return;
        }
        try {
          var out = katexLib.renderToString(t, { displayMode: item.disp, throwOnError: true, strict: 'ignore' });
          if (out.indexOf('katex') < 0) {
            engTexErrors.push(tc.label + ' ' + c.id + '.' + item.key + ': missing katex output');
          }
        } catch (err) {
          engTexErrors.push(tc.label + ' ' + c.id + '.' + item.key + ': ' + err.message);
        }
      });
    });
  });
  assert(engAsciiIntact, 'All C1..C7 legacy ASCII c.formula strings remain intact without TeX backslashes');
  assert(engTexTotal === latexCases.length * 14 && engTexErrors.length === 0, 'Strict KaTeX (throwOnError: true) passes all ' + engTexTotal + ' engine formula_latex & formula_live_latex expressions' + (engTexErrors.length ? (' -> ' + engTexErrors[0]) : ''));

  // 15b. Dynamic branch semantics of C1..C7 LaTeX formulas
  var rMsa2OffFalse = Engine.computeAll(arch('msa2', { ssd_offload: false }), H800);
  var rPureSwaLatex = Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, swa_window: 8192 }), H800);
  assert(rMsa2.constraints_check[0].formula_latex.indexOf('M_{\\mathrm{HBM}}') >= 0 && rMsa2.constraints_check[0].formula_live_latex.indexOf('M_{\\mathrm{SSD}}') >= 0, 'C1 LaTeX switches to MFlashKV HBM/SSD residency equation when ssd_offload=true');
  assert(rMsa2OffFalse.constraints_check[0].formula_latex.indexOf('M_{\\mathrm{KV}}') >= 0 && rMsa2OffFalse.constraints_check[0].formula_live_latex.indexOf('M_{\\mathrm{SSD}}') < 0, 'C1 LaTeX uses pure HBM M_KV equation when ssd_offload=false');
  assert(rMsa2Vera.constraints_check[4].formula_live_latex.indexOf('S_{\\mathrm{TMEM}}') >= 0 && rMsa2Vera.constraints_check[4].formula_live_latex.indexOf('288') >= 0, 'C5 live LaTeX renders S_TMEM (288 KiB) on Vera Rubin');
  assert(rMsa2.constraints_check[4].formula_live_latex.indexOf('S_{\\mathrm{RF}}') >= 0 && rMsa2.constraints_check[4].formula_live_latex.indexOf('256') >= 0, 'C5 live LaTeX renders S_RF (256 KiB) on H800');
  assert(rPureSwaLatex.constraints_check[5].formula_latex.indexOf('O(NW)') >= 0 && rPureSwaLatex.constraints_check[5].formula_live_latex.indexOf('W = 8192') >= 0, 'C6 LaTeX adapts to pure SWA O(NW) equation with live W');
  var rNoIdxLatex = Engine.computeAll(arch('msa2', { indexer_enabled: false }), H800);
  assert(rNoIdxLatex.constraints_check[5].formula_live_latex.indexOf('\\infty') >= 0 && rNoIdxLatex.constraints_check[5].formula_live_latex.indexOf('Infinity') < 0, 'C6 live LaTeX formats unbounded sparse cap as \\infty (zero raw Infinity)');
  assert(rMsa2VeraCp8.constraints_check[6].formula_live_latex.indexOf('T_{\\mathrm{fetch}}') >= 0 && rMsa2VeraCp8.constraints_check[6].formula_live_latex.indexOf('S_{\\mathrm{dec}}') >= 0, 'C7 live LaTeX combines MFlashKV T_fetch and CP speedup when both active');

  // 15c. Strict KaTeX validation of EVERY data-latex / data-latex-display attribute in index.html
  var indexHtmlText = readTextFile('index.html');
  function decodeHtmlEnt(s) {
    return s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
  }
  var htmlLatexRe = /data-latex(-display)?="([^"]+)"/g;
  var hm;
  var htmlTexCount = 0;
  var htmlTexErrors = [];
  while ((hm = htmlLatexRe.exec(indexHtmlText)) !== null) {
    htmlTexCount++;
    var isDispAttr = Boolean(hm[1]);
    var attrTex = decodeHtmlEnt(hm[2]);
    if (forbiddenRe.test(attrTex)) {
      htmlTexErrors.push('forbidden punct in index.html: ' + attrTex);
      continue;
    }
    try {
      katexLib.renderToString(attrTex, { displayMode: isDispAttr, throwOnError: true, strict: 'ignore' });
    } catch (err) {
      htmlTexErrors.push(attrTex + ' -> ' + err.message);
    }
  }
  assert(htmlTexCount >= 60, 'index.html contains >= 60 static data-latex attributes (found ' + htmlTexCount + ')');
  assert(htmlTexErrors.length === 0, 'Strict KaTeX (throwOnError: true) passes all ' + htmlTexCount + ' index.html data-latex attributes' + (htmlTexErrors.length ? (' -> ' + htmlTexErrors[0]) : ''));

  // 15d. Pure-JS MathML Core fallback when globalThis.katex is temporarily unavailable
  var savedGlobalKatex = globalThis.katex;
  var mmlInline = '';
  var mmlDisplay = '';
  var mmlSqrt = '';
  var mmlAvailFalse = false;
  try {
    globalThis.katex = undefined;
    mmlAvailFalse = (Latex.isKatexAvailable() === false);
    mmlInline = Latex.renderTex('\\eta_{\\mathrm{MMA}} = \\frac{N_q G}{M_{\\mathrm{MMA}} \\lceil N_q G / M_{\\mathrm{MMA}} \\rceil}', false);
    mmlDisplay = Latex.renderTex('M_{\\mathrm{SMEM}}^{\\mathrm{bwd}} \\le S_{\\mathrm{SMEM}} \\Longrightarrow \\infty', true);
    mmlSqrt = Latex.renderTex('\\sqrt{d_k^2 + x^2}', false);
  } finally {
    globalThis.katex = savedGlobalKatex;
  }
  Latex.onKatexReady();
  assert(mmlAvailFalse && Latex.isKatexAvailable() === true, 'Latex detects missing KaTeX and cleanly recovers via onKatexReady()');
  assert(mmlInline.indexOf('<math') >= 0 && mmlInline.indexOf('<mfrac>') >= 0 && mmlInline.indexOf('\\frac') < 0 && mmlInline.indexOf('\\eta') < 0, 'MathML Core fallback renders \\frac and Greek with zero raw TeX leaks');
  assert(mmlDisplay.indexOf('display="block"') >= 0 && mmlDisplay.indexOf('<msubsup>') >= 0 && mmlDisplay.indexOf('\u221E') >= 0, 'MathML Core fallback renders display block, sub+sup (<msubsup>), and \\infty');
  assert(mmlSqrt.indexOf('<msqrt>') >= 0 && mmlSqrt.indexOf('<msubsup>') >= 0 && mmlSqrt.indexOf('<msup>') >= 0, 'MathML Core fallback renders <msqrt>, <msubsup>, and <msup>');
  assert(Latex.renderInline('I^*').indexOf('class="katex"') >= 0, 'Restored KaTeX renders inline HTML after onKatexReady()');

  // 15e. renderAuto XSS safety & escaped dollar preservation
  var autoXss = Latex.renderAuto('<script>alert(1)</script> $I^* = 590.7$ costs \\$5 and $$\\frac{a}{b}$$');
  assert(autoXss.indexOf('<script>') < 0 && autoXss.indexOf('&lt;script&gt;') >= 0, 'renderAuto escapes raw HTML/XSS tags in prose segments');
  assert(autoXss.indexOf('$5') >= 0 && autoXss.indexOf('katex-display') >= 0, 'renderAuto preserves escaped \\$ currency and renders both inline & display KaTeX');

  // 15f. renderProse non-corruption, XSS guard & stripLatex plain-text helper
  var proseOut = Latex.renderProse('H800* vs attn_bound.md (cta_group::2, d_k_train=192): d_k+d_v=448, I*=590.7, 80.3 us, O(N^2)');
  assert(proseOut.indexOf('H800*') >= 0 && proseOut.indexOf('attn_bound.md') >= 0 && proseOut.indexOf('cta_group::2') >= 0 && proseOut.indexOf('d_k_train') >= 0, 'renderProse preserves H800*, attn_bound.md, cta_group::2, and snake_case identifiers');
  assert(proseOut.indexOf('class="katex"') >= 0 && proseOut.indexOf('\u03BC') >= 0, 'renderProse upgrades domain math tokens (d_k+d_v, I*, us, O(N^2)) via KaTeX');
  var proseXss = Latex.renderProse('<img src=x onerror=alert(1)> d_k');
  assert(proseXss.indexOf('<img') < 0 && proseXss.indexOf('&lt;img') >= 0, 'renderProse escapes injected HTML tags');
  var stripped = Latex.stripLatex('I^* = \\frac{P_{\\mathrm{TC}}}{B_{\\mathrm{HBM}}} \\le \\infty');
  assert(stripped === 'I* = (P_TC)/(B_HBM) <= Inf', 'stripLatex produces clean plain text for title/aria attributes');

  // -------------------------------------------------------------------------
  // 16. Wave 5 / review.md Sec 12.2 Physics & Invariant Verification Suite
  // -------------------------------------------------------------------------
  // 16a. Exact discrete visible edges, smooth sparse transitions & non-causal swaPairs
  var rMsa2_2048 = Engine.computeAll(arch('msa2', { N: 2048 }), H800);
  var rMsa2_2049 = Engine.computeAll(arch('msa2', { N: 2049 }), H800);
  var rMsa2_4096 = Engine.computeAll(arch('msa2', { N: 4096 }), H800);
  assert(rMsa2_2049.fwd_prefill.speedup_vs_dense_flops >= rMsa2_2048.fwd_prefill.speedup_vs_dense_flops - 1e-4, 'MSA2 Prefill speedup is continuous across N=2048->2049 (no 0.498x cliff)');
  assertClose(rMsa2_4096.fwd_prefill.speedup_vs_dense_flops, 1.3210, 1e-3, 'MSA2 4K exact blockSparseEdgesCausal speedup (1.3210x)');
  assert(Engine.swaPairs(63, 64, false) === 3008 && Engine.swaPairs(64, 64, false) === 3072 && Engine.swaPairs(65, 64, false) === 3136 && Engine.swaPairs(20, 64, false) === 400, 'Non-causal centered swaPairs exact & monotonic across N=20/63/64/65 (400/3008/3072/3136)');
  assert(Engine.computeAll(arch('v4_csa', { N: 128 }), H800).meta.T_active === 160, 'V4 CSA N=128 sums global 32 + local SWA 128 = 160 active entries (no min(N) cap)');
  var rDsa128 = Engine.computeAll(arch('dsa_v32', { N: 128 }), H800);
  assertClose(rDsa128.bwd_train.flops_model_total / rDsa128.fwd_prefill.flops_main_total, rDsa128.bwd_train.bwd_to_fwd_ratio, 1e-6, 'DSA V3.2 N=128 actual Bwd/Fwd FLOPs ratio matches bwd_to_fwd_ratio (2.5294x)');

  // 16b. Prefill 3-wall Roofline, batch consistency, G_min_ridge, C3 gcd, AB Swap 2-GEMM, MSA v1 gSel=4
  var rMha4K = Engine.computeAll(arch('mha_64', { N: 4096 }), H800);
  assertClose(rMha4K.fwd_prefill.t_total_eff_ms, 40.876, 2e-3, 'MHA-64 4K H800 Prefill is BW-bound (40.88 ms Roofline)');
  assertClose(rMha4K.fwd_prefill.t_comp_lower_ms, 16.672, 2e-3, 'MHA-64 4K H800 Prefill compute lower bound retained (16.67 ms)');
  assert(rMha4K.fwd_prefill.bottleneck === 'BW', 'MHA-64 4K H800 Prefill reports BW bottleneck');
  assertClose(rMsa2.fwd_prefill.ai_main, 387.4, 2e-3, 'MSA2 Q-Outer Prefill AI drops to ~387.4 without unverified Br cross-position reuse');
  var rMsa2B8 = Engine.computeAll(arch('msa2', { B: 8 }), H800);
  assertClose(rMsa2B8.fwd_prefill.pflops_total, 8.0 * rMsa2.fwd_prefill.pflops_total, 1e-6, 'Prefill pflops_total scales linearly with batch B=8');
  assertClose(rMsa2B8.fwd_prefill.pflops_req_total, rMsa2.fwd_prefill.pflops_req_total, 1e-6, 'Prefill pflops_req_total preserves per-request FLOPs at B=8');
  assertClose(rMsa2A950.hw_envelope.operating_bounds.g_min_ridge_1step, 78.252, 2e-3, 'Exact G_min_ridge_1step incl. Q/O bytes on Ascend 950DT (78.25)');
  assertClose(rMsa2.hw_envelope.operating_bounds.g_min_ridge_1step, 212.585, 2e-3, 'Exact G_min_ridge_1step incl. Q/O bytes on H800 (212.58)');
  var rG160 = Engine.computeAll(arch('msa2', { H_q: 160, H_kv: 1 }), H800);
  assert(rG160.fwd_decode.nq_zero_pad === 4 && rG160.constraints_check[2].bottleneck_cause.indexOf('非 M=128 整倍数') >= 0 && rG160.constraints_check[2].recommendation.indexOf('N_q 为 4 的整倍数') >= 0, 'C3 G=160 uses exact m/gcd(m,G)=4 and exact multiple wording');
  assertClose(Engine.computeAll(arch('msa_v1', { H_q: 32, H_kv: 4, d_k: 128, d_v: 96 }), H800).hw_envelope.fa_kernel.ab_swap_mma_util, 0.875, 1e-4, 'AB Swap 2-GEMM shape util captures d_v=96 padding (87.5%)');
  assert(rV1.indexer.idx_selection_groups === 4 && rV1.indexer.score_write_bytes_layer === 65536, 'MSA v1 tracks gSel=4 selection groups & 64 KiB score write @ 1M');

  // 16c. CSA2 32H layer_topology Decode 82x/34x & Full-scan vs HSI block spaces
  assert(rCsa2.indexer.blocks_total === 2048 && rCsa2.indexer.full_scan_blocks_total === 131072 && rCsa2.indexer.full_scan_bits_needed === 17, 'CSA2 separates HSI pool (2048 blks, 11-bit) from L20 full-scan (131072 blks, 17-bit)');
  assertClose(rCsa2.indexer.topo_breakdown.flops_backbone / 268435456, 82.0, 1e-3, 'CSA2 32H full-backbone indexer FLOPs is 82.0x old 16H bounded model');
  assertClose(rCsa2.indexer.topo_breakdown.flops_decoder_only / 268435456, 34.0, 1e-3, 'CSA2 32H decoder-only indexer FLOPs is 34.0x old 16H bounded model');

  // 16d. Storage integer CLA grouping, physical slots, MFlashKV cold-only, RAF packed expected
  assertClose(Engine.computeAll(arch('gqa_8', { cross_layer_kv_share: 0.125 }), H800).memory_storage.kv_gib_bin, 18.0, 1e-4, 'GQA-8 CLA-8 integer grouping rounds ceil(68/8)=9 unique layers (18.0 GiB)');
  assertClose(Engine.computeAll(arch('v4_hca', { N: 129 }), H800).memory_storage.kv_gib_global_single * Math.pow(2, 30), 35624.0, 1e-4, 'V4 HCA N=129 allocates 1 completed global slot (35,624 B) while tail sits in local SWA');
  assertClose(Engine.computeAll(arch('v4_hca', { N: 129, local_swa_window: 0 }), H800).memory_storage.kv_gib_global_single * Math.pow(2, 30), 71248.0, 1e-4, 'V4 HCA N=129 without SWA allocates ceil(129/128)=2 global slots (71,248 B)');
  assertClose(rMsa2.memory_storage.kv_gib_ssd_cold_only_single, 15.984375, 1e-4, 'MSA2 MFlashKV cold-only SSD footprint === 15.984375 GiB (vs 16.500 GiB backing copy)');
  assertClose(rDsa1M.memory_storage.ssd_raf_packed_expected, 7.2195, 1e-3, 'DSA V3.2 656 B tight-packed random-offset expected RAF (7.220x)');
  assertClose(rMsa2.memory_storage.ssd_dwpd_host_100k, 0.594, 2e-3, 'MSA2 MFlashKV host DWPD (0.594) vs media WAF=1.5x DWPD (0.891)');

  // 16e. Unified Lookahead Timeline, Hit-Rate Ceiling, rhoReuse Clamp, Non-MSA2 TopK Pack & B_max_prefetch
  var rMoe50 = Engine.computeAll(arch('msa2', { moe_window_us: 50 }), H800);
  assertClose(rMoe50.fwd_decode.t_lookahead_crit_ms, rMoe50.inference_parallel.active.dec_lookahead_model_ms, 1e-9, 'Unified lookahead timeline: single-GPU === TP1/CP1 at moe_window_us=50');
  assert(rMoe50.indexer.lookahead_hidden === false && rMoe50.constraints_check[6].status === 'fail' && rMoe50.constraints_check[6].recommendation.indexOf('已隐藏') < 0 && rMoe50.constraints_check[6].recommendation.indexOf('已完全隐藏') < 0, 'msa2 moe_window_us=50 fails C7 and never claims hidden');
  var rM0Ssd = Engine.computeAll(arch('msa2', { lookahead_layers: 0, ssd_offload: true }), H800);
  assert(rM0Ssd.fwd_decode.t_lookahead_crit_ms > rM0Ssd.fwd_decode.t_total_serial_ms + 5.0 && Math.abs(rM0Ssd.fwd_decode.t_lookahead_crit_ms - rM0Ssd.inference_parallel.active.dec_lookahead_model_ms) < 1e-9, 'm=0 with ssd_offload=true includes full 66L fetch latency in critical path');
  var rDenseSsd = Engine.computeAll(arch('msa2', { sparse_enabled: false, ssd_offload: true }), H800);
  assertClose(rDenseSsd.memory_storage.lru_hit_rate_effective, 0.03125, 1e-6, 'Dense msa2 caps LRU hit rate at Q_hot/N = 3.125%');
  assertClose(rDenseSsd.memory_storage.pcie_step_mb, 17163.09, 2e-3, 'Dense msa2 SSD offload reads 17,163 MB/step (not 1,098 MB)');
  assert(rDenseSsd.constraints_check[6].status === 'fail', 'Dense msa2 SSD offload fails C7');
  var rRhoClamp = Engine.computeAll(arch('msa2', { N: 2048, N_q: 8 }), H800);
  assert(rRhoClamp.fwd_decode.bytes_kv_layer <= 2048 * 256 + 1e-6 && rRhoClamp.fwd_decode.rho_reuse >= 8.0 - 1e-6, 'Speculative N_q=8 at N=T=2048 clamps unique KV reads <= N (512 KiB)');
  assert(Engine.computeAll(arch('v4_csa', { N: 524288 }), H800).constraints_check[5].status !== 'fail', 'Non-MSA2 V4 CSA @ 512K is not falsely failed for MSA2 16-bit TopK packing');
  [H800, L40S].forEach(function (hCheck) {
    [false, true].forEach(function (skFlag) {
      var rBase = Engine.computeAll(arch('msa2', { ssd_offload: true, shared_prefix_k: skFlag }), hCheck);
      var bm = rBase.hw_envelope.operating_bounds.b_max_prefetch_zero_stall;
      assert(Engine.computeAll(arch('msa2', { ssd_offload: true, shared_prefix_k: skFlag, B: bm }), hCheck).indexer.lookahead_hidden === true && Engine.computeAll(arch('msa2', { ssd_offload: true, shared_prefix_k: skFlag, B: bm + 1 }), hCheck).indexer.lookahead_hidden === false, 'b_max_prefetch_zero_stall=' + bm + ' exact boundary on ' + hCheck.id + ' (sharedK=' + skFlag + ')');
    });
  });

  // 16f. Training Backward: recompute_p=false, decoupled Fwd/Bwd O_buf, precision-aware FP8 Bwd traversal
  var rNoRecomp = Engine.computeAll(arch('msa2', { recompute_p: false }), H800);
  assert(rNoRecomp.bwd_train.sfu_cap === 1.0 && rNoRecomp.bwd_train.p_saved_layer_gib > 500.0 && rNoRecomp.constraints_check[4].status === 'fail', 'recompute_p=false disables Bwd SFU exp, adds ~510 GiB saved-P, and fails C5');
  var rMsa2Hq8 = Engine.computeAll(arch('msa2', { H_q: 8, H_kv: 1 }), H800);
  assert(rMsa2Hq8.bwd_train.effective_fwd_traversal === 'Q-Outer' && rMsa2Hq8.bwd_train.effective_traversal === 'KV-Outer' && rMsa2Hq8.bwd_train.o_buf_active_gib === 0.0, 'Decoupled Fwd/Bwd traversal: msa2 H_q=8 uses Q-Outer Fwd (0 O_buf) + KV-Outer Bwd');
  var rV1Fp8Bwd = Engine.computeAll(arch('msa_v1', { H_q: 224, H_kv: 1, bwd_prec: 'FP8' }), H800);
  assertClose(rV1Fp8Bwd.bwd_train.g_over_bk_star, 1.80, 1e-3, 'FP8 Bwd (G/B_k)* = 1.80 (not BF16 1.667)');
  assert(rV1Fp8Bwd.bwd_train.effective_traversal === 'KV-Outer', 'msa_v1 H_q=224 H_kv=1 FP8 (G/B_k=1.75 < 1.80) picks KV-Outer');

  // 16g. On-chip SMEM/RF/TMEM: verified recommended_tile, boundary polytope, rotary-free gate, B300 areas
  var rtMi300 = Engine.computeAll(arch('msa2'), MI300X).hw_envelope.operating_bounds.recommended_tile;
  assert(rtMi300.fits === true && rtMi300.smem_kib <= MI300X.smem_kib && rtMi300.Br === 32 && rtMi300.Bc === 32, 'MI300X 64 KiB recommends verified (32,32) SB tile (46 KiB <= 64 KiB)');
  var rtH800Sep = Engine.computeAll(arch('msa2', { shared_kv: false, Br: 64, Bc: 32 }), H800).hw_envelope.operating_bounds.recommended_tile;
  assert(rtH800Sep.fits === true && rtH800Sep.smem_kib <= H800.smem_kib && rtH800Sep.acc_kib <= H800.rf_kib, 'H800 Sep-KV recommends verified non-spilling tile (' + rtH800Sep.smem_kib + 'K <= 228K)');
  var bndHw = Object.assign({}, H800, { smem_kib: 168, r_hw_fp8: 640 });
  var rBndPoly = Engine.computeAll(arch('msa2', { shared_kv: false, d_k: 128, d_v: 144 }), bndHw);
  assert(rBndPoly.hw_envelope.polytope_2d.sep_1cta.is_empty === false && rBndPoly.hw_envelope.polytope_2d.sep_1cta.dim === 1 && rBndPoly.hw_envelope.polytope_2d.current_point.in_1cta_feasible === true, 'Degenerate zero-area boundary segment (168K, 640) is non-empty (dim=1)');
  var rRfGate = Engine.computeAll(arch('msa2', { d_k: 240, d_v: 208, d_R: 64, vo_rope: false }), H800);
  assert(rRfGate.bwd_train.rotary_free_ok === false && rRfGate.hw_envelope.polytope_2d.current_point.in_1cta_feasible === false && rRfGate.hw_envelope.polytope_2d.current_point.in_1cta_feasible_raw === true, 'Polytope 2D gates in_1cta_feasible on rotary_free_ok (d_v <= d_k - d_R)');
  var pB300 = Engine.computeAll(arch('msa2'), B300).hw_envelope.polytope_2d;
  assertClose(pB300.shared_1cta.area, 28564.89, 1e-3, 'B300 Shared-KV 1-CTA polytope area (28,565)');
  assertClose(pB300.shared_2cta.area, 175665.33, 1e-3, 'B300 Shared-KV 2-CTA polytope area (175,665)');
  assert(rMsa2.hw_envelope.polytope_2d.shared_1cta.vertices.length === 4, 'H800 Shared-KV 1-CTA polytope is a 4-vertex quadrilateral (area 4481)');

  // 16h. Parallelism: all-fail recommendation, CP sharded C1/C7, R_step, exact N_hide, Pure SWA interval & multi-hop, Ulysses fallback, MagiSparse !causal, hw lat wiring
  var rMhaRec = rMha.inference_parallel.recommended_strategy.active;
  assert(rMhaRec.feasible === false && rMhaRec.id === null && rMhaRec.status === 'fail' && rMhaRec.min_cp_needed === 29, 'mha_64@H800 all-fail returns explicit no-feasible-strategy object (min CP>=29)');
  var rGqa512Cp8 = Engine.computeAll(arch('gqa_8', { N: 524288, cp_size: 8, ssd_offload: false }), H800);
  assert(rGqa512Cp8.constraints_check[0].status === 'pass' && rGqa512Cp8.constraints_check[6].status === 'pass' && Math.abs(rGqa512Cp8.inference_parallel.active.kv_per_gpu_gib - 8.5) < 1e-6, 'gqa_8 512K CP=8 (8.5 GiB/card) passes both C1 and C7');
  var rGqa7kCp8 = Engine.computeAll(arch('gqa_8', { N: 7000, cp_size: 8 }), H800).inference_parallel.active;
  assert(rGqa7kCp8.pre_ring_r_hide > 1.0 && rGqa7kCp8.pre_ring_r_hide_step < 1.0 && rGqa7kCp8.pre_comm_layer_ms > 0, 'gqa_8 7000 CP=8 distinguishes R_step < 1.0 (exposed comm > 0) from R_total > 1.0');
  ['msa2', 'gqa_8', 'mla_v3', 'dsa_v32', 'v4_hca'].forEach(function (archId) {
    var baseP = Engine.computeAll(arch(archId, { cp_size: 8, cp_scheme: 'ring_splitkv' }), H800).inference_parallel.active;
    var nh = baseP.n_hide;
    var rLo = Engine.computeAll(arch(archId, { cp_size: 8, cp_scheme: 'ring_splitkv', N: Math.max(64, Math.floor(nh * 0.90)) }), H800).inference_parallel.active;
    var rHi = Engine.computeAll(arch(archId, { cp_size: 8, cp_scheme: 'ring_splitkv', N: Math.ceil(nh * 1.10) + 64 }), H800).inference_parallel.active;
    assert(rLo.pre_comm_layer_ms > 0 && rHi.pre_comm_layer_ms === 0, archId + ' CP=8 Ring N_hide=' + Math.round(nh) + ' brackets exact exposed-comm zero-crossing');
  });
  var rSwaB8Cp8 = Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, B: 8, cp_size: 8 }), H800);
  assert(Array.isArray(rSwaB8Cp8.inference_parallel.active.n_breakeven_interval) && rSwaB8Cp8.inference_parallel.active.n_breakeven_interval[0] < 4096 && rSwaB8Cp8.inference_parallel.active.n_breakeven_interval[1] > 8192, 'Pure SWA B=8 CP=8 computes finite bounded n_breakeven_interval');
  assertClose(rSwaB8Cp8.memory_storage.cp_per_gpu_kv_gib, rSwaB8Cp8.inference_parallel.active.kv_per_gpu_gib, 1e-6, 'Pure SWA cp_per_gpu_kv_gib matches peak-rank kv_per_gpu_gib');
  assert(Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, N: 8192, swa_window: 4096, cp_size: 8 }), H800).inference_parallel.active.swa_ring_hops === 4, 'Pure SWA N=8192 W=4096 CP=8 spans 4 Ring halo hops');
  assert(Engine.computeAll(arch('msa2', { N_q: 8, cp_size: 8, cp_scheme: 'ulysses' }), H800).inference_parallel.active.ulysses_decode_fallback === true, 'Ulysses flags ulysses_decode_fallback even when N_q >= CP');
  var rMagiNc1M = Engine.computeAll(arch('msa_v1', { cp_size: 8, cp_scheme: 'magisparse', causal: false }), H800).inference_parallel.active;
  var rRingNc1M = Engine.computeAll(arch('msa_v1', { cp_size: 8, cp_scheme: 'ring_splitkv', causal: false }), H800).inference_parallel.active;
  var rMagiNc16K = Engine.computeAll(arch('msa_v1', { N: 16384, cp_size: 8, cp_scheme: 'magisparse', causal: false }), H800).inference_parallel.active;
  var rRingNc16K = Engine.computeAll(arch('msa_v1', { N: 16384, cp_size: 8, cp_scheme: 'ring_splitkv', causal: false }), H800).inference_parallel.active;
  assert(Math.abs(rMagiNc1M.pre_ring_r_hide - rRingNc1M.pre_ring_r_hide) < 1e-9 && rMagiNc16K.pre_comm_layer_ms > 0 && Math.abs(rMagiNc16K.pre_comm_layer_ms - rRingNc16K.pre_comm_layer_ms) < 1e-9, 'MagiSparse disables causal 0.313 pruning when causal=false (matches Ring exactly)');
  var hwLat2x = Object.assign({}, H800, { scale_up_lat_us: H800.scale_up_lat_us * 2.0, pcie_lat_us: H800.pcie_lat_us * 2.0 });
  var rLat1 = Engine.computeAll(arch('msa2', { cp_size: 8 }), H800).scale_up_compare.cp_pair;
  var rLat2 = Engine.computeAll(arch('msa2', { cp_size: 8 }), hwLat2x).scale_up_compare.cp_pair;
  assertClose(rLat2.with_scale_up.alpha_p2p_us, 2.0 * rLat1.with_scale_up.alpha_p2p_us, 1e-6, 'resolveInterconnectProfile honors hw.scale_up_lat_us');
  assertClose(rLat2.without_scale_up.alpha_p2p_us, 2.0 * rLat1.without_scale_up.alpha_p2p_us, 1e-6, 'resolveInterconnectProfile honors hw.pcie_lat_us');

  // 16i. Engine.normalizeConfig partial isolation & Full 253-combo matrix invariants
  var normPart = Engine.normalizeConfig({ mode: 'MHA', L: 60, H_q: 64, H_kv: 64, d_k: 128, d_v: 128, sparse_enabled: false, shared_kv: false });
  assert(normPart.mode === 'MHA' && normPart.L === 60 && normPart.layer_topology === null && normPart.packed_32bit_topk === false, 'Engine.normalizeConfig safely hydrates partial external config without stale MSA2 fields');
  var matrixInvOk = true;
  var matrixInvErr = '';
  PRESETS.ARCH_PRESETS.forEach(function (ap) {
    nonCustomHw.forEach(function (hItem) {
      var r = Engine.computeAll(ap.config, hItem);
      var pa = r.inference_parallel.active;
      if (r.cfg.tp_size === 1 && r.cfg.cp_size === 1) {
        if (Math.abs(pa.pre_net_speedup - 1.0) > 1e-6 || Math.abs(pa.dec_net_speedup - 1.0) > 1e-6) {
          matrixInvOk = false;
          matrixInvErr = ap.id + '@' + hItem.id + ' TP1/CP1 speedup != 1';
        }
        if (Math.abs(r.fwd_decode.t_lookahead_crit_ms - pa.dec_lookahead_model_ms) > 1e-9) {
          matrixInvOk = false;
          matrixInvErr = ap.id + '@' + hItem.id + ' lookahead timeline mismatch';
        }
      }
      var rec = r.inference_parallel.recommended_strategy.active;
      if (rec.feasible && rec.status === 'fail') {
        matrixInvOk = false;
        matrixInvErr = ap.id + '@' + hItem.id + ' recommended failed strategy';
      }
      var rt = r.hw_envelope.operating_bounds.recommended_tile;
      if (rt.fits && (rt.smem_kib > hItem.smem_kib + 1e-9 || rt.acc_kib > (hItem.tmem_kib > 0 ? hItem.tmem_kib : hItem.rf_kib) + 1e-9)) {
        matrixInvOk = false;
        matrixInvErr = ap.id + '@' + hItem.id + ' recommended_tile overflows SMEM/Acc';
      }
    });
  });
  assert(matrixInvOk, 'All 253 (11 arch x 23 HW) combos pass TP1/CP1 speedup===1, lookahead identity, feasible recommendation & tile-fit invariants' + (matrixInvErr ? (' -> ' + matrixInvErr) : ''));

  // 16j. Semantic C6 non-causal & strict KaTeX on new Wave 5 edge branches
  var rNonCausalLatex = Engine.computeAll(arch('gqa_8', { causal: false }), H800);
  assert(rNonCausalLatex.constraints_check[5].formula_latex.indexOf('N^2') >= 0 && rNonCausalLatex.constraints_check[5].formula_latex.indexOf('N(N+1)/2') < 0, 'C6 dense LaTeX adapts to non-causal N^2 when causal=false');
  var wave5LatexEdge = [rMoe50, rM0Ssd, rDenseSsd, rNoRecomp, rG160, rNonCausalLatex, rGqa512Cp8, rCsa2];
  var w5TexOk = true;
  var w5TexErr = '';
  wave5LatexEdge.forEach(function (resObj, idx) {
    resObj.constraints_check.forEach(function (c) {
      [c.formula_latex, c.formula_live_latex].forEach(function (tex) {
        if (forbiddenRe.test(tex) || tex.indexOf('NaN') >= 0 || tex.indexOf('Infinity') >= 0) {
          w5TexOk = false;
          w5TexErr = 'case ' + idx + ' ' + c.id + ': invalid token';
        }
        try {
          katexLib.renderToString(tex, { displayMode: false, throwOnError: true, strict: 'ignore' });
        } catch (err) {
          w5TexOk = false;
          w5TexErr = 'case ' + idx + ' ' + c.id + ': ' + err.message;
        }
      });
    });
  });
  assert(w5TexOk, 'Strict KaTeX (throwOnError: true) passes all Wave 5 edge-case C1..C7 formulas' + (w5TexErr ? (' -> ' + w5TexErr) : ''));

  // -------------------------------------------------------------------------
  // 17. Wave 6B Audit Regressions (review2.md Sec 2-9)
  // -------------------------------------------------------------------------

  // 17a. Sec 9.2 P0/P1 Counterexamples & Contract Field Verification
  // (1) CSA2 layer_topology invariants & parameter inheritance
  var rCsa2Pool8k = Engine.computeAll(arch('csa2', { hsi_pool: 8192 }), H800);
  assert(rCsa2Pool8k.meta.L_global_dec === rCsa2.meta.L_global_dec && Math.abs(rCsa2Pool8k.memory_storage.kv_gib_single - rCsa2.memory_storage.kv_gib_single) < 1e-12 && Math.abs(rCsa2Pool8k.fwd_prefill.pflops_total - rCsa2.fwd_prefill.pflops_total) < 1e-12 && rCsa2Pool8k.fwd_decode.t_idx_ms < rCsa2.fwd_decode.t_idx_ms, 'CSA2 hsi_pool=8192 preserves L_global_dec/KV/Prefill while lowering Decode idx latency');
  var rCsa2K128 = Engine.computeAll(arch('csa2', { k: 128 }), H800);
  assert(rCsa2K128.meta.topo_index_topk === 1024 && rCsa2K128.fwd_prefill.pflops_main > rCsa2.fwd_prefill.pflops_main, 'CSA2 layer_topology inherits k*B_k override into topo_index_topk=1024');
  var rCsa2Swa256 = Engine.computeAll(arch('csa2', { local_swa_window: 256 }), H800);
  assert(rCsa2Swa256.memory_storage.kv_gib_swa_single > rCsa2.memory_storage.kv_gib_swa_single * 1.9, 'CSA2 layer_topology inherits local_swa_window=256 override cleanly');
  var rCsa2PreAll = Engine.computeAll(arch('csa2', { layer_topology: Object.assign({}, PRESETS.getArchById('csa2').config.layer_topology, { prefill_stages: ['swa', 'encoder', 'decoder'] }) }), H800);
  assert(rCsa2PreAll.fwd_prefill.pflops_idx > rCsa2.fwd_prefill.pflops_idx * 1.5, 'CSA2 custom prefill_stages including decoder counts decoder Full + Reindex idx FLOPs');

  // (2) 8-GPU device-pool guard, peak-rank min_cp_needed, non-VRAM fail reasons & prime p_ref
  var rGqa8Pool = Engine.computeAll(arch('gqa_8', { H_q: 48, H_kv: 3, B: 11, cp_size: 8, vram_kv_budget_gib: 68 }), H800);
  var recGqa8 = rGqa8Pool.inference_parallel.recommended_strategy.active;
  assert(rGqa8Pool.inference_parallel.p_ref === 8 && recGqa8.feasible === false && recGqa8.world_size === null && recGqa8.status === 'fail' && recGqa8.min_cp_needed === 9 && Math.abs(recGqa8.min_vram_deficit_gib - 2.125) < 1e-6, 'Sec 3.1a: 8-GPU pool never recommends 9-GPU TP3xCP3 (feasible=false, min_cp_needed=9, deficit=2.125 GiB)');
  var rSwa32 = Engine.computeAll(arch('swa_hybrid', { B: 32, cp_size: 8, vram_kv_budget_gib: 68 }), H800);
  var rSwa32Cp19 = Engine.computeAll(arch('swa_hybrid', { B: 32, cp_size: 19, vram_kv_budget_gib: 68 }), H800).inference_parallel.active;
  var rSwa32Cp20 = Engine.computeAll(arch('swa_hybrid', { B: 32, cp_size: 20, vram_kv_budget_gib: 68 }), H800).inference_parallel.active;
  assert(rSwa32.inference_parallel.recommended_strategy.active.min_cp_needed === 20 && rSwa32Cp19.kv_per_gpu_gib > 68.0 && rSwa32Cp20.kv_per_gpu_gib <= 68.0, 'Sec 3.1b: swa_hybrid B=32 min_cp_needed=20 matches peak-rank VRAM boundary (CP19>68, CP20<=68)');
  var rNonVramFail = Engine.computeAll(arch('gqa_8', { N: 256, B: 3000, H_q: 4, H_kv: 1, d_k: 256, d_v: 256, cp_size: 8 }), L4);
  var recNonVram = rNonVramFail.inference_parallel.recommended_strategy.active;
  assert(recNonVram.feasible === false && recNonVram.min_cp_needed === null && recNonVram.min_vram_deficit_gib === 0 && Array.isArray(recNonVram.fail_reasons) && recNonVram.fail_reasons.length > 0 && recNonVram.fail_reasons.join(',').indexOf('显存超限') < 0, 'Sec 3.1c: non-VRAM all-fail reports min_cp_needed=null, deficit=0 and actual non-VRAM fail_reasons');
  var rPrime7 = Engine.computeAll(arch('msa2', { cp_size: 7 }), H800);
  var hasHyb7 = rPrime7.inference_parallel.strategy_matrix.some(function (row) { return row.id === 'hybrid_tpxcp'; });
  var allLe7 = rPrime7.inference_parallel.strategy_matrix.every(function (row) { return (row.tp * row.cp) <= 7; });
  assert(!hasHyb7 && allLe7, 'Sec 3.1: prime p_ref=7 omits hybrid_tpxcp and enforces world_size <= 7 on every matrix row');

  // (3) TP Prefill split BW scaling (Sec 3.2)
  var rMsa2Tp8NoIdx = Engine.computeAll(arch('msa2', { tp_size: 8, indexer_enabled: false }), H800);
  assertClose(rMsa2Tp8.inference_parallel.active.pre_net_speedup, 1.93135, 1e-3, 'Sec 3.2: MSA2 TP8 split main/idx BW scaling gives pre_net_speedup=1.931x');
  assertClose(rMsa2Tp8NoIdx.inference_parallel.active.pre_net_speedup, 0.58819, 1e-3, 'Sec 3.2: MSA2 TP8 indexer_enabled=false gives pre_net_speedup=0.588x');

  // (4) Serial no-fetch vs lookahead critical-path Decode speedup & scoring_weights (Sec 3.3)
  var rMsa2B8Cp8 = Engine.computeAll(arch('msa2', { B: 8, cp_size: 8 }), H800);
  var pMsa2B8Cp8 = rMsa2B8Cp8.inference_parallel.active;
  assertClose(pMsa2B8Cp8.dec_net_speedup, 2.35823, 2e-3, 'Sec 3.3: MSA2 B=8 CP8 dec_net_speedup (serial no-fetch) = 2.358x');
  assertClose(pMsa2B8Cp8.dec_lookahead_speedup, 0.23514, 2e-3, 'Sec 3.3: MSA2 B=8 CP8 dec_lookahead_speedup (critical path) = 0.235x');
  assert(pMsa2B8Cp8.dec_active_path_mode === 'lookahead_crit' && Math.abs(pMsa2B8Cp8.dec_effective_speedup - pMsa2B8Cp8.dec_lookahead_speedup) < 1e-9 && pMsa2B8Cp8.feasible_status === 'warn' && rMsa2B8Cp8.constraints_check[6].status === 'warn', 'Sec 3.3: MSA2 B=8 CP8 uses lookahead_crit effective speedup & warns feasible_status + C7');
  assert(rMsa2B8Cp8.inference_parallel.recommended_strategy.active.scoring_weights && typeof rMsa2B8Cp8.inference_parallel.recommended_strategy.active.scoring_weights.dec_weight === 'number' && rMsa2B8Cp8.inference_parallel.recommended_strategy.active.scoring_weights.decode_metric === 'dec_lookahead_speedup', 'Sec 3.3: recommended_strategy exports explicit scoring_weights');

  // (5) Parallel lookahead C6/C7 parity (Sec 4.1)
  var rC41FalsePass = Engine.computeAll(arch('msa2', { cp_size: 8, N: 65536, lookahead_layers: 1, moe_window_us: 170 }), H800);
  assert(rC41FalsePass.indexer.lookahead_source === 'parallel_active' && rC41FalsePass.indexer.lookahead_window_us === 85 && rC41FalsePass.indexer.lookahead_total_per_layer_us > 87.0 && rC41FalsePass.indexer.lookahead_hidden === false && rC41FalsePass.constraints_check[5].status === 'warn' && rC41FalsePass.constraints_check[6].status === 'warn', 'Sec 4.1a: MSA2 CP8 N=65536 m=1 win=170 detects 87.11>85 us spill and warns both C6 & C7');
  var rC41FalseFail = Engine.computeAll(arch('msa2', { cp_size: 8, B: 4, moe_window_us: 100 }), H800);
  assert(rC41FalseFail.indexer.lookahead_source === 'parallel_active' && rC41FalseFail.indexer.lookahead_window_us === 100 && rC41FalseFail.indexer.lookahead_total_per_layer_us < 92.0 && rC41FalseFail.indexer.lookahead_hidden === true && rC41FalseFail.constraints_check[6].status === 'pass', 'Sec 4.1b: MSA2 CP8 B=4 win=100 hides under parallel timeline (91.64<=100 us) and passes C7');

  // (6) Heterogeneous computeLookaheadTimeline (Sec 4.2)
  var rCsa2La20 = Engine.computeAll(arch('csa2', { lookahead_layers: 2, moe_window_us: 20, ssd_offload: false }), H800);
  assertClose(rCsa2La20.fwd_decode.t_lookahead_crit_ms * 1000.0, 18.37773, 2e-3, 'Sec 4.2: CSA2 m=2 win=20us heterogeneous timeline crit = 18.378 us (no convex averaging bias)');
  assert(rCsa2La20.indexer.lookahead_hidden === false && rCsa2La20.indexer.lookahead_total_per_layer_us > 34.0 && Math.abs(rCsa2La20.fwd_decode.t_lookahead_crit_ms - rCsa2La20.inference_parallel.active.dec_lookahead_model_ms) < 1e-9, 'Sec 4.2: CSA2 m=2 win=20us flags hidden=false (34.72>20 us) and single === parActive');

  // (7) Zero-stall bounds & 0-miss RAF downgrade (Sec 4.3)
  var rC43ZeroMiss = Engine.computeAll(arch('msa2', { N: 32768, moe_window_us: 10, vram_kv_budget_gib: 32 }), H800);
  assert(rC43ZeroMiss.hw_envelope.operating_bounds.b_max_prefetch_zero_stall === 36 && rC43ZeroMiss.hw_envelope.operating_bounds.b_max_joint_zero_stall === 36 && Engine.computeAll(arch('msa2', { N: 32768, moe_window_us: 10, vram_kv_budget_gib: 32, B: 36 }), H800).indexer.lookahead_hidden === true && Engine.computeAll(arch('msa2', { N: 32768, moe_window_us: 10, vram_kv_budget_gib: 32, B: 37 }), H800).indexer.lookahead_hidden === false, 'Sec 4.3a: 0%-miss N=32768 win=10us solves exact indexer zero-stall B_max_joint=36 (B=36 hidden, B=37 stalls)');
  assert(rM0Ssd.hw_envelope.operating_bounds.b_max_fetch_only === null && rM0Ssd.hw_envelope.operating_bounds.b_max_prefetch_zero_stall === null && rM0Ssd.hw_envelope.operating_bounds.b_max_joint_zero_stall === null, 'Sec 4.3b: m=0 synchronous mode returns null for all zero-stall prefetch bounds');
  var rC43Raf0Miss = Engine.computeAll(arch('msa2', { N: 32768, B_k: 8 }), H800);
  assert(rC43Raf0Miss.memory_storage.pcie_step_mb === 0 && rC43Raf0Miss.memory_storage.ssd_raf === 2.0 && rC43Raf0Miss.constraints_check[6].status === 'warn', 'Sec 4.3c: N=32768 B_k=8 (0 active misses, RAF=2.0x) downgrades C7 to warn instead of fail');

  // (8) Ceteris-paribus *_if_offloaded_* & CSA2 physical KV sources (Sec 4.4)
  assertClose(rMsa2Hbm.memory_storage.pcie_if_offloaded_mb, rMsa2.memory_storage.pcie_step_mb, 1e-6, 'Sec 4.4a: MSA2 ssd_offload=false pcie_if_offloaded_mb === ssd_offload=true pcie_step_mb (2.145 MB)');
  assertClose(rMsa2Hbm.memory_storage.pcie_cold_miss_if_offloaded_mb, 34.603, 2e-3, 'Sec 4.4a: MSA2 exports separate 100% cold-miss pcie_cold_miss_if_offloaded_mb (34.60 MB)');
  var rCsa2Ssd = Engine.computeAll(arch('csa2', { ssd_offload: true }), H800);
  assert(rCsa2Ssd.meta.L_kv_physical_sources === 4 && rCsa2Ssd.meta.L_idx_dec_calls === 8 && Array.isArray(rCsa2Ssd.memory_storage.pcie_step_mb_range) && rCsa2Ssd.memory_storage.pcie_step_mb_range[1] >= rCsa2Ssd.memory_storage.pcie_step_mb_range[0] && rCsa2Ssd.memory_storage.pcie_step_mb_range[0] > 0, 'Sec 4.4b: CSA2 exposes L_kv_physical_sources=4, L_idx_dec_calls=8 and valid pcie_step_mb_range');

  // (9) Part 1 P0/P1 Counterexamples (C1 policy cap + sharded breakdown, C5 peak saved P, sparse S, fwd KV-Outer O_buf BW, 2-CTA cap, sweepEnvelopeDim RF, d_R=0, KL E_KL=0, out_prec, non-divisible B_k/C_idx)
  var rBud128B30 = Engine.computeAll(arch('msa2', { B: 30, vram_kv_budget_gib: 128 }), H800);
  var rBud128B31 = Engine.computeAll(arch('msa2', { B: 31, vram_kv_budget_gib: 128 }), H800);
  assert(rBud128B30.memory_storage.bs_max_vram === 30 && rBud128B30.memory_storage.bs_max_budget === 57 && rBud128B30.memory_storage.budget_exceeds_policy === true && rBud128B30.constraints_check[0].status === 'pass' && rBud128B31.constraints_check[0].status === 'fail', 'Sec 5.1: H800 budget=128 GiB caps bs_max_vram=30 (85% policy line), B=30 C1 pass, B=31 C1 fail');
  var rBdCp8 = rC41FalseFail.memory_storage.resident_breakdown_per_gpu_gib;
  assertClose(rBdCp8.l0_l1_main + rBdCp8.indexer + rBdCp8.hot_lru_pool + rBdCp8.swa_local, rC41FalseFail.inference_parallel.active.kv_per_gpu_gib, 1e-6, 'Sec 5.2: CP8 resident_breakdown_per_gpu_gib sums exactly to per-GPU KV');
  var rSwPeakP = Engine.computeAll(arch('swa_hybrid', { L: 28, N: 36864, swa_layer_ratio: 0.95, swa_window: 128, recompute_p: false }), H800);
  assertClose(rSwPeakP.bwd_train.p_saved_layer_peak_gib, 81.0022, 1e-3, 'Sec 6.1: swa_hybrid L=28 36K recompute_p=false p_saved_layer_peak_gib=81.002 GiB');
  assert(rSwPeakP.constraints_check[4].status === 'fail' && rSwPeakP.bwd_train.p_saved_layer_gib === rSwPeakP.bwd_train.p_saved_layer_peak_gib, 'Sec 6.1: heaviest-layer saved P (81 GiB > 40 GiB) triggers C5 fail');
  var rV1H216 = Engine.computeAll(arch('msa_v1', { H_q: 216, H_kv: 1 }), H800);
  assertClose(rV1H216.bwd_train.io_kv_total_mib * 1048576, 5304580, 1e-3, 'Sec 6.2: msa_v1 H_q=216 exact S pairings gives KV-Outer IO=5,304,580 B');
  assert(rV1H216.bwd_train.recommended_traversal === 'Q-Outer', 'Sec 6.2: msa_v1 H_q=216 selects Q-Outer over KV-Outer under exact S pairings');
  var rV1ObBf16 = Engine.computeAll(arch('msa_v1', { chunk_Nc: 32768, obuf_prec: 'BF16' }), H800);
  var rV1ObFp32 = Engine.computeAll(arch('msa_v1', { chunk_Nc: 32768, obuf_prec: 'FP32' }), H800);
  assert(rV1ObFp32.fwd_prefill.t_main_bw_ms > rV1ObBf16.fwd_prefill.t_main_bw_ms * 1.5 && rV1ObFp32.fwd_prefill.t_total_eff_ms > rV1ObBf16.fwd_prefill.t_total_eff_ms + 6000.0, 'Sec 6.3: Forward KV-Outer partial O/LSE HBM traffic reflects obuf_prec BF16 -> FP32 in Prefill timing');
  var hwB300Cap300 = Object.assign({}, B300, { cta2_smem_kib: 300, cta2_tmem_kib: 300 });
  var rDsaCap300 = Engine.computeAll(arch('dsa_v32'), hwB300Cap300);
  assert(rDsaCap300.hw_envelope.onchip.bwd_2cta_fits === false && rDsaCap300.hw_envelope.operating_bounds.recommended_tile.cta !== 2 && rDsaCap300.hw_envelope.operating_bounds.recommended_tile.mode_label.indexOf('2-CTA') < 0, 'Sec 6.4: B300 joint cta2_smem/tmem=300 rejects 2-CTA for dsa_v32');
  var rDim640 = Engine.sweepEnvelopeDim(arch('msa2', { shared_kv: false, bwd_prec: 'FP8' }), H800, [640]);
  assert(rDim640.points[0].fits_sep_1cta === false, 'Sec 6.4: sweepEnvelopeDim includes RF cap so Sep-KV FP8 dim_sum=640 (RF 352>256 KiB) reports fits_sep_1cta=false');
  var rDr0Slice = Engine.computeAll(arch('msa2', { d_R: 0, d_k: 192, d_v: 256 }), H800);
  var rDr0Vo = Engine.computeAll(arch('msa2', { d_R: 0, vo_rope: true }), H800);
  assert(rDr0Slice.bwd_train.rotary_free_ok === false && rDr0Slice.constraints_check[4].status === 'fail', 'Sec 6.4: d_R=0 d_v=256 > d_k=192 fails rotary_free_ok and C5');
  assert(rDr0Vo.bwd_train.vo_rope_analysis.enabled === false && rDr0Vo.bwd_train.vo_rope_analysis.fp8_err_at_1e3_pct < 10.0, 'Sec 6.5: d_R=0 disables VO-RoPE error blow-up');
  var rKlZero = Engine.computeAll(arch('msa2', { N: 64, B_k: 64, kl_bwd_enabled: true }), H800);
  assert(rKlZero.bwd_train.kl_bwd_ratio_pct === 0 && rKlZero.bwd_train.t_bwd_kl_ms === 0, 'Sec 6.5: empty KL support (N=64, B_k=64) yields 0% KL overhead and 0 ms');
  var rOutH800 = Engine.computeAll(arch('msa2', { fwd_prec: 'BF16', out_prec: 'FP8' }), H800);
  var rOutA100 = Engine.computeAll(arch('msa2', { fwd_prec: 'BF16', out_prec: 'FP8' }), A100);
  assert(rOutH800.meta.requested_out_prec === 'FP8' && rOutH800.meta.effective_out_prec === 'FP8' && rOutH800.meta.out_prec_fallback === false && rOutH800.fwd_decode.bytes_o_layer === 24576 && rOutA100.meta.effective_out_prec === 'BF16' && rOutA100.meta.out_prec_fallback === true && rOutA100.fwd_decode.bytes_o_layer === 49152, 'Sec 8.1: out_prec=FP8 honored on native-FP8 H800 (24576 B) and flags explicit fallback on A100 (49152 B)');
  var rNonDiv = Engine.computeAll(arch('msa2', { N: 1024, B_k: 10, C_idx: 4 }), H800);
  var rV1N129 = Engine.computeAll(arch('msa_v1', { N: 129 }), H800);
  assert(rNonDiv.indexer.idx_compress_non_divisible === true && Math.abs(rV1N129.inference_parallel.active.dec_net_speedup - 1.0) < 1e-12, 'Sec 8.2: B_k=10/C_idx=4 flags non-divisible and msa_v1 N=129 1x1 speedup === 1.0');

  // 17b. Sec 9.3 Independent Brute-Force i=1..N Summation (6 archs x 20 lengths x 3 metrics = 360 checks)
  var bfLens = [64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 16383, 16384, 16385];
  var bfArchs = ['msa_v1', 'msa2', 'dsa_v32', 'v4_csa', 'v4_hca', 'csa2'];
  var bfPassed = 0;
  var bfFailed = 0;
  var bfFirstErr = '';
  for (var bi = 0; bi < bfArchs.length; bi++) {
    var bId = bfArchs[bi];
    for (var li = 0; li < bfLens.length; li++) {
      var nLen = bfLens[li];
      var rBf = Engine.computeAll(arch(bId, { N: nLen, B: 1, recompute_p: true }), H800);
      var cb = rBf.cfg;
      var eFwdMain = 0;
      var eFwdIdx = 0;
      var eBwdMain = 0;
      for (var qi = 1; qi <= nLen; qi++) {
        var wi = qi < 128 ? qi : 128;
        if (bId === 'msa_v1' || bId === 'msa2') {
          var blkBefore = Math.floor((qi - 1) / cb.B_k);
          var visM = cb.B_k * Math.min(cb.k - 1, blkBefore) + 1 + ((qi - 1) % cb.B_k);
          eFwdMain += cb.L * visM;
          eBwdMain += cb.L * visM;
          eFwdIdx += cb.L * (cb.B_k / cb.C_idx) * blkBefore;
        } else if (bId === 'dsa_v32') {
          var visD = qi < 2048 ? qi : 2048;
          eFwdMain += cb.L * visD;
          eBwdMain += cb.L * visD;
          eFwdIdx += cb.L * qi;
        } else if (bId === 'v4_csa') {
          var visC = wi + Math.min(1024, Math.floor(qi / 4));
          eFwdMain += cb.L * visC;
          eBwdMain += cb.L * visC;
          eFwdIdx += cb.L * Math.floor(qi / 4);
        } else if (bId === 'v4_hca') {
          var visH = wi + Math.floor(qi / 128);
          eFwdMain += cb.L * visH;
          eBwdMain += cb.L * visH;
        } else if (bId === 'csa2') {
          var encE = 20 * wi + 18 * Math.min(512, Math.floor(qi / 2));
          var decE = 20 * (wi + Math.min(qi, 512));
          eFwdMain += encE;
          eBwdMain += encE + decE;
          eFwdIdx += 3 * Math.floor(qi / 2);
        }
      }
      var dkpBf = (cb.mode === 'DSA' && cb.sparse_enabled && cb.mla_absorbed) ? cb.d_k : (cb.d_k_train || cb.d_k);
      var dvpBf = (cb.mode === 'DSA' && cb.sparse_enabled && cb.mla_absorbed) ? cb.d_v : (cb.d_v_train || cb.d_v);
      var expFM = 2 * cb.H_q * (dkpBf + dvpBf) * eFwdMain;
      var expFI = 2 * cb.H_I * cb.d_I * eFwdIdx;
      var expBM = 2 * cb.H_q * (3 * dkpBf + 2 * dvpBf) * eBwdMain;
      var triples = [
        ['fwdMain', rBf.fwd_prefill.flops_main_total, expFM],
        ['fwdIdx', rBf.fwd_prefill.flops_idx_total, expFI],
        ['bwdMain', rBf.bwd_train.flops_model_total, expBM]
      ];
      for (var ti = 0; ti < triples.length; ti++) {
        var tTol = Math.max(1e-6, Math.abs(triples[ti][2]) * 1e-12);
        if (Math.abs(triples[ti][1] - triples[ti][2]) <= tTol) {
          bfPassed++;
        } else {
          bfFailed++;
          if (!bfFirstErr) bfFirstErr = bId + ' N=' + nLen + ' ' + triples[ti][0] + ' got=' + triples[ti][1] + ' exp=' + triples[ti][2];
        }
      }
    }
  }
  assert(bfFailed === 0 && bfPassed === 360, 'Sec 9.3: 360/360 independent brute-force i=1..N edge FLOPs checks match exactly' + (bfFirstErr ? (' -> ' + bfFirstErr) : ''));

  // 17c. Full 253-Combo CP8 Exact (n-1, n) Bracketing + Non-Monotonic SWA + CSA2 hsi_pool=0 Invariance
  var brHideTot = 0, brHideExact = 0, brHideErr = '';
  var brDecTot = 0, brDecExact = 0, brDecErr = '';
  PRESETS.ARCH_PRESETS.forEach(function (ap) {
    nonCustomHw.forEach(function (hItem) {
      var pBase = Engine.computeAll(arch(ap.id, { tp_size: 1, cp_size: 8, cp_scheme: 'ring_splitkv' }), hItem).inference_parallel.active;
      if (isFinite(pBase.n_hide)) {
        var nhInt = Math.ceil(pBase.n_hide);
        if (nhInt > 1024 && nhInt <= 4194304) {
          brHideTot++;
          var hLo = Engine.computeAll(arch(ap.id, { tp_size: 1, cp_size: 8, cp_scheme: 'ring_splitkv', N: nhInt - 1 }), hItem).inference_parallel.active.pre_comm_layer_ms <= 1e-10;
          var hHi = Engine.computeAll(arch(ap.id, { tp_size: 1, cp_size: 8, cp_scheme: 'ring_splitkv', N: nhInt }), hItem).inference_parallel.active.pre_comm_layer_ms <= 1e-10;
          if (!hLo && hHi) brHideExact++;
          else if (!brHideErr) brHideErr = ap.id + '@' + hItem.id + ' n=' + nhInt + ' (' + hLo + ',' + hHi + ')';
        }
      }
      if (isFinite(pBase.n_breakeven)) {
        var nbInt = Math.ceil(pBase.n_breakeven);
        if (nbInt > 1024 && nbInt <= 4194304) {
          brDecTot++;
          var dLo = Engine.computeAll(arch(ap.id, { tp_size: 1, cp_size: 8, cp_scheme: 'ring_splitkv', N: nbInt - 1 }), hItem).inference_parallel.active.dec_net_speedup >= 1.0 - 1e-12;
          var dHi = Engine.computeAll(arch(ap.id, { tp_size: 1, cp_size: 8, cp_scheme: 'ring_splitkv', N: nbInt }), hItem).inference_parallel.active.dec_net_speedup >= 1.0 - 1e-12;
          if (!dLo && dHi) brDecExact++;
          else if (!brDecErr) brDecErr = ap.id + '@' + hItem.id + ' n=' + nbInt + ' (' + dLo + ',' + dHi + ')';
        }
      }
    });
  });
  assert(brHideTot > 200 && brHideExact === brHideTot, 'Sec 7.1: 253-combo CP8 Ring n_hide exact (n-1,n) bracketing = ' + brHideExact + '/' + brHideTot + (brHideErr ? (' -> ' + brHideErr) : ''));
  assert(brDecTot > 150 && brDecExact === brDecTot, 'Sec 7.1: 253-combo CP8 Decode n_breakeven exact (n-1,n) bracketing = ' + brDecExact + '/' + brDecTot + (brDecErr ? (' -> ' + brDecErr) : ''));

  // Non-monotonic SWA Ring & Decode + CSA2 hsi_pool=0 N-invariance (Sec 7.2 & 7.3)
  var rSwaW512 = Engine.computeAll(arch('swa_hybrid', { swa_window: 512, N: 8192, cp_size: 8 }), H800).inference_parallel.active;
  assert(rSwaW512.n_hide === 8707 && rSwaW512.pre_ring_r_hide_step < 1.0 && rSwaW512.pre_comm_layer_ms > 0 && Engine.computeAll(arch('swa_hybrid', { swa_window: 512, N: 8706, cp_size: 8 }), H800).inference_parallel.active.pre_comm_layer_ms > 0 && Engine.computeAll(arch('swa_hybrid', { swa_window: 512, N: 8707, cp_size: 8 }), H800).inference_parallel.active.pre_comm_layer_ms === 0, 'Sec 7.2: Hybrid SWA Ring W=512 exposes SWA hop at N=8192 (R_step<1) and hits exact n_hide=8707');
  var rPureSwaH800 = Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, swa_window: 4096, cp_size: 8 }), H800).inference_parallel.active;
  assert(rPureSwaH800.n_hide === 6552, 'Sec 7.2: Pure SWA W=4096 H800 exact first Ring n_hide=6552 (not 32768)');
  var rPureSwaL40 = Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, swa_window: 4096, B: 32, cp_size: 8 }), L40S).inference_parallel.active;
  assert(Array.isArray(rPureSwaL40.n_hide_intervals) && rPureSwaL40.n_hide_intervals.length === 2 && rPureSwaL40.n_hide === 28257 && rPureSwaL40.n_hide_sustained === 36969 && Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, swa_window: 4096, B: 32, cp_size: 8, N: 32759 }), L40S).inference_parallel.active.pre_comm_layer_ms === 0 && Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, swa_window: 4096, B: 32, cp_size: 8, N: 32760 }), L40S).inference_parallel.active.pre_comm_layer_ms > 0, 'Sec 7.2: Pure SWA W=4096 L40S B=32 detects non-monotonic Ring hiding intervals [[28257,32759],[36969,Inf]]');
  var rHybDecB8 = Engine.computeAll(arch('swa_hybrid', { B: 8, cp_size: 8 }), H800).inference_parallel.active;
  assert(rHybDecB8.n_breakeven === 2643 && Engine.computeAll(arch('swa_hybrid', { B: 8, cp_size: 8, N: 2642 }), H800).inference_parallel.active.dec_net_speedup < 1.0 && Engine.computeAll(arch('swa_hybrid', { B: 8, cp_size: 8, N: 2643 }), H800).inference_parallel.active.dec_net_speedup >= 1.0, 'Sec 7.2: Hybrid SWA 3:1 B=8 Decode exact n_breakeven=2643 (includes SWA savings)');
  var rHybDec95 = Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 0.95, B: 8, cp_size: 8 }), H800).inference_parallel.active;
  assert(Array.isArray(rHybDec95.n_breakeven_intervals) && rHybDec95.n_breakeven_intervals.length === 2 && rHybDec95.n_breakeven === 2643 && rHybDec95.n_breakeven_sustained === 59908, 'Sec 7.2: Hybrid SWA 0.95 B=8 detects disjoint Decode benefit intervals [[2643,19815],[59908,Inf]]');
  assert(rSwaB8Cp8.inference_parallel.active.n_breakeven_interval[0] === 2643 && rSwaB8Cp8.inference_parallel.active.n_breakeven_interval[1] === 14267 && Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, B: 8, cp_size: 8, N: 14267 }), H800).inference_parallel.active.dec_net_speedup >= 1.0 && Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1.0, B: 8, cp_size: 8, N: 14268 }), H800).inference_parallel.active.dec_net_speedup < 1.0, 'Sec 7.2: Pure SWA B=8 exact bounded Decode interval [2643, 14267]');
  var rCsaNoHsi1M = Engine.computeAll(arch('csa2', { hsi_pool: 0, N: 1048576, cp_size: 8 }), H800).inference_parallel.active;
  var rCsaNoHsi4M = Engine.computeAll(arch('csa2', { hsi_pool: 0, N: 4194304, cp_size: 8 }), H800).inference_parallel.active;
  assert(rCsaNoHsi1M.n_breakeven === rCsaNoHsi4M.n_breakeven && Engine.computeAll(arch('csa2', { hsi_pool: 0, N: rCsaNoHsi1M.n_breakeven - 1, cp_size: 8 }), H800).inference_parallel.active.dec_net_speedup < 1.0 && Engine.computeAll(arch('csa2', { hsi_pool: 0, N: rCsaNoHsi1M.n_breakeven, cp_size: 8 }), H800).inference_parallel.active.dec_net_speedup >= 1.0, 'Sec 7.3: CSA2 hsi_pool=0 n_breakeven=' + rCsaNoHsi1M.n_breakeven + ' is strictly invariant to cfg.N (1M === 4M) and brackets (n-1,n)');

  // 17d. Full 253-Combo Property-Based Invariants (world_size <= p_ref, C1 bs_max_vram boundary, strict KaTeX 3,542/3,542)
  var propWorldOk = true, propWorldErr = '';
  var propC1Ok = true, propC1Err = '';
  var fullTexCount = 0, fullTexOk = true, fullTexErr = '';
  PRESETS.ARCH_PRESETS.forEach(function (ap) {
    nonCustomHw.forEach(function (hItem) {
      var r = Engine.computeAll(ap.config, hItem);
      var pLim = r.inference_parallel.p_ref;
      ['active', 'with_scale_up', 'without_scale_up'].forEach(function (rk) {
        var recObj = r.inference_parallel.recommended_strategy[rk];
        if (recObj && recObj.feasible && (recObj.world_size > pLim || (recObj.tp * recObj.cp) > pLim)) {
          propWorldOk = false;
          if (!propWorldErr) propWorldErr = ap.id + '@' + hItem.id + ' ' + rk + ' world=' + recObj.world_size + ' > ' + pLim;
        }
      });
      var bMax = r.memory_storage.bs_max_vram;
      if (bMax >= 1 && bMax <= 10000) {
        var rAtMax = Engine.computeAll(arch(ap.id, { B: bMax }), hItem);
        var rOverMax = Engine.computeAll(arch(ap.id, { B: bMax + 1 }), hItem);
        if (rAtMax.constraints_check[0].status !== 'pass' || rOverMax.constraints_check[0].status === 'pass') {
          propC1Ok = false;
          if (!propC1Err) propC1Err = ap.id + '@' + hItem.id + ' B_max=' + bMax + ' statuses=(' + rAtMax.constraints_check[0].status + ',' + rOverMax.constraints_check[0].status + ')';
        }
      }
      r.constraints_check.forEach(function (c) {
        [c.formula_latex, c.formula_live_latex].forEach(function (tex) {
          fullTexCount++;
          if (forbiddenRe.test(tex) || tex.indexOf('NaN') >= 0 || tex.indexOf('Infinity') >= 0) {
            fullTexOk = false;
            if (!fullTexErr) fullTexErr = ap.id + '@' + hItem.id + ' ' + c.id + ' invalid token';
          }
          try {
            katexLib.renderToString(tex, { displayMode: false, throwOnError: true, strict: true });
          } catch (e) {
            fullTexOk = false;
            if (!fullTexErr) fullTexErr = ap.id + '@' + hItem.id + ' ' + c.id + ': ' + e.message;
          }
        });
      });
    });
  });
  assert(propWorldOk, 'Property: all 253 combos enforce recommended_strategy.world_size <= p_ref across active/SU/PCIe' + (propWorldErr ? (' -> ' + propWorldErr) : ''));
  assert(propC1Ok, 'Property: all 253 combos satisfy exact C1 bs_max_vram boundary (B=B_max pass, B=B_max+1 warn/fail)' + (propC1Err ? (' -> ' + propC1Err) : ''));
  assert(fullTexOk && fullTexCount === 3542, 'Property: strict KaTeX (strict: true, throwOnError: true) passes all 3,542 formulas across 253 combos' + (fullTexErr ? (' -> ' + fullTexErr) : ''));

  // Contract #130 additive keys check on parallel EvalPoint
  var wave6bEvalKeys = [
    'dec_lookahead_speedup', 'dec_active_path_mode', 'dec_effective_speedup', 'dec_step_with_moe_speedup',
    'lookahead', 'idx_comm_topk_payload_bytes', 'resident_breakdown_per_gpu_gib',
    'n_hide_first', 'n_hide_sustained', 'n_hide_intervals', 'n_breakeven_sustained', 'n_breakeven_intervals'
  ];
  var w6bMissing = wave6bEvalKeys.filter(function (k) { return !(k in pMsa2B8Cp8); });
  assert(w6bMissing.length === 0, 'Contract #130: parallel EvalPoint exposes all Wave 6B fields (missing: ' + w6bMissing.join(',') + ')');

  // -------------------------------------------------------------------------
  // 18. Wave 7B Audit Regressions (review3.md Sec 2-9 & Contract #150)
  // -------------------------------------------------------------------------

  // 18.1 Sec 2.2(2): validateLayerTopology malformed vs valid partial-stage vs degraded CSA2
  var csa2RawBase = PRESETS.getArchById('csa2').config;
  var csa2BadPop = JSON.parse(JSON.stringify(csa2RawBase));
  csa2BadPop.layer_topology.groups.pop();
  var valBadPop = Engine.validateLayerTopology(csa2BadPop);
  assert(
    valBadPop.valid === false &&
    valBadPop.status === 'error' &&
    valBadPop.errors.some(function (e) { return e.code === 'TOPO_LAYER_SUM_MISMATCH' && e.path === 'layer_topology.groups'; }) &&
    valBadPop.errors.some(function (e) { return e.code === 'TOPO_UNKNOWN_STAGE' && e.path === 'layer_topology.decode_stages[1]'; }),
    'Sec 2.2(2)a: validateLayerTopology catches missing decoder group (sum=20!=40 & unknown stage)'
  );
  var csa2BadZeroSrc = JSON.parse(JSON.stringify(csa2RawBase));
  csa2BadZeroSrc.layer_topology.groups[1].kv_sources = 0;
  var valBadZero = Engine.validateLayerTopology(csa2BadZeroSrc);
  assert(
    valBadZero.valid === false &&
    valBadZero.errors.some(function (e) { return e.code === 'TOPO_UNBACKED_KV_CALLS' && e.path === 'layer_topology.groups[1].kv_sources'; }),
    'Sec 2.2(2)b: validateLayerTopology catches kv_sources=0 with active global calls'
  );
  var csa2PartialDec = JSON.parse(JSON.stringify(csa2RawBase));
  csa2PartialDec.layer_topology.decode_stages = ['decoder'];
  var valPartial = Engine.validateLayerTopology(csa2PartialDec);
  var valDefaultCsa2 = Engine.validateLayerTopology(csa2RawBase);
  assert(
    valDefaultCsa2.valid === true && valDefaultCsa2.status === 'ok' && valDefaultCsa2.is_partial_stage_eval === false &&
    valPartial.valid === true && valPartial.status === 'ok' && valPartial.is_partial_stage_eval === true,
    'Sec 2.2(2)c: validateLayerTopology distinguishes default CED CSA2 (is_partial_stage_eval=false) from partial decode_stages=[decoder] (true)'
  );
  var rCsa2Degraded = Engine.computeAll(arch('csa2', { layer_topology: null }), H800);
  assert(
    rCsa2Degraded.meta.has_layer_topology === false && rCsa2Degraded.meta.topology_degraded === true && rCsa2Degraded.meta.topology_validation.status === 'none',
    'Sec 2.2(2)d: CSA2 without layer_topology flags meta.topology_degraded=true'
  );

  // 18.2 Sec 2.3(1): Per-role FP8 indexer precision invariant to hsi_pool on H800 & A100
  var fp8H800PreMs = [];
  var fp8A100DecFullUs = [];
  [16384, 8192, 0].forEach(function (hp) {
    var rH = Engine.computeAll(arch('csa2', { hsi_pool: hp, idx_prec: 'FP8' }), H800);
    var rA = Engine.computeAll(arch('csa2', { hsi_pool: hp, idx_prec: 'FP8' }), A100);
    fp8H800PreMs.push(rH.fwd_prefill.t_idx_eff_ms);
    fp8A100DecFullUs.push(rA.fwd_decode.topo_breakdown.t_full_dec_layer_ms * 1000.0);
    if (hp === 8192) {
      assert(
        rH.indexer.role_prec.full.eff === 'FP8' && rH.indexer.role_prec.full.fallback === false &&
        rA.indexer.role_prec.full.eff === 'BF16' && rA.indexer.role_prec.full.fallback === true &&
        rA.indexer.role_prec.reindex.eff === 'BF16' && rA.indexer.role_prec.reindex.fallback === true,
        'Sec 2.3(1)a: indexer.role_prec resolves per-role FP8 on H800 and BF16 fallback on A100 independently of hsi_pool'
      );
    }
  });
  assertClose(fp8H800PreMs[0], 3413.542, 1e-3, 'Sec 2.3(1)b: H800 FP8 Encoder Full prefill idx latency is 3413.54 ms at hsi_pool=16K');
  assert(
    Math.abs(fp8H800PreMs[0] - fp8H800PreMs[1]) < 1e-9 && Math.abs(fp8H800PreMs[1] - fp8H800PreMs[2]) < 1e-9,
    'Sec 2.3(1)c: H800 FP8 Encoder Full prefill idx latency strictly invariant across hsi_pool 16K/8K/0'
  );
  assertClose(fp8A100DecFullUs[0], 131.783, 1e-3, 'Sec 2.3(1)d: A100 FP8 Decoder Full decode idx latency is 131.78 us (BF16 fallback)');
  assert(
    Math.abs(fp8A100DecFullUs[0] - fp8A100DecFullUs[1]) < 1e-9 && Math.abs(fp8A100DecFullUs[1] - fp8A100DecFullUs[2]) < 1e-9,
    'Sec 2.3(1)e: A100 FP8 Decoder Full decode idx latency strictly invariant across hsi_pool 16K/8K/0'
  );

  // 18.3 Sec 2.3(2): TopK exceeding HSI pool caps Reindex/Reuse & warns C6
  var rCsa2OverHsi = Engine.computeAll(arch('csa2', { B_k: 8, k: 2048, hsi_pool: 8192 }), H800);
  assertClose(rCsa2OverHsi.meta.T_active, 12416.0, 1e-6, 'Sec 2.3(2)a: CSA2 B_k=8 k=2048 hsi_pool=8192 caps Reindex/Reuse to 8192 (T_active=12416)');
  assert(
    rCsa2OverHsi.indexer.topk_exceeds_hsi_pool === true &&
    rCsa2OverHsi.indexer.hsi_topk_effective === 8192 &&
    rCsa2OverHsi.constraints_check[5].status === 'warn',
    'Sec 2.3(2)b: CSA2 TopK>hsi_pool flags topk_exceeds_hsi_pool=true, hsi_topk_effective=8192 and warns C6'
  );

  // 18.4 Sec 2.3(3) & Sec 8(3): Separate Full/HSI/Pos packing checks + topo C6 omits C_idx
  var rCsa2Pack32 = Engine.computeAll(arch('csa2', { k: 256, packed_32bit_topk: true }), H800);
  assert(
    rCsa2Pack32.indexer.hsi_blocks_total === 2048 &&
    rCsa2Pack32.indexer.full_scan_blocks_total === 131072 &&
    rCsa2Pack32.indexer.packed_32bit_hsi_ok === true &&
    rCsa2Pack32.indexer.packed_32bit_full_ok === false &&
    rCsa2Pack32.indexer.packed_32bit_pos_ok === false &&
    rCsa2Pack32.indexer.packed_32bit_ok === false &&
    rCsa2Pack32.constraints_check[5].status === 'fail',
    'Sec 2.3(3): CSA2 packed_32bit_topk=true detects Full-scan 131072>65536 overflow and fails C6 despite HSI 2048<=65536'
  );
  assert(
    rCsa2.constraints_check[5].formula_latex.indexOf('C_{\\mathrm{idx}}') < 0 &&
    rCsa2.constraints_check[5].hw_context.join(' ').indexOf('C_idx=') < 0,
    'Sec 8(3): CSA2 layer_topology C6 formula_latex & hw_context omit overridden C_idx'
  );

  // 18.5 Sec 3.2: Entry-independent full divisor hybrid enumeration & per-link selection
  var swPoolBase = { H_kv: 2, N: 196608, B: 256, vram_kv_budget_gib: 68 };
  var rSwFromTp4Cp2 = Engine.computeAll(arch('swa_hybrid', Object.assign({}, swPoolBase, { tp_size: 4, cp_size: 2 })), H800);
  var rSwFromTp2Cp4 = Engine.computeAll(arch('swa_hybrid', Object.assign({}, swPoolBase, { tp_size: 2, cp_size: 4 })), H800);
  var recSwA = rSwFromTp4Cp2.inference_parallel.recommended_strategy.active;
  var recSwB = rSwFromTp2Cp4.inference_parallel.recommended_strategy.active;
  assert(
    recSwA.feasible === true && recSwA.tp === 2 && recSwA.cp === 4 && Math.abs(recSwA.min_kv_per_gpu_gib - 63.75) < 1e-6 &&
    recSwB.feasible === true && recSwB.tp === 2 && recSwB.cp === 4 && Math.abs(recSwB.min_kv_per_gpu_gib - 63.75) < 1e-6 &&
    rSwFromTp4Cp2.inference_parallel.hybrid_candidates.length >= 2,
    'Sec 3.2: TP4xCP2 entry enumerates all proper divisors and finds feasible TP2xCP4 (63.75 GiB) identically to TP2xCP4 entry'
  );

  // 18.6 Sec 3.3: Constructive balanced-Q head allocator for TP (48Q/3KV TP4 -> j_max=2 -> 119 GiB FAIL)
  var alloc48_3_4 = Engine.allocateHeadPlacement(48, 3, 4);
  assert(
    alloc48_3_4.j_max === 2 && alloc48_3_4.total_kv_replicas === 6 && Math.abs(alloc48_3_4.kv_peak_ratio - (2 / 3)) < 1e-12 &&
    alloc48_3_4.ranks.length === 4 && alloc48_3_4.ranks[1].kv_count === 2 && alloc48_3_4.ranks[2].kv_count === 2,
    'Sec 3.3a: allocateHeadPlacement(48, 3, 4) constructs exact 4-rank table with j_max=2 and kv_peak_ratio=2/3'
  );
  var rHeadsTp4Cp2 = Engine.computeAll(arch('swa_hybrid', { H_q: 48, H_kv: 3, N: 65536, B: 256, swa_window: 8192, tp_size: 4, cp_size: 2, vram_kv_budget_gib: 68 }), H800);
  var rHeadsCp8 = Engine.computeAll(arch('swa_hybrid', { H_q: 48, H_kv: 3, N: 65536, B: 256, swa_window: 8192, cp_size: 8, vram_kv_budget_gib: 68 }), H800);
  assertClose(rHeadsTp4Cp2.inference_parallel.active.kv_per_gpu_gib, 119.0, 1e-6, 'Sec 3.3b: 48Q/3KV TP4xCP2 peak-rank KV is 119.0 GiB (not impossible 59.5 GiB)');
  assert(
    rHeadsTp4Cp2.constraints_check[0].status === 'fail' &&
    rHeadsTp4Cp2.inference_parallel.recommended_strategy.active.feasible === false &&
    rHeadsCp8.inference_parallel.recommended_strategy.active.feasible === false &&
    Math.abs(rHeadsTp4Cp2.inference_parallel.recommended_strategy.active.min_kv_per_gpu_gib - 85.0) < 1e-6 &&
    rHeadsTp4Cp2.inference_parallel.active.head_placement && rHeadsTp4Cp2.inference_parallel.active.head_placement.main.j_max === 2,
    'Sec 3.3c: 48Q/3KV fails C1 & reports feasible=false (min_kv=85.0 GiB) with exported head_placement table'
  );

  // 18.7 Sec 3.4: Unified PCIe-Only comm-overload gate & exact Prefill vs Decode phase reporting
  var rMhaUlyPcie = Engine.computeAll(arch('mha_64', { N: 8192, B: 4, cp_size: 8, cp_scheme: 'ulysses', scale_up_mode: 'force_off' }), H800);
  var recMhaUly = rMhaUlyPcie.inference_parallel.recommended_strategy.active;
  assert(
    rMhaUlyPcie.inference_parallel.active.pcie_comm_overload_fail === true &&
    rMhaUlyPcie.inference_parallel.active.comm_overload_phase === 'prefill' &&
    rMhaUlyPcie.constraints_check[6].status === 'fail' &&
    rMhaUlyPcie.constraints_check[6].recommendation.indexOf('Prefill') >= 0 &&
    recMhaUly.feasible === true && !(recMhaUly.cp === 8 && recMhaUly.cp_scheme === 'ulysses'),
    'Sec 3.4: mha_64 N=8192 CP8 ulysses force_off fails C7 with exact Prefill comm phase and is rejected by recommender'
  );

  // 18.8 Sec 4.2: 288-point active b_max_joint_zero_stall scan + active/single fields + compareHardwareMatrix
  var bmaxScanN = 0, bmaxScanMis = 0, bmaxScanHi = 0, bmaxScanLo = 0;
  [65536, 1048576].forEach(function (sN) {
    [1, 2, 4, 8].forEach(function (sP) {
      [1, 4, 8].forEach(function (sB) {
        [1, 2].forEach(function (sM) {
          [80, 85, 90, 100, 120, 160].forEach(function (sW) {
            var z = Engine.computeAll(arch('msa2', { N: sN, cp_size: sP, B: sB, lookahead_layers: sM, moe_window_us: sM === 1 ? 2 * sW : sW }), H800);
            var K = sN / (4 * sP);
            var x = z.inference_parallel.active;
            var idxT = sB * Math.max((2 * 16 * K * 128) / (0.125 * 989.5e6), (K * 72 + 4096 + K / 2) / 3350e3);
            var topT = (sP === 1) ? 0 : (0.7 * 2.8 * (1.75 + 0.6 * Math.log2(sP)) + (2 * (sP - 1) / sP) * sB * 512 / 170e3);
            var totT = idxT + topT + 80 + (sB * 2048 * 256 * 0.062) / (50000 * sP);
            var ok = (totT <= sW + 1e-9);
            bmaxScanN++;
            if (Math.abs(totT - z.indexer.lookahead_total_per_layer_us) > 1e-8 || z.indexer.lookahead_hidden !== ok || x.idx_lookahead_ok !== ok) {
              bmaxScanMis++;
            }
            var inJoint = (sB <= z.hw_envelope.operating_bounds.b_max_joint_zero_stall);
            if (inJoint !== (ok && sB <= x.bs_max_per_gpu)) {
              if (inJoint) bmaxScanHi++;
              else bmaxScanLo++;
            }
          });
        });
      });
    });
  });
  assert(
    bmaxScanN === 288 && bmaxScanMis === 0 && bmaxScanHi === 0 && bmaxScanLo === 0,
    'Sec 4.2a: 288-point MSA2 active-layout b_max_joint_zero_stall scan has 0 mismatches, 0 high, 0 low'
  );
  var rMsa2Cp8Ob = rMsa2Cp8Off.hw_envelope.operating_bounds;
  assert(
    rMsa2Cp8Ob.bounds_scope === 'parallel_active' && rMsa2Cp8Ob.active_tp === 1 && rMsa2Cp8Ob.active_cp === 8 &&
    rMsa2Cp8Ob.b_max_joint_zero_stall === rMsa2Cp8Ob.b_max_joint_zero_stall_active &&
    rMsa2Cp8Ob.b_max_joint_zero_stall_single === rMsa2.hw_envelope.operating_bounds.b_max_joint_zero_stall &&
    rMsa2Cp8Ob.b_max_joint_zero_stall > rMsa2Cp8Ob.b_max_joint_zero_stall_single,
    'Sec 4.2b: operating_bounds exports active layout bounds alongside *_single baselines'
  );
  var rZeroFetchStall = Engine.computeAll(arch('msa2', { N: 32768, B: 37, moe_window_us: 10, vram_kv_budget_gib: 32 }), H800);
  assert(
    rZeroFetchStall.constraints_check[5].status === 'warn' &&
    rZeroFetchStall.constraints_check[6].status === 'pass' &&
    rZeroFetchStall.constraints_check[6].recommendation.indexOf('C6') >= 0,
    'Sec 4.2c: zero-fetch indexer-only lookahead overflow warns C6 and keeps C7 pass with explicit C6 cross-reference'
  );
  var matCp8 = Engine.compareHardwareMatrix(arch('msa2', { cp_size: 8 }), [H800])[0];
  assert(
    matCp8.is_parallel_active === true && matCp8.active_cp === 8 &&
    Math.abs(matCp8.active_kv_gib - matCp8.kv_gib_single_gpu / 8) < 1e-6 &&
    matCp8.active_bs_max > matCp8.bs_max_single_gpu,
    'Sec 4.2d: compareHardwareMatrix exposes active_kv_gib/active_bs_max alongside single-GPU baselines'
  );

  // 18.9 Sec 4.3: CSA2 SSD ordered physical kv_sources[] conservation across m=0..4
  var csa2SsdM = [];
  for (var cm = 0; cm <= 4; cm++) {
    csa2SsdM.push(Engine.computeAll(arch('csa2', { lookahead_layers: cm, ssd_offload: true, lru_hit_rate: 0 }), H800));
  }
  var srcSizesMib = csa2SsdM[0].memory_storage.kv_sources.map(function (s) { return Math.round(s.storage_mib_single); });
  assert(
    srcSizesMib.join(',') === '144,144,144,288',
    'Sec 4.3a: CSA2 physical kv_sources[] ordered sizes are [144, 144, 144, 288] MiB'
  );
  var csa2ConserveOk = true;
  for (var cm2 = 0; cm2 <= 4; cm2++) {
    var ms = csa2SsdM[cm2].memory_storage;
    if (Math.abs((ms.resident_breakdown_gib.l0_l1_main + ms.kv_gib_ssd_single) * 1024.0 - 720.0) > 1e-6) {
      csa2ConserveOk = false;
    }
  }
  assert(csa2ConserveOk, 'Sec 4.3b: CSA2 SSD resident l0_l1_main + kv_gib_ssd_single === 720 MiB exact conservation for m=0..4');
  assertClose(csa2SsdM[2].memory_storage.resident_breakdown_gib.l0_l1_main * 1024.0, 288.0, 1e-4, 'Sec 4.3c: CSA2 m=2 pins 2x144=288 MiB encoder sources');
  assertClose(csa2SsdM[2].memory_storage.resident_breakdown_gib.hot_lru_pool * 1024.0, 13.5, 1e-4, 'Sec 4.3d: CSA2 m=2 hot_lru_pool is 4.5+9.0=13.5 MiB');
  assertClose(csa2SsdM[2].memory_storage.kv_gib_single, 0.462967, 1e-4, 'Sec 4.3e: CSA2 m=2 kv_gib_single is 0.462967 GiB (B_max=34)');
  assert(csa2SsdM[2].memory_storage.bs_max_vram === 34, 'Sec 4.3f: CSA2 m=2 bs_max_vram === 34');
  var msM4 = csa2SsdM[4].memory_storage;
  assert(
    msM4.kv_gib_ssd_single === 0 && msM4.resident_breakdown_gib.hot_lru_pool === 0 &&
    msM4.ssd_dwpd_100k === 0 && msM4.nvme_lat_us === 0 && msM4.t_fetch_layer_us === 0 &&
    msM4.pcie_step_mb_range[0] === 0 && msM4.pcie_step_mb_range[1] === 0,
    'Sec 4.3g: CSA2 m=4 pins all 4 sources with 0 SSD, 0 hot pool, 0 DWPD, 0 NVMe and pcie_step_mb_range=[0,0]'
  );

  // 18.10 Sec 5.2(1) & Sec 5.3: 368-point C1 zero-positive-headroom + 253/253 breakdown conservation
  var c1ScanChecks = 0, c1ScanWrong = 0, c1ScanPos = 0, c1ScanParts = 0, c1ScanSingleParts = 0;
  nonCustomHw.forEach(function (hwItem) {
    PRESETS.ARCH_PRESETS.forEach(function (ap) {
      var v = Engine.computeAll(arch(ap.id), hwItem).memory_storage;
      var sGpu = v.resident_breakdown_per_gpu_gib.l0_l1_main + v.resident_breakdown_per_gpu_gib.indexer + v.resident_breakdown_per_gpu_gib.hot_lru_pool + v.resident_breakdown_per_gpu_gib.swa_local;
      var sSingle = v.resident_breakdown_gib.l0_l1_main + v.resident_breakdown_gib.indexer + v.resident_breakdown_gib.hot_lru_pool + v.resident_breakdown_gib.swa_local;
      if (Math.abs(sGpu - v.active_per_gpu_kv_gib) > 1e-8) c1ScanParts++;
      if (Math.abs(sSingle - v.kv_gib_single) > 1e-8) c1ScanSingleParts++;
    });
    [[1, 1], [1, 8], [2, 4], [8, 1]].forEach(function (pair) {
      [16, 128].forEach(function (U) {
        var m = 2.2109375 / pair[1];
        var cap = 0.85 * hwItem.vram_gb;
        var hi = Math.floor(Math.min(U, cap) / m);
        [hi, hi + 1].forEach(function (B) {
          var z = Engine.computeAll(arch('msa2', { tp_size: pair[0], cp_size: pair[1], B: B, vram_kv_budget_gib: U }), hwItem);
          var c1 = z.constraints_check[0];
          var x = z.inference_parallel.active;
          var target = (B * m > cap) ? 'fail' : (B * m > U ? 'warn' : 'pass');
          var bdSum = x.resident_breakdown_per_gpu_gib.l0_l1_main + x.resident_breakdown_per_gpu_gib.indexer + x.resident_breakdown_per_gpu_gib.hot_lru_pool + x.resident_breakdown_per_gpu_gib.swa_local;
          c1ScanChecks++;
          if (Math.abs(c1.actual - B * m) > 1e-8 || x.bs_max_per_gpu !== hi || c1.status !== target || Math.abs(bdSum - B * m) > 1e-8) c1ScanWrong++;
          if (c1.status === 'fail' && c1.headroom_pct > 0) c1ScanPos++;
        });
      });
    });
  });
  assert(
    c1ScanChecks === 368 && c1ScanWrong === 0 && c1ScanPos === 0 && c1ScanParts === 0 && c1ScanSingleParts === 0,
    'Sec 5.2-5.3: 368-point C1 scan has 0 wrong, 0 FAIL-with-positive-headroom, and 253/253 exact breakdown conservation'
  );
  assert(
    rBud128B31.constraints_check[0].limit === rBud128B31.memory_storage.effective_kv_cap_gib &&
    rBud128B31.constraints_check[0].binding_limit_source === 'vram_85pct_policy' &&
    rBud128B31.constraints_check[0].headroom_pct < 0 &&
    rMsa2Hbm.memory_storage.resident_breakdown_if_offloaded_gib.hot_lru_pool > 0,
    'Sec 5.2-5.3b: C1 binds limit to effective_kv_cap_gib and exports resident_breakdown_if_offloaded_gib'
  );

  // 18.11 Sec 6.2: Residual local_swa_window on dense non-SWA non-compressed configs
  var rGqaLocP = Engine.computeAll(arch('gqa_8', { L: 1, N: 24576, local_swa_window: 8192, recompute_p: false }), H800);
  assertClose(rGqaLocP.bwd_train.p_saved_layer_peak_gib, 56.002, 1e-3, 'Sec 6.2: gqa_8 L=1 N=24576 local_swa_window=8192 recompute_p=false includes residual local stream (56.002 GiB)');
  assert(rGqaLocP.constraints_check[4].status === 'fail', 'Sec 6.2b: gqa_8 L=1 N=24576 local_swa_window=8192 recompute_p=false triggers C5 FAIL');

  // 18.12 Sec 6.3: Pure-SWA zero O_buf & compressed-K exact KV-Outer pairings over all N queries
  var rPureSwaSp = Engine.computeAll(arch('swa_hybrid', { swa_layer_ratio: 1, sparse_enabled: true }), H800);
  assert(
    rPureSwaSp.bwd_train.partial_buf_active_gib === 0 &&
    rPureSwaSp.fwd_prefill.bytes_partial_obuf_layer === 0 &&
    rPureSwaSp.constraints_check[4].status === 'pass',
    'Sec 6.3a: swa_hybrid swa_layer_ratio=1 sparse_enabled=true has 0 partial_buf & 0 obuf bytes (C5 pass)'
  );
  var bfCsaPairs = 0;
  for (var qi = 1; qi <= 16384; qi++) {
    bfCsaPairs += Math.min(128, Math.ceil(Math.floor(qi / 4) / 8));
  }
  assert(
    Engine.compressedBlockSparsePairings(16384, 4, 8, 128, true) === bfCsaPairs && bfCsaPairs === 1836672,
    'Sec 6.3b: compressedBlockSparsePairings(16384, 4, 8, 128, causal) === brute force 1,836,672'
  );
  var rV4CsaKvO = Engine.computeAll(arch('v4_csa', { N: 16384, B_k: 8, k: 128, traversal: 'KV-Outer' }), H800);
  assertClose(rV4CsaKvO.fwd_prefill.bytes_partial_obuf_layer, 2 * 1836672 * 128 * (512 * 2 + 4), 1e-6, 'Sec 6.3c: v4_csa KV-Outer partial O/LSE traffic sums over all N=16384 queries');
  assert(rV4CsaKvO.bwd_train.partial_buf_active_gib > 250 && rV4CsaKvO.constraints_check[4].status === 'fail', 'Sec 6.3d: v4_csa KV-Outer flags 257 GiB partial_buf and fails C5');

  // 18.13 Sec 6.4(a-d): d_v>d_k + VO-RoPE, non-causal KL, empty visible set NaN guard, auto Fwd traversal
  var r64a = Engine.computeAll(arch('csa2', { d_k: 512, d_v: 576, vo_rope: true, fwd_prec: 'BF16' }), H800);
  assert(r64a.bwd_train.shared_kv_slice_ok === false && r64a.constraints_check[4].status === 'fail', 'Sec 6.4(a): d_v>d_k under Shared-KV always fails C5 even when vo_rope=true & BF16');
  var r64b = Engine.computeAll(arch('msa2', { N: 1024, B_k: 128, k: 1, local_tokens: 128, causal: false, kl_bwd_enabled: true }), H800);
  assert(r64b.bwd_train.kl_bwd_ratio_pct === 0 && r64b.bwd_train.t_bwd_kl_ms === 0, 'Sec 6.4(b): non-causal forced current block k=1 yields 0% KL overhead');
  var r64c = Engine.computeAll(arch('v4_hca', { N: 64, local_swa_window: 0 }), H800);
  var nanCnt64c = 0;
  (function walkNan(o) {
    if (typeof o === 'number' && isNaN(o)) nanCnt64c++;
    else if (o && typeof o === 'object') {
      var ks = Object.keys(o);
      for (var wi = 0; wi < ks.length; wi++) walkNan(o[ks[wi]]);
    }
  })(r64c);
  assert(r64c.meta.empty_visible_set === true && r64c.bwd_train.empty_visible_set === true && r64c.bwd_train.t_bwd_main_ms === 0 && nanCnt64c === 0, 'Sec 6.4(c): v4_hca N=64 local_swa_window=0 flags empty_visible_set with 0 NaNs across entire output');
  var r64dAuto = Engine.computeAll(arch('msa_v1', { H_q: 87, H_kv: 1, chunk_Nc: 32768 }), H800);
  var r64dKv = Engine.computeAll(arch('msa_v1', { H_q: 87, H_kv: 1, chunk_Nc: 32768, traversal: 'KV-Outer' }), H800);
  assert(r64dAuto.bwd_train.recommended_fwd_traversal === 'Q-Outer' && r64dAuto.fwd_prefill.t_main_ms < r64dKv.fwd_prefill.t_main_ms, 'Sec 6.4(d): msa_v1 H_q=87 H_kv=1 auto selects cheaper Q-Outer (13598.8 ms < 14237.4 ms)');

  // 18.14 Sec 7.1 & 7.2: Packed-TopK split breakeven intervals & Ulysses post-A2A local KV replication
  var rDsaPack = Engine.computeAll(arch('dsa_v32', { N: 65536, B: 9, cp_size: 2, packed_32bit_topk: true }), H800).inference_parallel.active;
  assert(
    Array.isArray(rDsaPack.n_breakeven_intervals) && rDsaPack.n_breakeven_intervals.length === 2 &&
    rDsaPack.n_breakeven_intervals[0][0] === 64317 && rDsaPack.n_breakeven_intervals[0][1] === 65536 &&
    rDsaPack.n_breakeven_intervals[1][0] === 66726 && !isFinite(rDsaPack.n_breakeven_intervals[1][1]) &&
    rDsaPack.n_breakeven === 64317 && rDsaPack.n_breakeven_sustained === 66726 &&
    Engine.computeAll(arch('dsa_v32', { N: 64316, B: 9, cp_size: 2, packed_32bit_topk: true }), H800).inference_parallel.active.dec_net_speedup < 1.0 &&
    Engine.computeAll(arch('dsa_v32', { N: 64317, B: 9, cp_size: 2, packed_32bit_topk: true }), H800).inference_parallel.active.dec_net_speedup >= 1.0 &&
    Engine.computeAll(arch('dsa_v32', { N: 65536, B: 9, cp_size: 2, packed_32bit_topk: true }), H800).inference_parallel.active.dec_net_speedup >= 1.0 &&
    Engine.computeAll(arch('dsa_v32', { N: 65537, B: 9, cp_size: 2, packed_32bit_topk: true }), H800).inference_parallel.active.dec_net_speedup < 1.0 &&
    Engine.computeAll(arch('dsa_v32', { N: 66725, B: 9, cp_size: 2, packed_32bit_topk: true }), H800).inference_parallel.active.dec_net_speedup < 1.0 &&
    Engine.computeAll(arch('dsa_v32', { N: 66726, B: 9, cp_size: 2, packed_32bit_topk: true }), H800).inference_parallel.active.dec_net_speedup >= 1.0,
    'Sec 7.1: dsa_v32 B=9 CP=2 packed_32bit_topk=true exact intervals [[64317,65536],[66726,Inf]] verified at all 6 boundary points'
  );
  var rUlySuOn = Engine.computeAll(arch('msa2', { cp_size: 8, cp_scheme: 'ulysses' }), H800).inference_parallel.active;
  var rUlySuOff = Engine.computeAll(arch('msa2', { cp_size: 8, cp_scheme: 'ulysses', indexer_enabled: false }), H800).inference_parallel.active;
  var rUlyPcieOn = Engine.computeAll(arch('msa2', { cp_size: 8, cp_scheme: 'ulysses', scale_up_mode: 'force_off' }), H800).inference_parallel.active;
  assertClose(rUlySuOn.pre_net_speedup, 2.494, 2e-3, 'Sec 7.2a: MSA2 CP=8 Ulysses SU idx-on exact post-A2A pre_net_speedup = 2.494x');
  assertClose(rUlySuOff.pre_net_speedup, 0.823, 2e-3, 'Sec 7.2b: MSA2 CP=8 Ulysses SU idx-off exact post-A2A pre_net_speedup = 0.823x');
  assertClose(rUlyPcieOn.pre_net_speedup, 0.861, 2e-3, 'Sec 7.2c: MSA2 CP=8 Ulysses PCIe idx-on exact post-A2A pre_net_speedup = 0.861x');

  // 18.15 Strict KaTeX & zero full-width Chinese punctuation on all Wave 7B edge cases
  var w7bCases = [rCsa2Pack32, rCsa2OverHsi, rHeadsTp4Cp2, rMhaUlyPcie, rZeroFetchStall, csa2SsdM[2], csa2SsdM[4], rGqaLocP, rPureSwaSp, rV4CsaKvO, r64a, r64b, r64c, r64dAuto, rBud128B31];
  var w7bOk = true, w7bErr = '';
  w7bCases.forEach(function (resObj, rIdx) {
    resObj.constraints_check.forEach(function (c) {
      [c.formula_latex, c.formula_live_latex].forEach(function (tex) {
        if (forbiddenRe.test(tex) || tex.indexOf('NaN') >= 0 || tex.indexOf('Infinity') >= 0) {
          w7bOk = false;
          if (!w7bErr) w7bErr = 'case ' + rIdx + ' ' + c.id + ': invalid token';
        }
        try {
          katexLib.renderToString(tex, { displayMode: false, throwOnError: true, strict: true });
        } catch (err) {
          w7bOk = false;
          if (!w7bErr) w7bErr = 'case ' + rIdx + ' ' + c.id + ': ' + err.message;
        }
      });
    });
  });
  assert(w7bOk, 'Wave 7B: strict KaTeX (strict: true, throwOnError: true) passes all edge-case C1..C7 formulas' + (w7bErr ? (' -> ' + w7bErr) : ''));

  // -------------------------------------------------------------------------
  // 19. Fourth-Round Audit (review4.md Sec 2-8) Independent Regressions
  // -------------------------------------------------------------------------
  var H20_R4 = hw('h20_sxm');
  var VR_R4 = hw('vera_rubin_nvl72');
  var csa2BaseR4 = PRESETS.getArchById('csa2').config;

  // 19.1 Sec 2.1 (P0): Cross-group kv_source_group compress mismatch, null-safe groups[1]=null, & invalid-topo feasibility block
  var r4NullGrp = Engine.computeAll(arch('csa2', {
    layer_topology: { groups: [{ name: 'enc', stage: 'encoder', layers: 3, global_attn: true, kv_sources: 1 }, null] }
  }), H800);
  assert(
    r4NullGrp.meta.config_valid === false &&
    r4NullGrp.meta.diagnostic_preview_only === true &&
    r4NullGrp.meta.topology_validation.errors.some(function (e) { return e.code === 'TOPO_INVALID_GROUP'; }) &&
    r4NullGrp.constraints_check[0].status === 'fail' &&
    r4NullGrp.constraints_check[0].bottleneck_cause.indexOf('TOPO_INVALID_GROUP') >= 0 &&
    r4NullGrp.inference_parallel.recommended_strategy.with_scale_up.feasible === false &&
    r4NullGrp.inference_parallel.active.deployment_pass === false,
    'R4 Sec 2.1a: groups[1]=null returns TOPO_INVALID_GROUP without throw and blocks C1 & recommendation'
  );

  var r4CompMismatch = Engine.computeAll(arch('csa2', {
    L: 6,
    layer_topology: {
      prefill_groups: [0, 1],
      decode_groups: [0, 1, 2],
      groups: [
        { name: 'g0', stage: 'encoder', layers: 3, global_attn: true, kv_sources: 1, kv_compress: 1 },
        { name: 'g1', stage: 'encoder', layers: 2, global_attn: true, kv_sources: 1, kv_compress: 2 },
        { name: 'g2', stage: 'decoder', layers: 1, global_attn: true, kv_sources: 0, kv_compress: 1, kv_source_group: 1 }
      ]
    }
  }), H800);
  assert(
    r4CompMismatch.meta.config_valid === false &&
    r4CompMismatch.meta.topology_validation.errors.some(function (e) { return e.code === 'TOPO_INCOMPATIBLE_KV_SOURCE_COMPRESS'; }) &&
    r4CompMismatch.constraints_check[0].status === 'fail' &&
    r4CompMismatch.inference_parallel.recommended_strategy.with_scale_up.feasible === false,
    'R4 Sec 2.1b: cross-group kv_source_group compress mismatch (C=2 -> C=1) emits TOPO_INCOMPATIBLE_KV_SOURCE_COMPRESS & blocks feasible recommendation'
  );

  var r4ZeroSrc = Engine.computeAll(arch('csa2', {
    L: 4,
    layer_topology: {
      prefill_stages: ['encoder'],
      decode_stages: ['encoder'],
      groups: [{ name: 'enc', stage: 'encoder', layers: 4, global_attn: true, kv_sources: 0, kv_compress: 1, idx_full: 1 }]
    }
  }), H800);
  assert(
    r4ZeroSrc.meta.config_valid === false &&
    r4ZeroSrc.constraints_check[0].status === 'fail' &&
    r4ZeroSrc.inference_parallel.recommended_strategy.with_scale_up.feasible === false &&
    r4ZeroSrc.inference_parallel.active.feasible_status === 'fail',
    'R4 Sec 2.1c: zero-source invalid topology blocks C1 PASS & feasible recommendation'
  );

  // 19.2 Sec 2.3 (P1): Full-only topology HSI applicability, indexer_enabled=false HSI gating, non-topo Prefill full_scan_pool_build
  var r4FullOnlyPack = Engine.computeAll(arch('csa2', {
    L: 20,
    N: 1048576,
    B_k: 16,
    k: 256,
    hsi_pool: 16384,
    packed_32bit_topk: true,
    layer_topology: {
      prefill_stages: ['encoder'],
      decode_stages: ['encoder'],
      hsi_block_size: 16,
      index_topk: 4096,
      groups: [{ name: 'enc_full', stage: 'encoder', layers: 20, global_attn: true, kv_sources: 2, kv_compress: 1, idx_full: 2, idx_reindex: 0, idx_reuse: 18 }]
    }
  }), H800);
  assert(
    r4FullOnlyPack.indexer.hsi_applicable === false &&
    r4FullOnlyPack.indexer.hsi_blocks_total === null &&
    r4FullOnlyPack.indexer.full_scan_blocks_total === 65536 &&
    r4FullOnlyPack.indexer.packed_32bit_full_ok === true &&
    r4FullOnlyPack.indexer.packed_32bit_ok === true &&
    r4FullOnlyPack.constraints_check[5].status === 'pass',
    'R4 Sec 2.3a: Full-only topology marks hsi_applicable=false, hsi_blocks_total=null, full=65536 -> C6 PASS'
  );

  var r4IdxOff8k = Engine.computeAll(arch('csa2', { indexer_enabled: false, k: 2048, hsi_pool: 8192 }), H800);
  var r4IdxOff16k = Engine.computeAll(arch('csa2', { indexer_enabled: false, k: 2048, hsi_pool: 16384 }), H800);
  assert(
    r4IdxOff8k.fwd_decode.T_active === r4IdxOff16k.fwd_decode.T_active &&
    r4IdxOff8k.fwd_decode.flops_main_model === r4IdxOff16k.fwd_decode.flops_main_model &&
    r4IdxOff8k.indexer.topk_exceeds_hsi_pool === false &&
    r4IdxOff8k.indexer.hsi_applicable === false,
    'R4 Sec 2.3b: indexer_enabled=false disables HSI pool capping regardless of hsi_pool'
  );

  var r4Msa2PreIdx = Engine.computeAll(arch('msa2', { hsi_pool: 8192 }), H800);
  assert(r4Msa2PreIdx.indexer.prefill_idx_role === 'full_scan_pool_build', 'R4 Sec 2.3c: non-topo msa2 Prefill indexer reports prefill_idx_role=full_scan_pool_build');
  assertClose(r4Msa2PreIdx.fwd_prefill.flops_idx_total / 1e15, 38.280, 1e-3, 'R4 Sec 2.3c: non-topo msa2 Prefill indexer FLOPs = 38.280 PFLOP');

  // 19.3 Sec 3.1 (P0): Exact per-rank KV capacity summation & peak_rank_idx
  var r4PerRank = Engine.computeAll(arch('msa_v1', { H_q: 48, H_kv: 3, H_I: 1, N: 1572864, tp_size: 4, vram_kv_budget_gib: 68 }), H800);
  var prAct = r4PerRank.inference_parallel.active;
  var prSum = prAct.per_rank_kv_gib.reduce(function (a, b) { return a + b; }, 0);
  assert(
    prAct.per_rank_kv_gib.length === 4 &&
    Math.abs(prAct.per_rank_kv_gib[0] - 46.125) < 1e-6 &&
    Math.abs(prAct.per_rank_kv_gib[1] - 61.5) < 1e-6 &&
    Math.abs(prAct.per_rank_kv_gib[2] - 61.5) < 1e-6 &&
    Math.abs(prAct.per_rank_kv_gib[3] - 30.75) < 1e-6 &&
    prAct.peak_rank_idx === 1 &&
    Math.abs(prAct.kv_per_gpu_gib - 61.5) < 1e-6 &&
    Math.abs(prAct.kv_cluster_gib - 199.875) < 1e-6 &&
    Math.abs(prSum - prAct.kv_cluster_gib) < 1e-6 &&
    prAct.bs_max_per_gpu === 1 &&
    r4PerRank.constraints_check[0].status === 'pass' &&
    r4PerRank.memory_storage.peak_rank_idx === 1,
    'R4 Sec 3.1: msa_v1 H_q=48 H_kv=3 H_I=1 N=1.5M TP=4 per_rank=[46.125,61.5,61.5,30.75], peak=61.5 GiB PASS, cluster=199.875'
  );

  // 19.4 Sec 3.2 (P1): 256-pt H20 1x1 MMA identity scan & exact per-rank max Decode latency
  var r4H20Mismatches = 0;
  for (var hkv = 1; hkv <= 16; hkv++) {
    for (var nq = 1; nq <= 16; nq++) {
      var r256 = Engine.computeAll(arch('msa2', { H_kv: hkv, N_q: nq, tp_size: 1, cp_size: 1 }), H20_R4);
      var a256 = r256.inference_parallel.active;
      var padded256 = 0;
      for (var hj = 0; hj < hkv; hj++) {
        var qj = Math.floor(128 / hkv) + (hj < (128 % hkv) ? 1 : 0);
        padded256 += 128 * Math.ceil((qj * nq) / 128);
      }
      var eff256 = (128 * nq) / padded256;
      var expC3 = eff256 >= 0.999 ? 'pass' : (eff256 >= 0.5 ? 'warn' : 'fail');
      if (Math.abs(r256.fwd_decode.mma_util - eff256) > 1e-9 ||
          Math.abs(r256.fwd_decode.mma_util - a256.mma_util_loc) > 1e-9 ||
          r256.constraints_check[2].status !== expC3 ||
          Math.abs(a256.dec_net_speedup - 1.0) > 1e-9 ||
          Math.abs(a256.dec_lookahead_speedup - 1.0) > 1e-9) {
        r4H20Mismatches++;
      }
    }
  }
  assert(r4H20Mismatches === 0, 'R4 Sec 3.2a: 256-pt H20 msa2 H_kv=1..16 x N_q=1..16 1x1 scan has 0 MMA/C3/speedup mismatches');

  var r4Tp2Exact = Engine.computeAll(arch('msa2', { H_q: 3, H_kv: 1, tp_size: 2, cp_size: 1, indexer_enabled: false, ssd_offload: false, N: 65536, B: 1 }), H20_R4);
  assertClose(r4Tp2Exact.inference_parallel.active.dec_local_main_us, 0.793517, 1e-3, 'R4 Sec 3.2b: H20 msa2 H_q=3 H_kv=1 TP=2 exact per-rank dec_local_main_us = 0.7935 us (not 1.587 us)');

  // 19.5 Sec 3.3 (P1): Cross-link hybrid_tpxcp candidate_id uniqueness, Storage C7 FAIL gating, & Ulysses min-rank feasibility
  var r4Vr = Engine.computeAll(arch('mha_64', { tp_size: 4, cp_size: 8 }), VR_R4);
  var r4VrRecNo = r4Vr.inference_parallel.recommended_strategy.without_scale_up;
  var r4VrRowNo = r4Vr.inference_parallel.strategy_matrix.find(function (m) { return m.candidate_id === r4VrRecNo.candidate_id; });
  assert(
    r4VrRecNo.candidate_id === 'hybrid_tp4_cp8' &&
    r4VrRowNo && r4VrRowNo.tp === 4 && r4VrRowNo.cp === 8,
    'R4 Sec 3.3a: vera_rubin_nvl72 mha_64 without_scale_up candidate_id=hybrid_tp4_cp8 resolves to distinct TP4xCP8 matrix row'
  );

  var r4CrossLayouts = [
    { tp_size: 4, cp_size: 1 },
    { tp_size: 1, cp_size: 8 },
    { tp_size: 2, cp_size: 4 },
    { tp_size: 4, cp_size: 8 }
  ];
  var r4CrossErrs = 0;
  for (var cai = 0; cai < PRESETS.ARCH_PRESETS.length; cai++) {
    for (var chi = 0; chi < PRESETS.HARDWARE_PRESETS.length; chi++) {
      for (var cli = 0; cli < r4CrossLayouts.length; cli++) {
        var rCl = Engine.computeAll(Object.assign({}, PRESETS.ARCH_PRESETS[cai].config, r4CrossLayouts[cli]), PRESETS.HARDWARE_PRESETS[chi]);
        var ipCl = rCl.inference_parallel;
        var seenCids = {};
        for (var smi = 0; smi < ipCl.strategy_matrix.length; smi++) {
          var cid = ipCl.strategy_matrix[smi].candidate_id;
          if (!cid || seenCids[cid]) r4CrossErrs++;
          seenCids[cid] = true;
        }
        ['with_scale_up', 'without_scale_up'].forEach(function (lk) {
          var recLk = ipCl.recommended_strategy[lk];
          if (recLk && recLk.feasible && recLk.candidate_id) {
            var mRow = ipCl.strategy_matrix.find(function (m) { return m.candidate_id === recLk.candidate_id; });
            if (!mRow || mRow.tp !== recLk.tp || mRow.cp !== recLk.cp || mRow.cp_scheme !== recLk.cp_scheme) r4CrossErrs++;
          }
        });
      }
    }
  }
  assert(r4CrossErrs === 0, 'R4 Sec 3.3a-scan: 1,056-combo (12 arch x 22 hw x 4 layouts) cross-link candidate_id & uniqueness scan has 0 errors');

  var r4DsaSsd = Engine.computeAll(arch('dsa_v32', { cp_size: 8, ssd_offload: true }), H800);
  assert(
    r4DsaSsd.constraints_check[6].status === 'fail' &&
    r4DsaSsd.inference_parallel.active.storage_c7_fail === true &&
    r4DsaSsd.inference_parallel.active.deployment_pass === false &&
    r4DsaSsd.inference_parallel.active.feasible_status === 'warn' &&
    r4DsaSsd.inference_parallel.recommended_strategy.with_scale_up.status === 'warn' &&
    r4DsaSsd.inference_parallel.recommended_strategy.with_scale_up.deployment_pass === false &&
    r4DsaSsd.inference_parallel.active.blocking_constraints.length >= 1,
    'R4 Sec 3.3b: dsa_v32 CP=8 ssd_offload=true surfaces storage_c7_fail & deployment_pass=false on active and recommended strategy'
  );

  var r4UlyMin = Engine.computeAll(arch('gqa_8', { H_q: 7, H_kv: 1, tp_size: 2, cp_size: 4, cp_scheme: 'ulysses' }), H800);
  assert(
    r4UlyMin.inference_parallel.active.h_q_loc_min === 3 &&
    r4UlyMin.inference_parallel.active.ulysses_prefill_feasible === false &&
    r4UlyMin.constraints_check[6].status === 'fail',
    'R4 Sec 3.3c: Ulysses H_q=7 TP=2 CP=4 checks h_q_loc_min=3 < CP=4 -> infeasible & C7 FAIL'
  );

  // 19.6 Sec 4.1 (P1): Stable source binding & active-stage vs persistent capacity separation
  var decOnlyTopoR4 = Object.assign({}, csa2BaseR4.layer_topology, { decode_stages: ['decoder'], index_topk: 512 });
  var r4DecM3 = Engine.computeAll(arch('csa2', { B_k: 128, k: 4, lookahead_layers: 3, lru_hit_rate: 0, ssd_offload: true, layer_topology: decOnlyTopoR4 }), H800);
  var r4DecM0 = Engine.computeAll(arch('csa2', { B_k: 128, k: 4, lookahead_layers: 0, lru_hit_rate: 0, ssd_offload: true, layer_topology: decOnlyTopoR4 }), H800);
  assertClose(r4DecM3.memory_storage.pcie_step_mb, 0.147456, 1e-5, 'R4 Sec 4.1a: decode_stages=[decoder] m=3 active pcie_step_mb = 0.147456 MB');
  assertClose(r4DecM3.memory_storage.t_fetch_layer_us, 82.94912, 1e-4, 'R4 Sec 4.1b: decode_stages=[decoder] m=3 unpinned source[3] fetch = 82.949 us');
  assertClose(r4DecM3.indexer.lookahead_active.crit_total_ms, 0.119544, 1e-3, 'R4 Sec 4.1c: decode_stages=[decoder] m=3 crit_total_ms = 0.11954 ms (includes front_block_ms=0.11767 ms)');
  assertClose(r4DecM3.indexer.lookahead_active.front_block_ms, 0.117673, 1e-3, 'R4 Sec 4.1c2: decode_stages=[decoder] m=3 front_block_ms = 0.11767 ms');
  assertClose(r4DecM0.memory_storage.pcie_step_mb, 0.147456, 1e-5, 'R4 Sec 4.1d: decode_stages=[decoder] m=0 excludes unexecuted encoder sources (0.147456 MB, not 0.5898 MB)');

  // 19.7 Sec 4.2 (P1): Unified per-GPU TPxCP PCIe/DMA scaling across engine, lookahead & solver
  var r4MsaTp4Ssd = Engine.computeAll(arch('msa_v1', { tp_size: 4, ssd_offload: true, lookahead_layers: 2, moe_window_us: 180, lru_hit_rate: 0.5 }), H800);
  assertClose(r4MsaTp4Ssd.memory_storage.active_pcie_step_mb_per_gpu, 20.447232, 1e-4, 'R4 Sec 4.2a: msa_v1 TP=4 SSD active_pcie_step_mb_per_gpu = 20.447 MB/card');
  assertClose(r4MsaTp4Ssd.memory_storage.active_pcie_layer_us, 10.48576, 1e-4, 'R4 Sec 4.2b: msa_v1 TP=4 SSD active_pcie_layer_us = 10.486 us/L');
  assertClose(r4MsaTp4Ssd.inference_parallel.active.lookahead.pending_per_layer_us, 170.635, 1e-3, 'R4 Sec 4.2c: msa_v1 TP=4 SSD lookahead pending = 170.635 us <= 180 us');
  assert(
    r4MsaTp4Ssd.inference_parallel.active.lookahead.lookahead_hidden === true &&
    r4MsaTp4Ssd.hw_envelope.operating_bounds.b_max_joint_zero_stall_active === 1,
    'R4 Sec 4.2d: msa_v1 TP=4 SSD hidden=true & b_max_joint_zero_stall_active=1'
  );

  // 19.8 Sec 4.3 (P1): Non-topology integer slot hot_pool <= backing
  var r4SlotOff = Engine.computeAll(arch('mha_64', { N: 1024, L: 38, B: 125, local_swa_window: 128, kv_seq_compress: 3, lookahead_layers: 0, vram_kv_budget_gib: 68, ssd_offload: false }), H800);
  var r4SlotOn = Engine.computeAll(arch('mha_64', { N: 1024, L: 38, B: 125, local_swa_window: 128, kv_seq_compress: 3, lookahead_layers: 0, vram_kv_budget_gib: 68, ssd_offload: true }), H800);
  assert(
    Math.abs(r4SlotOff.memory_storage.kv_gib_bin - 67.985535) < 1e-4 &&
    Math.abs(r4SlotOff.memory_storage.kv_gib_bin - r4SlotOn.memory_storage.kv_gib_bin) < 1e-9 &&
    r4SlotOn.constraints_check[0].status === 'pass',
    'R4 Sec 4.3: non-topo kv_seq_compress=3 hot pool uses exact integer floor(N/3) slots (67.9855 GiB PASS, never exceeds backing)'
  );

  // 19.9 Sec 4.4 (P1): Canonical 4-state lookahead (L=1, m=2 -> no_lookahead_layers)
  var r4L1M2 = Engine.computeAll(arch('msa2', { N: 65536, L: 1, lookahead_layers: 2 }), H800);
  var r4L1M2Cp2 = Engine.computeAll(arch('msa2', { N: 65536, L: 1, lookahead_layers: 2, cp_size: 2 }), H800);
  assert(
    r4L1M2.indexer.lookahead_state === 'no_lookahead_layers' &&
    r4L1M2.indexer.lookahead_applicable === false &&
    r4L1M2.constraints_check[5].status === 'pass' &&
    r4L1M2.hw_envelope.operating_bounds.b_max_joint_zero_stall === null &&
    r4L1M2Cp2.hw_envelope.operating_bounds.b_max_joint_zero_stall_active === null &&
    r4L1M2Cp2.inference_parallel.active.lookahead.lookahead_state === 'no_lookahead_layers',
    'R4 Sec 4.4: L=1 m=2 reports lookahead_state=no_lookahead_layers, C6 PASS, and null b_max_joint_zero_stall on 1x & CP=2'
  );

  // 19.10 Sec 5.1 (P1): Hybrid SWA per-layer-group Bwd Q-Outer tiling & Fwd Roofline sum (exact additivity!)
  var r4SwaFullOnly = Engine.computeAll(arch('swa_hybrid', { L: 17, swa_layer_ratio: 0, N: 65536, sparse_enabled: true, B_k: 16, k: 32, traversal: 'Q-Outer' }), H800);
  var r4SwaLocOnly = Engine.computeAll(arch('swa_hybrid', { L: 51, swa_layer_ratio: 1, N: 65536, sparse_enabled: true, B_k: 16, k: 32, traversal: 'Q-Outer' }), H800);
  var r4SwaMix = Engine.computeAll(arch('swa_hybrid', { L: 68, swa_layer_ratio: 0.75, N: 65536, sparse_enabled: true, B_k: 16, k: 32, traversal: 'Q-Outer' }), H800);
  assertClose(r4SwaMix.fwd_prefill.t_main_eff_ms, 794.736, 1e-3, 'R4 Sec 5.1a: swa_hybrid sparse Q-Outer per-group Fwd Roofline sum = 794.736 ms (not 458.0 ms)');
  assertClose(r4SwaMix.fwd_prefill.t_main_eff_ms, r4SwaFullOnly.fwd_prefill.t_main_eff_ms + r4SwaLocOnly.fwd_prefill.t_main_eff_ms, 1e-6, 'R4 Sec 5.1a2: swa_hybrid Fwd latency strictly additive (17L Full + 51L SWA === 68L Mix)');
  assertClose(r4SwaMix.bwd_train.io_q_total_mib, 2.991234, 1e-3, 'R4 Sec 5.1b: swa_hybrid sparse Q-Outer preserves Br=128 amortization on SWA layers (2.991 MiB, not 60.66 MiB)');
  assertClose(r4SwaMix.bwd_train.t_bwd_main_ms, 4588.000, 1e-3, 'R4 Sec 5.1c: swa_hybrid sparse Q-Outer per-group Bwd latency = 4588.0 ms');
  assertClose(r4SwaMix.bwd_train.t_bwd_main_ms, r4SwaFullOnly.bwd_train.t_bwd_main_ms + r4SwaLocOnly.bwd_train.t_bwd_main_ms, 1e-6, 'R4 Sec 5.1c2: swa_hybrid Bwd latency strictly additive (17L Full + 51L SWA === 68L Mix)');
  assertClose(r4SwaMix.inference_parallel.active.pre_net_speedup, 1.0, 1e-6, 'R4 Sec 5.1d: swa_hybrid sparse Q-Outer 1x1 pre_net_speedup === 1.0');

  // 19.11 Sec 5.2 (P1): Non-causal k=1 forced tail block exact edges
  assert(Engine.blockSparseEdgesNonCausal(4096, 192, 1) === 778240, 'R4 Sec 5.2a: blockSparseEdgesNonCausal(4096, 192, 1) === 778,240');
  var r4Tail = Engine.computeAll(arch('msa2', { L: 1, N: 4096, B: 214, B_k: 192, k: 1, local_tokens: 192, causal: false, kl_bwd_enabled: true, recompute_p: false }), H800);
  assertClose(r4Tail.bwd_train.p_saved_layer_peak_gib, 39.70703125, 1e-5, 'R4 Sec 5.2b: non-causal tail k=1 p_saved_layer_peak_gib = 39.707031 GiB (not 40.125 GiB)');
  assert(r4Tail.constraints_check[4].status === 'warn', 'R4 Sec 5.2c: non-causal tail k=1 C5 status = WARN (not FAIL)');

  // 19.12 Sec 5.3 (P1): CSA2 KV-Outer active vs full-stack workspace, pure SWA CED ignore, empty visible set null speedup
  var topoNoCapR4 = Object.assign({}, csa2BaseR4.layer_topology, { index_topk: null });
  var r4Kv128 = Engine.computeAll(arch('csa2', { N: 4096, B_k: 16, k: 128, traversal: 'KV-Outer', Br: 64, Bc: 32, fwd_prec: 'BF16', layer_topology: topoNoCapR4 }), H800);
  var r4Kv256 = Engine.computeAll(arch('csa2', { N: 4096, B_k: 16, k: 256, traversal: 'KV-Outer', Br: 64, Bc: 32, fwd_prec: 'BF16', layer_topology: topoNoCapR4 }), H800);
  assert(
    Math.abs(r4Kv128.bwd_train.partial_buf_active_gib - 32.125) < 1e-6 &&
    Math.abs(r4Kv256.bwd_train.partial_buf_active_gib - 32.125) < 1e-6 &&
    Math.abs(r4Kv256.bwd_train.partial_buf_full_stack_gib - 64.25) < 1e-6 &&
    r4Kv128.constraints_check[4].status === 'warn' &&
    r4Kv256.constraints_check[4].status === 'warn',
    'R4 Sec 5.3a: CSA2 KV-Outer k=128 vs 256 keeps active Prefill partial_buf=32.125 GiB (C5 WARN) and exports full-stack 64.25 GiB'
  );

  var r4PureSwaCed = Engine.computeAll(arch('swa_hybrid', { N: 65536, swa_layer_ratio: 1, ced_prefill_ratio: 0.5 }), H800);
  assert(
    r4PureSwaCed.meta.L_pre === 68 &&
    r4PureSwaCed.meta.ced_ignored_under_swa === true,
    'R4 Sec 5.3b: pure SWA ignores ced_prefill_ratio=0.5 (L_pre=68, ced_ignored_under_swa=true)'
  );

  var r4EmptyVis = Engine.computeAll(arch('v4_hca', { N: 64, local_swa_window: 0 }), H800);
  assert(
    r4EmptyVis.fwd_prefill.speedup_vs_dense_flops === null &&
    r4EmptyVis.constraints_check[5].status === 'warn' &&
    r4EmptyVis.constraints_check[5].actual_str.indexOf('N/A') >= 0,
    'R4 Sec 5.3c: empty visible set v4_hca N=64 W=0 returns speedup_vs_dense_flops=null and C6 N/A'
  );

  // 19.13 Sec 6.1 (P1): Exact residue-class staircase intervals on v4_hca C=6 [34780..34870]
  var r4Stair = Engine.computeAll(arch('v4_hca', { cp_size: 8, local_swa_window: 7936, kv_seq_compress: 6, B: 64, N: 34816 }), H800);
  var r4StairIvs = r4Stair.inference_parallel.active.n_breakeven_intervals;
  var r4StairMisses = 0;
  for (var nSt = 34780; nSt <= 34870; nSt++) {
    var ptSt = Engine.computeAll(arch('v4_hca', { cp_size: 8, local_swa_window: 7936, kv_seq_compress: 6, B: 64, N: nSt }), H800).inference_parallel.active;
    var actualPass = ptSt.dec_net_speedup >= 1.0 - 1e-12;
    var predPass = r4StairIvs.some(function (iv) { return nSt >= iv[0] && nSt <= iv[1]; });
    if (actualPass !== predPass) r4StairMisses++;
  }
  assert(
    r4StairMisses === 0 &&
    r4StairIvs.length === 6 &&
    r4StairIvs[0][0] === 34800 && r4StairIvs[0][1] === 34800 &&
    r4StairIvs[5][0] === 34830 && !isFinite(r4StairIvs[5][1]),
    'R4 Sec 6.1: v4_hca CP=8 W=7936 C=6 B=64 exact 6 staircase intervals verified with 0/91 misses on [34780..34870]'
  );

  // 19.14 Sec 6.2 (P1): Independent residual local_swa_window Ring CP halo comm & n_hide
  var r4Halo = Engine.computeAll(arch('v4_hca', { N: 1024, B: 64, cp_size: 8, scale_up_mode: 'force_off', local_swa_window: 1024 }), H800).inference_parallel.active;
  assert(
    r4Halo.swa_ring_hops === 7 &&
    r4Halo.pre_comm_raw_layer_ms >= 1.5947 &&
    r4Halo.pre_comm_layer_ms > 1.2 &&
    r4Halo.pre_ring_r_hide_step < 1.0 &&
    isFinite(r4Halo.n_hide),
    'R4 Sec 6.2a: v4_hca N=1024 B=64 CP=8 force_off W=1024 includes 7-hop residual SWA halo (>=1.595 ms raw, exposed > 1.2 ms)'
  );
  var r4HaloBelow = Engine.computeAll(arch('v4_hca', { N: r4Halo.n_hide - 1, B: 64, cp_size: 8, scale_up_mode: 'force_off', local_swa_window: 1024 }), H800).inference_parallel.active;
  var r4HaloAt = Engine.computeAll(arch('v4_hca', { N: r4Halo.n_hide, B: 64, cp_size: 8, scale_up_mode: 'force_off', local_swa_window: 1024 }), H800).inference_parallel.active;
  assert(
    r4HaloBelow.pre_ring_r_hide_step < 1.0 && r4HaloAt.pre_ring_r_hide_step >= 1.0 - 1e-9,
    'R4 Sec 6.2b: v4_hca residual halo n_hide exact boundary verified at (n_hide-1, n_hide)'
  );

  // 19.15 Sec 6.3 (P1): Partial decode_stages C6 role text & compareHardwareMatrix active timing fields
  var r4PartStage = Engine.computeAll(arch('csa2', { layer_topology: Object.assign({}, csa2BaseR4.layer_topology, { decode_stages: ['decoder'] }) }), H800);
  assert(
    r4PartStage.constraints_check[5].bottleneck_cause.indexOf('1 Dec Full + 4 Reindex') >= 0 &&
    r4PartStage.constraints_check[5].bottleneck_cause.indexOf('3 Enc Full') < 0,
    'R4 Sec 6.3a: decode_stages=[decoder] C6 bottleneck_cause prints active 1 Dec Full + 4 Reindex (no stale 3 Enc Full)'
  );
  var r4HwMat = Engine.compareHardwareMatrix(arch('msa2', { cp_size: 8 }), PRESETS.HARDWARE_PRESETS);
  var r4HwH800 = r4HwMat.find(function (r) { return r.hw && r.hw.id === 'h800_sxm'; });
  assertClose(r4HwH800.decode_lookahead_ms, 0.029667, 1e-3, 'R4 Sec 6.3b: compareHardwareMatrix retains single-GPU decode_lookahead_ms = 0.02967 ms');
  assertClose(r4HwH800.active_decode_lookahead_ms, 0.729775, 1e-3, 'R4 Sec 6.3c: compareHardwareMatrix exposes active_decode_lookahead_ms = 0.7298 ms at CP=8');
  assertClose(r4HwH800.active_prefill_s, 6.4422, 1e-3, 'R4 Sec 6.3d: compareHardwareMatrix exposes active_prefill_s = 6.442 s at CP=8');

  // 19.16 Strict KaTeX & zero forbidden full-width Chinese punctuation on all Wave 8B edge cases
  var w8bCases = [r4NullGrp, r4CompMismatch, r4ZeroSrc, r4FullOnlyPack, r4IdxOff8k, r4Msa2PreIdx, r4PerRank, r4Tp2Exact, r4Vr, r4DsaSsd, r4UlyMin, r4DecM3, r4DecM0, r4MsaTp4Ssd, r4SlotOn, r4L1M2, r4SwaMix, r4Tail, r4Kv256, r4PureSwaCed, r4EmptyVis, r4Stair, r4PartStage];
  var w8bOk = true, w8bErr = '';
  w8bCases.forEach(function (resObj, rIdx) {
    resObj.constraints_check.forEach(function (c) {
      [c.formula_latex, c.formula_live_latex].forEach(function (tex) {
        if (forbiddenRe.test(tex) || tex.indexOf('NaN') >= 0 || tex.indexOf('Infinity') >= 0) {
          w8bOk = false;
          if (!w8bErr) w8bErr = 'case ' + rIdx + ' ' + c.id + ': invalid token';
        }
        try {
          katexLib.renderToString(tex, { displayMode: false, throwOnError: true, strict: true });
        } catch (err) {
          w8bOk = false;
          if (!w8bErr) w8bErr = 'case ' + rIdx + ' ' + c.id + ': ' + err.message;
        }
      });
    });
  });
  assert(w8bOk, 'Wave 8B: strict KaTeX (strict: true, throwOnError: true) passes all 23 edge-case C1..C7 formulas' + (w8bErr ? (' -> ' + w8bErr) : ''));

  // -------------------------------------------------------------------------
  // 20. Multi-Phase x Multi-Precision SFU (C4) & Combine exp2 Regressions
  // -------------------------------------------------------------------------
  var SFU_GB300 = hw('gb300_nvl72');
  var SFU_VERA = hw('vera_rubin_nvl72');
  var SFU_5090 = hw('rtx_5090');

  // 20.1 RTX 5090 r_hw calibration (eff/raw ratio ~0.51x, aligned with RTX 4090 / PRO Blackwell)
  var rtx5090EffRaw = (SFU_5090.bf16_tflops / SFU_5090.r_hw_bf16) / SFU_5090.sfu_texps;
  assert(
    SFU_5090.r_hw_bf16 === 256 && SFU_5090.r_hw_fp8 === 512 && SFU_5090.r_hw_fp4 === 1024 &&
    rtx5090EffRaw >= 0.45 && rtx5090EffRaw <= 0.56,
    'C4 SFU: RTX 5090 r_hw calibrated to 256/512/1024 (eff/raw=' + rtx5090EffRaw.toFixed(2) + 'x)'
  );

  // 20.2 MSA v1 on GB300 (BF16 default) exposes legacy BF16 narrow-head trap + KV-Outer Combine exp2 + NVFP4 35.3% FAIL
  var rMsa1Gb300 = Engine.computeAll(arch('msa_v1'), SFU_GB300);
  var c4Msa1Gb300 = rMsa1Gb300.constraints_check[3];
  var bdMsa1Gb300 = c4Msa1Gb300.sfu_breakdown;
  assert(
    c4Msa1Gb300.status === 'warn' &&
    bdMsa1Gb300.legacy_bf16_trap === true &&
    bdMsa1Gb300.worst_active_phase === 'prefill' &&
    Math.abs(bdMsa1Gb300.phases.prefill.exp_mult - (1.0 + 1.0 / 128.0)) < 1e-6 &&
    bdMsa1Gb300.low_prec_worst_prec === 'FP4' &&
    Math.abs(bdMsa1Gb300.low_prec_worst_eta - (512.0 / (1.0 + 1.0 / 128.0)) / 1440.0) < 1e-4 &&
    c4Msa1Gb300.util_pct > 200.0 &&
    c4Msa1Gb300.direction_label.indexOf('85%') >= 0 &&
    c4Msa1Gb300.hw_mitigation[2].indexOf('NVFP4') >= 0 &&
    c4Msa1Gb300.hw_mitigation[2].indexOf('720') >= 0,
    'C4 SFU: MSA v1 @ GB300 flags BF16 narrow-head trap (WARN), NVFP4 35.3% FAIL, KV-Outer 1+1/128 exp2, unclamped coverage, and NVFP4 720 2-CTA mitigation'
  );

  // 20.3 MSA v1 on H800: default BF16 warns FP8 49.6%; FP8 active fails; KL teacher backward fails even in BF16 (256/512=50%)
  var rMsa1H800 = Engine.computeAll(arch('msa_v1'), H800);
  var rMsa1H800Fp8 = Engine.computeAll(arch('msa_v1', { fwd_prec: 'FP8', kv_prec: 'FP8' }), H800);
  var rMsa1H800Kl = Engine.computeAll(arch('msa_v1', { kl_bwd_enabled: true }), H800);
  assert(
    rMsa1H800.constraints_check[3].status === 'warn' &&
    rMsa1H800.constraints_check[3].sfu_breakdown.low_prec_worst_prec === 'FP8' &&
    rMsa1H800Fp8.constraints_check[3].status === 'fail' &&
    rMsa1H800Fp8.constraints_check[3].sfu_breakdown.worst_active_eta < 0.50 &&
    rMsa1H800Kl.constraints_check[3].status === 'fail' &&
    rMsa1H800Kl.constraints_check[3].sfu_breakdown.worst_active_phase === 'kl_bwd' &&
    Math.abs(rMsa1H800Kl.constraints_check[3].sfu_breakdown.worst_active_eta - 0.50) < 1e-6,
    'C4 SFU: MSA v1 @ H800 catches BF16->FP8 trap (WARN), active FP8 (FAIL 49.6%), and KL teacher bwd without PV (FAIL 50.0%)'
  );

  // 20.4 KV-Outer B_k=1 halves effective Prefill rho_SFU (e_exp = 1 + 1/1 = 2.0)
  var rMsa1Bk1 = Engine.computeAll(arch('msa_v1', { B_k: 1, k: 4096, traversal: 'KV-Outer' }), H800);
  assertClose(rMsa1Bk1.fwd_prefill.combine_exp_mult, 2.0, 1e-6, 'C4 SFU: KV-Outer B_k=1 has exact e_exp = 2.0');
  assertClose(rMsa1Bk1.fwd_prefill.flops_per_exp, 256.0, 1e-6, 'C4 SFU: KV-Outer B_k=1 halves rho_pre to 256 FLOPs/exp');
  assert(rMsa1Bk1.constraints_check[3].status === 'fail', 'C4 SFU: MSA v1 KV-Outer B_k=1 @ H800 BF16 fails (256/512 = 50%)');

  // 20.5 MLA V3 multi-phase SFU: Decode absorbed (2176, 100%) vs Prefill non-absorbed (640/1024 = 62.5% WARN!)
  var rMlaH800 = Engine.computeAll(arch('mla_v3'), H800);
  var rMlaVera = Engine.computeAll(arch('mla_v3'), SFU_VERA);
  var rMlaGb300 = Engine.computeAll(arch('mla_v3'), SFU_GB300);
  assert(
    rMlaH800.constraints_check[3].status === 'warn' &&
    rMlaH800.constraints_check[3].sfu_breakdown.worst_active_phase === 'prefill' &&
    Math.abs(rMlaH800.constraints_check[3].sfu_breakdown.phases.prefill.eta - 0.625) < 1e-6 &&
    Math.abs(rMlaH800.constraints_check[3].sfu_breakdown.phases.decode.eta - 1.0) < 1e-6 &&
    rMlaVera.constraints_check[3].status === 'warn' &&
    rMlaGb300.constraints_check[3].status === 'pass' &&
    rMlaGb300.constraints_check[3].sfu_breakdown.fp8_to_fp4_risk === true,
    'C4 SFU: MLA V3 surfaces non-absorbed Prefill 62.5% WARN on H800/Vera Rubin and passes GB300 FP8 with NVFP4 advisory'
  );

  // 20.6 DSA V3.2 absorbed (PASS 2176) vs unabsorbed (WARN 62.5%) + ReLU indexer zero-exp note
  var rDsaH800Abs = Engine.computeAll(arch('dsa_v32'), H800);
  var rDsaH800NoAbs = Engine.computeAll(arch('dsa_v32', { mla_absorbed: false }), H800);
  assert(
    rDsaH800Abs.constraints_check[3].status === 'pass' &&
    rDsaH800Abs.constraints_check[3].sfu_breakdown.indexer_sfu.has_indexer === true &&
    rDsaH800Abs.constraints_check[3].sfu_breakdown.indexer_sfu.uses_exp === false &&
    rDsaH800NoAbs.constraints_check[3].status === 'warn' &&
    rDsaH800NoAbs.constraints_check[3].sfu_breakdown.worst_active_phase === 'prefill',
    'C4 SFU: DSA V3.2 absorbed passes (2176) with exp-free ReLU indexer, unabsorbed warns Prefill 62.5%'
  );

  // 20.7 GQA-8 & SWA Hybrid FP8 on H800 actually hit Prefill SFU bottleneck (FAIL 50%, BN=SFU)
  var rGqaH800Sfu = Engine.computeAll(arch('gqa_8'), H800);
  var rSwaH800Sfu = Engine.computeAll(arch('swa_hybrid'), H800);
  assert(
    rGqaH800Sfu.constraints_check[3].status === 'fail' &&
    rGqaH800Sfu.constraints_check[3].sfu_breakdown.phases.prefill.is_actual_bottleneck === true &&
    rGqaH800Sfu.constraints_check[3].sfu_breakdown.phases.decode.is_actual_bottleneck === false &&
    rSwaH800Sfu.constraints_check[3].status === 'fail' &&
    rSwaH800Sfu.constraints_check[3].sfu_breakdown.phases.prefill.is_actual_bottleneck === true,
    'C4 SFU: GQA-8 & SWA Hybrid FP8 @ H800 FAIL (50%) and distinguish Prefill SFU-Bound vs Decode BW-masked'
  );

  // 20.8 MSA2 (PASS 87.5% H800, PASS 100% GB300 FP8 w/ NVFP4 62.2% advisory, Split-KV CP=8 exp mult) + V4 CSA/CSA2 (2048 immune even on Vera Rubin NVFP4)
  var rMsa2Gb300Cp8 = Engine.computeAll(arch('msa2', { cp_size: 8, cp_scheme: 'ring' }), SFU_GB300);
  var rCsa2Vera = Engine.computeAll(arch('csa2'), SFU_VERA);
  assert(
    rMsa2Gb300Cp8.constraints_check[3].status === 'pass' &&
    rMsa2Gb300Cp8.fwd_decode.split_kv_exp_mult > 1.0 &&
    rMsa2Gb300Cp8.constraints_check[3].sfu_breakdown.fp8_to_fp4_risk === true &&
    rCsa2Vera.constraints_check[3].status === 'pass' &&
    rCsa2Vera.constraints_check[3].sfu_breakdown.low_prec_risk === false &&
    rCsa2Vera.constraints_check[3].sfu_breakdown.precision_matrix.every(function (p) { return p.status === 'pass'; }),
    'C4 SFU: MSA2 Split-KV CP=8 tracks combine exp2 & NVFP4 risk; CSA2 (2048) immune across BF16/FP8/NVFP4 on Vera Rubin'
  );

  // 20.9 Strict KaTeX check on ALL new C4 live formulas across all 10 archs x 4 key GPUs + edge cases
  var sfuTexOk = true, sfuTexErr = '';
  var sfuTestGpus = [H800, B200, SFU_GB300, SFU_VERA];
  var sfuExtraRes = [rMsa1H800Fp8, rMsa1H800Kl, rMsa1Bk1, rDsaH800NoAbs, rMsa2Gb300Cp8];
  PRESETS.ARCH_PRESETS.filter(function (a) { return !a.is_custom; }).forEach(function (a) {
    sfuTestGpus.forEach(function (g) {
      sfuExtraRes.push(Engine.computeAll(a.config, g));
    });
  });
  sfuExtraRes.forEach(function (resObj, idx) {
    var c4 = resObj.constraints_check[3];
    [c4.formula_latex, c4.formula_live_latex].forEach(function (tex) {
      if (forbiddenRe.test(tex) || tex.indexOf('NaN') >= 0 || tex.indexOf('Infinity') >= 0) {
        sfuTexOk = false;
        if (!sfuTexErr) sfuTexErr = 'case ' + idx + ' invalid token in ' + tex;
      }
      try {
        katexLib.renderToString(tex, { displayMode: false, throwOnError: true, strict: true });
      } catch (err) {
        sfuTexOk = false;
        if (!sfuTexErr) sfuTexErr = 'case ' + idx + ' ' + err.message;
      }
    });
  });
  assert(sfuTexOk, 'C4 SFU: strict KaTeX (strict: true, throwOnError: true) passes all 45 multi-phase/multi-precision C4 formulas' + (sfuTexErr ? (' -> ' + sfuTexErr) : ''));

  // -------------------------------------------------------------------------
  // 21. Training & Inference Communication Constraints, Parallelism & PD Disagg
  // -------------------------------------------------------------------------
  var COMM_GB300 = hw('gb300_nvl72');
  var COMM_VERA = hw('vera_rubin_nvl72');
  var COMM_PRO6000 = hw('rtx_pro_6000_bw');

  // 21.1 All 24 HARDWARE_PRESETS carry valid Scale-Up domain & Scale-Out RDMA metadata
  var hwCommMetaOk = true;
  var hwCommMetaErr = '';
  PRESETS.HARDWARE_PRESETS.forEach(function (p) {
    var dom = p.scale_up_domain_size;
    var expectedDom = (p.id.indexOf('nvl72') >= 0) ? 72 : (p.has_nvlink ? 8 : 1);
    if (dom !== expectedDom) {
      hwCommMetaOk = false;
      if (!hwCommMetaErr) hwCommMetaErr = p.id + ' domain=' + dom + ' expected ' + expectedDom;
    }
    if (!(typeof p.scale_out_gbs === 'number' && isFinite(p.scale_out_gbs) && p.scale_out_gbs > 0) ||
        !(typeof p.scale_out_lat_us === 'number' && isFinite(p.scale_out_lat_us) && p.scale_out_lat_us > 0) ||
        !(typeof p.scale_out_proto === 'string' && p.scale_out_proto.length > 0) ||
        forbiddenRe.test(p.scale_out_proto)) {
      hwCommMetaOk = false;
      if (!hwCommMetaErr) hwCommMetaErr = p.id + ' invalid scale_out metadata';
    }
  });
  assert(hwCommMetaOk, 'Sec 21.1: All 24 HARDWARE_PRESETS carry valid scale_up_domain_size (72/8/1), scale_out_gbs, scale_out_lat_us & scale_out_proto' + (hwCommMetaErr ? (' -> ' + hwCommMetaErr) : ''));

  // 21.2 normalizeConfig({}) returns exactly 74 canonical keys & constraints_check stays length 7
  var normEmpty = Engine.normalizeConfig({});
  var normKeysCount = Object.keys(normEmpty).length;
  var new9Keys = [
    'workload_mode', 'train_tp_size', 'train_cp_size', 'train_cp_scheme',
    'train_usp_ulysses', 'train_sp_enabled', 'dp_attn_enabled', 'pd_disagg_enabled', 'scale_out_bw_gbs'
  ];
  var hasAll9 = new9Keys.every(function (k) { return Object.prototype.hasOwnProperty.call(normEmpty, k); });
  assert(normKeysCount === 74 && hasAll9, 'Sec 21.2: normalizeConfig({}) returns exactly 74 canonical keys (65 legacy + 9 new, got ' + normKeysCount + ')');
  assert(rMsa2.constraints_check.length === 7 && rMha.constraints_check.length === 7, 'Sec 21.2: constraints_check.length === 7 remains untouched');

  // 21.3 Training Parallelism: MHA-64 (128K P=8 Ulysses vs ZigZag; 1M CP=64 Ring RDMA vs USP 8x8)
  var rTrMhaUly8 = Engine.computeAll(arch('mha_64', { N: 131072, train_cp_size: 8, train_cp_scheme: 'ulysses', workload_mode: 'training' }), H800);
  var rTrMhaZz8 = Engine.computeAll(arch('mha_64', { N: 131072, train_cp_size: 8, train_cp_scheme: 'zigzag_ring', workload_mode: 'training' }), H800);
  assert(
    rTrMhaUly8.training_parallel.active.kv_dup_ulysses === 1 &&
    rTrMhaUly8.training_parallel.active.cp_comm_bytes_layer < rTrMhaZz8.training_parallel.active.cp_comm_bytes_layer,
    'Sec 21.3a: mha_64 128K CP=8 Ulysses has dup=1x and smaller comm volume than ZigZag Ring'
  );
  assertClose(rTrMhaUly8.training_parallel.active.cp_comm_bytes_layer / 1e6, 1879.048, 2e-3, 'Sec 21.3a: mha_64 128K CP=8 Ulysses comm (1879.0 MB)');
  assertClose(rTrMhaZz8.training_parallel.active.cp_comm_bytes_layer / 1e6, 11274.289, 2e-3, 'Sec 21.3a: mha_64 128K CP=8 ZigZag Ring comm (11274.3 MB)');

  var rTrMhaZz64 = Engine.computeAll(arch('mha_64', { N: 1048576, train_cp_size: 64, train_cp_scheme: 'zigzag_ring', workload_mode: 'training' }), H800);
  var rTrMhaRing64 = Engine.computeAll(arch('mha_64', { N: 1048576, train_cp_size: 64, train_cp_scheme: 'ring', workload_mode: 'training' }), H800);
  var rTrMhaUsp64 = Engine.computeAll(arch('mha_64', { N: 1048576, train_cp_size: 64, train_cp_scheme: 'usp', train_usp_ulysses: 8, workload_mode: 'training' }), H800);
  assert(
    rTrMhaZz64.training_parallel.crosses_scale_up_domain === true &&
    rTrMhaZz64.training_parallel.active.r_hide_fwd < 1.0 &&
    rTrMhaRing64.training_parallel.active.causal_load_imbalance_x > 1.5 &&
    rTrMhaRing64.training_parallel.active.train_net_speedup < 40.0,
    'Sec 21.3b: mha_64 1M CP=64 H800 crosses Scale-Up domain; pure ZigZag Ring RDMA is fwd comm-bound (R_fwd<1) and naive Ring suffers causal imbalance'
  );
  assert(
    rTrMhaUsp64.training_parallel.usp_u === 8 &&
    rTrMhaUsp64.training_parallel.usp_r === 8 &&
    rTrMhaUsp64.training_parallel.active.usp_breakdown &&
    rTrMhaUsp64.training_parallel.active.usp_breakdown.inter_ring_kv_scale === 0.125 &&
    rTrMhaUsp64.training_parallel.active.r_hide_fwd > 5.0 &&
    rTrMhaUsp64.training_parallel.active.train_net_speedup > rTrMhaZz64.training_parallel.active.train_net_speedup &&
    rTrMhaUsp64.training_parallel.active.train_net_speedup > 60.0 &&
    rTrMhaUsp64.training_parallel.active.feasible_status === 'pass',
    'Sec 21.3b: mha_64 1M USP 8u x 8r cuts inter-node Ring 8x and recovers >60x net speedup (PASS)'
  );

  // 21.4 Training Parallelism: GQA-8 (TP=8+SP vs ZigZag Ring) & SWA Hybrid bounded halo hops
  var rTrGqaTp8 = Engine.computeAll(arch('gqa_8', { N: 131072, train_tp_size: 8, train_sp_enabled: true, workload_mode: 'training' }), H800);
  var rTrGqaZz8 = Engine.computeAll(arch('gqa_8', { N: 131072, train_cp_size: 8, train_cp_scheme: 'zigzag_ring', workload_mode: 'training' }), H800);
  var rTrSwaZz8 = Engine.computeAll(arch('swa_hybrid', { N: 131072, train_cp_size: 8, train_cp_scheme: 'zigzag_ring', workload_mode: 'training' }), H800);
  assert(
    rTrGqaTp8.training_parallel.active.kv_dup_main === 1 &&
    rTrGqaTp8.training_parallel.active.sp_enabled === true &&
    rTrGqaZz8.training_parallel.active.cp_comm_bytes_layer < rTrGqaTp8.training_parallel.active.tp_comm_bytes_layer &&
    rTrGqaZz8.training_parallel.active.r_hide_bwd > 10.0,
    'Sec 21.4a: gqa_8 128K TP=8+SP preserves 1x KV dup while ZigZag Ring CP=8 hides backward cleanly with lower per-layer comm'
  );
  assertClose(rTrGqaTp8.training_parallel.active.tp_comm_bytes_layer / 1e6, 7516.193, 2e-3, 'Sec 21.4a: gqa_8 128K TP=8+SP Attn F+B comm (7516.2 MB)');
  assertClose(rTrGqaZz8.training_parallel.active.cp_comm_bytes_layer / 1e6, 1409.286, 2e-3, 'Sec 21.4a: gqa_8 128K ZigZag Ring CP=8 comm (1409.3 MB)');
  assert(
    rTrSwaZz8.training_parallel.active.swa_halo_hops === 1 &&
    rTrSwaZz8.training_parallel.active.cp_comm_bytes_layer < rTrGqaZz8.training_parallel.active.cp_comm_bytes_layer * 0.35,
    'Sec 21.4b: swa_hybrid 128K CP=8 bounds SWA halo to 1 hop and cuts CP comm >65% vs gqa_8'
  );

  // 21.5 Training & Inference Parallelism: MLA V3 Latent Ring vs Ulysses (anti-Ulysses) + DP-Attention
  var rTrMlaZz8 = Engine.computeAll(arch('mla_v3', { N: 131072, train_cp_size: 8, train_cp_scheme: 'zigzag_ring', workload_mode: 'training' }), H800);
  var rTrMlaUly8 = Engine.computeAll(arch('mla_v3', { N: 131072, train_cp_size: 8, train_cp_scheme: 'ulysses', workload_mode: 'training' }), H800);
  assertClose(rTrMlaZz8.training_parallel.active.cp_comm_bytes_layer / 1e6, 396.362, 2e-3, 'Sec 21.5a: mla_v3 128K Latent ZigZag Ring CP=8 comm (396.4 MB)');
  assertClose(rTrMlaUly8.training_parallel.active.cp_comm_bytes_layer / 1e6, 4697.620, 2e-3, 'Sec 21.5a: mla_v3 128K Ulysses CP=8 comm (4697.6 MB)');
  assert(
    rTrMlaUly8.training_parallel.active.kv_dup_ulysses === 8 &&
    rTrMlaZz8.training_parallel.active.cp_comm_bytes_layer * 10 < rTrMlaUly8.training_parallel.active.cp_comm_bytes_layer,
    'Sec 21.5a: mla_v3 Latent Ring is >10x smaller than Ulysses (kv_dup_ulysses=8x, anti-Ulysses)'
  );
  var rMlaDpAttn = Engine.computeAll(arch('mla_v3', { dp_attn_enabled: true }), H800);
  var mlaDpRow = rMlaDpAttn.inference_parallel.strategy_matrix.find(function (row) { return row.id === 'dp_attn'; });
  assert(
    rMlaDpAttn.inference_parallel.dp_attn_enabled === true &&
    Boolean(mlaDpRow) &&
    mlaDpRow.active.dec_tp_comm_us === 0 &&
    mlaDpRow.active.dec_comm_layer_us === 0 &&
    mlaDpRow.active.pre_comm_layer_ms === 0 &&
    mlaDpRow.active.kv_dup_main === 1,
    'Sec 21.5b: mla_v3 DP-Attention exposes dp_attn strategy row with 0 Attention TP comm & 1.0x KV'
  );

  // 21.6 Training Parallelism: MSA2 MagiSparse CP, CP=64 3-stage dedup, TopK-Union <100K saturation & KL Bwd prefetch
  var rTrMsa2Sp8 = Engine.computeAll(arch('msa2', { N: 131072, train_cp_size: 8, train_cp_scheme: 'sparse_dispatch', workload_mode: 'training' }), H800);
  var rTrMsa2Zz8 = Engine.computeAll(arch('msa2', { N: 131072, train_cp_size: 8, train_cp_scheme: 'zigzag_ring', workload_mode: 'training' }), H800);
  var rTrMsa2Uly8 = Engine.computeAll(arch('msa2', { N: 131072, train_cp_size: 8, train_cp_scheme: 'ulysses', workload_mode: 'training' }), H800);
  assert(
    rTrMsa2Sp8.training_parallel.active.cp_comm_bytes_layer < rTrMsa2Zz8.training_parallel.active.cp_comm_bytes_layer &&
    rTrMsa2Zz8.training_parallel.active.cp_comm_bytes_layer < rTrMsa2Uly8.training_parallel.active.cp_comm_bytes_layer &&
    rTrMsa2Uly8.training_parallel.active.kv_dup_ulysses === 8,
    'Sec 21.6a: msa2 128K CP=8 ordering sparse_dispatch < ZigZag Ring < Ulysses (kv_dup_ulysses=8x)'
  );

  var rTrMsa2Zz64 = Engine.computeAll(arch('msa2', { N: 1048576, train_cp_size: 64, train_cp_scheme: 'zigzag_ring', workload_mode: 'training' }), H800);
  var rTrMsa2Sp64 = Engine.computeAll(arch('msa2', { N: 1048576, train_cp_size: 64, train_cp_scheme: 'sparse_dispatch', workload_mode: 'training' }), H800);
  assert(
    rTrMsa2Zz64.training_parallel.crosses_scale_up_domain === true &&
    rTrMsa2Zz64.training_parallel.active.r_hide_bwd < 1.0 &&
    rTrMsa2Sp64.training_parallel.crosses_scale_up_domain === true &&
    rTrMsa2Sp64.training_parallel.active.magisparse_detail &&
    rTrMsa2Sp64.training_parallel.active.magisparse_detail.hier_active === true &&
    rTrMsa2Sp64.training_parallel.active.magisparse_detail.idx_clipped === true &&
    rTrMsa2Sp64.training_parallel.active.magisparse_detail.cross_branch_overlap === true &&
    Math.abs(rTrMsa2Sp64.training_parallel.active.f_sparse_eff - 0.147) < 1e-4 &&
    rTrMsa2Sp64.training_parallel.active.r_hide_bwd > 1.0 &&
    rTrMsa2Sp64.training_parallel.active.r_hide_fwd > 1.0,
    'Sec 21.6b: msa2 1M CP=64 H800 domain spill collapses ZigZag R_bwd<1 while MagiSparse 3-stage dedup (f_eff=0.147) restores R_hide_bwd>1'
  );

  var rTrMsa2Tu64k = Engine.computeAll(arch('msa2', { N: 65536, train_cp_size: 8, train_cp_scheme: 'topk_union', workload_mode: 'training' }), H800);
  var rTrMsa2Tu512k = Engine.computeAll(arch('msa2', { N: 524288, train_cp_size: 8, train_cp_scheme: 'topk_union', workload_mode: 'training' }), H800);
  assert(
    rTrMsa2Tu64k.training_parallel.active.topk_union_saturated === true &&
    rTrMsa2Tu64k.training_parallel.active.f_sparse_eff >= 0.95 &&
    rTrMsa2Tu512k.training_parallel.active.topk_union_saturated === false &&
    rTrMsa2Tu512k.training_parallel.active.f_sparse_eff <= 0.25,
    'Sec 21.6c: msa2 topk_union triggers saturation guard at 64K (<100K) and drops to ~0.204 at 512K'
  );

  var rTrMsa2Sp64Kl = Engine.computeAll(arch('msa2', { N: 1048576, train_cp_size: 64, train_cp_scheme: 'sparse_dispatch', kl_bwd_enabled: true, workload_mode: 'training' }), H800);
  assert(
    rTrMsa2Sp64.training_parallel.active.magisparse_detail.kl_bwd_prefetch_overlap === false &&
    rTrMsa2Sp64Kl.training_parallel.active.magisparse_detail.kl_bwd_prefetch_overlap === true,
    'Sec 21.6d: msa2 kl_bwd_enabled=true activates KL backward prefetch overlap flag in magisparse_detail'
  );

  // 21.7 GB300 NVL72 (domain=72) keeps CP=64 intra-domain vs H800 (domain=8) domain spill
  var rTrMsa2Gb64 = Engine.computeAll(arch('msa2', { N: 1048576, train_cp_size: 64, train_cp_scheme: 'sparse_dispatch', workload_mode: 'training' }), COMM_GB300);
  assert(
    COMM_GB300.scale_up_domain_size === 72 &&
    rTrMsa2Gb64.training_parallel.scale_up_domain_size === 72 &&
    rTrMsa2Gb64.training_parallel.crosses_scale_up_domain === false &&
    rTrMsa2Gb64.training_parallel.active_crosses_scale_up_domain === false &&
    H800.scale_up_domain_size === 8 &&
    rTrMsa2Sp64.training_parallel.crosses_scale_up_domain === true,
    'Sec 21.7: gb300_nvl72 (domain=72) keeps CP=64 intra-domain whereas H800 (domain=8) spills to Scale-Out RDMA'
  );

  // 21.8 PD Disaggregation (1M H800 IB400G), MSA2 App. A Eq. 28 Prefix-Cache BW law & opt-in C7 hook
  var rPdV4Csa = Engine.computeAll(arch('v4_csa'), H800);
  assertClose(rMha.pd_disagg.kv_transfer_gib_per_req, 1920.0, 1e-4, 'Sec 21.8a: PD 1M mha_64 KV transfer (1920 GiB)');
  assertClose(rGqa.pd_disagg.kv_transfer_gib_per_req, 136.0, 1e-4, 'Sec 21.8a: PD 1M gqa_8 KV transfer (136 GiB)');
  assertClose(rMlaFp8.pd_disagg.kv_transfer_gib_per_req, 34.3125, 1e-4, 'Sec 21.8a: PD 1M mla_v3 KV transfer (34.31 GiB)');
  assertClose(rMsa2.pd_disagg.kv_transfer_gib_per_req, 18.1953125, 1e-4, 'Sec 21.8a: PD 1M msa2 KV transfer (18.20 GiB)');
  assertClose(rPdV4Csa.pd_disagg.kv_transfer_gib_per_req, 9.7142, 1e-3, 'Sec 21.8a: PD 1M v4_csa KV transfer (9.71 GiB)');
  assertClose(rCsa2.pd_disagg.kv_transfer_gib_per_req, 0.87166, 1e-3, 'Sec 21.8a: PD 1M csa2 KV transfer (0.87 GiB)');
  assert(
    rMha.pd_disagg.feasible_status === 'fail' &&
    rGqa.pd_disagg.feasible_status === 'warn' &&
    rMlaFp8.pd_disagg.feasible_status === 'pass' &&
    rMsa2.pd_disagg.feasible_status === 'pass' &&
    rMsa2.pd_disagg.mflashkv_tail_warmup_mib <= 512.0 &&
    rMha.pd_disagg.kv_transfer_gib_per_req > rGqa.pd_disagg.kv_transfer_gib_per_req &&
    rGqa.pd_disagg.kv_transfer_gib_per_req > rMlaFp8.pd_disagg.kv_transfer_gib_per_req &&
    rMlaFp8.pd_disagg.kv_transfer_gib_per_req > rMsa2.pd_disagg.kv_transfer_gib_per_req &&
    rMsa2.pd_disagg.kv_transfer_gib_per_req > rPdV4Csa.pd_disagg.kv_transfer_gib_per_req &&
    rPdV4Csa.pd_disagg.kv_transfer_gib_per_req > rCsa2.pd_disagg.kv_transfer_gib_per_req,
    'Sec 21.8a: PD 1M H800 status & monotonic hierarchy mha_64(fail)>>gqa_8(warn)>>mla_v3(pass)>msa2(tail<=512 MiB, pass)>v4_csa>csa2'
  );

  var msa2Pc = rMsa2.pd_disagg.prefix_cache_bw_gbs;
  assert(
    msa2Pc &&
    msa2Pc.h90 > msa2Pc.h80 &&
    msa2Pc.h80 > msa2Pc.h50 &&
    msa2Pc.h50 > 0 &&
    typeof msa2Pc.h_max_rdma === 'number' &&
    isFinite(msa2Pc.h_max_rdma) &&
    msa2Pc.h_max_rdma > 0 &&
    msa2Pc.h_max_rdma < 1.0,
    'Sec 21.8b: MSA2 App. A Eq. 28 Prefix-Cache Read-BW law satisfies h90 > h80 > h50 > 0 & finite 0 < h_max_rdma < 1'
  );

  var rMhaPdOn = Engine.computeAll(arch('mha_64', { pd_disagg_enabled: true }), H800);
  assert(
    rMha.cfg.pd_disagg_enabled === false &&
    rMha.constraints_check[6].status === 'pass' &&
    rMhaPdOn.constraints_check[6].status === 'fail' &&
    rMhaPdOn.constraints_check[6].recommendation.indexOf('PD') >= 0,
    'Sec 21.8c: Opt-in C7 preserves default pass on mha_64@1M when pd_disagg_enabled=false and surfaces PD fail when pd_disagg_enabled=true'
  );

  // 21.9 result.comm_constraints (6 cards: cc1..cc6) + strict KaTeX + zero NaN/Infinity + zero forbidden punct
  var expectedCcIds = [
    'cc1_tp_kv_dup', 'cc2_ulysses_heads', 'cc3_ring_overlap',
    'cc4_decode_latency', 'cc5_scale_out_spill', 'cc6_pd_kv_transfer'
  ];
  assert(
    Array.isArray(rMsa2.comm_constraints) &&
    rMsa2.comm_constraints.length === 6 &&
    rMsa2.comm_constraints.map(function (c) { return c.id; }).join(',') === expectedCcIds.join(','),
    'Sec 21.9a: result.comm_constraints returns exactly 6 canonical cards (cc1_tp_kv_dup..cc6_pd_kv_transfer)'
  );

  var ccTestGpus = [H800, COMM_GB300, COMM_VERA, COMM_PRO6000];
  var ccAllRes = [rTrMhaUsp64, rTrMsa2Sp64, rTrMsa2Tu64k, rMlaDpAttn, rMhaPdOn];
  PRESETS.ARCH_PRESETS.filter(function (a) { return a.id !== 'custom' && !a.is_custom; }).forEach(function (a) {
    ccTestGpus.forEach(function (g) {
      ccAllRes.push(Engine.computeAll(a.config, g));
    });
  });
  var ccOk = true;
  var ccErr = '';
  var ccCardsChecked = 0;
  ccAllRes.forEach(function (resObj, rIdx) {
    if (!Array.isArray(resObj.comm_constraints) || resObj.comm_constraints.length !== 6) {
      ccOk = false;
      if (!ccErr) ccErr = 'case ' + rIdx + ' comm_constraints length != 6';
      return;
    }
    resObj.comm_constraints.forEach(function (cc) {
      ccCardsChecked++;
      var texts = [
        cc.name, cc.short_name, cc.kicker, cc.actual_str, cc.limit_str,
        cc.margin_str, cc.bottleneck_cause, cc.recommendation, cc.ref_doc
      ];
      texts.forEach(function (s) {
        if (typeof s === 'string' && (forbiddenRe.test(s) || /\b(NaN|Infinity)\b/.test(s))) {
          ccOk = false;
          if (!ccErr) ccErr = 'case ' + rIdx + ' ' + cc.id + ' invalid text: ' + s.slice(0, 60);
        }
      });
      [cc.formula_latex, cc.formula_live_latex].forEach(function (tex) {
        if (typeof tex !== 'string' || !tex || forbiddenRe.test(tex) || tex.indexOf('NaN') >= 0 || tex.indexOf('Infinity') >= 0) {
          ccOk = false;
          if (!ccErr) ccErr = 'case ' + rIdx + ' ' + cc.id + ' invalid tex: ' + tex;
          return;
        }
        try {
          katexLib.renderToString(tex, { displayMode: false, throwOnError: true, strict: true });
        } catch (err) {
          ccOk = false;
          if (!ccErr) ccErr = 'case ' + rIdx + ' ' + cc.id + ' KaTeX: ' + err.message;
        }
      });
    });
  });
  assert(
    ccOk && ccCardsChecked === 45 * 6,
    'Sec 21.9b: Strict KaTeX + zero NaN/Infinity + zero forbidden punct across all ' + ccCardsChecked + ' comm_constraints cards (10 archs x 4 GPUs + 5 edge cases)' + (ccErr ? (' -> ' + ccErr) : '')
  );

  // 21.10 sweepParallelContext exports all 27 keys cleanly with zero NaN
  var expectedParSweepKeys = [
    'N', 'label',
    'tp_su_dec_x', 'tp_pcie_dec_x', 'cp_su_dec_x', 'cp_pcie_dec_x',
    'tp_su_dec_eff_x', 'tp_pcie_dec_eff_x', 'cp_su_dec_eff_x', 'cp_pcie_dec_eff_x',
    'tp_su_pre_x', 'tp_pcie_pre_x', 'cp_su_pre_x', 'cp_pcie_pre_x',
    'cp_su_r_hide', 'cp_pcie_r_hide', 'cp_su_r_hide_step', 'cp_pcie_r_hide_step',
    'train_tp_su_x', 'train_zigzag_su_x', 'train_usp_su_x', 'train_sparse_su_x',
    'train_zigzag_rdma_x', 'train_r_hide_bwd_su',
    'pd_xfer_rdma_ms', 'pd_xfer_su_ms', 'pd_xfer_pct_ttft'
  ];
  var swp27Ok = true;
  var swp27Err = '';
  ['mha_64', 'gqa_8', 'mla_v3', 'msa2', 'csa2'].forEach(function (aid) {
    var swp = Engine.sweepParallelContext(arch(aid), H800);
    if (!swp || !Array.isArray(swp.points) || swp.points.length < 8) {
      swp27Ok = false;
      if (!swp27Err) swp27Err = aid + ' invalid sweep points';
      return;
    }
    swp.points.forEach(function (pt, pIdx) {
      var ks = Object.keys(pt);
      if (ks.length !== 27) {
        swp27Ok = false;
        if (!swp27Err) swp27Err = aid + '[' + pIdx + '] keys=' + ks.length;
      }
      expectedParSweepKeys.forEach(function (k) {
        if (!Object.prototype.hasOwnProperty.call(pt, k)) {
          swp27Ok = false;
          if (!swp27Err) swp27Err = aid + '[' + pIdx + '] missing ' + k;
        } else if (k !== 'label' && typeof pt[k] === 'number' && !isFinite(pt[k])) {
          swp27Ok = false;
          if (!swp27Err) swp27Err = aid + '[' + pIdx + '].' + k + '=' + pt[k];
        } else if (k !== 'label' && typeof pt[k] !== 'number' && pt[k] !== null) {
          swp27Ok = false;
          if (!swp27Err) swp27Err = aid + '[' + pIdx + '].' + k + ' bad type ' + typeof pt[k];
        }
      });
    });
  });
  assert(swp27Ok, 'Sec 21.10: sweepParallelContext exports all 27 keys cleanly (zero NaN/Infinity) across 5 representative archs' + (swp27Err ? (' -> ' + swp27Err) : ''));

  log('---------------------------------------------------------');
  log('TOTAL PASSED: ' + passed + ' | FAILED: ' + failed);
  if (failed > 0) {
    throw new Error('Verification failed with ' + failed + ' error(s)');
  }
})();
