(function (root) {
  'use strict';

  var THEME_STORAGE_KEY = 'attn_codesign_theme';

  var REPRESENTATIVE_ENVELOPE_GPUS = [
    'vera_rubin_nvl72',
    'gb300_nvl72',
    'b300_sxm',
    'gb200_nvl72',
    'mi355x_oam',
    'h800_sxm',
    'ascend_950dt',
    'rtx_pro_6000_bw'
  ];

  var MODAL_COMPARE_GPUS = [
    'vera_rubin_nvl72',
    'gb300_nvl72',
    'b300_sxm',
    'h800_sxm',
    'mi355x_oam',
    'l4_pcie'
  ];

  var CONSTRAINT_TAB_LINKS = {
    c1_vram: { tab: 'tab-parallel', label: '查看并行显存切分 (Tab 5)' },
    c2_hbm_bw: { tab: 'tab-roofline', label: '查看 Roofline 拐点 (Tab 2)' },
    c3_mma_tile: { tab: 'tab-roofline', label: '查看硬件包络与 AB Swap (Tab 2)' },
    c4_sfu_exp: { tab: 'tab-roofline', label: '查看 SFU 指数包络 (Tab 2)' },
    c5_smem_bwd: { tab: 'tab-backward', label: '查看反向 Bwd 与 SMEM (Tab 3)' },
    c6_scaling_idx: { tab: 'tab-scaling', label: '查看稀疏索引诊断 (Tab 4)' },
    c7_storage_io: { tab: 'tab-parallel', label: '查看并行与互联约束 (Tab 5)' }
  };

  var PRESET_FAMILY_GROUP = {
    mha_64: 1,
    gqa_8: 1,
    swa_hybrid: 1,
    mla_v3: 2,
    dsa_v32: 2,
    msa_v1: 3,
    msa2: 3,
    v4_csa: 4,
    v4_hca: 4,
    csa2: 4,
    custom: 5
  };

  // Neutral clean config template (prevents dirty DOM inheritance on partial JSON / URL hash hydration)
  var NEUTRAL_DEFAULT_CONFIG = {
    mode: 'GQA',
    L: 68,
    H_q: 128,
    H_kv: 1,
    d_k: 256,
    d_v: 192,
    d_R: 64,
    d_model: null,
    d_k_train: null,
    d_v_train: null,
    N: 1048576,
    B: 1,
    N_q: 1,
    causal: true,
    shared_kv: false,
    mla_absorbed: false,
    vo_rope: false,
    fwd_prec: 'FP8',
    kv_prec: 'FP8',
    bwd_prec: 'BF16',
    obuf_prec: 'BF16',
    out_prec: 'BF16',
    comm_prec: 'BF16',
    swa_enabled: false,
    swa_window: 4096,
    swa_layer_ratio: 0.0,
    kv_seq_compress: 1,
    local_swa_window: 0,
    kv_record_extra_bytes: 0,
    idx_record_extra_bytes: 0,
    sparse_enabled: false,
    B_k: 16,
    k: 128,
    local_tokens: 0,
    indexer_enabled: false,
    H_I: 0,
    H_Ik: 1,
    d_I: 128,
    C_idx: 1,
    idx_prec: 'FP4s',
    idx_selection_groups: null,
    shared_prefix_k: false,
    packed_32bit_topk: null,
    lookahead_layers: 0,
    hsi_pool: 0,
    cross_layer_kv_share: 1.0,
    cross_layer_idx_reuse: 0.0,
    ced_prefill_ratio: 1.0,
    Br: 128,
    Bc: 64,
    double_buffer: true,
    recompute_p: true,
    traversal: 'auto',
    chunk_Nc: 0,
    fake_accumulator: false,
    kl_bwd_enabled: false,
    vram_kv_budget_gib: 16,
    tp_size: 1,
    cp_size: 1,
    cp_scheme: 'ring_splitkv',
    scale_up_mode: 'auto',
    ssd_offload: false,
    lru_hit_rate: 0.938,
    moe_window_us: 812,
    workload_mode: 'inference',
    train_tp_size: 1,
    train_cp_size: 1,
    train_cp_scheme: 'zigzag_ring',
    train_usp_ulysses: 1,
    train_sp_enabled: true,
    dp_attn_enabled: false,
    pd_disagg_enabled: false,
    scale_out_bw_gbs: 0,
    layer_topology: null
  };

  var CORE_CONFIG_KEYS = [
    'mode', 'L', 'H_q', 'H_kv', 'd_k', 'd_v', 'N',
    'fwd_prec', 'kv_prec', 'sparse_enabled', 'indexer_enabled',
    'ssd_offload', 'tp_size', 'cp_size'
  ];

  // Only true structural layer-partition overrides invalidate fixed layer_topology.
  // inp-hsi-pool, inp-sparse, inp-indexer, inp-Bk, inp-k, inp-local-swa-window preserve topology!
  var TOPOLOGY_BREAKING_INPUTS = {
    'inp-L': '层数 L',
    'inp-cl-kv': '跨层 KV 唯一比例',
    'inp-cl-idx': '跨层索引复用比例',
    'inp-ced-ratio': 'CED Prefill 比例',
    'inp-swa-enabled': '全局 SWA 开关',
    'inp-swa-ratio': '全局 SWA 层比例',
    'inp-kv-seq-compress': '全局 KV 序列压缩比'
  };

  var MODE_TO_PRESET_ID = {
    MHA: 'mha_64',
    GQA: 'gqa_8',
    SWA: 'swa_hybrid',
    MLA: 'mla_v3',
    DSA: 'dsa_v32',
    MSA_v1: 'msa_v1',
    MSA2: 'msa2',
    CSA: 'v4_csa',
    HCA: 'v4_hca',
    CSA2: 'csa2'
  };

  // Application State
  var state = {
    activePresetId: 'msa2',
    lastPresetId: 'msa2',
    selectedHwId: 'h800_sxm',
    hwIsCustomOverride: false,
    hwBase: null,
    customHwMeta: {
      scale_out_lat_us: null,
      scale_out_proto: null
    },
    hw: null,
    baseCfg: null,
    lruUiEdited: false,
    topologyExitedReason: null,
    extraCfg: {
      d_model: null,
      d_k_train: null,
      d_v_train: null,
      local_tokens: 16,
      H_Ik: 1,
      idx_record_extra_bytes: 0,
      out_prec: 'BF16',
      comm_prec: 'BF16',
      idx_selection_groups: null,
      shared_prefix_k: false,
      packed_32bit_topk: null,
      layer_topology: null
    },
    hashPartialMissingCount: 0,
    hashTopologyValidation: null,
    activeTab: 'tab-overview',
    matrixQuadrantFilter: 'ALL',
    constraintsViewMode: 'expanded',
    constraintsStatusFilter: 'all',
    modalConstraintId: null,
    envelopeChartMode: 'dual',
    envelopeShowAll: false,
    parallelLens: 'inference',
    parallelChartMode: 'decode',
    parallelMatrixFilter: 'all',
    snapshotA: null,
    lastResult: null,
    lastHwMatrix: null,
    lastTraversalSweep: null,
    lastContextSweep: null,
    lastParallelSweep: null,
    syncing: false,
    recalcTimer: null
  };

  // =========================================================================
  // Utility Helpers
  // =========================================================================
  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(str) {
    return String(str === undefined || str === null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function mathHtml(str) {
    var ns = getNS();
    if (ns.Latex && typeof ns.Latex.renderProse === 'function') {
      return ns.Latex.renderProse(str);
    }
    return escapeHtml(str);
  }

  function texHtml(tex, displayMode) {
    var ns = getNS();
    if (ns.Latex && typeof ns.Latex.renderTex === 'function') {
      return ns.Latex.renderTex(tex, Boolean(displayMode));
    }
    return escapeHtml(tex);
  }

  function plainText(str) {
    var ns = getNS();
    if (ns.Latex && typeof ns.Latex.stripLatex === 'function') {
      return ns.Latex.stripLatex(str);
    }
    return String(str === undefined || str === null ? '' : str);
  }

  function clamp(val, lo, hi) {
    var n = Number(val);
    if (!isFinite(n)) return lo;
    return Math.max(lo, Math.min(hi, n));
  }

  function numVal(id, fallback) {
    var el = $(id);
    if (!el) return fallback;
    var n = Number(el.value);
    return isFinite(n) ? n : fallback;
  }

  function boolVal(id, fallback) {
    var el = $(id);
    if (!el) return Boolean(fallback);
    return Boolean(el.checked);
  }

  function strVal(id, fallback) {
    var el = $(id);
    if (!el) return fallback;
    return String(el.value || fallback);
  }

  function setInputValue(id, val) {
    var el = $(id);
    if (!el || val === undefined || val === null) return;
    if (el.type === 'checkbox') {
      el.checked = Boolean(val);
      return;
    }
    if (el.tagName === 'SELECT') {
      setSelectValue(el, val);
      return;
    }
    el.value = String(val);
  }

  function setSelectValue(selectEl, val) {
    var str = String(val);
    var found = false;
    for (var i = 0; i < selectEl.options.length; i++) {
      if (selectEl.options[i].value === str) {
        found = true;
        break;
      }
    }
    if (!found && str !== '') {
      var opt = document.createElement('option');
      opt.value = str;
      opt.textContent = str;
      selectEl.appendChild(opt);
    }
    selectEl.value = str;
  }

  function fmtNum(val, digits) {
    if (typeof val !== 'number' || !isFinite(val)) return '--';
    var d = digits === undefined ? 2 : digits;
    return val.toFixed(d);
  }

  function fmtCompactInt(n) {
    if (typeof n !== 'number' || !isFinite(n)) return '--';
    return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  }

  function fmtBytes(bytes) {
    if (typeof bytes !== 'number' || !isFinite(bytes)) return '--';
    if (bytes >= 1073741824) return (bytes / 1073741824).toFixed(2) + ' GiB';
    if (bytes >= 1048576) return (bytes / 1048576).toFixed(2) + ' MiB';
    if (bytes >= 1024) return (bytes / 1024).toFixed(2) + ' KiB';
    return bytes.toFixed(0) + ' B';
  }

  function fmtFlops(flops) {
    if (typeof flops !== 'number' || !isFinite(flops)) return '--';
    if (flops >= 1e15) return (flops / 1e15).toFixed(2) + ' PFLOPs';
    if (flops >= 1e12) return (flops / 1e12).toFixed(2) + ' TFLOPs';
    if (flops >= 1e9) return (flops / 1e9).toFixed(2) + ' GFLOPs';
    if (flops >= 1e6) return (flops / 1e6).toFixed(2) + ' MFLOPs';
    return flops.toFixed(0) + ' FLOPs';
  }

  function fmtLatencyMs(ms) {
    if (typeof ms !== 'number' || !isFinite(ms)) return '--';
    if (ms >= 1000) return (ms / 1000).toFixed(2) + ' s';
    if (ms >= 1) return ms.toFixed(2) + ' ms';
    return (ms * 1000).toFixed(1) + ' us';
  }

  function fmtLatencyUs(us) {
    if (typeof us !== 'number' || !isFinite(us)) return '--';
    if (us >= 1000000) return (us / 1000000).toFixed(2) + ' s';
    if (us >= 1000) return (us / 1000).toFixed(2) + ' ms';
    return us.toFixed(1) + ' us';
  }

  function fmtTokensShort(n) {
    if (n === null || n === undefined || typeof n !== 'number') return '--';
    if (!isFinite(n)) return 'Inf (永不回本)';
    if (n <= 0) return '< 1K';
    if (n >= 1048576) {
      var m = n / 1048576;
      return (m >= 10 ? m.toFixed(1) : m.toFixed(2)).replace(/\.00$/, '') + 'M';
    }
    if (n >= 1024) {
      var k = n / 1024;
      return (k >= 100 ? Math.round(k) : k.toFixed(1).replace(/\.0$/, '')) + 'K';
    }
    return Math.round(n) + ' tok';
  }

  function fmtTokensCompact(n) {
    if (n === null || n === undefined || typeof n !== 'number') return '--';
    if (!isFinite(n)) return 'Inf';
    if (n <= 0) return '< 1K';
    if (n >= 1048576) {
      var m = n / 1048576;
      return (m >= 10 ? m.toFixed(1) : m.toFixed(2)).replace(/\.00$/, '') + 'M';
    }
    if (n >= 1024) {
      var k = n / 1024;
      return (k >= 100 ? Math.round(k) : k.toFixed(1).replace(/\.0$/, '')) + 'K';
    }
    return String(Math.round(n));
  }

  function fmtWindowShort(w) {
    var n = Number(w);
    if (!isFinite(n) || n <= 0) return '0';
    if (n >= 1024) {
      var k = n / 1024;
      if (Math.abs(k - Math.round(k)) < 1e-6) return Math.round(k) + 'K';
      return k.toFixed(1).replace(/\.0$/, '') + 'K';
    }
    return String(Math.round(n));
  }

  function findPresetById(presetId) {
    var ns = getNS();
    var list = (ns.PRESETS && ns.PRESETS.ARCH_PRESETS) ? ns.PRESETS.ARCH_PRESETS : [];
    for (var i = 0; i < list.length; i++) {
      if (list[i].id === presetId) return list[i];
    }
    return null;
  }

  function getPresetDisplayName(presetId) {
    var p = findPresetById(presetId);
    if (p && p.short_name) return p.short_name;
    return String(presetId || 'CUSTOM').toUpperCase();
  }

  function clonePlain(obj) {
    if (obj === null || obj === undefined || typeof obj !== 'object') return obj;
    return JSON.parse(JSON.stringify(obj));
  }

  function hydrateExternalConfig(rawCfg) {
    var src = (rawCfg && typeof rawCfg === 'object') ? rawCfg : {};
    var missingKeys = [];
    for (var i = 0; i < CORE_CONFIG_KEYS.length; i++) {
      var k = CORE_CONFIG_KEYS[i];
      if (src[k] === undefined || src[k] === null) {
        missingKeys.push(k);
      }
    }
    var ns = getNS();
    var merged = Object.assign({}, NEUTRAL_DEFAULT_CONFIG, src);
    var normalized;
    if (ns.Engine && typeof ns.Engine.normalizeConfig === 'function') {
      normalized = Object.assign({}, NEUTRAL_DEFAULT_CONFIG, ns.Engine.normalizeConfig(merged));
    } else {
      normalized = merged;
    }
    // Only lock d_model into state.extraCfg when explicitly provided in source config
    if (typeof src.d_model === 'number' && isFinite(src.d_model) && src.d_model > 0) {
      normalized.d_model = Math.round(src.d_model);
    } else if (src.d_model === undefined || src.d_model === null) {
      normalized.d_model = null;
    }
    if (src.layer_topology && typeof src.layer_topology === 'object') {
      normalized.layer_topology = clonePlain(src.layer_topology);
    } else {
      normalized.layer_topology = null;
    }
    var topoVal = null;
    if (ns.Engine && typeof ns.Engine.validateLayerTopology === 'function') {
      try {
        topoVal = ns.Engine.validateLayerTopology(normalized, src.layer_topology);
      } catch (eTopoVal) {
        topoVal = validateLayerTopologyFallback(normalized, src.layer_topology);
      }
    } else if (src.layer_topology !== undefined && src.layer_topology !== null) {
      topoVal = validateLayerTopologyFallback(normalized, src.layer_topology);
    }
    return {
      cfg: normalized,
      missingCount: missingKeys.length,
      missingKeys: missingKeys,
      topologyValidation: topoVal
    };
  }

  function validateLayerTopologyFallback(cfg, rawTopo) {
    var errors = [];
    var warnings = [];
    if (!rawTopo || typeof rawTopo !== 'object' || !Array.isArray(rawTopo.groups) || rawTopo.groups.length === 0) {
      errors.push({ code: 'TOPO_EMPTY_GROUPS', path: 'layer_topology.groups', message: 'layer_topology.groups 缺失或为空' });
      return { valid: false, status: 'error', errors: errors, warnings: warnings, total_group_layers: 0, declared_L: Number(cfg && cfg.L) || 0, stages_present: [], is_partial_stage_eval: false };
    }
    var groups = rawTopo.groups;
    var sumL = 0;
    var stageSet = {};
    var stagesPresent = [];
    for (var i = 0; i < groups.length; i++) {
      var g = groups[i];
      if (!g || typeof g !== 'object') {
        errors.push({ code: 'TOPO_INVALID_GROUP', path: 'layer_topology.groups[' + i + ']', message: '层组配置为空或非对象' });
        continue;
      }
      var lCnt = Math.max(0, Math.round(Number(g.layers) || 0));
      var stg = String(g.stage || 'decoder');
      var kvSrc = Math.max(0, Math.round(Number(g.kv_sources) || 0));
      var nFull = Math.max(0, Math.round(Number(g.idx_full) || 0));
      var nReidx = Math.max(0, Math.round(Number(g.idx_reindex) || 0));
      var nReuse = Math.max(0, Math.round(Number(g.idx_reuse) || 0));
      var glob = Boolean(g.global_attn);
      var comp = Math.max(1, Number(g.kv_compress) || 1);
      sumL += lCnt;
      if (lCnt > 0 && !stageSet[stg]) {
        stageSet[stg] = true;
        stagesPresent.push(stg);
      }
      if (!glob && (kvSrc > 0 || nFull > 0 || nReidx > 0 || nReuse > 0)) {
        errors.push({ code: 'TOPO_NON_GLOBAL_CALLS', path: 'layer_topology.groups[' + i + ']', message: '非全局层组配置了 kv_sources 或索引调用' });
      }
      if (nFull + nReidx + nReuse > lCnt) {
        errors.push({ code: 'TOPO_CALLS_EXCEED_LAYERS', path: 'layer_topology.groups[' + i + ']', message: '索引角色调用总数超过该组层数' });
      }
      if (kvSrc > lCnt) {
        errors.push({ code: 'TOPO_KV_SOURCES_EXCEED_LAYERS', path: 'layer_topology.groups[' + i + '].kv_sources', message: 'kv_sources 超过该组层数' });
      }
      var hasRef = (g.kv_source_group !== undefined && g.kv_source_group !== null);
      if (hasRef) {
        var sgIdx = Number(g.kv_source_group);
        var srcGrp = (Number.isInteger(sgIdx) && sgIdx >= 0 && sgIdx < groups.length) ? groups[sgIdx] : null;
        if (!Number.isInteger(sgIdx) || sgIdx < 0 || sgIdx >= groups.length || !srcGrp || typeof srcGrp !== 'object') {
          errors.push({ code: 'TOPO_INVALID_KV_SOURCE_GROUP', path: 'layer_topology.groups[' + i + '].kv_source_group', message: 'kv_source_group 指向不存在或为空的层组' });
        } else if (sgIdx >= i) {
          errors.push({ code: 'TOPO_INVALID_KV_SOURCE_ORDER', path: 'layer_topology.groups[' + i + '].kv_source_group', message: 'kv_source_group 必须指向更早的层组 (' + sgIdx + ' >= ' + i + ')' });
        } else if (!srcGrp.global_attn || !(Number(srcGrp.layers) > 0) || !(Number(srcGrp.kv_sources) > 0)) {
          errors.push({ code: 'TOPO_UNBACKED_KV_CALLS', path: 'layer_topology.groups[' + i + '].kv_source_group', message: 'kv_source_group 所指层组无有效全局持久 KV 来源' });
        } else {
          var srcComp = Math.max(1, Number(srcGrp.kv_compress) || 1);
          if (Math.abs(srcComp - comp) > 1e-9) {
            errors.push({ code: 'TOPO_INCOMPATIBLE_KV_SOURCE_COMPRESS', path: 'layer_topology.groups[' + i + '].kv_source_group', message: '跨组引用压缩率不兼容 (源组 C=' + srcComp + ' != 当前组 C=' + comp + ')' });
          }
        }
      } else if (kvSrc === 0 && (glob || nFull > 0 || nReidx > 0 || nReuse > 0)) {
        errors.push({ code: 'TOPO_UNBACKED_KV_CALLS', path: 'layer_topology.groups[' + i + '].kv_sources', message: '全局/索引层组 kv_sources=0 且未声明跨组来源' });
      }
    }
    var declaredL = Math.max(1, Math.round(Number(cfg && cfg.L) || 0));
    if (sumL !== declaredL) {
      errors.push({ code: 'TOPO_LAYER_SUM_MISMATCH', path: 'layer_topology.groups', message: '层组总层数 ' + sumL + ' != L=' + declaredL });
    }
    var preStages = Array.isArray(rawTopo.prefill_stages) ? rawTopo.prefill_stages : ['encoder'];
    var decStages = Array.isArray(rawTopo.decode_stages) ? rawTopo.decode_stages : ['encoder', 'decoder'];
    for (var pi = 0; pi < preStages.length; pi++) {
      if (!stageSet[String(preStages[pi])]) {
        errors.push({ code: 'TOPO_UNKNOWN_STAGE', path: 'layer_topology.prefill_stages[' + pi + ']', message: 'prefill_stages 引用不存在的阶段 ' + preStages[pi] });
      }
    }
    for (var di = 0; di < decStages.length; di++) {
      if (!stageSet[String(decStages[di])]) {
        errors.push({ code: 'TOPO_UNKNOWN_STAGE', path: 'layer_topology.decode_stages[' + di + ']', message: 'decode_stages 引用不存在的阶段 ' + decStages[di] });
      }
    }
    var isPartial = stagesPresent.length > 0 && decStages.length < stagesPresent.length && errors.length === 0;
    return {
      valid: errors.length === 0,
      status: errors.length > 0 ? 'error' : (warnings.length > 0 ? 'warn' : 'ok'),
      errors: errors,
      warnings: warnings,
      total_group_layers: sumL,
      declared_L: declaredL,
      stages_present: stagesPresent,
      is_partial_stage_eval: isPartial
    };
  }

  function formatTopoValidationSummary(tv, maxItems) {
    if (!tv) return '';
    var list = [];
    if (Array.isArray(tv.errors)) list = list.concat(tv.errors);
    if (Array.isArray(tv.warnings)) list = list.concat(tv.warnings);
    if (list.length === 0) return '';
    var limit = maxItems || 3;
    var parts = [];
    for (var i = 0; i < Math.min(limit, list.length); i++) {
      var item = list[i] || {};
      var p = item.path ? (item.path + ': ') : '';
      parts.push(p + (item.message || item.code || 'invalid'));
    }
    if (list.length > limit) {
      parts.push('...共 ' + list.length + ' 项');
    }
    return parts.join('; ');
  }

  function getUsableBsMax(r, parPt) {
    var mem = (r && r.memory_storage) ? r.memory_storage : {};
    var hw = (r && r.hw) ? r.hw : {};
    var polCap = (typeof mem.vram_policy_cap_gib === 'number' && isFinite(mem.vram_policy_cap_gib))
      ? mem.vram_policy_cap_gib
      : ((typeof hw.vram_gb === 'number' && isFinite(hw.vram_gb)) ? (hw.vram_gb * 0.85) : Infinity);
    if (parPt && typeof parPt.bs_max_per_gpu === 'number' && isFinite(parPt.bs_max_per_gpu)) {
      var batchB = Math.max(1, Number((r && r.cfg && r.cfg.B) || 1));
      var perReqPar = (typeof parPt.kv_per_gpu_gib === 'number' && isFinite(parPt.kv_per_gpu_gib))
        ? (parPt.kv_per_gpu_gib / batchB)
        : 0;
      var polBsPar = (perReqPar > 1e-9 && isFinite(polCap)) ? Math.floor(polCap / perReqPar) : parPt.bs_max_per_gpu;
      return Math.max(0, Math.min(parPt.bs_max_per_gpu, polBsPar));
    }
    if (typeof mem.bs_max_usable === 'number' && isFinite(mem.bs_max_usable)) {
      return Math.max(0, mem.bs_max_usable);
    }
    var rawBs = (typeof mem.bs_max_vram === 'number' && isFinite(mem.bs_max_vram)) ? mem.bs_max_vram : 0;
    var perReq = (typeof mem.kv_gib_resident_single === 'number' && isFinite(mem.kv_gib_resident_single))
      ? mem.kv_gib_resident_single
      : ((typeof mem.kv_gib_single === 'number' && isFinite(mem.kv_gib_single)) ? mem.kv_gib_single : 0);
    var polBs = (perReq > 1e-9 && isFinite(polCap)) ? Math.floor(polCap / perReq) : rawBs;
    return Math.max(0, Math.min(rawBs, polBs));
  }

  function getActivePerGpuKvGib(r) {
    if (!r) return 0;
    var mem = r.memory_storage || {};
    if (typeof mem.active_per_gpu_kv_gib === 'number' && isFinite(mem.active_per_gpu_kv_gib)) {
      return mem.active_per_gpu_kv_gib;
    }
    var worldSz = Math.max(1, (Number(r.cfg && r.cfg.tp_size) || 1) * (Number(r.cfg && r.cfg.cp_size) || 1));
    if (worldSz > 1 && r.inference_parallel && r.inference_parallel.active &&
        typeof r.inference_parallel.active.kv_per_gpu_gib === 'number' &&
        isFinite(r.inference_parallel.active.kv_per_gpu_gib)) {
      return r.inference_parallel.active.kv_per_gpu_gib;
    }
    return (typeof mem.kv_gib_bin === 'number' && isFinite(mem.kv_gib_bin)) ? mem.kv_gib_bin : 0;
  }

  function syncTopologyOverridesFromDom(targetId) {
    var topo = state.extraCfg && state.extraCfg.layer_topology;
    if (!topo || typeof topo !== 'object') return;
    if (targetId === 'inp-Bk') {
      var bk = Math.max(1, Math.round(numVal('inp-Bk', 8)));
      var kValBk = Math.max(1, Math.round(numVal('inp-k', 64)));
      if (topo.hsi_block_size !== undefined && topo.hsi_block_size !== null) {
        topo.hsi_block_size = bk;
      }
      if (topo.index_topk !== undefined && topo.index_topk !== null) {
        topo.index_topk = kValBk * bk;
      }
    } else if (targetId === 'inp-k') {
      // Never overwrite an explicit layer_topology.hsi_block_size when only editing Top-k;
      // align explicit index_topk with main selection block size B_k (matching engine k * B_k)
      var kVal = Math.max(1, Math.round(numVal('inp-k', 64)));
      var bkForK = Math.max(1, Math.round(numVal('inp-Bk', 8)));
      if (topo.index_topk !== undefined && topo.index_topk !== null) {
        topo.index_topk = kVal * bkForK;
      }
    } else if (targetId === 'inp-local-swa-window' && Array.isArray(topo.groups)) {
      var locSwa = clamp(numVal('inp-local-swa-window', 0), 0, 8192);
      for (var gi = 0; gi < topo.groups.length; gi++) {
        var grp = topo.groups[gi];
        if (grp && grp.local_swa !== null && grp.local_swa !== undefined) {
          grp.local_swa = locSwa;
        }
      }
    }
    if (state.baseCfg) {
      state.baseCfg.layer_topology = clonePlain(topo);
    }
  }

  function clearTopologyWithNotice(targetId) {
    if (!state.extraCfg || !state.extraCfg.layer_topology) return;
    var lbl = TOPOLOGY_BREAKING_INPUTS[targetId] || targetId;
    state.extraCfg.layer_topology = null;
    if (state.baseCfg) state.baseCfg.layer_topology = null;
    state.topologyExitedReason = '已修改 ' + lbl + ', 退出显式分层拓扑 (切换为单比例近似; 点击 CSA2 Flash 预设可恢复)';
    updateDependentControlStates();
    showToast(state.topologyExitedReason, 3800);
  }

  function fmtIntervalListLabel(ivs, fallbackSingle, compact) {
    var fmt = compact ? fmtTokensCompact : fmtTokensShort;
    if (Array.isArray(ivs) && ivs.length > 0) {
      if (ivs.length === 1 && Array.isArray(ivs[0]) && ivs[0].length === 2 && isFinite(ivs[0][0]) && !isFinite(ivs[0][1])) {
        return fmt(ivs[0][0]);
      }
      var validSegs = [];
      for (var i = 0; i < ivs.length; i++) {
        var seg = ivs[i];
        if (Array.isArray(seg) && seg.length === 2 && isFinite(seg[0])) {
          validSegs.push(seg);
        }
      }
      if (validSegs.length > 3) {
        var firstSeg = validSegs[0];
        var lastSeg = validSegs[validSegs.length - 1];
        var tailTxt = isFinite(lastSeg[1])
          ? ('[' + fmt(lastSeg[0]) + ', ' + fmt(lastSeg[1]) + ']')
          : ('[' + fmt(lastSeg[0]) + ', Inf)');
        return '首次 ' + fmt(firstSeg[0]) + ', 持续 ' + tailTxt + ' (' + validSegs.length + '段)';
      }
      var parts = [];
      for (var j = 0; j < validSegs.length; j++) {
        var s = validSegs[j];
        parts.push(isFinite(s[1]) ? ('[' + fmt(s[0]) + ', ' + fmt(s[1]) + ']') : ('[' + fmt(s[0]) + ', Inf)'));
      }
      if (parts.length > 0) return parts.join(' U ');
    }
    return fmt(fallbackSingle);
  }

  function isMultiOrBoundedIntervals(ivs) {
    if (!Array.isArray(ivs) || ivs.length === 0) return false;
    if (ivs.length > 1) return true;
    return Array.isArray(ivs[0]) && ivs[0].length === 2 && isFinite(ivs[0][1]);
  }

  function fmtBreakevenLabel(pt, compact) {
    if (!pt || pt.cp <= 1) return '--';
    var fmt = compact ? fmtTokensCompact : fmtTokensShort;
    var ivs = pt.n_breakeven_intervals;
    if (Array.isArray(ivs) && ivs.length > 0) {
      return fmtIntervalListLabel(ivs, pt.n_breakeven, compact);
    }
    var iv = pt.n_breakeven_interval;
    if (Array.isArray(iv) && iv.length === 2 && isFinite(iv[0]) && isFinite(iv[1])) {
      return '[' + fmt(iv[0]) + ', ' + fmt(iv[1]) + ']';
    }
    return fmt(pt.n_breakeven);
  }

  function fmtHideIntervalLabel(pt, compact) {
    if (!pt) return 'N_hide=--';
    var ivs = pt.n_hide_intervals;
    if (isMultiOrBoundedIntervals(ivs)) {
      return '掩盖区间=' + fmtIntervalListLabel(ivs, pt.n_hide, compact);
    }
    return 'N_hide=' + fmtIntervalListLabel(ivs, pt.n_hide, compact);
  }

  function fmtPrefillSpeedup(val, digits) {
    if (typeof val !== 'number' || !isFinite(val)) return '无定义';
    return fmtNum(val, digits) + 'x';
  }

  function isTopologyInvalidResult(r) {
    if (!r || !r.meta) return false;
    if (r.meta.config_valid === false) return true;
    var tv = r.meta.topology_validation;
    return Boolean(tv && tv.status !== 'none' && (!tv.valid || (Array.isArray(tv.errors) && tv.errors.length > 0)));
  }

  function resolveLookaheadState(cfg, laObj, fallbackHidden) {
    if (laObj && typeof laObj.lookahead_state === 'string' && laObj.lookahead_state) {
      return laObj.lookahead_state;
    }
    var mVal = Number(cfg && cfg.lookahead_layers) || 0;
    if (mVal <= 0) return 'sync_disabled';
    if (laObj && typeof laObj.L_look === 'number' && isFinite(laObj.L_look) && laObj.L_look <= 0) {
      return 'no_lookahead_layers';
    }
    if (laObj && laObj.lookahead_applicable === false) {
      return 'no_lookahead_layers';
    }
    var hid = (laObj && typeof laObj.hidden === 'boolean') ? laObj.hidden : Boolean(fallbackHidden);
    return hid ? 'hidden' : 'spill';
  }

  function fmtPeakRankNote(pt) {
    if (!pt || !(pt.tp > 1) || !Array.isArray(pt.per_rank_kv_gib) || pt.per_rank_kv_gib.length <= 1) {
      return '';
    }
    var arr = pt.per_rank_kv_gib;
    var minV = Infinity;
    var maxV = -Infinity;
    var maxIdx = 0;
    for (var i = 0; i < arr.length; i++) {
      var v = Number(arr[i]);
      if (!isFinite(v)) continue;
      if (v < minV) minV = v;
      if (v > maxV) {
        maxV = v;
        maxIdx = i;
      }
    }
    if (!isFinite(minV) || !isFinite(maxV) || (maxV - minV) <= 1e-4) {
      return '';
    }
    var peakIdx = (typeof pt.peak_rank_idx === 'number' && isFinite(pt.peak_rank_idx)) ? pt.peak_rank_idx : maxIdx;
    if (arr.length <= 8) {
      var listStr = [];
      for (var j = 0; j < arr.length; j++) {
        listStr.push(fmtNum(arr[j], 1));
      }
      return '峰值 Rank #' + peakIdx + ' (' + fmtNum(maxV, 2) + 'G; 各卡 ' + listStr.join('/') + 'G)';
    }
    return '峰值 Rank #' + peakIdx + ' (' + fmtNum(maxV, 2) + 'G, 最低 ' + fmtNum(minV, 2) + 'G)';
  }

  function getTopologyDecodeSummary(r) {
    if (!r || !r.cfg || !r.cfg.layer_topology || !Array.isArray(r.cfg.layer_topology.groups)) {
      return null;
    }
    var cfg = r.cfg;
    var topo = cfg.layer_topology;
    var dec = r.fwd_decode || {};
    var idx = r.indexer || {};
    var meta = r.meta || {};
    var groups = topo.groups;
    var preStagesArr = Array.isArray(topo.prefill_stages) && topo.prefill_stages.length > 0
      ? topo.prefill_stages
      : ['encoder'];
    var decStagesArr = Array.isArray(topo.decode_stages) && topo.decode_stages.length > 0
      ? topo.decode_stages
      : ['encoder', 'decoder'];
    var preStageSet = {};
    var decStageSet = {};
    for (var ps = 0; ps < preStagesArr.length; ps++) preStageSet[String(preStagesArr[ps]).toLowerCase()] = true;
    for (var ds = 0; ds < decStagesArr.length; ds++) decStageSet[String(decStagesArr[ds]).toLowerCase()] = true;

    var allLayers = 0;
    var allEncLayers = 0;
    var allDecLayers = 0;
    var encLayers = 0;
    var decLayers = 0;
    var preEncFull = 0;
    var preDecFull = 0;
    var preTotalFull = 0;
    var encFull = 0;
    var decFull = 0;
    var encReindex = 0;
    var decReindex = 0;
    var totalGlobalLayers = 0;
    var decGlobalLayers = 0;
    var fullKeysTotal = 0;
    var reindexKeysTotal = 0;
    var decFullKeys = 0;
    var decReindexKeys = 0;
    var encFullComp = 2;
    var decFullComp = 1;
    var hsiPoolNum = Number(cfg.hsi_pool);
    var hasHsiPool = isFinite(hsiPoolNum) && hsiPoolNum > 0;
    var hasAnyEncGroup = false;
    var hasAnyDecGroup = false;

    for (var i = 0; i < groups.length; i++) {
      var g = groups[i];
      if (!g || typeof g !== 'object') continue;
      var lCnt = Math.max(0, Number(g.layers) || 0);
      var comp = Math.max(1, Number(g.kv_compress) || 1);
      var nFull = Math.max(0, Number(g.idx_full) || 0);
      var nReidx = Math.max(0, Number(g.idx_reindex) || 0);
      var stageName = String(g.stage || 'decoder').toLowerCase();
      var isDec = stageName === 'decoder';
      var inDec = Boolean(decStageSet[stageName]);
      var inPre = Boolean(preStageSet[stageName]);

      allLayers += lCnt;
      if (isDec) {
        if (lCnt > 0) hasAnyDecGroup = true;
        allDecLayers += lCnt;
      } else {
        if (lCnt > 0) hasAnyEncGroup = true;
        allEncLayers += lCnt;
      }
      if (inPre) {
        preTotalFull += nFull;
        if (isDec) preDecFull += nFull;
        else preEncFull += nFull;
      }
      if (!inDec) continue;

      if (isDec) {
        decLayers += lCnt;
        decFull += nFull;
        decReindex += nReidx;
        if (nFull > 0) decFullComp = comp;
        if (g.global_attn) decGlobalLayers += lCnt;
      } else {
        encLayers += lCnt;
        encFull += nFull;
        encReindex += nReidx;
        if (nFull > 0) encFullComp = comp;
      }
      if (g.global_attn) totalGlobalLayers += lCnt;
      var kFull = nFull * (cfg.N / comp);
      var kReidx = nReidx * (hasHsiPool ? Math.min(cfg.N / comp, hsiPoolNum) : (cfg.N / comp));
      fullKeysTotal += kFull;
      reindexKeysTotal += kReidx;
      if (isDec) {
        decFullKeys += kFull;
        decReindexKeys += kReidx;
      }
    }

    var totalLayers = Math.max(1, encLayers + decLayers);
    var hasEncInDec = encLayers > 0;
    var hasDecInDec = decLayers > 0;
    var isPartialDecStage = (hasAnyEncGroup && !hasEncInDec) || (hasAnyDecGroup && !hasDecInDec);
    var totalFullIdx = encFull + decFull;
    var totalReindexIdx = encReindex + decReindex;
    var totalKeys = fullKeysTotal + reindexKeysTotal;
    var decKeys = decFullKeys + decReindexKeys;
    var hsiBlockSize = (typeof meta.topo_hsi_block_size === 'number' && isFinite(meta.topo_hsi_block_size) && meta.topo_hsi_block_size > 0)
      ? meta.topo_hsi_block_size
      : Math.max(1, Number(cfg.B_k) || Number(topo.hsi_block_size) || 8);
    var indexTopk = (typeof meta.topo_index_topk === 'number' && isFinite(meta.topo_index_topk) && meta.topo_index_topk > 0)
      ? meta.topo_index_topk
      : Math.max(1, (Number(cfg.k) * Number(cfg.B_k)) || Number(topo.index_topk) || 512);

    var hsiApplicable = (typeof idx.hsi_applicable === 'boolean')
      ? idx.hsi_applicable
      : (Boolean(idx.active) && totalReindexIdx > 0 && hasHsiPool);
    var hsiPoolBlocks = hsiApplicable
      ? ((typeof idx.hsi_blocks_total === 'number' && isFinite(idx.hsi_blocks_total))
        ? idx.hsi_blocks_total
        : Math.ceil(Math.min(cfg.N, hsiPoolNum) / hsiBlockSize))
      : null;
    var fullScanBlocks = (typeof idx.full_scan_blocks_total === 'number' && isFinite(idx.full_scan_blocks_total))
      ? idx.full_scan_blocks_total
      : Math.ceil(cfg.N / hsiBlockSize);
    var hsiBits = hsiApplicable
      ? ((typeof idx.hsi_bits_needed === 'number' && isFinite(idx.hsi_bits_needed))
        ? idx.hsi_bits_needed
        : ((typeof idx.idx_bits_needed === 'number' && isFinite(idx.idx_bits_needed))
          ? idx.idx_bits_needed
          : (hsiPoolBlocks > 1 ? Math.ceil(Math.log2(hsiPoolBlocks)) : 1)))
      : null;
    var fullBits = (typeof idx.full_scan_bits_needed === 'number' && isFinite(idx.full_scan_bits_needed))
      ? idx.full_scan_bits_needed
      : (fullScanBlocks > 1 ? Math.ceil(Math.log2(fullScanBlocks)) : 1);

    var fullBackboneSerialMs = (typeof dec.t_total_serial_ms === 'number' && isFinite(dec.t_total_serial_ms))
      ? dec.t_total_serial_ms
      : ((Number(dec.t_main_ms) || 0) + (Number(dec.t_idx_ms) || 0));
    var fullBackboneLookaheadMs = (typeof dec.t_lookahead_crit_ms === 'number' && isFinite(dec.t_lookahead_crit_ms))
      ? dec.t_lookahead_crit_ms
      : fullBackboneSerialMs;
    var hiddenIdxMs = Math.max(0, fullBackboneSerialMs - fullBackboneLookaheadMs);

    var decOnlyEvaluated = hasDecInDec;
    var decOnlyMs = null;
    if (decOnlyEvaluated) {
      if (!hasEncInDec) {
        decOnlyMs = fullBackboneSerialMs;
      } else if (typeof dec.decoder_only_ms === 'number' && isFinite(dec.decoder_only_ms)) {
        decOnlyMs = dec.decoder_only_ms;
      } else if (typeof dec.t_decoder_only_ms === 'number' && isFinite(dec.t_decoder_only_ms)) {
        decOnlyMs = dec.t_decoder_only_ms;
      } else if (dec.topo_breakdown && typeof dec.topo_breakdown.decoder_only_ms === 'number' && isFinite(dec.topo_breakdown.decoder_only_ms)) {
        decOnlyMs = dec.topo_breakdown.decoder_only_ms;
      } else if (dec.topology_breakdown && typeof dec.topology_breakdown.decoder_only_ms === 'number' && isFinite(dec.topology_breakdown.decoder_only_ms)) {
        decOnlyMs = dec.topology_breakdown.decoder_only_ms;
      } else {
        var decMainShare = totalGlobalLayers > 0 ? (decGlobalLayers / totalGlobalLayers) : (decLayers / totalLayers);
        var decIdxShare = totalKeys > 0 ? (decKeys / totalKeys) : 0;
        decOnlyMs = (Number(dec.t_main_ms) || 0) * decMainShare + (Number(dec.t_idx_ms) || 0) * decIdxShare;
      }
    }

    var reindexRefKeys = reindexKeysTotal > 0
      ? reindexKeysTotal
      : Math.max(1, hasHsiPool ? (4 * Math.min(cfg.N, hsiPoolNum)) : (4 * cfg.N));
    var fullVsReindexX = totalKeys / reindexRefKeys;
    var decVsReindexX = decOnlyEvaluated ? (decKeys / reindexRefKeys) : null;
    var hiScaleVs16 = (Number(cfg.H_I) || 32) / 16.0;
    var fullVsLegacy16x = fullVsReindexX * hiScaleVs16;
    var decVsLegacy16x = decOnlyEvaluated ? (decVsReindexX * hiScaleVs16) : null;

    var fullRoleParts = [];
    if (encFull > 0) fullRoleParts.push(encFull + 'E');
    if (decFull > 0) fullRoleParts.push(decFull + 'D');
    var fullRoleShort = fullRoleParts.length > 0 ? fullRoleParts.join('+') : '0';

    var fullDetailParts = [];
    if (encFull > 0) fullDetailParts.push(encFull + 'E Full ' + (encFullComp > 1 ? ('N/' + encFullComp) : 'N'));
    if (decFull > 0) fullDetailParts.push(decFull + 'D Full ' + (decFullComp > 1 ? ('N/' + decFullComp) : 'N'));
    var fullRoleDetail = fullDetailParts.length > 0 ? fullDetailParts.join(' + ') : '无 Full 层';

    var reidxRoleParts = [];
    if (encReindex > 0) reidxRoleParts.push(encReindex + 'E');
    if (decReindex > 0) reidxRoleParts.push(decReindex + 'D');
    var reidxRoleShort = reidxRoleParts.length > 0 ? reidxRoleParts.join('+') : '0';

    var roleSummaryParts = [];
    if (totalFullIdx > 0) roleSummaryParts.push(fullRoleShort + ' Full');
    if (totalReindexIdx > 0) roleSummaryParts.push(reidxRoleShort + ' Reindex');
    var activeRoleSummary = roleSummaryParts.length > 0 ? roleSummaryParts.join(' + ') : '无索引调用';

    var scopeLabel;
    var unexecutedStageNote = '';
    if (hasEncInDec && hasDecInDec) {
      scopeLabel = '全栈 ' + totalLayers + 'L';
    } else if (hasDecInDec) {
      scopeLabel = '仅 Decoder ' + decLayers + 'L';
      if (hasAnyEncGroup) unexecutedStageNote = 'Encoder 未评估';
    } else if (hasEncInDec) {
      scopeLabel = '仅 Encoder ' + encLayers + 'L';
      if (hasAnyDecGroup) unexecutedStageNote = 'Decoder 未评估';
    } else {
      scopeLabel = totalLayers + 'L';
    }

    var preRoleParts = [];
    if (preEncFull > 0) preRoleParts.push(preEncFull + 'L Encoder Full-scan');
    if (preDecFull > 0) preRoleParts.push(preDecFull + 'L Decoder Full-scan');
    var preRoleLabel = preRoleParts.length > 0 ? preRoleParts.join(' + ') : '0L Full-scan';

    return {
      allLayers: allLayers,
      allEncLayers: allEncLayers,
      allDecLayers: allDecLayers,
      totalLayers: totalLayers,
      encLayers: encLayers,
      decLayers: decLayers,
      hasEncInDec: hasEncInDec,
      hasDecInDec: hasDecInDec,
      isPartialDecStage: isPartialDecStage,
      scopeLabel: scopeLabel,
      unexecutedStageNote: unexecutedStageNote,
      preEncFull: preEncFull,
      preDecFull: preDecFull,
      preTotalFull: preTotalFull,
      preRoleLabel: preRoleLabel,
      encFull: encFull,
      decFull: decFull,
      totalFullIdx: totalFullIdx,
      encReindex: encReindex,
      decReindex: decReindex,
      totalReindexIdx: totalReindexIdx,
      fullRoleShort: fullRoleShort,
      fullRoleDetail: fullRoleDetail,
      reidxRoleShort: reidxRoleShort,
      activeRoleSummary: activeRoleSummary,
      hsiBlockSize: hsiBlockSize,
      indexTopk: indexTopk,
      hsiApplicable: hsiApplicable,
      hsiPoolBlocks: hsiPoolBlocks,
      fullScanBlocks: fullScanBlocks,
      hsiBits: hsiBits,
      fullBits: fullBits,
      fullBackboneMs: fullBackboneSerialMs,
      fullBackboneSerialMs: fullBackboneSerialMs,
      fullBackboneLookaheadMs: fullBackboneLookaheadMs,
      hiddenIdxMs: hiddenIdxMs,
      decOnlyEvaluated: decOnlyEvaluated,
      decOnlyMs: decOnlyMs,
      decOnlySerialMs: decOnlyMs,
      fullVsReindexX: fullVsReindexX,
      decVsReindexX: decVsReindexX,
      fullVsLegacy16x: fullVsLegacy16x,
      decVsLegacy16x: decVsLegacy16x
    };
  }

  function getIdxSharedKInfo(r) {
    if (!r || !r.indexer || !r.indexer.active || !r.cfg || !(r.cfg.B > 1)) return null;
    var cfg = r.cfg;
    var dec = r.fwd_decode || {};
    var idx = r.indexer || {};
    var hw = r.hw || {};
    var indepRows = cfg.N_q * cfg.H_I;
    var sharedRows = cfg.B * cfg.N_q * cfg.H_I;
    var mmaM = Math.max(16, Number(hw.mma_m) || 128);
    var indepUtil = (typeof idx.idx_mma_util === 'number' && isFinite(idx.idx_mma_util))
      ? idx.idx_mma_util
      : (indepRows / (Math.ceil(indepRows / mmaM) * mmaM));
    var sharedUtil = (typeof idx.idx_mma_util_shared_k === 'number' && isFinite(idx.idx_mma_util_shared_k))
      ? idx.idx_mma_util_shared_k
      : (sharedRows / (Math.ceil(sharedRows / mmaM) * mmaM));
    var indepLayerUs = (typeof dec.t_idx_layer_ms === 'number' && isFinite(dec.t_idx_layer_ms))
      ? (dec.t_idx_layer_ms * 1000.0)
      : null;
    var sharedLayerUs = (typeof dec.t_idx_layer_shared_k_ms === 'number' && isFinite(dec.t_idx_layer_shared_k_ms))
      ? (dec.t_idx_layer_shared_k_ms * 1000.0)
      : null;
    var gainX = (indepLayerUs !== null && sharedLayerUs !== null && sharedLayerUs > 1e-9)
      ? (indepLayerUs / sharedLayerUs)
      : (sharedUtil / Math.max(1e-6, indepUtil));
    return {
      indepRows: indepRows,
      sharedRows: sharedRows,
      indepUtil: indepUtil,
      sharedUtil: sharedUtil,
      indepLayerUs: indepLayerUs,
      sharedLayerUs: sharedLayerUs,
      gainX: gainX
    };
  }

  function getSsdTelemetry(r) {
    var cfg = (r && r.cfg) ? r.cfg : {};
    var hw = (r && r.hw) ? r.hw : {};
    var mem = (r && r.memory_storage) ? r.memory_storage : {};
    var offloadOn = Boolean(cfg.ssd_offload);
    var B = Math.max(1, Number(cfg.B) || 1);
    var hbmResGib = (typeof mem.kv_gib_bin === 'number' && isFinite(mem.kv_gib_bin)) ? mem.kv_gib_bin : 0;
    var fullSingle = (typeof mem.kv_gib_full_single === 'number' && isFinite(mem.kv_gib_full_single))
      ? mem.kv_gib_full_single
      : ((typeof mem.kv_gib_single === 'number' && isFinite(mem.kv_gib_single)) ? mem.kv_gib_single : 0);
    var resSingle = (typeof mem.kv_gib_resident_single === 'number' && isFinite(mem.kv_gib_resident_single))
      ? mem.kv_gib_resident_single
      : fullSingle;
    var fullLogGib = fullSingle * B;
    var ssdSingle = (typeof mem.kv_gib_ssd_single === 'number' && isFinite(mem.kv_gib_ssd_single))
      ? mem.kv_gib_ssd_single
      : (offloadOn ? Math.max(0, fullSingle - resSingle) : 0);
    var ssdBinGib = (typeof mem.kv_gib_ssd_bin === 'number' && isFinite(mem.kv_gib_ssd_bin))
      ? mem.kv_gib_ssd_bin
      : (ssdSingle * B);
    var rb = offloadOn
      ? (mem.resident_breakdown_gib || {})
      : (mem.resident_breakdown_if_offloaded_gib || mem.resident_breakdown_gib || {});
    var l01Gib = (Number(rb.l0_l1_main) || 0) * B;
    var idxGib = (Number(rb.indexer) || 0) * B;
    var lruGib = (Number(rb.hot_lru_pool) || 0) * B;
    var swaGib = (typeof rb.swa_local === 'number' && isFinite(rb.swa_local))
      ? (rb.swa_local * B)
      : ((Number(mem.kv_gib_swa_single) || 0) * B);
    var ssdColdOnlySingle = (typeof mem.kv_gib_ssd_cold_only_single === 'number' && isFinite(mem.kv_gib_ssd_cold_only_single))
      ? mem.kv_gib_ssd_cold_only_single
      : (offloadOn ? Math.max(0, ssdSingle - (Number(rb.hot_lru_pool) || 0)) : 0);
    var ssdColdOnlyGib = (typeof mem.kv_gib_ssd_cold_only_bin === 'number' && isFinite(mem.kv_gib_ssd_cold_only_bin))
      ? mem.kv_gib_ssd_cold_only_bin
      : (ssdColdOnlySingle * B);
    var lRes = (typeof mem.L_resident === 'number' && isFinite(mem.L_resident)) ? mem.L_resident : Math.min(2, Number(cfg.L) || 0);
    var lOff = (typeof mem.L_offloaded === 'number' && isFinite(mem.L_offloaded)) ? mem.L_offloaded : Math.max(0, (Number(cfg.L) || 0) - lRes);
    var qHot = (typeof mem.q_hot_tokens === 'number' && isFinite(mem.q_hot_tokens)) ? mem.q_hot_tokens : Math.min(Number(cfg.N) || 0, 32768);
    var pcieActualMb = offloadOn
      ? ((typeof mem.pcie_step_mb === 'number' && isFinite(mem.pcie_step_mb)) ? mem.pcie_step_mb : 0)
      : 0.0;
    var pcieActualMs = offloadOn
      ? ((typeof mem.pcie_step_ms === 'number' && isFinite(mem.pcie_step_ms)) ? mem.pcie_step_ms : 0)
      : 0.0;
    var pcieIfOffMb = (typeof mem.pcie_if_offloaded_mb === 'number' && isFinite(mem.pcie_if_offloaded_mb))
      ? mem.pcie_if_offloaded_mb
      : ((typeof mem.pcie_step_mb === 'number' && isFinite(mem.pcie_step_mb)) ? mem.pcie_step_mb : 0);
    var pcieIfOffMs = (typeof mem.pcie_if_offloaded_ms === 'number' && isFinite(mem.pcie_if_offloaded_ms))
      ? mem.pcie_if_offloaded_ms
      : ((typeof mem.pcie_step_ms === 'number' && isFinite(mem.pcie_step_ms)) ? mem.pcie_step_ms : 0);
    var nvmeLatUs = offloadOn
      ? ((typeof mem.nvme_lat_us === 'number' && isFinite(mem.nvme_lat_us))
        ? mem.nvme_lat_us
        : ((hw.pcie_gbs || 50) >= 40 ? 80.0 : 100.0))
      : 0.0;
    var pcieLayerUs = offloadOn
      ? ((typeof mem.pcie_layer_us === 'number' && isFinite(mem.pcie_layer_us)) ? mem.pcie_layer_us : 0)
      : 0.0;
    var tFetchUs = offloadOn
      ? ((typeof mem.t_fetch_layer_us === 'number' && isFinite(mem.t_fetch_layer_us))
        ? mem.t_fetch_layer_us
        : (nvmeLatUs + pcieLayerUs))
      : 0.0;
    var dwpd = offloadOn
      ? ((typeof mem.ssd_dwpd_100k === 'number' && isFinite(mem.ssd_dwpd_100k)) ? mem.ssd_dwpd_100k : null)
      : 0.0;
    var dwpdIfOff = (typeof mem.ssd_dwpd_if_offloaded_100k === 'number' && isFinite(mem.ssd_dwpd_if_offloaded_100k))
      ? mem.ssd_dwpd_if_offloaded_100k
      : ((typeof mem.ssd_dwpd_100k === 'number' && isFinite(mem.ssd_dwpd_100k)) ? mem.ssd_dwpd_100k : null);
    var effLruHit = (typeof mem.lru_hit_rate_effective === 'number' && isFinite(mem.lru_hit_rate_effective))
      ? mem.lru_hit_rate_effective
      : ((typeof mem.effective_lru_hit_rate === 'number' && isFinite(mem.effective_lru_hit_rate))
        ? mem.effective_lru_hit_rate
        : (offloadOn ? (Number(cfg.lru_hit_rate) || 0) : 0.0));
    var cutRatio = (hbmResGib > 1e-9 && fullLogGib > hbmResGib) ? (fullLogGib / hbmResGib) : 1.0;
    var hbmPct = fullLogGib > 1e-9 ? clamp((hbmResGib / fullLogGib) * 100.0, 2, 100) : 100;
    var ssdColdPct = Math.max(0, 100 - hbmPct);
    var netColdGib = Math.max(0, fullLogGib - hbmResGib);
    return {
      B: B,
      offloadOn: offloadOn,
      hbmResGib: hbmResGib,
      fullSingle: fullSingle,
      resSingle: resSingle,
      fullLogGib: fullLogGib,
      ssdSingle: ssdSingle,
      ssdBinGib: ssdBinGib,
      ssdColdOnlySingle: ssdColdOnlySingle,
      ssdColdOnlyGib: ssdColdOnlyGib,
      netColdGib: netColdGib,
      l01Gib: l01Gib,
      idxGib: idxGib,
      lruGib: lruGib,
      swaGib: swaGib,
      lRes: lRes,
      lOff: lOff,
      qHot: qHot,
      pcieActualMb: pcieActualMb,
      pcieActualMs: pcieActualMs,
      pcieIfOffMb: pcieIfOffMb,
      pcieIfOffMs: pcieIfOffMs,
      nvmeLatUs: nvmeLatUs,
      pcieLayerUs: pcieLayerUs,
      tFetchUs: tFetchUs,
      dwpd: dwpd,
      dwpdIfOff: dwpdIfOff,
      effLruHit: effLruHit,
      cutRatio: cutRatio,
      hbmPct: hbmPct,
      ssdColdPct: ssdColdPct
    };
  }

  function fmtSignedPct(val, digits) {
    if (typeof val !== 'number' || !isFinite(val)) return '--';
    var d = digits === undefined ? 1 : digits;
    var prefix = val > 0 ? '+' : '';
    return prefix + val.toFixed(d) + '%';
  }

  function normalizeCpScheme(v) {
    var s = String(v || 'ring_splitkv').toLowerCase();
    if (s === 'magisparse' || s === 'ulysses' || s === 'usp' || s === 'ring_splitkv') return s;
    return 'ring_splitkv';
  }

  function normalizeWorkloadMode(v) {
    var s = String(v || 'inference').toLowerCase();
    if (s === 'training' || s === 'both' || s === 'inference') return s;
    return 'inference';
  }

  function normalizeTrainCpScheme(v) {
    var s = String(v || 'zigzag_ring').toLowerCase();
    if (s === 'zigzag_ring' || s === 'ring' || s === 'ulysses' || s === 'usp' || s === 'sparse_dispatch' || s === 'topk_union') {
      return s;
    }
    return 'zigzag_ring';
  }

  function normalizeScaleUpMode(v) {
    var s = String(v || 'auto').toLowerCase();
    if (s === 'force_on' || s === 'force_scale_up') return 'force_on';
    if (s === 'force_off' || s === 'force_pcie_only') return 'force_off';
    return 'auto';
  }

  function cpSchemeLabel(scheme) {
    var s = normalizeCpScheme(scheme);
    if (s === 'magisparse') return 'MagiSparse';
    if (s === 'ulysses') return 'Ulysses A2A';
    if (s === 'usp') return 'USP (2D 混合)';
    return 'Ring / Split-KV';
  }

  function trainCpSchemeLabel(scheme) {
    var s = normalizeTrainCpScheme(scheme);
    if (s === 'ring') return 'Ring (朴素环)';
    if (s === 'ulysses') return 'Ulysses A2A';
    if (s === 'usp') return 'USP (Ulysses x Ring)';
    if (s === 'sparse_dispatch') return 'MagiSparse (因果剪枝+分层)';
    if (s === 'topk_union') return 'TopK-Union (块并集)';
    return 'ZigZag Ring (均衡因果环)';
  }

  function scaleUpModeLabel(mode) {
    var s = normalizeScaleUpMode(mode);
    if (s === 'force_on') return '强制 Scale-Up';
    if (s === 'force_off') return '强制 PCIe-Only';
    return '硬件默认 (Auto)';
  }

  function statusClass(status) {
    var s = String(status || '').toLowerCase();
    if (s === 'pass' || s === 'ok') return 'status-pass';
    if (s === 'warn' || s === 'warning') return 'status-warn';
    if (s === 'fail' || s === 'spill' || s === 'error') return 'status-fail';
    if (s === 'info') return 'status-info';
    return 'status-neutral';
  }

  function statusLabelCn(status) {
    var s = String(status || '').toLowerCase();
    if (s === 'pass') return 'PASS';
    if (s === 'warn') return 'WARN';
    if (s === 'fail') return 'FAIL';
    if (s === 'spill') return 'SPILL';
    return String(status || '--').toUpperCase();
  }

  function bottleneckLabelCn(code) {
    switch (String(code || '')) {
      case 'COMP': return '算力受限 (Compute-Bound)';
      case 'BW': return '带宽受限 (Memory-Bound)';
      case 'SFU': return 'SFU 指数受限 (SFU-Bound)';
      case 'SMEM_SPILL': return 'SMEM/RF 溢出 (Spill)';
      case 'NONE': return '未启用';
      default: return String(code || '--');
    }
  }

  function bottleneckShort(code) {
    switch (String(code || '')) {
      case 'COMP': return 'Compute';
      case 'BW': return 'HBM-BW';
      case 'SFU': return 'SFU-Exp';
      case 'SMEM_SPILL': return 'SMEM溢出';
      case 'NONE': return '关闭';
      default: return String(code || '--');
    }
  }

  function bottleneckStatus(code) {
    if (code === 'COMP') return 'pass';
    if (code === 'SFU') return 'warn';
    if (code === 'BW') return 'warn';
    if (code === 'SMEM_SPILL') return 'fail';
    return 'neutral';
  }

  function showToast(msg, durationMs) {
    var container = $('toast-container');
    if (!container) return;
    var el = document.createElement('div');
    el.className = 'toast';
    el.textContent = msg;
    container.appendChild(el);
    var ms = durationMs || 2600;
    setTimeout(function () {
      if (el.parentNode) {
        el.style.opacity = '0';
        el.style.transition = 'opacity 0.2s ease';
        setTimeout(function () {
          if (el.parentNode) el.parentNode.removeChild(el);
        }, 220);
      }
    }, ms);
  }

  function getNS() {
    return root.AttnCodesign || {};
  }

  // =========================================================================
  // Theme & Mobile Drawer
  // =========================================================================
  function initTheme() {
    var saved = 'light';
    try {
      var stored = localStorage.getItem(THEME_STORAGE_KEY);
      if (stored === 'dark' || stored === 'light') {
        saved = stored;
      }
    } catch (e) {
      // Ignore storage access errors in restricted file:// environments
    }
    document.documentElement.setAttribute('data-theme', saved);
  }

  function toggleTheme() {
    var cur = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
    var next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch (e) {
      // Ignore storage error
    }
    renderCharts();
    showToast(next === 'dark' ? '已切换至深色主题 (Obsidian)' : '已切换至浅色主题 (Slate)');
  }

  function setSidebarOpen(open) {
    var sidebar = $('sidebar');
    var backdrop = $('sidebar-backdrop');
    var toggleBtn = $('btn-sidebar-toggle');
    if (sidebar) sidebar.classList.toggle('open', open);
    if (backdrop) backdrop.classList.toggle('open', open);
    if (toggleBtn) toggleBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  // =========================================================================
  // URL Hash Encode / Decode (Share Link)
  // =========================================================================
  function encodeHashPayload(obj) {
    var json = JSON.stringify(obj);
    var bytes = encodeURIComponent(json).replace(/%([0-9A-F]{2})/g, function (_, p1) {
      return String.fromCharCode(parseInt(p1, 16));
    });
    return btoa(bytes).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  }

  function decodeHashPayload(str) {
    var b64 = String(str || '').replace(/-/g, '+').replace(/_/g, '/');
    while (b64.length % 4) b64 += '=';
    var bin = atob(b64);
    var escaped = '';
    for (var i = 0; i < bin.length; i++) {
      var hex = bin.charCodeAt(i).toString(16);
      escaped += '%' + (hex.length < 2 ? '0' + hex : hex);
    }
    return JSON.parse(decodeURIComponent(escaped));
  }

  function tryLoadFromHash() {
    var hash = root.location ? String(root.location.hash || '') : '';
    if (!hash || hash.indexOf('#cfg=') !== 0) return false;
    try {
      var payload = decodeHashPayload(hash.slice(5));
      if (!payload || typeof payload !== 'object') return false;
      var ns = getNS();
      var hwId = normalizeHwId(payload.h || 'h800_sxm');
      state.selectedHwId = hwId;
      if (payload.hw && typeof payload.hw === 'object') {
        state.hw = Object.assign({}, ns.PRESETS.getHardwareById(hwId), payload.hw);
        state.hwIsCustomOverride = Boolean(payload.hc);
      } else {
        state.hw = ns.PRESETS.getHardwareById(hwId);
        state.hwIsCustomOverride = false;
      }
      setSelectValue($('hw-select'), state.selectedHwId);
      applyHwToForm(state.hw);

      var presetId = payload.p || 'custom';
      if (payload.c && typeof payload.c === 'object') {
        var hydrated = hydrateExternalConfig(payload.c);
        state.activePresetId = presetId;
        if (presetId !== 'custom') state.lastPresetId = presetId;
        state.hashPartialMissingCount = hydrated.missingCount;
        state.hashTopologyValidation = hydrated.topologyValidation || null;
        applyConfigToForm(hydrated.cfg);
        highlightActivePresetPill(presetId);
      } else {
        state.hashPartialMissingCount = 0;
        state.hashTopologyValidation = null;
        loadArchPreset(presetId, true);
      }
      return true;
    } catch (e) {
      return false;
    }
  }

  function normalizeHwId(id) {
    var raw = String(id || 'h800_sxm').toLowerCase();
    var ns = getNS();
    var list = (ns.PRESETS && ns.PRESETS.HARDWARE_PRESETS) ? ns.PRESETS.HARDWARE_PRESETS : [];
    for (var i = 0; i < list.length; i++) {
      if (list[i].id.toLowerCase() === raw) return list[i].id;
    }
    return 'h800_sxm';
  }

  // =========================================================================
  // Populate Header Presets & Hardware Selector
  // =========================================================================
  function populatePresetsAndHardware() {
    var ns = getNS();
    var presets = (ns.PRESETS && ns.PRESETS.ARCH_PRESETS) ? ns.PRESETS.ARCH_PRESETS : [];
    var hwList = (ns.PRESETS && ns.PRESETS.HARDWARE_PRESETS) ? ns.PRESETS.HARDWARE_PRESETS : [];

    var pillBox = $('preset-pills');
    if (pillBox) {
      pillBox.innerHTML = '';
      var prevGroup = null;
      for (var i = 0; i < presets.length; i++) {
        var p = presets[i];
        var grpId = PRESET_FAMILY_GROUP[p.id] || 0;
        if (i > 0 && prevGroup !== null && grpId !== prevGroup) {
          var sep = document.createElement('span');
          sep.className = 'preset-group-sep';
          sep.setAttribute('aria-hidden', 'true');
          pillBox.appendChild(sep);
        }
        prevGroup = grpId;
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'preset-pill';
        btn.setAttribute('data-preset-id', p.id);
        btn.title = p.name + (p.badge ? (' [' + p.badge + ']') : '') + ' - ' + p.description;
        btn.textContent = p.short_name;
        pillBox.appendChild(btn);
      }
    }

    var hwSel = $('hw-select');
    if (hwSel) {
      hwSel.innerHTML = '';
      var quadGroups = [
        { key: 'Flagship', label: '旗舰卡 (Flagship)' },
        { key: 'Q1', label: '象限 I: 高带宽极低算力 (Q1)' },
        { key: 'Q2', label: '象限 II: 低带宽中高算力 / 工作站 PCIe (Q2)' },
        { key: 'Q3', label: '象限 III: 双低 / 无原生 FP8 (Q3)' },
        { key: 'Custom', label: '自定义硬件 (Custom)' }
      ];
      var grouped = {};
      var extraKeys = [];
      for (var j = 0; j < hwList.length; j++) {
        var h = hwList[j];
        var qk = h.is_custom ? 'Custom' : String(h.quadrant || 'Other');
        if (!grouped[qk]) {
          grouped[qk] = [];
          var known = false;
          for (var gi = 0; gi < quadGroups.length; gi++) {
            if (quadGroups[gi].key === qk) {
              known = true;
              break;
            }
          }
          if (!known) extraKeys.push(qk);
        }
        grouped[qk].push(h);
      }
      for (var ek = 0; ek < extraKeys.length; ek++) {
        quadGroups.push({ key: extraKeys[ek], label: extraKeys[ek] });
      }
      for (var g = 0; g < quadGroups.length; g++) {
        var grp = quadGroups[g];
        var items = grouped[grp.key];
        if (!items || items.length === 0) continue;
        var optgroup = document.createElement('optgroup');
        optgroup.label = grp.label;
        for (var k = 0; k < items.length; k++) {
          var item = items[k];
          var opt = document.createElement('option');
          opt.value = item.id;
          opt.textContent = item.is_custom
            ? item.name
            : (item.name + ' (' + item.vram_gb + 'GB / ' + item.bw_gbs + ' GB/s)');
          optgroup.appendChild(opt);
        }
        hwSel.appendChild(optgroup);
      }
    }
  }

  function highlightActivePresetPill(presetId) {
    var pills = document.querySelectorAll('#preset-pills .preset-pill');
    for (var i = 0; i < pills.length; i++) {
      var pid = pills[i].getAttribute('data-preset-id');
      pills[i].classList.toggle('active', pid === presetId);
    }
  }

  // =========================================================================
  // Form <-> Config & Hardware Synchronization
  // =========================================================================
  function syncSliderFromTarget(targetId) {
    var target = $(targetId);
    var range = $(targetId + '-range');
    if (!target || !range) return;
    var val = Number(target.value);
    if (!isFinite(val)) return;
    if (range.getAttribute('data-scale') === 'log2') {
      var exp = Math.log2(Math.max(1024, val));
      var rMin = Number(range.min);
      var rMax = Number(range.max);
      range.value = String(Math.round(clamp(exp, rMin, rMax)));
    } else {
      var lo = Number(range.min);
      var hi = Number(range.max);
      range.value = String(clamp(val, lo, hi));
    }
  }

  function syncAllSlidersFromInputs() {
    var sliders = document.querySelectorAll('input[type="range"][data-sync-target]');
    for (var i = 0; i < sliders.length; i++) {
      var tid = sliders[i].getAttribute('data-sync-target');
      if (tid) syncSliderFromTarget(tid);
    }
  }

  function syncContextQuickChips(nVal) {
    var chips = document.querySelectorAll('#n-quick-chips .chip-btn');
    for (var i = 0; i < chips.length; i++) {
      var cn = Number(chips[i].getAttribute('data-n'));
      chips[i].classList.toggle('active', cn === Number(nVal));
    }
  }

  function syncSwaWindowPresets(wVal) {
    var btns = document.querySelectorAll('#swa-window-presets [data-swa-w]');
    var numW = Number(wVal);
    for (var i = 0; i < btns.length; i++) {
      var cw = Number(btns[i].getAttribute('data-swa-w'));
      var isAct = cw === numW;
      btns[i].classList.toggle('active', isAct);
      btns[i].setAttribute('aria-pressed', isAct ? 'true' : 'false');
    }
  }

  function updateHkvHint() {
    var mode = strVal('inp-mode', 'MSA2');
    var hq = numVal('inp-Hq', 128);
    var hkv = Math.max(1, numVal('inp-Hkv', 1));
    var g = hq / hkv;
    var gStr = Math.abs(g - Math.round(g)) < 1e-2 ? String(Math.round(g)) : g.toFixed(1);
    var hintEl = $('hint-Hkv');
    if (!hintEl) return;

    var hkvTxt;
    if (mode === 'MHA') {
      hkvTxt = 'MHA: H_kv=H_q';
    } else if (mode === 'MQA') {
      hkvTxt = 'MQA=1';
    } else if (mode === 'SWA') {
      hkvTxt = 'SWA G=' + gStr;
    } else if (mode === 'MLA') {
      hkvTxt = 'MLA=1 (Latent)';
    } else if (mode === 'DSA') {
      hkvTxt = 'DSA=1 (MLA 吸收)';
    } else if (mode === 'MSA_v1') {
      hkvTxt = 'MSA v1 G=' + gStr;
    } else if (mode === 'MSA2') {
      hkvTxt = 'Shared-KV MQA';
    } else if (mode === 'CSA') {
      hkvTxt = 'V4 CSA MQA=1';
    } else if (mode === 'HCA') {
      hkvTxt = 'V4 HCA MQA=1';
    } else if (mode === 'CSA2') {
      hkvTxt = 'V4.1 CED+HSI MQA=1';
    } else {
      hkvTxt = 'G=' + gStr;
    }
    hintEl.innerHTML = mathHtml(hkvTxt);
    hintEl.title = plainText(hkvTxt);
  }

  function updateBkHint(resultOpt) {
    var hintEl = $('hint-Bk');
    if (!hintEl) return;
    var sparseOn = boolVal('inp-sparse', true);
    var bk = Math.max(1, numVal('inp-Bk', 16));
    var raf = (resultOpt && resultOpt.memory_storage && typeof resultOpt.memory_storage.ssd_raf === 'number')
      ? resultOpt.memory_storage.ssd_raf
      : null;

    hintEl.classList.remove('hint-pass', 'hint-warn', 'hint-fail');

    var bkTxt;
    if (!sparseOn) {
      bkTxt = '非稀疏 (关闭)';
    } else if (bk === 1) {
      bkTxt = raf !== null
        ? ('Token 级! RAF ' + fmtNum(raf, 2) + 'x')
        : 'Token 级 (高 SSD RAF!)';
      hintEl.classList.add('hint-fail');
    } else if (raf !== null && raf > 1.25) {
      bkTxt = '跨页 RAF ' + fmtNum(raf, 2) + 'x';
      hintEl.classList.add('hint-warn');
    } else if (raf !== null && raf <= 1.01) {
      bkTxt = '4K 对齐 1.00x';
      hintEl.classList.add('hint-pass');
    } else if (bk < 16) {
      bkTxt = '小块 B_k=' + bk;
      hintEl.classList.add('hint-warn');
    } else {
      bkTxt = '块级 B_k=' + bk;
      hintEl.classList.add('hint-pass');
    }
    hintEl.innerHTML = mathHtml(bkTxt);
    hintEl.title = plainText(bkTxt);
  }

  function updateDependentControlStates() {
    var swaOn = boolVal('inp-swa-enabled', false);
    var sparseOn = boolVal('inp-sparse', true);
    var indexerOn = boolVal('inp-indexer', true);
    var ssdOn = boolVal('inp-ssd-offload', false);

    var swaSubIds = ['inp-swa-window', 'inp-swa-ratio'];
    var sparseOnlyIds = ['inp-Bk', 'inp-k', 'inp-indexer'];
    var indexerSubIds = ['inp-HI', 'inp-dI', 'inp-Cidx', 'inp-idx-prec', 'inp-lookahead', 'inp-hsi-pool', 'inp-cl-idx'];

    function setGroupDim(id, disabled) {
      var el = $(id);
      if (!el) return;
      var wrapper = el.closest('.field-block') || el.closest('.toggle-item');
      if (wrapper) {
        wrapper.classList.toggle('disabled-group', disabled);
      }
    }

    function setInputDisabled(id, disabled) {
      var el = $(id);
      if (el) el.disabled = Boolean(disabled);
    }

    for (var s = 0; s < swaSubIds.length; s++) {
      setGroupDim(swaSubIds[s], !swaOn);
      setInputDisabled(swaSubIds[s], !swaOn);
      setInputDisabled(swaSubIds[s] + '-range', !swaOn);
    }
    var swaPresetBox = $('swa-window-presets');
    if (swaPresetBox) {
      swaPresetBox.classList.toggle('disabled-group', !swaOn);
      var swaBtns = swaPresetBox.querySelectorAll('button');
      for (var sb = 0; sb < swaBtns.length; sb++) {
        swaBtns[sb].disabled = !swaOn;
      }
    }

    for (var i = 0; i < sparseOnlyIds.length; i++) {
      setGroupDim(sparseOnlyIds[i], !sparseOn);
    }
    for (var j = 0; j < indexerSubIds.length; j++) {
      setGroupDim(indexerSubIds[j], !sparseOn || !indexerOn);
    }

    // Explicit layer_topology governs per-group compression (kv_compress); disable & annotate global #inp-Cidx
    var hasActiveTopo = Boolean(state.extraCfg && state.extraCfg.layer_topology && Array.isArray(state.extraCfg.layer_topology.groups) && state.extraCfg.layer_topology.groups.length > 0);
    var cidxEl = $('inp-Cidx');
    if (cidxEl) {
      if (hasActiveTopo) {
        cidxEl.disabled = true;
        cidxEl.title = '显式分层拓扑 (layer_topology) 由各层组 kv_compress 接管索引压缩, 全局 C_idx 不参与计算';
        setGroupDim('inp-Cidx', true);
      } else {
        cidxEl.disabled = (!sparseOn || !indexerOn);
        cidxEl.title = '索引键序列维度压缩比 C_idx';
      }
    }
    var cidxHint = $('hint-Cidx');
    if (cidxHint) {
      cidxHint.textContent = hasActiveTopo ? '由层表压缩接管' : '';
      cidxHint.hidden = !hasActiveTopo;
      cidxHint.classList.toggle('hidden', !hasActiveTopo);
    }

    // Dim & disable LRU hit rate when MFlashKV SSD offload is OFF
    setGroupDim('inp-lru-hit', !ssdOn);
    setInputDisabled('inp-lru-hit', !ssdOn);
    setInputDisabled('inp-lru-hit-range', !ssdOn);
  }

  function applyConfigToForm(cfg) {
    if (!cfg) return;
    state.syncing = true;
    try {
      setInputValue('inp-mode', cfg.mode || 'MSA2');
      setInputValue('inp-L', cfg.L);
      setInputValue('inp-Hq', cfg.H_q);
      setInputValue('inp-Hkv', cfg.H_kv);
      setInputValue('inp-dk', cfg.d_k);
      setInputValue('inp-dv', cfg.d_v);
      setInputValue('inp-dR', cfg.d_R);
      setInputValue('inp-shared-kv', cfg.shared_kv);
      setInputValue('inp-mla-absorbed', cfg.mla_absorbed);
      setInputValue('inp-vo-rope', cfg.vo_rope);
      setInputValue('inp-causal', cfg.causal !== undefined ? cfg.causal : true);

      var swaOn = Boolean(cfg.swa_enabled);
      var swaWin = (typeof cfg.swa_window === 'number' && isFinite(cfg.swa_window))
        ? clamp(cfg.swa_window, 16, 8192)
        : 4096;
      var swaRatio = (typeof cfg.swa_layer_ratio === 'number' && isFinite(cfg.swa_layer_ratio))
        ? clamp(cfg.swa_layer_ratio, 0, 1)
        : (swaOn ? 0.75 : 0.0);
      var seqComp = (typeof cfg.kv_seq_compress === 'number' && isFinite(cfg.kv_seq_compress))
        ? Math.max(1, cfg.kv_seq_compress)
        : 1;
      var locSwa = (typeof cfg.local_swa_window === 'number' && isFinite(cfg.local_swa_window))
        ? clamp(cfg.local_swa_window, 0, 8192)
        : 0;
      var kvExtra = (typeof cfg.kv_record_extra_bytes === 'number' && isFinite(cfg.kv_record_extra_bytes))
        ? Math.max(0, cfg.kv_record_extra_bytes)
        : 0;
      setInputValue('inp-swa-enabled', swaOn);
      setInputValue('inp-swa-window', swaWin);
      setInputValue('inp-swa-ratio', swaRatio);
      setInputValue('inp-kv-seq-compress', seqComp);
      setInputValue('inp-local-swa-window', locSwa);
      setInputValue('inp-kv-extra-bytes', kvExtra);

      setInputValue('inp-N', cfg.N);
      setInputValue('inp-B', cfg.B);
      setInputValue('inp-Nq', cfg.N_q);
      setInputValue('inp-fwd-prec', cfg.fwd_prec || 'FP8');
      setInputValue('inp-kv-prec', cfg.kv_prec || 'FP8');
      setInputValue('inp-bwd-prec', cfg.bwd_prec || 'BF16');
      setInputValue('inp-obuf-prec', cfg.obuf_prec || 'BF16');

      setInputValue('inp-sparse', cfg.sparse_enabled);
      setInputValue('inp-Bk', cfg.B_k);
      setInputValue('inp-k', cfg.k);
      setInputValue('inp-indexer', cfg.indexer_enabled);
      setInputValue('inp-HI', cfg.H_I);
      setInputValue('inp-dI', cfg.d_I);
      setInputValue('inp-Cidx', cfg.C_idx);
      setInputValue('inp-idx-prec', cfg.idx_prec || 'FP8');
      setInputValue('inp-lookahead', cfg.lookahead_layers);
      setInputValue('inp-hsi-pool', cfg.hsi_pool);
      setInputValue('inp-cl-kv', cfg.cross_layer_kv_share);
      setInputValue('inp-cl-idx', cfg.cross_layer_idx_reuse);
      setInputValue('inp-ced-ratio', cfg.ced_prefill_ratio);

      setInputValue('inp-Br', cfg.Br);
      setInputValue('inp-Bc', cfg.Bc);
      setInputValue('inp-traversal', cfg.traversal || 'auto');
      setInputValue('inp-chunk-Nc', cfg.chunk_Nc);
      setInputValue('inp-double-buf', cfg.double_buffer !== undefined ? cfg.double_buffer : true);
      setInputValue('inp-recompute', cfg.recompute_p !== undefined ? cfg.recompute_p : true);
      setInputValue('inp-fake-acc', cfg.fake_accumulator);
      setInputValue('inp-kl-bwd', cfg.kl_bwd_enabled);

      setInputValue('inp-kv-budget', cfg.vram_kv_budget_gib);
      setInputValue('inp-tp', cfg.tp_size);
      setInputValue('inp-cp', cfg.cp_size);
      setInputValue('inp-cp-scheme', normalizeCpScheme(cfg.cp_scheme));
      setInputValue('inp-scaleup-mode', normalizeScaleUpMode(cfg.scale_up_mode));
      setInputValue('inp-ssd-offload', cfg.ssd_offload);
      var lruFrac = (typeof cfg.lru_hit_rate === 'number' && isFinite(cfg.lru_hit_rate))
        ? (cfg.lru_hit_rate <= 1.0 ? clamp(cfg.lru_hit_rate, 0, 0.999) : clamp(cfg.lru_hit_rate / 100.0, 0, 0.999))
        : 0.938;
      var lruPct = lruFrac * 100.0;
      setInputValue('inp-lru-hit', Number(lruPct.toFixed(1)));
      setInputValue('inp-moe-win', cfg.moe_window_us);

      setInputValue('inp-workload-mode', normalizeWorkloadMode(cfg.workload_mode));
      setInputValue('inp-train-tp', cfg.train_tp_size !== undefined ? cfg.train_tp_size : 1);
      setInputValue('inp-train-cp', cfg.train_cp_size !== undefined ? cfg.train_cp_size : 1);
      setInputValue('inp-train-cp-scheme', normalizeTrainCpScheme(cfg.train_cp_scheme));
      setInputValue('inp-train-usp-u', cfg.train_usp_ulysses !== undefined ? cfg.train_usp_ulysses : 1);
      setInputValue('inp-train-sp', cfg.train_sp_enabled !== undefined ? Boolean(cfg.train_sp_enabled) : true);
      setInputValue('inp-dp-attn', Boolean(cfg.dp_attn_enabled));
      setInputValue('inp-pd-disagg', Boolean(cfg.pd_disagg_enabled));
      setInputValue('inp-scaleout-bw', (typeof cfg.scale_out_bw_gbs === 'number' && isFinite(cfg.scale_out_bw_gbs)) ? Math.max(0, cfg.scale_out_bw_gbs) : 0);

      var nsApp = getNS();
      var fullBase = (nsApp.Engine && typeof nsApp.Engine.normalizeConfig === 'function')
        ? Object.assign({}, NEUTRAL_DEFAULT_CONFIG, nsApp.Engine.normalizeConfig(cfg))
        : Object.assign({}, NEUTRAL_DEFAULT_CONFIG, cfg);
      if (typeof cfg.d_model === 'number' && isFinite(cfg.d_model) && cfg.d_model > 0) {
        fullBase.d_model = Math.round(cfg.d_model);
      } else if (cfg.d_model === undefined || cfg.d_model === null) {
        fullBase.d_model = null;
      }
      fullBase.lru_hit_rate = lruFrac;
      fullBase.layer_topology = (cfg.layer_topology && typeof cfg.layer_topology === 'object')
        ? clonePlain(cfg.layer_topology)
        : null;

      state.baseCfg = clonePlain(fullBase);
      state.lruUiEdited = false;
      state.topologyExitedReason = null;

      state.extraCfg = {
        d_model: fullBase.d_model,
        d_k_train: fullBase.d_k_train !== undefined ? fullBase.d_k_train : null,
        d_v_train: fullBase.d_v_train !== undefined ? fullBase.d_v_train : null,
        local_tokens: fullBase.local_tokens !== undefined ? fullBase.local_tokens : 0,
        H_Ik: fullBase.H_Ik !== undefined ? fullBase.H_Ik : 1,
        idx_record_extra_bytes: (typeof fullBase.idx_record_extra_bytes === 'number' && isFinite(fullBase.idx_record_extra_bytes))
          ? Math.max(0, fullBase.idx_record_extra_bytes)
          : 0,
        out_prec: String(fullBase.out_prec || 'BF16'),
        comm_prec: String(fullBase.comm_prec || 'BF16'),
        idx_selection_groups: (typeof fullBase.idx_selection_groups === 'number' && isFinite(fullBase.idx_selection_groups) && fullBase.idx_selection_groups > 0)
          ? Math.round(fullBase.idx_selection_groups)
          : null,
        shared_prefix_k: Boolean(fullBase.shared_prefix_k),
        packed_32bit_topk: (cfg.packed_32bit_topk !== undefined && cfg.packed_32bit_topk !== null)
          ? Boolean(cfg.packed_32bit_topk)
          : ((fullBase.packed_32bit_topk !== undefined && fullBase.packed_32bit_topk !== null)
            ? Boolean(fullBase.packed_32bit_topk)
            : null),
        layer_topology: fullBase.layer_topology ? clonePlain(fullBase.layer_topology) : null
      };

      syncAllSlidersFromInputs();
      syncSliderFromTarget('inp-swa-window');
      syncContextQuickChips(cfg.N);
      syncSwaWindowPresets(swaWin);
      updateHkvHint();
      updateBkHint();
      updateDependentControlStates();
    } finally {
      state.syncing = false;
    }
  }

  function readConfigFromForm() {
    var base = state.baseCfg ? clonePlain(state.baseCfg) : clonePlain(NEUTRAL_DEFAULT_CONFIG);
    var lruPctDom = clamp(numVal('inp-lru-hit', 93.8), 0, 99.9);
    var lruRate = lruPctDom / 100.0;
    if (!state.lruUiEdited && state.baseCfg && typeof state.baseCfg.lru_hit_rate === 'number' && isFinite(state.baseCfg.lru_hit_rate)) {
      var expectedDom = Number((state.baseCfg.lru_hit_rate * 100.0).toFixed(1));
      if (Math.abs(lruPctDom - expectedDom) < 1e-6) {
        lruRate = state.baseCfg.lru_hit_rate;
      }
    }
    var cfgOut = Object.assign(base, {
      mode: strVal('inp-mode', 'MSA2'),
      L: numVal('inp-L', 68),
      H_q: numVal('inp-Hq', 128),
      H_kv: numVal('inp-Hkv', 1),
      d_k: numVal('inp-dk', 256),
      d_v: numVal('inp-dv', 192),
      d_R: numVal('inp-dR', 64),
      d_model: state.extraCfg.d_model,
      d_k_train: state.extraCfg.d_k_train,
      d_v_train: state.extraCfg.d_v_train,
      N: numVal('inp-N', 1048576),
      B: numVal('inp-B', 1),
      N_q: numVal('inp-Nq', 1),
      causal: boolVal('inp-causal', true),
      shared_kv: boolVal('inp-shared-kv', true),
      mla_absorbed: boolVal('inp-mla-absorbed', false),
      vo_rope: boolVal('inp-vo-rope', false),
      fwd_prec: strVal('inp-fwd-prec', 'FP8'),
      kv_prec: strVal('inp-kv-prec', 'FP8'),
      bwd_prec: strVal('inp-bwd-prec', 'BF16'),
      obuf_prec: strVal('inp-obuf-prec', 'BF16'),
      out_prec: String(state.extraCfg.out_prec || base.out_prec || 'BF16'),
      comm_prec: String(state.extraCfg.comm_prec || base.comm_prec || 'BF16'),
      swa_enabled: boolVal('inp-swa-enabled', false),
      swa_window: clamp(numVal('inp-swa-window', 4096), 16, 8192),
      swa_layer_ratio: clamp(numVal('inp-swa-ratio', 0.0), 0, 1),
      kv_seq_compress: Math.max(1, numVal('inp-kv-seq-compress', 1)),
      local_swa_window: clamp(numVal('inp-local-swa-window', 0), 0, 8192),
      kv_record_extra_bytes: Math.max(0, numVal('inp-kv-extra-bytes', 0)),
      idx_record_extra_bytes: Math.max(0, Number(state.extraCfg.idx_record_extra_bytes) || 0),
      sparse_enabled: boolVal('inp-sparse', true),
      B_k: numVal('inp-Bk', 16),
      k: numVal('inp-k', 128),
      local_tokens: state.extraCfg.local_tokens,
      indexer_enabled: boolVal('inp-indexer', true),
      H_I: numVal('inp-HI', 16),
      H_Ik: state.extraCfg.H_Ik || 1,
      d_I: numVal('inp-dI', 128),
      C_idx: numVal('inp-Cidx', 4),
      idx_prec: strVal('inp-idx-prec', 'FP4s'),
      idx_selection_groups: state.extraCfg.idx_selection_groups !== undefined ? state.extraCfg.idx_selection_groups : null,
      shared_prefix_k: Boolean(state.extraCfg.shared_prefix_k),
      packed_32bit_topk: (state.extraCfg.packed_32bit_topk !== undefined && state.extraCfg.packed_32bit_topk !== null)
        ? Boolean(state.extraCfg.packed_32bit_topk)
        : null,
      lookahead_layers: numVal('inp-lookahead', 2),
      hsi_pool: numVal('inp-hsi-pool', 0),
      cross_layer_kv_share: numVal('inp-cl-kv', 1.0),
      cross_layer_idx_reuse: numVal('inp-cl-idx', 0.0),
      ced_prefill_ratio: numVal('inp-ced-ratio', 1.0),
      Br: numVal('inp-Br', 128),
      Bc: numVal('inp-Bc', 64),
      double_buffer: boolVal('inp-double-buf', true),
      recompute_p: boolVal('inp-recompute', true),
      traversal: strVal('inp-traversal', 'auto'),
      chunk_Nc: numVal('inp-chunk-Nc', 0),
      fake_accumulator: boolVal('inp-fake-acc', true),
      kl_bwd_enabled: boolVal('inp-kl-bwd', false),
      vram_kv_budget_gib: numVal('inp-kv-budget', 16),
      tp_size: numVal('inp-tp', 1),
      cp_size: numVal('inp-cp', 1),
      cp_scheme: normalizeCpScheme(strVal('inp-cp-scheme', 'ring_splitkv')),
      scale_up_mode: normalizeScaleUpMode(strVal('inp-scaleup-mode', 'auto')),
      ssd_offload: boolVal('inp-ssd-offload', false),
      lru_hit_rate: lruRate,
      moe_window_us: numVal('inp-moe-win', 812),
      workload_mode: normalizeWorkloadMode(strVal('inp-workload-mode', base.workload_mode || 'inference')),
      train_tp_size: numVal('inp-train-tp', base.train_tp_size !== undefined ? base.train_tp_size : 1),
      train_cp_size: numVal('inp-train-cp', base.train_cp_size !== undefined ? base.train_cp_size : 1),
      train_cp_scheme: normalizeTrainCpScheme(strVal('inp-train-cp-scheme', base.train_cp_scheme || 'zigzag_ring')),
      train_usp_ulysses: numVal('inp-train-usp-u', base.train_usp_ulysses !== undefined ? base.train_usp_ulysses : 1),
      train_sp_enabled: boolVal('inp-train-sp', base.train_sp_enabled !== undefined ? base.train_sp_enabled : true),
      dp_attn_enabled: boolVal('inp-dp-attn', Boolean(base.dp_attn_enabled)),
      pd_disagg_enabled: boolVal('inp-pd-disagg', Boolean(base.pd_disagg_enabled)),
      scale_out_bw_gbs: Math.max(0, numVal('inp-scaleout-bw', (typeof base.scale_out_bw_gbs === 'number' && isFinite(base.scale_out_bw_gbs)) ? base.scale_out_bw_gbs : 0))
    });
    if (state.extraCfg.layer_topology && typeof state.extraCfg.layer_topology === 'object') {
      cfgOut.layer_topology = clonePlain(state.extraCfg.layer_topology);
    } else {
      cfgOut.layer_topology = null;
    }
    return cfgOut;
  }

  function applyHwToForm(hw) {
    if (!hw) return;
    state.syncing = true;
    try {
      state.hwBase = clonePlain(hw);
      state.customHwMeta = {
        scale_out_lat_us: (typeof hw.scale_out_lat_us === 'number' && isFinite(hw.scale_out_lat_us) && hw.scale_out_lat_us > 0)
          ? hw.scale_out_lat_us
          : null,
        scale_out_proto: (typeof hw.scale_out_proto === 'string' && hw.scale_out_proto.trim())
          ? hw.scale_out_proto.trim()
          : null
      };
      setInputValue('hw-vram', hw.vram_gb);
      setInputValue('hw-bw', hw.bw_gbs);
      setInputValue('hw-bf16', hw.bf16_tflops);
      setInputValue('hw-fp8', hw.fp8_tflops);
      setInputValue('hw-fp4', hw.fp4_tflops);
      setInputValue('hw-smem', hw.smem_kib);
      setInputValue('hw-rf', hw.rf_kib);
      setInputValue('hw-mma-m', hw.mma_m);
      setInputValue('hw-sfu-bf16', hw.r_hw_bf16);
      setInputValue('hw-sfu-fp8', hw.r_hw_fp8);
      setInputValue('hw-sfu-fp4', hw.r_hw_fp4);
      setInputValue('hw-pcie', hw.pcie_gbs);
      setInputValue('hw-nvlink', hw.nvlink_gbs !== undefined ? hw.nvlink_gbs : 0);
      setInputValue('hw-su-domain', hw.scale_up_domain_size !== undefined ? hw.scale_up_domain_size : (hw.has_nvlink ? 8 : 1));
      setInputValue('hw-scaleout-gbs', hw.scale_out_gbs !== undefined ? hw.scale_out_gbs : ((hw.nvlink_gbs || 0) >= 1800 ? 100 : (hw.has_nvlink ? 50 : 12.5)));
      setInputValue('hw-native-fp8', hw.native_fp8);
      setInputValue('hw-native-fp4', hw.native_fp4);
      setInputValue('hw-has-nvlink', Boolean(hw.has_nvlink));
    } finally {
      state.syncing = false;
    }
  }

  function readHwFromForm() {
    var ns = getNS();
    var presetBase = ns.PRESETS ? ns.PRESETS.getHardwareById(state.selectedHwId) : (state.hw || {});
    // Preserve custom non-DOM hardware fields (tmem_kib, cta2_*, scale_up_lat_us, pcie_lat_us, has_tma, has_2cta_mma)
    var hwSrc = (state.hwBase && (!state.hwBase.id || state.hwBase.id === state.selectedHwId))
      ? state.hwBase
      : ((state.hwIsCustomOverride && state.hw && (!state.hw.id || state.hw.id === state.selectedHwId))
        ? state.hw
        : null);
    var base = hwSrc ? Object.assign({}, presetBase, hwSrc) : presetBase;
    var bf16 = numVal('hw-bf16', base.bf16_tflops || 989.5);
    var fp8 = numVal('hw-fp8', base.fp8_tflops || 0);
    var fp4 = numVal('hw-fp4', base.fp4_tflops || 0);
    var nativeFp8 = boolVal('hw-native-fp8', base.native_fp8);
    var nativeFp4 = boolVal('hw-native-fp4', base.native_fp4);
    var smemKib = numVal('hw-smem', base.smem_kib || 228);
    var rfKib = numVal('hw-rf', base.rf_kib || 256);
    var rHwBf16 = numVal('hw-sfu-bf16', base.r_hw_bf16 || 512);
    var rHwFp8 = numVal('hw-sfu-fp8', base.r_hw_fp8 || 1024);
    var rHwFp4 = numVal('hw-sfu-fp4', base.r_hw_fp4 || 2048);
    var pcieGbs = numVal('hw-pcie', base.pcie_gbs || 50);
    var nvlinkGbs = Math.max(0, numVal('hw-nvlink', base.nvlink_gbs || 0));
    var hasNvlink = boolVal('hw-has-nvlink', base.has_nvlink);

    var pcieGen = pcieGbs >= 80 ? 'PCIe6' : (pcieGbs >= 40 ? 'PCIe5' : 'PCIe4');
    var scaleUpProto = base.scale_up_proto || '';
    if (!hasNvlink) {
      scaleUpProto = 'None (' + pcieGen + ')';
    } else if (!scaleUpProto || scaleUpProto.indexOf('None') === 0 || scaleUpProto === 'Custom') {
      scaleUpProto = 'Scale-Up';
    } else if (nvlinkGbs !== base.nvlink_gbs) {
      scaleUpProto = String(scaleUpProto).replace(/\s*\([^)]*G[^)]*\)\s*/i, '').trim() || 'Scale-Up';
    }

    var scaleUpLatUs = !hasNvlink
      ? 0
      : ((!base.has_nvlink || nvlinkGbs !== base.nvlink_gbs || !(base.scale_up_lat_us > 0))
        ? (nvlinkGbs >= 1500 ? 2.0 : (nvlinkGbs >= 800 ? 2.5 : 3.0))
        : base.scale_up_lat_us);
    var pcieLatUs = (pcieGbs !== base.pcie_gbs || !(base.pcie_lat_us > 0))
      ? (pcieGbs >= 80 ? 10.0 : (pcieGbs >= 40 ? 14.0 : 18.0))
      : base.pcie_lat_us;

    var defaultSuDomain = hasNvlink
      ? ((nvlinkGbs >= 1800 && /nvl72/i.test(String(base.id || ''))) ? 72 : 8)
      : 1;
    var baseSuDomain = (typeof base.scale_up_domain_size === 'number' && isFinite(base.scale_up_domain_size) && base.scale_up_domain_size >= 1)
      ? Math.round(base.scale_up_domain_size)
      : defaultSuDomain;
    var scaleUpDomainSize = Math.max(1, Math.round(numVal('hw-su-domain', baseSuDomain)));

    var defaultScaleOutGbs = (nvlinkGbs >= 1800) ? 100.0 : (hasNvlink ? 50.0 : 12.5);
    var baseScaleOutGbs = (typeof base.scale_out_gbs === 'number' && isFinite(base.scale_out_gbs) && base.scale_out_gbs > 0)
      ? base.scale_out_gbs
      : defaultScaleOutGbs;
    var scaleOutGbs = Math.max(0.1, numVal('hw-scaleout-gbs', baseScaleOutGbs));

    var metaScaleOutLat = (state.customHwMeta && typeof state.customHwMeta.scale_out_lat_us === 'number' && isFinite(state.customHwMeta.scale_out_lat_us) && state.customHwMeta.scale_out_lat_us > 0)
      ? state.customHwMeta.scale_out_lat_us
      : null;
    var baseScaleOutLat = (typeof base.scale_out_lat_us === 'number' && isFinite(base.scale_out_lat_us) && base.scale_out_lat_us > 0)
      ? base.scale_out_lat_us
      : metaScaleOutLat;
    var scaleOutLatUs = (Math.abs(scaleOutGbs - baseScaleOutGbs) > 1e-6 || !(baseScaleOutLat > 0))
      ? (scaleOutGbs >= 100 ? 3.5 : (scaleOutGbs >= 50 ? 5.0 : 8.0))
      : baseScaleOutLat;

    var metaScaleOutProto = (state.customHwMeta && typeof state.customHwMeta.scale_out_proto === 'string' && state.customHwMeta.scale_out_proto.trim())
      ? state.customHwMeta.scale_out_proto.trim()
      : '';
    var baseScaleOutProto = (typeof base.scale_out_proto === 'string' && base.scale_out_proto.trim())
      ? base.scale_out_proto.trim()
      : metaScaleOutProto;
    var scaleOutProto = (Math.abs(scaleOutGbs - baseScaleOutGbs) > 1e-6 || !baseScaleOutProto)
      ? (scaleOutGbs >= 100 ? 'IB XDR 800G' : (scaleOutGbs >= 50 ? 'IB NDR 400G' : 'RoCEv2 100G'))
      : baseScaleOutProto;

    var interconnect = base.interconnect || '';
    if (!interconnect || hasNvlink !== Boolean(base.has_nvlink) || nvlinkGbs !== base.nvlink_gbs || pcieGbs !== base.pcie_gbs) {
      interconnect = hasNvlink
        ? (scaleUpProto + ' (' + Math.round(nvlinkGbs) + ' GB/s)')
        : ('仅 ' + pcieGen + ' (' + Math.round(pcieGbs) + ' GB/s)');
    }

    var sramLabel = base.sram_label || ('SMEM ' + Math.round(smemKib) + 'K');
    if (!base.sram_label || smemKib !== base.smem_kib || rfKib !== base.rf_kib) {
      if (base.tmem_kib > 0) {
        sramLabel = 'SMEM ' + Math.round(smemKib) + 'K + TMEM ' + base.tmem_kib + 'K';
      } else if (base.sram_label && base.sram_label.indexOf('LDS') === 0) {
        sramLabel = 'LDS ' + Math.round(smemKib) + 'K + RF ' + Math.round(rfKib) + 'K';
      } else if (base.sram_label && base.sram_label.indexOf('UB/L1') === 0) {
        sramLabel = 'UB/L1 ' + Math.round(smemKib) + 'K';
      } else if (base.sram_label && base.sram_label.indexOf('No TMEM') >= 0) {
        sramLabel = 'SMEM ' + Math.round(smemKib) + 'K (No TMEM)';
      } else {
        sramLabel = 'SMEM ' + Math.round(smemKib) + 'K';
      }
    }

    var cta2SmemKib = base.has_2cta_mma
      ? ((smemKib !== base.smem_kib) ? Math.round(smemKib * 2) : (base.cta2_smem_kib || Math.round(smemKib * 2)))
      : (base.cta2_smem_kib || 0);

    var sfuTexps = base.sfu_texps;
    if (bf16 !== base.bf16_tflops || rHwBf16 !== base.r_hw_bf16 || !(sfuTexps > 0)) {
      var baseEffSfu = (base.bf16_tflops > 0 && base.r_hw_bf16 > 0) ? (base.bf16_tflops / base.r_hw_bf16) : 0;
      var rawOverEff = (base.sfu_texps > 0 && baseEffSfu > 0) ? (base.sfu_texps / baseEffSfu) : 2.0;
      sfuTexps = Number(((bf16 / Math.max(1, rHwBf16)) * rawOverEff).toFixed(2));
    }

    var customCopy = Object.assign({}, base, {
      vram_gb: numVal('hw-vram', base.vram_gb || 80),
      bw_gbs: numVal('hw-bw', base.bw_gbs || 3350),
      bf16_tflops: bf16,
      fp8_tflops: fp8,
      fp4_tflops: fp4,
      native_fp8: nativeFp8,
      native_fp4: nativeFp4,
      smem_kib: smemKib,
      rf_kib: rfKib,
      cta2_smem_kib: cta2SmemKib,
      sram_label: sramLabel,
      mma_m: numVal('hw-mma-m', base.mma_m || 128),
      r_hw_bf16: rHwBf16,
      r_hw_fp8: rHwFp8,
      r_hw_fp4: rHwFp4,
      sfu_texps: sfuTexps,
      pcie_gbs: pcieGbs,
      pcie_lat_us: pcieLatUs,
      nvlink_gbs: nvlinkGbs,
      has_nvlink: hasNvlink,
      scale_up_proto: scaleUpProto,
      scale_up_lat_us: scaleUpLatUs,
      scale_up_domain_size: scaleUpDomainSize,
      scale_out_gbs: scaleOutGbs,
      scale_out_lat_us: scaleOutLatUs,
      scale_out_proto: scaleOutProto,
      interconnect: interconnect
    });

    if (state.hwIsCustomOverride && !presetBase.is_custom) {
      customCopy.name = presetBase.name + ' (自定义)';
      customCopy.short_name = presetBase.short_name + '*';
      customCopy.quadrant_label = presetBase.quadrant_label + ' [覆写]';
    }
    return customCopy;
  }

  function loadArchPreset(presetId, silent) {
    var ns = getNS();
    if (!ns.PRESETS) return;
    var preset = ns.PRESETS.getArchById(presetId);
    if (!preset) return;
    state.activePresetId = preset.id;
    if (preset.id !== 'custom') {
      state.lastPresetId = preset.id;
    }
    applyConfigToForm(preset.config);
    highlightActivePresetPill(preset.id);
    recalculate();
    if (!silent) {
      showToast('已加载架构预设: ' + preset.short_name + ' (' + preset.badge + ')');
    }
  }

  function selectHardware(hwId, silent) {
    var ns = getNS();
    if (!ns.PRESETS) return;
    var resolvedId = normalizeHwId(hwId);
    state.selectedHwId = resolvedId;
    state.hwIsCustomOverride = false;
    state.hw = ns.PRESETS.getHardwareById(resolvedId);
    setSelectValue($('hw-select'), resolvedId);
    applyHwToForm(state.hw);
    recalculate();
    if (!silent) {
      showToast('已切换目标芯片: ' + state.hw.name);
    }
  }

  function markCustomPreset() {
    if (state.activePresetId !== 'custom') {
      state.activePresetId = 'custom';
      highlightActivePresetPill('custom');
    }
  }

  // =========================================================================
  // Core Recalculation & UI Rendering Pipeline
  // =========================================================================
  function scheduleRecalculate() {
    if (state.recalcTimer) clearTimeout(state.recalcTimer);
    state.recalcTimer = setTimeout(function () {
      state.recalcTimer = null;
      recalculate();
    }, 24);
  }

  function recalculate() {
    var ns = getNS();
    if (!ns.Engine || typeof ns.Engine.computeAll !== 'function') return;

    var cfg = readConfigFromForm();
    var hw = state.hwIsCustomOverride ? readHwFromForm() : (state.hw || ns.PRESETS.getHardwareById(state.selectedHwId));
    state.hw = hw;

    var result = ns.Engine.computeAll(cfg, hw);
    var hwMatrix = ns.Engine.compareHardwareMatrix(cfg);
    var traversalSweep = ns.Engine.sweepTraversalG(cfg, hw);
    var contextSweep = ns.Engine.sweepContext(cfg, hw);
    var parallelSweep = (typeof ns.Engine.sweepParallelContext === 'function')
      ? ns.Engine.sweepParallelContext(cfg, hw)
      : null;

    state.lastResult = result;
    state.lastHwMatrix = hwMatrix;
    state.lastTraversalSweep = traversalSweep;
    state.lastContextSweep = contextSweep;
    state.lastParallelSweep = parallelSweep;

    renderSidebarSummary(result);
    renderTopKpis(result);
    renderTabOverview(result);
    renderTabRoofline(result, hwMatrix);
    renderTabBackward(result, traversalSweep);
    renderTabScaling(result, contextSweep);
    renderTabParallel(result);
    renderTabMatrix(result, hwMatrix);
    renderFormulaStrips(result);
    if (state.modalConstraintId) {
      renderConstraintModal();
    }
    renderCharts();
  }

  function renderCharts() {
    var ns = getNS();
    if (!ns.Charts || !state.lastResult) return;
    var tooltipEl = $('svg-tooltip');
    var result = state.lastResult;

    if (typeof ns.Charts.renderWallsSmem === 'function') {
      try {
        ns.Charts.renderWallsSmem($('chart-walls-smem'), result, tooltipEl);
      } catch (err) {
        console.error('[Charts] renderWallsSmem error:', err);
      }
    }
    if (typeof ns.Charts.renderTileSsd === 'function') {
      try {
        ns.Charts.renderTileSsd($('chart-tile-ssd'), result, tooltipEl);
      } catch (err) {
        console.error('[Charts] renderTileSsd error:', err);
      }
    }
    if (typeof ns.Charts.renderRoofline === 'function') {
      try {
        ns.Charts.renderRoofline($('chart-roofline'), result, state.lastHwMatrix || [], tooltipEl);
      } catch (err) {
        console.error('[Charts] renderRoofline error:', err);
      }
    }
    if (typeof ns.Charts.renderHardwareEnvelope === 'function') {
      try {
        ns.Charts.renderHardwareEnvelope(
          $('chart-hw-envelope'),
          result,
          state.lastHwMatrix || [],
          state.envelopeChartMode || 'dual',
          tooltipEl
        );
      } catch (err) {
        console.error('[Charts] renderHardwareEnvelope error:', err);
      }
    }
    if (typeof ns.Charts.renderBwdCrossover === 'function') {
      try {
        ns.Charts.renderBwdCrossover($('chart-bwd-crossover'), result, state.lastTraversalSweep, tooltipEl);
      } catch (err) {
        console.error('[Charts] renderBwdCrossover error:', err);
      }
    }
    if (typeof ns.Charts.renderScaling === 'function') {
      try {
        ns.Charts.renderScaling($('chart-scaling'), state.lastContextSweep || [], result, tooltipEl);
      } catch (err) {
        console.error('[Charts] renderScaling error:', err);
      }
    }
    if (typeof ns.Charts.renderParallelScaling === 'function') {
      try {
        ns.Charts.renderParallelScaling(
          $('chart-parallel-scaling'),
          result,
          state.lastParallelSweep,
          state.parallelChartMode || 'decode',
          tooltipEl
        );
      } catch (err) {
        console.error('[Charts] renderParallelScaling error:', err);
      }
    }
  }

  // =========================================================================
  // Sidebar Summary Chips & Top 6 KPI Strip
  // =========================================================================
  function renderSidebarSummary(r) {
    var chipG = $('meta-chip-g');
    var chipT = $('meta-chip-t');
    var chipP = $('meta-chip-prec');
    var chipSsd = $('meta-chip-ssd');
    var chipSwa = $('meta-chip-swa');
    var chipPar = $('meta-chip-par');
    var ns = getNS();
    var ssd = getSsdTelemetry(r);
    var swaOn = Boolean(r.cfg.swa_enabled);
    var seqComp = Math.max(1, Number(r.cfg.kv_seq_compress) || 1);
    var locSwa = Math.max(0, Number(r.cfg.local_swa_window) || 0);

    if (chipG) {
      var gText = Math.abs(r.meta.G_dec - Math.round(r.meta.G_dec)) < 1e-2
        ? String(Math.round(r.meta.G_dec))
        : r.meta.G_dec.toFixed(1);
      chipG.textContent = 'G = ' + gText;
    }
    if (chipT) {
      var chipTTxt;
      if (r.cfg.sparse_enabled) {
        chipTTxt = 'T_act = ' + Math.round(r.meta.T_active);
      } else if (swaOn) {
        if (r.cfg.swa_layer_ratio >= 0.999) {
          chipTTxt = 'SWA W=' + fmtWindowShort(r.cfg.swa_window);
        } else {
          chipTTxt = 'Hybrid T=' + fmtTokensCompact(r.meta.T_active);
        }
      } else if (seqComp > 1) {
        chipTTxt = 'Comp ' + seqComp + 'x (' + Math.round(r.meta.T_active) + ')';
      } else {
        var nLbl = ns.Engine ? ns.Engine.formatContextLabel(r.cfg.N) : String(r.cfg.N);
        chipTTxt = 'Dense ' + nLbl;
      }
      chipT.innerHTML = mathHtml(chipTTxt);
      chipT.title = plainText(chipTTxt);
    }
    if (chipP) {
      chipP.textContent = r.meta.fwd_prec_fallback
        ? (r.meta.effective_fwd_prec + ' (回退)')
        : r.meta.effective_fwd_prec;
    }
    if (chipSsd) {
      var parActChip = getActivePerGpuKvGib(r);
      var polCapChip = (typeof r.memory_storage.vram_policy_cap_gib === 'number' && isFinite(r.memory_storage.vram_policy_cap_gib))
        ? r.memory_storage.vram_policy_cap_gib
        : (r.hw.vram_gb * 0.85);
      var overPolChip = parActChip > polCapChip;
      var overBudChip = parActChip > r.memory_storage.vram_kv_budget_gib;
      var parActChipObj = (r.inference_parallel && r.inference_parallel.active) ? r.inference_parallel.active : null;
      var peakRankTip = fmtPeakRankNote(parActChipObj);
      if (ssd.offloadOn) {
        var ssdChipWarn = (r.memory_storage.ssd_raf > 1.25) || overPolChip || overBudChip;
        chipSsd.classList.remove('hidden');
        chipSsd.classList.toggle('is-warn', ssdChipWarn);
        chipSsd.textContent = overPolChip
          ? ('MFlashKV 超85% ' + fmtNum(parActChip, 1) + 'G')
          : ('MFlashKV HBM ' + fmtNum(parActChip, 2) + 'G');
        chipSsd.title = 'MFlashKV SSD 卸载开启: 单卡 HBM 常驻 ' + fmtNum(parActChip, 2) + ' GiB / 逻辑 ' + fmtNum(ssd.fullLogGib, 2) + ' GiB (85% 策略线 ' + fmtNum(polCapChip, 1) + ' GiB, SSD 备份 ' + fmtNum(ssd.ssdBinGib, 2) + ' GiB, 纯冷 ' + fmtNum(ssd.ssdColdOnlyGib, 2) + ' GiB' + (peakRankTip ? (', ' + peakRankTip) : '') + ') - 点击定位 Group 05 拆解';
      } else if (overPolChip || overBudChip) {
        chipSsd.classList.remove('hidden');
        chipSsd.classList.add('is-warn');
        chipSsd.textContent = (overPolChip ? 'KV 超85% ' : 'KV 超预算 ') + fmtNum(parActChip, 1) + 'G';
        chipSsd.title = '未启用 SSD 卸载 (实际 PCIe 0 MB), 当前单卡 KV 超出' + (overPolChip ? (' 85% 策略线 ' + fmtNum(polCapChip, 1) + ' GiB') : ' HBM 预算') + (peakRankTip ? (' | ' + peakRankTip) : '') + ' - 点击展开 Group 05 启用 MFlashKV';
      } else {
        chipSsd.classList.add('hidden');
        chipSsd.classList.remove('is-warn');
      }
    }
    if (chipSwa) {
      if (swaOn) {
        var swaChipTxt = 'SWA W=' + fmtWindowShort(r.cfg.swa_window);
        chipSwa.classList.remove('hidden');
        chipSwa.innerHTML = mathHtml(swaChipTxt);
        chipSwa.title = '滑窗 SWA 启用: W=' + r.cfg.swa_window + ' tok, 滑窗层占比 ' + Math.round((r.cfg.swa_layer_ratio || 0) * 100) + '% - 点击定位滑窗设置';
      } else if (locSwa > 0) {
        var locChipTxt = 'LocSWA ' + fmtWindowShort(locSwa);
        chipSwa.classList.remove('hidden');
        chipSwa.innerHTML = mathHtml(locChipTxt);
        chipSwa.title = '附加局部滑窗 W_loc=' + locSwa + ' tok - 点击定位设置';
      } else {
        chipSwa.classList.add('hidden');
      }
    }
    if (chipPar) {
      var tp = Math.max(1, Number(r.cfg.tp_size) || 1);
      var cp = Math.max(1, Number(r.cfg.cp_size) || 1);
      var suMode = normalizeScaleUpMode(r.cfg.scale_up_mode);
      var ip = r.inference_parallel || null;
      var effSu = ip ? Boolean(ip.effective_has_scale_up) : (suMode === 'force_on' ? true : (suMode === 'force_off' ? false : Boolean(r.hw && r.hw.has_nvlink)));
      if (tp <= 1 && cp <= 1 && suMode === 'auto') {
        chipPar.classList.add('hidden');
      } else {
        chipPar.classList.remove('hidden');
        var parTag;
        if (tp > 1 && cp > 1) parTag = 'TP' + tp + 'xCP' + cp;
        else if (tp > 1) parTag = 'TP=' + tp;
        else if (cp > 1) parTag = 'CP=' + cp;
        else parTag = '1x';
        var linkTag = effSu ? 'Scale-Up' : 'PCIe-Only';
        chipPar.textContent = parTag + ' | ' + linkTag;
        chipPar.title = '当前并行配置: TP=' + tp + ', CP=' + cp + ', ' + cpSchemeLabel(r.cfg.cp_scheme) + ', ' + scaleUpModeLabel(suMode);
      }
    }

    updateBkHint(r);
    renderSsdResidencyCard(r);
  }

  function getActiveSsdView(r, ssdObj) {
    var ssd = ssdObj || getSsdTelemetry(r);
    var mem = (r && r.memory_storage) ? r.memory_storage : {};
    var cfg = (r && r.cfg) ? r.cfg : {};
    var tp = Math.max(1, Number(cfg.tp_size) || 1);
    var cp = Math.max(1, Number(cfg.cp_size) || 1);
    var isPar = (tp * cp > 1);
    var parAct = (isPar && r && r.inference_parallel && r.inference_parallel.active)
      ? r.inference_parallel.active
      : null;
    var activeKvGib = getActivePerGpuKvGib(r);
    var activeBd = (parAct && parAct.resident_breakdown_per_gpu_gib)
      ? parAct.resident_breakdown_per_gpu_gib
      : (mem.resident_breakdown_per_gpu_gib || null);
    var kvDupMain = (parAct && typeof parAct.kv_dup_main === 'number' && isFinite(parAct.kv_dup_main))
      ? parAct.kv_dup_main
      : 1.0;
    var peakRatioMain = (parAct && typeof parAct.kv_peak_ratio_main === 'number' && isFinite(parAct.kv_peak_ratio_main))
      ? (parAct.kv_peak_ratio_main / cp)
      : (isPar ? (kvDupMain / (tp * cp)) : 1.0);
    var perGpuSsdFactor = isPar ? peakRatioMain : 1.0;
    var l01Gib = (isPar && activeBd && typeof activeBd.l0_l1_main === 'number') ? activeBd.l0_l1_main : ssd.l01Gib;
    var idxGib = (isPar && activeBd && typeof activeBd.indexer === 'number') ? activeBd.indexer : ssd.idxGib;
    var lruGib = (isPar && activeBd && typeof activeBd.hot_lru_pool === 'number') ? activeBd.hot_lru_pool : ssd.lruGib;
    var swaGib = (isPar && activeBd && typeof activeBd.swa_local === 'number') ? activeBd.swa_local : ssd.swaGib;
    var ssdBinGib = (isPar && parAct && typeof parAct.ssd_bin_gib_per_gpu === 'number' && isFinite(parAct.ssd_bin_gib_per_gpu))
      ? parAct.ssd_bin_gib_per_gpu
      : (ssd.ssdBinGib * perGpuSsdFactor);
    var ssdColdGib = (isPar && parAct && typeof parAct.ssd_cold_gib_per_gpu === 'number' && isFinite(parAct.ssd_cold_gib_per_gpu))
      ? parAct.ssd_cold_gib_per_gpu
      : Math.max(0, ssdBinGib - lruGib);
    var fullLogGib = isPar ? (activeKvGib + ssdColdGib) : ssd.fullLogGib;
    var parLa = (parAct && parAct.lookahead)
      ? parAct.lookahead
      : ((r && r.indexer && r.indexer.lookahead_active && r.indexer.lookahead_source === 'parallel_active')
        ? r.indexer.lookahead_active
        : null);
    var nvmeLatUs = ssd.offloadOn
      ? ((isPar && parLa && typeof parLa.t_nvme_us === 'number' && isFinite(parLa.t_nvme_us))
        ? parLa.t_nvme_us
        : ((typeof mem.active_nvme_lat_us === 'number' && isFinite(mem.active_nvme_lat_us))
          ? mem.active_nvme_lat_us
          : ssd.nvmeLatUs))
      : 0.0;
    var pcieLayerUs = ssd.offloadOn
      ? ((isPar && parLa && typeof parLa.t_pcie_layer_us === 'number' && isFinite(parLa.t_pcie_layer_us))
        ? parLa.t_pcie_layer_us
        : ((typeof mem.active_pcie_layer_us === 'number' && isFinite(mem.active_pcie_layer_us))
          ? mem.active_pcie_layer_us
          : (ssd.pcieLayerUs * perGpuSsdFactor)))
      : 0.0;
    var tFetchUs = ssd.offloadOn
      ? ((isPar && parLa && typeof parLa.t_fetch_layer_us === 'number' && isFinite(parLa.t_fetch_layer_us))
        ? parLa.t_fetch_layer_us
        : ((typeof mem.active_t_fetch_layer_us === 'number' && isFinite(mem.active_t_fetch_layer_us))
          ? mem.active_t_fetch_layer_us
          : (nvmeLatUs + pcieLayerUs)))
      : 0.0;
    var pcieActualMb = ssd.offloadOn
      ? ((isPar && parAct && typeof parAct.pcie_step_mb_per_gpu === 'number' && isFinite(parAct.pcie_step_mb_per_gpu))
        ? parAct.pcie_step_mb_per_gpu
        : ((typeof mem.active_pcie_step_mb_per_gpu === 'number' && isFinite(mem.active_pcie_step_mb_per_gpu))
          ? mem.active_pcie_step_mb_per_gpu
          : (ssd.pcieActualMb * perGpuSsdFactor)))
      : 0.0;
    var pcieActualMs = ssd.offloadOn
      ? ((isPar && parAct && typeof parAct.pcie_step_ms_per_gpu === 'number' && isFinite(parAct.pcie_step_ms_per_gpu))
        ? parAct.pcie_step_ms_per_gpu
        : ((typeof mem.active_pcie_step_ms_per_gpu === 'number' && isFinite(mem.active_pcie_step_ms_per_gpu))
          ? mem.active_pcie_step_ms_per_gpu
          : (ssd.pcieActualMs * perGpuSsdFactor)))
      : 0.0;
    var peakRankNote = fmtPeakRankNote(parAct);
    return {
      isPar: isPar,
      tp: tp,
      cp: cp,
      parAct: parAct,
      activeKvGib: activeKvGib,
      l01Gib: l01Gib,
      idxGib: idxGib,
      lruGib: lruGib,
      swaGib: swaGib,
      ssdBinGib: ssdBinGib,
      ssdColdGib: ssdColdGib,
      fullLogGib: fullLogGib,
      nvmeLatUs: nvmeLatUs,
      pcieLayerUs: pcieLayerUs,
      tFetchUs: tFetchUs,
      pcieActualMb: pcieActualMb,
      pcieActualMs: pcieActualMs,
      peakRankNote: peakRankNote
    };
  }

  function renderSsdResidencyCard(r) {
    var card = $('ssd-residency-card');
    if (!card || !r) return;
    var mem = r.memory_storage || {};
    var ssd = getSsdTelemetry(r);
    var actSsd = getActiveSsdView(r, ssd);
    var tpCard = actSsd.tp;
    var cpCard = actSsd.cp;
    var isParCard = actSsd.isPar;
    var parAct = actSsd.parAct;
    var activeKvGib = actSsd.activeKvGib;
    var usableBsCard = getUsableBsMax(r, parAct);
    var policyCapCard = (typeof mem.vram_policy_cap_gib === 'number' && isFinite(mem.vram_policy_cap_gib))
      ? mem.vram_policy_cap_gib
      : (r.hw.vram_gb * 0.85);
    var effCapCard = Math.min(mem.vram_kv_budget_gib, policyCapCard);
    var overPolicyCard = activeKvGib > policyCapCard;
    var overBudgetCard = activeKvGib > mem.vram_kv_budget_gib;
    var parLayoutTag = isParCard ? ('TP' + tpCard + 'xCP' + cpCard + ' 每卡') : '单卡';

    if (!ssd.offloadOn) {
      var anyOverCard = overPolicyCard || overBudgetCard;
      card.classList.toggle('is-offload-off', !anyOverCard);
      card.classList.toggle('is-offload-warn', anyOverCard);
      var noOffTitle = overPolicyCard
        ? '未启用 SSD 卸载 (HBM 容量超限)'
        : (overBudgetCard ? '未启用 SSD 卸载 (超 KV 预算)' : '未启用 SSD 卸载 (全 HBM 可容纳)');
      var noOffBadgeCls = overPolicyCard ? 'status-fail' : (overBudgetCard ? 'status-warn' : 'status-pass');
      var noOffBadgeTxt = overPolicyCard ? '超 85% 策略线' : (overBudgetCard ? '超 KV 预算' : 'HBM 可容纳');
      var cfSub = '若开启卸载: 单卡基线 HBM 可压至 ' + fmtNum(ssd.resSingle * ssd.B, 2) + ' GiB' +
        (ssd.pcieIfOffMb > 0 ? (', 预计 PCIe ' + fmtNum(ssd.pcieIfOffMb, 2) + ' MB / ' + fmtLatencyMs(ssd.pcieIfOffMs)) : '');
      card.innerHTML =
        '<div class="ssd-res-head">' +
          '<span class="ssd-res-title">' + escapeHtml(noOffTitle) + '</span>' +
          '<span class="badge ' + noOffBadgeCls + '">' + escapeHtml(noOffBadgeTxt) + '</span>' +
        '</div>' +
        '<div class="ssd-res-summary">' + mathHtml(parLayoutTag + ' KV ' + fmtNum(activeKvGib, 2) + ' GiB / 生效上限 ' + fmtNum(effCapCard, 1) + ' GiB (预算 ' + fmtNum(mem.vram_kv_budget_gib, 0) + 'G | 85% 线 ' + fmtNum(policyCapCard, 1) + 'G | 可用 B_max=' + usableBsCard + ')') + '</div>' +
        '<div class="ssd-res-bar" title="未启用 SSD 卸载 (实际 PCIe 0 MB)">' +
          '<div class="ssd-seg seg-l0" style="width:100%"></div>' +
        '</div>' +
        '<div class="ssd-res-foot">' +
          mathHtml('实际 PCIe 传输 0 MB (未启用卸载) | ' + cfSub) +
        '</div>';
      return;
    }

    var isWarnCard = (mem.ssd_raf > 1.25) || overBudgetCard || overPolicyCard;
    card.classList.remove('is-offload-off');
    card.classList.toggle('is-offload-warn', isWarnCard);

    // Sync HBM residency, logical KV, SSD backing & PCIe Fetch to active TPxCP per-GPU layout
    var dispL01Gib = actSsd.l01Gib;
    var dispIdxGib = actSsd.idxGib;
    var dispLruGib = actSsd.lruGib;
    var dispSwaGib = actSsd.swaGib;
    var dispSsdBinGib = actSsd.ssdBinGib;
    var dispSsdColdGib = actSsd.ssdColdGib;
    var dispFullLogGib = actSsd.fullLogGib;

    var lResEnd = Math.max(0, ssd.lRes - 1);
    var l0Label = ssd.lRes > 1 ? ('L0..L' + lResEnd + ' 主KV') : ('L0 (' + ssd.lRes + 'L)');
    var denom = Math.max(1e-9, dispFullLogGib);
    var l0TotalGib = dispL01Gib + dispSwaGib;
    var pL0 = (l0TotalGib / denom) * 100.0;
    var pIdx = (dispIdxGib / denom) * 100.0;
    var pLru = (dispLruGib / denom) * 100.0;
    var pSsd = Math.max(0, 100.0 - pL0 - pIdx - pLru);

    var barSegs = [];
    if (l0TotalGib > 1e-6) {
      barSegs.push('<div class="ssd-seg seg-l0" style="width:' + pL0.toFixed(2) + '%" title="' + escapeHtml(l0Label) + ': ' + fmtNum(l0TotalGib, 2) + ' GiB"></div>');
    }
    if (dispIdxGib > 1e-6) {
      barSegs.push('<div class="ssd-seg seg-idx" style="width:' + pIdx.toFixed(2) + '%" title="索引器 Idx: ' + fmtNum(dispIdxGib, 2) + ' GiB"></div>');
    }
    if (dispLruGib > 1e-6) {
      barSegs.push('<div class="ssd-seg seg-lru" style="width:' + pLru.toFixed(2) + '%" title="Hot LRU 池: ' + fmtNum(dispLruGib, 2) + ' GiB"></div>');
    }
    if (pSsd > 0.1) {
      barSegs.push('<div class="ssd-seg seg-ssd" style="width:' + pSsd.toFixed(2) + '%" title="纯冷数据: ' + fmtNum(dispSsdColdGib, 2) + ' GiB (SSD 备份总计 ' + fmtNum(dispSsdBinGib, 2) + ' GiB, 含 Hot LRU 镜像)"></div>');
    }

    var legendItems = [
      '<div class="ssd-res-item">' +
        '<span class="ssd-res-item-left"><span class="ssd-res-dot seg-l0"></span><span>' + escapeHtml(l0Label) + (dispSwaGib > 0.001 ? '+SWA' : '') + '</span></span>' +
        '<span class="ssd-res-val">' + fmtNum(l0TotalGib, 2) + 'G</span>' +
      '</div>',
      '<div class="ssd-res-item">' +
        '<span class="ssd-res-item-left"><span class="ssd-res-dot seg-idx"></span><span>索引器 Idx</span></span>' +
        '<span class="ssd-res-val">' + fmtNum(dispIdxGib, 2) + 'G</span>' +
      '</div>',
      '<div class="ssd-res-item">' +
        '<span class="ssd-res-item-left"><span class="ssd-res-dot seg-lru"></span><span>Hot LRU</span></span>' +
        '<span class="ssd-res-val">' + fmtNum(dispLruGib, 2) + 'G</span>' +
      '</div>',
      '<div class="ssd-res-item" title="每卡 SSD 备份 ' + fmtNum(dispSsdBinGib, 2) + ' GiB (含 Hot LRU 镜像), 纯冷数据 ' + fmtNum(dispSsdColdGib, 2) + ' GiB">' +
        '<span class="ssd-res-item-left"><span class="ssd-res-dot seg-ssd"></span><span>SSD 备份/纯冷 (' + ssd.lOff + 'L)</span></span>' +
        '<span class="ssd-res-val">' + fmtNum(dispSsdBinGib, 2) + 'G / ' + fmtNum(dispSsdColdGib, 2) + 'G</span>' +
      '</div>'
    ];

    var footText = 'NVMe+PCIe Fetch: ' + fmtNum(actSsd.tFetchUs, 1) + ' us/L (NVMe ' + fmtNum(actSsd.nvmeLatUs, 0) + ' + DMA ' + fmtNum(actSsd.pcieLayerUs, 1) + ') | ' +
      fmtNum(actSsd.pcieActualMb, 2) + (isParCard ? ' MB/step/卡' : ' MB/step') + ' | RAF ' + fmtNum(mem.ssd_raf, 2) + 'x';
    if (ssd.dwpd !== null) {
      footText += ' | DWPD ' + fmtNum(ssd.dwpd, 2);
    }

    var onBadgeCls = overPolicyCard ? 'status-fail' : (isWarnCard ? 'status-warn' : 'status-pass');
    var onBadgeTxt = overPolicyCard ? 'HBM 超 85% 线' : ('压缩 ' + fmtNum(ssd.cutRatio, 2) + 'x');
    var onSummary = isParCard
      ? (parLayoutTag + ' HBM ' + fmtNum(activeKvGib, 2) + ' GiB | 每卡逻辑 ' + fmtNum(dispFullLogGib, 2) + ' GiB (总逻辑 ' + fmtNum(ssd.fullLogGib, 2) + 'G) | 可用 B_max=' + usableBsCard)
      : ('HBM ' + fmtNum(activeKvGib, 2) + ' GiB (' + fmtNum(ssd.hbmPct, 1) + '%) | 逻辑 ' + fmtNum(dispFullLogGib, 2) + ' GiB | 可用 B_max=' + usableBsCard);

    card.innerHTML =
      '<div class="ssd-res-head">' +
        '<span class="ssd-res-title">MFlashKV 显存驻留 vs SSD 卸载</span>' +
        '<span class="badge ' + onBadgeCls + '">' + escapeHtml(onBadgeTxt) + '</span>' +
      '</div>' +
      '<div class="ssd-res-summary">' + mathHtml(onSummary) + '</div>' +
      '<div class="ssd-res-bar" aria-label="HBM 驻留与 SSD 卸载比例条">' + barSegs.join('') + '</div>' +
      '<div class="ssd-res-legend">' + legendItems.join('') + '</div>' +
      '<div class="ssd-res-foot">' + mathHtml(footText) + '</div>';
  }

  function setKpiCard(cardId, badgeText, badgeStatus, valText, subText) {
    var card = $(cardId);
    if (!card) return;
    var bEl = card.querySelector('[data-kpi-badge]');
    var vEl = card.querySelector('[data-kpi-value]');
    var sEl = card.querySelector('[data-kpi-sub]');
    if (bEl) {
      bEl.innerHTML = mathHtml(badgeText);
      bEl.className = 'badge ' + statusClass(badgeStatus);
    }
    if (vEl) {
      vEl.textContent = plainText(valText);
      vEl.title = plainText(valText);
    }
    if (sEl) {
      sEl.innerHTML = mathHtml(subText);
      sEl.title = plainText(subText);
    }
  }

  function renderTopKpis(r) {
    var dec = r.fwd_decode;
    var pre = r.fwd_prefill;
    var bwd = r.bwd_train;
    var mem = r.memory_storage;
    var meta = r.meta;
    var ssd = getSsdTelemetry(r);
    var swaOn = Boolean(r.cfg.swa_enabled);
    var seqComp = Math.max(1, Number(r.cfg.kv_seq_compress) || 1);

    // 1. Decode AI vs Ridge
    var aiRatio = dec.ai_exact / Math.max(1e-6, meta.ridge_fwd);
    var decStatus = dec.bottleneck === 'SFU'
      ? 'warn'
      : (dec.bottleneck === 'SMEM_SPILL'
        ? 'fail'
        : (aiRatio >= 1.0 ? 'pass' : (aiRatio >= 0.4 ? 'warn' : 'fail')));
    var decBadge = bottleneckShort(dec.bottleneck);
    setKpiCard(
      'kpi-decode-ai',
      decBadge,
      decStatus,
      fmtNum(dec.ai_exact, 1) + ' / ' + fmtNum(meta.ridge_fwd, 0),
      '利用 ' + fmtNum(dec.peak_util_pct, 1) + '% | 关键路径 ' + fmtLatencyMs(dec.t_lookahead_crit_ms)
    );

    // 2. Prefill Speedup (SWA / HCA / Sparse aware, aligned with C6 per-request PFLOPs & decoupled idx share)
    var preReqPfKpi = (typeof pre.pflops_req_total === 'number' && isFinite(pre.pflops_req_total))
      ? pre.pflops_req_total
      : (pre.pflops_total / Math.max(1, r.cfg.B || 1));
    var preStatus = 'pass';
    var preBadge = '稀疏加速';
    if (swaOn && !r.cfg.sparse_enabled) {
      if (r.cfg.swa_layer_ratio >= 0.999) {
        preStatus = 'pass';
        preBadge = '纯 SWA O(NW)';
      } else {
        preStatus = preReqPfKpi >= 100 ? 'fail' : (r.cfg.N >= 131072 ? 'warn' : 'pass');
        preBadge = '混合 SWA ' + Math.round((r.cfg.swa_layer_ratio || 0) * 100) + '%';
      }
    } else if (!r.cfg.sparse_enabled && seqComp > 1) {
      preStatus = preReqPfKpi >= 150 ? 'fail' : (preReqPfKpi >= 20 ? 'warn' : 'pass');
      preBadge = '序列压缩 ' + seqComp + 'x';
    } else if (!r.cfg.sparse_enabled) {
      preStatus = r.cfg.N >= 131072 ? 'fail' : (r.cfg.N >= 32768 ? 'warn' : 'info');
      preBadge = '稠密基线';
    } else if (pre.idx_share_pct >= 85) {
      preStatus = 'fail';
      preBadge = '索引反噬';
    } else if (pre.idx_share_pct >= 65) {
      preStatus = 'warn';
      preBadge = '索引偏高';
    } else if (seqComp > 1) {
      preBadge = '压缩稀疏 ' + seqComp + 'x';
    }
    var preEffMs = (typeof pre.t_total_eff_ms === 'number' && isFinite(pre.t_total_eff_ms))
      ? pre.t_total_eff_ms
      : pre.t_total_ms;
    var prePfLabelKpi = (r.cfg.B > 1)
      ? ('单请求 ' + fmtNum(preReqPfKpi, 2) + ' / 批 ' + fmtNum(pre.pflops_total, 2) + ' PF')
      : (fmtNum(pre.pflops_total, 2) + ' PFLOPs');
    setKpiCard(
      'kpi-prefill-speedup',
      preBadge,
      preStatus,
      fmtPrefillSpeedup(pre.speedup_vs_dense_flops, 1),
      prePfLabelKpi + ' | 索引 ' + fmtNum(pre.idx_share_pct, 1) + '% | ' + fmtLatencyMs(preEffMs) + ' (' + bottleneckShort(pre.bottleneck) + ')'
    );

    // 3. Backward & SMEM
    var bwdStatus = bwd.smem_status === 'PASS' ? 'pass' : (bwd.smem_status === 'WARN' ? 'warn' : 'fail');
    setKpiCard(
      'kpi-bwd-status',
      bwd.smem_status,
      bwdStatus,
      Math.round(bwd.smem.smem_tight_kib) + '-' + Math.round(bwd.smem.smem_cons_kib) + ' KiB',
      bwd.effective_traversal + ' | AI ' + fmtNum(bwd.ai_active_total, 1) + ' | O_buf ' + fmtNum(bwd.o_buf_active_gib, 1) + ' GiB'
    );

    // 4. KV Cache & B_max (MFlashKV HBM vs Logical + CP/TP sharded per-GPU & 85% policy-capped usable B_max)
    var worldSz = Math.max(1, (Number(r.cfg.tp_size) || 1) * (Number(r.cfg.cp_size) || 1));
    var parActiveKpi = (worldSz > 1 && r.inference_parallel && r.inference_parallel.active) ? r.inference_parallel.active : null;
    var isShardedKpi = Boolean(parActiveKpi && typeof parActiveKpi.kv_per_gpu_gib === 'number' && isFinite(parActiveKpi.kv_per_gpu_gib));
    var kvCheckGib = getActivePerGpuKvGib(r);
    var policyCapGib = (typeof mem.vram_policy_cap_gib === 'number' && isFinite(mem.vram_policy_cap_gib))
      ? mem.vram_policy_cap_gib
      : (r.hw.vram_gb * 0.85);
    var kvStatus = kvCheckGib > policyCapGib ? 'fail' : (kvCheckGib > mem.vram_kv_budget_gib ? 'warn' : 'pass');
    var bsMaxDisp = getUsableBsMax(r, parActiveKpi);
    var budgetOverPol = Boolean(mem.budget_exceeds_policy || (mem.vram_kv_budget_gib > policyCapGib + 1e-6));
    var parPrefix = (r.cfg.cp_size > 1)
      ? ('CP=' + r.cfg.cp_size + ' ')
      : (r.cfg.tp_size > 1 ? ('TP=' + r.cfg.tp_size + ' ') : '');
    var bMaxBadge;
    var kvValStr;
    var kvSubStr;
    var actSsdKpi = getActiveSsdView(r, ssd);
    if (ssd.offloadOn) {
      bMaxBadge = bsMaxDisp > 0 ? ('MFlashKV | ' + parPrefix + 'B=' + bsMaxDisp) : ('MFlashKV | ' + parPrefix + '超预算');
      kvValStr = fmtNum(kvCheckGib, 2) + ' GiB (HBM' + (isShardedKpi ? '/卡' : '') + ')';
      kvSubStr = (isShardedKpi ? '每卡 SSD 备份 ' : 'SSD 备份 ') + fmtNum(actSsdKpi.ssdBinGib, 2) + 'G (纯冷 ' + fmtNum(actSsdKpi.ssdColdGib, 2) + 'G) | 85% 策略线 ' + fmtNum(policyCapGib, 1) + ' GiB' +
        (budgetOverPol ? ' (预算已按85%封顶)' : '');
    } else {
      bMaxBadge = bsMaxDisp > 0 ? (parPrefix + 'B_max=' + bsMaxDisp) : (parPrefix + '超预算');
      kvValStr = fmtNum(kvCheckGib, 2) + ' GiB' + (isShardedKpi ? ' /卡' : '');
      kvSubStr = (isShardedKpi
        ? ('单卡原 ' + fmtNum(mem.kv_gib_bin, 1) + 'G | ')
        : ('预算 ' + fmtNum(mem.vram_kv_budget_gib, 0) + ' GiB | ')) +
        '85% 策略线 ' + fmtNum(policyCapGib, 1) + ' GiB' + (budgetOverPol ? ' (封顶)' : '') + ' | ' + Math.round(mem.bytes_per_tok_model) + ' B/tok';
    }
    setKpiCard('kpi-kv-mem', bMaxBadge, kvStatus, kvValStr, kvSubStr);

    // 5. SSD 4 KiB RAF (active MFlashKV vs 0 MB actual transfer when offload is OFF)
    var rafStatus = 'pass';
    var rafBadge = '全 HBM';
    var rafSub = '';
    if (ssd.offloadOn) {
      if (mem.ssd_raf > 1.25) {
        rafStatus = 'fail';
        rafBadge = 'MFlashKV 跨页';
      } else if (mem.ssd_raf > 1.01) {
        rafStatus = 'warn';
        rafBadge = 'MFlashKV 放大';
      } else {
        rafStatus = 'pass';
        rafBadge = 'MFlashKV 1.00x';
      }
      rafSub = Math.round(mem.block_bytes) + ' B/块 (' + mem.ssd_pages_per_block + ' 页) | ' + fmtNum(actSsdKpi.pcieActualMb, 2) + (isShardedKpi ? ' MB/step/卡' : ' MB/step') + ' | Fetch ' + fmtNum(actSsdKpi.tFetchUs, isShardedKpi ? 1 : 0) + ' us/L';
    } else {
      var overPolNoOff = kvCheckGib > policyCapGib;
      var overBudNoOff = kvCheckGib > mem.vram_kv_budget_gib;
      rafStatus = overPolNoOff ? 'fail' : (overBudNoOff ? 'warn' : (mem.ssd_raf <= 1.01 ? 'pass' : 'info'));
      rafBadge = overPolNoOff ? '未卸载 | 超显存' : (overBudNoOff ? '未卸载 (0 MB)' : 'HBM 可容纳 (0 MB)');
      rafSub = Math.round(mem.block_bytes) + ' B/块 (' + mem.ssd_pages_per_block + ' 页) | 实际 PCIe 0 MB' +
        (ssd.pcieIfOffMb > 0 ? (' (若开启卸载: ' + fmtNum(ssd.pcieIfOffMb, 1) + ' MB)') : '');
    }
    setKpiCard('kpi-ssd-raf', rafBadge, rafStatus, fmtNum(mem.ssd_raf, 2) + 'x', rafSub);

    // 6. 7-Wall Constraints Pass
    var topoInvalidKpi = isTopologyInvalidResult(r);
    var passCount = meta.pass_count;
    var cStatus = topoInvalidKpi
      ? 'fail'
      : (meta.fail_count === 0 ? (meta.warn_count === 0 ? 'pass' : 'warn') : 'fail');
    var cBadge = topoInvalidKpi
      ? '拓扑无效 (仅预览)'
      : (meta.fail_count === 0 ? (meta.warn_count === 0 ? '全通过' : '需关注') : (meta.fail_count + ' 项告警'));
    var cSub = topoInvalidKpi
      ? ('层表校验失败 (不可部署, 仅诊断预览) | 失败 ' + meta.fail_count)
      : ('通过 ' + meta.pass_count + ' | 警告 ' + meta.warn_count + ' | 失败 ' + meta.fail_count);
    setKpiCard(
      'kpi-constraints-pass',
      cBadge,
      cStatus,
      passCount + ' / 7',
      cSub
    );
  }

  // =========================================================================
  // Tab 1: Overview, Silicon Capability Strip, 7-Wall Showcase & Modal
  // =========================================================================
  function renderTabOverview(r) {
    var bannerText = $('overview-summary-text');
    var bannerTags = $('overview-tags');
    var banner = $('overview-banner');
    var activePreset = findPresetById(state.activePresetId);
    var ssd = getSsdTelemetry(r);
    var swaOn = Boolean(r.cfg.swa_enabled);
    var seqComp = Math.max(1, Number(r.cfg.kv_seq_compress) || 1);

    var topoNoticeEl = $('topology-override-notice');
    var hasActiveTopoObj = Boolean(r.cfg && r.cfg.layer_topology && Array.isArray(r.cfg.layer_topology.groups) && r.cfg.layer_topology.groups.length > 0);
    var rawTopoForFallback = hasActiveTopoObj
      ? r.cfg.layer_topology
      : (state.extraCfg && state.extraCfg.layer_topology ? state.extraCfg.layer_topology : null);
    var topoVal = (r.meta && r.meta.topology_validation && r.meta.topology_validation.status !== 'none')
      ? r.meta.topology_validation
      : (rawTopoForFallback ? validateLayerTopologyFallback(r.cfg, rawTopoForFallback) : null);
    var topoHasErrors = Boolean(
      (r.meta && r.meta.config_valid === false) ||
      (topoVal && (!topoVal.valid || (Array.isArray(topoVal.errors) && topoVal.errors.length > 0)))
    );

    if (banner) {
      var borderColor = (topoHasErrors || r.meta.fail_count > 0)
        ? 'var(--color-fail)'
        : (r.meta.warn_count > 0 ? 'var(--color-warn)' : 'var(--color-pass)');
      banner.style.borderLeftColor = borderColor;
      var kickerEl = banner.querySelector('.banner-kicker');
      if (kickerEl) {
        if (topoHasErrors) {
          kickerEl.textContent = '7-Wall Scorecard | 层表校验失败 (仅诊断预览, 不可部署)';
        } else if (activePreset && activePreset.id !== 'custom') {
          kickerEl.textContent = '7-Wall Scorecard | ' + activePreset.name + (activePreset.badge ? (' [' + activePreset.badge + ']') : '');
        } else {
          kickerEl.textContent = '7-Wall Hardware Scorecard | 自定义配置 (' + r.cfg.mode + ')';
        }
      }
    }

    if (bannerText) {
      var parts = [];
      if (topoHasErrors) {
        parts.push('[不可部署: layer_topology 校验失败, 以下指标仅为诊断预览]');
      }
      parts.push(r.hw.name + ' (' + r.hw.quadrant_label + ')');
      parts.push('Fwd Decode 主导瓶颈: ' + bottleneckLabelCn(r.fwd_decode.bottleneck));
      parts.push('训练反向 Bwd: ' + bottleneckLabelCn(r.bwd_train.bwd_bottleneck));
      if (r.meta.fwd_prec_fallback && r.meta.fwd_prec_fallback_reason) {
        parts.push('[精度回退警告] ' + r.meta.fwd_prec_fallback_reason);
      } else if (r.meta.needs_sw_dequant_fp4) {
        parts.push('[提示] 芯片无原生 FP4 Tensor Core, KV FP4s 需软件反量化');
      }
      if (r.meta.out_prec_fallback && r.meta.requested_out_prec && r.meta.effective_out_prec) {
        parts.push('[输出精度回退] 请求 out_prec=' + r.meta.requested_out_prec + ' -> 实际 ' + r.meta.effective_out_prec);
      }
      bannerText.textContent = parts.join(' | ');
    }

    var topoHasWarnings = Boolean(topoVal && Array.isArray(topoVal.warnings) && topoVal.warnings.length > 0);
    var topoDegraded = Boolean(
      (r.meta && r.meta.topology_degraded) ||
      (r.cfg && r.cfg.mode === 'CSA2' && !hasActiveTopoObj)
    );
    var topoPartialSubset = Boolean(topoVal && topoVal.valid && topoVal.is_partial_stage_eval);
    var topoNoticeKind = null;
    var topoNoticeText = '';
    if (topoHasErrors) {
      topoNoticeKind = 'fail';
      topoNoticeText = '[分层拓扑校验失败] ' + formatTopoValidationSummary(topoVal, 4) +
        ' (当前生效层数: Prefill ' + r.meta.L_pre + 'L / Decode ' + r.meta.L_global_dec + 'L / 声明 L=' + r.cfg.L + ')';
    } else if (topoDegraded || (state.topologyExitedReason && !hasActiveTopoObj)) {
      topoNoticeKind = 'warn';
      var effLayerSummary = '生效层数 Prefill ' + r.meta.L_pre + 'L / Decode ' + r.meta.L_global_dec + 'L / 唯一 KV ' + fmtNum(r.meta.L_global_kv, 2) + 'L (配置 L=' + r.cfg.L + ')';
      if (state.topologyExitedReason) {
        topoNoticeText = state.topologyExitedReason + ' | ' + effLayerSummary;
      } else {
        topoNoticeText = '当前 CSA2 未启用显式分层拓扑 (单比例近似模式): ' + effLayerSummary + ' (点击 CSA2 Flash 预设可恢复 40L 显式分层拓扑)';
      }
    } else if (topoHasWarnings) {
      topoNoticeKind = 'warn';
      topoNoticeText = '[分层拓扑校验提示] ' + formatTopoValidationSummary(topoVal, 4);
    } else if (topoPartialSubset) {
      topoNoticeKind = 'info';
      topoNoticeText = '当前按 layer_topology 子阶段评估 (Prefill ' + r.meta.L_pre + 'L / Decode ' + r.meta.L_global_dec + 'L, 总层数 L=' + r.cfg.L + ', 拓扑校验通过)';
    }

    if (topoNoticeEl) {
      topoNoticeEl.classList.remove('status-fail', 'status-warn', 'status-info');
      if (topoNoticeKind && topoNoticeText) {
        topoNoticeEl.hidden = false;
        topoNoticeEl.classList.remove('hidden');
        topoNoticeEl.classList.add('status-' + topoNoticeKind);
        topoNoticeEl.innerHTML = mathHtml(topoNoticeText);
      } else {
        topoNoticeEl.hidden = true;
        topoNoticeEl.classList.add('hidden');
        topoNoticeEl.classList.add('status-warn');
        topoNoticeEl.textContent = '';
      }
    }

    if (bannerTags) {
      var tagsHtml = [];
      if (activePreset && activePreset.badge) {
        tagsHtml.push('<span class="badge status-info" title="' + escapeHtml(activePreset.name) + '">' + escapeHtml(activePreset.short_name + ' | ' + activePreset.badge) + '</span>');
      }
      tagsHtml.push('<span class="badge status-info">' + escapeHtml(r.hw.quadrant) + '</span>');
      if (r.hw.fa_gen) {
        tagsHtml.push('<span class="badge status-info">' + escapeHtml(r.hw.fa_gen) + '</span>');
      }
      tagsHtml.push(
        '<span class="badge ' + (r.meta.fwd_prec_fallback ? 'status-warn' : 'status-neutral') + '">' +
        'Fwd ' + escapeHtml(r.meta.effective_fwd_prec) + ' / KV ' + escapeHtml(r.meta.effective_kv_prec) +
        '</span>'
      );
      tagsHtml.push('<span class="badge status-neutral">' + escapeHtml(r.bwd_train.effective_traversal) + '</span>');

      if (r.cfg.sparse_enabled) {
        var spPrefix = seqComp > 1 ? ('压缩 ' + seqComp + 'x + 稀疏 ') : '稀疏 ';
        tagsHtml.push('<span class="badge status-pass">' + escapeHtml(spPrefix + fmtNum(r.meta.sparsity_ratio * 100, 2) + '%') + '</span>');
      } else if (swaOn) {
        if (r.cfg.swa_layer_ratio >= 0.999) {
          tagsHtml.push('<span class="badge status-pass">' + mathHtml('纯 SWA W=' + fmtWindowShort(r.cfg.swa_window) + ' (O(W))') + '</span>');
        } else {
          tagsHtml.push('<span class="badge status-info">' + mathHtml('混合 SWA ' + Math.round((r.cfg.swa_layer_ratio || 0) * 100) + '% (W=' + fmtWindowShort(r.cfg.swa_window) + ')') + '</span>');
        }
      } else if (seqComp > 1) {
        tagsHtml.push('<span class="badge status-pass">序列压缩 ' + seqComp + 'x (免索引)</span>');
      } else {
        tagsHtml.push('<span class="badge status-warn">稠密 100%</span>');
      }

      if (ssd.offloadOn) {
        tagsHtml.push(
          '<span class="badge status-pass">MFlashKV SSD ON (HBM ' +
          fmtNum(ssd.hbmResGib, 2) + ' / 逻辑 ' + fmtNum(ssd.fullLogGib, 2) + ' GiB)</span>'
        );
      }
      if (topoHasErrors) {
        tagsHtml.push('<span class="badge status-fail" title="' + escapeHtml(plainText(topoNoticeText)) + '">层表校验异常</span>');
      } else if (topoDegraded || (state.topologyExitedReason && !hasActiveTopoObj)) {
        tagsHtml.push('<span class="badge status-warn" title="' + escapeHtml(plainText(topoNoticeText)) + '">单比例近似 (' + r.meta.L_global_dec + 'L Dec)</span>');
      } else if (topoPartialSubset) {
        tagsHtml.push('<span class="badge status-info" title="' + escapeHtml(plainText(topoNoticeText)) + '">子阶段评估 (' + r.meta.L_global_dec + '/' + r.cfg.L + 'L)</span>');
      }
      if (r.cfg.shared_prefix_k) {
        tagsHtml.push('<span class="badge status-info">Shared-K 前缀拼行</span>');
      }
      if (r.cfg.comm_prec && r.cfg.comm_prec !== 'BF16') {
        tagsHtml.push('<span class="badge status-info">Comm ' + escapeHtml(r.cfg.comm_prec) + '</span>');
      }
      if (r.cfg.out_prec && r.cfg.out_prec !== 'BF16') {
        var effOut = (r.meta && r.meta.effective_out_prec) ? r.meta.effective_out_prec : r.cfg.out_prec;
        tagsHtml.push('<span class="badge ' + (r.meta.out_prec_fallback ? 'status-warn' : 'status-info') + '">Out ' + escapeHtml(effOut) + '</span>');
      }
      if (state.hwIsCustomOverride) {
        tagsHtml.push('<span class="badge status-warn">自定义硬件覆盖</span>');
      }
      bannerTags.innerHTML = tagsHtml.join('');
    }

    renderHwCapabilityStrip(r);
    renderConstraintsToolbar(r);
    renderConstraints(r);
  }

  function renderHwCapabilityStrip(r) {
    var strip = $('hw-capability-strip');
    if (!strip || !r || !r.hw) return;

    var hw = r.hw;
    var env = r.hw_envelope || {};
    var sfu = env.sfu || {};
    var oc = env.onchip || {};
    var fa = env.fa_kernel || {};

    var archGen = hw.arch_gen || fa.arch_gen || hw.quadrant || '--';
    var faGen = hw.fa_gen || fa.fa_gen || 'FA2';
    var mmaInst = fa.mma_inst || (hw.mma_m >= 128 ? 'WGMMA / M=128' : 'mma.sync / M=64');
    var asyncCopy = fa.async_copy || (hw.has_tma ? 'TMA Async' : 'cp.async');

    var sramVal = hw.sram_label || ('SMEM ' + hw.smem_kib + 'K + RF ' + hw.rf_kib + 'K');
    var sramSub;
    var sramAccent = '';
    if (hw.has_2cta_mma && hw.cta2_smem_kib > 0) {
      var cta2Tmem = hw.cta2_tmem_kib || oc.cta2_tmem_kib || (hw.tmem_kib * 2);
      sramSub = '2-CTA: ' + hw.cta2_smem_kib + 'K SMEM + ' + cta2Tmem + 'K TMEM';
      sramAccent = 'accent-pass';
    } else if (hw.tmem_kib > 0) {
      sramSub = 'TMEM ' + hw.tmem_kib + 'K | RF ' + hw.rf_kib + 'K';
      sramAccent = 'accent-cyan';
    } else {
      sramSub = 'SMEM/LDS ' + hw.smem_kib + 'K | RF ' + hw.rf_kib + 'K';
      sramAccent = hw.smem_kib <= 100 ? 'accent-warn' : '';
    }

    var sfuRaw = (typeof sfu.raw_texps === 'number' && isFinite(sfu.raw_texps))
      ? sfu.raw_texps
      : (typeof hw.sfu_texps === 'number' && isFinite(hw.sfu_texps) ? hw.sfu_texps : null);
    var starBf16 = Math.round(typeof sfu.dk_dv_star_bf16 === 'number' ? sfu.dk_dv_star_bf16 : (hw.r_hw_bf16 / 2));
    var starFp8 = hw.native_fp8
      ? Math.round(typeof sfu.dk_dv_star_fp8 === 'number' ? sfu.dk_dv_star_fp8 : (hw.r_hw_fp8 / 2))
      : null;
    var starFp4 = hw.native_fp4
      ? Math.round(typeof sfu.dk_dv_star_fp4 === 'number' ? sfu.dk_dv_star_fp4 : (hw.r_hw_fp4 / 2))
      : null;
    var sfuStarStr = '(d_k+d_v)* ' + starBf16 + ' / ' + (starFp8 !== null ? starFp8 : '-') + ' / ' + (starFp4 !== null ? starFp4 : '-');
    var sfuAccent = (r.fwd_decode && r.fwd_decode.sfu_util_cap < 0.85) ? 'accent-warn' : 'accent-pass';

    var mmaVal = 'M=' + hw.mma_m + ' | ' + String(mmaInst).split(' ')[0];
    var mmaSub = 'Decode MMA ' + fmtNum(r.fwd_decode.mma_util * 100, 1) + '%' +
      (fa.ab_swap_recommended ? ' | 建议 AB Swap' : (' | I*=' + fmtNum(r.meta.ridge_fwd, 0)));
    var mmaAccent = r.fwd_decode.mma_util >= 0.99 ? 'accent-pass' : (r.fwd_decode.mma_util >= 0.5 ? 'accent-warn' : 'accent-fail');

    var hasSu = Boolean(hw.has_nvlink);
    var suProto = hw.scale_up_proto || (hasSu ? 'Scale-Up' : 'PCIe-Only');
    var suVal = hasSu
      ? (suProto + ' ' + fmtNum(hw.nvlink_gbs, 0) + ' GB/s')
      : '无 Scale-Up (PCIe-Only)';
    var suSub = hasSu
      ? ('双向互联 | P2P ~' + fmtNum(hw.scale_up_lat_us || 2.5, 1) + ' us')
      : ('仅 PCIe P2P | 延迟 ~' + fmtNum(hw.pcie_lat_us || 14, 0) + ' us');
    var suAccent = hasSu ? 'accent-cyan' : 'accent-warn';

    var pcieGen = hw.pcie_gbs >= 80 ? 'PCIe6' : (hw.pcie_gbs >= 40 ? 'PCIe5' : 'PCIe4');
    var pcieLat = hw.pcie_lat_us || (hw.pcie_gbs >= 80 ? 10 : (hw.pcie_gbs >= 40 ? 14 : 18));
    var pcieVal = pcieGen + ' ' + fmtNum(hw.pcie_gbs, 0) + ' GB/s';
    var pcieSub = '单向有效 ~' + fmtNum(pcieLat, 0) + ' us | VRAM ' + hw.vram_gb + ' GB';

    var tiles = [
      { label: '架构 / FA 代际', val: archGen + ' | ' + faGen, sub: mmaInst + ' / ' + asyncCopy, accent: 'accent-cyan' },
      { label: '片上存储池', val: sramVal, sub: sramSub, accent: sramAccent },
      { label: 'SFU 指数墙', val: (sfuRaw !== null ? fmtNum(sfuRaw, 1) + ' TExp/s' : ('R_HW=' + r.meta.r_hw_fwd)), sub: sfuStarStr + ' (BF16/FP8/FP4)', accent: sfuAccent },
      { label: 'MMA M 粒度', val: mmaVal, sub: mmaSub, accent: mmaAccent },
      { label: 'Scale-Up 互联', val: suVal, sub: suSub, accent: suAccent },
      { label: 'PCIe 主机通道', val: pcieVal, sub: pcieSub, accent: '' }
    ];

    var html = [];
    for (var i = 0; i < tiles.length; i++) {
      var t = tiles[i];
      html.push(
        '<div class="hw-cap-tile ' + t.accent + '">' +
          '<span class="hw-cap-label">' + mathHtml(t.label) + '</span>' +
          '<span class="hw-cap-val" title="' + escapeHtml(plainText(t.val)) + '">' + mathHtml(t.val) + '</span>' +
          '<span class="hw-cap-sub" title="' + escapeHtml(plainText(t.sub)) + '">' + mathHtml(t.sub) + '</span>' +
        '</div>'
      );
    }
    strip.innerHTML = html.join('');
  }

  function renderConstraintsToolbar(r) {
    var list = r.constraints_check || [];
    var counts = { all: list.length, fail: 0, warn: 0, pass: 0 };
    for (var i = 0; i < list.length; i++) {
      var st = String(list[i].status || '').toLowerCase();
      if (st === 'fail') counts.fail++;
      else if (st === 'warn') counts.warn++;
      else if (st === 'pass') counts.pass++;
    }

    var filterBtns = document.querySelectorAll('#constraints-status-filters .filter-pill[data-c-status]');
    for (var f = 0; f < filterBtns.length; f++) {
      var btn = filterBtns[f];
      var key = btn.getAttribute('data-c-status') || 'all';
      var isAct = key === state.constraintsStatusFilter;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-pressed', isAct ? 'true' : 'false');
      if (key === 'all') btn.textContent = '全部 (' + counts.all + ')';
      else if (key === 'fail') btn.textContent = '失败 FAIL (' + counts.fail + ')';
      else if (key === 'warn') btn.textContent = '告警 WARN (' + counts.warn + ')';
      else if (key === 'pass') btn.textContent = '通过 PASS (' + counts.pass + ')';
    }

    var jumpBox = $('constraints-jump-pills');
    if (jumpBox) {
      var jHtml = [];
      for (var j = 0; j < list.length; j++) {
        var c = list[j];
        var sc = statusClass(c.status);
        jHtml.push(
          '<button type="button" class="c-jump-pill ' + sc + '" data-jump-constraint="' + escapeHtml(c.id) + '" title="C' + c.index + ' ' + escapeHtml(c.name) + ' (' + statusLabelCn(c.status) + ') - 点击定位">' +
            'C' + c.index +
          '</button>'
        );
      }
      jumpBox.innerHTML = jHtml.join('');
    }

    var viewBtns = document.querySelectorAll('#constraints-view-toggle .seg-btn[data-view]');
    for (var v = 0; v < viewBtns.length; v++) {
      var vBtn = viewBtns[v];
      var vMode = vBtn.getAttribute('data-view') || 'expanded';
      var vAct = vMode === state.constraintsViewMode;
      vBtn.classList.toggle('active', vAct);
      vBtn.setAttribute('aria-pressed', vAct ? 'true' : 'false');
    }
  }

  function buildConstraintGaugeHtml(c) {
    var sc = statusClass(c.status);
    var direction = c.direction || ((c.id === 'c2_hbm_bw' || c.id === 'c3_mma_tile' || c.id === 'c4_sfu_exp') ? 'higher_better' : 'lower_safer');
    var dirLabel = c.direction_label || (direction === 'higher_better' ? '越高越优 (>=100% 达标)' : '越低越安全 (<=100% 墙内)');
    var utilPct = (typeof c.util_pct === 'number' && isFinite(c.util_pct))
      ? c.util_pct
      : computeConstraintBarPct(c);
    var barWidthPct = clamp((utilPct / 125.0) * 100.0, 3, 100);
    var utilText = utilPct > 999 ? '>999%' : (fmtNum(utilPct, 1) + '%');
    var headroomText = (typeof c.headroom_pct === 'number' && isFinite(c.headroom_pct))
      ? (' | 裕度 ' + fmtSignedPct(c.headroom_pct, 1))
      : '';
    var ratioWord = (c.id === 'c4_sfu_exp') ? '配比覆盖 ' : '占比 ';
    var marginSummary = (c.margin_str ? (c.margin_str + ' | ') : '') + ratioWord + utilText + headroomText;

    return (
      '<div class="constraint-gauge">' +
        '<div class="gauge-meta">' +
          '<span class="gauge-margin ' + sc + '">' + mathHtml(marginSummary) + '</span>' +
          '<span class="gauge-dir">' + mathHtml(dirLabel) + '</span>' +
        '</div>' +
        '<div class="gauge-track" title="100% 物理墙刻度位于 80% 位置 (量程 0%..125%+)">' +
          '<div class="gauge-bar-clip">' +
            '<div class="gauge-fill ' + sc + '" style="width:' + barWidthPct.toFixed(1) + '%"></div>' +
          '</div>' +
          '<span class="gauge-threshold-tick" style="left:80%" aria-hidden="true"></span>' +
        '</div>' +
        '<div class="gauge-scale-row">' +
          '<span>0%</span>' +
          '<span>100% 物理墙</span>' +
          '<span>125%+</span>' +
        '</div>' +
      '</div>'
    );
  }

  function buildConstraintEquationHtml(c, labelText) {
    if (!c || (!c.formula_latex && !c.formula)) return '';
    var mainMath = c.formula_latex
      ? texHtml(c.formula_latex, true)
      : mathHtml(c.formula);
    var liveHtml = c.formula_live_latex
      ? ('<div class="constraint-eq-live">' + texHtml(c.formula_live_latex, false) + '</div>')
      : '';
    return (
      '<div class="constraint-equation">' +
        '<span class="constraint-eq-label">' + escapeHtml(labelText || 'Governing Equation') + '</span>' +
        '<div class="constraint-eq-math">' + mainMath + '</div>' +
        liveHtml +
      '</div>'
    );
  }

  function buildSfuBreakdownHtml(c) {
    if (!c || !c.sfu_breakdown) return '';
    var bd = c.sfu_breakdown;
    var precList = Array.isArray(bd.precision_matrix) ? bd.precision_matrix : [];
    var precPills = [];
    for (var pi = 0; pi < precList.length; pi++) {
      var pr = precList[pi];
      var pSc = statusClass(pr.status);
      var actCls = pr.is_active ? ' is-active' : '';
      var phaseSub = (Math.abs(pr.eta_pre - pr.eta_dec) > 0.005)
        ? ('Pre ' + fmtNum(pr.eta_pre * 100, 0) + '% / Dec ' + fmtNum(pr.eta_dec * 100, 0) + '%')
        : ('R_HW=' + fmtNum(pr.r_hw, 0) + ' | (d_k+d_v)*=' + fmtNum(pr.dk_dv_star, 0));
      precPills.push(
        '<div class="sfu-prec-pill ' + pSc + actCls + '">' +
          '<div class="sfu-prec-top">' +
            '<span class="sfu-prec-name">' + escapeHtml(pr.label) + (pr.is_active ? ' (当前)' : '') + '</span>' +
            '<span class="sfu-prec-eta ' + pSc + '">' + fmtNum(pr.eta * 100, 1) + '% ' + escapeHtml(String(pr.status || '').toUpperCase()) + '</span>' +
          '</div>' +
          '<div class="sfu-prec-sub">' + mathHtml(phaseSub) + '</div>' +
        '</div>'
      );
    }

    var phaseRows = [];
    var ph = bd.phases || {};
    var orderedPhases = [ph.prefill, ph.decode, ph.bwd];
    if (ph.kl_bwd && (ph.kl_bwd.active || (bd.indexer_sfu && bd.indexer_sfu.has_indexer))) {
      orderedPhases.push(ph.kl_bwd);
    }
    for (var qi = 0; qi < orderedPhases.length; qi++) {
      var pObj = orderedPhases[qi];
      if (!pObj) continue;
      var isWorst = (pObj.id === bd.worst_active_phase);
      var isInactive = (pObj.id === 'kl_bwd' && !pObj.active) || (pObj.id === 'bwd' && !pObj.active);
      var qSc = isInactive ? 'status-neutral' : statusClass(pObj.status);
      var dimStr = (pObj.id === 'kl_bwd')
        ? ('d_k=' + fmtNum(pObj.d_k, 0) + ' (无 PV)')
        : (fmtNum(pObj.d_k, 0) + '/' + fmtNum(pObj.d_v, 0));
      var rhoValStr = !isFinite(pObj.rho_eff)
        ? 'inf (无 exp)'
        : ((pObj.exp_mult && pObj.exp_mult > 1.0001) ? fmtNum(pObj.rho_eff, 1) : fmtNum(pObj.rho_eff, 0));
      var multTag = (pObj.exp_mult && pObj.exp_mult > 1.0001)
        ? (' [/' + fmtNum(pObj.exp_mult, 3) + ']')
        : '';
      var etaCell = isInactive
        ? ('参考 ' + fmtNum(pObj.eta * 100, 1) + '%')
        : (fmtNum(pObj.eta * 100, 1) + '%');
      var bnLabel = isInactive
        ? '未启用'
        : (pObj.is_actual_bottleneck ? 'SFU-Bound!' : (String(pObj.bottleneck || 'COMP') + ' 掩蔽'));
      var bnCls = isInactive ? 'tag-muted' : (pObj.is_actual_bottleneck ? 'tag-sfu-hit' : 'tag-masked');
      phaseRows.push(
        '<tr class="' + (isWorst ? 'sfu-row-worst' : '') + (isInactive ? ' sfu-row-inactive' : '') + '">' +
          '<td><strong>' + escapeHtml(pObj.label) + '</strong>' + (isWorst ? ' <span class="sfu-gov-tag">主导</span>' : '') + '</td>' +
          '<td class="mono">' + mathHtml(dimStr) + '</td>' +
          '<td class="mono">' + escapeHtml(rhoValStr + multTag) + ' / ' + fmtNum(pObj.r_hw, 0) + '</td>' +
          '<td class="mono"><span class="sfu-eta-chip ' + qSc + '">' + escapeHtml(etaCell) + '</span></td>' +
          '<td><span class="sfu-bn-tag ' + bnCls + '">' + escapeHtml(bnLabel) + '</span></td>' +
        '</tr>'
      );
    }

    var idxInfo = bd.indexer_sfu || null;
    var idxLine = idxInfo
      ? ('<div class="sfu-idx-note">' +
           '<span class="sfu-idx-label">索引器 SFU:</span> ' +
           '<span>' + mathHtml(idxInfo.mode_label) + (idxInfo.has_indexer ? (' | 反事实含 Softmax 仅 ' + fmtNum(idxInfo.counterfactual_eta_active * 100, 1) + '% (rho_idx=' + fmtNum(idxInfo.counterfactual_rho, 0) + ')') : '') + '</span>' +
         '</div>')
      : '';

    return (
      '<div class="sfu-breakdown-box">' +
        '<div class="sfu-bd-head">' +
          '<span class="sfu-bd-title">多精度 SFU 预警 (同芯片全原生精度对照)</span>' +
          (bd.legacy_bf16_trap ? '<span class="sfu-trap-badge">BF16 窄头陷阱</span>' : '') +
        '</div>' +
        '<div class="sfu-prec-strip">' + precPills.join('') + '</div>' +
        '<div class="sfu-phase-wrap">' +
          '<table class="sfu-phase-table">' +
            '<thead><tr><th>阶段</th><th>头维</th><th>有效 rho / R_HW</th><th>SFU 上限</th><th>实际瓶颈</th></tr></thead>' +
            '<tbody>' + phaseRows.join('') + '</tbody>' +
          '</table>' +
        '</div>' +
        idxLine +
      '</div>'
    );
  }

  function renderConstraints(r) {
    var grid = $('constraints-grid');
    if (!grid) return;

    var viewMode = state.constraintsViewMode || 'expanded';
    grid.classList.remove('view-expanded', 'view-wide', 'view-compact');
    grid.classList.add('view-' + viewMode);

    var list = r.constraints_check || [];
    var filter = state.constraintsStatusFilter || 'all';
    var filtered = [];
    for (var i = 0; i < list.length; i++) {
      if (filter === 'all' || String(list[i].status || '').toLowerCase() === filter) {
        filtered.push(list[i]);
      }
    }

    if (filtered.length === 0) {
      grid.innerHTML =
        '<div class="empty-state constraints-empty">' +
          '<p class="empty-state-title">当前筛选条件下无匹配约束 (' + escapeHtml(filter.toUpperCase()) + ')</p>' +
          '<p class="empty-state-desc">当前架构与硬件配置下没有处于该状态的物理墙约束, 请点击上方 "全部" 按钮恢复完整七重约束视图.</p>' +
        '</div>';
      return;
    }

    var cardsHtml = [];
    for (var k = 0; k < filtered.length; k++) {
      var c = filtered[k];
      var sc = statusClass(c.status);
      var kicker = c.kicker || ('WALL 0' + c.index + ' | ' + String(c.short_name || '').toUpperCase());
      var isSpanFull = (viewMode === 'expanded' && filter === 'all' && k === filtered.length - 1 && filtered.length % 2 === 1);
      var formula = c.formula || '';
      var cause = c.bottleneck_cause || '';
      var hwCtx = Array.isArray(c.hw_context) ? c.hw_context : [];
      var mitArr = Array.isArray(c.hw_mitigation)
        ? c.hw_mitigation
        : (c.hw_mitigation ? [String(c.hw_mitigation)] : []);
      var refDoc = c.ref_doc || '';
      var tabLink = CONSTRAINT_TAB_LINKS[c.id] || null;

      var chipsHtml = '';
      if (hwCtx.length > 0) {
        var chipItems = [];
        for (var ci = 0; ci < hwCtx.length; ci++) {
          chipItems.push('<span class="hw-ctx-chip">' + mathHtml(hwCtx[ci]) + '</span>');
        }
        chipsHtml = '<div class="hw-context-chips">' + chipItems.join('') + '</div>';
      }

      var mitListHtml = '';
      if (mitArr.length > 0) {
        var liItems = [];
        for (var mi = 0; mi < mitArr.length; mi++) {
          if (mitArr[mi]) {
            liItems.push('<li>' + mathHtml(mitArr[mi]) + '</li>');
          }
        }
        if (liItems.length > 0) {
          mitListHtml = '<ul class="mitigation-list">' + liItems.join('') + '</ul>';
        }
      }

      var footerHtml = '';
      if (refDoc || tabLink) {
        footerHtml =
          '<div class="constraint-footer-row">' +
            '<span class="ref-doc-tag">' + escapeHtml(refDoc ? ('依据: ' + refDoc) : '') + '</span>' +
            (tabLink
              ? ('<button type="button" class="constraint-jump-btn" data-jump-tab="' + escapeHtml(tabLink.tab) + '">' + escapeHtml(tabLink.label) + ' -&gt;</button>')
              : '') +
          '</div>';
      }

      var limitBoxLabel = c.id === 'c1_vram'
        ? '生效显存上限 (Effective Limit)'
        : '硬件物理上限 (Physical Limit)';
      var limitBoxSub = '芯片: ' + escapeHtml(r.hw.short_name || r.hw.name);
      if (c.id === 'c1_vram') {
        var c1BudLine = (typeof c.budget_limit === 'number' && isFinite(c.budget_limit))
          ? c.budget_limit
          : (r.memory_storage ? r.memory_storage.vram_kv_budget_gib : null);
        var c1PolLine = (typeof c.policy_limit === 'number' && isFinite(c.policy_limit))
          ? c.policy_limit
          : (r.memory_storage && typeof r.memory_storage.vram_policy_cap_gib === 'number' ? r.memory_storage.vram_policy_cap_gib : (r.hw.vram_gb * 0.85));
        if (c1BudLine !== null && isFinite(c1PolLine)) {
          limitBoxSub = mathHtml('预算 ' + fmtNum(c1BudLine, 1) + ' GiB | 85% 策略 ' + fmtNum(c1PolLine, 1) + ' GiB (' + (r.hw.short_name || r.hw.name) + ')');
        }
      }

      cardsHtml.push(
        '<article class="constraint-card ' + sc + (isSpanFull ? ' span-full' : '') + '" data-constraint-id="' + escapeHtml(c.id) + '">' +
          '<div class="constraint-top">' +
            '<div class="constraint-top-left">' +
              '<span class="constraint-wall-num ' + sc + '">C' + c.index + '</span>' +
              '<div class="constraint-title-wrap">' +
                '<span class="constraint-id">' + escapeHtml(kicker) + '</span>' +
                '<h3 class="constraint-title">' + mathHtml(c.name) + '</h3>' +
              '</div>' +
            '</div>' +
            '<div class="constraint-top-right">' +
              '<span class="badge ' + sc + '">' + statusLabelCn(c.status) + '</span>' +
              '<button type="button" class="btn-constraint-inspect" data-open-constraint="' + escapeHtml(c.id) + '" title="放大检视公式, 微架构根因与跨芯片对比">放大检视</button>' +
            '</div>' +
          '</div>' +
          '<div class="constraint-card-body">' +
            '<div class="constraint-pane-left">' +
              '<div class="constraint-telemetry">' +
                '<div class="constraint-metrics-2col">' +
                  '<div class="metric-box">' +
                    '<span class="metric-box-label">当前实测 (Actual)</span>' +
                    '<span class="metric-box-val">' + mathHtml(c.actual_str) + '</span>' +
                    '<span class="metric-box-sub">判据: ' + mathHtml(c.margin_str) + '</span>' +
                  '</div>' +
                  '<div class="metric-box">' +
                    '<span class="metric-box-label">' + escapeHtml(limitBoxLabel) + '</span>' +
                    '<span class="metric-box-val">' + mathHtml(c.limit_str) + '</span>' +
                    '<span class="metric-box-sub">' + limitBoxSub + '</span>' +
                  '</div>' +
                '</div>' +
                buildConstraintGaugeHtml(c) +
              '</div>' +
            '</div>' +
            '<div class="constraint-pane-right">' +
              buildConstraintEquationHtml(c, 'Governing Equation') +
              buildSfuBreakdownHtml(c) +
              ((cause || chipsHtml)
                ? ('<div class="constraint-diagnosis">' +
                     (cause ? ('<p class="diag-cause"><span class="diag-cause-label">微架构根因:</span>' + mathHtml(cause) + '</p>') : '') +
                     chipsHtml +
                   '</div>')
                : '') +
              '<div class="constraint-mitigation">' +
                '<p class="mitigation-text">' + mathHtml(c.recommendation) + '</p>' +
                mitListHtml +
                footerHtml +
              '</div>' +
            '</div>' +
          '</div>' +
        '</article>'
      );
    }

    grid.innerHTML = cardsHtml.join('');
  }

  function findConstraintById(result, cid) {
    if (!result || !Array.isArray(result.constraints_check)) return null;
    for (var i = 0; i < result.constraints_check.length; i++) {
      if (result.constraints_check[i].id === cid) return result.constraints_check[i];
    }
    return null;
  }

  function openConstraintModal(cid) {
    if (!state.lastResult) return;
    var c = findConstraintById(state.lastResult, cid);
    if (!c) return;
    state.modalConstraintId = c.id;
    renderConstraintModal();
    var modal = $('constraint-detail-modal');
    if (modal) {
      modal.classList.remove('hidden');
      modal.setAttribute('aria-hidden', 'false');
    }
  }

  function closeConstraintModal() {
    state.modalConstraintId = null;
    var modal = $('constraint-detail-modal');
    if (modal) {
      modal.classList.add('hidden');
      modal.setAttribute('aria-hidden', 'true');
    }
  }

  function stepConstraintModal(delta) {
    if (!state.lastResult || !Array.isArray(state.lastResult.constraints_check)) return;
    var list = state.lastResult.constraints_check;
    if (list.length === 0) return;
    var idx = 0;
    for (var i = 0; i < list.length; i++) {
      if (list[i].id === state.modalConstraintId) {
        idx = i;
        break;
      }
    }
    var nextIdx = (idx + delta + list.length) % list.length;
    state.modalConstraintId = list[nextIdx].id;
    renderConstraintModal();
  }

  function renderConstraintModal() {
    var titleEl = $('modal-constraint-title');
    var bodyEl = $('modal-constraint-body');
    if (!bodyEl || !state.lastResult || !state.modalConstraintId) return;

    var r = state.lastResult;
    var c = findConstraintById(r, state.modalConstraintId);
    if (!c) return;

    var sc = statusClass(c.status);
    if (titleEl) {
      titleEl.innerHTML =
        'C' + c.index + ' ' + mathHtml(c.name) +
        ' <span class="badge ' + sc + '" style="margin-left:8px;vertical-align:middle">' + statusLabelCn(c.status) + '</span>';
    }

    var hwCtx = Array.isArray(c.hw_context) ? c.hw_context : [];
    var chipsHtml = '';
    if (hwCtx.length > 0) {
      var chipItems = [];
      for (var ci = 0; ci < hwCtx.length; ci++) {
        chipItems.push('<span class="hw-ctx-chip">' + mathHtml(hwCtx[ci]) + '</span>');
      }
      chipsHtml = '<div class="hw-context-chips">' + chipItems.join('') + '</div>';
    }

    var mitArr = Array.isArray(c.hw_mitigation)
      ? c.hw_mitigation
      : (c.hw_mitigation ? [String(c.hw_mitigation)] : []);
    var mitListHtml = '';
    if (mitArr.length > 0) {
      var liItems = [];
      for (var mi = 0; mi < mitArr.length; mi++) {
        if (mitArr[mi]) liItems.push('<li>' + mathHtml(mitArr[mi]) + '</li>');
      }
      if (liItems.length > 0) mitListHtml = '<ul class="mitigation-list">' + liItems.join('') + '</ul>';
    }

    // Build 6-GPU quick comparison mini-table from state.lastHwMatrix
    var matrix = state.lastHwMatrix || [];
    var byId = {};
    for (var m = 0; m < matrix.length; m++) {
      if (matrix[m] && matrix[m].hw) byId[matrix[m].hw.id] = matrix[m];
    }
    var compareIds = MODAL_COMPARE_GPUS.slice();
    if (state.selectedHwId && byId[state.selectedHwId] && compareIds.indexOf(state.selectedHwId) < 0) {
      compareIds.unshift(state.selectedHwId);
    }

    var gpuRowsHtml = [];
    for (var g = 0; g < compareIds.length; g++) {
      var row = byId[compareIds[g]];
      if (!row || !row.full_result) continue;
      var gc = findConstraintById(row.full_result, c.id);
      if (!gc) continue;
      var gSc = statusClass(gc.status);
      var isAct = !state.hwIsCustomOverride && row.hw.id === state.selectedHwId;
      var gUtil = (typeof gc.util_pct === 'number' && isFinite(gc.util_pct))
        ? (gc.util_pct > 999 ? '>999%' : (fmtNum(gc.util_pct, 1) + '%'))
        : '--';
      gpuRowsHtml.push(
        '<tr data-modal-hw-id="' + escapeHtml(row.hw.id) + '" class="' + (isAct ? 'row-active' : '') + '" style="cursor:pointer" title="点击切换芯片至 ' + escapeHtml(row.hw.name) + '">' +
          '<td><strong>' + escapeHtml(row.hw.short_name || row.hw.name) + '</strong>' +
            (row.hw.fa_gen ? (' <span class="micro-tag tag-accent">' + escapeHtml(row.hw.fa_gen) + '</span>') : '') +
          '</td>' +
          '<td class="mono">' + mathHtml(gc.actual_str) + '</td>' +
          '<td class="mono">' + mathHtml(gc.limit_str) + '</td>' +
          '<td class="mono">' + mathHtml(gc.margin_str) + ' (' + escapeHtml(gUtil) + ')</td>' +
          '<td><span class="badge ' + gSc + '">' + statusLabelCn(gc.status) + '</span></td>' +
        '</tr>'
      );
    }

    var tabLink = CONSTRAINT_TAB_LINKS[c.id] || null;
    var utilReadout = (typeof c.util_pct === 'number' && isFinite(c.util_pct))
      ? (c.util_pct > 999 ? '>999%' : (fmtNum(c.util_pct, 1) + '%'))
      : '--';

    var modalEqBlock = (c.formula_latex || c.formula)
      ? ('<div class="modal-section">' +
           '<div class="modal-section-title"><span>核心物理支配方程 (Governing Equation)</span></div>' +
           buildConstraintEquationHtml(c, c.kicker || ('WALL 0' + c.index)) +
         '</div>')
      : '';

    var modalLimitLabel = c.id === 'c1_vram'
      ? '生效显存上限 (min(预算, 85% 策略))'
      : '硬件物理上限 (Physical Limit)';
    var modalLimitExtra = '';
    if (c.id === 'c1_vram') {
      var mBudLine = (typeof c.budget_limit === 'number' && isFinite(c.budget_limit))
        ? c.budget_limit
        : (r.memory_storage ? r.memory_storage.vram_kv_budget_gib : null);
      var mPolLine = (typeof c.policy_limit === 'number' && isFinite(c.policy_limit))
        ? c.policy_limit
        : (r.memory_storage && typeof r.memory_storage.vram_policy_cap_gib === 'number' ? r.memory_storage.vram_policy_cap_gib : (r.hw.vram_gb * 0.85));
      if (mBudLine !== null && isFinite(mPolLine)) {
        modalLimitExtra = '<span style="display:block;margin-top:3px;font-size:0.74rem;color:var(--text-muted)">' +
          mathHtml('预算线 ' + fmtNum(mBudLine, 1) + ' GiB | 85% 策略线 ' + fmtNum(mPolLine, 1) + ' GiB') + '</span>';
      }
    }

    bodyEl.innerHTML =
      '<div class="modal-hero-metrics">' +
        '<div class="modal-hero-box">' +
          '<span class="modal-hero-label">当前实测 (Actual)</span>' +
          '<span class="modal-hero-val">' + mathHtml(c.actual_str) + '</span>' +
        '</div>' +
        '<div class="modal-hero-box">' +
          '<span class="modal-hero-label">' + escapeHtml(modalLimitLabel) + '</span>' +
          '<span class="modal-hero-val">' + mathHtml(c.limit_str) + '</span>' +
          modalLimitExtra +
        '</div>' +
        '<div class="modal-hero-box">' +
          '<span class="modal-hero-label">裕度与墙比 (Margin / Util)</span>' +
          '<span class="modal-hero-val">' + mathHtml(c.margin_str) + ' (' + escapeHtml(utilReadout) + ')</span>' +
        '</div>' +
      '</div>' +
      '<div class="constraint-telemetry">' + buildConstraintGaugeHtml(c) + '</div>' +
      modalEqBlock +
      (c.sfu_breakdown
        ? ('<div class="modal-section">' +
             '<div class="modal-section-title"><span>多阶段 x 多精度 SFU 指数墙全景剖析</span><span class="ref-doc-tag">区分理论上限 vs 实际瓶颈</span></div>' +
             buildSfuBreakdownHtml(c) +
           '</div>')
        : '') +
      '<div class="modal-section">' +
        '<div class="modal-section-title"><span>微架构根因与硬件边界上下文</span><span class="ref-doc-tag">' + escapeHtml(r.hw.name) + '</span></div>' +
        '<div class="constraint-diagnosis">' +
          '<p class="diag-cause">' + mathHtml(c.bottleneck_cause || c.recommendation) + '</p>' +
          chipsHtml +
        '</div>' +
      '</div>' +
      (gpuRowsHtml.length > 0
        ? ('<div class="modal-section">' +
             '<div class="modal-section-title"><span>代表性 ' + gpuRowsHtml.length + ' 款芯片同约束横向对照</span><span class="ref-doc-tag">点击任意行切换目标芯片</span></div>' +
             '<div class="table-wrap">' +
               '<table class="data-table data-table-matrix">' +
                 '<thead><tr><th>芯片平台</th><th>当前实测</th><th>物理上限</th><th>裕度 / 墙比</th><th>状态</th></tr></thead>' +
                 '<tbody>' + gpuRowsHtml.join('') + '</tbody>' +
               '</table>' +
             '</div>' +
           '</div>')
        : '') +
      '<div class="modal-section">' +
        '<div class="modal-section-title"><span>工程调优与规避路径</span>' +
          (c.ref_doc ? ('<span class="ref-doc-tag">依据: ' + escapeHtml(c.ref_doc) + '</span>') : '') +
        '</div>' +
        '<div class="constraint-mitigation">' +
          '<p class="mitigation-text">' + mathHtml(c.recommendation) + '</p>' +
          mitListHtml +
          (tabLink
            ? ('<div class="constraint-footer-row">' +
                 '<span class="ref-doc-tag">使用左右箭头键或上方按钮切换 C1..C7</span>' +
                 '<button type="button" class="constraint-jump-btn" data-modal-jump-tab="' + escapeHtml(tabLink.tab) + '">' + escapeHtml(tabLink.label) + ' -&gt;</button>' +
               '</div>')
            : '') +
        '</div>' +
      '</div>';
  }

  function computeConstraintBarPct(c) {
    if (!c || typeof c.ratio !== 'number' || !isFinite(c.ratio)) return 50;
    // C2, C3, C4: higher ratio = better attainment (0..100%)
    if (c.id === 'c2_hbm_bw' || c.id === 'c3_mma_tile' || c.id === 'c4_sfu_exp') {
      return clamp(c.ratio * 100, 4, 100);
    }
    // C7: RAF starts at 1.0 -> show efficiency 1/RAF or utilization
    if (c.id === 'c7_storage_io') {
      return clamp((1.0 / Math.max(1.0, c.ratio)) * 100, 8, 100);
    }
    // C1, C5, C6: usage ratio relative to limit (capped at 100%)
    return clamp(c.ratio * 100, 4, 100);
  }

  // =========================================================================
  // Tab 2: Forward Roofline, Hardware Envelope Frontier & Detailed Metrics
  // =========================================================================
  function renderTabRoofline(r, hwMatrix) {
    var legend = $('roofline-legend');
    if (legend) {
      legend.innerHTML =
        '<span class="badge status-info">目标芯片: ' + escapeHtml(r.hw.short_name) + ' (' + escapeHtml(r.meta.effective_fwd_prec) + ')</span>' +
        '<span class="badge status-pass">峰值 ' + fmtNum(r.meta.peak_fwd_tflops, 0) + ' TF</span>' +
        '<span class="badge status-neutral">带宽 ' + fmtNum(r.hw.bw_gbs, 0) + ' GB/s</span>' +
        '<span class="badge status-warn">' + mathHtml('拐点 I*=' + fmtNum(r.meta.ridge_fwd, 1)) + '</span>';
    }

    syncEnvelopeModePills();
    renderHwEnvelopeTable(r, hwMatrix || []);

    var tbody = document.querySelector('#fwd-metrics-table tbody');
    if (!tbody) return;

    var dec = r.fwd_decode;
    var pre = r.fwd_prefill;
    var idx = r.indexer;
    var meta = r.meta;
    var topo = getTopologyDecodeSummary(r);
    var sharedKInfo = getIdxSharedKInfo(r);

    var lookaheadSavingPct = dec.t_total_serial_ms > 0
      ? ((1.0 - dec.t_lookahead_crit_ms / dec.t_total_serial_ms) * 100.0)
      : 0;
    var asymCapStr = isFinite(pre.asymptotic_prefill_cap)
      ? (fmtNum(pre.asymptotic_prefill_cap, 1) + 'x')
      : '无界 (无 O(N^2) 项)';
    var preEffMs = (typeof pre.t_total_eff_ms === 'number' && isFinite(pre.t_total_eff_ms))
      ? pre.t_total_eff_ms
      : pre.t_total_ms;
    var preCompLowerMs = (typeof pre.t_comp_lower_ms === 'number' && isFinite(pre.t_comp_lower_ms))
      ? pre.t_comp_lower_ms
      : pre.t_total_ms;
    var preMainEffMs = (typeof pre.t_main_eff_ms === 'number' && isFinite(pre.t_main_eff_ms))
      ? pre.t_main_eff_ms
      : pre.t_main_ms;
    var preIdxEffMs = (typeof pre.t_idx_eff_ms === 'number' && isFinite(pre.t_idx_eff_ms))
      ? pre.t_idx_eff_ms
      : pre.t_idx_ms;
    var preReqSuffix = (r.cfg.B > 1 && typeof pre.pflops_req_total === 'number' && isFinite(pre.pflops_req_total))
      ? (' | 单请求 ' + fmtNum(pre.pflops_req_total, 3) + ' PF (B=' + r.cfg.B + ')')
      : '';
    var preAttainTf = (typeof pre.attainable_main_tflops === 'number' && isFinite(pre.attainable_main_tflops))
      ? pre.attainable_main_tflops
      : null;

    var idxDecCell = idx.active
      ? (topo
        ? (topo.scopeLabel + ' ' + fmtLatencyMs(dec.t_idx_ms) + ' (' + topo.activeRoleSummary + ')')
        : (fmtFlops(dec.flops_idx_layer) + '/L (AI ' + fmtNum(idx.idx_decode_ai, 1) + ')'))
      : '未启用';
    var idxNote = idx.active
      ? ('H_I=' + r.cfg.H_I + ', d_I=' + r.cfg.d_I + ', ' + (topo ? '压缩由 layer_topology 逐组接管' : ('C_idx=' + r.cfg.C_idx + 'x')) + ', Idx MMA ' + fmtNum(idx.idx_mma_util * 100, 1) + '% (独立 K: N_q*H_I=' + (r.cfg.N_q * r.cfg.H_I) + ')')
      : '开启独立索引器后统计';
    if (idx.active && sharedKInfo && sharedKInfo.gainX > 1.01) {
      idxNote += ' | 共享前缀 K (B*N_q*H_I=' + sharedKInfo.sharedRows + '): ' +
        (sharedKInfo.sharedLayerUs !== null ? (fmtNum(sharedKInfo.sharedLayerUs, 1) + ' us/L, ') : '') +
        '索引提速 ' + fmtNum(sharedKInfo.gainX, 2) + 'x';
    }
    if (idx.active && topo) {
      if (!topo.isPartialDecStage) {
        idxNote += ' | CSA2 Decode 索引相对旧 16H Reindex: 全栈 ' + fmtNum(topo.fullVsLegacy16x, 0) + 'x / 仅解码 ' + fmtNum(topo.decVsLegacy16x, 0) + 'x';
      } else if (topo.hasDecInDec) {
        idxNote += ' | CSA2 子阶段 (' + topo.scopeLabel + ') 索引相对旧 16H Reindex: ' + fmtNum(topo.decVsLegacy16x, 0) + 'x' + (topo.unexecutedStageNote ? (' (' + topo.unexecutedStageNote + ')') : '');
      } else {
        idxNote += ' | CSA2 子阶段 (' + topo.scopeLabel + ', ' + (topo.unexecutedStageNote || 'Decoder 未评估') + ')';
      }
    }

    var decLatBreakdown;
    if (topo) {
      if (!topo.isPartialDecStage) {
        decLatBreakdown = '串行全栈 ' + topo.totalLayers + 'L ' + fmtLatencyMs(topo.fullBackboneSerialMs) + ' (Main ' + fmtLatencyMs(dec.t_main_ms) + ' + Idx ' + fmtLatencyMs(dec.t_idx_ms) + ') | 串行仅解码 ' + topo.decLayers + 'L ' + fmtLatencyMs(topo.decOnlySerialMs) +
          (r.cfg.lookahead_layers > 0 && topo.hiddenIdxMs > 1e-6
            ? (' | 前瞻后全栈增量 ' + fmtLatencyMs(topo.fullBackboneLookaheadMs) + ' (已隐藏 ' + fmtLatencyMs(topo.hiddenIdxMs) + ')')
            : '');
      } else {
        decLatBreakdown = '串行 ' + topo.scopeLabel + ' ' + fmtLatencyMs(topo.fullBackboneSerialMs) + ' (Main ' + fmtLatencyMs(dec.t_main_ms) + ' + Idx ' + fmtLatencyMs(dec.t_idx_ms) + ')' +
          (topo.unexecutedStageNote ? (' | ' + topo.unexecutedStageNote) : '') +
          (r.cfg.lookahead_layers > 0 && topo.hiddenIdxMs > 1e-6
            ? (' | 前瞻后增量 ' + fmtLatencyMs(topo.fullBackboneLookaheadMs) + ' (已隐藏 ' + fmtLatencyMs(topo.hiddenIdxMs) + ')')
            : '');
      }
    } else {
      decLatBreakdown = 'Main ' + fmtLatencyMs(dec.t_main_ms) + ' (' + fmtLatencyMs(dec.t_main_layer_ms) + '/L) + Idx ' + fmtLatencyMs(dec.t_idx_ms);
    }
    var latNote = 'Decode 理论分项: Comp ' + fmtLatencyMs(dec.t_comp_ms) + ' / BW ' + fmtLatencyMs(dec.t_bw_ms) + ' / SFU ' + fmtLatencyMs(dec.t_sfu_ms);
    if (typeof pre.t_main_bw_ms === 'number' && isFinite(pre.t_main_bw_ms)) {
      latNote += ' | Prefill Main BW ' + fmtLatencyMs(pre.t_main_bw_ms);
    }
    if (sharedKInfo && sharedKInfo.indepLayerUs !== null && sharedKInfo.sharedLayerUs !== null && sharedKInfo.gainX > 1.01) {
      latNote += ' | B=' + r.cfg.B + ' 独立 K 索引 ' + fmtNum(sharedKInfo.indepLayerUs, 1) + ' us/L (共享 K 可降至 ' + fmtNum(sharedKInfo.sharedLayerUs, 1) + ' us/L)';
    }

    var critNote = 'Lookahead=' + r.cfg.lookahead_layers + ' 层 (窗口 ' + fmtNum(idx.lookahead_window_us, 0) + ' us/L) | Prefill 瓶颈 ' + bottleneckShort(pre.bottleneck);
    if (topo) {
      if (!topo.isPartialDecStage) {
        if (r.cfg.lookahead_layers > 0) {
          critNote += ' | CSA2 前瞻后全栈 ' + fmtLatencyMs(topo.fullBackboneLookaheadMs) + ' (较串行 ' + fmtLatencyMs(topo.fullBackboneSerialMs) + ' 隐藏 ' + fmtLatencyMs(topo.hiddenIdxMs) + ') | 串行仅 Decoder ' + fmtLatencyMs(topo.decOnlySerialMs);
        } else {
          critNote += ' | CSA2 串行全栈 ' + fmtLatencyMs(topo.fullBackboneSerialMs) + ' vs 串行仅 Decoder ' + fmtLatencyMs(topo.decOnlySerialMs);
        }
      } else {
        if (r.cfg.lookahead_layers > 0) {
          critNote += ' | CSA2 ' + topo.scopeLabel + ' 前瞻后 ' + fmtLatencyMs(topo.fullBackboneLookaheadMs) + ' (较串行 ' + fmtLatencyMs(topo.fullBackboneSerialMs) + ' 隐藏 ' + fmtLatencyMs(topo.hiddenIdxMs) + ')' + (topo.unexecutedStageNote ? (' | ' + topo.unexecutedStageNote) : '');
        } else {
          critNote += ' | CSA2 串行 ' + topo.scopeLabel + ' ' + fmtLatencyMs(topo.fullBackboneSerialMs) + (topo.unexecutedStageNote ? (' | ' + topo.unexecutedStageNote) : '');
        }
      }
    }

    var rows = [
      {
        name: '主干 Attention 计算量 (Main)',
        dec: fmtFlops(dec.flops_main_model) + ' (' + fmtFlops(dec.flops_main_layer) + '/L)',
        pre: fmtNum(pre.pflops_main, 3) + ' PFLOPs',
        note: '有效层数 Dec=' + meta.L_global_dec + ' / Pre=' + meta.L_pre + ', T_act=' + Math.round(meta.T_active)
      },
      {
        name: '索引器计算量与占比 (Indexer)',
        dec: idxDecCell,
        pre: idx.active
          ? (fmtNum(pre.pflops_idx, 3) + ' PFLOPs (占 ' + fmtNum(pre.idx_share_pct, 1) + '%)')
          : '0.000 PFLOPs (0.0%)',
        note: idxNote
      },
      {
        name: '总计算量与稠密加速比 (Total / Speedup)',
        dec: '串行 ' + fmtLatencyMs(dec.t_total_serial_ms) + ' | 前瞻 ' + fmtLatencyMs(dec.t_lookahead_crit_ms),
        pre: fmtNum(pre.pflops_total, 3) + ' PFLOPs (加速 ' + fmtPrefillSpeedup(pre.speedup_vs_dense_flops, 2) + ')' + preReqSuffix,
        note: 'N->Inf 渐近加速上限: ' + asymCapStr
      },
      {
        name: '算术强度 AI (Exact / Asymptotic)',
        dec: fmtNum(dec.ai_exact, 2) + ' FLOPs/B (渐近 ' + fmtNum(dec.ai_asym, 1) + ')',
        pre: fmtNum(pre.ai_main, 1) + ' FLOPs/B (Q-Outer)',
        note: '芯片拐点 I* = ' + fmtNum(meta.ridge_fwd, 1) + ' FLOPs/B (' + (dec.meets_ridge ? '已过拐点' : '未达拐点') + ')'
      },
      {
        name: 'MMA Tile 利用率与三墙屋顶',
        dec: 'MMA ' + fmtNum(dec.mma_util * 100, 1) + '% -> 可达 ' + fmtNum(dec.attainable_tflops, 1) + ' TF (' + fmtNum(dec.peak_util_pct, 1) + '%)' +
          ((dec.mixed_layer_bottleneck && typeof dec.aggregate_roofline_tflops === 'number' && isFinite(dec.aggregate_roofline_tflops) && Math.abs(dec.aggregate_roofline_tflops - dec.attainable_tflops) > 0.5)
            ? (' [聚合上界 ' + fmtNum(dec.aggregate_roofline_tflops, 1) + ' TF]')
            : ''),
        pre: preAttainTf !== null
          ? ('可达 ' + fmtNum(preAttainTf, 1) + ' / ' + fmtNum(meta.peak_fwd_tflops, 1) + ' TF (' + bottleneckShort(pre.bottleneck) + ', SFU ' + fmtNum(pre.sfu_cap * 100, 1) + '%)')
          : ('峰值 ' + fmtNum(meta.peak_fwd_tflops, 1) + ' TF (SFU 软顶 ' + fmtNum(pre.sfu_cap * 100, 1) + '%)'),
        note: 'P_MMA=' + fmtNum(dec.p_mma_tflops, 0) + ' / P_BW=' + fmtNum(dec.p_bw_tflops, 0) + ' / P_SFU=' + fmtNum(dec.p_sfu_tflops, 0) + ' TF'
      },
      {
        name: 'SFU (exp) 非对称指数软顶',
        dec: fmtNum(dec.flops_per_exp, 0) + ' FLOPs/exp -> 上限 ' + fmtNum(dec.sfu_util_cap * 100, 1) + '%',
        pre: fmtNum(pre.flops_per_exp, 0) + ' FLOPs/exp -> 上限 ' + fmtNum(pre.sfu_cap * 100, 1) + '%',
        note: '硬件平衡比 R_HW=' + meta.r_hw_fwd + ' FLOPs/exp (' + meta.effective_fwd_prec + ')'
      },
      {
        name: '单层 HBM 访存流量 (Main + Idx)',
        dec: fmtBytes(dec.bytes_main_layer) + ' + Idx ' + fmtBytes(dec.bytes_idx_layer) + ' (占 ' + fmtNum(idx.idx_bw_share_decode_pct, 1) + '%)',
        pre: 'KV 有效精度 ' + meta.effective_kv_prec + ' | 复用系数 rho=' + fmtNum(dec.rho_reuse, 2),
        note: 'HBM 带宽 ' + fmtNum(r.hw.bw_gbs, 0) + ' GB/s | KV 读 ' + fmtBytes(dec.bytes_kv_layer)
      },
      {
        name: '单步延迟拆解 (Main vs Indexer)',
        dec: decLatBreakdown,
        pre: 'Main ' + fmtLatencyMs(preMainEffMs) + ' + Idx ' + fmtLatencyMs(preIdxEffMs),
        note: latNote
      },
      {
        name: '关键路径总耗时 (Lookahead / Roofline)',
        dec: '前瞻关键路径 ' + fmtLatencyMs(dec.t_lookahead_crit_ms) + (lookaheadSavingPct > 0.1 ? (' (省 ' + fmtNum(lookaheadSavingPct, 1) + '%)') : ''),
        pre: 'Roofline ' + fmtLatencyMs(preEffMs) + ' (' + bottleneckShort(pre.bottleneck) + ') | 纯算力下界 ' + fmtLatencyMs(preCompLowerMs),
        note: critNote
      },
      {
        name: '主导物理瓶颈判定 (Bottleneck)',
        dec: '<span class="badge ' + statusClass(bottleneckStatus(dec.bottleneck)) + '">' + escapeHtml(bottleneckLabelCn(dec.bottleneck)) + '</span>',
        pre: '<span class="badge ' + statusClass(bottleneckStatus(pre.bottleneck)) + '">' + escapeHtml(bottleneckLabelCn(pre.bottleneck)) + '</span>',
        note: (idx.active ? ('索引器瓶颈: ' + bottleneckShort(dec.idx_bottleneck) + ' | ') : '') +
          (meta.fwd_prec_fallback ? ('已回退: ' + meta.fwd_prec_fallback_reason) : '精度原生支持')
      }
    ];

    var html = [];
    for (var i = 0; i < rows.length; i++) {
      var row = rows[i];
      var isHtmlRow = i === rows.length - 1;
      html.push(
        '<tr>' +
          '<td><strong>' + mathHtml(row.name) + '</strong></td>' +
          '<td class="mono">' + (isHtmlRow ? row.dec : mathHtml(row.dec)) + '</td>' +
          '<td class="mono">' + (isHtmlRow ? row.pre : mathHtml(row.pre)) + '</td>' +
          '<td>' + mathHtml(row.note) + '</td>' +
        '</tr>'
      );
    }
    tbody.innerHTML = html.join('');
  }

  function syncEnvelopeModePills() {
    var mode = state.envelopeChartMode || 'dual';
    var btns = document.querySelectorAll('#envelope-mode-pills .seg-btn[data-env-mode]');
    for (var i = 0; i < btns.length; i++) {
      var m = btns[i].getAttribute('data-env-mode') || 'dual';
      var isAct = m === mode;
      btns[i].classList.toggle('active', isAct);
      btns[i].setAttribute('aria-pressed', isAct ? 'true' : 'false');
    }
  }

  function renderHwEnvelopeTable(r, hwMatrix) {
    var list = hwMatrix || [];
    var toggleBtn = $('btn-envelope-toggle-all');
    if (toggleBtn) {
      toggleBtn.textContent = state.envelopeShowAll
        ? ('收起至代表性 ' + REPRESENTATIVE_ENVELOPE_GPUS.length + ' 款')
        : ('展开全部 ' + list.length + ' 款');
    }

    var tbody = document.querySelector('#hw-envelope-table tbody');
    if (!tbody) return;

    var byId = {};
    for (var i = 0; i < list.length; i++) {
      if (list[i] && list[i].hw) byId[list[i].hw.id] = list[i];
    }

    var rowsToShow = [];
    if (state.envelopeShowAll) {
      rowsToShow = list.slice();
    } else {
      var seen = {};
      for (var ri = 0; ri < REPRESENTATIVE_ENVELOPE_GPUS.length; ri++) {
        var rid = REPRESENTATIVE_ENVELOPE_GPUS[ri];
        if (byId[rid]) {
          rowsToShow.push(byId[rid]);
          seen[rid] = true;
        }
      }
      if (state.selectedHwId && byId[state.selectedHwId] && !seen[state.selectedHwId]) {
        rowsToShow.unshift(byId[state.selectedHwId]);
      }
      if (rowsToShow.length === 0) {
        rowsToShow = list.slice(0, 8);
      }
    }

    var html = [];
    for (var k = 0; k < rowsToShow.length; k++) {
      var row = rowsToShow[k];
      var hw = row.hw || {};
      var full = row.full_result || {};
      var env = full.hw_envelope || {};
      var sfu = env.sfu || {};
      var oc = env.onchip || {};
      var poly = env.polytope_2d || {};
      var isCurrent = !state.hwIsCustomOverride && hw.id === state.selectedHwId;

      var archSub = hw.arch_gen || hw.quadrant_label || '';
      var faGen = hw.fa_gen || (env.fa_kernel ? env.fa_kernel.fa_gen : '') || '--';
      var faBadgeClass = (faGen.indexOf('FA4') === 0 || faGen === 'FA5') ? 'status-pass' : ((faGen === 'FA3' || faGen === 'CK-FA3') ? 'status-info' : 'status-neutral');

      var sramMain = hw.sram_label || ('SMEM ' + hw.smem_kib + 'K');
      var sramSub = hw.has_2cta_mma
        ? ('2-CTA: ' + (hw.cta2_smem_kib || hw.smem_kib * 2) + 'K / ' + (hw.cta2_tmem_kib || oc.cta2_tmem_kib || hw.tmem_kib * 2) + 'K TMEM')
        : ('RF ' + hw.rf_kib + 'K' + (hw.tmem_kib > 0 ? (' | TMEM ' + hw.tmem_kib + 'K') : ''));

      var sfuRaw = (typeof sfu.raw_texps === 'number' && isFinite(sfu.raw_texps))
        ? sfu.raw_texps
        : (typeof hw.sfu_texps === 'number' && isFinite(hw.sfu_texps) ? hw.sfu_texps : null);
      var sfuEff = (typeof sfu.eff_texps === 'number' && isFinite(sfu.eff_texps)) ? sfu.eff_texps : null;

      var sBf16 = Math.round(typeof sfu.dk_dv_star_bf16 === 'number' ? sfu.dk_dv_star_bf16 : (hw.r_hw_bf16 / 2));
      var sFp8 = hw.native_fp8
        ? Math.round(typeof sfu.dk_dv_star_fp8 === 'number' ? sfu.dk_dv_star_fp8 : (hw.r_hw_fp8 / 2))
        : null;
      var sFp4 = hw.native_fp4
        ? Math.round(typeof sfu.dk_dv_star_fp4 === 'number' ? sfu.dk_dv_star_fp4 : (hw.r_hw_fp4 / 2))
        : null;
      var starText = sBf16 + ' / ' + (sFp8 !== null ? sFp8 : '-') + ' / ' + (sFp4 !== null ? sFp4 : '-');

      var linkMain = hw.has_nvlink
        ? ((hw.scale_up_proto || 'Scale-Up') + ' ' + fmtNum(hw.nvlink_gbs, 0) + 'G')
        : ('无 Scale-Up (PCIe ' + fmtNum(hw.pcie_gbs, 0) + 'G)');
      var linkSub = hw.has_nvlink
        ? ('P2P ~' + fmtNum(hw.scale_up_lat_us || 2.5, 1) + ' us | PCIe ' + fmtNum(hw.pcie_gbs, 0) + 'G')
        : ('PCIe P2P ~' + fmtNum(hw.pcie_lat_us || 14, 0) + ' us');

      var sfuCapPct = (full.fwd_decode && typeof full.fwd_decode.sfu_util_cap === 'number')
        ? (full.fwd_decode.sfu_util_cap * 100)
        : 100;
      var fits1 = oc.bwd_1cta_fits !== undefined ? oc.bwd_1cta_fits : (row.bwd_smem_status !== 'SPILL');
      var fits2 = Boolean(oc.bwd_2cta_fits);
      var envBadgeSt;
      var envBadgeText;
      if (fits1 && sfuCapPct >= 85) {
        envBadgeSt = 'pass';
        envBadgeText = '1-CTA PASS';
      } else if (!fits1 && fits2) {
        envBadgeSt = sfuCapPct >= 85 ? 'info' : 'warn';
        envBadgeText = '2-CTA 可落地';
      } else if (!fits1) {
        envBadgeSt = 'fail';
        envBadgeText = 'SMEM/RF 溢出';
      } else {
        envBadgeSt = 'warn';
        envBadgeText = 'SFU 软顶';
      }
      var envDetail = 'SFU ' + fmtNum(sfuCapPct, 0) + '%' + (poly.empty_set_sep_kv ? ' | Sep空集' : '');

      html.push(
        '<tr data-hw-id="' + escapeHtml(hw.id) + '" class="' + (isCurrent ? 'row-active' : '') + '" style="cursor:pointer" title="点击切换至 ' + escapeHtml(hw.name) + (hw.envelope_note ? (' - ' + escapeHtml(hw.envelope_note)) : '') + '">' +
          '<td><strong>' + escapeHtml(hw.name) + '</strong><br><span style="font-size:0.74rem;color:var(--text-muted)">' + escapeHtml(archSub) + '</span></td>' +
          '<td><span class="badge ' + faBadgeClass + '">' + escapeHtml(faGen) + '</span></td>' +
          '<td class="mono">' + escapeHtml(sramMain) + '<br><span style="font-size:0.74rem;color:var(--text-muted)">' + escapeHtml(sramSub) + '</span></td>' +
          '<td class="mono">' + (sfuRaw !== null ? fmtNum(sfuRaw, 1) : '--') +
            (sfuEff !== null ? ('<br><span style="font-size:0.74rem;color:var(--text-muted)">eff ' + fmtNum(sfuEff, 1) + '</span>') : '') +
          '</td>' +
          '<td class="mono">' + escapeHtml(starText) + '</td>' +
          '<td class="mono">' + escapeHtml(linkMain) + '<br><span style="font-size:0.74rem;color:var(--text-muted)">' + mathHtml(linkSub) + '</span></td>' +
          '<td><span class="badge ' + statusClass(envBadgeSt) + '">' + escapeHtml(envBadgeText) + '</span><br><span class="mono" style="font-size:0.73rem;color:var(--text-muted)">' + escapeHtml(envDetail) + '</span></td>' +
        '</tr>'
      );
    }

    tbody.innerHTML = html.join('');
  }

  // =========================================================================
  // Tab 3: Training Backward Operator Deep Analysis
  // =========================================================================
  function renderTabBackward(r) {
    var kpiRow = $('bwd-kpi-row');
    var bwd = r.bwd_train;
    var hw = r.hw;

    if (kpiRow) {
      var envOc = (r.hw_envelope && r.hw_envelope.onchip) ? r.hw_envelope.onchip : null;
      var faTag = hw.fa_gen || '';
      var tmemHint = hw.tmem_kib > 0
        ? ('TMEM ' + hw.tmem_kib + 'K' + (hw.has_2cta_mma ? (' / 2-CTA ' + (hw.cta2_smem_kib || 456) + 'K') : ''))
        : ('RF ' + (bwd.rf_headroom_kib >= 0 ? '+' : '') + fmtNum(bwd.rf_headroom_kib, 0) + 'K');
      var hasTmaHw = Boolean(hw.has_tma);
      var fakeVerdict = !hasTmaHw
        ? '无 TMA 硬件 (按设备归约实现)'
        : (bwd.needs_fake_accumulator
          ? (r.cfg.fake_accumulator ? '已启用 (避开 64K TMA)' : '必须启用!')
          : '余量充足 (可选)');
      var crossMargin = bwd.g_over_bk_actual / Math.max(1e-6, bwd.g_over_bk_star);
      var pPeakGib = (typeof bwd.p_saved_layer_peak_gib === 'number' && isFinite(bwd.p_saved_layer_peak_gib))
        ? bwd.p_saved_layer_peak_gib
        : bwd.p_saved_layer_gib;
      var pAvgGib = (typeof bwd.p_saved_layer_avg_gib === 'number' && isFinite(bwd.p_saved_layer_avg_gib))
        ? bwd.p_saved_layer_avg_gib
        : null;
      var obufCfFlag = Boolean(bwd.o_buf_is_counterfactual || (bwd.effective_fwd_traversal === 'Q-Outer' && bwd.o_buf_active_gib <= 1e-6 && bwd.o_buf_unchunked_gib > 0.01));
      var kpis = [
        {
          label: 'Bwd FLOPs & Bwd/Fwd 比',
          val: fmtNum(bwd.pflops_total, 2) + ' PFLOPs',
          sub: fmtNum(bwd.flops_tok_layer_m, 1) + ' M/tok/L | 比值 ' + fmtNum(bwd.bwd_to_fwd_ratio, 2) + 'x'
        },
        {
          label: '活跃 Bwd AI & 遍历胜者',
          val: fmtNum(bwd.ai_active_total, 1) + ' FLOP/B',
          sub: bwd.effective_traversal + ' (推荐 ' + bwd.recommended_traversal + ') | 内层 ' + fmtNum(bwd.ai_active_inner, 1)
        },
        {
          label: '临界 G* & (G/B_k)* 裕度',
          val: fmtNum(bwd.g_over_bk_actual, 2) + ' vs ' + fmtNum(bwd.g_over_bk_star, 2),
          sub: '正向 G*=' + fmtNum(bwd.g_star_fwd, 1) + ' | 比值 ' + fmtNum(crossMargin, 2) + 'x'
        },
        {
          label: 'Shared-KV 原子写 & Sink B0',
          val: '-' + fmtNum(bwd.atomic_savings_pct, 2) + '%',
          sub: 'Sink 理想指令降 ' + fmtNum(bwd.sink_reduction_x, 2) + 'x | B0=' + fmtNum(bwd.sink_block_kib, 1) + ' KiB'
        },
        {
          label: 'O_buf / 激活显存',
          val: fmtNum(bwd.o_buf_active_gib, 2) + ' GiB',
          sub: (typeof pPeakGib === 'number' && pPeakGib > 0.01)
            ? ('未重算最重层 P 存 ' + fmtNum(pPeakGib, 1) + ' GiB' +
              ((pAvgGib !== null && Math.abs(pAvgGib - pPeakGib) > 0.05) ? (' (均值 ' + fmtNum(pAvgGib, 1) + ')') : '') +
              ' | 若前向 KV-Outer: ' + fmtNum(bwd.o_buf_unchunked_gib, 1) + ' GiB')
            : ((obufCfFlag ? '若前向 KV-Outer (反事实): ' : 'KV-Outer 未分块 ') + fmtNum(bwd.o_buf_unchunked_gib, 1) + ' GiB' +
              ((typeof bwd.lse_buf_active_gib === 'number' && bwd.lse_buf_active_gib > 0.01) ? (' | LSE ' + fmtNum(bwd.lse_buf_active_gib, 2) + ' GiB') : ''))
        },
        {
          label: '片上 SMEM/TMEM 余量' + (faTag ? (' (' + faTag + ')') : ''),
          val: (bwd.smem_headroom_kib >= 0 ? '+' : '') + fmtNum(bwd.smem_headroom_kib, 0) + ' KiB',
          sub: tmemHint + ' | ' + (envOc && !envOc.bwd_1cta_fits && envOc.bwd_2cta_fits ? '2-CTA 可落地' : fakeVerdict)
        }
      ];

      var kpiHtml = [];
      for (var i = 0; i < kpis.length; i++) {
        kpiHtml.push(
          '<div class="bwd-kpi-card">' +
            '<span class="bwd-kpi-label">' + mathHtml(kpis[i].label) + '</span>' +
            '<span class="bwd-kpi-val">' + mathHtml(kpis[i].val) + '</span>' +
            '<span class="bwd-kpi-sub">' + mathHtml(kpis[i].sub) + '</span>' +
          '</div>'
        );
      }
      kpiRow.innerHTML = kpiHtml.join('');
    }

    renderBwdParallelBridge(r);

    var tbody = document.querySelector('#bwd-detail-table tbody');
    if (!tbody) return;

    var sm = bwd.smem;
    var smLow = bwd.smem_low_tile;
    var smLowS = bwd.smem_low_single;
    var smNonAbs = bwd.smem_non_absorbed;

    function fmtSmemRange(s) {
      return Math.round(s.smem_tight_kib) + '-' + Math.round(s.smem_cons_kib) + ' / ' + hw.smem_kib;
    }

    function fmtTmaMargin(s) {
      var hr = hw.smem_kib - s.smem_cons_kib;
      if (hr < 0) return '溢出 ' + Math.round(hr) + ' KiB';
      if (!hw.has_tma) return '+' + Math.round(hr) + ' KiB (无 TMA)';
      if (hr < s.tma_reduce_kib) return '+' + Math.round(hr) + ' KiB (< TMA ' + Math.round(s.tma_reduce_kib) + 'K)';
      return '+' + Math.round(hr) + ' KiB (TMA OK)';
    }

    var accLimit = Math.max(hw.rf_kib || 256, hw.tmem_kib || 0);

    function tileBadge(s) {
      if (s.smem_tight_kib > hw.smem_kib || s.rf_tight_kib > accLimit) {
        return '<span class="badge status-fail">SPILL</span>';
      }
      if (s.smem_cons_kib > hw.smem_kib || s.rf_cons_kib > accLimit || (hw.smem_kib - s.smem_cons_kib) < 16) {
        return '<span class="badge status-warn">WARN</span>';
      }
      return '<span class="badge status-pass">PASS</span>';
    }

    var rowsHtml = [];
    var envOnchip = (r.hw_envelope && r.hw_envelope.onchip) ? r.hw_envelope.onchip : null;
    var bwdTagsHtml = '';
    if (hw.fa_gen || hw.tmem_kib > 0 || hw.has_2cta_mma) {
      var bTags = [];
      if (hw.fa_gen) bTags.push('<span class="micro-tag tag-accent">' + escapeHtml(hw.fa_gen) + '</span>');
      if (hw.tmem_kib > 0) bTags.push('<span class="micro-tag tag-pass">TMEM ' + hw.tmem_kib + 'K</span>');
      if (hw.has_2cta_mma) bTags.push('<span class="micro-tag tag-accent">2-CTA ' + (hw.cta2_smem_kib || 456) + 'K</span>');
      bwdTagsHtml = '<div class="hw-micro-tags">' + bTags.join('') + '</div>';
    }

    // Row 1: Current Active Tile
    rowsHtml.push(
      '<tr class="row-active">' +
        '<td><strong>当前 Tile (' + sm.Br + 'x' + sm.Bc + ') ' + (sm.double_buffer ? 'DB' : 'SB') + ' / ' + escapeHtml(bwd.effective_traversal) + '</strong>' + bwdTagsHtml + '</td>' +
        '<td class="num">' + escapeHtml(fmtSmemRange(sm)) + '</td>' +
        '<td class="mono">' + escapeHtml(fmtTmaMargin(sm)) + '</td>' +
        '<td class="num">' + fmtNum(bwd.o_buf_active_gib, 2) + '</td>' +
        '<td class="num">' + fmtNum(bwd.ai_active_total, 1) + '</td>' +
        '<td>' + tileBadge(sm) + ' <span class="mono">原子占 ' + fmtNum(bwd.atomic_share_pct, 1) + '% | ' + fmtLatencyMs(bwd.t_bwd_main_ms) + '</span></td>' +
      '</tr>'
    );

    // Optional Row 1b: 2-CTA Collaborative Pool (Blackwell / Rubin)
    if (hw.has_2cta_mma && envOnchip && typeof envOnchip.bwd_2cta_per_sm_smem_kib === 'number') {
      var cta2PerSmSmem = envOnchip.bwd_2cta_per_sm_smem_kib;
      var cta2PerSmTmem = envOnchip.bwd_2cta_per_sm_tmem_kib || 0;
      var cta2Ok = Boolean(envOnchip.bwd_2cta_fits);
      var cta2ArchName = (hw.arch_gen && hw.arch_gen.indexOf('Rubin') >= 0) ? 'Rubin' : 'Blackwell';
      var cta2SmemTotal = hw.cta2_smem_kib || (hw.smem_kib * 2);
      var cta2TmemTotal = envOnchip.cta2_tmem_kib || (hw.tmem_kib * 2);
      rowsHtml.push(
        '<tr>' +
          '<td>' + cta2ArchName + ' 2-CTA 协作池 (cta_group::2, ' + cta2SmemTotal + 'K SMEM + ' + cta2TmemTotal + 'K TMEM)</td>' +
          '<td class="num">' + Math.round(cta2PerSmSmem) + ' / ' + hw.smem_kib + ' (单 SM)</td>' +
          '<td class="mono">TMEM ' + Math.round(cta2PerSmTmem) + ' / ' + hw.tmem_kib + 'K</td>' +
          '<td class="num">' + fmtNum(bwd.o_buf_active_gib, 2) + '</td>' +
          '<td class="num">' + fmtNum(bwd.ai_active_total, 1) + '</td>' +
          '<td><span class="badge ' + (cta2Ok ? 'status-pass' : 'status-fail') + '">' + (cta2Ok ? '2-CTA PASS' : '2-CTA SPILL') + '</span> <span class="mono">DSMEM 预归约减半 dQ 原子写</span></td>' +
        '</tr>'
      );
    }

    // Row 2: Low SMEM (64, 32) DB
    rowsHtml.push(
      '<tr>' +
        '<td>低 SMEM 双缓冲 (64x32) DB (100 KiB 消费/PCIe 卡参考)</td>' +
        '<td class="num">' + escapeHtml(fmtSmemRange(smLow)) + '</td>' +
        '<td class="mono">' + escapeHtml(fmtTmaMargin(smLow)) + '</td>' +
        '<td class="num">' + fmtNum(bwd.o_buf_active_gib, 2) + '</td>' +
        '<td class="num">' + fmtNum(bwd.ai_active_total, 1) + '</td>' +
        '<td>' + tileBadge(smLow) + ' <span class="mono">' + (bwd.low_tile_fits_100kib ? '适配 100 KiB SMEM' : '仍超 100 KiB') + '</span></td>' +
      '</tr>'
    );

    // Row 3: Low SMEM (64, 32) SB
    rowsHtml.push(
      '<tr>' +
        '<td>低 SMEM 单缓冲 (64x32) SB (极限压缩模式)</td>' +
        '<td class="num">' + escapeHtml(fmtSmemRange(smLowS)) + '</td>' +
        '<td class="mono">' + escapeHtml(fmtTmaMargin(smLowS)) + '</td>' +
        '<td class="num">' + fmtNum(bwd.o_buf_active_gib, 2) + '</td>' +
        '<td class="num">' + fmtNum(bwd.ai_active_total, 1) + '</td>' +
        '<td>' + tileBadge(smLowS) + ' <span class="mono">省双缓冲 KV ' + Math.round(smLow.smem_kv_kib - smLowS.smem_kv_kib) + ' KiB</span></td>' +
      '</tr>'
    );

    // Optional Row 3b: Dynamic Latent Absorbed Counterfactual or Non-Absorbed Train Reference
    var smAbsCf = bwd.smem_absorbed_counterfactual || null;
    if (smAbsCf) {
      rowsHtml.push(
        '<tr>' +
          '<td>' + escapeHtml(r.cfg.mode) + ' 吸收态训练反事实 (' + r.cfg.d_k + '/' + r.cfg.d_v + ', ' + smAbsCf.Br + 'x' + smAbsCf.Bc + ')</td>' +
          '<td class="num">' + escapeHtml(fmtSmemRange(smAbsCf)) + '</td>' +
          '<td class="mono">' + escapeHtml(fmtTmaMargin(smAbsCf)) + '</td>' +
          '<td class="num">' + fmtNum(bwd.o_buf_active_gib, 2) + '</td>' +
          '<td class="num">' + fmtNum(bwd.ai_active_total, 1) + '</td>' +
          '<td>' + tileBadge(smAbsCf) + ' <span class="mono">主路径已按非吸收态 (' + bwd.d_k_bwd + '/' + bwd.d_v_bwd + ') 训练</span></td>' +
        '</tr>'
      );
    } else if (smNonAbs) {
      var trainDk = r.cfg.d_k_train || 192;
      var trainDv = r.cfg.d_v_train || 128;
      rowsHtml.push(
        '<tr>' +
          '<td>' + escapeHtml(r.cfg.mode) + ' 非吸收训练态 (' + trainDk + '/' + trainDv + ', ' + smNonAbs.Br + 'x' + smNonAbs.Bc + ')</td>' +
          '<td class="num">' + escapeHtml(fmtSmemRange(smNonAbs)) + '</td>' +
          '<td class="mono">' + escapeHtml(fmtTmaMargin(smNonAbs)) + '</td>' +
          '<td class="num">' + fmtNum(bwd.o_buf_active_gib, 2) + '</td>' +
          '<td class="num">' + fmtNum(bwd.ai_active_total, 1) + '</td>' +
          '<td>' + tileBadge(smNonAbs) + ' <span class="mono">绕过吸收态 ' + Math.round(sm.smem_tight_kib) + '+ KiB SMEM 墙</span></td>' +
        '</tr>'
      );
    }

    // Row 4: Q-Outer Traversal Comparison
    var qWin = bwd.traversal_io_ratio >= 1.0;
    rowsHtml.push(
      '<tr class="' + (qWin ? 'row-best' : '') + '">' +
        '<td>' + mathHtml('遍历方案 A: Q-Outer (零 O_buf, 原子累加 dK/dV)') + '</td>' +
        '<td class="num">' + Math.round(sm.smem_cons_kib) + ' KiB</td>' +
        '<td class="mono">总 IO ' + fmtNum(bwd.io_q_total_mib, 2) + ' MiB/tok/L</td>' +
        '<td class="num">0.00</td>' +
        '<td class="num">' + fmtNum(bwd.ai_q_total, 1) + '</td>' +
        '<td><span class="badge ' + (qWin ? 'status-pass' : 'status-neutral') + '">' + (qWin ? 'IO 胜出 ' + fmtNum(bwd.traversal_io_ratio, 2) + 'x' : 'IO 劣于 KV-Outer') + '</span> <span class="mono">原子 ' + fmtNum(bwd.io_q_atomic_mib, 2) + ' MiB</span></td>' +
      '</tr>'
    );

    // Row 5: KV-Outer Traversal Comparison (label O_buf as counterfactual when Fwd is Q-Outer!)
    var row5ObufCf = Boolean(bwd.o_buf_is_counterfactual || (bwd.effective_fwd_traversal === 'Q-Outer' && bwd.o_buf_active_gib <= 1e-6 && bwd.o_buf_chunked_gib > 0.01));
    var row5ObufCell = row5ObufCf
      ? ('0.00 <span style="font-size:0.72rem;color:var(--text-muted)">(若前向 KV-Outer: ' + fmtNum(bwd.o_buf_chunked_gib, 1) + ')</span>')
      : fmtNum(bwd.o_buf_chunked_gib, 2);
    var row5ObufSub = row5ObufCf
      ? ('[前向走 Q-Outer, 若前向改 KV-Outer 未分块 ' + fmtNum(bwd.o_buf_unchunked_gib, 1) + ' GiB 反事实]')
      : ('未分块 ' + fmtNum(bwd.o_buf_unchunked_gib, 1) + ' GiB');
    rowsHtml.push(
      '<tr class="' + (!qWin ? 'row-best' : '') + '">' +
        '<td>' + mathHtml('遍历方案 B: KV-Outer (原子累加 dQ, 前向 KV-Outer 需 O_buf 缓冲)') + '</td>' +
        '<td class="num">' + Math.round(sm.smem_cons_kib) + ' KiB</td>' +
        '<td class="mono">总 IO ' + fmtNum(bwd.io_kv_total_mib, 2) + ' MiB/tok/L</td>' +
        '<td class="num">' + row5ObufCell + '</td>' +
        '<td class="num">' + fmtNum(bwd.ai_kv_total, 1) + '</td>' +
        '<td><span class="badge ' + (!qWin ? 'status-pass' : 'status-warn') + '">' + (!qWin ? 'IO 胜出 ' + fmtNum(1.0 / Math.max(1e-6, bwd.traversal_io_ratio), 2) + 'x' : 'IO 偏高') + '</span> <span class="mono">' + escapeHtml(row5ObufSub) + '</span></td>' +
      '</tr>'
    );

    // Row 6: Shared-KV vs Sep-KV Comparison
    var sinkCfTag = bwd.sink_contention_applicable === false ? ' [KV-Outer 反事实参考]' : '';
    var sharedDeltaLabel = (r.cfg.shared_kv
      ? ('已启用 Shared-KV: 原子写省 -' + fmtNum(bwd.atomic_savings_pct, 2) + '%, (G/B_k)* 降至 ' + fmtNum(bwd.g_over_bk_star_shared, 3))
      : ('当前 Sep-KV: 若启 Shared-KV 可省原子写 -' + fmtNum((bwd.d_v_bwd / (bwd.d_k_bwd + bwd.d_v_bwd)) * 100, 2) + '%')) + sinkCfTag;
    rowsHtml.push(
      '<tr>' +
        '<td>KV 布局: Shared-KV vs Sep-KV (Sink B0 竞争分析)</td>' +
        '<td class="num">B0=' + fmtNum(bwd.sink_block_kib, 1) + ' KiB</td>' +
        '<td class="mono">' + mathHtml('(G/B_k)* ' + fmtNum(bwd.g_over_bk_star_shared, 2) + ' vs ' + fmtNum(bwd.g_over_bk_star_sep, 2)) + '</td>' +
        '<td class="num">--</td>' +
        '<td class="num">' + fmtNum(bwd.sink_reduction_x, 2) + 'x</td>' +
        '<td><span class="badge ' + (r.cfg.shared_kv ? 'status-pass' : 'status-info') + '">' + (r.cfg.shared_kv ? 'Shared-KV' : 'Sep-KV') + '</span> <span class="mono">' + mathHtml(sharedDeltaLabel) + '</span></td>' +
      '</tr>'
    );

    // Row 7: Sparse KL Backward + VO-RoPE Stability (guard d_R === 0 contradiction!)
    var vo = bwd.vo_rope_analysis || {};
    var drVal = Number(r.cfg.d_R) || 0;
    var voEffective = Boolean(vo.enabled && drVal > 0);
    var voContradict = Boolean((vo.requested && !voEffective) || (r.cfg.vo_rope && drVal <= 0));
    var voBadgeText = voEffective
      ? 'VO-RoPE 一阶放大风险'
      : (voContradict ? 'd_R=0 旋转项失效' : 'NoPE-V (无旋转)');
    var voBadgeStatus = voEffective ? (vo.status || 'fail') : (voContradict ? 'warn' : 'pass');
    rowsHtml.push(
      '<tr>' +
        '<td>附加项: Sparse KL 反向重算 &amp; VO-RoPE 数值稳定性</td>' +
        '<td class="num">KL +' + fmtNum(bwd.kl_bwd_ratio_pct, 1) + '%</td>' +
        '<td class="mono">' + mathHtml('KL ' + fmtLatencyMs(bwd.t_bwd_kl_ms) + ' / 总 ' + fmtLatencyMs(bwd.t_bwd_total_ms)) + '</td>' +
        '<td class="num">--</td>' +
        '<td class="num">' + (voEffective ? ('FP8 ' + fmtNum(vo.fp8_err_at_1e3_pct, 0) + '%') : ('FP8 ' + fmtNum(vo.fp8_err_at_1e3_pct, 2) + '%')) + '</td>' +
        '<td><span class="badge ' + statusClass(voBadgeStatus) + '">' + escapeHtml(voBadgeText) + '</span> <span class="mono">BF16@1e3=' + fmtNum(vo.bf16_err_at_1e3_pct, 2) + '% (条件近似)</span></td>' +
      '</tr>'
    );

    tbody.innerHTML = rowsHtml.join('');
  }

  function renderBwdParallelBridge(r) {
    var box = $('bwd-parallel-bridge');
    if (!box) return;
    var tpSuite = r && r.training_parallel ? r.training_parallel : null;
    if (!tpSuite || !tpSuite.eval_point) {
      box.innerHTML = '';
      return;
    }
    var pt = tpSuite.eval_point;
    var isRef = (tpSuite.world_size <= 1);
    var stratTag = 'TP=' + pt.tp + ' x CP=' + pt.cp + ' (' + trainCpSchemeLabel(pt.cp_scheme) + (pt.sp_enabled ? ', SP' : '') + ')';
    var rHideBwdStr = (typeof pt.r_hide_bwd === 'number' && isFinite(pt.r_hide_bwd))
      ? (pt.r_hide_bwd >= 99 ? '>99x' : (fmtNum(pt.r_hide_bwd, 2) + 'x'))
      : '--';
    var sc = statusClass(pt.feasible_status);
    var domainTag = pt.crosses_scale_up_domain
      ? ('<span class="badge status-warn">跨 Scale-Up 域 (' + pt.world_size + ' &gt; ' + tpSuite.scale_up_domain_size + ' 卡)</span>')
      : ('<span class="badge status-info">' + escapeHtml(pt.link_label || 'Scale-Up') + '</span>');

    box.innerHTML =
      '<div class="bwd-bridge-main">' +
        '<span class="bwd-bridge-kicker">Fwd+Bwd 训练并行桥接</span>' +
        '<span class="badge ' + sc + '">' + escapeHtml(pt.feasible_label || statusLabelCn(pt.feasible_status)) + '</span>' +
        domainTag +
        (isRef ? '<span class="badge status-neutral">参考 P=' + tpSuite.p_ref + '</span>' : '') +
        '<span class="bwd-bridge-text"><strong>' + mathHtml(stratTag) + '</strong></span>' +
        '<div class="bwd-bridge-metrics">' +
          '<span class="micro-tag">暴露通信 ' + fmtNum(pt.comm_overhead_pct, 1) + '% (' + fmtLatencyMs(pt.t_comm_exposed_ms) + ')</span>' +
          '<span class="micro-tag">' + mathHtml('R_hide,bwd=' + rHideBwdStr) + '</span>' +
          '<span class="micro-tag tag-accent">效率 ' + fmtNum(pt.scaling_efficiency_pct, 1) + '% (' + fmtNum(pt.train_net_speedup, 2) + 'x)</span>' +
          '<span class="micro-tag">激活 ' + fmtNum(pt.act_mem_per_gpu_gib, 2) + ' GiB/卡</span>' +
        '</div>' +
      '</div>' +
      '<div class="bwd-bridge-actions">' +
        '<button type="button" class="btn btn-secondary btn-xs" data-jump-par-lens="training">进入 Tab 5 训练并行工作台 -&gt;</button>' +
      '</div>';
  }

  // =========================================================================
  // Tab 4: Sparse Indexer Microarchitecture & Diagnostics
  // =========================================================================
  function renderTabScaling(r) {
    var box = $('indexer-diagnostics');
    if (!box) return;

    var idx = r.indexer;
    var pre = r.fwd_prefill;
    var mem = r.memory_storage;
    var vo = r.bwd_train.vo_rope_analysis;
    var cfg = r.cfg;
    var hw = r.hw;
    var ssd = getSsdTelemetry(r);
    var topo = getTopologyDecodeSummary(r);
    var sharedKInfo = getIdxSharedKInfo(r);
    var swaOn = Boolean(cfg.swa_enabled);
    var seqComp = Math.max(1, Number(cfg.kv_seq_compress) || 1);
    var locSwa = Math.max(0, Number(cfg.local_swa_window) || 0);

    // 1. 32-bit Packed TopK 2^16 Block-ID Check (CSA2 Full-scan vs HSI / SWA / HCA / Sparse aware)
    var d1Status;
    var d1Val;
    var d1Detail;
    if (cfg.sparse_enabled && !idx.active) {
      d1Status = 'neutral';
      d1Val = '内置索引器已关闭 (无块打分 / TopK 打包)';
      d1Detail = '当前稀疏模式已关闭独立索引器 (indexer_enabled=false 或 H_I=0), 停用 Full/Reindex 块打分, HSI 候选池截断与 32-bit Packed TopK 校验.' +
        (cfg.B_k === 1 ? (' 注意: B_k=1 Token 级访存仍会触发 SSD 4 KiB 读放大 RAF=' + fmtNum(mem.ssd_raf, 2) + 'x.') : '');
    } else if (cfg.sparse_enabled && topo) {
      var topoPackedReq = Boolean(cfg.packed_32bit_topk);
      var hsiApp = Boolean(topo.hsiApplicable);
      var hasFullScope = topo.totalFullIdx > 0 || (topo.totalReindexIdx > 0 && !hsiApp);
      var hsiPackOk = hsiApp
        ? ((typeof idx.packed_32bit_hsi_ok === 'boolean') ? idx.packed_32bit_hsi_ok : (topo.hsiPoolBlocks <= 65536))
        : true;
      var fullPackOk = hasFullScope
        ? ((typeof idx.packed_32bit_full_ok === 'boolean') ? idx.packed_32bit_full_ok : (topo.fullScanBlocks <= 65536))
        : true;
      var posBits = (typeof idx.pos_bits_needed === 'number' && isFinite(idx.pos_bits_needed))
        ? idx.pos_bits_needed
        : (cfg.N > 1 ? Math.ceil(Math.log2(cfg.N)) : 1);
      var topoPackFail = topoPackedReq && ((hsiApp && !hsiPackOk) || (hasFullScope && !fullPackOk));
      d1Status = topoPackFail ? 'fail' : (topoPackedReq ? 'pass' : 'info');
      var topoReidxDesc;
      var hsiHeadStr;
      if (topo.totalReindexIdx === 0) {
        topoReidxDesc = '无 Reindex 层 (HSI 不适用)';
        hsiHeadStr = 'HSI Reindex 不适用 (0 层)';
      } else if (hsiApp) {
        topoReidxDesc = '有界池 ' + fmtCompactInt(topo.hsiPoolBlocks) + ' 块, ' + topo.hsiBits + '-bit' + (topoPackedReq ? (hsiPackOk ? ' <=2^16' : ' >2^16!') : '');
        hsiHeadStr = 'HSI Reindex ' + fmtCompactInt(topo.hsiPoolBlocks) + ' 块 (' + topo.hsiBits + '-bit)';
      } else {
        topoReidxDesc = 'HSI=0 无界全量 (并入 Full)';
        hsiHeadStr = 'Unbounded Reindex (HSI=0 并入 Full)';
      }
      var fullHeadStr = hasFullScope
        ? ('Full ' + fmtCompactInt(topo.fullScanBlocks) + ' 块 (' + topo.fullBits + '-bit)')
        : 'Full 不适用 (0 层)';
      d1Val = hsiHeadStr + ' | ' + fullHeadStr + ' | 全局位 ' + posBits + '-bit';
      d1Detail = 'CSA2 (' + topo.scopeLabel + ') 含 ' + topo.fullRoleShort + ' 全量扫描层 (' +
        (hasFullScope
          ? ('Full-scan ' + fmtCompactInt(topo.fullScanBlocks) + ' 个 ' + topo.hsiBlockSize + '-tok 块, ' + topo.fullBits + '-bit' +
            (topoPackedReq ? (fullPackOk ? ' 满足 16-bit 打包' : ' 突破 2^16 打包上限!') : ' 全宽索引'))
          : '无活跃 Full 层') +
        ', Top-' + topo.indexTopk + '), ' + topo.reidxRoleShort + ' 重索引层 (' + topoReidxDesc + ') 及全局 token 位置 (' + posBits + '-bit)' +
        (topo.unexecutedStageNote ? (' [' + topo.unexecutedStageNote + ']') : '') + '.' +
        (topoPackedReq
          ? (topoPackFail ? ' 启用 packed_32bit_topk 时活跃扫描块号溢出 2^16.' : ' 全部活跃索引域块号均满足 32-bit 打包.')
          : ' 未启用 MSA2 32-bit 强打包限制.');
    } else if (cfg.sparse_enabled) {
      var spanEff = (cfg.hsi_pool > 0)
        ? Math.min(cfg.N / seqComp, cfg.hsi_pool)
        : (cfg.N / seqComp);
      var isPacked32 = Boolean(cfg.packed_32bit_topk);
      d1Status = idx.packed_32bit_ok ? 'pass' : (isPacked32 ? 'fail' : 'info');
      d1Val = fmtCompactInt(idx.blocks_total) + (isPacked32 ? ' / 65,536 块 (' : ' 候选块 (') + idx.idx_bits_needed + '-bit)';
      if (idx.blocks_total <= 65536) {
        d1Detail = '单块索引位宽 <= 16-bit, 可在 FP16 分数 + 16-bit ID 的单 32-bit 寄存器中完成高速 Packed TopK 排序.' + (cfg.B_k === 1 ? (' 注意: B_k=1 Token 级访存会触发 SSD 4 KiB 读放大 RAF=' + fmtNum(mem.ssd_raf, 2) + 'x.') : '');
      } else if (isPacked32) {
        d1Detail = '候选块数突破 2^16 上限, 触发 ' + idx.idx_bits_needed + '-bit ID 溢出! 建议启用两级分段 32-bit TopK 或将 B_k 提升至 >= ' + Math.ceil(spanEff / 65536) + '.' + (cfg.B_k === 1 ? (' 同时 B_k=1 导致 SSD 4 KiB 读放大达 ' + fmtNum(mem.ssd_raf, 2) + 'x.') : '');
      } else {
        d1Detail = '当前模式 (' + cfg.mode + ') 候选块数为 ' + fmtCompactInt(idx.blocks_total) + ' (' + idx.idx_bits_needed + '-bit 全宽索引, 未启用 32-bit 打包 TopK 硬约束).' + (cfg.B_k === 1 ? (' 注意: B_k=1 Token 级访存会触发 SSD 4 KiB 读放大 RAF=' + fmtNum(mem.ssd_raf, 2) + 'x.') : '');
      }
    } else if (swaOn) {
      var isPureSwa = cfg.swa_layer_ratio >= 0.999;
      d1Status = 'pass';
      d1Val = (isPureSwa ? '纯 SWA 滑窗' : ('混合 SWA ' + Math.round((cfg.swa_layer_ratio || 0) * 100) + '%')) + ' (W=' + fmtWindowShort(cfg.swa_window) + ', 零索引)';
      d1Detail = '滑窗层仅保留最近 W=' + fmtCompactInt(cfg.swa_window) + ' tokens, 无需 TopK 块排序与独立索引器; 滑窗 KV 恒定 ' + fmtNum(mem.kv_gib_swa_single || 0, 3) + ' GiB' +
        (isPureSwa ? ' (无 O(N) 增长).' : (', 其余 ' + Math.round((1 - (cfg.swa_layer_ratio || 0)) * 100) + '% 全注意层保留 O(N) 全局 KV (' + fmtNum(mem.kv_gib_global_single || 0, 2) + ' GiB).'));
    } else if (seqComp > 1) {
      d1Status = 'pass';
      d1Val = '序列压缩 ' + seqComp + 'x 免索引稠密 (' + fmtCompactInt(Math.ceil(cfg.N / seqComp)) + ' 记录)';
      d1Detail = '通过 ' + seqComp + ':1 序列压缩将全局 KV 压至 ' + fmtCompactInt(Math.ceil(cfg.N / seqComp)) + ' 条记录' + (locSwa > 0 ? (' + 局部 SWA ' + fmtCompactInt(locSwa) + ' tok') : '') + ', 免独立索引器与 TopK 溢出风险.';
    } else {
      d1Status = 'neutral';
      d1Val = '稠密模式 (无块索引)';
      d1Detail = '当前关闭稀疏注意力与滑窗压缩, 无需 TopK 块排序.';
    }

    // 2. Indexer Share & FLOP Conservation (CSA2 Full-scan/Reindex + H20 Indep-K vs Shared-K aware)
    var asymCapText = isFinite(pre.asymptotic_prefill_cap) ? (fmtNum(pre.asymptotic_prefill_cap, 1) + 'x') : '无界';
    var d2Status = !idx.active ? ((swaOn || seqComp > 1) ? 'pass' : 'neutral') : (pre.idx_share_pct >= 85 ? 'fail' : (pre.idx_share_pct >= 65 ? 'warn' : 'pass'));
    var d2Val = idx.active
      ? ('Prefill ' + fmtNum(pre.idx_share_pct, 1) + '% | Decode BW ' + fmtNum(idx.idx_bw_share_decode_pct, 1) + '%')
      : ((swaOn || seqComp > 1) ? ('零索引开销 | 加速上限 ' + asymCapText) : '独立索引器未启用');
    var d2Detail;
    if (idx.active) {
      d2Detail = '渐近 Prefill 加速上限 ' + asymCapText + ' (' + (topo ? '由 layer_topology 各层组 kv_compress 决定, 全局 C_idx 不生效' : ('C_idx=' + cfg.C_idx + 'x')) + '). Decode 索引 AI=' + fmtNum(idx.idx_decode_ai, 1) + ' FLOPs/B, 独立 K MMA 利用率 ' + fmtNum(idx.idx_mma_util * 100, 1) + '% (N_q*H_I=' + (cfg.N_q * cfg.H_I) + ').';
      if (topo) {
        if (!topo.isPartialDecStage) {
          d2Detail += ' CSA2 拓扑拆分: Prefill 仅跑 ' + topo.preRoleLabel + '; Decode 串行全栈 ' + topo.totalLayers + 'L ' + fmtLatencyMs(topo.fullBackboneSerialMs) +
            ' (' + topo.fullRoleDetail + (topo.totalReindexIdx > 0 ? (' + ' + topo.reidxRoleShort + ' Reindex') : '') +
            ', 索引相对旧 16H Reindex ' + fmtNum(topo.fullVsLegacy16x, 0) + 'x) vs 串行仅 Decoder ' + topo.decLayers + 'L ' + fmtLatencyMs(topo.decOnlySerialMs) +
            ' (' + fmtNum(topo.decVsLegacy16x, 0) + 'x)' +
            (cfg.lookahead_layers > 0 && topo.hiddenIdxMs > 1e-6
              ? ('; ' + cfg.lookahead_layers + 'L 前瞻后全栈增量 ' + fmtLatencyMs(topo.fullBackboneLookaheadMs) + ' (已隐藏 ' + fmtLatencyMs(topo.hiddenIdxMs) + ')')
              : '') + '.';
        } else {
          d2Detail += ' CSA2 子阶段评估: Prefill 跑 ' + topo.preRoleLabel + '; Decode 串行 ' + topo.scopeLabel + ' ' + fmtLatencyMs(topo.fullBackboneSerialMs) +
            ' (' + topo.fullRoleDetail + (topo.totalReindexIdx > 0 ? (' + ' + topo.reidxRoleShort + ' Reindex') : '') +
            (topo.decOnlyEvaluated && topo.decVsLegacy16x !== null ? (', 索引相对旧 16H Reindex ' + fmtNum(topo.decVsLegacy16x, 0) + 'x') : '') +
            ')' +
            (topo.unexecutedStageNote ? (' | ' + topo.unexecutedStageNote) : '') +
            (cfg.lookahead_layers > 0 && topo.hiddenIdxMs > 1e-6
              ? ('; ' + cfg.lookahead_layers + 'L 前瞻后增量 ' + fmtLatencyMs(topo.fullBackboneLookaheadMs) + ' (已隐藏 ' + fmtLatencyMs(topo.hiddenIdxMs) + ')')
              : '') + '.';
        }
      }
      if (sharedKInfo) {
        d2Detail += ' B=' + cfg.B + ' 独立 K 不可跨请求堆叠 MMA 行' +
          (sharedKInfo.indepLayerUs !== null ? (' (' + fmtNum(sharedKInfo.indepLayerUs, 1) + ' us/L)') : '') +
          '; 仅共享前缀 K 或投机 N_q=' + cfg.B + ' 时 (B*N_q*H_I=' + sharedKInfo.sharedRows + ', MMA ' + fmtNum(sharedKInfo.sharedUtil * 100, 1) + '%) 索引可提速 ' + fmtNum(sharedKInfo.gainX, 2) + 'x' +
          (sharedKInfo.sharedLayerUs !== null ? (' 至 ' + fmtNum(sharedKInfo.sharedLayerUs, 1) + ' us/L') : '') + '.';
      }
    } else if (swaOn || seqComp > 1) {
      d2Detail = '免索引器设计消除额外 O(N^2) 索引算力与显存开销; 当前 Prefill 加速 ' + fmtPrefillSpeedup(pre.speedup_vs_dense_flops, 1) + ' (渐近上限 ' + asymCapText + ').';
    } else {
      d2Detail = '未启用独立稀疏索引器 (无额外 O(N^2) 索引计算与显存开销).';
    }

    // 3. Lookahead Hiding Margin vs moe_window_us (3-state: sync_disabled | no_lookahead_layers | hidden | spill)
    var parActLa = (cfg.tp_size * cfg.cp_size > 1 && r.inference_parallel && r.inference_parallel.active)
      ? r.inference_parallel.active
      : null;
    var laObj = idx.lookahead_active || (parActLa && parActLa.lookahead) || idx.lookahead_single || null;
    var isParLa = Boolean(idx.lookahead_source === 'parallel_active' || parActLa);
    var laHidden = (laObj && typeof laObj.hidden === 'boolean')
      ? laObj.hidden
      : (parActLa && typeof parActLa.idx_lookahead_ok === 'boolean' ? parActLa.idx_lookahead_ok : Boolean(idx.lookahead_hidden));
    var laState = resolveLookaheadState(cfg, laObj, laHidden);
    var laWindowUs = (laObj && typeof laObj.window_us === 'number' && isFinite(laObj.window_us))
      ? laObj.window_us
      : idx.lookahead_window_us;
    var laPendingUs = (laObj && typeof laObj.max_pending_us === 'number' && isFinite(laObj.max_pending_us))
      ? laObj.max_pending_us
      : ((laObj && typeof laObj.pending_per_layer_us === 'number' && isFinite(laObj.pending_per_layer_us))
        ? laObj.pending_per_layer_us
        : idx.lookahead_total_per_layer_us);
    var laMarginX = (laObj && typeof laObj.margin_x === 'number' && isFinite(laObj.margin_x))
      ? laObj.margin_x
      : (laPendingUs > 1e-9 ? (laWindowUs / laPendingUs) : idx.lookahead_margin_x);
    var actSsd3 = getActiveSsdView(r, ssd);
    var laFetchUs = (laObj && typeof laObj.t_fetch_layer_us === 'number' && isFinite(laObj.t_fetch_layer_us))
      ? laObj.t_fetch_layer_us
      : ((laObj && typeof laObj.fetch_per_layer_us === 'number' && isFinite(laObj.fetch_per_layer_us))
        ? laObj.fetch_per_layer_us
        : actSsd3.tFetchUs);
    var laTopkUs = (laObj && typeof laObj.t_topk_comm_us === 'number' && isFinite(laObj.t_topk_comm_us))
      ? laObj.t_topk_comm_us
      : ((laObj && typeof laObj.topk_comm_us === 'number' && isFinite(laObj.topk_comm_us))
        ? laObj.topk_comm_us
        : (parActLa ? (Number(parActLa.idx_comm_topk_us) || 0) : 0));
    var laFrontBlockUs = (laObj && typeof laObj.front_block_ms === 'number' && isFinite(laObj.front_block_ms))
      ? (laObj.front_block_ms * 1000.0)
      : (r.fwd_decode.t_idx_ms * 1000.0);
    var laScopeTag = isParLa ? (' [并行 TP' + cfg.tp_size + 'xCP' + cfg.cp_size + ']') : ' [单卡]';

    var d3Status;
    var d3Val;
    var d3Detail;
    if (!idx.active && !ssd.offloadOn) {
      d3Status = 'neutral';
      d3Val = cfg.lookahead_layers > 0 ? ('无需隐藏 (无索引/无卸载)' + laScopeTag) : ('同步串行 (0 层前瞻)' + laScopeTag);
      d3Detail = '当前未开启独立索引器与 SSD 卸载, 无异步前瞻待隐藏负载' + laScopeTag + '.';
    } else if (laState === 'sync_disabled') {
      d3Status = 'warn';
      d3Val = '同步串行 (0 层前瞻)' + laScopeTag;
      d3Detail = '未开启前瞻隐藏, Decode 索引器耗时 ' + fmtLatencyMs(r.fwd_decode.t_idx_ms) + (ssd.offloadOn ? (' + 预取 ' + fmtNum(laFetchUs, 1) + ' us/L') : '') + ' 全部串行叠加在关键路径上' + laScopeTag + '.';
    } else if (laState === 'no_lookahead_layers') {
      var lDecLa = (r.meta && typeof r.meta.L_global_dec === 'number' && r.meta.L_global_dec > 0) ? r.meta.L_global_dec : cfg.L;
      d3Status = 'info';
      d3Val = '无后续前瞻层 (L=' + lDecLa + ' <= m=' + cfg.lookahead_layers + ')' + laScopeTag;
      d3Detail = '当前活跃层数 L=' + lDecLa + ' 不超过前瞻深度 m=' + cfg.lookahead_layers + ', 全部为无前驱前置层 (前置阻塞 ' + fmtNum(laFrontBlockUs, 2) + ' us 保留在关键路径), 无后续层可隐藏且不构成前瞻窗口溢出' + laScopeTag + '.';
    } else if (laState === 'hidden') {
      d3Status = 'pass';
      d3Val = fmtNum(laPendingUs, 1) + ' us vs ' + fmtNum(laWindowUs, 0) + ' us (' + fmtNum(laMarginX, 2) + 'x)' + laScopeTag;
      d3Detail = '提前 ' + cfg.lookahead_layers + ' 层异步调度成功隐藏索引' + (laTopkUs > 0.01 ? (' + TopK 归并 ' + fmtNum(laTopkUs, 1) + ' us') : '') + '与 NVMe+PCIe 预取 (' + fmtNum(laFetchUs, 1) + ' us/L), 非首 ' + cfg.lookahead_layers + ' 层关键路径零暴露' + laScopeTag + '.';
    } else {
      d3Status = 'fail';
      d3Val = fmtNum(laPendingUs, 1) + ' us vs ' + fmtNum(laWindowUs, 0) + ' us (' + fmtNum(laMarginX, 2) + 'x)' + laScopeTag;
      d3Detail = '单层待隐藏耗时 (' + fmtNum(laPendingUs, 1) + ' us, 含 Fetch ' + fmtNum(laFetchUs, 1) + ' us' + (laTopkUs > 0.01 ? (', TopK ' + fmtNum(laTopkUs, 1) + ' us') : '') + ') 超出前瞻窗口 (' + fmtNum(laWindowUs, 0) + ' us), 直接暴露至 Decode 关键路径' + laScopeTag + '.';
    }

    // 4. HSI Bounded Pool, Sequence Compression & Cross-Layer Reuse
    var hasReuse = Boolean(topo) || cfg.hsi_pool > 0 || cfg.cross_layer_kv_share < 0.99 || cfg.cross_layer_idx_reuse > 0.01 || cfg.ced_prefill_ratio < 0.99 || seqComp > 1;
    var d4Status = hasReuse ? 'pass' : 'info';
    var globalBpt = (typeof mem.bytes_per_tok_global === 'number' && isFinite(mem.bytes_per_tok_global))
      ? mem.bytes_per_tok_global
      : (typeof mem.bytes_per_tok_model_full === 'number' ? mem.bytes_per_tok_model_full : mem.bytes_per_tok_model);
    var hsiPoolDisp = (cfg.hsi_pool > 0) ? ('HSI ' + fmtWindowShort(cfg.hsi_pool)) : 'Full Scan (HSI=0)';
    var lKvEffDisp = (r.meta && typeof r.meta.L_global_kv === 'number' && isFinite(r.meta.L_global_kv))
      ? fmtNum(r.meta.L_global_kv, 2)
      : '2.50';
    var bptDisp4 = (globalBpt < 1000 ? fmtNum(globalBpt, 1) : Math.round(globalBpt)) + ' B/tok';
    var d4Val;
    var d4Detail;
    if (topo && !idx.active) {
      d4Val = '内置索引器已关闭 (HSI 裁剪停用) | ' + bptDisp4;
      d4Detail = '分层拓扑 (' + topo.scopeLabel + ') 当前已关闭内置索引器, 停用 Full/Reindex 角色与 HSI 候选池裁剪' +
        (topo.unexecutedStageNote ? (' (' + topo.unexecutedStageNote + ')') : '') +
        '. 唯一 KV 有效层 L_eff=' + lKvEffDisp + ', 局部 SWA ' + fmtCompactInt(locSwa) + ' tok.';
    } else if (topo) {
      var topoHsiSummary = topo.totalReindexIdx > 0
        ? (hsiPoolDisp + ' (' + topo.reidxRoleShort + ')')
        : '无 Reindex 层 (HSI 不适用)';
      d4Val = 'Full ' + topo.fullRoleShort + ' + ' + topoHsiSummary + ' | ' + bptDisp4;
      d4Detail = 'CSA2 混合拓扑 (' + topo.scopeLabel + '): ' + topo.fullRoleDetail + ' 为 O(N) 全扫; ' +
        (topo.totalReindexIdx > 0
          ? (topo.reidxRoleShort + ' Reindex 层' + (cfg.hsi_pool > 0 ? ('锁定在 HSI ' + fmtWindowShort(cfg.hsi_pool) + ' 有界池内') : '因 HSI=0 退化为 O(N) 全历史扫描'))
          : '当前阶段无 Reindex 层 (HSI 候选池不适用)') +
        (topo.unexecutedStageNote ? ('; ' + topo.unexecutedStageNote) : '') +
        '. 唯一 KV 有效层 L_eff=' + lKvEffDisp + ', 局部 SWA ' + fmtCompactInt(locSwa) + ' tok.';
    } else {
      d4Val = (cfg.hsi_pool > 0 ? ('HSI ' + fmtWindowShort(cfg.hsi_pool)) : (seqComp > 1 ? ('序列压缩 ' + seqComp + 'x') : '全量扫描')) +
        ' | ' + bptDisp4;
      d4Detail = '跨层 KV 唯一比 ' + fmtNum(cfg.cross_layer_kv_share * 100, 1) + '%, 索引复用 ' + fmtNum(cfg.cross_layer_idx_reuse * 100, 0) + '%, CED Prefill 比例 ' + fmtNum(cfg.ced_prefill_ratio * 100, 0) + '%' +
        (seqComp > 1 ? (', 序列压缩 ' + seqComp + 'x') : '') +
        (locSwa > 0 ? (', 局部残差 SWA ' + fmtCompactInt(locSwa) + ' tok') : '') + '. ' +
        (cfg.hsi_pool > 0 ? 'HSI 有界池将重索引层搜索限定在 O(1) 常数空间 (长期历史 KV 仍按唯一层存储).' : '如需进一步压低 1M 显存与索引延迟, 可启用 16K HSI, 序列压缩或跨层复用.');
    }

    // 5. VO-RoPE vs Rotary-Free Numerical Stability (guard d_R=0 & qualify conditional model!)
    var drVal4 = Number(cfg.d_R) || 0;
    var voEff4 = Boolean(vo && vo.enabled && drVal4 > 0);
    var voContradict4 = Boolean((vo && vo.requested && !voEff4) || (cfg.vo_rope && drVal4 <= 0));
    var d5Status = voEff4 ? (r.meta.effective_fwd_prec !== 'BF16' ? 'fail' : 'warn') : (voContradict4 ? 'warn' : 'pass');
    var d5Val = voEff4
      ? ('FP8@1e3=' + fmtNum(vo.fp8_err_at_1e3_pct, 0) + '% | BF16=' + fmtNum(vo.bf16_err_at_1e3_pct, 1) + '%')
      : (voContradict4
        ? ('d_R=0 旋转项失效 | FP8 ' + fmtNum(vo.fp8_err_at_1e3_pct, 2) + '%')
        : ('FP8 ' + fmtNum(vo.fp8_err_at_1e3_pct, 2) + '% | BF16 ' + fmtNum(vo.bf16_err_at_1e3_pct, 3) + '%'));
    var d5Detail = voEff4
      ? ('开启 VO-RoPE (d_R=' + drVal4 + ') 在一阶近似模型 kappa*u*rho 下误差随离群通道比 rho_ch 线性放大 (rho_ch=10^4 时 BF16 估算达 ' + fmtNum(vo.bf16_err_at_1e4_pct, 0) + '%, 实际误差受相位, 通道比与支持集影响, 慎用于 FP8/FP4).')
      : (voContradict4
        ? (vo.contradiction_note || '当前 d_R=0 无旋转通道, VO-RoPE 旋转项不生效 (误差按无旋转基线估算).')
        : '采用无旋转值向量 (NoPE-V), 一阶近似模型不含离群通道逆旋转放大项 (实际数值误差仍受相位与局部支持集影响, 见 MSA2 原文 p.41).');

    // 6. TP vs CP Distributed KV Scaling (clearly separate active TPxCP vs CP-only reference!)
    var parAct4 = (cfg.tp_size * cfg.cp_size > 1 && r.inference_parallel && r.inference_parallel.active)
      ? r.inference_parallel.active
      : null;
    var activeKvGib4 = getActivePerGpuKvGib(r);
    var d6Status = 'pass';
    if (mem.tp_replication_overhead_pct >= 200 && !hw.has_nvlink) d6Status = 'fail';
    else if (mem.tp_replication_overhead_pct > 0) d6Status = 'warn';
    var d6Val = (cfg.tp_size > 1 && cfg.cp_size > 1 && parAct4)
      ? ('TP' + cfg.tp_size + 'xCP' + cfg.cp_size + ' (' + fmtNum(activeKvGib4, 2) + ' GiB/卡) | 纯CP=' + cfg.cp_size + '参考 ' + fmtNum(mem.cp_per_gpu_kv_gib, 2) + 'G')
      : ('TP=' + cfg.tp_size + ' (+' + fmtNum(mem.tp_replication_overhead_pct, 0) + '%) | CP=' + cfg.cp_size + ' (' + fmtNum(mem.cp_per_gpu_kv_gib, 2) + ' GiB' + (ssd.offloadOn ? ' HBM' : '') + '/卡)');
    var d6Detail = '集群 TP ' + (ssd.offloadOn ? '逻辑总 KV ' : '总 KV ') + fmtNum(mem.tp_cluster_kv_gib, 2) + ' GiB (主KV复制 ' + fmtNum(mem.tp_main_rep, 1) + 'x, 索引复制 ' + fmtNum(mem.tp_idx_rep, 1) + 'x)' +
      ((cfg.tp_size > 1 && cfg.cp_size > 1 && parAct4) ? ('; 当前 TP' + cfg.tp_size + 'xCP' + cfg.cp_size + ' 单卡实占 ' + fmtNum(activeKvGib4, 2) + ' GiB (纯 CP 对照为 TP=1 下的 ' + fmtNum(mem.cp_per_gpu_kv_gib, 2) + ' GiB). ') : '. ') +
      (hw.has_nvlink ? ('互联: ' + hw.interconnect + '.') : '当前芯片无 NVLink, 长上下文严禁使用重型 TP, 推荐 CP 线性切分.');

    // 7. MFlashKV HBM Residency & SSD Offload Breakdown (Backing vs Cold-Only & 0 MB Counterfactual)
    var policyCap4 = (typeof mem.vram_policy_cap_gib === 'number' && isFinite(mem.vram_policy_cap_gib))
      ? mem.vram_policy_cap_gib
      : (hw.vram_gb * 0.85);
    var d7Status;
    var d7Val;
    var d7Detail;
    if (ssd.offloadOn) {
      var actSsd4 = getActiveSsdView(r, ssd);
      var perCardSuffix4 = actSsd4.isPar ? '/卡' : '';
      d7Status = activeKvGib4 > policyCap4
        ? 'fail'
        : ((mem.ssd_raf > 1.25 || laState === 'spill') ? 'warn' : 'pass');
      d7Val = (actSsd4.isPar ? '每卡 HBM ' : 'HBM ') + fmtNum(actSsd4.activeKvGib, 2) + ' GiB | ' + (actSsd4.isPar ? '每卡 SSD 备份 ' : 'SSD 备份 ') + fmtNum(actSsd4.ssdBinGib, 2) + ' GiB (纯冷 ' + fmtNum(actSsd4.ssdColdGib, 2) + ' GiB)';
      var lResEnd7 = Math.max(0, ssd.lRes - 1);
      var hitNote = (ssd.effLruHit < cfg.lru_hit_rate - 0.005)
        ? ('有效命中 ' + fmtNum(ssd.effLruHit * 100, 1) + '% 物理封顶, 设定 ' + fmtNum(cfg.lru_hit_rate * 100, 1) + '%')
        : ('h=' + fmtNum(ssd.effLruHit * 100, 1) + '%');
      d7Detail = (actSsd4.isPar ? ('每卡驻留拆解 (TP' + actSsd4.tp + 'xCP' + actSsd4.cp + (actSsd4.peakRankNote ? (', ' + actSsd4.peakRankNote) : '') + '): ') : '驻留拆解: ') +
        'L0..L' + lResEnd7 + ' 主 KV ' + fmtNum(actSsd4.l01Gib, 2) + ' + Idx ' + fmtNum(actSsd4.idxGib, 2) + ' + Hot LRU ' + fmtNum(actSsd4.lruGib, 2) +
        (actSsd4.swaGib > 0.001 ? (' + SWA ' + fmtNum(actSsd4.swaGib, 2)) : '') +
        ' GiB (' + (actSsd4.isPar ? '每卡逻辑 ' : '逻辑 ') + fmtNum(actSsd4.fullLogGib, 2) + ' GiB, ' + fmtNum(ssd.cutRatio, 2) + 'x 压缩, Q_hot=' + fmtCompactInt(ssd.qHot) + ', ' + hitNote + '); ' +
        (actSsd4.isPar ? '每卡 SSD 备份 ' : 'SSD 备份 ') + ssd.lOff + ' 层 ' + fmtNum(actSsd4.ssdBinGib, 2) + ' GiB (含 Hot LRU 镜像, 纯冷数据 ' + fmtNum(actSsd4.ssdColdGib, 2) + ' GiB); ' +
        'Fetch ' + fmtNum(actSsd4.tFetchUs, 1) + ' us/L (NVMe ' + fmtNum(actSsd4.nvmeLatUs, 0) + ' + DMA ' + fmtNum(actSsd4.pcieLayerUs, 1) + ' us, ' + fmtNum(actSsd4.pcieActualMb, 2) + ' MB/step' + perCardSuffix4 + ')' +
        (ssd.dwpd !== null ? (' | DWPD@100K=' + fmtNum(ssd.dwpd, 2)) : '') + '.';
    } else {
      var overPol4 = activeKvGib4 > policyCap4;
      var overBud4 = activeKvGib4 > mem.vram_kv_budget_gib;
      d7Status = overPol4 ? 'fail' : (overBud4 ? 'warn' : 'info');
      d7Val = (overPol4 ? '未卸载 (超 85% 线) ' : '未卸载 ') + fmtNum(activeKvGib4, 2) + ' GiB' + (parAct4 ? '/卡' : '') + ' | 实际 PCIe 0 MB';
      var cfNote4 = '若开启卸载: 单卡 HBM 可压至 ' + fmtNum(ssd.resSingle * ssd.B, 2) + ' GiB' +
        (ssd.pcieIfOffMb > 0 ? (', 预计冷读 ' + fmtNum(ssd.pcieIfOffMb, 2) + ' MB / ' + fmtLatencyMs(ssd.pcieIfOffMs)) : '') +
        (ssd.dwpdIfOff !== null ? (', DWPD@100K=' + fmtNum(ssd.dwpdIfOff, 2)) : '') + '.';
      d7Detail = (overPol4
        ? ('未启用 MFlashKV 卸载, 实际 PCIe 传输 0 MB (当前单卡 KV 超出 85% 策略线 ' + fmtNum(policyCap4, 1) + ' GiB, 预算 ' + fmtNum(mem.vram_kv_budget_gib, 0) + ' GiB, 无法 HBM 驻留). ')
        : (overBud4
          ? ('未启用 MFlashKV 卸载, 实际 PCIe 传输 0 MB (当前单卡 KV 超出 ' + fmtNum(mem.vram_kv_budget_gib, 0) + ' GiB 预算, 85% 策略线 ' + fmtNum(policyCap4, 1) + ' GiB). ')
          : ('全量 KV 位于生效 HBM 墙内, 实际 PCIe 传输 0 MB (预算 ' + fmtNum(mem.vram_kv_budget_gib, 0) + ' GiB, 85% 策略线 ' + fmtNum(policyCap4, 1) + ' GiB). '))) + cfNote4;
    }

    var cards = [
      { title: '1. 32-bit Packed TopK 2^16 边界', status: d1Status, val: d1Val, detail: d1Detail },
      { title: '2. 索引器占比与 FLOP 守恒', status: d2Status, val: d2Val, detail: d2Detail },
      { title: '3. 前瞻异步隐藏窗口 Margin', status: d3Status, val: d3Val, detail: d3Detail },
      { title: '4. HSI 有界池与跨层复用', status: d4Status, val: d4Val, detail: d4Detail },
      { title: '5. VO-RoPE vs 无旋转数值稳定', status: d5Status, val: d5Val, detail: d5Detail },
      { title: '6. TP 复制惩罚 vs CP 线性切分', status: d6Status, val: d6Val, detail: d6Detail },
      { title: '7. MFlashKV 显存驻留与 SSD 卸载拆解', status: d7Status, val: d7Val, detail: d7Detail }
    ];

    var html = [];
    for (var i = 0; i < cards.length; i++) {
      var c = cards[i];
      var sc = statusClass(c.status);
      html.push(
        '<article class="diag-card">' +
          '<div class="diag-header">' +
            '<span class="diag-title">' + mathHtml(c.title) + '</span>' +
            '<span class="badge ' + sc + '">' + statusLabelCn(c.status) + '</span>' +
          '</div>' +
          '<div class="diag-value">' + mathHtml(c.val) + '</div>' +
          '<p class="diag-detail">' + mathHtml(c.detail) + '</p>' +
        '</article>'
      );
    }
    box.innerHTML = html.join('');
  }

  // =========================================================================
  // Tab 5: Inference TP/CP Parallelism & Scale-Up vs PCIe-Only Workbench
  // =========================================================================
  function renderTabParallel(r) {
    syncParallelControlBar(r);

    var banner = $('parallel-verdict-banner');
    var cardSu = $('parallel-card-scaleup');
    var cardPc = $('parallel-card-pcie');
    var ip = r.inference_parallel;
    var suc = r.scale_up_compare;

    if (!ip || !suc) {
      if (banner) {
        banner.innerHTML =
          '<div class="banner-main">' +
            '<span class="banner-kicker">Inference Parallelism &amp; Scale-Up Link</span>' +
            '<span class="banner-text">当前计算引擎未返回并行仿真数据 (inference_parallel / scale_up_compare).</span>' +
          '</div>';
      }
      if (cardSu) cardSu.innerHTML = '';
      if (cardPc) cardPc.innerHTML = '';
      return;
    }

    var evalPt = ip.eval_point || ip.active || {};
    var activePair = suc.active_pair || suc.cp_pair || suc.tp_pair || {};
    var deltas = activePair.deltas || {};
    var effSu = Boolean(ip.effective_has_scale_up);
    var topoInvalidPar = isTopologyInvalidResult(r);

    if (banner) {
      var hwLinkDesc = r.hw.has_nvlink
        ? ((r.hw.scale_up_proto || 'Scale-Up') + ' ' + fmtNum(r.hw.nvlink_gbs, 0) + ' GB/s 双向')
        : ('无 Scale-Up (仅 PCIe ' + fmtNum(r.hw.pcie_gbs, 0) + ' GB/s 单向)');
      var textParts = [];
      if (topoInvalidPar) {
        textParts.push('[不可部署: layer_topology 校验失败, 以下并行结果仅为诊断预览]');
      }
      textParts.push('硬件真实互联: ' + hwLinkDesc);
      textParts.push('仿真模式: ' + scaleUpModeLabel(ip.scale_up_mode));
      if (suc.is_reference_p) {
        textParts.push('当前单卡 1x -> 对比视图与策略矩阵按 P=' + suc.compare_world_size + ' 卡 (TP=' + suc.compare_tp + ', CP=' + suc.compare_cp + ') 仿真, 点击上方预设可切换');
      } else {
        textParts.push('当前并行: TP=' + ip.tp_size + ' x CP=' + ip.cp_size + ' (P=' + ip.world_size + ', ' + cpSchemeLabel(ip.cp_scheme) + ')');
      }
      if (deltas.verdict) {
        textParts.push(deltas.verdict);
      } else if (evalPt.verdict_note) {
        textParts.push(evalPt.verdict_note);
      }

      var recObj = ip.recommended_strategy;
      var recBranch = null;
      var recLabel = '';
      if (typeof recObj === 'string') {
        recLabel = recObj;
      } else if (recObj && typeof recObj === 'object') {
        recBranch = recObj.active || (effSu ? recObj.with_scale_up : recObj.without_scale_up) || recObj;
        recLabel = recBranch && recBranch.label ? String(recBranch.label) : '';
      }

      var recStatusVal = recBranch ? String(recBranch.status || recBranch.feasible_status || '').toLowerCase() : '';
      var recAllFail = Boolean(topoInvalidPar || (recBranch && (recBranch.feasible === false || !recBranch.id || recStatusVal === 'fail')));
      var recWarnOnly = !recAllFail && (recStatusVal === 'warn');

      // Surface non-parallel hard constraint failures (especially C7 storage RAF/Fetch) next to parallel recommendation
      var cListPar = Array.isArray(r.constraints_check) ? r.constraints_check : [];
      var c7Constraint = null;
      var otherFailTags = [];
      for (var cpIdx = 0; cpIdx < cListPar.length; cpIdx++) {
        var ccItem = cListPar[cpIdx];
        if (!ccItem) continue;
        if (ccItem.id === 'c7_storage_io') c7Constraint = ccItem;
        if (String(ccItem.status || '').toLowerCase() === 'fail' && ccItem.id !== 'c1_vram') {
          otherFailTags.push('C' + ccItem.index + ' ' + (ccItem.short_name || ccItem.id));
        }
      }
      var hasStorageC7Fail = Boolean(
        (recBranch && recBranch.storage_c7_fail) ||
        (evalPt && evalPt.storage_c7_fail) ||
        (r.cfg && r.cfg.ssd_offload && c7Constraint && String(c7Constraint.status || '').toLowerCase() === 'fail' && !(evalPt && evalPt.pcie_comm_overload_fail))
      );
      var blockingConstraints = (recBranch && Array.isArray(recBranch.blocking_constraints) && recBranch.blocking_constraints.length > 0)
        ? recBranch.blocking_constraints
        : ((evalPt && Array.isArray(evalPt.blocking_constraints) && evalPt.blocking_constraints.length > 0)
          ? evalPt.blocking_constraints
          : (hasStorageC7Fail ? ['C7 存储/SSD'] : []));
      var hasNonParBlock = !topoInvalidPar && !recAllFail && (
        hasStorageC7Fail ||
        (recBranch && recBranch.deployment_pass === false) ||
        blockingConstraints.length > 0
      );

      var st = (recAllFail || hasStorageC7Fail)
        ? 'fail'
        : (hasNonParBlock ? 'warn' : String(evalPt.feasible_status || 'info').toLowerCase());
      banner.style.borderLeftColor = st === 'fail'
        ? 'var(--color-fail)'
        : (st === 'warn' ? 'var(--color-warn)' : 'var(--color-pass)');

      if (recAllFail && !topoInvalidPar && recBranch) {
        var minPureCp = recBranch.min_pure_cp_needed || recBranch.min_cp_needed || null;
        var vramFallbackTxt = (recBranch.vram_feasible_fallback && recBranch.vram_feasible_fallback.label)
          ? (' [容量可行但策略失败备选: ' + recBranch.vram_feasible_fallback.label + ']')
          : '';
        if (Array.isArray(recBranch.fail_reasons) && recBranch.fail_reasons.length > 0) {
          textParts.push('无可行并行方案 (' + recBranch.fail_reasons.join('; ') + ')' +
            (minPureCp ? (', 估算需纯 CP >= ' + minPureCp) : '') + vramFallbackTxt);
        } else if (recBranch.reason) {
          textParts.push('无可行并行方案: ' + recBranch.reason + vramFallbackTxt);
        } else if (typeof recBranch.min_vram_deficit_gib === 'number' && isFinite(recBranch.min_vram_deficit_gib)) {
          textParts.push('无可行并行方案: 最低单卡 KV 仍超限 ' + fmtNum(recBranch.min_vram_deficit_gib, 1) + ' GiB' +
            (minPureCp ? (', 需纯 CP >= ' + minPureCp) : '') + vramFallbackTxt);
        }
      } else if (hasNonParBlock) {
        var blockSummary = blockingConstraints.length > 0
          ? blockingConstraints.join(', ')
          : (hasStorageC7Fail ? ('C7 存储 FAIL (' + (c7Constraint ? c7Constraint.actual_str : 'SSD/RAF 超限') + ')') : otherFailTags.join(', '));
        textParts.push('注意: 并行布局通过, 但非并行硬约束未通过 (' + blockSummary + '), 当前配置不可直接部署');
      }

      var bTags = [];
      bTags.push('<span class="badge ' + (effSu ? 'status-info' : 'status-warn') + '">' + (effSu ? '当前有效: Scale-Up' : '当前有效: PCIe-Only') + '</span>');
      if (topoInvalidPar) {
        bTags.push('<span class="badge status-fail">层表校验失败 (不可推荐)</span>');
      } else if (recAllFail) {
        var failRecTitle = (recBranch && recBranch.reason) ? (' title="' + escapeHtml(plainText(recBranch.reason)) + '"') : '';
        bTags.push('<span class="badge status-fail"' + failRecTitle + '>无可行方案 (全部超限)</span>');
      } else if (recLabel) {
        var recBadgeCls = recWarnOnly ? 'status-warn' : 'status-pass';
        var recPrefix = hasNonParBlock
          ? (recWarnOnly ? '受限并行推荐: ' : '并行推荐: ')
          : (recWarnOnly ? '受限推荐: ' : '推荐: ');
        var recWorld = (recBranch && (recBranch.world_size || (recBranch.tp && recBranch.cp ? recBranch.tp * recBranch.cp : null)));
        var recWorldTag = recWorld ? (' [' + recWorld + '卡]') : '';
        var recTitle = (recBranch && recBranch.reason) ? (' title="' + escapeHtml(plainText(recBranch.reason)) + '"') : '';
        bTags.push('<span class="badge ' + recBadgeCls + '"' + recTitle + '>' + recPrefix + escapeHtml(recLabel + recWorldTag) + '</span>');
      }
      if (hasStorageC7Fail && !topoInvalidPar) {
        var c7FailTip = (c7Constraint && c7Constraint.actual_str) ? (' title="' + escapeHtml(plainText(c7Constraint.actual_str)) + '"') : '';
        bTags.push('<span class="badge status-fail"' + c7FailTip + '>存储 C7 FAIL (部署受阻)</span>');
      } else if (hasNonParBlock && blockingConstraints.length > 0) {
        bTags.push('<span class="badge status-fail">非并行约束 FAIL: ' + escapeHtml(blockingConstraints.join('/')) + '</span>');
      }
      if (topoInvalidPar) {
        bTags.push('<span class="badge status-fail">诊断预览</span>');
      } else if (evalPt.feasible_label || evalPt.feasible_status) {
        bTags.push('<span class="badge ' + statusClass(evalPt.feasible_status) + '">' + escapeHtml(evalPt.feasible_label || statusLabelCn(evalPt.feasible_status)) + '</span>');
      }

      banner.innerHTML =
        '<div class="banner-main">' +
          '<span class="banner-kicker">Inference Parallelism &amp; Scale-Up Link</span>' +
          '<span class="banner-text">' + mathHtml(textParts.join(' | ')) + '</span>' +
        '</div>' +
        '<div class="banner-tags">' + bTags.join('') + '</div>';
    }

    renderParallelCompareCard(cardSu, activePair.with_scale_up, true, effSu, r, suc);
    renderParallelCompareCard(cardPc, activePair.without_scale_up, false, !effSu, r, suc);
    renderParallelStrategyTable(r, ip, effSu);
    syncParallelLensDom();
    renderCommWallSummary(r);
    renderTabTrainParallel(r);
    renderTabPdComm(r);
  }

  function syncParallelLensDom() {
    var lens = state.parallelLens || 'inference';
    var btns = document.querySelectorAll('[data-par-lens]');
    for (var i = 0; i < btns.length; i++) {
      var l = btns[i].getAttribute('data-par-lens') || 'inference';
      var isAct = (l === lens);
      btns[i].classList.toggle('active', isAct);
      btns[i].setAttribute('aria-pressed', isAct ? 'true' : 'false');
    }
    var paneInf = $('par-lens-inference');
    var paneTr = $('par-lens-training');
    var panePd = $('par-lens-pd-comm');
    if (paneInf) paneInf.classList.toggle('hidden', lens !== 'inference');
    if (paneTr) paneTr.classList.toggle('hidden', lens !== 'training');
    if (panePd) panePd.classList.toggle('hidden', lens !== 'pd_comm');
  }

  function switchParallelLens(lens) {
    var norm = String(lens || 'inference').toLowerCase();
    if (norm !== 'inference' && norm !== 'training' && norm !== 'pd_comm') {
      norm = 'inference';
    }
    state.parallelLens = norm;
    if (norm === 'training') {
      state.parallelChartMode = 'train_bwd';
    } else if (norm === 'pd_comm') {
      state.parallelChartMode = 'pd_disagg';
    } else if (state.parallelChartMode !== 'decode' && state.parallelChartMode !== 'prefill') {
      state.parallelChartMode = 'decode';
    }
    syncParallelLensDom();
    if (state.lastResult) {
      syncParallelControlBar(state.lastResult);
      renderCommWallSummary(state.lastResult);
    }
    renderCharts();
  }

  function renderCommWallSummary(r) {
    var el = $('par-comm-wall-summary');
    if (!el || !r) return;
    var list = Array.isArray(r.comm_constraints) ? r.comm_constraints : [];
    var nPass = 0;
    var nWarn = 0;
    var nFail = 0;
    for (var i = 0; i < list.length; i++) {
      var st = String((list[i] && list[i].status) || '').toLowerCase();
      if (st === 'pass') nPass++;
      else if (st === 'warn') nWarn++;
      else if (st === 'fail') nFail++;
    }
    var overallCls = nFail > 0 ? 'status-fail' : (nWarn > 0 ? 'status-warn' : 'status-pass');
    var fabricLabel = 'Scale-Up';
    var fabricCls = 'status-info';
    var lens = state.parallelLens || 'inference';
    if (lens === 'training' && r.training_parallel && r.training_parallel.eval_point) {
      var tPt = r.training_parallel.eval_point;
      var fMode = String(tPt.fabric_mode || '').toLowerCase();
      var lLbl = String(tPt.link_label || '');
      if (fMode === 'pcie_only' || (!r.hw.has_nvlink && !tPt.crosses_scale_up_domain && /pcie/i.test(lLbl))) {
        fabricLabel = 'PCIe-Only';
        fabricCls = 'status-warn';
      } else if (tPt.crosses_scale_up_domain || fMode === 'scale_out_rdma' || /rdma|ib |roce/i.test(lLbl)) {
        fabricLabel = 'Scale-Out RDMA';
        fabricCls = 'status-warn';
      } else {
        fabricLabel = 'Scale-Up';
        fabricCls = 'status-pass';
      }
    } else if (lens === 'pd_comm') {
      fabricLabel = 'Scale-Out RDMA';
      fabricCls = (r.pd_disagg && r.pd_disagg.feasible_status === 'fail') ? 'status-fail' : 'status-info';
    } else {
      var effSu = (r.inference_parallel && typeof r.inference_parallel.effective_has_scale_up === 'boolean')
        ? r.inference_parallel.effective_has_scale_up
        : Boolean(r.hw && r.hw.has_nvlink);
      fabricLabel = effSu ? 'Scale-Up' : 'PCIe-Only';
      fabricCls = effSu ? 'status-pass' : 'status-warn';
    }

    el.innerHTML =
      '<span class="badge ' + overallCls + '" title="点击查看 6 大通信约束墙详情">6 大通信墙: ' +
        nPass + ' PASS / ' + nWarn + ' WARN / ' + nFail + ' FAIL' +
      '</span>' +
      '<span class="badge ' + fabricCls + '">' + escapeHtml(fabricLabel) + '</span>';
  }

  function syncParallelControlBar(r) {
    var tp = Math.max(1, Number(r.cfg.tp_size) || 1);
    var cp = Math.max(1, Number(r.cfg.cp_size) || 1);
    var world = tp * cp;
    var scheme = normalizeCpScheme(r.cfg.cp_scheme);
    var suMode = normalizeScaleUpMode(r.cfg.scale_up_mode);
    var ip = r.inference_parallel || null;
    var pRef = (ip && ip.p_ref) ? ip.p_ref : 8;
    var effSu = ip ? Boolean(ip.effective_has_scale_up) : Boolean(r.hw && r.hw.has_nvlink);

    var tpBtns = document.querySelectorAll('#par-tp-pills .pill-btn[data-tp]');
    for (var i = 0; i < tpBtns.length; i++) {
      var a1 = Number(tpBtns[i].getAttribute('data-tp')) === tp;
      tpBtns[i].classList.toggle('active', a1);
      tpBtns[i].setAttribute('aria-pressed', a1 ? 'true' : 'false');
    }

    var cpBtns = document.querySelectorAll('#par-cp-pills .pill-btn[data-cp]');
    for (var j = 0; j < cpBtns.length; j++) {
      var a2 = Number(cpBtns[j].getAttribute('data-cp')) === cp;
      cpBtns[j].classList.toggle('active', a2);
      cpBtns[j].setAttribute('aria-pressed', a2 ? 'true' : 'false');
    }

    var scBtns = document.querySelectorAll('#parallel-control-bar [data-scheme], #parallel-control-bar [data-par-scheme]');
    for (var k = 0; k < scBtns.length; k++) {
      var schVal = scBtns[k].getAttribute('data-scheme') || scBtns[k].getAttribute('data-par-scheme') || '';
      var a3 = schVal === scheme;
      scBtns[k].classList.toggle('active', a3);
      scBtns[k].setAttribute('aria-pressed', a3 ? 'true' : 'false');
    }

    var dpBtn = $('btn-dp-attn-toggle');
    if (dpBtn) {
      var dpOn = Boolean(r.cfg && r.cfg.dp_attn_enabled);
      dpBtn.classList.toggle('active', dpOn);
      dpBtn.setAttribute('aria-pressed', dpOn ? 'true' : 'false');
      dpBtn.textContent = dpOn ? 'DP-Attn: 开' : 'DP-Attn: 关';
    }

    var suBtns = document.querySelectorAll('#par-scaleup-pills .pill-btn[data-scaleup]');
    for (var m = 0; m < suBtns.length; m++) {
      var a4 = suBtns[m].getAttribute('data-scaleup') === suMode;
      suBtns[m].classList.toggle('active', a4);
      suBtns[m].setAttribute('aria-pressed', a4 ? 'true' : 'false');
    }

    var preBtns = document.querySelectorAll('#par-quick-presets .pill-btn[data-preset-tp]');
    for (var p = 0; p < preBtns.length; p++) {
      var ptp = Number(preBtns[p].getAttribute('data-preset-tp'));
      var pcp = Number(preBtns[p].getAttribute('data-preset-cp'));
      var a5 = (ptp === tp && pcp === cp);
      preBtns[p].classList.toggle('active', a5);
      preBtns[p].setAttribute('aria-pressed', a5 ? 'true' : 'false');
    }

    var worldPill = $('par-world-pill');
    if (worldPill) {
      if (world <= 1) {
        worldPill.textContent = 'P = 1 卡 (对比按 P=' + pRef + ' 仿真)';
        worldPill.className = 'badge status-info';
      } else {
        worldPill.textContent = 'P = ' + world + ' 卡 (TP' + tp + 'xCP' + cp + ')';
        worldPill.className = 'badge ' + (effSu ? 'status-pass' : 'status-warn');
      }
    }

    var chartBtns = document.querySelectorAll('#parallel-chart-mode [data-par-chart], #parallel-chart-mode [data-par-mode]');
    for (var c = 0; c < chartBtns.length; c++) {
      var cm = chartBtns[c].getAttribute('data-par-chart') || chartBtns[c].getAttribute('data-par-mode') || 'decode';
      var a6 = cm === state.parallelChartMode;
      chartBtns[c].classList.toggle('active', a6);
      chartBtns[c].setAttribute('aria-pressed', a6 ? 'true' : 'false');
    }
  }

  function renderParallelCompareCard(container, pt, isScaleUp, isActiveLink, r, suc) {
    if (!container) return;
    container.classList.toggle('is-active-link', Boolean(isActiveLink));

    if (!pt) {
      container.innerHTML =
        '<div class="empty-state">' +
          '<p class="empty-state-title">暂无该互联模式的仿真点</p>' +
        '</div>';
      return;
    }

    var title = isScaleUp
      ? '有 Scale-Up 互联 (NVLink / HCCS / IF)'
      : '无 Scale-Up 互联 (PCIe-Only P2P)';
    var subText = (pt.link_label || (isScaleUp ? 'Scale-Up' : 'PCIe-Only')) +
      ' | 有效 BW ' + fmtNum(pt.bw_eff_gbs, 1) + ' GB/s | AR alpha ' + fmtNum(pt.alpha_ar_us, 1) + ' us' +
      (pt.is_synthetic_scale_up ? ' [合成参考]' : '');
    var modeDesc = 'TP=' + pt.tp + ' x CP=' + pt.cp + ' (' + cpSchemeLabel(pt.cp_scheme) + ')' +
      (suc && suc.is_reference_p ? ' [参考 P=' + pt.world_size + ']' : '');

    // Block 1: VRAM & KV Replication (HBM resident vs logical cluster KV + 85% policy cap aware)
    var ssdOn = Boolean(r.cfg && r.cfg.ssd_offload);
    var ssd5 = ssdOn ? getSsdTelemetry(r) : null;
    var policyCap5 = r.hw.vram_gb * 0.85;
    var b1St = (pt.kv_per_gpu_gib > policyCap5 || pt.kv_waste_pct >= 50)
      ? 'fail'
      : (pt.kv_waste_pct > 1 ? 'warn' : 'pass');
    var b1Badge = pt.kv_dup_main > 1.01
      ? ('复制 ' + fmtNum(pt.kv_dup_main, 1) + 'x')
      : (ssdOn ? 'MFlashKV 1.0x' : '零复制 1.0x');
    var clHbmGib = (typeof pt.kv_cluster_hbm_gib === 'number' && isFinite(pt.kv_cluster_hbm_gib))
      ? pt.kv_cluster_hbm_gib
      : (pt.kv_per_gpu_gib * pt.world_size);
    var b1Val = ssdOn
      ? ('单卡 HBM 驻留 ' + fmtNum(pt.kv_per_gpu_gib, 2) + ' GiB | 集群 HBM ' + fmtNum(clHbmGib, 2) + ' / 逻辑 ' + fmtNum(pt.kv_cluster_gib, 2) + ' GiB')
      : ('单卡 ' + fmtNum(pt.kv_per_gpu_gib, 2) + ' GiB | 集群 ' + fmtNum(pt.kv_cluster_gib, 2) + ' GiB');
    var peakRankSub5 = fmtPeakRankNote(pt);
    var b1Sub = 'KV 浪费 ' + fmtNum(pt.kv_waste_pct, 1) + '% (+' + fmtNum(pt.kv_overhead_pct, 0) + '%) | 85% 策略线 ' +
      fmtNum(policyCap5, 1) + ' GiB | 权重分片 ' +
      fmtNum(pt.weight_shard_factor, 2) + 'x | 单卡可用 B_max=' + fmtCompactInt(getUsableBsMax(r, pt)) +
      (peakRankSub5 ? (' | ' + peakRankSub5) : '') +
      (ssdOn && ssd5 ? (' | 集群 SSD 备份 ' + fmtNum(ssd5.ssdBinGib, 1) + 'G (纯冷 ' + fmtNum(ssd5.ssdColdOnlyGib, 1) + 'G)') : '');

    // Block 2: MMA M-Tile & HBM BW
    var mmaPct = (typeof pt.mma_util_loc === 'number' ? pt.mma_util_loc * 100 : 100);
    var b2St = (mmaPct < 50 || pt.g_collapse_x >= 4)
      ? 'fail'
      : ((mmaPct < 95 || pt.g_collapse_x > 1.05) ? 'warn' : 'pass');
    var b2Badge = pt.g_collapse_x > 1.05
      ? ('G 塌缩 ' + fmtNum(pt.g_collapse_x, 1) + 'x')
      : ('MMA ' + fmtNum(mmaPct, 0) + '%');
    var b2Val = 'G_loc=' + fmtNum(pt.g_loc, 1) + ' | MMA ' + fmtNum(mmaPct, 1) + '% | AI ' + fmtNum(pt.ai_dec_loc, 1);
    var b2Sub = '本地头 ' + pt.h_q_loc + 'Q / ' + pt.h_kv_loc + 'KV | 聚合 Decode HBM 带宽 ' + fmtNum(pt.decode_hbm_bw_agg_gbs, 0) + ' GB/s';

    // Block 3: Prefill Communication Hiding (driven by R_step for Ring CP, d_model width for TP AR)
    var b3St;
    var b3Badge;
    var b3Val;
    var b3Sub;
    var b3BarPct;
    var preTotalLayer = Math.max(1e-6, (pt.pre_local_layer_ms || 0) + (pt.pre_comm_layer_ms || 0));
    var dModelUsed = (typeof pt.d_model_used === 'number' && isFinite(pt.d_model_used) && pt.d_model_used > 0)
      ? Math.round(pt.d_model_used)
      : (r.cfg && typeof r.cfg.d_model === 'number' && isFinite(r.cfg.d_model) && r.cfg.d_model > 0
        ? Math.round(r.cfg.d_model)
        : null);
    if (pt.cp > 1 && pt.cp_scheme === 'ulysses') {
      if (!pt.ulysses_prefill_feasible) {
        b3St = 'fail';
        b3Badge = 'H_q < CP 不可行';
        b3Val = 'Ulysses Head 切分越界 (H_q_loc=' + pt.h_q_loc + ' < CP=' + pt.cp + ')';
        b3Sub = '无法按 Head 维度切分至 ' + pt.cp + ' 卡, 请改用 Ring/Split-KV 或降低 CP/TP.';
        b3BarPct = 4;
      } else {
        b3St = pt.pre_net_speedup >= pt.world_size * 0.7 ? 'pass' : (pt.pre_net_speedup >= 1.0 ? 'warn' : 'fail');
        b3Badge = pt.pre_net_speedup < 1.0 ? 'Prefill 负加速' : ('净加速 ' + fmtNum(pt.pre_net_speedup, 2) + 'x');
        b3Val = 'Ulysses A2A ' + fmtLatencyMs(pt.pre_comm_layer_ms) + '/L | 净加速 ' + fmtNum(pt.pre_net_speedup, 2) + 'x';
        b3Sub = '本地算力 ' + fmtLatencyMs(pt.pre_local_layer_ms) + '/L | A2A KV 临时复制 ' + fmtNum(pt.kv_dup_ulysses, 1) + 'x (阻塞非重叠)' +
          (pt.tp > 1 && dModelUsed ? (' | TP AR d_model=' + dModelUsed) : '');
        b3BarPct = clamp(((pt.pre_local_layer_ms || 0) / preTotalLayer) * 100, 4, 100);
      }
    } else if (pt.cp > 1) {
      var rHideTotal = (typeof pt.pre_ring_r_hide === 'number' && isFinite(pt.pre_ring_r_hide)) ? pt.pre_ring_r_hide : 0;
      var rHideStep = (typeof pt.pre_ring_r_hide_step === 'number' && isFinite(pt.pre_ring_r_hide_step)) ? pt.pre_ring_r_hide_step : rHideTotal;
      b3St = rHideStep >= 1.0 ? 'pass' : (rHideStep >= 0.5 ? 'warn' : 'fail');
      b3Badge = rHideStep >= 1.0 ? ('R_step ' + fmtNum(rHideStep, 2) + 'x (隐藏)') : ('R_step ' + fmtNum(rHideStep, 2) + 'x (暴露)');
      b3Val = 'Ring R_step=' + fmtNum(rHideStep, 2) + 'x | Prefill 净加速 ' + fmtNum(pt.pre_net_speedup, 2) + 'x';
      var rTotalSub = Math.abs(rHideTotal - rHideStep) > 0.01 ? (' (总比 R_total=' + fmtNum(rHideTotal, 2) + 'x)') : '';
      var nHideLabel = fmtHideIntervalLabel(pt, false);
      if (!isMultiOrBoundedIntervals(pt.n_hide_intervals) &&
          typeof pt.n_hide_idx === 'number' && isFinite(pt.n_hide_idx) && pt.n_hide_idx > 0 &&
          typeof pt.n_hide_main === 'number' && isFinite(pt.n_hide_main) && pt.n_hide_idx > pt.n_hide_main * 1.05) {
        nHideLabel += ' (主 ' + fmtTokensCompact(pt.n_hide_main) + ' / Idx ' + fmtTokensCompact(pt.n_hide_idx) + ')';
      }
      b3Sub = '本地 ' + fmtLatencyMs(pt.pre_local_layer_ms) + '/L | ' +
        ((pt.pre_comm_layer_ms || 0) <= 1e-6
          ? ('暴露通信 0 us' + rTotalSub)
          : ('暴露通信 ' + fmtLatencyMs(pt.pre_comm_layer_ms) + '/L' + rTotalSub)) +
        ' | ' + nHideLabel +
        (pt.tp > 1 && dModelUsed ? (' | TP AR d_model=' + dModelUsed) : '');
      b3BarPct = clamp(rHideStep * 100, 4, 100);
    } else {
      b3St = pt.pre_net_speedup >= pt.world_size * 0.65 ? 'pass' : (pt.pre_net_speedup >= 1.0 ? 'warn' : 'fail');
      b3Badge = pt.pre_net_speedup < 1.0 ? 'Prefill 负加速' : ('净加速 ' + fmtNum(pt.pre_net_speedup, 2) + 'x');
      b3Val = (pt.tp > 1
        ? ('TP AllReduce ' + fmtLatencyMs(pt.pre_comm_layer_ms) + '/L' + (dModelUsed ? (' (d_model=' + dModelUsed + ')') : ''))
        : '单卡本地计算 (零通信)') +
        ' | 净加速 ' + fmtNum(pt.pre_net_speedup, 2) + 'x';
      b3Sub = '本地计算 ' + fmtLatencyMs(pt.pre_local_layer_ms) + '/L | 通信 alpha ' + fmtLatencyMs(pt.pre_comm_lat_ms) + ' + beta ' + fmtLatencyMs(pt.pre_comm_bw_ms) +
        (pt.tp > 1 && pt.tp_idx_sync_note ? (' | ' + pt.tp_idx_sync_note) : '');
      b3BarPct = clamp(((pt.pre_local_layer_ms || 0) / preTotalLayer) * 100, 4, 100);
    }

    // Block 4: Decode Communication Share & Break-Even N (serial kernel vs active lookahead path!)
    var effDecSp = (typeof pt.dec_effective_speedup === 'number' && isFinite(pt.dec_effective_speedup))
      ? pt.dec_effective_speedup
      : pt.dec_net_speedup;
    var laDecSp = (typeof pt.dec_lookahead_speedup === 'number' && isFinite(pt.dec_lookahead_speedup))
      ? pt.dec_lookahead_speedup
      : null;
    var showDualDecSp = Boolean(laDecSp !== null && Math.abs(laDecSp - pt.dec_net_speedup) > 0.02);
    var b4St = effDecSp < 1.0 ? 'fail' : (pt.dec_comm_share_pct >= 35 ? 'warn' : 'pass');
    var b4Badge = effDecSp < 1.0
      ? ('负加速墙 (' + fmtNum(effDecSp, 2) + 'x)')
      : ('有效加速 ' + fmtNum(effDecSp, 2) + 'x');
    var b4Val = showDualDecSp
      ? ('Decode 前瞻 ' + fmtNum(laDecSp, 2) + 'x (串行核 ' + fmtNum(pt.dec_net_speedup, 2) + 'x) | 通信占 ' + fmtNum(pt.dec_comm_share_pct, 1) + '%')
      : ('Decode 净加速 ' + fmtNum(pt.dec_net_speedup, 2) + 'x | 通信占 ' + fmtNum(pt.dec_comm_share_pct, 1) + '%');
    var hasSwaInterval = (Array.isArray(pt.n_breakeven_intervals) && pt.n_breakeven_intervals.length > 0) ||
      (Array.isArray(pt.n_breakeven_interval) && pt.n_breakeven_interval.length === 2 &&
        isFinite(pt.n_breakeven_interval[0]) && isFinite(pt.n_breakeven_interval[1]));
    var b4Sub = '单层通信 ' + fmtLatencyUs(pt.dec_comm_layer_us) + ' (alpha ' + fmtLatencyUs(pt.dec_comm_lat_layer_us) + ' + beta ' + fmtLatencyUs(pt.dec_comm_bw_layer_us) + ', ' + (pt.dec_comm_regime || '--') + ')' +
      (pt.tp > 1 && dModelUsed ? (' | TP AR d_model=' + dModelUsed) : '') +
      (pt.cp > 1 ? (' | ' + (hasSwaInterval ? '盈利区间=' : 'N*=') + fmtBreakevenLabel(pt, false)) : '') +
      (pt.ulysses_decode_fallback ? ' | Decode 自动回退 Split-KV' : '');
    var b4BarPct = clamp(100 - (pt.dec_comm_share_pct || 0), 4, 100);

    // Block 5: Sparse Indexer Sharding
    var idxActive = Boolean(r.indexer && r.indexer.active);
    var b5St = 'pass';
    var b5Badge = '无索引器';
    var b5Val = '独立稀疏索引器未启用 (无分布式 Top-K 通信)';
    var b5Sub = pt.verdict_note || ('当前评估配置: ' + modeDesc);
    if (idxActive) {
      var ptLaState5 = resolveLookaheadState(r.cfg, pt.lookahead, pt.idx_lookahead_ok);
      if (pt.ulysses_idx_head_short && pt.cp_scheme === 'ulysses') {
        b5St = 'fail';
        b5Badge = 'H_I < CP 越界';
      } else if (pt.kv_dup_idx >= 4 || ptLaState5 === 'spill') {
        b5St = 'warn';
        b5Badge = pt.kv_dup_idx > 1.01 ? ('索引复制 ' + fmtNum(pt.kv_dup_idx, 1) + 'x') : 'Top-K 暴露';
      } else if (ptLaState5 === 'no_lookahead_layers') {
        b5St = 'info';
        b5Badge = '无后续前瞻层 (L<=m)';
      } else {
        b5St = 'pass';
        b5Badge = ptLaState5 === 'hidden' ? 'Lookahead 隐藏' : '1/CP 线性切分';
      }
      var laDesc5 = ptLaState5 === 'hidden'
        ? '在窗口内隐藏 (OK)'
        : (ptLaState5 === 'no_lookahead_layers'
          ? '无后续层 (L<=m, 前置阻塞保留)'
          : (ptLaState5 === 'sync_disabled' ? '同步串行 (m=0)' : '超出隐藏窗口'));
      b5Val = '单卡索引 KV ' + fmtNum(pt.idx_kv_per_gpu_gib, 3) + ' GiB | Top-K 合并 ' + fmtLatencyUs(pt.idx_comm_topk_us) + '/L';
      b5Sub = '索引复制 ' + fmtNum(pt.kv_dup_idx, 1) + 'x | Lookahead ' +
        laDesc5 +
        (pt.tp > 1 && pt.tp_idx_sync_note ? (' | ' + pt.tp_idx_sync_note) : '') +
        (pt.ulysses_idx_head_short ? ' | 警告: 索引头数不足' : '');
    }

    var rows = [
      { label: '1. VRAM 与 KV 复制约束', st: b1St, badge: b1Badge, val: b1Val, sub: b1Sub, bar: null },
      { label: '2. MMA M-Tile 与 HBM 带宽效率', st: b2St, badge: b2Badge, val: b2Val, sub: b2Sub, bar: null },
      { label: '3. Prefill 通信掩盖率', st: b3St, badge: b3Badge, val: b3Val, sub: b3Sub, bar: b3BarPct },
      { label: '4. Decode 通信占比与盈亏平衡 N', st: b4St, badge: b4Badge, val: b4Val, sub: b4Sub, bar: b4BarPct },
      { label: '5. 稀疏索引器切分约束', st: b5St, badge: b5Badge, val: b5Val, sub: b5Sub, bar: null }
    ];

    var rowsHtml = [];
    for (var i = 0; i < rows.length; i++) {
      var rw = rows[i];
      var rSc = statusClass(rw.st);
      rowsHtml.push(
        '<div class="par-constraint-row ' + rSc + '">' +
          '<div class="par-row-top">' +
            '<span class="par-row-label">' + mathHtml(rw.label) + '</span>' +
            '<span class="badge ' + rSc + '">' + mathHtml(rw.badge) + '</span>' +
          '</div>' +
          '<div class="par-row-val">' + mathHtml(rw.val) + '</div>' +
          '<div class="par-row-sub">' + mathHtml(rw.sub) + '</div>' +
          (rw.bar !== null
            ? ('<div class="par-mini-bar"><div class="par-mini-bar-fill ' + rSc + '" style="width:' + rw.bar.toFixed(1) + '%"></div></div>')
            : '') +
        '</div>'
      );
    }

    container.innerHTML =
      '<header class="par-card-head">' +
        '<div>' +
          '<h3 class="par-card-title">' + escapeHtml(title) + '</h3>' +
          '<p class="par-card-sub">' + mathHtml(subText + ' | ' + modeDesc) + '</p>' +
        '</div>' +
        '<div class="par-card-badges">' +
          (isActiveLink ? '<span class="badge status-info">当前生效</span>' : '') +
          '<span class="badge ' + statusClass(pt.feasible_status) + '">' + escapeHtml(pt.feasible_label || statusLabelCn(pt.feasible_status)) + '</span>' +
        '</div>' +
      '</header>' +
      '<div class="par-constraint-list">' + rowsHtml.join('') + '</div>';
  }

  function renderParallelStrategyTable(r, ip, effSu) {
    var matrix = Array.isArray(ip.strategy_matrix) ? ip.strategy_matrix : [];
    var flatRows = [];
    var curTp = Math.max(1, Number(r.cfg.tp_size) || 1);
    var curCp = Math.max(1, Number(r.cfg.cp_size) || 1);
    var curScheme = normalizeCpScheme(r.cfg.cp_scheme);
    var topoInvalidTbl = isTopologyInvalidResult(r);
    var recRoot = ip.recommended_strategy || {};
    var recSuTbl = recRoot.with_scale_up || null;
    var recPcieTbl = recRoot.without_scale_up || null;

    function matchesRec(recObj, candId, tpV, cpV, schV) {
      if (!recObj || recObj.feasible === false || topoInvalidTbl) return false;
      var rCid = recObj.candidate_id || recObj.id;
      if (!rCid) return false;
      return rCid === candId && recObj.tp === tpV && recObj.cp === cpV && (cpV <= 1 || normalizeCpScheme(recObj.cp_scheme) === schV);
    }

    for (var i = 0; i < matrix.length; i++) {
      var s = matrix[i];
      if (!s) continue;
      var sScheme = normalizeCpScheme(s.cp_scheme);
      var sCid = String(s.candidate_id || s.id || ('row_' + i));
      var sScope = String(s.link_scope || 'both');
      var matchesCfg = (s.tp === curTp && s.cp === curCp && (s.cp <= 1 || sScheme === curScheme));
      if (s.tp === 1 && s.cp === 1) {
        var pSingle = s.with_scale_up || s.without_scale_up;
        var isDpRow = Boolean(s.is_dp_attn || sCid === 'dp_attn');
        if (pSingle) {
          flatRows.push({
            candidateId: sCid,
            label: s.label || (isDpRow ? 'DP-Attention (TP=1)' : 'Single GPU (1x)'),
            tp: 1,
            cp: 1,
            cp_scheme: sScheme,
            linkKind: isDpRow ? 'scaleup' : 'single',
            scaleUpAction: 'auto',
            isDpAttn: isDpRow,
            pt: pSingle,
            isRecommended: matchesRec(effSu ? recSuTbl : recPcieTbl, sCid, 1, 1, sScheme),
            isCurrent: (curTp === 1 && curCp === 1 && (isDpRow ? Boolean(r.cfg.dp_attn_enabled) : !r.cfg.dp_attn_enabled))
          });
        }
        continue;
      }
      if (s.with_scale_up && (sScope === 'both' || sScope === 'with_scale_up')) {
        flatRows.push({
          candidateId: sCid,
          label: s.label,
          tp: s.tp,
          cp: s.cp,
          cp_scheme: sScheme,
          linkKind: 'scaleup',
          scaleUpAction: 'force_on',
          pt: s.with_scale_up,
          isRecommended: matchesRec(recSuTbl, sCid, s.tp, s.cp, sScheme),
          isCurrent: matchesCfg && effSu
        });
      }
      if (s.without_scale_up && (sScope === 'both' || sScope === 'without_scale_up')) {
        flatRows.push({
          candidateId: sCid,
          label: s.label,
          tp: s.tp,
          cp: s.cp,
          cp_scheme: sScheme,
          linkKind: 'pcie',
          scaleUpAction: 'force_off',
          pt: s.without_scale_up,
          isRecommended: matchesRec(recPcieTbl, sCid, s.tp, s.cp, sScheme),
          isCurrent: matchesCfg && !effSu
        });
      }
    }

    var counts = { all: flatRows.length, scaleup: 0, pcie: 0 };
    for (var ci = 0; ci < flatRows.length; ci++) {
      if (flatRows[ci].linkKind === 'scaleup') counts.scaleup++;
      else if (flatRows[ci].linkKind === 'pcie') counts.pcie++;
    }

    var activeFilter = state.parallelMatrixFilter || 'all';
    var fBtns = document.querySelectorAll('#parallel-matrix-filter .filter-pill[data-par-filter]');
    for (var fb = 0; fb < fBtns.length; fb++) {
      var fk = fBtns[fb].getAttribute('data-par-filter') || 'all';
      var isAct = fk === activeFilter;
      fBtns[fb].classList.toggle('active', isAct);
      fBtns[fb].setAttribute('aria-pressed', isAct ? 'true' : 'false');
      if (fk === 'all') fBtns[fb].textContent = '全部 (' + counts.all + ')';
      else if (fk === 'scaleup') fBtns[fb].textContent = '有 Scale-Up (' + counts.scaleup + ')';
      else if (fk === 'pcie') fBtns[fb].textContent = '无 Scale-Up / PCIe (' + counts.pcie + ')';
    }

    var filtered = [];
    for (var fi = 0; fi < flatRows.length; fi++) {
      if (activeFilter === 'all' || flatRows[fi].linkKind === activeFilter) {
        filtered.push(flatRows[fi]);
      }
    }

    var tbody = document.querySelector('#parallel-strategy-table tbody');
    if (!tbody) return;

    var html = [];
    for (var k = 0; k < filtered.length; k++) {
      var item = filtered[k];
      var pt = item.pt;
      var linkBadge = item.linkKind === 'single'
        ? '<span class="micro-tag">单卡基线</span>'
        : (item.linkKind === 'scaleup'
          ? '<span class="micro-tag tag-accent">Scale-Up</span>'
          : '<span class="micro-tag tag-warn">PCIe-Only</span>');
      var recRowTag = item.isRecommended
        ? ' <span class="micro-tag tag-accent">推荐</span>'
        : '';

      var preCell;
      var tblDModel = (typeof pt.d_model_used === 'number' && isFinite(pt.d_model_used) && pt.d_model_used > 0)
        ? Math.round(pt.d_model_used)
        : null;
      if (pt.cp > 1 && pt.cp_scheme === 'ulysses') {
        preCell = mathHtml(pt.ulysses_prefill_feasible ? ('A2A ' + fmtNum(pt.pre_net_speedup, 2) + 'x') : 'H_q 越界') +
          '<br><span style="font-size:0.73rem;color:var(--text-muted)">' + mathHtml('通信 ' + fmtLatencyMs(pt.pre_comm_layer_ms) + '/L') + '</span>';
      } else if (pt.cp > 1) {
        var tblRStep = (typeof pt.pre_ring_r_hide_step === 'number' && isFinite(pt.pre_ring_r_hide_step))
          ? pt.pre_ring_r_hide_step
          : pt.pre_ring_r_hide;
        preCell = mathHtml('R_step ' + fmtNum(tblRStep, 2) + 'x') +
          '<br><span style="font-size:0.73rem;color:var(--text-muted)">加速 ' + fmtNum(pt.pre_net_speedup, 2) + 'x</span>';
      } else {
        var tblArNote = pt.tp > 1
          ? ('AR ' + fmtLatencyMs(pt.pre_comm_layer_ms) + '/L' + (tblDModel ? (' (d=' + tblDModel + ')') : ''))
          : '无通信';
        preCell = '加速 ' + fmtNum(pt.pre_net_speedup, 2) + 'x' +
          '<br><span style="font-size:0.73rem;color:var(--text-muted)">' + mathHtml(tblArNote) + '</span>';
      }

      var tblEffDec = (typeof pt.dec_effective_speedup === 'number' && isFinite(pt.dec_effective_speedup))
        ? pt.dec_effective_speedup
        : pt.dec_net_speedup;
      var tblLaDec = (typeof pt.dec_lookahead_speedup === 'number' && isFinite(pt.dec_lookahead_speedup))
        ? pt.dec_lookahead_speedup
        : null;
      var tblDualDec = Boolean(tblLaDec !== null && Math.abs(tblLaDec - pt.dec_net_speedup) > 0.02);
      var decSpeedCls = tblEffDec >= 1.15 ? 'delta-pos' : (tblEffDec < 0.99 ? 'delta-neg' : 'delta-neutral');
      var tblDecSub = tblDualDec
        ? ('串行 ' + fmtNum(pt.dec_net_speedup, 2) + 'x | ' + fmtLatencyMs(pt.dec_total_model_ms))
        : fmtLatencyMs(pt.dec_total_model_ms);
      var nStarText = pt.cp > 1 ? fmtBreakevenLabel(pt, true) : '--';

      var kvCell = r.cfg && r.cfg.ssd_offload
        ? (fmtNum(pt.kv_per_gpu_gib, 2) + ' GiB (HBM)<br><span style="font-size:0.73rem;color:var(--text-muted)">复制 ' + fmtNum(pt.kv_dup_main, 1) + 'x | 逻辑 ' + fmtNum(pt.kv_cluster_gib, 1) + 'G</span>')
        : (fmtNum(pt.kv_per_gpu_gib, 2) + ' GiB<br><span style="font-size:0.73rem;color:var(--text-muted)">复制 ' + fmtNum(pt.kv_dup_main, 1) + 'x (废 ' + fmtNum(pt.kv_waste_pct, 0) + '%)</span>');

      var statusBadgeCell;
      if (topoInvalidTbl) {
        statusBadgeCell = '<span class="badge status-fail">层表无效 (预览)</span>';
      } else {
        statusBadgeCell = '<span class="badge ' + statusClass(pt.feasible_status) + '">' + escapeHtml(pt.feasible_label || statusLabelCn(pt.feasible_status)) + '</span>' +
          (pt.storage_c7_fail ? '<br><span style="font-size:0.71rem;color:var(--color-fail)">存储 C7 FAIL</span>' : '');
      }

      html.push(
        '<tr data-candidate-id="' + escapeHtml(item.candidateId) + '" data-par-tp="' + item.tp + '" data-par-cp="' + item.cp + '" data-par-scheme="' + escapeHtml(item.cp_scheme) + '" data-par-scaleup="' + escapeHtml(item.scaleUpAction) + '"' + (item.isDpAttn ? ' data-par-dp-attn="1"' : '') + ' class="' + (item.isCurrent ? 'row-active' : '') + '" style="cursor:pointer" title="点击应用该并行方案 (' + escapeHtml(item.label) + ')">' +
          '<td><strong>' + escapeHtml(item.label) + '</strong> ' + linkBadge + recRowTag +
            '<br><span style="font-size:0.73rem;color:var(--text-muted)">' + escapeHtml(pt.link_label || '') + '</span>' +
          '</td>' +
          '<td class="mono">' + kvCell + '</td>' +
          '<td class="mono">G=' + fmtNum(pt.g_loc, 1) + '<br><span style="font-size:0.73rem;color:var(--text-muted)">MMA ' + fmtNum((pt.mma_util_loc || 0) * 100, 1) + '%</span></td>' +
          '<td class="mono">' + preCell + '</td>' +
          '<td class="mono">' + fmtNum(pt.dec_comm_share_pct, 1) + '%<br><span style="font-size:0.73rem;color:var(--text-muted)">' + mathHtml(fmtLatencyUs(pt.dec_comm_layer_us) + '/L') + '</span></td>' +
          '<td class="mono"><span class="' + decSpeedCls + '">' + fmtNum(tblEffDec, 2) + 'x</span><br><span style="font-size:0.73rem;color:var(--text-muted)">' + mathHtml(tblDecSub) + '</span></td>' +
          '<td class="mono">' + mathHtml(nStarText) + '</td>' +
          '<td>' + statusBadgeCell + '</td>' +
        '</tr>'
      );
    }

    tbody.innerHTML = html.join('');
  }

  function applyParallelStrategy(tp, cp, cpScheme, scaleUpMode, toastMsg) {
    state.syncing = true;
    try {
      if (tp !== undefined && tp !== null) {
        setInputValue('inp-tp', tp);
        if (state.baseCfg) state.baseCfg.tp_size = Number(tp);
      }
      if (cp !== undefined && cp !== null) {
        setInputValue('inp-cp', cp);
        if (state.baseCfg) state.baseCfg.cp_size = Number(cp);
      }
      if (cpScheme) {
        var normInfSch = normalizeCpScheme(cpScheme);
        setInputValue('inp-cp-scheme', normInfSch);
        if (state.baseCfg) state.baseCfg.cp_scheme = normInfSch;
      }
      if (scaleUpMode) {
        var normSuM = normalizeScaleUpMode(scaleUpMode);
        setInputValue('inp-scaleup-mode', normSuM);
        if (state.baseCfg) state.baseCfg.scale_up_mode = normSuM;
      }
    } finally {
      state.syncing = false;
    }
    markCustomPreset();
    recalculate();
    if (toastMsg) showToast(toastMsg);
  }

  function applyTrainParallelStrategy(tp, cp, cpScheme, spEnabled, toastMsg) {
    state.syncing = true;
    try {
      if (tp !== undefined && tp !== null) {
        setInputValue('inp-train-tp', tp);
        if (state.baseCfg) state.baseCfg.train_tp_size = Number(tp);
      }
      if (cp !== undefined && cp !== null) {
        setInputValue('inp-train-cp', cp);
        if (state.baseCfg) state.baseCfg.train_cp_size = Number(cp);
      }
      if (cpScheme) {
        var normTrSch = normalizeTrainCpScheme(cpScheme);
        setInputValue('inp-train-cp-scheme', normTrSch);
        if (state.baseCfg) state.baseCfg.train_cp_scheme = normTrSch;
      }
      if (spEnabled !== undefined && spEnabled !== null) {
        var spBool = Boolean(spEnabled);
        setInputValue('inp-train-sp', spBool);
        if (state.baseCfg) state.baseCfg.train_sp_enabled = spBool;
      }
    } finally {
      state.syncing = false;
    }
    markCustomPreset();
    recalculate();
    if (toastMsg) showToast(toastMsg);
  }

  function toggleDpAttn() {
    var cur = (state.lastResult && state.lastResult.cfg)
      ? Boolean(state.lastResult.cfg.dp_attn_enabled)
      : boolVal('inp-dp-attn', state.baseCfg ? state.baseCfg.dp_attn_enabled : false);
    var next = !cur;
    state.syncing = true;
    try {
      setInputValue('inp-dp-attn', next);
      if (state.baseCfg) state.baseCfg.dp_attn_enabled = next;
    } finally {
      state.syncing = false;
    }
    markCustomPreset();
    recalculate();
    showToast(next ? '已开启推理 DP-Attention (零 Attention TP 通信, 1.0x KV)' : '已关闭推理 DP-Attention');
  }

  function togglePdDisagg() {
    var cur = (state.lastResult && state.lastResult.cfg)
      ? Boolean(state.lastResult.cfg.pd_disagg_enabled)
      : boolVal('inp-pd-disagg', state.baseCfg ? state.baseCfg.pd_disagg_enabled : false);
    var next = !cur;
    state.syncing = true;
    try {
      setInputValue('inp-pd-disagg', next);
      if (state.baseCfg) state.baseCfg.pd_disagg_enabled = next;
    } finally {
      state.syncing = false;
    }
    markCustomPreset();
    recalculate();
    showToast(next ? '已开启 PD 分离 KV 传输约束评估' : '已关闭 PD 分离 KV 传输约束');
  }

  function fmtRHideShort(val) {
    if (typeof val !== 'number' || !isFinite(val)) return '--';
    if (val >= 99.0) return '>99x';
    return fmtNum(val, 2) + 'x';
  }

  function renderTrainFabricCard(container, pt, fabricKind, isActiveFabric, r, tpSuite) {
    if (!container) return;
    container.classList.toggle('is-active-link', Boolean(isActiveFabric));
    if (!pt) {
      container.innerHTML =
        '<div class="empty-state">' +
          '<p class="empty-state-title">暂无该互联模式训练仿真点</p>' +
        '</div>';
      return;
    }

    var titleMap = {
      scale_up: 'Scale-Up 域内高速互联 (NVLink / HCCS / IF)',
      scale_out_rdma: 'Scale-Out 跨机 RDMA (IB / RoCEv2)',
      pcie_only: 'PCIe-Only P2P 互联 (无高速域)'
    };
    var title = titleMap[fabricKind] || '训练互联';
    var subText = (pt.link_label || fabricKind) + ' | 有效 BW ' + fmtNum(pt.bw_eff_gbs, 1) + ' GB/s';
    var modeDesc = 'TP=' + pt.tp + ' x CP=' + pt.cp + ' (' + trainCpSchemeLabel(pt.cp_scheme) + (pt.sp_enabled ? ', SP' : '') + ')' +
      (tpSuite && tpSuite.world_size <= 1 ? (' [参考 P=' + pt.world_size + ']') : '');

    // Block 1: Fwd+Bwd Compute & Net Speedup
    var effPct = typeof pt.scaling_efficiency_pct === 'number' ? pt.scaling_efficiency_pct : 100;
    var b1St = !pt.head_feasible ? 'fail' : (effPct >= 75 ? 'pass' : (effPct >= 50 ? 'warn' : 'fail'));
    var b1Val = '净加速 ' + fmtNum(pt.train_net_speedup, 2) + 'x | 扩展效率 ' + fmtNum(effPct, 1) + '%';
    var b1Sub = '本地 Fwd ' + fmtLatencyMs(pt.t_fwd_local_ms) + ' + Bwd ' + fmtLatencyMs(pt.t_bwd_local_ms) +
      ' = ' + fmtLatencyMs(pt.t_comp_total_ms) + ' | 端到端 ' + fmtLatencyMs(pt.t_total_ms);

    // Block 2: Exposed Comm & R_hide_fwd / R_hide_bwd
    var commPct = typeof pt.comm_overhead_pct === 'number' ? pt.comm_overhead_pct : 0;
    var b2St = commPct > 55 ? 'fail' : (commPct > 25 ? 'warn' : 'pass');
    var b2Val = '暴露通信 ' + fmtNum(commPct, 1) + '% (' + fmtLatencyMs(pt.t_comm_exposed_ms) + ')';
    var b2Sub = 'R_hide,fwd=' + fmtRHideShort(pt.r_hide_fwd) + ' | R_hide,bwd=' + fmtRHideShort(pt.r_hide_bwd) +
      ' | 原始通信 ' + fmtLatencyMs(pt.t_comm_raw_ms) +
      (pt.causal_load_imbalance_x > 1.05 ? (' | 因果失衡 ' + fmtNum(pt.causal_load_imbalance_x, 2) + 'x!') : '');
    var b2BarPct = clamp(100 - commPct, 4, 100);

    // Block 3: Protocol Specifics (MagiSparse / USP / TopK-Union / TP+SP)
    var b3St = 'pass';
    var b3Badge = trainCpSchemeLabel(pt.cp_scheme);
    var b3Val = '协议通信量: CP ' + fmtBytes(pt.cp_comm_bytes_layer) + '/L | TP ' + fmtBytes(pt.tp_comm_bytes_layer) + '/L';
    var b3Sub = '';
    if (!pt.head_feasible) {
      b3St = 'fail';
      b3Badge = '头数越界';
      b3Val = 'Head 切分不可行 (H_q 无法满足当前并行度)';
      b3Sub = pt.verdict_note || '请降低 Ulysses/TP 并行度或改用 ZigZag Ring / MagiSparse CP.';
    } else if (pt.cp_scheme === 'sparse_dispatch' && pt.magisparse_detail) {
      var md = pt.magisparse_detail;
      b3Badge = md.hier_active ? '3-Stage 分层' : '因果剪枝';
      b3Val = 'MagiSparse 有效因子 f_eff=' + fmtNum(md.f_effective, 3) + ' (' + fmtNum((1 - md.f_effective) * 100, 1) + '% 剪枝)';
      b3Sub = '2-Stage ' + fmtNum(md.f_hier_2stage_mean, 3) + ' / 3-Stage 峰值 ' + fmtNum(md.f_hier_3stage_peak, 3) +
        (md.cross_branch_overlap ? ' | 跨分支重叠' : '') +
        (md.kl_bwd_prefetch_overlap ? ' | KL Bwd 预取重叠' : '');
    } else if (pt.cp_scheme === 'usp' && pt.usp_breakdown) {
      var ub = pt.usp_breakdown;
      b3St = ub.kv_dup_usp > 1.01 ? 'warn' : 'pass';
      b3Badge = 'USP ' + ub.cp_u + 'u x ' + ub.cp_r + 'r';
      b3Val = '域内 A2A ' + fmtNum(ub.intra_bytes_fb_mb, 1) + ' MB | 跨机 Ring ' + fmtNum(ub.inter_bytes_fb_mb, 1) + ' MB';
      b3Sub = 'Ulysses KV 复制 ' + fmtNum(ub.kv_dup_usp, 1) + 'x | 跨机 KV 缩放 ' + fmtNum(ub.inter_ring_kv_scale, 2) + 'x' +
        ' (' + ub.intra_link_label + ' + ' + ub.inter_link_label + ')';
    } else if (pt.cp_scheme === 'topk_union') {
      b3St = pt.topk_union_saturated ? 'warn' : 'pass';
      b3Badge = pt.topk_union_saturated ? '并集饱和' : '块并集剪枝';
      b3Val = 'TopK-Union 通信因子 f_eff=' + fmtNum(pt.f_sparse_eff, 3) + (pt.topk_union_saturated ? ' (>95% 饱和!)' : '');
      b3Sub = pt.topk_union_saturated
        ? 'N < 100K 时块并集趋近全量通信 (MSA2 Fig 16), 建议改用 MagiSparse 因果剪枝.'
        : '长上下文块并集有效压缩通信量, 含设备端元数据合并开销.';
    } else if (pt.cp_scheme === 'ulysses') {
      b3St = (pt.kv_dup_ulysses > 1.01 || pt.ulysses_idx_head_short) ? 'warn' : 'pass';
      b3Badge = pt.kv_dup_ulysses > 1.01 ? ('KV 复制 ' + fmtNum(pt.kv_dup_ulysses, 0) + 'x') : '1.0x 零复制';
      b3Val = 'Ulysses A2A 阻塞通信 ' + fmtBytes(pt.cp_comm_bytes_layer) + '/L';
      b3Sub = 'KV 复制 ' + fmtNum(pt.kv_dup_ulysses, 1) + 'x' + (pt.ulysses_idx_head_short ? ' | 警告: 索引头数 H_I 不足' : '');
    } else {
      b3St = (pt.causal_load_imbalance_x > 1.05 || pt.kv_dup_main > 1.01) ? 'warn' : 'pass';
      b3Badge = pt.causal_load_imbalance_x > 1.05 ? ('失衡 ' + fmtNum(pt.causal_load_imbalance_x, 2) + 'x') : (pt.sp_enabled ? 'SP 均衡' : '无 SP');
      b3Sub = 'TP KV 复制 ' + fmtNum(pt.kv_dup_main, 1) + 'x | Megatron SP: ' + (pt.sp_enabled ? '已开启 (1/TP 激活)' : '未开启') +
        (pt.swa_halo_hops > 0 ? (' | SWA Halo ' + pt.swa_halo_hops + ' 跳') : '');
    }

    // Block 4: Activation VRAM/GPU
    var vramCap = (r && r.hw ? r.hw.vram_gb : 80) * 0.85;
    var actGib = typeof pt.act_mem_per_gpu_gib === 'number' ? pt.act_mem_per_gpu_gib : 0;
    var b4St = actGib > vramCap ? 'fail' : (actGib > vramCap * 0.75 ? 'warn' : 'pass');
    var b4Val = '单卡激活显存 ' + fmtNum(actGib, 2) + ' GiB / 85% 线 ' + fmtNum(vramCap, 1) + ' GiB';
    var b4Sub = pt.verdict_note || '含选择性重算检查点, 活跃层 QKV/O 与 O_buf/P_saved.';

    var rows = [
      { label: '1. Fwd+Bwd 计算与净加速', st: b1St, badge: fmtNum(effPct, 0) + '% 效率', val: b1Val, sub: b1Sub, bar: null },
      { label: '2. 暴露通信占比与掩盖比', st: b2St, badge: fmtNum(commPct, 1) + '% 暴露', val: b2Val, sub: b2Sub, bar: b2BarPct },
      { label: '3. 协议特征 (MagiSparse / USP / SP)', st: b3St, badge: b3Badge, val: b3Val, sub: b3Sub, bar: null },
      { label: '4. 单卡激活显存与裁决', st: b4St, badge: actGib > vramCap ? 'OOM 超限' : '显存安全', val: b4Val, sub: b4Sub, bar: null }
    ];

    var rowsHtml = [];
    for (var i = 0; i < rows.length; i++) {
      var rw = rows[i];
      var rSc = statusClass(rw.st);
      rowsHtml.push(
        '<div class="par-constraint-row ' + rSc + '">' +
          '<div class="par-row-top">' +
            '<span class="par-row-label">' + mathHtml(rw.label) + '</span>' +
            '<span class="badge ' + rSc + '">' + mathHtml(rw.badge) + '</span>' +
          '</div>' +
          '<div class="par-row-val">' + mathHtml(rw.val) + '</div>' +
          '<div class="par-row-sub">' + mathHtml(rw.sub) + '</div>' +
          (rw.bar !== null
            ? ('<div class="par-mini-bar"><div class="par-mini-bar-fill ' + rSc + '" style="width:' + rw.bar.toFixed(1) + '%"></div></div>')
            : '') +
        '</div>'
      );
    }

    container.innerHTML =
      '<header class="par-card-head">' +
        '<div>' +
          '<h3 class="par-card-title">' + escapeHtml(title) + '</h3>' +
          '<p class="par-card-sub">' + mathHtml(subText + ' | ' + modeDesc) + '</p>' +
        '</div>' +
        '<div class="par-card-badges">' +
          (isActiveFabric ? '<span class="badge status-info">当前生效</span>' : '') +
          '<span class="badge ' + statusClass(pt.feasible_status) + '">' + escapeHtml(pt.feasible_label || statusLabelCn(pt.feasible_status)) + '</span>' +
        '</div>' +
      '</header>' +
      '<div class="par-constraint-list">' + rowsHtml.join('') + '</div>';
  }

  function renderTabTrainParallel(r) {
    var tpSuite = r && r.training_parallel ? r.training_parallel : null;
    var bar = $('train-parallel-bar');
    var banner = $('train-verdict-banner');
    var cardSu = $('train-card-scaleup');
    var cardSo = $('train-card-scaleout');
    var cardPc = $('train-card-pcie');
    var tbody = document.querySelector('#train-strategy-table tbody');

    if (!tpSuite) {
      if (banner) banner.innerHTML = '';
      if (cardSu) cardSu.innerHTML = '';
      if (cardSo) cardSo.innerHTML = '';
      if (cardPc) cardPc.innerHTML = '';
      if (tbody) tbody.innerHTML = '';
      return;
    }

    // 1. Sync #train-parallel-bar pill active states
    if (bar) {
      var tpBtns = bar.querySelectorAll('[data-train-tp]');
      for (var i = 0; i < tpBtns.length; i++) {
        var aTp = Number(tpBtns[i].getAttribute('data-train-tp')) === tpSuite.tp_size;
        tpBtns[i].classList.toggle('active', aTp);
        tpBtns[i].setAttribute('aria-pressed', aTp ? 'true' : 'false');
      }
      var cpBtns = bar.querySelectorAll('[data-train-cp]');
      for (var j = 0; j < cpBtns.length; j++) {
        var aCp = Number(cpBtns[j].getAttribute('data-train-cp')) === tpSuite.cp_size;
        cpBtns[j].classList.toggle('active', aCp);
        cpBtns[j].setAttribute('aria-pressed', aCp ? 'true' : 'false');
      }
      var schBtns = bar.querySelectorAll('[data-train-scheme]');
      for (var k = 0; k < schBtns.length; k++) {
        var aSch = schBtns[k].getAttribute('data-train-scheme') === tpSuite.cp_scheme;
        schBtns[k].classList.toggle('active', aSch);
        schBtns[k].setAttribute('aria-pressed', aSch ? 'true' : 'false');
      }
      var spBtn = $('btn-train-sp-toggle');
      if (spBtn) {
        var spOn = Boolean(tpSuite.sp_enabled);
        spBtn.classList.toggle('active', spOn);
        spBtn.setAttribute('aria-pressed', spOn ? 'true' : 'false');
        spBtn.textContent = spOn ? 'SP: 开' : 'SP: 关';
      }
    }

    var evalPt = tpSuite.eval_point || tpSuite.active || {};
    var rec = tpSuite.recommended_strategy || {};
    var recSu = rec.scale_up || null;
    var recSo = rec.scale_out || null;

    // 2. Verdict banner
    if (banner) {
      var st = String(evalPt.feasible_status || 'info').toLowerCase();
      banner.style.borderLeftColor = st === 'fail'
        ? 'var(--color-fail)'
        : (st === 'warn' ? 'var(--color-warn)' : 'var(--color-pass)');

      var parts = [];
      if (tpSuite.world_size <= 1) {
        parts.push('当前训练单卡 1x -> 对比视图与策略矩阵按 P=' + tpSuite.p_ref + ' (TP=' + tpSuite.eval_tp + ', CP=' + tpSuite.eval_cp + ', ' + trainCpSchemeLabel(tpSuite.cp_scheme) + ') 仿真');
      } else {
        parts.push('当前训练并行: TP=' + tpSuite.tp_size + ' x CP=' + tpSuite.cp_size + ' (P=' + tpSuite.world_size + ', ' + trainCpSchemeLabel(tpSuite.cp_scheme) + (tpSuite.sp_enabled ? ', Megatron SP' : ', 无 SP') + ')');
      }
      if (tpSuite.crosses_scale_up_domain) {
        parts.push('[Scale-Up 域溢出] P=' + evalPt.world_size + ' > 单域上限 ' + tpSuite.scale_up_domain_size + ' 卡, CP 溢出至 ' + (tpSuite.scale_out_profile ? tpSuite.scale_out_profile.proto : 'Scale-Out RDMA'));
      } else {
        parts.push('域内互联: ' + (tpSuite.fabric_label || 'Scale-Up') + ' (单域上限 ' + tpSuite.scale_up_domain_size + ' 卡)');
      }
      if (evalPt.verdict_note) parts.push(evalPt.verdict_note);

      var tags = [];
      if (tpSuite.crosses_scale_up_domain) {
        tags.push('<span class="badge status-warn">跨 Scale-Up 域 -> Scale-Out RDMA</span>');
      } else {
        tags.push('<span class="badge status-info">Scale-Up 域内 (' + tpSuite.scale_up_domain_size + ' 卡)</span>');
      }
      if (recSu && recSu.label) {
        tags.push('<span class="badge ' + statusClass(recSu.status) + '" title="' + escapeHtml(recSu.reason || '') + '">域内推荐: ' + escapeHtml(recSu.label) + '</span>');
      }
      if (recSo && recSo.label) {
        tags.push('<span class="badge ' + statusClass(recSo.status) + '" title="' + escapeHtml(recSo.reason || '') + '">跨机推荐: ' + escapeHtml(recSo.label) + '</span>');
      }
      tags.push('<span class="badge ' + statusClass(evalPt.feasible_status) + '">' + escapeHtml(evalPt.feasible_label || statusLabelCn(evalPt.feasible_status)) + '</span>');

      banner.innerHTML =
        '<div class="banner-main">' +
          '<span class="banner-kicker">Training Parallelism (Fwd+Bwd | TP+SP / Ring / ZigZag / USP / MagiSparse)</span>' +
          '<span class="banner-text">' + mathHtml(parts.join(' | ')) + '</span>' +
        '</div>' +
        '<div class="banner-tags">' + tags.join('') + '</div>';
    }

    // 3. Three fabric comparison cards
    var fc = tpSuite.fabric_compare || {};
    var activeFab = !r.hw.has_nvlink
      ? 'pcie_only'
      : (tpSuite.crosses_scale_up_domain ? 'scale_out_rdma' : 'scale_up');
    renderTrainFabricCard(cardSu, fc.scale_up, 'scale_up', activeFab === 'scale_up', r, tpSuite);
    renderTrainFabricCard(cardSo, fc.scale_out_rdma, 'scale_out_rdma', activeFab === 'scale_out_rdma', r, tpSuite);
    renderTrainFabricCard(cardPc, fc.pcie_only, 'pcie_only', activeFab === 'pcie_only', r, tpSuite);

    // 4. Training strategy table (clickable rows)
    if (tbody) {
      var matrix = Array.isArray(tpSuite.strategy_matrix) ? tpSuite.strategy_matrix : [];
      var rowsHtml = [];
      for (var m = 0; m < matrix.length; m++) {
        var row = matrix[m];
        if (!row) continue;
        var ptAct = row.active || row.scale_up || {};
        var ptSu = row.scale_up || ptAct;
        var ptSo = row.scale_out_rdma || ptAct;
        var ptPc = row.pcie_only || ptAct;
        var isCur = (row.tp === tpSuite.tp_size && row.cp === tpSuite.cp_size && (row.cp <= 1 || row.cp_scheme === tpSuite.cp_scheme));
        var isRecSu = Boolean(recSu && recSu.id === row.id);
        var isRecSo = Boolean(recSo && recSo.id === row.id);
        var extraTag = '';
        if (isRecSu) extraTag += ' <span class="micro-tag tag-accent">域内推荐</span>';
        if (isRecSo) extraTag += ' <span class="micro-tag tag-pass">跨机推荐</span>';
        if (ptAct.topk_union_saturated) extraTag += ' <span class="micro-tag tag-warn">并集饱和</span>';
        if (ptAct.causal_load_imbalance_x > 1.05) extraTag += ' <span class="micro-tag tag-warn">失衡 ' + fmtNum(ptAct.causal_load_imbalance_x, 2) + 'x</span>';

        var effCls = ptAct.scaling_efficiency_pct >= 75 ? 'delta-pos' : (ptAct.scaling_efficiency_pct < 50 ? 'delta-neg' : 'delta-neutral');
        rowsHtml.push(
          '<tr data-train-row-tp="' + row.tp + '" data-train-row-cp="' + row.cp + '" data-train-row-scheme="' + escapeHtml(row.cp_scheme) + '" data-train-row-sp="' + (row.sp_enabled ? '1' : '0') + '" class="' + (isCur ? 'row-active' : '') + '" style="cursor:pointer" title="点击应用该训练并行策略 (' + escapeHtml(row.label) + ')">' +
            '<td><strong>' + escapeHtml(row.label) + '</strong>' + extraTag +
              '<br><span style="font-size:0.73rem;color:var(--text-muted)">TP=' + row.tp + ' x CP=' + row.cp + ' | 激活 ' + fmtNum(ptAct.act_mem_per_gpu_gib, 2) + ' GiB/卡</span>' +
            '</td>' +
            '<td class="mono"><strong>' + fmtNum(ptSu.train_net_speedup, 2) + 'x</strong><br><span style="font-size:0.73rem;color:var(--text-muted)">' + fmtLatencyMs(ptSu.t_total_ms) + ' | 通信 ' + fmtNum(ptSu.comm_overhead_pct, 1) + '%</span></td>' +
            '<td class="mono"><strong>' + fmtNum(ptSo.train_net_speedup, 2) + 'x</strong><br><span style="font-size:0.73rem;color:var(--text-muted)">' + fmtLatencyMs(ptSo.t_total_ms) + ' | 通信 ' + fmtNum(ptSo.comm_overhead_pct, 1) + '%</span></td>' +
            '<td class="mono">' + fmtNum(ptAct.comm_overhead_pct, 1) + '%<br><span style="font-size:0.73rem;color:var(--text-muted)">' + mathHtml('R_f ' + fmtRHideShort(ptAct.r_hide_fwd) + ' / R_b ' + fmtRHideShort(ptAct.r_hide_bwd)) + '</span></td>' +
            '<td class="mono"><span class="' + effCls + '">' + fmtNum(ptAct.scaling_efficiency_pct, 1) + '%</span><br><span style="font-size:0.73rem;color:var(--text-muted)">净加速 ' + fmtNum(ptAct.train_net_speedup, 2) + 'x</span></td>' +
            '<td><span class="badge ' + statusClass(ptAct.feasible_status) + '">' + escapeHtml(ptAct.feasible_label || statusLabelCn(ptAct.feasible_status)) + '</span><br><span class="mono" style="font-size:0.72rem;color:var(--text-muted)">PCIe ' + fmtNum(ptPc.train_net_speedup, 2) + 'x</span></td>' +
          '</tr>'
        );
      }
      tbody.innerHTML = rowsHtml.join('');
    }
  }

  function renderTabPdComm(r) {
    var pdPanel = $('pd-disagg-panel');
    var commGrid = $('comm-constraints-grid');
    var pd = r && r.pd_disagg ? r.pd_disagg : null;
    var commList = (r && Array.isArray(r.comm_constraints)) ? r.comm_constraints : [];

    // 1. #pd-disagg-panel
    if (pdPanel) {
      if (!pd) {
        pdPanel.innerHTML =
          '<div class="empty-state">' +
            '<p class="empty-state-title">当前引擎未返回 PD 分离仿真数据 (pd_disagg)</p>' +
          '</div>';
      } else {
        var pc = pd.prefix_cache_bw_gbs || {};
        var dp = pd.dp_attn_summary || {};
        var ssdOn = Boolean(r.cfg && r.cfg.ssd_offload);
        var hMaxPct = (typeof pc.h_max_rdma === 'number' && isFinite(pc.h_max_rdma))
          ? (pc.h_max_rdma * 100.0)
          : 0;
        var pdSt = statusClass(pd.feasible_status);
        var rdmaBwEff = fmtNum(pd.scale_out_bw_eff_gbs, 1);

        var heroCards = [
          {
            label: '单请求全量 KV 迁移量',
            val: fmtNum(pd.kv_transfer_gib_per_req, 2) + ' GiB',
            sub: Math.round(pd.kv_bytes_per_tok_model || 0) + ' B/tok | 批总量 ' + fmtNum(pd.kv_transfer_gb_batch, 2) + ' GB'
          },
          {
            label: 'Scale-Up 域内传输',
            val: fmtLatencyMs(pd.t_xfer_scaleup_ms),
            sub: '有效 ' + fmtNum(pd.scale_up_bw_eff_gbs, 0) + ' GB/s | 占 TTFT ' + fmtNum(pd.xfer_to_ttft_scaleup_pct, 1) + '%'
          },
          {
            label: 'Scale-Out RDMA 传输',
            val: fmtLatencyMs(pd.t_xfer_rdma_ms),
            sub: (pd.scale_out_proto || 'RDMA') + ' (' + rdmaBwEff + ' GB/s eff) | 400G ' + fmtLatencyMs(pd.t_xfer_rdma_400g_ms) + ' / 800G ' + fmtLatencyMs(pd.t_xfer_rdma_800g_ms)
          },
          {
            label: 'PCIe-Only 主机转发',
            val: fmtLatencyMs(pd.t_xfer_pcie_ms),
            sub: '跨机 PCIe 中转基线 (无 RDMA 直连参考)'
          },
          {
            label: '逐层流水暴露 TTFT',
            val: fmtLatencyMs(pd.t_exposed_pipeline_rdma_ms),
            sub: 'Prefill TTFT ' + fmtLatencyMs(pd.ttft_prefill_ms) + ' | RDMA 占比 ' + fmtNum(pd.xfer_to_ttft_rdma_pct, 1) + '%'
          },
          {
            label: 'MFlashKV 尾块热启动',
            val: fmtNum(pd.mflashkv_tail_warmup_mib, 1) + ' MiB',
            sub: (ssdOn ? 'SSD 卸载已开启 (<=512 MiB 上限) | RDMA ' : '未开 SSD 卸载 (全量 KV) | RDMA ') + fmtLatencyMs(pd.mflashkv_tail_warmup_t_rdma_ms)
          }
        ];

        var heroHtml = [];
        for (var hi = 0; hi < heroCards.length; hi++) {
          var hcSt = (hi === 2 || hi === 4) ? pdSt : (hi === 5 && ssdOn ? 'status-pass' : 'status-info');
          heroHtml.push(
            '<div class="pd-metric-card ' + hcSt + '">' +
              '<span class="pd-metric-label">' + mathHtml(heroCards[hi].label) + '</span>' +
              '<span class="pd-metric-val">' + mathHtml(heroCards[hi].val) + '</span>' +
              '<span class="pd-metric-sub">' + mathHtml(heroCards[hi].sub) + '</span>' +
            '</div>'
          );
        }

        var bwLawClass = (pc.h80 > (pc.rdma_bw_gbs || 40)) ? 'status-warn' : 'status-pass';
        var dpCls = dp.enabled ? 'status-pass' : (dp.fits_single_gpu_vram ? 'status-info' : 'status-warn');
        var dpSummaryText = (dp.enabled ? '已开启 DP-Attention' : 'DP-Attention 未开启') +
          ' | Attention TP 通信 0 us, KV 复制 1.0x, G_loc=' + fmtNum(dp.g_loc, 1) +
          ', MMA ' + fmtNum((dp.mma_util || 0) * 100, 1) + '% | ' +
          (dp.fits_single_gpu_vram ? '单卡 VRAM 可容纳' : '单卡 VRAM 紧张 (需 CP 或 MFlashKV)') +
          ' | ' + (dp.afd_note || 'AFD EP16 / INT8 Combine');

        pdPanel.innerHTML =
          '<div class="pd-panel-header">' +
            '<div class="pd-panel-title-wrap">' +
              '<span class="pd-panel-kicker">PD Disaggregation KV-Transfer &amp; Prefix-Cache Bandwidth Law</span>' +
              '<h3 class="pd-panel-title">Prefill-Decode 分离传输墙, Prefix-Cache 带宽定律与 DP-Attention / AFD</h3>' +
            '</div>' +
            '<div class="pd-panel-actions">' +
              '<span class="badge ' + pdSt + '">' + statusLabelCn(pd.feasible_status) + '</span>' +
              '<span class="badge status-info">建议 P:D = ' + escapeHtml(pd.recommended_p_to_d_ratio || '1:1') + '</span>' +
              '<button type="button" id="btn-pd-disagg-toggle" class="par-pill-btn' + (pd.enabled ? ' active' : '') + '" aria-pressed="' + (pd.enabled ? 'true' : 'false') + '">' +
                (pd.enabled ? 'PD 约束: 开' : 'PD 约束: 关') +
              '</button>' +
            '</div>' +
          '</div>' +
          '<div class="pd-hero-grid">' + heroHtml.join('') + '</div>' +
          '<div class="pd-subgrid">' +
            '<div class="pd-detail-box">' +
              '<div class="pd-panel-actions">' +
                '<span class="pd-detail-title">MSA2 App. A Eq. 28 Prefix-Cache 读带宽定律</span>' +
                '<span class="badge ' + bwLawClass + '">' + mathHtml('h_max(RDMA) = ' + fmtNum(hMaxPct, 1) + '%') + '</span>' +
              '</div>' +
              '<div class="pd-detail-text">' +
                mathHtml('h=50%: ' + fmtNum(pc.h50, 1) + ' GB/s | h=80%: ' + fmtNum(pc.h80, 1) + ' GB/s | h=90%: ' + fmtNum(pc.h90, 1) + ' GB/s vs RDMA ' + fmtNum(pc.rdma_bw_gbs, 1) + ' GB/s (吞吐 mu_p=' + fmtCompactInt(pc.mu_p_tok_s || 0) + ' tok/s)') +
              '</div>' +
            '</div>' +
            '<div class="pd-detail-box">' +
              '<div class="pd-panel-actions">' +
                '<span class="pd-detail-title">DP-Attention &amp; AFD EP16 协同摘要</span>' +
                '<span class="badge ' + dpCls + '">' + (dp.enabled ? 'DP-Attn ON' : 'DP-Attn OFF') + '</span>' +
              '</div>' +
              '<div class="pd-detail-text">' + mathHtml(dpSummaryText) + '</div>' +
            '</div>' +
          '</div>' +
          '<div class="pd-note-strip">' + mathHtml(pd.verdict_note || '') + '</div>';
      }
    }

    // 2. #comm-constraints-grid (all 6 CC1..CC6 cards)
    if (commGrid) {
      if (commList.length === 0) {
        commGrid.innerHTML =
          '<div class="empty-state">' +
            '<p class="empty-state-title">暂无 6 大通信约束卡片数据</p>' +
          '</div>';
        return;
      }

      var cardsHtml = [];
      for (var i = 0; i < commList.length; i++) {
        var c = commList[i];
        if (!c) continue;
        var sc = statusClass(c.status);
        var eqMain = c.formula_latex ? texHtml(c.formula_latex, true) : '';
        var eqLive = c.formula_live_latex ? ('<div class="constraint-eq-live">' + texHtml(c.formula_live_latex, false) + '</div>') : '';
        var eqBlock = (eqMain || eqLive)
          ? ('<div class="constraint-equation">' +
               '<span class="constraint-eq-label">Communication Law</span>' +
               '<div class="constraint-eq-math">' + eqMain + '</div>' +
               eqLive +
             '</div>')
          : '';

        cardsHtml.push(
          '<article class="comm-card ' + sc + '" data-comm-id="' + escapeHtml(c.id) + '">' +
            '<div class="comm-card-head">' +
              '<div class="comm-card-head-left">' +
                '<span class="comm-card-index ' + sc + '">CC' + c.index + '</span>' +
                '<div class="comm-card-title-wrap">' +
                  '<span class="comm-card-kicker">' + escapeHtml(c.kicker || ('COMM 0' + c.index)) + '</span>' +
                  '<h3 class="comm-card-title">' + mathHtml(c.name) + '</h3>' +
                '</div>' +
              '</div>' +
              '<div class="comm-card-badges">' +
                '<span class="badge status-info">' + escapeHtml(c.scope || 'Both') + '</span>' +
                '<span class="badge ' + sc + '">' + statusLabelCn(c.status) + '</span>' +
              '</div>' +
            '</div>' +
            '<div class="comm-card-metrics">' +
              '<div class="metric-box">' +
                '<span class="metric-box-label">当前实测 (Actual)</span>' +
                '<span class="metric-box-val">' + mathHtml(c.actual_str) + '</span>' +
              '</div>' +
              '<div class="metric-box">' +
                '<span class="metric-box-label">物理边界 (Limit)</span>' +
                '<span class="metric-box-val">' + mathHtml(c.limit_str) + '</span>' +
              '</div>' +
              '<div class="metric-box">' +
                '<span class="metric-box-label">判据裕度 (Margin)</span>' +
                '<span class="metric-box-val">' + mathHtml(c.margin_str) + '</span>' +
              '</div>' +
            '</div>' +
            eqBlock +
            '<div class="constraint-diagnosis">' +
              '<p class="diag-cause"><span class="diag-cause-label">瓶颈根因:</span>' + mathHtml(c.bottleneck_cause || '') + '</p>' +
            '</div>' +
            '<div class="constraint-mitigation">' +
              '<p class="mitigation-text">' + mathHtml(c.recommendation || '') + '</p>' +
              (c.ref_doc
                ? ('<div class="constraint-footer-row"><span class="ref-doc-tag">依据: ' + escapeHtml(c.ref_doc) + '</span></div>')
                : '') +
            '</div>' +
          '</article>'
        );
      }
      commGrid.innerHTML = cardsHtml.join('');
    }
  }

  // =========================================================================
  // Tab 6: Multi-Hardware Matrix & A/B Comparison
  // =========================================================================
  function renderTabMatrix(r, hwMatrix) {
    var list = hwMatrix || [];
    var counts = { ALL: list.length, Flagship: 0, Q1: 0, Q2: 0, Q3: 0 };
    for (var ci = 0; ci < list.length; ci++) {
      var qKey = list[ci].hw ? list[ci].hw.quadrant : '';
      if (counts[qKey] !== undefined) counts[qKey]++;
    }

    var activeFilter = state.matrixQuadrantFilter || 'ALL';
    var filtered = [];
    for (var fi = 0; fi < list.length; fi++) {
      if (activeFilter === 'ALL' || (list[fi].hw && list[fi].hw.quadrant === activeFilter)) {
        filtered.push(list[fi]);
      }
    }

    var matTp = Math.max(1, Number(r.cfg && r.cfg.tp_size) || 1);
    var matCp = Math.max(1, Number(r.cfg && r.cfg.cp_size) || 1);
    var matIsPar = (matTp * matCp > 1);
    var matLayoutNote = matIsPar ? (' [按活跃布局 TP' + matTp + 'xCP' + matCp + ' 每卡口径统计]') : ' [按单卡 1x1 口径统计]';

    var titleEl = $('matrix-card-title');
    if (titleEl) {
      titleEl.textContent = list.length + ' 款 GPU / NPU 同构横向体检矩阵' + (matIsPar ? (' (TP' + matTp + 'xCP' + matCp + ')') : '');
    }
    var descEl = $('matrix-card-desc');
    if (descEl) {
      if (activeFilter === 'ALL') {
        descEl.textContent = '实时在 ' + list.length + ' 款内置芯片 (' +
          counts.Flagship + ' Flagship / ' + counts.Q1 + ' Q1 / ' +
          counts.Q2 + ' Q2 / ' + counts.Q3 + ' Q3) 上同步评估当前 Attention 配置' + matLayoutNote + ', 点击任意行切换目标芯片';
      } else {
        var names = [];
        for (var ni = 0; ni < filtered.length; ni++) {
          names.push(filtered[ni].hw.short_name || filtered[ni].hw.name);
        }
        descEl.textContent = '当前筛选: ' + activeFilter + ' (' + filtered.length + ' / ' + list.length +
          ' 款) - ' + names.join(', ') + matLayoutNote + ' | 点击任意行切换目标芯片';
      }
    }

    var filterBtns = document.querySelectorAll('#matrix-quadrant-filters .filter-pill[data-quadrant]');
    for (var bi = 0; bi < filterBtns.length; bi++) {
      var btn = filterBtns[bi];
      var q = btn.getAttribute('data-quadrant') || 'ALL';
      var isAct = (q === activeFilter);
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-pressed', isAct ? 'true' : 'false');
      var baseLbl = (q === 'ALL') ? '全部' : q;
      if (counts[q] !== undefined) {
        btn.textContent = baseLbl + ' (' + counts[q] + ')';
      }
    }

    var tbody = document.querySelector('#hw-matrix-table tbody');
    if (tbody) {
      var rowsHtml = [];
      for (var i = 0; i < filtered.length; i++) {
        var row = filtered[i];
        var isCurrent = !state.hwIsCustomOverride && row.hw.id === state.selectedHwId;
        var bwdLatMs = row.full_result ? row.full_result.bwd_train.t_bwd_total_ms : 0;
        var smemSt = row.bwd_smem_status === 'PASS' ? 'pass' : (row.bwd_smem_status === 'WARN' ? 'warn' : 'fail');
        var passSt = row.fail_count === 0 ? (row.warn_count === 0 ? 'pass' : 'warn') : 'fail';
        var precBadge = row.meta.fwd_prec_fallback
          ? ('<span class="badge status-warn">' + escapeHtml(row.meta.effective_fwd_prec) + ' (回退)</span>')
          : ('<span class="badge status-info">' + escapeHtml(row.meta.effective_fwd_prec) + '</span>');

        var microTags = [];
        if (row.hw.fa_gen) {
          microTags.push('<span class="micro-tag tag-accent">' + escapeHtml(row.hw.fa_gen) + '</span>');
        }
        if (row.hw.tmem_kib > 0) {
          microTags.push('<span class="micro-tag tag-pass">TMEM ' + row.hw.tmem_kib + 'K</span>');
        }
        if (row.hw.has_2cta_mma) {
          microTags.push('<span class="micro-tag tag-accent">2-CTA</span>');
        }
        if (row.hw.has_nvlink) {
          microTags.push('<span class="micro-tag">' + escapeHtml(row.hw.scale_up_proto || 'Scale-Up') + '</span>');
        } else {
          microTags.push('<span class="micro-tag tag-warn">PCIe-Only</span>');
        }
        var microTagsHtml = microTags.length > 0
          ? ('<div class="hw-micro-tags">' + microTags.join('') + '</div>')
          : '';

        var rowSsd = row.full_result ? getSsdTelemetry(row.full_result) : null;
        var rowParAct = (matIsPar && row.full_result && row.full_result.inference_parallel)
          ? row.full_result.inference_parallel.active
          : null;
        var rowSingleKv = (typeof row.kv_gib_single_gpu === 'number' && isFinite(row.kv_gib_single_gpu))
          ? row.kv_gib_single_gpu
          : row.kv_gib;
        var rowActiveKv = (typeof row.active_kv_gib === 'number' && isFinite(row.active_kv_gib))
          ? row.active_kv_gib
          : (row.full_result ? getActivePerGpuKvGib(row.full_result) : rowSingleKv);
        var rowSingleBs = (typeof row.bs_max_single_gpu === 'number' && isFinite(row.bs_max_single_gpu))
          ? row.bs_max_single_gpu
          : (row.full_result
            ? getUsableBsMax(row.full_result)
            : getUsableBsMax({ memory_storage: { bs_max_vram: row.bs_max_vram, kv_gib_single: rowSingleKv / Math.max(1, r.cfg.B || 1) }, hw: row.hw }));
        var rowUsableBs = (typeof row.active_bs_max === 'number' && isFinite(row.active_bs_max))
          ? row.active_bs_max
          : (row.full_result
            ? getUsableBsMax(row.full_result, rowParAct)
            : rowSingleBs);
        var rowKvSub;
        if (matIsPar) {
          rowKvSub = (r.cfg && r.cfg.ssd_offload ? 'HBM ' : '') + fmtNum(rowActiveKv, 2) + 'G/卡 (单卡 ' + fmtNum(rowSingleKv, 1) + 'G, B=' + rowSingleBs + ')';
        } else {
          rowKvSub = (r.cfg && r.cfg.ssd_offload && rowSsd)
            ? ('HBM ' + fmtNum(rowActiveKv, 2) + 'G / 逻辑 ' + fmtNum(rowSsd.fullLogGib, 1) + 'G')
            : (fmtNum(rowActiveKv, 2) + ' GiB');
        }
        var rowActiveAi = (matIsPar && typeof row.active_decode_ai === 'number' && isFinite(row.active_decode_ai))
          ? row.active_decode_ai
          : ((matIsPar && rowParAct && typeof rowParAct.ai_dec_loc === 'number' && isFinite(rowParAct.ai_dec_loc))
            ? rowParAct.ai_dec_loc
            : row.decode_ai);
        var rowActiveDecLaMs = (matIsPar && typeof row.active_decode_lookahead_ms === 'number' && isFinite(row.active_decode_lookahead_ms))
          ? row.active_decode_lookahead_ms
          : ((matIsPar && rowParAct && typeof rowParAct.dec_lookahead_model_ms === 'number' && isFinite(rowParAct.dec_lookahead_model_ms))
            ? rowParAct.dec_lookahead_model_ms
            : row.decode_lookahead_ms);
        var rowDecLaText = fmtLatencyMs(rowActiveDecLaMs) +
          (matIsPar && Math.abs(rowActiveDecLaMs - row.decode_lookahead_ms) > 1e-6
            ? (' (单卡 ' + fmtLatencyMs(row.decode_lookahead_ms) + ')')
            : '');
        var rowAiSub = (matIsPar && Math.abs(rowActiveAi - row.decode_ai) > 0.05)
          ? ('利用 ' + fmtNum(row.peak_util_pct, 1) + '% | 单卡 AI ' + fmtNum(row.decode_ai, 1))
          : ('利用 ' + fmtNum(row.peak_util_pct, 1) + '%');
        rowsHtml.push(
          '<tr data-hw-id="' + escapeHtml(row.hw.id) + '" class="' + (isCurrent ? 'row-active' : '') + '" style="cursor:pointer" title="点击切换至 ' + escapeHtml(row.hw.name) + '">' +
            '<td><strong>' + escapeHtml(row.hw.name) + '</strong><br><span style="font-size:0.74rem;color:var(--text-muted)">' + escapeHtml(row.hw.quadrant_label) + '</span>' + microTagsHtml + '</td>' +
            '<td>' + precBadge + '</td>' +
            '<td class="mono">' + fmtNum(rowActiveAi, 1) + ' / ' + fmtNum(row.ridge_fwd, 0) + '<br><span style="font-size:0.74rem;color:var(--text-muted)">' + rowAiSub + '</span></td>' +
            '<td><span class="badge ' + statusClass(bottleneckStatus(row.decode_bottleneck)) + '">' + escapeHtml(bottleneckShort(row.decode_bottleneck)) + '</span><br><span class="mono" style="font-size:0.74rem;color:var(--text-muted)">' + mathHtml(rowDecLaText) + '</span></td>' +
            '<td class="mono"><span class="badge ' + statusClass(smemSt) + '">' + escapeHtml(row.bwd_smem_status) + '</span> ' + Math.round(row.bwd_smem_kib) + '/' + row.hw.smem_kib + 'K<br><span style="font-size:0.74rem;color:var(--text-muted)">' + mathHtml('Bwd ' + fmtLatencyMs(bwdLatMs)) + '</span></td>' +
            '<td class="num">' + rowUsableBs + (matIsPar ? (' <span style="font-size:0.70rem;color:var(--text-muted)">(TP' + matTp + 'xCP' + matCp + ')</span>') : '') + '<br><span style="font-size:0.74rem;color:var(--text-muted)">' + rowKvSub + '</span></td>' +
            '<td><span class="badge ' + statusClass(passSt) + '">' + row.pass_count + ' / 7</span></td>' +
          '</tr>'
        );
      }
      tbody.innerHTML = rowsHtml.join('');
    }

    renderABCompare(r);
  }

  function renderABCompare(currentResult) {
    var container = $('ab-compare-container');
    var clearBtn = $('btn-clear-snapshot');
    var badge = $('snapshot-badge');
    if (!container) return;

    if (!state.snapshotA) {
      if (clearBtn) clearBtn.classList.add('hidden');
      if (badge) badge.classList.add('hidden');
      container.innerHTML =
        '<div class="empty-state">' +
          '<p class="empty-state-title">尚未保存基准方案 A</p>' +
          '<p class="empty-state-desc">请点击顶部工具栏的 "保存为基准 A/B 对比" 按钮记录当前配置, 随后切换架构预设或调整维度参数即可查看差异对比.</p>' +
        '</div>';
      return;
    }

    if (clearBtn) clearBtn.classList.remove('hidden');
    if (badge) badge.classList.remove('hidden');

    var ns = getNS();
    if (!ns.Engine || typeof ns.Engine.compareConfigs !== 'function') return;

    var snap = state.snapshotA;
    var diff = ns.Engine.compareConfigs(snap.cfg, snap.hw, currentResult.cfg, currentResult.hw);
    var a = diff.a;
    var b = diff.b;

    function fmtDeltaRatio(valB, valA, higherIsBetter, unitSuffix) {
      if (!isFinite(valA) || !isFinite(valB)) return '<span class="delta-neutral">--</span>';
      if (Math.abs(valB - valA) < 1e-6) return '<span class="delta-neutral">0.0% (持平)</span>';
      if (Math.abs(valA) < 1e-9) {
        var clsZ = (higherIsBetter ? valB > valA : valB < valA) ? 'delta-pos' : 'delta-neg';
        return '<span class="' + clsZ + '">' + (valB > valA ? '+' : '') + fmtNum(valB - valA, 2) + (unitSuffix || '') + '</span>';
      }
      var ratio = valB / valA;
      var pct = (ratio - 1.0) * 100.0;
      var improved = higherIsBetter ? (valB > valA) : (valB < valA);
      var cls = improved ? 'delta-pos' : 'delta-neg';
      var sign = pct > 0 ? '+' : '';
      if (!higherIsBetter && ratio > 1e-9 && ratio < 1.0) {
        return '<span class="' + cls + '">' + sign + fmtNum(pct, 1) + '% (B/A ' + fmtNum(ratio, 2) + 'x, 降 ' + fmtNum(1.0 / ratio, 2) + 'x)</span>';
      }
      return '<span class="' + cls + '">' + sign + fmtNum(pct, 1) + '% (B/A ' + fmtNum(ratio, 2) + 'x)</span>';
    }

    function fmtDeltaAbs(valB, valA, higherIsBetter, digits, suffix) {
      var d = valB - valA;
      if (Math.abs(d) < 1e-6) return '<span class="delta-neutral">0</span>';
      var improved = higherIsBetter ? (d > 0) : (d < 0);
      var cls = improved ? 'delta-pos' : 'delta-neg';
      var sign = d > 0 ? '+' : '';
      return '<span class="' + cls + '">' + sign + fmtNum(d, digits) + (suffix || '') + '</span>';
    }

    var aReqPf = (typeof a.fwd_prefill.pflops_req_total === 'number' && isFinite(a.fwd_prefill.pflops_req_total))
      ? a.fwd_prefill.pflops_req_total
      : (a.fwd_prefill.pflops_total / Math.max(1, a.cfg.B || 1));
    var bReqPf = (typeof b.fwd_prefill.pflops_req_total === 'number' && isFinite(b.fwd_prefill.pflops_req_total))
      ? b.fwd_prefill.pflops_req_total
      : (b.fwd_prefill.pflops_total / Math.max(1, b.cfg.B || 1));
    var bwdTotalDelta = fmtDeltaRatio(b.bwd_train.ai_active_total, a.bwd_train.ai_active_total, true);
    var bwdInnerRatio = (diff.deltas && typeof diff.deltas.bwd_ai_inner_ratio === 'number' && isFinite(diff.deltas.bwd_ai_inner_ratio))
      ? diff.deltas.bwd_ai_inner_ratio
      : ((a.bwd_train.ai_active_inner > 1e-9) ? (b.bwd_train.ai_active_inner / a.bwd_train.ai_active_inner) : null);
    var bwdInnerSubHtml = (bwdInnerRatio !== null && isFinite(bwdInnerRatio))
      ? ('<br><span style="font-size:0.73rem;color:var(--text-muted)">内层 B/A ' + fmtNum(bwdInnerRatio, 2) + 'x (' + fmtSignedPct((bwdInnerRatio - 1.0) * 100.0, 1) + ')</span>')
      : '';
    var preEffA = (typeof a.fwd_prefill.t_total_eff_ms === 'number' && isFinite(a.fwd_prefill.t_total_eff_ms))
      ? a.fwd_prefill.t_total_eff_ms
      : a.fwd_prefill.t_total_ms;
    var preEffB = (typeof b.fwd_prefill.t_total_eff_ms === 'number' && isFinite(b.fwd_prefill.t_total_eff_ms))
      ? b.fwd_prefill.t_total_eff_ms
      : b.fwd_prefill.t_total_ms;

    var parActA = ((Number(a.cfg.tp_size) || 1) * (Number(a.cfg.cp_size) || 1) > 1 && a.inference_parallel)
      ? a.inference_parallel.active
      : null;
    var parActB = ((Number(b.cfg.tp_size) || 1) * (Number(b.cfg.cp_size) || 1) > 1 && b.inference_parallel)
      ? b.inference_parallel.active
      : null;
    var kvActA = getActivePerGpuKvGib(a);
    var kvActB = getActivePerGpuKvGib(b);
    var bsActA = getUsableBsMax(a, parActA);
    var bsActB = getUsableBsMax(b, parActB);
    var anyParAb = Boolean(parActA || parActB);

    var decAiActA = (parActA && typeof parActA.ai_dec_loc === 'number' && isFinite(parActA.ai_dec_loc))
      ? parActA.ai_dec_loc
      : a.fwd_decode.ai_exact;
    var decAiActB = (parActB && typeof parActB.ai_dec_loc === 'number' && isFinite(parActB.ai_dec_loc))
      ? parActB.ai_dec_loc
      : b.fwd_decode.ai_exact;
    var decAiDiffsSingle = Boolean(
      (parActA && Math.abs(decAiActA - a.fwd_decode.ai_exact) > 0.05) ||
      (parActB && Math.abs(decAiActB - b.fwd_decode.ai_exact) > 0.05)
    );

    var decSerActA = (parActA && typeof parActA.dec_total_model_ms === 'number' && isFinite(parActA.dec_total_model_ms))
      ? parActA.dec_total_model_ms
      : a.fwd_decode.t_total_serial_ms;
    var decSerActB = (parActB && typeof parActB.dec_total_model_ms === 'number' && isFinite(parActB.dec_total_model_ms))
      ? parActB.dec_total_model_ms
      : b.fwd_decode.t_total_serial_ms;

    var decLaActA = (parActA && typeof parActA.dec_lookahead_model_ms === 'number' && isFinite(parActA.dec_lookahead_model_ms))
      ? parActA.dec_lookahead_model_ms
      : a.fwd_decode.t_lookahead_crit_ms;
    var decLaActB = (parActB && typeof parActB.dec_lookahead_model_ms === 'number' && isFinite(parActB.dec_lookahead_model_ms))
      ? parActB.dec_lookahead_model_ms
      : b.fwd_decode.t_lookahead_crit_ms;

    var preActMsA = (parActA && typeof parActA.pre_total_ms === 'number' && isFinite(parActA.pre_total_ms))
      ? parActA.pre_total_ms
      : preEffA;
    var preActMsB = (parActB && typeof parActB.pre_total_ms === 'number' && isFinite(parActB.pre_total_ms))
      ? parActB.pre_total_ms
      : preEffB;

    var abRows = [
      {
        metric: decAiDiffsSingle ? 'Decode AI (FLOPs/B, 按活跃 TP/CP)' : 'Decode AI (FLOPs/B)',
        va: fmtNum(decAiActA, 2),
        vaSub: (parActA && Math.abs(decAiActA - a.fwd_decode.ai_exact) > 0.05) ? ('单卡基线 ' + fmtNum(a.fwd_decode.ai_exact, 2)) : undefined,
        vb: fmtNum(decAiActB, 2),
        vbSub: (parActB && Math.abs(decAiActB - b.fwd_decode.ai_exact) > 0.05) ? ('单卡基线 ' + fmtNum(b.fwd_decode.ai_exact, 2)) : undefined,
        delta: fmtDeltaRatio(decAiActB, decAiActA, true)
      },
      {
        metric: anyParAb ? 'Decode 串行延迟 (按活跃 TP/CP)' : 'Decode 串行延迟',
        va: fmtLatencyMs(decSerActA),
        vaSub: parActA ? ('单卡基线 ' + fmtLatencyMs(a.fwd_decode.t_total_serial_ms)) : undefined,
        vb: fmtLatencyMs(decSerActB),
        vbSub: parActB ? ('单卡基线 ' + fmtLatencyMs(b.fwd_decode.t_total_serial_ms)) : undefined,
        delta: fmtDeltaRatio(decSerActB, decSerActA, false)
      },
      {
        metric: anyParAb ? 'Decode 前瞻关键路径 (按活跃 TP/CP)' : 'Decode 前瞻关键路径',
        va: fmtLatencyMs(decLaActA),
        vaSub: parActA ? ('单卡基线 ' + fmtLatencyMs(a.fwd_decode.t_lookahead_crit_ms)) : undefined,
        vb: fmtLatencyMs(decLaActB),
        vbSub: parActB ? ('单卡基线 ' + fmtLatencyMs(b.fwd_decode.t_lookahead_crit_ms)) : undefined,
        delta: fmtDeltaRatio(decLaActB, decLaActA, false)
      },
      {
        metric: anyParAb ? 'Prefill 端到端耗时 (按活跃 TP/CP)' : 'Prefill 端到端耗时',
        va: fmtLatencyMs(preActMsA),
        vaSub: parActA
          ? ('单卡基线 ' + fmtLatencyMs(preEffA) + ' | 净加速 ' + fmtNum(parActA.pre_net_speedup, 2) + 'x')
          : bottleneckShort(a.fwd_prefill.bottleneck),
        vb: fmtLatencyMs(preActMsB),
        vbSub: parActB
          ? ('单卡基线 ' + fmtLatencyMs(preEffB) + ' | 净加速 ' + fmtNum(parActB.pre_net_speedup, 2) + 'x')
          : bottleneckShort(b.fwd_prefill.bottleneck),
        delta: fmtDeltaRatio(preActMsB, preActMsA, false)
      },
      {
        metric: (a.cfg.B > 1 || b.cfg.B > 1) ? 'Prefill 批次计算量 (PFLOPs)' : 'Prefill 总计算量 (PFLOPs)',
        va: fmtNum(a.fwd_prefill.pflops_total, 2) + ' (' + fmtPrefillSpeedup(a.fwd_prefill.speedup_vs_dense_flops, 1) + ')',
        vaSub: (a.cfg.B > 1 ? ('B=' + a.cfg.B + ' 批次 | 单请求 ' + fmtNum(aReqPf, 2) + ' PF | ') : '') + '单卡 ' + fmtLatencyMs(preEffA) + ' (' + bottleneckShort(a.fwd_prefill.bottleneck) + ')',
        vb: fmtNum(b.fwd_prefill.pflops_total, 2) + ' (' + fmtPrefillSpeedup(b.fwd_prefill.speedup_vs_dense_flops, 1) + ')',
        vbSub: (b.cfg.B > 1 ? ('B=' + b.cfg.B + ' 批次 | 单请求 ' + fmtNum(bReqPf, 2) + ' PF | ') : '') + '单卡 ' + fmtLatencyMs(preEffB) + ' (' + bottleneckShort(b.fwd_prefill.bottleneck) + ')',
        delta: fmtDeltaRatio(b.fwd_prefill.pflops_total, a.fwd_prefill.pflops_total, false)
      },
      {
        metric: '反向 Bwd AI (综合 / 内层)',
        va: fmtNum(a.bwd_train.ai_active_total, 1) + ' FLOP/B',
        vaSub: '内层 ' + fmtNum(a.bwd_train.ai_active_inner, 1),
        vb: fmtNum(b.bwd_train.ai_active_total, 1) + ' FLOP/B',
        vbSub: '内层 ' + fmtNum(b.bwd_train.ai_active_inner, 1),
        delta: bwdTotalDelta + bwdInnerSubHtml
      },
      {
        metric: '反向 SMEM 占用 (保守 KiB)',
        va: fmtNum(a.bwd_train.smem.smem_cons_kib, 0) + ' KiB (' + a.bwd_train.smem_status + ')',
        vb: fmtNum(b.bwd_train.smem.smem_cons_kib, 0) + ' KiB (' + b.bwd_train.smem_status + ')',
        delta: fmtDeltaAbs(b.bwd_train.smem.smem_cons_kib, a.bwd_train.smem.smem_cons_kib, false, 0, ' KiB')
      },
      {
        metric: anyParAb
          ? ((a.cfg.ssd_offload || b.cfg.ssd_offload) ? '每卡 KV 显存 (按活跃 TP/CP) & B_max' : '每卡 KV Cache 显存 (GiB) & B_max')
          : ((a.cfg.ssd_offload || b.cfg.ssd_offload) ? 'KV 显存 (HBM 驻留 / 逻辑) & B_max' : 'KV Cache 显存 (GiB) & B_max'),
        va: a.cfg.ssd_offload
          ? (fmtNum(kvActA, 2) + (parActA ? 'G/卡 HBM (B=' : 'G HBM / 逻辑 ' + fmtNum(getSsdTelemetry(a).fullLogGib, 1) + 'G (B=') + bsActA + ')')
          : (fmtNum(kvActA, 2) + (parActA ? ' GiB/卡 (B=' : ' GiB (B=') + bsActA + ')'),
        vaSub: parActA ? ('单卡基线 ' + fmtNum(a.memory_storage.kv_gib_bin, 2) + 'G (B=' + getUsableBsMax(a) + ')') : undefined,
        vb: b.cfg.ssd_offload
          ? (fmtNum(kvActB, 2) + (parActB ? 'G/卡 HBM (B=' : 'G HBM / 逻辑 ' + fmtNum(getSsdTelemetry(b).fullLogGib, 1) + 'G (B=') + bsActB + ')')
          : (fmtNum(kvActB, 2) + (parActB ? ' GiB/卡 (B=' : ' GiB (B=') + bsActB + ')'),
        vbSub: parActB ? ('单卡基线 ' + fmtNum(b.memory_storage.kv_gib_bin, 2) + 'G (B=' + getUsableBsMax(b) + ')') : undefined,
        delta: fmtDeltaRatio(kvActB, kvActA, false)
      },
      {
        metric: 'SSD 4 KiB 读放大 RAF',
        va: fmtNum(a.memory_storage.ssd_raf, 2) + 'x',
        vb: fmtNum(b.memory_storage.ssd_raf, 2) + 'x',
        delta: fmtDeltaAbs(b.memory_storage.ssd_raf, a.memory_storage.ssd_raf, false, 2, 'x')
      },
      {
        metric: '七重硬件约束通过数',
        va: a.meta.pass_count + ' / 7',
        vb: b.meta.pass_count + ' / 7',
        delta: fmtDeltaAbs(b.meta.pass_count, a.meta.pass_count, true, 0, ' 项')
      }
    ];

    var rowsHtml = [];
    for (var i = 0; i < abRows.length; i++) {
      var ar = abRows[i];
      var vaCell = mathHtml(ar.va) + (ar.vaSub ? ('<br><span style="font-size:0.73rem;color:var(--text-muted)">' + mathHtml(ar.vaSub) + '</span>') : '');
      var vbCell = mathHtml(ar.vb) + (ar.vbSub ? ('<br><span style="font-size:0.73rem;color:var(--text-muted)">' + mathHtml(ar.vbSub) + '</span>') : '');
      rowsHtml.push(
        '<tr>' +
          '<td><strong>' + mathHtml(ar.metric) + '</strong></td>' +
          '<td class="num">' + vaCell + '</td>' +
          '<td class="num">' + vbCell + '</td>' +
          '<td class="num">' + ar.delta + '</td>' +
        '</tr>'
      );
    }

    var nLblA = ns.Engine.formatContextLabel(a.cfg.N);
    var nLblB = ns.Engine.formatContextLabel(b.cfg.N);
    var curLabel = getPresetDisplayName(state.activePresetId) + ' @ ' + b.hw.short_name;
    var extraMetaA = (a.cfg.ssd_offload ? ' | MFlashKV' : '') + (a.cfg.swa_enabled ? (' | SWA W=' + fmtWindowShort(a.cfg.swa_window)) : '');
    var extraMetaB = (b.cfg.ssd_offload ? ' | MFlashKV' : '') + (b.cfg.swa_enabled ? (' | SWA W=' + fmtWindowShort(b.cfg.swa_window)) : '');
    var colMetaA = 'B=' + (a.cfg.B || 1) + ', N_q=' + (a.cfg.N_q || 1) + ', TP=' + (a.cfg.tp_size || 1) + ', CP=' + (a.cfg.cp_size || 1);
    var colMetaB = 'B=' + (b.cfg.B || 1) + ', N_q=' + (b.cfg.N_q || 1) + ', TP=' + (b.cfg.tp_size || 1) + ', CP=' + (b.cfg.cp_size || 1);

    container.innerHTML =
      '<div class="ab-header-bar">' +
        '<div class="ab-summary-box">' +
          '<span class="ab-summary-title">方案 A (基准快照): ' + escapeHtml(snap.label) + '</span>' +
          '<span class="ab-summary-meta">' + mathHtml(a.cfg.mode + ' | L=' + a.cfg.L + ' | ' + a.cfg.H_q + 'Q/' + a.cfg.H_kv + 'KV | ' + a.cfg.d_k + '/' + a.cfg.d_v + ' | N=' + nLblA + ' | ' + colMetaA + ' | ' + a.meta.effective_fwd_prec + extraMetaA) + '</span>' +
        '</div>' +
        '<div class="ab-summary-box">' +
          '<span class="ab-summary-title">方案 B (当前实时): ' + escapeHtml(curLabel) + '</span>' +
          '<span class="ab-summary-meta">' + mathHtml(b.cfg.mode + ' | L=' + b.cfg.L + ' | ' + b.cfg.H_q + 'Q/' + b.cfg.H_kv + 'KV | ' + b.cfg.d_k + '/' + b.cfg.d_v + ' | N=' + nLblB + ' | ' + colMetaB + ' | ' + b.meta.effective_fwd_prec + extraMetaB) + '</span>' +
        '</div>' +
      '</div>' +
      '<div class="table-wrap">' +
        '<table class="data-table">' +
          '<thead>' +
            '<tr>' +
              '<th>核心对比维度</th>' +
              '<th class="num">方案 A (基准)<br><span style="font-size:0.72rem;font-weight:400;color:var(--text-muted)">' + mathHtml(colMetaA) + '</span></th>' +
              '<th class="num">方案 B (当前)<br><span style="font-size:0.72rem;font-weight:400;color:var(--text-muted)">' + mathHtml(colMetaB) + '</span></th>' +
              '<th class="num">变化 Delta (B/A)</th>' +
            '</tr>' +
          '</thead>' +
          '<tbody>' + rowsHtml.join('') + '</tbody>' +
        '</table>' +
      '</div>';
  }

  // =========================================================================
  // Dynamic Formula-Strip Hydration (Tab 3 / 4 / 5 active branch equations)
  // =========================================================================
  function setFormulaStripTex(id, tex) {
    var el = $(id);
    if (!el || !tex) return;
    el.setAttribute('data-latex', tex);
    el.innerHTML = texHtml(tex, false);
  }

  function renderFormulaStrips(r) {
    if (!r || !r.cfg) return;
    var cfg = r.cfg;
    var meta = r.meta || {};
    var bwdPrec = String(meta.effective_bwd_prec || cfg.bwd_prec || 'BF16');
    var bCoeff = (bwdPrec === 'FP8') ? 1 : ((bwdPrec === 'FP32') ? 4 : 2);
    var ratioFactor = (bCoeff + 8) / bCoeff; // BF16: 5, FP8: 9, FP32: 3

    // Tab 3: Backward traversal crossover & GEMM count
    var isSharedBwd = (r.bwd_train && typeof r.bwd_train.g_over_bk_star === 'number' && typeof r.bwd_train.g_over_bk_star_shared === 'number')
      ? (Math.abs(r.bwd_train.g_over_bk_star - r.bwd_train.g_over_bk_star_shared) < 1e-6)
      : Boolean(cfg.shared_kv && !cfg.mla_absorbed);
    var bwdRatioTex;
    if (!cfg.sparse_enabled) {
      bwdRatioTex = '\\mathrm{Dense\\;FA\\;Bwd}:\\; q_{\\mathrm{amort}} = B_r,\\; k_{\\mathrm{amort}} = B_c';
    } else if (isSharedBwd) {
      bwdRatioTex = '\\left(\\frac{G}{B_k}\\right)^*_{\\mathrm{shared},\\,' + bwdPrec + '} = \\frac{' + ratioFactor + ' d_k}{' + ratioFactor + ' d_k + d_v}';
    } else {
      bwdRatioTex = '\\left(\\frac{G}{B_k}\\right)^*_{\\mathrm{sep},\\,' + bwdPrec + '} = \\frac{' + ratioFactor + '(d_k + d_v)}{' + ratioFactor + ' d_k + d_v}';
    }
    setFormulaStripTex('formula-strip-bwd-ratio', bwdRatioTex);

    var bwdGemmTex = cfg.recompute_p
      ? '\\mathrm{FLOPs}_{\\mathrm{bwd}} = 2 H_q E (3 d_k + 2 d_v)\\;\\mathrm{(5\\text{-}GEMM)}'
      : '\\mathrm{FLOPs}_{\\mathrm{bwd}} = 2 H_q E (2 d_k + 2 d_v)\\;\\mathrm{(4\\text{-}GEMM,\\;2\\times Fwd)}';
    setFormulaStripTex('formula-strip-bwd-gemm', bwdGemmTex);

    // Tab 4: Scaling cap & Indexer block count
    var hasTopo = Boolean(cfg.layer_topology && Array.isArray(cfg.layer_topology.groups));
    var scalingCapTex;
    if (!cfg.sparse_enabled) {
      if (hasTopo) {
        scalingCapTex = 'S_{\\max} = \\frac{L}{\\sum_{g \\in \\mathrm{pre},\\,\\mathrm{global}} L_g / C_{\\mathrm{kv},g}}';
      } else if (cfg.swa_enabled && cfg.swa_layer_ratio >= 0.999) {
        scalingCapTex = 'S_{\\mathrm{pre}} \\sim \\frac{N}{2 W}\\;\\mathrm{(Pure\\;SWA\\;}O(NW)\\mathrm{)}';
      } else if (cfg.swa_enabled) {
        scalingCapTex = 'S_{\\max} = \\frac{L}{L_{\\mathrm{full}}}';
      } else if (cfg.kv_seq_compress > 1) {
        scalingCapTex = 'S_{\\max} = C_{\\mathrm{kv}}';
      } else {
        scalingCapTex = '\\mathrm{FLOPs}_{\\mathrm{dense}} = 2 L H_q (d_k + d_v) E_{\\mathrm{dense}}\\;(S_{\\max} = 1)';
      }
    } else if (cfg.indexer_enabled && cfg.H_I > 0) {
      scalingCapTex = hasTopo
        ? 'S_{\\max} = \\frac{L}{L_{\\mathrm{idx,eq}}}\\frac{H_q (d_k + d_v)}{H_I d_I}'
        : 'S_{\\max} = \\frac{L}{L_{\\mathrm{idx,eq}}}\\frac{C_{\\mathrm{idx}} H_q (d_k + d_v)}{H_I d_I}';
    } else {
      scalingCapTex = 'S_{\\mathrm{pre}} \\sim \\frac{N}{2 k B_k}\\;\\mathrm{(Indexer\\;OFF)}';
    }
    setFormulaStripTex('formula-strip-scaling-cap', scalingCapTex);

    var scalingIdxTex;
    var hsiAppStrip = (r.indexer && typeof r.indexer.hsi_applicable === 'boolean')
      ? r.indexer.hsi_applicable
      : (cfg.hsi_pool > 0);
    if (!cfg.sparse_enabled) {
      scalingIdxTex = '\\mathrm{Sparse\\;OFF}\\;(N_{\\mathrm{blk}} = 0)';
    } else if (!cfg.indexer_enabled || !(cfg.H_I > 0)) {
      scalingIdxTex = '\\mathrm{Indexer\\;OFF}\\;(N_{\\mathrm{blk}} = 0)';
    } else if (hasTopo && hsiAppStrip) {
      scalingIdxTex = 'N_{\\mathrm{blk}}^{\\mathrm{HSI}} = \\left\\lceil \\frac{\\min(N, P_{\\mathrm{HSI}})}{B_k} \\right\\rceil,\\; N_{\\mathrm{blk}}^{\\mathrm{full}} = \\left\\lceil \\frac{N_{\\mathrm{full}}}{B_k} \\right\\rceil';
    } else if (hasTopo) {
      scalingIdxTex = 'N_{\\mathrm{blk}}^{\\mathrm{full}} = \\left\\lceil \\frac{N_{\\mathrm{full}}}{B_k} \\right\\rceil' + (cfg.packed_32bit_topk ? ' \\le 2^{16}' : '');
    } else if (cfg.hsi_pool > 0) {
      scalingIdxTex = 'N_{\\mathrm{blk}} = \\left\\lceil \\frac{\\min(N / C_{\\mathrm{kv}},\\, P_{\\mathrm{HSI}})}{B_k} \\right\\rceil' + (cfg.packed_32bit_topk ? ' \\le 2^{16}' : '');
    } else {
      scalingIdxTex = 'N_{\\mathrm{blk}} = \\left\\lceil \\frac{N / C_{\\mathrm{kv}}}{B_k} \\right\\rceil' + (cfg.packed_32bit_topk ? ' \\le 2^{16}' : '');
    }
    setFormulaStripTex('formula-strip-scaling-idx', scalingIdxTex);

    // Tab 5: Parallelism KV dup & multi-branch step hide ratio
    var parDupTex = '\\mathrm{dup}_{\\mathrm{KV}} = \\frac{\\mathrm{TP} \\cdot \\lceil H_{\\mathrm{kv}} / \\mathrm{TP} \\rceil}{H_{\\mathrm{kv}}}';
    setFormulaStripTex('formula-strip-parallel-dup', parDupTex);

    var isMultiBranch = Boolean(hasTopo || (cfg.swa_enabled && cfg.swa_layer_ratio > 0 && cfg.swa_layer_ratio < 1));
    var parHideTex = isMultiBranch
      ? 'R_{\\mathrm{hide,step}} = \\min_{j} \\frac{c_j}{d_j},\\; t_{\\mathrm{exp}} = \\sum_j w_j h_j [d_j - c_j]_+'
      : 'R_{\\mathrm{hide,step}} = \\frac{T_{\\mathrm{comp,step}}}{T_{\\mathrm{comm,step}}}';
    setFormulaStripTex('formula-strip-parallel-hide', parHideTex);
  }

  // =========================================================================
  // Utilities: Snapshot, Export/Import JSON, Share URL, Tabs, Reset
  // =========================================================================
  function saveSnapshotA() {
    if (!state.lastResult) return;
    var cfgCopy = JSON.parse(JSON.stringify(state.lastResult.cfg));
    var hwCopy = JSON.parse(JSON.stringify(state.lastResult.hw));
    var label = getPresetDisplayName(state.activePresetId) + ' @ ' + hwCopy.short_name;
    state.snapshotA = {
      label: label,
      cfg: cfgCopy,
      hw: hwCopy,
      savedAt: new Date().toLocaleTimeString()
    };
    renderABCompare(state.lastResult);
    showToast('已冻结方案 A: ' + label + ' (可在 Tab 6 查看 A/B 差异)');
  }

  function clearSnapshotA() {
    state.snapshotA = null;
    if (state.lastResult) renderABCompare(state.lastResult);
    showToast('已清除基准方案 A');
  }

  function exportConfigJson() {
    if (!state.lastResult) return;
    var payload = {
      version: 1,
      exportedAt: new Date().toISOString(),
      presetId: state.activePresetId,
      hwId: state.selectedHwId,
      hwIsCustomOverride: state.hwIsCustomOverride,
      config: state.lastResult.cfg,
      hardware: state.lastResult.hw
    };
    var blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'attn_codesign_config.json';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    showToast('已导出配置文件: attn_codesign_config.json');
  }

  function handleImportFile(file) {
    if (!file) return;
    var reader = new FileReader();
    reader.onload = function (ev) {
      try {
        var data = JSON.parse(String(ev.target.result || '{}'));
        var rawCfg = data.config || data.cfg || data;
        if (!rawCfg || typeof rawCfg !== 'object' || !(Number(rawCfg.H_q) > 0)) {
          showToast('JSON 格式无效: 缺少有效的 Attention 配置字段');
          return;
        }
        var hydrated = hydrateExternalConfig(rawCfg);
        var ns = getNS();
        if (data.hwId) {
          state.selectedHwId = normalizeHwId(data.hwId);
          setSelectValue($('hw-select'), state.selectedHwId);
        }
        if (data.hardware && typeof data.hardware === 'object') {
          state.hw = Object.assign({}, ns.PRESETS.getHardwareById(state.selectedHwId), data.hardware);
          state.hwIsCustomOverride = Boolean(data.hwIsCustomOverride);
        } else {
          state.hw = ns.PRESETS.getHardwareById(state.selectedHwId);
          state.hwIsCustomOverride = false;
        }
        applyHwToForm(state.hw);
        state.activePresetId = data.presetId || 'custom';
        if (state.activePresetId !== 'custom') state.lastPresetId = state.activePresetId;
        applyConfigToForm(hydrated.cfg);
        highlightActivePresetPill(state.activePresetId);
        recalculate();
        var impTv = (state.lastResult && state.lastResult.meta && state.lastResult.meta.topology_validation && state.lastResult.meta.topology_validation.status !== 'none')
          ? state.lastResult.meta.topology_validation
          : hydrated.topologyValidation;
        if (impTv && (!impTv.valid || (Array.isArray(impTv.errors) && impTv.errors.length > 0))) {
          showToast('导入 JSON 含非法 layer_topology: ' + formatTopoValidationSummary(impTv, 3), 5000);
        } else if (impTv && Array.isArray(impTv.warnings) && impTv.warnings.length > 0) {
          showToast('已导入 JSON (拓扑告警): ' + formatTopoValidationSummary(impTv, 3), 4200);
        } else if (hydrated.missingCount > 0) {
          showToast('已导入部分 JSON 配置 (其余 ' + hydrated.missingCount + ' 项缺省字段已按中性默认值重置)', 3400);
        } else {
          showToast('已成功导入 JSON 配置');
        }
      } catch (err) {
        showToast('导入失败: 无法解析 JSON 文件');
      }
    };
    reader.readAsText(file);
  }

  function shareUrl() {
    if (!state.lastResult) return;
    var payload = {
      p: state.activePresetId,
      h: state.selectedHwId,
      hc: state.hwIsCustomOverride ? 1 : 0,
      c: state.lastResult.cfg
    };
    if (state.hwIsCustomOverride || state.selectedHwId === 'custom_hw') {
      payload.hw = state.lastResult.hw;
    }
    var encoded = encodeHashPayload(payload);
    var newHash = '#cfg=' + encoded;
    try {
      if (root.history && typeof root.history.replaceState === 'function') {
        root.history.replaceState(null, '', newHash);
      } else {
        root.location.hash = newHash;
      }
    } catch (e) {
      root.location.hash = newHash;
    }

    var shareStr = root.location.href;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      navigator.clipboard.writeText(shareStr).then(function () {
        showToast('分享链接已编码至 URL 并复制到剪贴板');
      }).catch(function () {
        fallbackCopyText(shareStr);
      });
    } else {
      fallbackCopyText(shareStr);
    }
  }

  function fallbackCopyText(text) {
    try {
      var ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      var ok = document.execCommand('copy');
      document.body.removeChild(ta);
      showToast(ok ? '分享链接已复制到剪贴板' : '已更新浏览器地址栏 Hash, 请直接复制 URL');
    } catch (e) {
      showToast('已更新浏览器地址栏 Hash, 请直接复制 URL');
    }
  }

  function switchTab(tabId) {
    state.activeTab = tabId;
    var btns = document.querySelectorAll('#main-tabs .tab-btn');
    for (var i = 0; i < btns.length; i++) {
      var isMatch = btns[i].getAttribute('data-tab') === tabId;
      btns[i].classList.toggle('active', isMatch);
      btns[i].setAttribute('aria-selected', isMatch ? 'true' : 'false');
    }
    var panels = document.querySelectorAll('.tab-panel');
    for (var j = 0; j < panels.length; j++) {
      panels[j].classList.toggle('active', panels[j].id === tabId);
    }
    renderCharts();
  }

  function openCustomHwPanel() {
    var panel = $('custom-hw-panel');
    if (!panel) return;
    panel.open = true;
    setSidebarOpen(true);
    panel.classList.add('panel-highlight');
    setTimeout(function () {
      panel.classList.remove('panel-highlight');
    }, 1400);
    if (typeof panel.scrollIntoView === 'function') {
      panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
    var firstInp = $('hw-vram');
    if (firstInp) firstInp.focus();
  }

  // =========================================================================
  // Event Binding
  // =========================================================================
  function bindEvents() {
    // 1. Preset Pills
    var pillBox = $('preset-pills');
    if (pillBox) {
      pillBox.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.preset-pill');
        if (!btn) return;
        var pid = btn.getAttribute('data-preset-id');
        if (!pid) return;
        if (pid === 'custom') {
          markCustomPreset();
          if (state.lastResult) renderTabOverview(state.lastResult);
          showToast('已切换至自定义配置模式, 可自由调整左侧参数');
        } else {
          loadArchPreset(pid, false);
        }
      });
    }

    // 2. Hardware Selector & Custom HW Button & Reset
    var hwSel = $('hw-select');
    if (hwSel) {
      hwSel.addEventListener('change', function () {
        selectHardware(hwSel.value, false);
      });
    }
    var btnCustomHw = $('btn-custom-hw');
    if (btnCustomHw) {
      btnCustomHw.addEventListener('click', openCustomHwPanel);
    }
    var btnHwReset = $('btn-hw-reset');
    if (btnHwReset) {
      btnHwReset.addEventListener('click', function () {
        selectHardware(state.selectedHwId, true);
        showToast('已恢复 ' + state.hw.name + ' 默认硬件规格');
      });
    }

    // 3. Mode Smart Sync (#inp-mode) - All 11 Attention Paradigms
    var modeSel = $('inp-mode');
    if (modeSel) {
      modeSel.addEventListener('change', function () {
        if (state.syncing) return;
        var mode = modeSel.value;
        var hqCur = Math.max(1, numVal('inp-Hq', 64));
        var hkvCur = Math.max(1, numVal('inp-Hkv', 1));
        state.syncing = true;
        try {
          // Reset stale mode-specific flags cleanly before applying target mode defaults
          var nsMode = getNS();
          var modePreset = (nsMode.PRESETS && MODE_TO_PRESET_ID[mode])
            ? nsMode.PRESETS.getArchById(MODE_TO_PRESET_ID[mode])
            : null;
          setInputValue('inp-swa-enabled', false);
          setInputValue('inp-swa-ratio', 0);
          setInputValue('inp-kv-seq-compress', 1);
          setInputValue('inp-local-swa-window', 0);
          setInputValue('inp-kv-extra-bytes', 0);
          setInputValue('inp-mla-absorbed', false);
          setInputValue('inp-hsi-pool', 0);
          setInputValue('inp-cl-kv', 1.0);
          setInputValue('inp-cl-idx', 0.0);
          setInputValue('inp-ced-ratio', 1.0);
          setInputValue('inp-lookahead', 0);
          state.extraCfg.idx_record_extra_bytes = 0;
          state.extraCfg.d_k_train = null;
          state.extraCfg.d_v_train = null;
          state.extraCfg.local_tokens = 0;
          state.extraCfg.H_Ik = 1;
          state.extraCfg.d_model = null;
          state.extraCfg.packed_32bit_topk = null;
          state.extraCfg.layer_topology = null;
          state.topologyExitedReason = null;

          if (mode === 'MHA') {
            setInputValue('inp-Hkv', hqCur);
            setInputValue('inp-shared-kv', false);
            setInputValue('inp-vo-rope', false);
            setInputValue('inp-sparse', false);
            setInputValue('inp-indexer', false);
          } else if (mode === 'GQA') {
            if (hkvCur <= 1 || hkvCur >= hqCur) {
              setInputValue('inp-Hkv', Math.min(8, hqCur));
            }
            setInputValue('inp-shared-kv', false);
            setInputValue('inp-vo-rope', false);
            setInputValue('inp-sparse', false);
            setInputValue('inp-indexer', false);
          } else if (mode === 'MQA') {
            setInputValue('inp-Hkv', 1);
            setInputValue('inp-shared-kv', false);
            setInputValue('inp-vo-rope', false);
            setInputValue('inp-sparse', false);
            setInputValue('inp-indexer', false);
          } else if (mode === 'SWA') {
            if (hkvCur <= 1 || hkvCur >= hqCur) {
              setInputValue('inp-Hkv', Math.min(8, hqCur));
            }
            setInputValue('inp-shared-kv', false);
            setInputValue('inp-vo-rope', false);
            setInputValue('inp-swa-enabled', true);
            setInputValue('inp-swa-window', clamp(numVal('inp-swa-window', 4096), 128, 8192));
            setInputValue('inp-swa-ratio', 0.75);
            setInputValue('inp-sparse', false);
            setInputValue('inp-indexer', false);
          } else if (mode === 'MLA') {
            setInputValue('inp-Hkv', 1);
            setInputValue('inp-dk', 576);
            setInputValue('inp-dv', 512);
            setInputValue('inp-shared-kv', true);
            setInputValue('inp-mla-absorbed', true);
            setInputValue('inp-vo-rope', false);
            setInputValue('inp-sparse', false);
            setInputValue('inp-indexer', false);
            state.extraCfg.d_k_train = 192;
            state.extraCfg.d_v_train = 128;
          } else if (mode === 'DSA') {
            setInputValue('inp-Hkv', 1);
            setInputValue('inp-dk', 576);
            setInputValue('inp-dv', 512);
            setInputValue('inp-shared-kv', true);
            setInputValue('inp-mla-absorbed', true);
            setInputValue('inp-vo-rope', false);
            setInputValue('inp-kv-extra-bytes', 80);
            state.extraCfg.idx_record_extra_bytes = 4;
            state.extraCfg.d_k_train = 192;
            state.extraCfg.d_v_train = 128;
            setInputValue('inp-sparse', true);
            setInputValue('inp-Bk', 1);
            setInputValue('inp-k', 2048);
            setInputValue('inp-indexer', true);
            setInputValue('inp-HI', 64);
            setInputValue('inp-dI', 128);
            setInputValue('inp-Cidx', 1);
            setInputValue('inp-idx-prec', 'FP8');
            setInputValue('inp-lookahead', 0);
          } else if (mode === 'MSA_v1') {
            if (hkvCur <= 1 || hkvCur >= hqCur) {
              setInputValue('inp-Hkv', Math.min(4, hqCur));
            }
            setInputValue('inp-shared-kv', false);
            setInputValue('inp-vo-rope', false);
            setInputValue('inp-sparse', true);
            setInputValue('inp-Bk', 128);
            setInputValue('inp-k', 16);
            setInputValue('inp-indexer', true);
            setInputValue('inp-HI', 4);
            setInputValue('inp-dI', 128);
            setInputValue('inp-Cidx', 1);
            setInputValue('inp-idx-prec', 'BF16');
            state.extraCfg.local_tokens = 128;
          } else if (mode === 'MSA2') {
            setInputValue('inp-Hkv', 1);
            setInputValue('inp-shared-kv', true);
            setInputValue('inp-vo-rope', false);
            setInputValue('inp-sparse', true);
            setInputValue('inp-Bk', 16);
            setInputValue('inp-k', 128);
            setInputValue('inp-indexer', true);
            setInputValue('inp-HI', 16);
            setInputValue('inp-dI', 128);
            setInputValue('inp-Cidx', 4);
            setInputValue('inp-idx-prec', 'FP4s');
            setInputValue('inp-lookahead', 2);
            state.extraCfg.local_tokens = 16;
          } else if (mode === 'CSA') {
            setInputValue('inp-Hkv', 1);
            setInputValue('inp-dk', 512);
            setInputValue('inp-dv', 512);
            setInputValue('inp-shared-kv', true);
            setInputValue('inp-vo-rope', true);
            setInputValue('inp-kv-seq-compress', 4);
            setInputValue('inp-local-swa-window', 128);
            setInputValue('inp-kv-extra-bytes', 72);
            setInputValue('inp-sparse', true);
            setInputValue('inp-Bk', 1);
            setInputValue('inp-k', 1024);
            setInputValue('inp-indexer', true);
            setInputValue('inp-HI', 64);
            setInputValue('inp-dI', 128);
            setInputValue('inp-Cidx', 4);
            setInputValue('inp-idx-prec', 'MXFP4');
            setInputValue('inp-lookahead', 0);
          } else if (mode === 'HCA') {
            setInputValue('inp-Hkv', 1);
            setInputValue('inp-dk', 512);
            setInputValue('inp-dv', 512);
            setInputValue('inp-shared-kv', true);
            setInputValue('inp-vo-rope', true);
            setInputValue('inp-kv-seq-compress', 128);
            setInputValue('inp-local-swa-window', 128);
            setInputValue('inp-kv-extra-bytes', 72);
            setInputValue('inp-sparse', false);
            setInputValue('inp-indexer', false);
            setInputValue('inp-HI', 0);
            setInputValue('inp-Cidx', 1);
            setInputValue('inp-lookahead', 0);
          } else if (mode === 'CSA2') {
            setInputValue('inp-L', 40);
            setInputValue('inp-Hkv', 1);
            setInputValue('inp-dk', 512);
            setInputValue('inp-dv', 512);
            setInputValue('inp-shared-kv', true);
            setInputValue('inp-mla-absorbed', false);
            setInputValue('inp-vo-rope', true);
            setInputValue('inp-kv-prec', 'FP4s');
            setInputValue('inp-local-swa-window', 128);
            setInputValue('inp-sparse', true);
            setInputValue('inp-Bk', 8);
            setInputValue('inp-k', 64);
            setInputValue('inp-indexer', true);
            setInputValue('inp-HI', 32);
            setInputValue('inp-dI', 128);
            setInputValue('inp-Cidx', 1);
            setInputValue('inp-idx-prec', 'MXFP4');
            setInputValue('inp-hsi-pool', 16384);
            setInputValue('inp-cl-kv', 0.125);
            setInputValue('inp-cl-idx', 0.8);
            setInputValue('inp-ced-ratio', 0.5);
            if (modePreset && modePreset.config && modePreset.config.layer_topology) {
              state.extraCfg.layer_topology = clonePlain(modePreset.config.layer_topology);
            }
          }

          // Restore canonical preset d_model when head geometry matches target paradigm
          if (modePreset && modePreset.config && typeof modePreset.config.d_model === 'number' && isFinite(modePreset.config.d_model)) {
            if (hqCur === modePreset.config.H_q && numVal('inp-dv', 0) === modePreset.config.d_v) {
              state.extraCfg.d_model = Math.round(modePreset.config.d_model);
            } else if (mode === 'CSA2' || mode === 'MLA' || mode === 'DSA' || mode === 'CSA' || mode === 'HCA') {
              if (hqCur === modePreset.config.H_q) {
                state.extraCfg.d_model = Math.round(modePreset.config.d_model);
              }
            }
          }
          if (state.baseCfg) {
            state.baseCfg.d_model = state.extraCfg.d_model;
            state.baseCfg.d_k_train = state.extraCfg.d_k_train;
            state.baseCfg.d_v_train = state.extraCfg.d_v_train;
            state.baseCfg.local_tokens = state.extraCfg.local_tokens;
            state.baseCfg.H_Ik = state.extraCfg.H_Ik;
            state.baseCfg.idx_record_extra_bytes = state.extraCfg.idx_record_extra_bytes;
            state.baseCfg.packed_32bit_topk = state.extraCfg.packed_32bit_topk;
            state.baseCfg.layer_topology = state.extraCfg.layer_topology ? clonePlain(state.extraCfg.layer_topology) : null;
          }

          syncAllSlidersFromInputs();
          syncSliderFromTarget('inp-swa-window');
          syncSwaWindowPresets(numVal('inp-swa-window', 4096));
          updateHkvHint();
          updateBkHint();
          updateDependentControlStates();
        } finally {
          state.syncing = false;
        }
        markCustomPreset();
        recalculate();
      });
    }

    // 4. Bidirectional Range Sliders (data-sync-target, including log2 #inp-N-range & #inp-swa-window-range)
    var sliders = document.querySelectorAll('input[type="range"][data-sync-target]');
    for (var i = 0; i < sliders.length; i++) {
      (function (rangeEl) {
        var targetId = rangeEl.getAttribute('data-sync-target');
        var targetEl = $(targetId);
        if (!targetEl) return;

        rangeEl.addEventListener('input', function () {
          if (state.syncing) return;
          state.syncing = true;
          try {
            var val;
            if (rangeEl.getAttribute('data-scale') === 'log2') {
              val = Math.round(Math.pow(2, Number(rangeEl.value)));
              targetEl.value = String(val);
              syncContextQuickChips(val);
            } else {
              targetEl.value = rangeEl.value;
            }
            if (targetId === 'inp-swa-window') {
              syncSwaWindowPresets(numVal('inp-swa-window', 4096));
            }
            if (targetId === 'inp-Hq' && strVal('inp-mode', '') === 'MHA') {
              setInputValue('inp-Hkv', numVal('inp-Hq', 64));
            }
            if (targetId === 'inp-dk' || targetId === 'inp-dv') {
              state.extraCfg.d_k_train = null;
              state.extraCfg.d_v_train = null;
            }
            if (targetId === 'inp-lru-hit') {
              state.lruUiEdited = true;
            }
            if (TOPOLOGY_BREAKING_INPUTS[targetId]) {
              clearTopologyWithNotice(targetId);
            }
            updateHkvHint();
          } finally {
            state.syncing = false;
          }
          markCustomPreset();
          scheduleRecalculate();
        });
      })(sliders[i]);
    }

    // 5. Quick Context Length Chips (#n-quick-chips) & SWA Window Presets (#swa-window-presets)
    var nChips = $('n-quick-chips');
    if (nChips) {
      nChips.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.chip-btn[data-n]');
        if (!btn) return;
        var nVal = Number(btn.getAttribute('data-n'));
        if (!isFinite(nVal)) return;
        state.syncing = true;
        try {
          setInputValue('inp-N', nVal);
          syncSliderFromTarget('inp-N');
          syncContextQuickChips(nVal);
        } finally {
          state.syncing = false;
        }
        markCustomPreset();
        recalculate();
      });
    }

    var swaChips = $('swa-window-presets');
    if (swaChips) {
      swaChips.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.chip-btn[data-swa-w]');
        if (!btn || btn.disabled) return;
        var wVal = clamp(Number(btn.getAttribute('data-swa-w')), 16, 8192);
        if (!isFinite(wVal)) return;
        state.syncing = true;
        try {
          setInputValue('inp-swa-window', wVal);
          syncSliderFromTarget('inp-swa-window');
          syncSwaWindowPresets(wVal);
        } finally {
          state.syncing = false;
        }
        markCustomPreset();
        recalculate();
      });
    }

    // 6. All Sidebar Form Controls (#param-form)
    var form = $('param-form');
    if (form) {
      form.addEventListener('submit', function (ev) {
        ev.preventDefault();
      });

      var onFormEdit = function (ev) {
        if (state.syncing) return;
        var target = ev.target;
        if (!target || !target.id) return;
        if (target.type === 'range') return; // Handled by dedicated slider listener
        if (target.id === 'inp-mode') return; // Handled by dedicated mode listener

        // Hardware Custom Override Panel Inputs (#hw-*)
        if (target.id.indexOf('hw-') === 0) {
          if (target.id === 'hw-native-fp8' && target.checked && numVal('hw-fp8', 0) <= 0) {
            setInputValue('hw-fp8', Number((numVal('hw-bf16', 500) * 2).toFixed(1)));
          }
          if (target.id === 'hw-native-fp4' && target.checked && numVal('hw-fp4', 0) <= 0) {
            var baseFp8 = numVal('hw-fp8', 0) || (numVal('hw-bf16', 500) * 2);
            setInputValue('hw-fp4', Number((baseFp8 * 2).toFixed(1)));
          }
          if (target.id === 'hw-has-nvlink' && target.checked && numVal('hw-nvlink', 0) <= 0) {
            var nsHw = getNS();
            var baseHw = nsHw.PRESETS ? nsHw.PRESETS.getHardwareById(state.selectedHwId) : null;
            var fallbackSuBw = (baseHw && baseHw.nvlink_gbs > 0) ? baseHw.nvlink_gbs : 900;
            setInputValue('hw-nvlink', fallbackSuBw);
          }
          if (target.id === 'hw-nvlink') {
            setInputValue('hw-has-nvlink', numVal('hw-nvlink', 0) > 0);
          }
          state.hwIsCustomOverride = true;
          scheduleRecalculate();
          return;
        }

        // Dependent controls & hints
        if (target.id === 'inp-Hq' && strVal('inp-mode', '') === 'MHA') {
          setInputValue('inp-Hkv', numVal('inp-Hq', 64));
        }
        if (target.id === 'inp-dk' || target.id === 'inp-dv') {
          state.extraCfg.d_k_train = null;
          state.extraCfg.d_v_train = null;
        }
        if (target.id === 'inp-lru-hit') {
          state.lruUiEdited = true;
        }
        if (target.id === 'inp-Bk' || target.id === 'inp-k' || target.id === 'inp-local-swa-window') {
          syncTopologyOverridesFromDom(target.id);
        }
        if (TOPOLOGY_BREAKING_INPUTS[target.id]) {
          clearTopologyWithNotice(target.id);
        }
        if (target.id === 'inp-N') {
          syncContextQuickChips(numVal('inp-N', 131072));
        }
        if (target.id === 'inp-swa-enabled' && target.checked && numVal('inp-swa-ratio', 0) <= 0) {
          setInputValue('inp-swa-ratio', 0.75);
          syncSliderFromTarget('inp-swa-ratio');
        }
        if (target.id === 'inp-swa-window') {
          var clampedW = clamp(numVal('inp-swa-window', 4096), 16, 8192);
          if (ev.type === 'change' && clampedW !== numVal('inp-swa-window', 4096)) {
            setInputValue('inp-swa-window', clampedW);
          }
          syncSwaWindowPresets(clampedW);
        }
        if (target.id === 'inp-indexer' && target.checked && numVal('inp-HI', 0) <= 0) {
          setInputValue('inp-HI', 16);
        }

        syncSliderFromTarget(target.id);
        updateHkvHint();
        updateBkHint();
        updateDependentControlStates();
        markCustomPreset();
        scheduleRecalculate();
      };

      form.addEventListener('input', onFormEdit);
      form.addEventListener('change', onFormEdit);
    }

    // 7. Tabs Navigation (#main-tabs) & KPI / Sidebar Shortcuts
    var tabsNav = $('main-tabs');
    if (tabsNav) {
      tabsNav.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.tab-btn[data-tab]');
        if (!btn) return;
        switchTab(btn.getAttribute('data-tab'));
      });
    }

    var kpiPassCard = $('kpi-constraints-pass');
    if (kpiPassCard) {
      var jumpToConstraints = function () {
        switchTab('tab-overview');
        var anchor = $('constraints-toolbar') || $('constraints-grid');
        if (anchor && typeof anchor.scrollIntoView === 'function') {
          anchor.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      };
      kpiPassCard.addEventListener('click', jumpToConstraints);
      kpiPassCard.addEventListener('keydown', function (ev) {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          jumpToConstraints();
        }
      });
    }

    var chipSsd = $('meta-chip-ssd');
    if (chipSsd) {
      var jumpToSsdCard = function () {
        var grpSys = $('group-system');
        if (grpSys) grpSys.open = true;
        setSidebarOpen(true);
        var resCard = $('ssd-residency-card') || grpSys;
        if (resCard) {
          resCard.classList.add('panel-highlight');
          setTimeout(function () {
            resCard.classList.remove('panel-highlight');
          }, 1400);
          if (typeof resCard.scrollIntoView === 'function') {
            resCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          }
        }
      };
      chipSsd.addEventListener('click', jumpToSsdCard);
      chipSsd.addEventListener('keydown', function (ev) {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          jumpToSsdCard();
        }
      });
    }

    var chipSwa = $('meta-chip-swa');
    if (chipSwa) {
      chipSwa.style.cursor = 'pointer';
      chipSwa.addEventListener('click', function () {
        var grpArch = $('group-arch');
        if (grpArch) grpArch.open = true;
        setSidebarOpen(true);
        var subSwa = $('subblock-swa-compress') || $('inp-swa-enabled');
        if (subSwa && typeof subSwa.scrollIntoView === 'function') {
          subSwa.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      });
    }

    var chipPar = $('meta-chip-par');
    if (chipPar) {
      chipPar.style.cursor = 'pointer';
      chipPar.addEventListener('click', function () {
        switchTab('tab-parallel');
      });
    }

    // 7b. Tab 1 Constraints Toolbar, Grid Interactions & Detail Modal
    var cStatusFilters = $('constraints-status-filters');
    if (cStatusFilters) {
      cStatusFilters.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.filter-pill[data-c-status]');
        if (!btn) return;
        var st = btn.getAttribute('data-c-status') || 'all';
        if (state.constraintsStatusFilter === st) return;
        state.constraintsStatusFilter = st;
        if (state.lastResult) {
          renderConstraintsToolbar(state.lastResult);
          renderConstraints(state.lastResult);
        }
      });
    }

    var cJumpPills = $('constraints-jump-pills');
    if (cJumpPills) {
      cJumpPills.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.c-jump-pill[data-jump-constraint]');
        if (!btn) return;
        var cid = btn.getAttribute('data-jump-constraint');
        if (!cid) return;
        if (state.constraintsStatusFilter !== 'all') {
          state.constraintsStatusFilter = 'all';
          if (state.lastResult) {
            renderConstraintsToolbar(state.lastResult);
            renderConstraints(state.lastResult);
          }
        }
        var card = document.querySelector('#constraints-grid .constraint-card[data-constraint-id="' + cid + '"]');
        if (card) {
          if (typeof card.scrollIntoView === 'function') {
            card.scrollIntoView({ behavior: 'smooth', block: 'center' });
          }
          card.classList.add('card-highlight');
          setTimeout(function () {
            card.classList.remove('card-highlight');
          }, 1300);
        }
      });
    }

    var cViewToggle = $('constraints-view-toggle');
    if (cViewToggle) {
      cViewToggle.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.seg-btn[data-view]');
        if (!btn) return;
        var mode = btn.getAttribute('data-view') || 'expanded';
        if (state.constraintsViewMode === mode) return;
        state.constraintsViewMode = mode;
        if (state.lastResult) {
          renderConstraintsToolbar(state.lastResult);
          renderConstraints(state.lastResult);
        }
      });
    }

    var cGrid = $('constraints-grid');
    if (cGrid) {
      cGrid.addEventListener('click', function (ev) {
        var inspectBtn = ev.target.closest('[data-open-constraint]');
        if (inspectBtn) {
          openConstraintModal(inspectBtn.getAttribute('data-open-constraint'));
          return;
        }
        var jumpTabBtn = ev.target.closest('[data-jump-tab]');
        if (jumpTabBtn) {
          var targetTab = jumpTabBtn.getAttribute('data-jump-tab');
          if (targetTab) switchTab(targetTab);
          return;
        }
        if (state.constraintsViewMode === 'compact') {
          var card = ev.target.closest('.constraint-card[data-constraint-id]');
          if (card) {
            openConstraintModal(card.getAttribute('data-constraint-id'));
          }
        }
      });
    }

    var modalEl = $('constraint-detail-modal');
    if (modalEl) {
      modalEl.addEventListener('click', function (ev) {
        if (ev.target === modalEl) {
          closeConstraintModal();
        }
      });
    }
    var btnModalClose = $('btn-modal-close');
    if (btnModalClose) btnModalClose.addEventListener('click', closeConstraintModal);
    var btnModalPrev = $('btn-modal-prev');
    if (btnModalPrev) btnModalPrev.addEventListener('click', function () { stepConstraintModal(-1); });
    var btnModalNext = $('btn-modal-next');
    if (btnModalNext) btnModalNext.addEventListener('click', function () { stepConstraintModal(1); });

    var modalBody = $('modal-constraint-body');
    if (modalBody) {
      modalBody.addEventListener('click', function (ev) {
        var jumpBtn = ev.target.closest('[data-modal-jump-tab]');
        if (jumpBtn) {
          var tTab = jumpBtn.getAttribute('data-modal-jump-tab');
          closeConstraintModal();
          if (tTab) switchTab(tTab);
          return;
        }
        var hwRow = ev.target.closest('tr[data-modal-hw-id]');
        if (hwRow) {
          var hwId = hwRow.getAttribute('data-modal-hw-id');
          if (hwId) selectHardware(hwId, false);
        }
      });
    }

    // 7c. Tab 2 Hardware Envelope Mode Pills & Cross-GPU Table
    var envModePills = $('envelope-mode-pills');
    if (envModePills) {
      envModePills.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.seg-btn[data-env-mode]');
        if (!btn) return;
        var mode = btn.getAttribute('data-env-mode') || 'dual';
        if (state.envelopeChartMode === mode) return;
        state.envelopeChartMode = mode;
        syncEnvelopeModePills();
        renderCharts();
      });
    }
    var btnEnvToggle = $('btn-envelope-toggle-all');
    if (btnEnvToggle) {
      btnEnvToggle.addEventListener('click', function () {
        state.envelopeShowAll = !state.envelopeShowAll;
        if (state.lastResult) {
          renderHwEnvelopeTable(state.lastResult, state.lastHwMatrix || []);
        }
      });
    }
    var envTable = $('hw-envelope-table');
    if (envTable) {
      envTable.addEventListener('click', function (ev) {
        var tr = ev.target.closest('tr[data-hw-id]');
        if (!tr) return;
        var hwId = tr.getAttribute('data-hw-id');
        if (hwId) selectHardware(hwId, false);
      });
    }

    // 7d. Tab 5 3-Lens Bar, Inference/Training Parallelism, PD/Comm & Tab 3 Bridge
    var parLensBar = $('par-lens-bar');
    if (parLensBar) {
      parLensBar.addEventListener('click', function (ev) {
        var btn = ev.target.closest('[data-par-lens]');
        if (!btn) return;
        var lens = btn.getAttribute('data-par-lens') || 'inference';
        switchParallelLens(lens);
      });
    }
    var parCommSummary = $('par-comm-wall-summary');
    if (parCommSummary) {
      parCommSummary.style.cursor = 'pointer';
      parCommSummary.addEventListener('click', function () {
        switchParallelLens('pd_comm');
      });
    }

    var parCtrlBar = $('parallel-control-bar');
    if (parCtrlBar) {
      parCtrlBar.addEventListener('click', function (ev) {
        var dpToggle = ev.target.closest('#btn-dp-attn-toggle');
        if (dpToggle) {
          toggleDpAttn();
          return;
        }
        var parSchBtn = ev.target.closest('[data-par-scheme]');
        if (parSchBtn && !parSchBtn.closest('#par-scheme-pills')) {
          var sch = parSchBtn.getAttribute('data-par-scheme');
          if (sch) applyParallelStrategy(null, null, sch, null);
        }
      });
    }

    var parTpPills = $('par-tp-pills');
    if (parTpPills) {
      parTpPills.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.pill-btn[data-tp]');
        if (!btn) return;
        var tp = Number(btn.getAttribute('data-tp'));
        if (isFinite(tp)) applyParallelStrategy(tp, null, null, null);
      });
    }
    var parCpPills = $('par-cp-pills');
    if (parCpPills) {
      parCpPills.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.pill-btn[data-cp]');
        if (!btn) return;
        var cp = Number(btn.getAttribute('data-cp'));
        if (isFinite(cp)) applyParallelStrategy(null, cp, null, null);
      });
    }
    var parSchemePills = $('par-scheme-pills');
    if (parSchemePills) {
      parSchemePills.addEventListener('click', function (ev) {
        var btn = ev.target.closest('[data-scheme], [data-par-scheme]');
        if (!btn) return;
        var scheme = btn.getAttribute('data-scheme') || btn.getAttribute('data-par-scheme');
        if (scheme) applyParallelStrategy(null, null, scheme, null);
      });
    }
    var parScaleUpPills = $('par-scaleup-pills');
    if (parScaleUpPills) {
      parScaleUpPills.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.pill-btn[data-scaleup]');
        if (!btn) return;
        var suMode = btn.getAttribute('data-scaleup');
        if (suMode) applyParallelStrategy(null, null, null, suMode);
      });
    }
    var parQuickPresets = $('par-quick-presets');
    if (parQuickPresets) {
      parQuickPresets.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.pill-btn[data-preset-tp]');
        if (!btn) return;
        var ptp = Number(btn.getAttribute('data-preset-tp'));
        var pcp = Number(btn.getAttribute('data-preset-cp'));
        if (isFinite(ptp) && isFinite(pcp)) {
          applyParallelStrategy(ptp, pcp, null, null, '已切换并行场景: TP=' + ptp + ', CP=' + pcp);
        }
      });
    }
    var parChartMode = $('parallel-chart-mode');
    if (parChartMode) {
      parChartMode.addEventListener('click', function (ev) {
        var btn = ev.target.closest('[data-par-chart], [data-par-mode]');
        if (!btn) return;
        var mode = btn.getAttribute('data-par-chart') || btn.getAttribute('data-par-mode') || 'decode';
        if (state.parallelChartMode === mode) return;
        state.parallelChartMode = mode;
        if (state.lastResult) syncParallelControlBar(state.lastResult);
        renderCharts();
      });
    }
    var parMatrixFilter = $('parallel-matrix-filter');
    if (parMatrixFilter) {
      parMatrixFilter.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.filter-pill[data-par-filter]');
        if (!btn) return;
        var flt = btn.getAttribute('data-par-filter') || 'all';
        if (state.parallelMatrixFilter === flt) return;
        state.parallelMatrixFilter = flt;
        if (state.lastResult && state.lastResult.inference_parallel) {
          renderParallelStrategyTable(
            state.lastResult,
            state.lastResult.inference_parallel,
            Boolean(state.lastResult.inference_parallel.effective_has_scale_up)
          );
        }
      });
    }
    var parStrategyTable = $('parallel-strategy-table');
    if (parStrategyTable) {
      parStrategyTable.addEventListener('click', function (ev) {
        var tr = ev.target.closest('tr[data-par-tp]');
        if (!tr) return;
        var tp = Number(tr.getAttribute('data-par-tp'));
        var cp = Number(tr.getAttribute('data-par-cp'));
        var scheme = tr.getAttribute('data-par-scheme') || 'ring_splitkv';
        var suMode = tr.getAttribute('data-par-scaleup') || 'auto';
        var isDpRow = tr.getAttribute('data-par-dp-attn') === '1';
        if (isDpRow) {
          state.syncing = true;
          try {
            setInputValue('inp-dp-attn', true);
            if (state.baseCfg) state.baseCfg.dp_attn_enabled = true;
          } finally {
            state.syncing = false;
          }
          applyParallelStrategy(1, 1, scheme, suMode, '已应用推理并行策略: DP-Attention (TP=1 零通信)');
          return;
        }
        if (isFinite(tp) && isFinite(cp)) {
          applyParallelStrategy(
            tp,
            cp,
            scheme,
            suMode,
            '已应用并行策略: TP=' + tp + ' x CP=' + cp + ' (' + cpSchemeLabel(scheme) + ', ' + scaleUpModeLabel(suMode) + ')'
          );
        }
      });
    }

    var trainParBar = $('train-parallel-bar');
    if (trainParBar) {
      trainParBar.addEventListener('click', function (ev) {
        var spBtn = ev.target.closest('#btn-train-sp-toggle');
        if (spBtn) {
          var curSp = (state.lastResult && state.lastResult.cfg)
            ? Boolean(state.lastResult.cfg.train_sp_enabled)
            : boolVal('inp-train-sp', state.baseCfg ? state.baseCfg.train_sp_enabled : true);
          applyTrainParallelStrategy(null, null, null, !curSp, !curSp ? '已开启 Megatron SP (1/TP 激活切分)' : '已关闭 Megatron SP');
          return;
        }
        var tpBtn = ev.target.closest('[data-train-tp]');
        if (tpBtn) {
          var ttp = Number(tpBtn.getAttribute('data-train-tp'));
          if (isFinite(ttp)) applyTrainParallelStrategy(ttp, null, null, null);
          return;
        }
        var cpBtn = ev.target.closest('[data-train-cp]');
        if (cpBtn) {
          var tcp = Number(cpBtn.getAttribute('data-train-cp'));
          if (isFinite(tcp)) applyTrainParallelStrategy(null, tcp, null, null);
          return;
        }
        var schBtn = ev.target.closest('[data-train-scheme]');
        if (schBtn) {
          var tsch = schBtn.getAttribute('data-train-scheme');
          if (tsch) applyTrainParallelStrategy(null, null, tsch, null);
        }
      });
    }

    var trainStrategyTable = $('train-strategy-table');
    if (trainStrategyTable) {
      trainStrategyTable.addEventListener('click', function (ev) {
        var tr = ev.target.closest('tr[data-train-row-tp]');
        if (!tr) return;
        var tp = Number(tr.getAttribute('data-train-row-tp'));
        var cp = Number(tr.getAttribute('data-train-row-cp'));
        var scheme = tr.getAttribute('data-train-row-scheme') || 'zigzag_ring';
        var spAttr = tr.getAttribute('data-train-row-sp');
        var spVal = spAttr === null ? null : (spAttr === '1');
        if (isFinite(tp) && isFinite(cp)) {
          applyTrainParallelStrategy(
            tp,
            cp,
            scheme,
            spVal,
            '已应用训练并行策略: TP=' + tp + ' x CP=' + cp + ' (' + trainCpSchemeLabel(scheme) + ')'
          );
        }
      });
    }

    var pdPanel = $('pd-disagg-panel');
    if (pdPanel) {
      pdPanel.addEventListener('click', function (ev) {
        var pdToggle = ev.target.closest('#btn-pd-disagg-toggle');
        if (pdToggle) {
          togglePdDisagg();
        }
      });
    }

    var bwdBridge = $('bwd-parallel-bridge');
    if (bwdBridge) {
      bwdBridge.addEventListener('click', function (ev) {
        var jumpBtn = ev.target.closest('[data-jump-par-lens]');
        if (!jumpBtn) return;
        var targetLens = jumpBtn.getAttribute('data-jump-par-lens') || 'training';
        switchTab('tab-parallel');
        switchParallelLens(targetLens);
      });
    }

    // 8. Hardware Matrix Row Click -> Select GPU & Quadrant Filter Pills
    var matrixTable = $('hw-matrix-table');
    if (matrixTable) {
      matrixTable.addEventListener('click', function (ev) {
        var tr = ev.target.closest('tr[data-hw-id]');
        if (!tr) return;
        var hwId = tr.getAttribute('data-hw-id');
        if (hwId) selectHardware(hwId, false);
      });
    }
    var matrixFilters = $('matrix-quadrant-filters');
    if (matrixFilters) {
      matrixFilters.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.filter-pill[data-quadrant]');
        if (!btn) return;
        var quad = btn.getAttribute('data-quadrant') || 'ALL';
        if (state.matrixQuadrantFilter === quad) return;
        state.matrixQuadrantFilter = quad;
        if (state.lastResult) {
          renderTabMatrix(state.lastResult, state.lastHwMatrix || []);
        }
      });
    }

    // 9. Toolbar & Utility Actions
    var btnSnapshot = $('btn-snapshot');
    if (btnSnapshot) btnSnapshot.addEventListener('click', saveSnapshotA);

    var btnClearSnap = $('btn-clear-snapshot');
    if (btnClearSnap) btnClearSnap.addEventListener('click', clearSnapshotA);

    var btnExport = $('btn-export-json');
    if (btnExport) btnExport.addEventListener('click', exportConfigJson);

    var btnImport = $('btn-import-json');
    var inpImport = $('inp-import-file');
    if (btnImport && inpImport) {
      btnImport.addEventListener('click', function () {
        inpImport.value = '';
        inpImport.click();
      });
      inpImport.addEventListener('change', function () {
        if (inpImport.files && inpImport.files[0]) {
          handleImportFile(inpImport.files[0]);
        }
      });
    }

    var btnShare = $('btn-share-url');
    if (btnShare) btnShare.addEventListener('click', shareUrl);

    var btnTheme = $('btn-theme');
    if (btnTheme) btnTheme.addEventListener('click', toggleTheme);

    var btnReset = $('btn-reset');
    if (btnReset) {
      btnReset.addEventListener('click', function () {
        var targetPreset = state.activePresetId === 'custom' ? (state.lastPresetId || 'msa2') : state.activePresetId;
        loadArchPreset(targetPreset, true);
        showToast('已重置为预设默认值: ' + getPresetDisplayName(targetPreset));
      });
    }

    // 10. Mobile Sidebar Drawer
    var btnSidebar = $('btn-sidebar-toggle');
    var backdrop = $('sidebar-backdrop');
    if (btnSidebar) {
      btnSidebar.addEventListener('click', function () {
        var sidebar = $('sidebar');
        var isOpen = sidebar ? sidebar.classList.contains('open') : false;
        setSidebarOpen(!isOpen);
      });
    }
    if (backdrop) {
      backdrop.addEventListener('click', function () {
        setSidebarOpen(false);
      });
    }
    document.addEventListener('keydown', function (ev) {
      if (ev.key === 'Escape') {
        if (state.modalConstraintId) {
          closeConstraintModal();
        } else {
          setSidebarOpen(false);
        }
        return;
      }
      if (state.modalConstraintId) {
        var tag = ev.target && ev.target.tagName ? ev.target.tagName.toUpperCase() : '';
        if (tag !== 'INPUT' && tag !== 'SELECT' && tag !== 'TEXTAREA') {
          if (ev.key === 'ArrowLeft') {
            ev.preventDefault();
            stepConstraintModal(-1);
          } else if (ev.key === 'ArrowRight') {
            ev.preventDefault();
            stepConstraintModal(1);
          }
        }
      }
    });
  }

  // =========================================================================
  // Application Bootstrap
  // =========================================================================
  function init() {
    var ns = getNS();
    if (!ns.PRESETS || !ns.Engine) {
      console.error('[App] Missing AttnCodesign.PRESETS or AttnCodesign.Engine');
      return;
    }

    initTheme();
    if (ns.Latex && typeof ns.Latex.hydrateDom === 'function') {
      ns.Latex.hydrateDom(document);
    }
    populatePresetsAndHardware();
    bindEvents();

    if (!tryLoadFromHash()) {
      selectHardware('h800_sxm', true);
      loadArchPreset('msa2', true);
    } else {
      recalculate();
      var hashTv = (state.lastResult && state.lastResult.meta && state.lastResult.meta.topology_validation && state.lastResult.meta.topology_validation.status !== 'none')
        ? state.lastResult.meta.topology_validation
        : state.hashTopologyValidation;
      if (hashTv && (!hashTv.valid || (Array.isArray(hashTv.errors) && hashTv.errors.length > 0))) {
        showToast('分享链接含非法 layer_topology: ' + formatTopoValidationSummary(hashTv, 3), 5000);
      } else if (hashTv && Array.isArray(hashTv.warnings) && hashTv.warnings.length > 0) {
        showToast('已从分享链接恢复 (拓扑告警): ' + formatTopoValidationSummary(hashTv, 3), 4200);
      } else if (state.hashPartialMissingCount > 0) {
        showToast('已从分享链接恢复配置 (补齐 ' + state.hashPartialMissingCount + ' 项缺省参数)', 3400);
      } else {
        showToast('已从分享链接恢复配置');
      }
    }
  }

  // Expose minimal debug/test hooks
  var nsRoot = (root.AttnCodesign = root.AttnCodesign || {});
  nsRoot.App = {
    init: init,
    recalculate: recalculate,
    loadArchPreset: loadArchPreset,
    selectHardware: selectHardware,
    switchTab: switchTab,
    switchParallelLens: switchParallelLens,
    openConstraintModal: openConstraintModal,
    closeConstraintModal: closeConstraintModal,
    hydrateExternalConfig: hydrateExternalConfig,
    applyConfigToForm: applyConfigToForm,
    readConfigFromForm: readConfigFromForm,
    applyHwToForm: applyHwToForm,
    readHwFromForm: readHwFromForm,
    encodeHashPayload: encodeHashPayload,
    decodeHashPayload: decodeHashPayload,
    tryLoadFromHash: tryLoadFromHash,
    renderFormulaStrips: renderFormulaStrips,
    getState: function () { return state; }
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
