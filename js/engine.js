(function (root) {
  'use strict';

  var ns = (root.AttnCodesign = root.AttnCodesign || {});

  var GIB = 1073741824; // 2^30
  var MIB = 1048576;    // 2^20
  var KIB = 1024;       // 2^10
  var SSD_PAGE = 4096;  // 4 KiB NVMe physical page
  var KAPPA = 1 / Math.sqrt(8 * Math.LN2); // ~0.4246609 (v1v2.md Eq. 4.1)

  function clamp(val, lo, hi) {
    if (typeof val !== 'number' || !isFinite(val)) return lo;
    return Math.max(lo, Math.min(hi, val));
  }

  function posNum(val, fallback) {
    var n = Number(val);
    return (isFinite(n) && n > 0) ? n : fallback;
  }

  function nonNegNum(val, fallback) {
    var n = Number(val);
    return (isFinite(n) && n >= 0) ? n : fallback;
  }

  function gcdInt(a, b) {
    a = Math.abs(Math.round(a));
    b = Math.abs(Math.round(b));
    while (b > 0) {
      var t = a % b;
      a = b;
      b = t;
    }
    return Math.max(1, a);
  }

  function lcmInt(a, b) {
    a = Math.max(1, Math.abs(Math.round(a)));
    b = Math.max(1, Math.abs(Math.round(b)));
    return (a / gcdInt(a, b)) * b;
  }

  function precBytes(prec) {
    switch (String(prec || 'BF16').toUpperCase()) {
      case 'FP32':  return 4.0;
      case 'BF16':
      case 'FP16':  return 2.0;
      case 'FP8':   return 1.0;
      case 'FP4S':
      case 'FP4':   return 0.5625;  // E2M1 (0.5 B) + per-16 E4M3 scale (1/16 B)
      case 'MXFP4': return 0.53125; // E2M1 (0.5 B) + per-32 E8M0 scale (1/32 B) = 68 B for d=128
      default:      return 2.0;
    }
  }

  /**
   * Exact per-record payload bytes for a single vector of length d in given storage format.
   * Matches ceil(d/2) + ceil(d/g) for block-scaled FP4s (g=16) / MXFP4 (g=32).
   */
  function recordElemBytes(d, prec) {
    var dim = Math.max(0, Math.round(d));
    var p = String(prec || 'BF16').toUpperCase();
    if (p === 'FP4S' || p === 'FP4') {
      return Math.ceil(dim / 2.0) + Math.ceil(dim / 16.0);
    }
    if (p === 'MXFP4') {
      return Math.ceil(dim / 2.0) + Math.ceil(dim / 32.0);
    }
    return dim * precBytes(p);
  }

  /**
   * Exact discrete attended (query, key) pair counts per head for sequence length N (1-indexed i=1..N).
   */
  function denseEdges(N, causal) {
    var n = Math.max(0, Math.round(N));
    return causal ? (0.5 * n * (n + 1.0)) : (n * n);
  }

  function swaPairs(N, W, causal) {
    var n = Math.max(0, Math.round(N));
    if (n <= 0) return 0;
    var wRaw = Math.max(1, Math.round(W));
    if (causal) {
      var w = Math.min(n, wRaw);
      return n * w - 0.5 * w * (w - 1.0);
    }
    // Centered bidirectional window: left radius l0 = floor((W-1)/2), right radius r0 = (W-1) - l0
    var l0 = Math.floor((wRaw - 1) / 2);
    var r0 = (wRaw - 1) - l0;
    var l = Math.min(n - 1, l0);
    var r = Math.min(n - 1, r0);
    return n + (n * l - 0.5 * l * (l + 1.0)) + (n * r - 0.5 * r * (r + 1.0));
  }

  function tokenCapEdges(N, T, causal) {
    var n = Math.max(0, Math.round(N));
    var cap = Math.max(0, T);
    if (!causal) return n * Math.min(n, cap);
    var u = Math.min(n, cap);
    return n * u - 0.5 * u * (u - 1.0);
  }

  /**
   * Exact causal visible edges for block-sparse attention with forced current block:
   * t_i = B_k * min(floor((i-1)/B_k), k-1) + 1 + ((i-1) mod B_k), summed over i=1..N in O(1).
   */
  function blockSparseEdgesCausal(N, B_k, k) {
    var n = Math.max(0, Math.round(N));
    var bk = Math.max(1, Math.round(B_k));
    var kPrev = Math.max(0, Math.round(k) - 1);
    var qFull = Math.floor(n / bk);
    var rem = n - qFull * bk;
    var m = Math.min(qFull, kPrev);
    var sumMinB = 0.5 * m * (m - 1.0) + (qFull - m) * kPrev;
    var fullBlocksEdges = qFull * (0.5 * bk * (bk + 1.0)) + (bk * bk) * sumMinB;
    var remEdges = rem * bk * Math.min(qFull, kPrev) + 0.5 * rem * (rem + 1.0);
    return fullBlocksEdges + remEdges;
  }

  /**
   * Exact non-causal visible edges for block-sparse attention with forced current block:
   * - If k >= ceil(N / B_k): all N queries see all N tokens -> N^2.
   * - Otherwise: qFull*B_k full-block queries see k*B_k tokens (own full block + k-1 full blocks),
   *   and rem tail-block queries see (k-1)*B_k + rem tokens (own rem-sized tail block + k-1 full blocks).
   */
  function blockSparseEdgesNonCausal(N, B_k, k) {
    var n = Math.max(0, Math.round(N));
    var bk = Math.max(1, Math.round(B_k));
    var kk = Math.max(1, Math.round(k));
    if (n <= 0) return 0;
    var qFull = Math.floor(n / bk);
    var rem = n - qFull * bk;
    var nBlks = qFull + (rem > 0 ? 1 : 0);
    if (kk >= nBlks) return n * n;
    return qFull * bk * (kk * bk) + rem * ((kk - 1) * bk + rem);
  }

  /**
   * Exact O(log m) Euclid floor-sum: sum_{i=0}^{n-1} floor((a*i + b) / m) for non-negative integers.
   */
  function floorSumInt(n, m, a, b) {
    var nn = Math.max(0, Math.floor(n));
    var mm = Math.max(1, Math.floor(m));
    var aa = Math.max(0, Math.floor(a));
    var bb = Math.max(0, Math.floor(b));
    var ans = 0;
    while (nn > 0) {
      if (aa >= mm) {
        ans += 0.5 * (nn - 1) * nn * Math.floor(aa / mm);
        aa = aa % mm;
      }
      if (bb >= mm) {
        ans += nn * Math.floor(bb / mm);
        bb = bb % mm;
      }
      var yMax = aa * nn + bb;
      if (yMax < mm) break;
      nn = Math.floor(yMax / mm);
      bb = yMax % mm;
      var tmp = mm;
      mm = aa;
      aa = tmp;
    }
    return ans;
  }

  /**
   * Exact causal indexer key comparisons scanning complete compressed historical groups prior to
   * the current block: sum_{i=1}^{N} floor(floor((i-1)/B_k) * B_k / C_idx).
   * Matches (B_k/C_idx)*sum floor((i-1)/B_k) identically when B_k % C_idx === 0, and counts exact
   * integer complete groups (via Euclid floorSumInt) when B_k is not divisible by C_idx.
   */
  function blockSparseIdxEdgesCausal(N, B_k, C_idx) {
    var n = Math.max(0, Math.round(N));
    var bk = Math.max(1, Math.round(B_k));
    var c = Math.max(1e-6, C_idx);
    var qFull = Math.floor(n / bk);
    var rem = n - qFull * bk;
    if (Math.abs(c - Math.round(c)) < 1e-9 && c >= 1) {
      var cInt = Math.max(1, Math.round(c));
      if (bk % cInt === 0) {
        var blockCountSum = bk * (0.5 * qFull * (qFull - 1.0)) + rem * qFull;
        return (bk / cInt) * blockCountSum;
      }
      return bk * floorSumInt(qFull, cInt, bk, 0) + rem * Math.floor((qFull * bk) / cInt);
    }
    var blockCountSumFloat = bk * (0.5 * qFull * (qFull - 1.0)) + rem * qFull;
    return (bk / c) * blockCountSumFloat;
  }

  /**
   * Exact non-empty (query, KV-block) pairing count S for block-sparse KV-Outer traversal:
   * Causal: sum_{i=1}^N min(ceil(i / B_k), k)  (= k*N - B_k*k*(k-1)/2 for N >= k*B_k).
   * Non-causal: N * min(ceil(N / B_k), k).
   */
  function blockSparseQueryBlockPairings(N, B_k, k, causal) {
    var n = Math.max(0, Math.round(N));
    var bk = Math.max(1, Math.round(B_k));
    var kk = Math.max(1, Math.round(k));
    if (n <= 0) return 0;
    if (!causal) return n * Math.min(Math.ceil(n / bk), kk);
    var qFull = Math.floor(n / bk);
    var rem = n - qFull * bk;
    var m = Math.min(qFull, kk);
    var fullSum = bk * (0.5 * m * (m + 1.0) + Math.max(0, qFull - m) * kk);
    var remSum = rem * Math.min(qFull + 1, kk);
    return fullSum + remSum;
  }

  /**
   * Exact non-empty (query, compressed KV-block) pairing count S over ALL i=1..N queries
   * when keys are compressed by stride C (u_i = floor(i / C) for causal, floor(N / C) for non-causal):
   * Causal: sum_{i=1}^N min(k, ceil(floor(i / C) / B_k)) in O(1).
   * Non-causal: N * min(k, ceil(floor(N / C) / B_k)).
   */
  function compressedBlockSparsePairings(N, C, B_k, k, causal) {
    var n = Math.max(0, Math.round(N));
    var c = Math.max(1, Math.round(C));
    var bk = Math.max(1, Math.round(B_k));
    var kk = Math.max(1, Math.round(k));
    var q = Math.floor(n / c);
    if (n <= 0 || q <= 0) return 0;
    if (!causal) return n * Math.min(kk, Math.ceil(q / bk));
    var tailCount = n - q * c + 1; // i = q*c .. n
    return c * blockSparseQueryBlockPairings(q - 1, bk, kk, true) + tailCount * Math.min(kk, Math.ceil(q / bk));
  }

  /**
   * Constructive balanced-Q contiguous head-to-rank allocator for TP or Ulysses CP.
   * Partitions [0, H_q) into effHkv contiguous KV groups and p balanced contiguous rank slices,
   * then derives exact per-rank (q_count, kv_count, kv_groups), peak j_max, and cluster replicas.
   */
  function allocateHeadPlacement(H_q, H_kv, p) {
    var hq = Math.max(0, Math.round(H_q));
    var hkvRaw = Math.max(1, Math.round(H_kv));
    var deg = Math.max(1, Math.round(p));
    if (hq <= 0) {
      return {
        p: deg,
        H_q: 0,
        H_kv: hkvRaw,
        q_max: 0,
        q_min: 0,
        j_max: 0,
        total_kv_replicas: 0,
        kv_dup_cluster: 0.0,
        kv_peak_ratio: 0.0,
        active_ranks: 0,
        ranks: []
      };
    }
    var effHkv = Math.min(hkvRaw, hq);
    var gBase = Math.floor(hq / effHkv);
    var gRem = hq % effHkv;
    var gRanges = [];
    var gCur = 0;
    for (var g = 0; g < effHkv; g++) {
      var gSz = gBase + (g < gRem ? 1 : 0);
      gRanges.push([gCur, gCur + gSz]);
      gCur += gSz;
    }

    var qBase = Math.floor(hq / deg);
    var qRem = hq % deg;
    var qCur = 0;
    var qMax = 0;
    var qMin = hq;
    var jMax = 0;
    var totalKv = 0;
    var activeRanks = 0;
    var ranks = [];
    for (var r = 0; r < deg; r++) {
      var qSz = qBase + (r < qRem ? 1 : 0);
      var qLo = qCur;
      var qHi = qCur + qSz;
      qCur = qHi;
      var kvGroups = [];
      if (qSz > 0) {
        activeRanks++;
        for (var gi = 0; gi < effHkv; gi++) {
          var ovLo = Math.max(qLo, gRanges[gi][0]);
          var ovHi = Math.min(qHi, gRanges[gi][1]);
          if (ovHi > ovLo) {
            kvGroups.push({ kv_head: gi, q_count: ovHi - ovLo });
          }
        }
      }
      var jSz = kvGroups.length;
      if (qSz > qMax) qMax = qSz;
      if (qSz < qMin) qMin = qSz;
      if (jSz > jMax) jMax = jSz;
      totalKv += jSz;
      ranks.push({
        rank: r,
        q_start: qLo,
        q_end: qHi,
        q_count: qSz,
        kv_count: jSz,
        kv_groups: kvGroups
      });
    }
    return {
      p: deg,
      H_q: hq,
      H_kv: effHkv,
      q_max: qMax,
      q_min: qMin,
      j_max: jMax,
      total_kv_replicas: totalKv,
      kv_dup_cluster: totalKv / effHkv,
      kv_peak_ratio: jMax / effHkv,
      active_ranks: activeRanks,
      ranks: ranks
    };
  }

  /**
   * Constructive post-All-to-All head placement for Ulysses CP layered on top of TP:
   * each TP rank's contiguous Q slice [q_start, q_end) is further split contiguously across cp ranks.
   */
  function allocateUlyssesHeadPlacement(H_q, H_kv, tp, cp) {
    var hq = Math.max(0, Math.round(H_q));
    var hkvRaw = Math.max(1, Math.round(H_kv));
    var tpDeg = Math.max(1, Math.round(tp));
    var cpDeg = Math.max(1, Math.round(cp));
    var tpAlloc = allocateHeadPlacement(hq, hkvRaw, tpDeg);
    if (hq <= 0) {
      return {
        tp: tpDeg,
        cp: cpDeg,
        H_q: 0,
        H_kv: hkvRaw,
        q_max: 0,
        j_max: 0,
        total_kv_replicas: 0,
        kv_peak_ratio: 0.0,
        kv_dup_ulysses: 1.0,
        active_ranks: 0,
        ranks: []
      };
    }
    var effHkv = tpAlloc.H_kv;
    var gBase = Math.floor(hq / effHkv);
    var gRem = hq % effHkv;
    var gRanges = [];
    var gCur = 0;
    for (var g = 0; g < effHkv; g++) {
      var gSz = gBase + (g < gRem ? 1 : 0);
      gRanges.push([gCur, gCur + gSz]);
      gCur += gSz;
    }

    var qMax = 0;
    var jMax = 0;
    var totalKv = 0;
    var activeRanks = 0;
    var maxDupUly = 1.0;
    var ranks = [];
    for (var rt = 0; rt < tpAlloc.ranks.length; rt++) {
      var tr = tpAlloc.ranks[rt];
      var subBase = Math.floor(tr.q_count / cpDeg);
      var subRem = tr.q_count % cpDeg;
      var subCur = tr.q_start;
      var tpSubKvTotal = 0;
      for (var rc = 0; rc < cpDeg; rc++) {
        var sq = subBase + (rc < subRem ? 1 : 0);
        var sLo = subCur;
        var sHi = subCur + sq;
        subCur = sHi;
        var kvGroups = [];
        if (sq > 0) {
          activeRanks++;
          for (var gi = 0; gi < effHkv; gi++) {
            var ovLo = Math.max(sLo, gRanges[gi][0]);
            var ovHi = Math.min(sHi, gRanges[gi][1]);
            if (ovHi > ovLo) kvGroups.push({ kv_head: gi, q_count: ovHi - ovLo });
          }
        }
        var sj = kvGroups.length;
        tpSubKvTotal += sj;
        totalKv += sj;
        if (sq > qMax) qMax = sq;
        if (sj > jMax) jMax = sj;
        ranks.push({
          tp_rank: rt,
          cp_rank: rc,
          q_count: sq,
          kv_count: sj,
          kv_groups: kvGroups
        });
      }
      if (tr.kv_count > 0) {
        var dupHere = tpSubKvTotal / tr.kv_count;
        if (dupHere > maxDupUly) maxDupUly = dupHere;
      }
    }
    return {
      tp: tpDeg,
      cp: cpDeg,
      H_q: hq,
      H_kv: effHkv,
      q_max: qMax,
      j_max: jMax,
      total_kv_replicas: totalKv,
      kv_peak_ratio: jMax / effHkv,
      kv_dup_ulysses: maxDupUly,
      active_ranks: activeRanks,
      ranks: ranks
    };
  }

  /**
   * Exact MMA row-padding utilization on a single rank given its constructive kv_groups [{kv_head, q_count}].
   */
  function computeRankMmaUtil(rankObj, nq, mmaM) {
    if (!rankObj || rankObj.q_count <= 0) return 1.0;
    var padded = 0;
    for (var i = 0; i < rankObj.kv_groups.length; i++) {
      var rows = nq * rankObj.kv_groups[i].q_count;
      padded += Math.ceil(rows / mmaM) * mmaM;
    }
    return (nq * rankObj.q_count) / Math.max(1, padded);
  }

  /**
   * Resolve per-role (Full-scan vs HSI Reindex) indexer read precision & compute peak TFLOPS
   * independently of global hsi_pool toggle.
   */
  function resolveIdxRolePrec(idxPrecReq, hw, role) {
    var req = String(idxPrecReq || 'FP4s').toUpperCase();
    if (req === 'FP8') {
      if (hw.native_fp8 && hw.fp8_tflops > 0) {
        return { role: role, req: req, eff: 'FP8', bytes: 1.0, tflops: hw.fp8_tflops, fallback: false };
      }
      return { role: role, req: req, eff: 'BF16', bytes: 2.0, tflops: hw.bf16_tflops, fallback: true };
    }
    if (req === 'FP4S' || req === 'FP4' || req === 'MXFP4') {
      return { role: role, req: req, eff: req, bytes: precBytes(req), tflops: hw.bf16_tflops, fallback: false };
    }
    return { role: role, req: 'BF16', eff: 'BF16', bytes: 2.0, tflops: hw.bf16_tflops, fallback: false };
  }

  /**
   * Validate layer_topology structural integrity (layer sums, stage references, KV source ownership,
   * role call totals, and HSI candidate pool consistency) while permitting valid partial-stage subsets
   * (e.g., decode_stages=['decoder'] on an intact 40L topology).
   */
  function validateLayerTopology(rawOrNormCfg, rawTopoArg) {
    var c = rawOrNormCfg || {};
    var declaredL = Math.max(1, Math.round(posNum(c.L, 68)));
    var rawTopo = (rawTopoArg !== undefined) ? rawTopoArg : c.layer_topology;
    if (rawTopo === null || rawTopo === undefined) {
      return {
        valid: true,
        status: 'none',
        errors: [],
        warnings: [],
        total_group_layers: 0,
        declared_L: declaredL,
        stages_present: [],
        is_partial_stage_eval: false
      };
    }

    var errors = [];
    var warnings = [];
    if (typeof rawTopo !== 'object' || !Array.isArray(rawTopo.groups) || rawTopo.groups.length === 0) {
      errors.push({
        code: 'TOPO_EMPTY_GROUPS',
        path: 'layer_topology.groups',
        message: 'layer_topology.groups 缺失或为空数组',
        expected: '>= 1 group',
        actual: 0
      });
      return {
        valid: false,
        status: 'error',
        errors: errors,
        warnings: warnings,
        total_group_layers: 0,
        declared_L: declaredL,
        stages_present: [],
        is_partial_stage_eval: false
      };
    }

    var groups = rawTopo.groups;
    var totalLayers = 0;
    var stageLayerMap = {};
    var stagesPresent = [];
    var totalFullCalls = 0;
    var totalReidxCalls = 0;
    var sparseOn = Boolean(c.sparse_enabled);
    var idxOn = Boolean(c.indexer_enabled && sparseOn && nonNegNum(c.H_I, 0) > 0);
    var hsiPool = nonNegNum(c.hsi_pool, 0);
    var bkVal = Math.max(1, Math.round(posNum(c.B_k, 16)));
    var kVal = Math.max(1, Math.round(posNum(c.k, 128)));
    var topoTopk = (rawTopo.index_topk !== undefined && rawTopo.index_topk !== null && Number(rawTopo.index_topk) > 0)
      ? Math.max(1, Math.round(Number(rawTopo.index_topk)))
      : (kVal * bkVal);

    for (var gi = 0; gi < groups.length; gi++) {
      var rawG = groups[gi];
      if (!rawG || typeof rawG !== 'object' || Array.isArray(rawG)) {
        errors.push({
          code: 'TOPO_INVALID_GROUP',
          path: 'layer_topology.groups[' + gi + ']',
          message: '层组对象无效 (null 或非对象)',
          expected: 'non-null group object',
          actual: rawG === null ? null : typeof rawG
        });
        continue;
      }
      var g = rawG;
      var gL = Math.max(0, Math.round(nonNegNum(g.layers, 0)));
      var st = String(g.stage || 'decoder');
      totalLayers += gL;
      if (gL > 0) {
        if (!stageLayerMap[st]) {
          stageLayerMap[st] = 0;
          stagesPresent.push(st);
        }
        stageLayerMap[st] += gL;
      }
      totalFullCalls += Math.max(0, Math.round(nonNegNum(g.idx_full, 0)));
      totalReidxCalls += Math.max(0, Math.round(nonNegNum(g.idx_reindex, 0)));
    }

    if (totalLayers !== declaredL) {
      errors.push({
        code: 'TOPO_LAYER_SUM_MISMATCH',
        path: 'layer_topology.groups',
        message: '层组层数之和 (' + totalLayers + ') 与配置总层数 L=' + declaredL + ' 不一致',
        expected: declaredL,
        actual: totalLayers
      });
    }

    for (var i = 0; i < groups.length; i++) {
      var rawGr = groups[i];
      if (!rawGr || typeof rawGr !== 'object' || Array.isArray(rawGr)) continue;
      var gr = rawGr;
      var gPath = 'layer_topology.groups[' + i + ']';
      var nL = Math.max(0, Math.round(nonNegNum(gr.layers, 0)));
      var isGlob = Boolean(gr.global_attn);
      var nSrc = Math.max(0, Math.round(nonNegNum(gr.kv_sources, 0)));
      var nFull = Math.max(0, Math.round(nonNegNum(gr.idx_full, 0)));
      var nReidx = Math.max(0, Math.round(nonNegNum(gr.idx_reindex, 0)));
      var nReuse = Math.max(0, Math.round(nonNegNum(gr.idx_reuse, 0)));
      var kvCompRaw = Number(gr.kv_compress);
      var grComp = Math.max(1, Math.round(posNum(gr.kv_compress, 1)));
      var hasSrcGrp = (gr.kv_source_group !== undefined && gr.kv_source_group !== null);

      if (nL <= 0) {
        warnings.push({
          code: 'TOPO_ZERO_LAYERS',
          path: gPath + '.layers',
          message: '层组 layers=0 不参与计算',
          expected: '>= 1',
          actual: nL
        });
      }
      if (gr.kv_compress !== undefined && gr.kv_compress !== null && (!isFinite(kvCompRaw) || kvCompRaw < 1)) {
        errors.push({
          code: 'TOPO_INVALID_COMPRESS',
          path: gPath + '.kv_compress',
          message: 'kv_compress 必须 >= 1',
          expected: '>= 1',
          actual: gr.kv_compress
        });
      }
      if (!isGlob && (nSrc > 0 || nFull > 0 || nReidx > 0 || nReuse > 0)) {
        errors.push({
          code: 'TOPO_NON_GLOBAL_RESOURCES',
          path: gPath,
          message: '非全局层组 (global_attn=false) 不得分配 kv_sources 或全局索引调用',
          expected: 0,
          actual: nSrc + nFull + nReidx + nReuse
        });
      }
      if (isGlob) {
        var callSum = nFull + nReidx + nReuse;
        if (callSum > nL) {
          errors.push({
            code: 'TOPO_CALLS_EXCEED_LAYERS',
            path: gPath,
            message: '索引角色总数 (full+reindex+reuse=' + callSum + ') 超过组层数 (' + nL + ')',
            expected: '<= ' + nL,
            actual: callSum
          });
        }
        if (nSrc > nL) {
          errors.push({
            code: 'TOPO_KV_SOURCES_EXCEED_LAYERS',
            path: gPath + '.kv_sources',
            message: 'kv_sources (' + nSrc + ') 超过组层数 (' + nL + ')',
            expected: '<= ' + nL,
            actual: nSrc
          });
        }
        var validCrossRef = false;
        if (hasSrcGrp) {
          var sgNum = Number(gr.kv_source_group);
          var sgIdx = Math.round(sgNum);
          var srcGrp = (isFinite(sgNum) && sgIdx >= 0 && sgIdx < groups.length) ? groups[sgIdx] : null;
          if (!srcGrp || typeof srcGrp !== 'object' || Array.isArray(srcGrp)) {
            errors.push({
              code: 'TOPO_INVALID_KV_SOURCE_REF',
              path: gPath + '.kv_source_group',
              message: 'kv_source_group 引用越界或目标组为空对象',
              expected: 'valid prior group index with kv_sources >= 1',
              actual: gr.kv_source_group
            });
          } else if (sgIdx >= i) {
            errors.push({
              code: 'TOPO_INVALID_KV_SOURCE_ORDER',
              path: gPath + '.kv_source_group',
              message: 'kv_source_group 只能引用前序层组 (目标 ' + sgIdx + ' >= 当前 ' + i + ')',
              expected: '< ' + i,
              actual: sgIdx
            });
          } else if (!Boolean(srcGrp.global_attn) || Math.round(nonNegNum(srcGrp.layers, 0)) <= 0 || Math.round(nonNegNum(srcGrp.kv_sources, 0)) <= 0) {
            errors.push({
              code: 'TOPO_INVALID_KV_SOURCE_REF',
              path: gPath + '.kv_source_group',
              message: 'kv_source_group 引用目标组无效 (非全局层, layers<=0 或 kv_sources=0)',
              expected: 'global prior group with layers>=1 and kv_sources>=1',
              actual: gr.kv_source_group
            });
          } else {
            var srcComp = Math.max(1, Math.round(posNum(srcGrp.kv_compress, 1)));
            if (srcComp !== grComp) {
              errors.push({
                code: 'TOPO_INCOMPATIBLE_KV_SOURCE_COMPRESS',
                path: gPath + '.kv_source_group',
                message: 'kv_source_group 目标组[' + sgIdx + ']压缩率 C=' + srcComp + ' 与当前组 C=' + grComp + ' 不兼容, 无法提供声明的读取槽位',
                expected: 'kv_compress=' + grComp,
                actual: 'group[' + sgIdx + '].kv_compress=' + srcComp
              });
            } else {
              validCrossRef = true;
            }
          }
        }
        if (nSrc === 0 && !validCrossRef) {
          errors.push({
            code: 'TOPO_UNBACKED_KV_CALLS',
            path: gPath + '.kv_sources',
            message: '全局层组 kv_sources=0 且未声明合法 kv_source_group, 存在无 KV 来源的全局计算/索引',
            expected: '>= 1',
            actual: 0
          });
        }
        if (idxOn && nReidx > 0 && totalFullCalls === 0) {
          warnings.push({
            code: 'TOPO_REINDEX_WITHOUT_FULL',
            path: gPath + '.idx_reindex',
            message: '存在 idx_reindex 但全层表无 idx_full 候选池生成层',
            expected: '>= 1 idx_full',
            actual: 0
          });
        }
        if (idxOn && nReuse > 0 && (nFull + nReidx === 0) && !validCrossRef) {
          warnings.push({
            code: 'TOPO_REUSE_WITHOUT_PRODUCER',
            path: gPath + '.idx_reuse',
            message: '本组存在 idx_reuse 但无 idx_full/idx_reindex 索引生成者',
            expected: '>= 1 producer',
            actual: 0
          });
        }
      }
    }

    var preStages = Array.isArray(rawTopo.prefill_stages) ? rawTopo.prefill_stages : ['encoder'];
    var decStages = Array.isArray(rawTopo.decode_stages) ? rawTopo.decode_stages : ['encoder', 'decoder'];
    var stageChecks = [
      { key: 'prefill_stages', arr: preStages },
      { key: 'decode_stages', arr: decStages }
    ];
    var matchedMap = { prefill_stages: 0, decode_stages: 0 };
    for (var sci = 0; sci < stageChecks.length; sci++) {
      var sc = stageChecks[sci];
      if (sc.arr.length === 0) {
        errors.push({
          code: 'TOPO_EMPTY_STAGE_SELECTION',
          path: 'layer_topology.' + sc.key,
          message: sc.key + ' 不能为空',
          expected: '>= 1 stage',
          actual: 0
        });
        continue;
      }
      var seenSt = {};
      for (var si = 0; si < sc.arr.length; si++) {
        var sName = String(sc.arr[si]);
        if (!stageLayerMap[sName]) {
          errors.push({
            code: 'TOPO_UNKNOWN_STAGE',
            path: 'layer_topology.' + sc.key + '[' + si + ']',
            message: sc.key + ' 引用了层表中不存在的阶段 "' + sName + '"',
            expected: stagesPresent.join('|'),
            actual: sName
          });
        } else if (!seenSt[sName]) {
          seenSt[sName] = true;
          matchedMap[sc.key] += stageLayerMap[sName];
        }
      }
      if (matchedMap[sc.key] <= 0 && errors.length === 0) {
        errors.push({
          code: 'TOPO_EMPTY_STAGE_MATCH',
          path: 'layer_topology.' + sc.key,
          message: sc.key + ' 匹配到 0 层',
          expected: '>= 1 layer',
          actual: 0
        });
      }
    }

    if (sparseOn && idxOn && hsiPool > 0 && totalReidxCalls > 0 && topoTopk > hsiPool) {
      warnings.push({
        code: 'TOPO_TOPK_EXCEEDS_HSI_POOL',
        path: 'hsi_pool',
        message: 'TopK 选区 (' + topoTopk + ') 超出 HSI 候选池 (' + hsiPool + '), Reindex 及复用层将按池上限裁剪',
        expected: '<= ' + hsiPool,
        actual: topoTopk
      });
    }

    var isPartialStageEval = Boolean(
      errors.length === 0 &&
      totalLayers === declaredL &&
      matchedMap.decode_stages < totalLayers
    );

    return {
      valid: errors.length === 0,
      status: errors.length > 0 ? 'error' : (warnings.length > 0 ? 'warn' : 'ok'),
      errors: errors,
      warnings: warnings,
      total_group_layers: totalLayers,
      declared_L: declaredL,
      stages_present: stagesPresent,
      is_partial_stage_eval: isPartialStageEval
    };
  }

  /**
   * Exact compressed global record edges over complete compression groups of size C:
   * Causal: sum_{i=1}^N min(K, floor(i / C)) in O(1).
   * Non-causal: N * min(K, floor(N / C)).
   */
  function compressedGlobalEdges(N, C, K, causal) {
    var n = Math.max(0, Math.round(N));
    var c = Math.max(1, Math.round(C));
    var q = Math.floor(n / c);
    if (q <= 0) return 0;
    var kCap = (isFinite(K) && K >= 0) ? K : q;
    if (!causal) {
      return n * Math.min(kCap, q);
    }
    var fullGroups = q - 1;
    var m = Math.min(fullGroups, kCap);
    var fullSum = c * (0.5 * m * (m + 1.0) + Math.max(0, fullGroups - m) * kCap);
    var tailCount = n - q * c + 1; // i = q*c .. n
    return fullSum + tailCount * Math.min(q, kCap);
  }

  /**
   * Exact expected 4 KiB SSD Read Amplification Factor for tightly packed contiguous records
   * of size S bytes starting at a 4 KiB-aligned base address:
   * E[RAF] = (4096 * ceil(S/4096) + (S mod 4096) - gcd(S, 4096)) / S.
   */
  function expectedPackedRaf(blockBytes) {
    var s = Math.max(1, Math.round(blockBytes));
    var r = s % SSD_PAGE;
    if (r === 0) return 1.0;
    var g = gcdInt(s, SSD_PAGE);
    return (SSD_PAGE * Math.ceil(s / SSD_PAGE) + r - g) / s;
  }

  /**
   * Build deterministic layer-ordered indexer + SSD-fetch events for heterogeneous layer_topology
   * (e.g., CSA2 2 SWA + 18 Encoder + 20 Decoder), preventing Jensen averaging bias across layer roles.
   */
  function buildTopoLayerEvents(opts) {
    var groups = opts.decode_groups || [];
    var idxActive = Boolean(opts.idx_active);
    var ssdActive = Boolean(opts.ssd_offload_active);
    var lResSrc = Math.max(0, Math.round(opts.L_res_sources || 0));
    var tFetchUs = ssdActive ? Math.max(0, opts.t_fetch_layer_us || 0) : 0.0;
    var evalFullUs = opts.eval_full_us;
    var evalReidxUs = opts.eval_reidx_us;
    var tTopkFullUs = Math.max(0, opts.t_topk_full_us || 0);
    var tTopkReidxUs = Math.max(0, opts.t_topk_reidx_us || 0);

    var byLayer = {};
    var layerOrder = [];
    function addLayerEvent(layerIdx, dIdxUs, dFetchUs) {
      if (!byLayer[layerIdx]) {
        byLayer[layerIdx] = { layer_idx: layerIdx, t_idx_us: 0.0, t_fetch_us: 0.0 };
        layerOrder.push(layerIdx);
      }
      byLayer[layerIdx].t_idx_us += dIdxUs;
      byLayer[layerIdx].t_fetch_us += dFetchUs;
    }

    var kvSourcesOpt = Array.isArray(opts.kv_sources) ? opts.kv_sources : null;
    var srcByKey = {};
    var srcByGroup = {};
    if (kvSourcesOpt) {
      for (var ksi = 0; ksi < kvSourcesOpt.length; ksi++) {
        var ks = kvSourcesOpt[ksi];
        var gKey = (ks.group_idx !== undefined && ks.group_idx !== null) ? ks.group_idx : 0;
        var lKey = (ks.local_source_idx !== undefined && ks.local_source_idx !== null) ? ks.local_source_idx : ksi;
        var sKey = ks.source_key || (gKey + ':' + lKey);
        srcByKey[sKey] = ks;
        if (!srcByGroup[gKey]) srcByGroup[gKey] = [];
        srcByGroup[gKey].push(ks);
      }
    }

    var cursor = 0;
    var fallbackSrcSeen = 0;
    var fetchedKeys = {};
    for (var gi = 0; gi < groups.length; gi++) {
      var gr = groups[gi];
      var nL = Math.max(0, Math.round(gr.layers || 0));
      if (nL <= 0) continue;
      var nFull = idxActive ? Math.max(0, Math.round(gr.idx_full || 0)) : 0;
      var nReidx = idxActive ? Math.max(0, Math.round(gr.idx_reindex || 0)) : 0;
      var nCalls = nFull + nReidx;
      var callOffsets = [];
      if (nCalls > 0) {
        var fullCallUs = (nFull > 0 && evalFullUs) ? (evalFullUs(gr) + tTopkFullUs) : 0.0;
        var reidxCallUs = (nReidx > 0 && evalReidxUs) ? (evalReidxUs(gr) + tTopkReidxUs) : 0.0;
        for (var c = 0; c < nCalls; c++) {
          var off = Math.min(nL - 1, Math.floor((c * nL) / nCalls));
          callOffsets.push(off);
          var callUs = (c < nFull) ? fullCallUs : reidxCallUs;
          addLayerEvent(cursor + off, callUs, 0.0);
        }
      }
      if (ssdActive) {
        var ownerGrpIdx = (gr.kv_sources > 0)
          ? gr.group_idx
          : ((gr.resolved_kv_source_group !== undefined && gr.resolved_kv_source_group !== null) ? gr.resolved_kv_source_group : null);
        var grpSrcList = (kvSourcesOpt && ownerGrpIdx !== null && ownerGrpIdx !== undefined && srcByGroup[ownerGrpIdx])
          ? srcByGroup[ownerGrpIdx]
          : null;
        if (grpSrcList && grpSrcList.length > 0) {
          var nGrpSrc = grpSrcList.length;
          for (var s = 0; s < nGrpSrc; s++) {
            var srcEntry = grpSrcList[s];
            var entryKey = srcEntry.source_key || (srcEntry.group_idx + ':' + srcEntry.local_source_idx);
            if (fetchedKeys[entryKey]) continue;
            fetchedKeys[entryKey] = true;
            var isColdSrc = !srcEntry.pinned;
            var srcFetchUs = opts.eval_src_fetch_us ? opts.eval_src_fetch_us(srcEntry) : tFetchUs;
            if (isColdSrc && srcFetchUs > 0) {
              var fOff = (s < callOffsets.length)
                ? callOffsets[s]
                : Math.min(nL - 1, Math.floor((s * nL) / nGrpSrc));
              addLayerEvent(cursor + fOff, 0.0, srcFetchUs);
            }
          }
        } else if (!kvSourcesOpt && gr.kv_sources > 0) {
          var nSrc = Math.max(0, Math.round(gr.kv_sources));
          for (var sf = 0; sf < nSrc; sf++) {
            if (fallbackSrcSeen >= lResSrc && tFetchUs > 0) {
              var fOffF = (sf < callOffsets.length)
                ? callOffsets[sf]
                : Math.min(nL - 1, Math.floor((sf * nL) / nSrc));
              addLayerEvent(cursor + fOffF, 0.0, tFetchUs);
            }
            fallbackSrcSeen++;
          }
        }
      }
      cursor += nL;
    }
    layerOrder.sort(function (a, b) { return a - b; });
    var events = [];
    for (var ei = 0; ei < layerOrder.length; ei++) {
      events.push(byLayer[layerOrder[ei]]);
    }
    return events;
  }

  /**
   * Unified per-layer Decode Lookahead Critical Path Timeline shared by single-GPU and TP/CP.
   * Ensures t_lookahead_crit_ms === dec_lookahead_model_ms at TP=1, CP=1:
   * - Supports exact ordered layer_events for heterogeneous layer_topology (no convex averaging bias).
   * - Front L_front = min(L_dec, m) layers have NO lookahead predecessor (window A_l = 0).
   * - Remaining L_look = L_dec - L_front layers overlap idx + fetch against lookahead window W_la.
   * - When m = 0, ALL layers have A_l = 0 and pay both idx and active SSD fetch synchronously.
   */
  function computeLookaheadTimeline(opts) {
    var L_dec = Math.max(1, opts.L_dec);
    var m = Math.max(0, Math.round(opts.lookahead_layers || 0));
    var W_la = (m > 0) ? Math.max(0, opts.lookahead_window_us || 0) : 0.0;
    var tMainLayerUs = Math.max(0, opts.t_main_layer_us || 0);
    var tMainCommLayerUs = Math.max(0, opts.t_main_comm_layer_us || 0);
    var tIdxLayerUs = Math.max(0, opts.t_idx_layer_us || 0);
    var tTopkCommUs = Math.max(0, opts.t_topk_comm_us || 0);
    var idxWeight = clamp(opts.idx_layer_weight || 0, 0.0, 1.0);
    var idxTotalUs = Math.max(0, opts.t_idx_total_us || (L_dec * idxWeight * (tIdxLayerUs + tTopkCommUs)));
    var useTotalIdx = Boolean(opts.use_exact_idx_total);
    var ssdActive = Boolean(opts.ssd_offload_active);
    var L_res = Math.min(L_dec, Math.max(0, opts.L_resident || 0));
    var L_off = ssdActive ? Math.min(L_dec, Math.max(0, opts.L_offloaded || 0)) : 0;
    var tFetchLayerUs = (ssdActive && L_off > 0) ? Math.max(0, opts.t_fetch_layer_us || 0) : 0.0;
    var tNvmeUs = (ssdActive && L_off > 0 && tFetchLayerUs > 0) ? Math.max(0, opts.t_nvme_us || 0) : 0.0;
    var tPcieLayerUs = (ssdActive && L_off > 0 && tFetchLayerUs > 0) ? Math.max(0, opts.t_pcie_layer_us || Math.max(0, tFetchLayerUs - tNvmeUs)) : 0.0;

    var L_front = Math.min(L_dec, m);
    var L_look = Math.max(0, L_dec - L_front);
    var L_front_off = ssdActive ? Math.max(0, L_front - L_res) : 0;
    var L_look_off = ssdActive ? Math.max(0, L_off - L_front_off) : 0;

    var tIdxPerActiveLayerUs = tIdxLayerUs + tTopkCommUs;
    var fetchFracLook = (L_look > 0) ? (L_look_off / L_look) : 0.0;

    var frontBlockUs = 0.0;
    var lookSpillUs = 0.0;
    var tPendingLookUs = 0.0;
    var maxPendingLayerUs = 0.0;
    var lookaheadHidden = false;

    if (Array.isArray(opts.layer_events)) {
      var evs = opts.layer_events;
      var maxAllUs = 0.0;
      var maxLookUs = 0.0;
      for (var i = 0; i < evs.length; i++) {
        var ev = evs[i];
        var evTot = Math.max(0, ev.t_idx_us || 0) + Math.max(0, ev.t_fetch_us || 0);
        if (evTot > maxAllUs) maxAllUs = evTot;
        if (m <= 0) {
          lookSpillUs += evTot;
        } else if (ev.layer_idx < m) {
          frontBlockUs += evTot;
        } else {
          if (evTot > maxLookUs) maxLookUs = evTot;
          lookSpillUs += Math.max(0.0, evTot - W_la);
        }
      }
      maxPendingLayerUs = (m <= 0) ? maxAllUs : maxLookUs;
      tPendingLookUs = maxPendingLayerUs;
      lookaheadHidden = (m > 0) && (L_look > 0) && (maxLookUs <= W_la + 1e-9);
    } else {
      var tIdxWeightedLayerUs = useTotalIdx ? (idxTotalUs / L_dec) : (idxWeight * tIdxPerActiveLayerUs);
      var hasActiveIdx = (idxWeight > 0 || idxTotalUs > 0);
      tPendingLookUs = (hasActiveIdx ? tIdxPerActiveLayerUs : 0.0) + ((L_look_off > 0 || (m <= 0 && L_off > 0)) ? tFetchLayerUs : 0.0);
      maxPendingLayerUs = tPendingLookUs;
      lookaheadHidden = (m > 0) && (L_look > 0) && (tPendingLookUs <= W_la + 1e-9);

      if (m <= 0) {
        // No lookahead: all layers run synchronously (idx + fetch both on critical path)
        frontBlockUs = 0.0;
        lookSpillUs = (useTotalIdx ? idxTotalUs : (L_dec * idxWeight * tIdxPerActiveLayerUs)) + (L_off * tFetchLayerUs);
        lookaheadHidden = false;
      } else {
        // Front m layers have A_l = 0 (no predecessor): blocking idx + any offloaded front fetch
        frontBlockUs = L_front * tIdxWeightedLayerUs + L_front_off * tFetchLayerUs;
        // Remaining L_look layers: overlap idx + fetch against W_la
        var L_look_idx = useTotalIdx
          ? Math.min(L_look, Math.max(0, (opts.L_idx_calls || 0) * (L_look / L_dec)))
          : Math.min(L_look, Math.max(0, L_look * idxWeight));
        var L_both = Math.min(L_look_idx, L_look_off);
        var L_idx_only = Math.max(0, L_look_idx - L_both);
        var L_fetch_only = Math.max(0, L_look_off - L_both);
        var idxSingleUs = useTotalIdx
          ? ((opts.L_idx_calls > 0) ? (idxTotalUs / opts.L_idx_calls) : 0.0)
          : tIdxPerActiveLayerUs;
        lookSpillUs =
          L_both * Math.max(0.0, (idxSingleUs + tFetchLayerUs) - W_la) +
          L_idx_only * Math.max(0.0, idxSingleUs - W_la) +
          L_fetch_only * Math.max(0.0, tFetchLayerUs - W_la);
      }
    }

    var totalMainUs = L_dec * (tMainLayerUs + tMainCommLayerUs);
    var critTotalMs = (totalMainUs + frontBlockUs + lookSpillUs) / 1000.0;
    var lookaheadApplicable = Boolean(m > 0 && L_look > 0);
    var lookaheadState = (m <= 0)
      ? 'sync_disabled'
      : (L_look <= 0 ? 'no_lookahead_layers' : (lookaheadHidden ? 'hidden' : 'spill'));
    var marginX = (lookaheadApplicable && tPendingLookUs > 0 && W_la > 0)
      ? (W_la / tPendingLookUs)
      : (lookaheadApplicable ? 999 : 0);

    return {
      source: opts.source || 'single_gpu',
      window_us: W_la,
      t_idx_us: tIdxLayerUs,
      t_topk_comm_us: tTopkCommUs,
      t_nvme_us: tNvmeUs,
      t_pcie_layer_us: tPcieLayerUs,
      t_fetch_layer_us: tFetchLayerUs,
      crit_total_ms: critTotalMs,
      front_block_ms: frontBlockUs / 1000.0,
      look_spill_ms: lookSpillUs / 1000.0,
      pending_per_layer_us: (L_look > 0 || m <= 0) ? tPendingLookUs : 0.0,
      max_pending_layer_us: (L_look > 0 || m <= 0) ? maxPendingLayerUs : 0.0,
      lookahead_hidden: lookaheadHidden,
      lookahead_applicable: lookaheadApplicable,
      lookahead_state: lookaheadState,
      margin_x: marginX,
      L_front: L_front,
      L_look: L_look,
      fetch_frac_look: fetchFracLook
    };
  }

  /**
   * Fast exact piecewise-knot + residue-class transition-band integer interval solver for monotonic
   * & non-monotonic discrete integer predicates pred(N) on [nMin, nMax].
   * When period M > 1 (e.g. floor(N/C) compression staircase), solves extreme residue classes
   * r=0 and r=M-1 on each knot span to locate every transition band, then scans exact integers
   * inside every band so sub-period oscillations (such as C=6 micro-flips) are 100% exact.
   */
  function solveExactIntervals(pred, breakpoints, nMin, nMax, period) {
    var loMin = Math.max(1, Math.round(nMin || 64));
    var hiMax = Math.max(loMin + 1, Math.round(nMax || 1e10));
    var M = Math.max(1, Math.round(period || 1));
    var raw = [loMin];
    var lastBp = loMin;
    if (Array.isArray(breakpoints)) {
      for (var bi = 0; bi < breakpoints.length; bi++) {
        var k = Math.round(breakpoints[bi]);
        if (isFinite(k) && k > loMin && k < hiMax) {
          if (k - 1 > loMin) raw.push(k - 1);
          raw.push(k);
          if (k + 1 < hiMax) raw.push(k + 1);
          if (M > 1) {
            if (k - M > loMin) raw.push(k - M);
            if (k + M < hiMax) raw.push(k + M);
          }
          if (k + 1 > lastBp) lastBp = Math.min(hiMax - 1, k + 1);
        }
      }
    }
    var gridCap = Math.min(hiMax - 1, Math.max(4194304, lastBp));
    var p2 = 128;
    while (p2 <= gridCap) {
      if (p2 > loMin) raw.push(p2);
      p2 *= 2;
    }
    raw.sort(function (a, b) { return a - b; });
    var knots = [raw[0]];
    for (var ki = 1; ki < raw.length; ki++) {
      if (raw[ki] !== raw[ki - 1]) knots.push(raw[ki]);
    }
    var gTail = knots[knots.length - 1];
    while (gTail < hiMax) {
      var nextG = Math.min(hiMax, Math.max(gTail + 1, gTail * 2));
      knots.push(nextG);
      gTail = nextG;
    }

    var evalCache = {};
    function evalPred(n) {
      if (evalCache[n] === undefined) evalCache[n] = Boolean(pred(n));
      return evalCache[n];
    }

    function solveContiguousOn(evalFn, a, b) {
      var vKnots = [a];
      function refine(x, y, vx, vy, depth) {
        if (y <= x + 1) {
          vKnots.push(y);
          return;
        }
        if (vx === vy && (y - x) > 3 && depth < 3) {
          var q1 = x + Math.floor((y - x) / 4);
          var q2 = x + Math.floor((y - x) / 2);
          var q3 = x + Math.floor((3 * (y - x)) / 4);
          var v1 = evalFn(q1);
          var v2 = evalFn(q2);
          var v3 = evalFn(q3);
          if (v1 !== vx || v2 !== vx || v3 !== vx) {
            refine(x, q1, vx, v1, depth + 1);
            refine(q1, q2, v1, v2, depth + 1);
            refine(q2, q3, v2, v3, depth + 1);
            refine(q3, y, v3, vy, depth + 1);
            return;
          }
        }
        vKnots.push(y);
      }
      refine(a, b, evalFn(a), evalFn(b), 0);
      var out = [];
      var inR = evalFn(vKnots[0]);
      var rStart = inR ? vKnots[0] : null;
      for (var si = 0; si < vKnots.length - 1; si++) {
        var lo = vKnots[si];
        var hi = vKnots[si + 1];
        var va = evalFn(lo);
        var vb = evalFn(hi);
        if (va === vb) continue;
        if (!va && vb) {
          while (lo + 1 < hi) {
            var midUp = Math.floor((lo + hi) / 2);
            if (evalFn(midUp)) hi = midUp;
            else lo = midUp;
          }
          rStart = hi;
          inR = true;
        } else {
          while (lo + 1 < hi) {
            var midDn = Math.floor((lo + hi) / 2);
            if (evalFn(midDn)) lo = midDn;
            else hi = midDn;
          }
          out.push([rStart, lo]);
          rStart = null;
          inR = false;
        }
      }
      if (inR && rStart !== null) out.push([rStart, b]);
      return out;
    }

    function solveResidueSpan(rem, a, b) {
      var qLo = Math.ceil((a - rem) / M);
      var qHi = Math.floor((b - rem) / M);
      if (qLo > qHi) return [];
      var qIvs = solveContiguousOn(function (q) { return evalPred(M * q + rem); }, qLo, qHi);
      var nIvs = [];
      for (var i = 0; i < qIvs.length; i++) {
        nIvs.push([M * qIvs[i][0] + rem, M * qIvs[i][1] + rem]);
      }
      return nIvs;
    }

    function inAnyInterval(x, ivs) {
      for (var i = 0; i < ivs.length; i++) {
        if (x >= ivs[i][0] && x <= ivs[i][1]) return true;
      }
      return false;
    }

    function pushScanRuns(a, b, target) {
      var inRun = false;
      var runLo = 0;
      for (var n = a; n <= b; n++) {
        var ok = evalPred(n);
        if (ok && !inRun) {
          runLo = n;
          inRun = true;
        } else if (!ok && inRun) {
          target.push([runLo, n - 1]);
          inRun = false;
        }
      }
      if (inRun) target.push([runLo, b]);
    }

    var intervals = [];
    if (M <= 1) {
      for (var si0 = 0; si0 < knots.length - 1; si0++) {
        var spLo = knots[si0];
        var spHi = knots[si0 + 1];
        var subIvs = solveContiguousOn(evalPred, spLo, spHi);
        for (var j0 = 0; j0 < subIvs.length; j0++) intervals.push(subIvs[j0]);
      }
    } else {
      for (var si1 = 0; si1 < knots.length - 1; si1++) {
        var ka = knots[si1];
        var kb = knots[si1 + 1];
        if (kb - ka <= 4 * M) {
          pushScanRuns(ka, kb, intervals);
          continue;
        }
        var iv0 = solveResidueSpan(0, ka, kb);
        var ivLast = solveResidueSpan(M - 1, ka, kb);
        var rawCuts = [ka, kb];
        var pad = Math.min(256, Math.max(M, 2));
        for (var c0 = 0; c0 < iv0.length; c0++) {
          rawCuts.push(Math.max(ka, iv0[c0][0] - pad), Math.min(kb, iv0[c0][0] + pad));
          rawCuts.push(Math.max(ka, iv0[c0][1] - pad), Math.min(kb, iv0[c0][1] + pad));
        }
        for (var c1 = 0; c1 < ivLast.length; c1++) {
          rawCuts.push(Math.max(ka, ivLast[c1][0] - pad), Math.min(kb, ivLast[c1][0] + pad));
          rawCuts.push(Math.max(ka, ivLast[c1][1] - pad), Math.min(kb, ivLast[c1][1] + pad));
        }
        rawCuts.sort(function (a, b) { return a - b; });
        var cuts = [rawCuts[0]];
        for (var ci = 1; ci < rawCuts.length; ci++) {
          if (rawCuts[ci] !== rawCuts[ci - 1]) cuts.push(rawCuts[ci]);
        }
        for (var ui = 0; ui < cuts.length - 1; ui++) {
          var u = cuts[ui];
          var v = cuts[ui + 1];
          if (v - u <= 4 * M) {
            pushScanRuns(u, v, intervals);
            continue;
          }
          var midN = Math.floor((u + v) / 2);
          var b0 = inAnyInterval(midN, iv0);
          var bL = inAnyInterval(midN, ivLast);
          if (b0 && bL) {
            intervals.push([u, v]);
          } else if (!b0 && !bL) {
            continue;
          } else if (v - u <= 8192) {
            pushScanRuns(u, v, intervals);
          } else {
            // Ultra-wide shallow transition band: solve each residue class independently in O(M log band)
            var resIvs = [];
            for (var r = 0; r < M; r++) {
              var ri = solveResidueSpan(r, u, v);
              for (var rj = 0; rj < ri.length; rj++) resIvs.push([ri[rj][0], ri[rj][1], r]);
            }
            if (v - u <= 65536) {
              pushScanRuns(u, v, intervals);
            } else {
              // Preserve exact first/last endpoints even for pathological >65K wide bands
              var firstT = Infinity;
              var lastF = -1;
              for (var r2 = 0; r2 < M; r2++) {
                var rList = solveResidueSpan(r2, u, v);
                if (rList.length > 0 && rList[0][0] < firstT) firstT = rList[0][0];
                var qLo2 = Math.ceil((u - r2) / M);
                var qHi2 = Math.floor((v - r2) / M);
                if (qLo2 <= qHi2) {
                  var nHi2 = M * qHi2 + r2;
                  if (rList.length === 0) {
                    if (nHi2 > lastF) lastF = nHi2;
                  } else {
                    var lastIv2 = rList[rList.length - 1];
                    if (lastIv2[1] < nHi2 && nHi2 > lastF) lastF = nHi2;
                    else if (lastIv2[0] > M * qLo2 + r2 && (lastIv2[0] - M) > lastF) lastF = lastIv2[0] - M;
                  }
                }
              }
              if (isFinite(firstT)) {
                var scanHeadHi = Math.min(v, firstT + 4 * M);
                pushScanRuns(Math.max(u, firstT - M), scanHeadHi, intervals);
                if (lastF >= scanHeadHi) {
                  var scanTailLo = Math.max(scanHeadHi + 1, lastF - 2 * M);
                  pushScanRuns(scanTailLo, Math.min(v, lastF + 2 * M), intervals);
                  if (lastF + 2 * M < v) intervals.push([lastF + 2 * M + 1, v]);
                } else if (scanHeadHi < v) {
                  intervals.push([scanHeadHi + 1, v]);
                }
              }
            }
          }
        }
      }
    }

    // Merge overlapping / adjacent contiguous integer runs [a, b] and [c, d]
    intervals.sort(function (a, b) { return a[0] - b[0]; });
    var merged = [];
    for (var mi = 0; mi < intervals.length; mi++) {
      var cur = intervals[mi];
      if (cur[1] < cur[0]) continue;
      if (merged.length > 0 && cur[0] <= merged[merged.length - 1][1] + 1) {
        if (cur[1] > merged[merged.length - 1][1]) merged[merged.length - 1][1] = cur[1];
      } else {
        merged.push([cur[0], cur[1]]);
      }
    }
    if (merged.length > 0 && merged[merged.length - 1][1] >= hiMax) {
      merged[merged.length - 1][1] = Infinity;
    }
    return merged;
  }

  /**
   * Exact minimum integer CP degree satisfying peak-rank KV <= vramCapGib at TP=1.
   * Accounts for non-sharding SWA/local-SWA tail peak: M_peak(p) = shardedGib/p + swaPeakGib(p).
   */
  function solveMinCpForVram(ctx, vramCapGib) {
    if (!(vramCapGib > 1e-6)) return null;
    var cfg = ctx.cfg;
    var shardedGib = cfg.ssd_offload
      ? ((ctx.residentMainGib + ctx.residentIdxGib + ctx.hotPoolGib) * cfg.B)
      : ((ctx.mainGlobal1xGib + ctx.idxGlobal1xGib) * cfg.B);
    var kvPeakAtCp = function (cpVal) {
      var swaPeak = 0.0;
      if (cfg.swa_enabled) {
        swaPeak = (ctx.L_swa * Math.min(cfg.N / cpVal, cfg.swa_window) * ctx.bytesPerRecordMainStorage * cfg.B) / GIB;
      } else if (ctx.topoInfo) {
        swaPeak = (ctx.topoInfo.swaPeakPerGpuBytes(cpVal) * cfg.B) / GIB;
      } else if (cfg.local_swa_window > 0) {
        swaPeak = (cfg.L * Math.min(cfg.N / cpVal, cfg.local_swa_window) * ctx.bytesPerRecordSwaLocalStorage * cfg.B) / GIB;
      }
      return (shardedGib / cpVal) + swaPeak;
    };
    if (kvPeakAtCp(1) <= vramCapGib + 1e-9) return 1;
    var maxP = Math.max(1, cfg.N);
    if (kvPeakAtCp(maxP) > vramCapGib + 1e-9) return null;
    var lo = 1;
    var hi = Math.min(maxP, Math.max(2, Math.ceil(shardedGib / vramCapGib)));
    while (hi < maxP && kvPeakAtCp(hi) > vramCapGib + 1e-9) {
      lo = hi;
      hi = Math.min(maxP, hi * 2);
    }
    while (lo + 1 < hi) {
      var mid = Math.floor((lo + hi) / 2);
      if (kvPeakAtCp(mid) <= vramCapGib + 1e-9) hi = mid;
      else lo = mid;
    }
    return hi;
  }

  function formatContextLabel(n) {
    if (n >= 1048576) {
      var m = n / 1048576;
      return (Math.abs(m - Math.round(m)) < 1e-3 ? Math.round(m) : m.toFixed(1)) + 'M';
    }
    if (n >= 1024) {
      var k = n / 1024;
      return (Math.abs(k - Math.round(k)) < 1e-3 ? Math.round(k) : k.toFixed(1)) + 'K';
    }
    return String(n);
  }

  /**
   * Resolve effective compute precision, peak TFLOPS, and hardware MMA/SFU balance ratio R_HW,
   * automatically falling back when the target GPU/NPU lacks native FP8 or FP4 Tensor Cores.
   */
  function resolveComputePrec(requestedPrec, hw) {
    var req = String(requestedPrec || 'BF16').toUpperCase();
    var nativeFp8 = Boolean(hw.native_fp8 && hw.fp8_tflops > 0);
    var nativeFp4 = Boolean(hw.native_fp4 && hw.fp4_tflops > 0);

    if (req === 'FP4' || req === 'FP4S' || req === 'MXFP4') {
      if (nativeFp4) {
        return {
          prec: 'FP4',
          peak_tflops: posNum(hw.fp4_tflops, hw.bf16_tflops),
          r_hw: posNum(hw.r_hw_fp4, 2048),
          fallback: false,
          fallback_reason: ''
        };
      }
      if (nativeFp8) {
        return {
          prec: 'FP8',
          peak_tflops: posNum(hw.fp8_tflops, hw.bf16_tflops),
          r_hw: posNum(hw.r_hw_fp8, 1024),
          fallback: true,
          fallback_reason: '无原生 FP4 Tensor Core, 计算自动回退 FP8'
        };
      }
      return {
        prec: 'BF16',
        peak_tflops: posNum(hw.bf16_tflops, 100),
        r_hw: posNum(hw.r_hw_bf16, 512),
        fallback: true,
        fallback_reason: '无原生 FP4/FP8, 计算自动回退 BF16'
      };
    }

    if (req === 'FP8') {
      if (nativeFp8) {
        return {
          prec: 'FP8',
          peak_tflops: posNum(hw.fp8_tflops, hw.bf16_tflops),
          r_hw: posNum(hw.r_hw_fp8, 1024),
          fallback: false,
          fallback_reason: ''
        };
      }
      return {
        prec: 'BF16',
        peak_tflops: posNum(hw.bf16_tflops, 100),
        r_hw: posNum(hw.r_hw_bf16, 512),
        fallback: true,
        fallback_reason: '无原生 FP8, 自动回退 BF16'
      };
    }

    return {
      prec: 'BF16',
      peak_tflops: posNum(hw.bf16_tflops, 100),
      r_hw: posNum(hw.r_hw_bf16, 512),
      fallback: false,
      fallback_reason: ''
    };
  }

  /**
   * Speculative / multi-token decode cross-query KV block reuse factor (v1v2.md Sec. 6.1).
   * Dense: rho = N_q (full prefix reuse).
   * Sparse: calibrated to MFlashKV Sec. 4 measured union folding (N_q=1 -> 1.0, N_q=4 -> 2.2, N_q=8 -> 3.38).
   */
  function speculativeReuseFactor(nq, sparseEnabled) {
    if (nq <= 1) return 1.0;
    if (!sparseEnabled) return nq;
    if (nq <= 4) {
      return 1.0 + ((2.2 - 1.0) / 3.0) * (nq - 1);
    }
    if (nq <= 8) {
      return 2.2 + ((3.38 - 2.2) / 4.0) * (nq - 4);
    }
    return Math.min(nq, 3.38 + 0.25 * (nq - 8));
  }

  /**
   * Compute Backward FlashAttention on-chip SMEM & RF footprint (v1v2.md Eq. 6.5 & attn.md Sec. 4.5).
   */
  function computeSmemFootprint(Br, Bc, d_k, d_v, sharedKv, doubleBuf, bBytes) {
    var dKvEff = sharedKv ? d_k : (d_k + d_v);
    var bufMult = doubleBuf ? 2 : 1;
    var qDoBytes = Br * (d_k + d_v) * bBytes;
    var kvBytes = bufMult * Bc * dKvEff * bBytes;
    var pBytesTight = 1 * Br * Bc * bBytes;
    var pBytesCons = 2 * Br * Bc * bBytes;

    var smemTightKib = (qDoBytes + kvBytes + pBytesTight) / KIB;
    var smemConsKib = (qDoBytes + kvBytes + pBytesCons) / KIB;
    var rfTightKib = (4 * Br * d_k + 4 * Bc * dKvEff + 2 * Br * Bc) / KIB;
    var rfConsKib = (4 * Br * d_k + 4 * Bc * dKvEff + 4 * Br * Bc) / KIB;
    var tmaReduceKib = (4 * Bc * dKvEff) / KIB;

    return {
      Br: Br,
      Bc: Bc,
      double_buffer: doubleBuf,
      d_kv_eff: dKvEff,
      smem_q_do_kib: qDoBytes / KIB,
      smem_kv_kib: kvBytes / KIB,
      smem_ps_tight_kib: pBytesTight / KIB,
      smem_ps_cons_kib: pBytesCons / KIB,
      smem_tight_kib: smemTightKib,
      smem_cons_kib: smemConsKib,
      rf_tight_kib: rfTightKib,
      rf_cons_kib: rfConsKib,
      tma_reduce_kib: tmaReduceKib
    };
  }

  /**
   * 2D Sutherland-Hodgman polygon clipper on [xMin, xMax, yMin, yMax] against half-planes a*x + b*y <= c.
   * Returns { vertices: [{x,y}], area, is_empty }.
   */
  function clipPolytope2D(bounds, halfPlanes) {
    var x0 = bounds[0], x1 = bounds[1], y0 = bounds[2], y1 = bounds[3];
    var poly = [
      { x: x0, y: y0 },
      { x: x1, y: y0 },
      { x: x1, y: y1 },
      { x: x0, y: y1 }
    ];
    for (var p = 0; p < halfPlanes.length; p++) {
      var hp = halfPlanes[p];
      var a = hp[0], b = hp[1], c = hp[2];
      if (poly.length === 0) break;
      var out = [];
      for (var i = 0; i < poly.length; i++) {
        var cur = poly[i];
        var nxt = poly[(i + 1) % poly.length];
        var dCur = a * cur.x + b * cur.y - c;
        var dNxt = a * nxt.x + b * nxt.y - c;
        var inCur = dCur <= 1e-9;
        var inNxt = dNxt <= 1e-9;
        if (inCur && inNxt) {
          out.push(nxt);
        } else if (inCur && !inNxt) {
          var t1 = dCur / (dCur - dNxt);
          out.push({ x: cur.x + t1 * (nxt.x - cur.x), y: cur.y + t1 * (nxt.y - cur.y) });
        } else if (!inCur && inNxt) {
          var t2 = dCur / (dCur - dNxt);
          out.push({ x: cur.x + t2 * (nxt.x - cur.x), y: cur.y + t2 * (nxt.y - cur.y) });
          out.push(nxt);
        }
      }
      poly = out;
    }
    // Deduplicate clipped vertices so degenerate boundary points (dim=0) & segments (dim=1) are preserved
    var uniq = [];
    for (var u = 0; u < poly.length; u++) {
      var cand = poly[u];
      var dup = false;
      for (var v = 0; v < uniq.length; v++) {
        if (Math.hypot(uniq[v].x - cand.x, uniq[v].y - cand.y) < 1e-6) {
          dup = true;
          break;
        }
      }
      if (!dup) uniq.push(cand);
    }
    var area = 0;
    for (var j = 0; j < uniq.length; j++) {
      var p1 = uniq[j];
      var p2 = uniq[(j + 1) % uniq.length];
      area += p1.x * p2.y - p2.x * p1.y;
    }
    area = Math.abs(area) * 0.5;
    var dim = (uniq.length === 0) ? -1 : (uniq.length === 1 ? 0 : (area < 1e-3 ? 1 : 2));
    var empty = (uniq.length === 0);
    return {
      vertices: uniq,
      area: (dim < 2) ? 0.0 : area,
      dim: dim,
      is_empty: empty
    };
  }

  function pointInHalfPlanes(x, y, bounds, halfPlanes) {
    if (x < bounds[0] - 1e-6 || x > bounds[1] + 1e-6 || y < bounds[2] - 1e-6 || y > bounds[3] + 1e-6) {
      return false;
    }
    for (var i = 0; i < halfPlanes.length; i++) {
      var hp = halfPlanes[i];
      if (hp[0] * x + hp[1] * y - hp[2] > 1e-6) return false;
    }
    return true;
  }

  /**
   * Resolve Scale-Up (NVLink / HCCS / Infinity Fabric) vs PCIe-Only collective interconnect profile.
   * Note: hw.nvlink_gbs is total bidirectional datasheet BW; hw.pcie_gbs is effective unidirectional BW.
   */
  function resolveInterconnectProfile(hw, useScaleUp, P) {
    var deg = Math.max(1, Math.round(posNum(P, 1)));
    var pcieUni = posNum(hw.pcie_gbs, 25);
    var pcieGen = (pcieUni >= 80) ? 'PCIe6' : (pcieUni >= 40 ? 'PCIe5' : 'PCIe4');

    if (useScaleUp) {
      var isSynth = !(hw.nvlink_gbs > 0);
      var bidir = !isSynth
        ? hw.nvlink_gbs
        : (pcieUni >= 80 ? 1800 : (pcieUni >= 40 ? 900 : 400));
      var uniPeak = bidir / 2.0;
      var effFactor = 0.85;
      var bwEff = (deg <= 1) ? Infinity : (effFactor * uniPeak);
      var bwA2a = (deg <= 1) ? Infinity : (0.90 * bwEff);
      var logP = (deg <= 1) ? 0 : Math.ceil(Math.log2(deg));
      var fallbackP2p = (bidir >= 2800) ? 1.5 : (bidir >= 1500 ? 2.0 : (bidir >= 800 ? 2.5 : 3.0));
      var aP2pBase = (!isSynth && hw.scale_up_lat_us > 0) ? hw.scale_up_lat_us : fallbackP2p;
      var aBase = 1.75 * aP2pBase;
      var aStep = 0.60 * aP2pBase;
      var aP2p = (deg <= 1) ? 0.0 : aP2pBase;
      var aAr = (deg <= 1) ? 0.0 : (aBase + aStep * logP);
      var aA2a = (deg <= 1) ? 0.0 : (aBase + 0.75 * aP2pBase * (deg - 1));
      var aTopk = (deg <= 1) ? 0.0 : (0.7 * aAr);

      var proto = String(hw.scale_up_proto || '').replace(/\s*\([^)]*\)/g, '').trim();
      if (!proto || proto.indexOf('None') === 0 || proto === 'Custom') {
        proto = (bidir >= 2800) ? 'NVLink 6' : (bidir >= 1500 ? 'NVLink 5' : (bidir >= 800 ? 'NVLink 4' : 'Scale-Up'));
      }
      var label = isSynth
        ? ('参考 ' + proto + ' (' + Math.round(bidir) + ' GB/s)')
        : (proto + ' (' + Math.round(bidir) + ' GB/s)');

      return {
        use_scale_up: true,
        is_synthetic_scale_up: isSynth,
        link_label: label,
        raw_bidir_gbs: bidir,
        raw_unidir_gbs: uniPeak,
        eff_factor: effFactor,
        bw_eff_gbs: (deg <= 1) ? (effFactor * uniPeak) : bwEff,
        bw_eff_a2a_gbs: (deg <= 1) ? (0.90 * effFactor * uniPeak) : bwA2a,
        alpha_ar_us: aAr,
        alpha_p2p_us: aP2p,
        alpha_a2a_us: aA2a,
        alpha_topk_us: aTopk
      };
    }

    // PCIe-Only (No Scale-Up): switch / root-complex / cross-NUMA derating & high latency
    var etaPcie = (deg <= 1) ? 1.0 : (deg <= 2 ? 0.72 : (deg <= 4 ? 0.56 : (deg <= 8 ? 0.42 : 0.35)));
    var bwEffPcie = etaPcie * pcieUni;
    var bwA2aPcie = 0.75 * bwEffPcie;
    var logP2 = (deg <= 1) ? 0 : Math.ceil(Math.log2(deg));
    var aP2pPcieBase = posNum(hw.pcie_lat_us, pcieUni >= 80 ? 10.0 : (pcieUni >= 40 ? 14.0 : 18.0));
    var aBasePcie = aP2pPcieBase + 4.0;
    var aArPcie = (deg <= 1) ? 0.0 : (aBasePcie + 12.0 * logP2 + (deg > 4 ? 15.0 : 0.0));
    var aP2pPcie = (deg <= 1) ? 0.0 : aP2pPcieBase;
    var aA2aPcie = (deg <= 1) ? 0.0 : (aBasePcie + 7.0 * (deg - 1) + (deg > 4 ? 15.0 : 0.0));
    var aTopkPcie = (deg <= 1) ? 0.0 : (0.7 * aArPcie);

    return {
      use_scale_up: false,
      is_synthetic_scale_up: false,
      link_label: '无 Scale-Up (' + pcieGen + ' P2P ' + Math.round(pcieUni) + ' GB/s)',
      raw_bidir_gbs: pcieUni * 2.0,
      raw_unidir_gbs: pcieUni,
      eff_factor: etaPcie,
      bw_eff_gbs: bwEffPcie,
      bw_eff_a2a_gbs: bwA2aPcie,
      alpha_ar_us: aArPcie,
      alpha_p2p_us: aP2pPcie,
      alpha_a2a_us: aA2aPcie,
      alpha_topk_us: aTopkPcie
    };
  }

  function resolveScaleOutProfile(hw, cfg, P) {
    var deg = Math.max(1, Math.round(posNum(P, 1)));
    var cfgBw = (cfg && Number(cfg.scale_out_bw_gbs) > 0) ? Number(cfg.scale_out_bw_gbs) : 0;
    var hwBw = posNum(hw && hw.scale_out_gbs, (hw && hw.nvlink_gbs >= 1800) ? 100.0 : ((hw && hw.has_nvlink) ? 50.0 : 12.5));
    var bwRaw = (cfgBw > 0) ? cfgBw : hwBw;
    var eff = 0.80;
    var bwEff = bwRaw * eff;
    var bwA2a = bwEff * 0.85;
    var baseLat = posNum(hw && hw.scale_out_lat_us, bwRaw >= 100 ? 3.5 : (bwRaw >= 50 ? 5.0 : 8.0));
    var logP = (deg <= 1) ? 0 : Math.ceil(Math.log2(deg));
    var aP2p = (deg <= 1) ? 0.0 : baseLat;
    var aAr = (deg <= 1) ? 0.0 : (2.0 * baseLat + 1.2 * baseLat * logP);
    var aA2a = (deg <= 1) ? 0.0 : (2.5 * baseLat + 0.8 * baseLat * (deg - 1));
    var aTopk = (deg <= 1) ? 0.0 : (0.7 * aAr);
    var proto = (cfgBw > 0)
      ? ('RDMA ' + Math.round(bwRaw * 8) + 'G')
      : String((hw && hw.scale_out_proto) || (bwRaw >= 100 ? 'IB XDR 800G' : (bwRaw >= 50 ? 'IB NDR 400G' : 'RoCEv2 100G')));
    var bwDisp = (bwRaw < 20 && Math.abs(bwRaw - Math.round(bwRaw)) > 1e-3) ? bwRaw.toFixed(1) : String(Math.round(bwRaw));

    return {
      is_scale_out: true,
      use_scale_up: false,
      is_synthetic_scale_up: false,
      proto: proto,
      link_label: 'Scale-Out ' + proto + ' (' + bwDisp + ' GB/s)',
      bw_raw_gbs: bwRaw,
      raw_unidir_gbs: bwRaw,
      raw_bidir_gbs: bwRaw * 2.0,
      eff_factor: eff,
      bw_eff_gbs: bwEff,
      bw_a2a_gbs: bwA2a,
      bw_eff_a2a_gbs: bwA2a,
      alpha_p2p_us: aP2p,
      alpha_p2p_base_us: baseLat,
      alpha_ar_us: aAr,
      alpha_a2a_us: aA2a,
      alpha_topk_us: aTopk
    };
  }

  function resolveUspDims(cp, hQLocMin, requestedU) {
    var cpDeg = Math.max(1, Math.round(posNum(cp, 1)));
    var hqMin = Math.max(0, Math.round(nonNegNum(hQLocMin, 1)));
    var req = Math.round(posNum(requestedU, 1));
    if (req > 1 && req <= Math.min(hqMin, cpDeg) && (cpDeg % req === 0)) {
      return { cp_u: req, cp_r: cpDeg / req, auto_resolved: false };
    }
    var capU = Math.min(8, hqMin, cpDeg);
    var bestU = 1;
    for (var d = Math.floor(capU); d >= 1; d--) {
      if (cpDeg % d === 0) {
        bestU = d;
        break;
      }
    }
    return { cp_u: bestU, cp_r: cpDeg / bestU, auto_resolved: true };
  }

  function clampToAllowedInt(val, allowed, fallback) {
    var n = Math.round(posNum(val, fallback));
    var best = allowed[0];
    var bestDist = Math.abs(n - best);
    for (var i = 1; i < allowed.length; i++) {
      var dist = Math.abs(n - allowed[i]);
      if (dist < bestDist) {
        bestDist = dist;
        best = allowed[i];
      }
    }
    return best;
  }

  function normalizeCpScheme(raw) {
    var s = String(raw || 'ring_splitkv').toLowerCase();
    if (s === 'ulysses') return 'ulysses';
    if (s === 'magisparse') return 'magisparse';
    if (s === 'usp') return 'usp';
    return 'ring_splitkv';
  }

  function normalizeWorkloadMode(raw) {
    var s = String(raw || 'inference').toLowerCase();
    if (s === 'training') return 'training';
    if (s === 'both') return 'both';
    return 'inference';
  }

  function normalizeTrainCpScheme(raw) {
    var s = String(raw || 'zigzag_ring').toLowerCase();
    if (s === 'ring') return 'ring';
    if (s === 'ulysses') return 'ulysses';
    if (s === 'usp') return 'usp';
    if (s === 'sparse_dispatch' || s === 'magisparse') return 'sparse_dispatch';
    if (s === 'topk_union') return 'topk_union';
    return 'zigzag_ring';
  }

  function normalizeScaleUpMode(raw) {
    var s = String(raw || 'auto').toLowerCase();
    if (s === 'force_on' || s === 'force_scale_up') return 'force_on';
    if (s === 'force_off' || s === 'force_pcie_only') return 'force_off';
    return 'auto';
  }

  /**
   * Normalize raw config with safe defaults and sanitize values.
   */
  function normalizeConfig(rawCfg) {
    var c = rawCfg || {};
    var mode = String(c.mode || 'MSA2');
    var L = Math.max(1, Math.round(posNum(c.L, 68)));
    var H_q = Math.max(1, Math.round(posNum(c.H_q, 128)));
    var H_kv = Math.max(1, Math.round(posNum(c.H_kv, 1)));
    if (H_kv > H_q) H_kv = H_q;

    var d_k = Math.max(16, Math.round(posNum(c.d_k, 256)));
    var d_v = Math.max(16, Math.round(posNum(c.d_v, 192)));
    var d_R = clamp(nonNegNum(c.d_R, 64), 0, d_k);

    var N = Math.max(64, Math.round(posNum(c.N, 1048576)));
    var B = Math.max(1, Math.round(posNum(c.B, 1)));
    var N_q = clamp(Math.round(posNum(c.N_q, 1)), 1, 64);
    var causal = c.causal !== undefined ? Boolean(c.causal) : true;

    var shared_kv = Boolean(c.shared_kv);
    var mla_absorbed = Boolean(c.mla_absorbed);
    var vo_rope = Boolean(c.vo_rope);

    var swa_enabled = Boolean(c.swa_enabled);
    var swa_window = clamp(Math.round(posNum(c.swa_window, 4096)), 16, 8192);
    var swa_layer_ratio = (c.swa_layer_ratio !== undefined && c.swa_layer_ratio !== null && isFinite(Number(c.swa_layer_ratio)))
      ? clamp(Number(c.swa_layer_ratio), 0.0, 1.0)
      : (swa_enabled ? 0.75 : 0.0);
    var kv_seq_compress = Math.max(1, posNum(c.kv_seq_compress, 1));
    var local_swa_window = clamp(Math.round(nonNegNum(c.local_swa_window, 0)), 0, 8192);
    var kv_record_extra_bytes = nonNegNum(c.kv_record_extra_bytes, 0);
    var idx_record_extra_bytes = nonNegNum(c.idx_record_extra_bytes, 0);

    var sparse_enabled = Boolean(c.sparse_enabled);
    var B_k = Math.max(1, Math.round(posNum(c.B_k, 16)));
    var k = Math.max(1, Math.round(posNum(c.k, 128)));
    var local_tokens = nonNegNum(c.local_tokens, 0);

    var indexer_enabled = Boolean(c.indexer_enabled);
    var H_I = nonNegNum(c.H_I, 0);
    var H_Ik = Math.max(1, Math.round(posNum(c.H_Ik, 1)));
    var d_I = Math.max(16, Math.round(posNum(c.d_I, 128)));
    var C_idx = Math.max(1, posNum(c.C_idx, 1));
    var idx_prec = String(c.idx_prec || 'FP4s');
    var lookahead_layers = clamp(Math.round(nonNegNum(c.lookahead_layers, 0)), 0, 4);
    var hsi_pool = nonNegNum(c.hsi_pool, 0);

    var cross_layer_kv_share = clamp(posNum(c.cross_layer_kv_share, 1.0), 0.01, 1.0);
    var cross_layer_idx_reuse = clamp(nonNegNum(c.cross_layer_idx_reuse, 0.0), 0.0, 0.98);
    var ced_prefill_ratio = clamp(posNum(c.ced_prefill_ratio, 1.0), 0.1, 1.0);

    var Br = Math.max(16, Math.round(posNum(c.Br, 128)));
    var Bc = Math.max(16, Math.round(posNum(c.Bc, 64)));
    var double_buffer = c.double_buffer !== undefined ? Boolean(c.double_buffer) : true;
    var recompute_p = c.recompute_p !== undefined ? Boolean(c.recompute_p) : true;
    var traversal = String(c.traversal || 'auto');
    var chunk_Nc = nonNegNum(c.chunk_Nc, 0);
    var fake_accumulator = Boolean(c.fake_accumulator);
    var kl_bwd_enabled = Boolean(c.kl_bwd_enabled);

    var vram_kv_budget_gib = nonNegNum(c.vram_kv_budget_gib, 16);
    var tp_size = Math.max(1, Math.round(posNum(c.tp_size, 1)));
    var cp_size = Math.max(1, Math.round(posNum(c.cp_size, 1)));
    var cp_scheme = normalizeCpScheme(c.cp_scheme);
    var scale_up_mode = normalizeScaleUpMode(c.scale_up_mode);
    var ssd_offload = Boolean(c.ssd_offload);
    var lru_hit_rate = clamp(nonNegNum(c.lru_hit_rate, 0.938), 0.0, 0.999);
    var moe_window_us = posNum(c.moe_window_us, 812);

    var workload_mode = normalizeWorkloadMode(c.workload_mode);
    var train_tp_size = clampToAllowedInt(c.train_tp_size, [1, 2, 4, 8, 16], 1);
    var train_cp_size = clampToAllowedInt(c.train_cp_size, [1, 2, 4, 8, 16, 32, 64], 1);
    var train_cp_scheme = normalizeTrainCpScheme(c.train_cp_scheme);
    var train_usp_ulysses = Math.max(1, Math.round(posNum(c.train_usp_ulysses, 1)));
    var train_sp_enabled = (c.train_sp_enabled !== undefined) ? Boolean(c.train_sp_enabled) : true;
    var dp_attn_enabled = Boolean(c.dp_attn_enabled);
    var pd_disagg_enabled = Boolean(c.pd_disagg_enabled);
    var scale_out_bw_gbs = nonNegNum(c.scale_out_bw_gbs, 0);

    var isLatentName = (mode === 'MLA' || mode === 'DSA');
    var d_k_train = (c.d_k_train !== undefined && c.d_k_train !== null && Number(c.d_k_train) > 0)
      ? Math.round(Number(c.d_k_train))
      : (isLatentName && d_k === 576 && d_v === 512 ? 192 : null);
    var d_v_train = (c.d_v_train !== undefined && c.d_v_train !== null && Number(c.d_v_train) > 0)
      ? Math.round(Number(c.d_v_train))
      : (isLatentName && d_k === 576 && d_v === 512 ? 128 : null);
    var d_model = (c.d_model !== undefined && c.d_model !== null && Number(c.d_model) > 0)
      ? Math.round(Number(c.d_model))
      : null;
    var out_prec = String(c.out_prec || 'BF16');
    var comm_prec = String(c.comm_prec || 'BF16');
    var idx_selection_groups = (c.idx_selection_groups !== undefined && c.idx_selection_groups !== null && Number(c.idx_selection_groups) > 0)
      ? Math.round(Number(c.idx_selection_groups))
      : null;
    var shared_prefix_k = Boolean(c.shared_prefix_k);
    var packed_32bit_topk = (c.packed_32bit_topk !== undefined && c.packed_32bit_topk !== null)
      ? Boolean(c.packed_32bit_topk)
      : (mode === 'MSA2');

    var layer_topology = null;
    if (c.layer_topology && Array.isArray(c.layer_topology.groups) && c.layer_topology.groups.length > 0) {
      var cleanGroups = [];
      for (var gi = 0; gi < c.layer_topology.groups.length; gi++) {
        var grp = c.layer_topology.groups[gi] || {};
        var hasExpLocalSwa = (grp.local_swa !== undefined && grp.local_swa !== null && isFinite(Number(grp.local_swa)));
        var hasExpSrcGrp = (grp.kv_source_group !== undefined && grp.kv_source_group !== null && isFinite(Number(grp.kv_source_group)));
        cleanGroups.push({
          stage: String(grp.stage || 'decoder'),
          layers: Math.max(0, Math.round(nonNegNum(grp.layers, 0))),
          global_attn: Boolean(grp.global_attn),
          kv_compress: Math.max(1, Math.round(posNum(grp.kv_compress, 1))),
          local_swa: hasExpLocalSwa ? Math.max(0, Math.round(Number(grp.local_swa))) : null,
          kv_sources: Math.max(0, Math.round(nonNegNum(grp.kv_sources, 0))),
          kv_source_group: hasExpSrcGrp ? Math.round(Number(grp.kv_source_group)) : null,
          idx_full: Math.max(0, Math.round(nonNegNum(grp.idx_full, 0))),
          idx_reindex: Math.max(0, Math.round(nonNegNum(grp.idx_reindex, 0))),
          idx_reuse: Math.max(0, Math.round(nonNegNum(grp.idx_reuse, 0)))
        });
      }
      var hasExpHsiBlk = (c.layer_topology.hsi_block_size !== undefined && c.layer_topology.hsi_block_size !== null && Number(c.layer_topology.hsi_block_size) > 0);
      var hasExpIndexTopk = (c.layer_topology.index_topk !== undefined && c.layer_topology.index_topk !== null && Number(c.layer_topology.index_topk) > 0);
      layer_topology = {
        groups: cleanGroups,
        prefill_stages: Array.isArray(c.layer_topology.prefill_stages) ? c.layer_topology.prefill_stages.slice() : ['encoder'],
        decode_stages: Array.isArray(c.layer_topology.decode_stages) ? c.layer_topology.decode_stages.slice() : ['encoder', 'decoder'],
        hsi_block_size: hasExpHsiBlk ? Math.max(1, Math.round(Number(c.layer_topology.hsi_block_size))) : null,
        index_topk: hasExpIndexTopk ? Math.max(1, Math.round(Number(c.layer_topology.index_topk))) : null
      };
    }

    return {
      mode: mode,
      L: L,
      H_q: H_q,
      H_kv: H_kv,
      d_k: d_k,
      d_v: d_v,
      d_R: d_R,
      d_model: d_model,
      d_k_train: d_k_train,
      d_v_train: d_v_train,
      N: N,
      B: B,
      N_q: N_q,
      causal: causal,
      shared_kv: shared_kv,
      mla_absorbed: mla_absorbed,
      vo_rope: vo_rope,
      fwd_prec: String(c.fwd_prec || 'FP8'),
      kv_prec: String(c.kv_prec || 'FP8'),
      bwd_prec: String(c.bwd_prec || 'BF16'),
      obuf_prec: String(c.obuf_prec || 'BF16'),
      out_prec: out_prec,
      comm_prec: comm_prec,
      swa_enabled: swa_enabled,
      swa_window: swa_window,
      swa_layer_ratio: swa_layer_ratio,
      kv_seq_compress: kv_seq_compress,
      local_swa_window: local_swa_window,
      kv_record_extra_bytes: kv_record_extra_bytes,
      idx_record_extra_bytes: idx_record_extra_bytes,
      sparse_enabled: sparse_enabled,
      B_k: B_k,
      k: k,
      local_tokens: local_tokens,
      indexer_enabled: indexer_enabled,
      H_I: H_I,
      H_Ik: H_Ik,
      d_I: d_I,
      C_idx: C_idx,
      idx_prec: idx_prec,
      idx_selection_groups: idx_selection_groups,
      shared_prefix_k: shared_prefix_k,
      packed_32bit_topk: packed_32bit_topk,
      layer_topology: layer_topology,
      lookahead_layers: lookahead_layers,
      hsi_pool: hsi_pool,
      cross_layer_kv_share: cross_layer_kv_share,
      cross_layer_idx_reuse: cross_layer_idx_reuse,
      ced_prefill_ratio: ced_prefill_ratio,
      Br: Br,
      Bc: Bc,
      double_buffer: double_buffer,
      recompute_p: recompute_p,
      traversal: traversal,
      chunk_Nc: chunk_Nc,
      fake_accumulator: fake_accumulator,
      kl_bwd_enabled: kl_bwd_enabled,
      vram_kv_budget_gib: vram_kv_budget_gib,
      tp_size: tp_size,
      cp_size: cp_size,
      cp_scheme: cp_scheme,
      scale_up_mode: scale_up_mode,
      ssd_offload: ssd_offload,
      lru_hit_rate: lru_hit_rate,
      moe_window_us: moe_window_us,
      workload_mode: workload_mode,
      train_tp_size: train_tp_size,
      train_cp_size: train_cp_size,
      train_cp_scheme: train_cp_scheme,
      train_usp_ulysses: train_usp_ulysses,
      train_sp_enabled: train_sp_enabled,
      dp_attn_enabled: dp_attn_enabled,
      pd_disagg_enabled: pd_disagg_enabled,
      scale_out_bw_gbs: scale_out_bw_gbs
    };
  }

  function normalizeHw(rawHw) {
    var h = rawHw || {};
    var nativeFp8 = Boolean(h.native_fp8 && Number(h.fp8_tflops) > 0);
    var nativeFp4 = Boolean(h.native_fp4 && Number(h.fp4_tflops) > 0);
    var bf16 = posNum(h.bf16_tflops, 989.5);
    var smemKib = posNum(h.smem_kib, 228);
    var rHwBf16 = posNum(h.r_hw_bf16, 512);
    var nvlinkGbs = nonNegNum(h.nvlink_gbs, 0);
    var pcieGbs = posNum(h.pcie_gbs, 25);
    var hasNvlink = h.has_nvlink !== undefined ? Boolean(h.has_nvlink) : (nvlinkGbs > 0);
    var tmemKib = nonNegNum(h.tmem_kib, 0);
    var has2Cta = Boolean(h.has_2cta_mma);
    var cta2SmemKib = nonNegNum(h.cta2_smem_kib, has2Cta ? smemKib * 2 : 0);
    var cta2TmemKib = has2Cta ? nonNegNum(h.cta2_tmem_kib, tmemKib * 2) : 0;
    var pcieGenDef = pcieGbs >= 80 ? 'PCIe6' : (pcieGbs >= 40 ? 'PCIe5' : 'PCIe4');
    var rawProto = String(h.scale_up_proto || '').trim();
    var resolvedProto;
    if (hasNvlink) {
      if (!rawProto || rawProto.indexOf('None') === 0) {
        resolvedProto = 'Scale-Up';
      } else {
        var bwMatch = rawProto.match(/\((\d+)G\)/);
        resolvedProto = (bwMatch && Math.round(nvlinkGbs) !== Number(bwMatch[1]))
          ? rawProto.replace(/\s*\(\d+G\)/, '').trim()
          : rawProto;
      }
    } else {
      resolvedProto = 'None (' + pcieGenDef + ')';
    }
    var resolvedSuLat = hasNvlink ? posNum(h.scale_up_lat_us, 2.5) : 0;
    var hwIdStr = String(h.id || 'custom_hw');
    var defaultSuDomain = hasNvlink ? ((nvlinkGbs >= 1800 && /nvl72/i.test(hwIdStr)) ? 72 : 8) : 1;
    var scaleUpDomainSize = Math.max(1, Math.round(posNum(h.scale_up_domain_size, defaultSuDomain)));
    var defaultScaleOutGbs = (nvlinkGbs >= 1800) ? 100.0 : (hasNvlink ? 50.0 : 12.5);
    var scaleOutGbs = posNum(h.scale_out_gbs, defaultScaleOutGbs);
    var defaultScaleOutLatUs = (scaleOutGbs >= 100) ? 3.5 : (scaleOutGbs >= 50 ? 5.0 : 8.0);
    var scaleOutLatUs = posNum(h.scale_out_lat_us, defaultScaleOutLatUs);
    var defaultScaleOutProto = (scaleOutGbs >= 100) ? 'IB XDR 800G' : (scaleOutGbs >= 50 ? 'IB NDR 400G' : 'RoCEv2 100G');
    var scaleOutProto = String(h.scale_out_proto || '').trim() || defaultScaleOutProto;

    return {
      id: hwIdStr,
      name: String(h.name || 'Custom GPU'),
      short_name: String(h.short_name || h.name || 'GPU'),
      quadrant: String(h.quadrant || 'Custom'),
      quadrant_label: String(h.quadrant_label || '自定义硬件'),
      vram_gb: posNum(h.vram_gb, 80),
      bw_gbs: posNum(h.bw_gbs, 3350),
      bf16_tflops: bf16,
      fp8_tflops: nativeFp8 ? posNum(h.fp8_tflops, 0) : 0,
      fp4_tflops: nativeFp4 ? posNum(h.fp4_tflops, 0) : 0,
      native_fp8: nativeFp8,
      native_fp4: nativeFp4,
      smem_kib: smemKib,
      rf_kib: posNum(h.rf_kib, 256),
      mma_m: Math.max(16, Math.round(posNum(h.mma_m, 128))),
      r_hw_bf16: rHwBf16,
      r_hw_fp8: posNum(h.r_hw_fp8, 1024),
      r_hw_fp4: posNum(h.r_hw_fp4, 2048),
      nvlink_gbs: nvlinkGbs,
      pcie_gbs: pcieGbs,
      has_nvlink: hasNvlink,
      interconnect: String(h.interconnect || ''),
      arch_gen: String(h.arch_gen || 'Custom'),
      fa_gen: String(h.fa_gen || 'FA2'),
      tmem_kib: tmemKib,
      cta2_smem_kib: cta2SmemKib,
      cta2_tmem_kib: cta2TmemKib,
      sfu_texps: posNum(h.sfu_texps, bf16 / rHwBf16),
      sram_label: String(h.sram_label || ('SMEM ' + Math.round(smemKib) + 'K')),
      has_tma: Boolean(h.has_tma),
      has_2cta_mma: has2Cta,
      scale_up_proto: resolvedProto,
      scale_up_lat_us: resolvedSuLat,
      pcie_lat_us: posNum(h.pcie_lat_us, pcieGbs >= 80 ? 10.0 : (pcieGbs >= 40 ? 14.0 : 18.0)),
      scale_up_domain_size: scaleUpDomainSize,
      scale_out_gbs: scaleOutGbs,
      scale_out_lat_us: scaleOutLatUs,
      scale_out_proto: scaleOutProto,
      envelope_note: String(h.envelope_note || '')
    };
  }

  /**
   * Build multi-hardware SFU / On-chip SMEM+TMEM+2-CTA / 2D Polytope / FA-gen envelope object.
   * Calibrated to attn_bound.md (Sec 1.2, 2.1-2.3, 4.1) and flashattn.md (Sec 4.4, 5.1-5.3).
   */
  function buildHwEnvelope(p) {
    var cfg = p.cfg;
    var hw = p.hw;
    var fwdRes = p.fwdRes;
    var bwdRes = p.bwdRes;
    var smemActive = p.smemActive;
    var bBwd = p.bBwd;
    var mBuf = cfg.double_buffer ? 2 : 1;
    var sharedDkCoeff = 1.0 + (mBuf * cfg.Bc) / Math.max(1, cfg.Br);
    var acc1ctaKib = Math.max(hw.rf_kib, hw.tmem_kib);
    var effCta2SmemKib = hw.has_2cta_mma ? Math.min(2.0 * hw.smem_kib, hw.cta2_smem_kib) : 0;
    var effCta2TmemKib = hw.has_2cta_mma ? Math.min(2.0 * hw.tmem_kib, hw.cta2_tmem_kib) : 0;
    var acc2ctaKib = hw.has_2cta_mma ? Math.min(2.0 * acc1ctaKib, Math.max(hw.rf_kib, effCta2TmemKib)) : 0;

    var smemDenSep = Math.max(1e-6, bBwd * (cfg.Br + mBuf * cfg.Bc));
    var smemDenSh = Math.max(1e-6, bBwd * cfg.Br);
    var accDenSh = Math.max(1e-6, 4.0 * (cfg.Br + cfg.Bc));

    var maxDkDvSep1Tight = Math.max(0, (hw.smem_kib * KIB - 1.0 * bBwd * cfg.Br * cfg.Bc) / smemDenSep);
    var maxDkDvSep1Cons = Math.max(0, (hw.smem_kib * KIB - 2.0 * bBwd * cfg.Br * cfg.Bc) / smemDenSep);
    var maxDkDvSepAcc1 = Math.max(0, (acc1ctaKib * KIB - 4.0 * cfg.Br * cfg.Bc) / Math.max(1e-6, 2.0 * cfg.Br + 4.0 * cfg.Bc));
    // Exact Shared-KV SMEM upper bound RHS for (1 + mBuf * Bc / Br) * d_k + d_v <= RHS
    var max2DkDvSh1Tight = Math.max(0, (hw.smem_kib * KIB - 1.0 * bBwd * cfg.Br * cfg.Bc) / smemDenSh);
    var max2DkDvSh1Cons = Math.max(0, (hw.smem_kib * KIB - 2.0 * bBwd * cfg.Br * cfg.Bc) / smemDenSh);
    var maxDkAccSh1 = Math.max(0, (acc1ctaKib * KIB - 4.0 * cfg.Br * cfg.Bc) / accDenSh);

    var maxDkDvSep2Tight = (hw.has_2cta_mma && effCta2SmemKib > 0)
      ? Math.max(0, (effCta2SmemKib * KIB - 1.0 * bBwd * cfg.Br * cfg.Bc) / smemDenSep)
      : null;
    var max2DkDvSh2Tight = (hw.has_2cta_mma && effCta2SmemKib > 0)
      ? Math.max(0, (effCta2SmemKib * KIB - 1.0 * bBwd * cfg.Br * cfg.Bc) / smemDenSh)
      : null;
    var maxDkAccSh2 = (hw.has_2cta_mma && acc2ctaKib > 0)
      ? Math.max(0, (acc2ctaKib * KIB - 4.0 * cfg.Br * cfg.Bc) / accDenSh)
      : null;

    var maxDkDvSepLow64 = Math.max(0, (hw.smem_kib * KIB - 1.0 * bBwd * 64.0 * 32.0) / (bBwd * 128.0));
    var max2DkDvShLow64 = Math.max(0, (hw.smem_kib * KIB - 1.0 * bBwd * 64.0 * 32.0) / (bBwd * 64.0));
    var maxDkAccShLow64 = Math.max(0, (acc1ctaKib * KIB - 4.0 * 64.0 * 32.0) / (4.0 * (64.0 + 32.0)));

    // 2D Feasible Polytope on [32, 768]^2 (Theorem 2.1 Empty-Set, Shared-KV & Rotary-Free wedges)
    var polyBounds = [32.0, 768.0, 32.0, 768.0];
    var sfuEtaGate = 0.85;
    var sfuMinSum = sfuEtaGate * (fwdRes.r_hw / 2.0);
    var bPoly = 2.0; // BF16 Bwd standard reference

    var smem1S = hw.smem_kib * KIB - 2.0 * bPoly * 128.0 * 64.0;
    var acc1S = acc1ctaKib * KIB - 4.0 * 128.0 * 64.0;
    var planesSep1 = [
      [-1.0, -1.0, -sfuMinSum],
      [512.0, 512.0, smem1S],
      [768.0, 256.0, acc1S]
    ];
    var planesSh1 = [
      [-1.0, -1.0, -sfuMinSum],
      [512.0, 256.0, smem1S],
      [768.0, 0.0, acc1S],
      [-1.0, 1.0, 0.0]
    ];
    var planesSh1Rf = [
      [-1.0, -1.0, -sfuMinSum],
      [512.0, 256.0, smem1S],
      [768.0, 0.0, acc1S],
      [-1.0, 1.0, (!cfg.vo_rope && cfg.d_R > 0) ? -cfg.d_R : 0.0]
    ];
    var polySep1 = clipPolytope2D(polyBounds, planesSep1);
    var polySh1 = clipPolytope2D(polyBounds, planesSh1);
    var polySh1Rf = clipPolytope2D(polyBounds, planesSh1Rf);

    var polySh2 = { vertices: [], area: 0.0, dim: -1, is_empty: true };
    var planesSep2 = null;
    var planesSh2 = null;
    if (hw.has_2cta_mma && effCta2SmemKib > 0) {
      var smem2S = effCta2SmemKib * KIB - 1.0 * bPoly * 128.0 * 64.0;
      var acc2S = acc2ctaKib * KIB - 4.0 * 128.0 * 64.0;
      planesSep2 = [
        [-1.0, -1.0, -sfuMinSum],
        [512.0, 512.0, smem2S],
        [768.0, 256.0, acc2S]
      ];
      planesSh2 = [
        [-1.0, -1.0, -sfuMinSum],
        [512.0, 256.0, smem2S],
        [768.0, 0.0, acc2S],
        [-1.0, 1.0, 0.0]
      ];
      polySh2 = clipPolytope2D(polyBounds, planesSh2);
    }

    var smemLowS = hw.smem_kib * KIB - 1.0 * bPoly * 64.0 * 32.0;
    var accLowS = acc1ctaKib * KIB - 4.0 * 64.0 * 32.0;
    var planesSepLow = [
      [-1.0, -1.0, -sfuMinSum],
      [256.0, 256.0, smemLowS],
      [384.0, 128.0, accLowS]
    ];
    var planesShLow = [
      [-1.0, -1.0, -sfuMinSum],
      [256.0, 128.0, smemLowS],
      [384.0, 0.0, accLowS],
      [-1.0, 1.0, 0.0]
    ];
    var polyShLow64 = clipPolytope2D(polyBounds, planesShLow);

    // Active-tile polytope matching the user's configured (Br, Bc, double_buffer, bBwd, shared_kv, d_R)
    var actCp = (hw.tmem_kib > 0 || hw.smem_kib <= 164) ? 1.0 : 2.0;
    var smemActS = hw.smem_kib * KIB - actCp * bBwd * cfg.Br * cfg.Bc;
    var accActS = acc1ctaKib * KIB - 4.0 * cfg.Br * cfg.Bc;
    var planesActive = p.shared_kv_smem
      ? [
          [-1.0, -1.0, -sfuMinSum],
          [bBwd * (cfg.Br + mBuf * cfg.Bc), bBwd * cfg.Br, smemActS],
          [4.0 * (cfg.Br + cfg.Bc), 0.0, accActS],
          [-1.0, 1.0, (!cfg.vo_rope && cfg.d_R > 0) ? -cfg.d_R : 0.0]
        ]
      : [
          [-1.0, -1.0, -sfuMinSum],
          [bBwd * (cfg.Br + mBuf * cfg.Bc), bBwd * (cfg.Br + mBuf * cfg.Bc), smemActS],
          [4.0 * (cfg.Br + cfg.Bc), 4.0 * cfg.Bc, accActS]
        ];
    var polyActiveTile = clipPolytope2D(polyBounds, planesActive);

    var rotaryFreeOkPoint = !(p.shared_kv_smem && (p.d_v_smem > p.d_k_smem || (!cfg.vo_rope && p.d_v_smem > (p.d_k_smem - cfg.d_R))));
    var in1ctaRaw = pointInHalfPlanes(p.d_k_smem, p.d_v_smem, polyBounds, p.shared_kv_smem ? planesSh1 : planesSep1);
    var in1cta = in1ctaRaw && rotaryFreeOkPoint;
    var in2cta = Boolean(hw.has_2cta_mma && planesSh2 && pointInHalfPlanes(p.d_k_smem, p.d_v_smem, polyBounds, p.shared_kv_smem ? planesSh2 : planesSep2) && rotaryFreeOkPoint);
    var inLow64 = pointInHalfPlanes(p.d_k_smem, p.d_v_smem, polyBounds, p.shared_kv_smem ? planesShLow : planesSepLow) && rotaryFreeOkPoint;
    var inActiveTile = pointInHalfPlanes(p.d_k_smem, p.d_v_smem, polyBounds, planesActive);

    // FlashAttention kernel generation metadata
    var faGen = hw.fa_gen;
    var mmaInst = 'mma.sync';
    if (faGen === 'FA4+' || faGen === 'FA5') mmaInst = 'tcgen05+ UMMA (sm_107)';
    else if (faGen === 'FA4') mmaInst = 'tcgen05.mma UMMA';
    else if (faGen === 'FA3') mmaInst = 'wgmma.mma_async';
    else if (faGen.indexOf('CK-') === 0) mmaInst = 'MFMA';
    else if (faGen.indexOf('Ascend') === 0) mmaInst = 'Cube M=128';

    var asyncCopy = 'cp.async';
    if (hw.has_2cta_mma) asyncCopy = 'TMA + DSMEM 2-CTA';
    else if (hw.has_tma) asyncCopy = 'TMA Async';
    else if (faGen.indexOf('CK-') === 0) asyncCopy = 'Direct Global->LDS';
    else if (faGen.indexOf('Ascend') === 0) asyncCopy = 'MTE2 Async';

    // Full 2-GEMM AB Swap coverage efficiency: S^T = K Q^T and O^T = V^T P^T (gqa.md Sec 4-5)
    var abSwapN = hw.has_2cta_mma ? 16 : 8;
    var abSwapM = 64;
    var abSwapK = (fwdRes.prec === 'FP8' || fwdRes.prec === 'FP4') ? 32 : 16;
    var abBcRef = Math.max(16, cfg.Bc);
    function ceilAxis(x, a) { return Math.ceil(x / a) * a; }
    var abEffFlops = 2.0 * p.mmaRowsDec * abBcRef * (p.d_k_dec + p.d_v_dec);
    var abCovFlops =
      2.0 * ceilAxis(abBcRef, abSwapM) * ceilAxis(p.mmaRowsDec, abSwapN) * ceilAxis(p.d_k_dec, abSwapK) +
      2.0 * ceilAxis(p.d_v_dec, abSwapM) * ceilAxis(p.mmaRowsDec, abSwapN) * ceilAxis(abBcRef, abSwapK);
    var abSwapUtil = abEffFlops / Math.max(1.0, abCovFlops);

    var bwd1ctaFits = (smemActive.smem_tight_kib <= hw.smem_kib && smemActive.rf_tight_kib <= acc1ctaKib);
    var bwd2ctaFits = (hw.has_2cta_mma && effCta2SmemKib > 0 && effCta2TmemKib > 0)
      ? ((smemActive.smem_tight_kib <= effCta2SmemKib) &&
         (smemActive.smem_tight_kib / 2.0 <= hw.smem_kib) &&
         (smemActive.rf_cons_kib <= effCta2TmemKib) &&
         (smemActive.rf_cons_kib / 2.0 <= hw.tmem_kib))
      : false;

    // Zero-stall lookahead batch bounds: fetch-only (Table 5.1 ref) AND full lookahead_hidden (idx + fetch <= W_la)
    // Returns null in synchronous mode (lookahead_layers <= 0) OR when L_look <= 0 (no lookahead layers);
    // solves indexer-only stall even at 0% SSD miss!
    var bMaxFetchOnly = null;
    var bMaxPrefetch = null;
    var bMaxPrefetchSharedK = null;
    var bMaxJoint = null;
    var envLLook = (p.L_look !== undefined) ? p.L_look : Math.max(0, (p.L_global_dec || cfg.L) - Math.min(p.L_global_dec || cfg.L, cfg.lookahead_layers));
    if (cfg.lookahead_layers > 0 && envLLook > 0) {
      var lOffFetchEnv = (p.L_offloaded_fetch !== undefined) ? p.L_offloaded_fetch : p.L_offloaded;
      var hasFetch = Boolean(p.ssdOffloadActive && p.pcieMissRate > 0 && lOffFetchEnv > 0);
      var nvmeLatEnvUs = (hw.pcie_gbs >= 40) ? 80.0 : 100.0;
      var bytesPerReqLayer = 0.0;
      if (hasFetch) {
        var availUs = Math.max(0, p.lookaheadWindowUs - nvmeLatEnvUs);
        bytesPerReqLayer = Math.max(
          1.0,
          p.pcieMissRate * p.T_pcie_entries * p.bytesPerRecordMainStorage * p.effPcieRaf * (cfg.N_q / Math.max(1e-6, p.rhoReuse))
        );
        bMaxFetchOnly = Math.floor((availUs * hw.pcie_gbs * 1e3) / bytesPerReqLayer);
      }
      var idxFlReqWorst = (p.maxIdxCallFlopsReq > 0) ? p.maxIdxCallFlopsReq : p.decFlopsIdxLayerReq;
      var idxByReqWorst = (p.maxIdxCallBytesReq > 0) ? p.maxIdxCallBytesReq : p.decBytesIdxLayerReq;
      var hasLookIdx = Boolean(p.idxActive && idxFlReqWorst > 0);
      if (hasFetch || hasLookIdx) {
        var solveFullLookaheadBMax = function (sharedKMode) {
          if (!hasLookIdx) return bMaxFetchOnly;
          var checkB = function (bVal) {
            var tFetchUsB = hasFetch ? (nvmeLatEnvUs + (bVal * bytesPerReqLayer) / (hw.pcie_gbs * 1e3)) : 0.0;
            var rowsB = sharedKMode ? (bVal * cfg.N_q * cfg.H_I) : (cfg.N_q * cfg.H_I);
            var utilB = rowsB / (Math.ceil(rowsB / hw.mma_m) * hw.mma_m);
            var tIdxCompUsB = (bVal * idxFlReqWorst) / (Math.max(1e-6, utilB * p.idxPeakTflops) * 1e6);
            var tIdxBwUsB = (bVal * idxByReqWorst) / (hw.bw_gbs * 1e3);
            var tIdxUsB = Math.max(tIdxCompUsB, tIdxBwUsB);
            return (tIdxUsB + tFetchUsB) <= p.lookaheadWindowUs + 1e-9;
          };
          if (!checkB(1)) return 0;
          var hi;
          if (hasFetch) {
            hi = Math.max(1, bMaxFetchOnly);
          } else {
            var rCompMin = idxFlReqWorst / (Math.max(1e-6, p.idxPeakTflops) * 1e6);
            var rBwMin = idxByReqWorst / (hw.bw_gbs * 1e3);
            var rMin = Math.max(rCompMin, rBwMin, 1e-12);
            hi = Math.min(10000000, Math.max(1, Math.ceil(p.lookaheadWindowUs / rMin) + hw.mma_m));
            while (hi < 10000000 && checkB(hi)) hi = Math.min(10000000, hi * 2);
          }
          // Binary search on monotone upper envelope, then exact linear walk around boundary for MMA step jumps
          var lo = 1;
          while (lo < hi) {
            var mid = Math.ceil((lo + hi) / 2);
            if (checkB(mid)) lo = mid;
            else hi = mid - 1;
          }
          var bestB = lo;
          var probeCap = Math.min(hasFetch ? Math.max(bMaxFetchOnly, lo + hw.mma_m) : (lo + hw.mma_m), lo + 256);
          for (var pb = lo + 1; pb <= probeCap; pb++) {
            if (checkB(pb)) bestB = pb;
          }
          return bestB;
        };

        bMaxPrefetch = solveFullLookaheadBMax(Boolean(cfg.shared_prefix_k));
        bMaxPrefetchSharedK = solveFullLookaheadBMax(true);
        bMaxJoint = Math.min(p.bsMaxVram, bMaxPrefetch);
      }
    }

    // Verified recommended_tile: evaluate candidate ladder against actual SMEM and Acc limits!
    var tileCandidates = [];
    if (hw.tmem_kib > 0) {
      tileCandidates.push({ Br: 128, Bc: 64, db: true,  c_p: 1, cta: 1, mode_label: faGen + ' 1-CTA (128,64) c_p=1' });
    } else {
      tileCandidates.push({ Br: 128, Bc: 64, db: true,  c_p: 2, cta: 1, mode_label: faGen + ' 1-CTA (128,64) DB' });
      tileCandidates.push({ Br: 128, Bc: 64, db: true,  c_p: 1, cta: 1, mode_label: faGen + ' 1-CTA (128,64) DB c_p=1' });
    }
    if (hw.has_2cta_mma) {
      tileCandidates.push({ Br: 128, Bc: 64, db: true,  c_p: 1, cta: 2, mode_label: faGen + ' 2-CTA (128,64) TMEM' });
    }
    tileCandidates.push(
      { Br: 128, Bc: 64, db: false, c_p: 1, cta: 1, mode_label: faGen + ' 1-CTA (128,64) SB c_p=1' },
      { Br: 64,  Bc: 32, db: true,  c_p: 1, cta: 1, mode_label: 'Low-SMEM (64,32) DB c_p=1' },
      { Br: 64,  Bc: 32, db: false, c_p: 1, cta: 1, mode_label: (hw.smem_kib <= 64 ? 'CDNA3 Low-LDS' : 'Low-SMEM') + ' (64,32) SB c_p=1' },
      { Br: 32,  Bc: 32, db: false, c_p: 1, cta: 1, mode_label: (hw.smem_kib <= 64 ? 'CDNA3 Low-LDS' : 'Ultra-Low-SMEM') + ' (32,32) SB c_p=1' },
      { Br: 32,  Bc: 16, db: false, c_p: 1, cta: 1, mode_label: (hw.smem_kib <= 64 ? 'CDNA3 Low-LDS' : 'Ultra-Low-SMEM') + ' (32,16) SB c_p=1' }
    );
    var recTile = null;
    for (var ti = 0; ti < tileCandidates.length; ti++) {
      var tc = tileCandidates[ti];
      var fp = computeSmemFootprint(tc.Br, tc.Bc, p.d_k_smem, p.d_v_smem, p.shared_kv_smem, tc.db, bBwd);
      var reqSmem = (tc.c_p === 1) ? fp.smem_tight_kib : fp.smem_cons_kib;
      var reqAcc = (tc.c_p === 1) ? fp.rf_tight_kib : fp.rf_cons_kib;
      var fitsTc = (tc.cta === 2)
        ? (effCta2SmemKib > 0 && effCta2TmemKib > 0 &&
           (fp.smem_tight_kib <= effCta2SmemKib) &&
           (fp.smem_tight_kib / 2.0 <= hw.smem_kib) &&
           (fp.rf_cons_kib <= effCta2TmemKib) &&
           (fp.rf_cons_kib / 2.0 <= hw.tmem_kib))
        : ((reqSmem <= hw.smem_kib) && (reqAcc <= acc1ctaKib));
      if (fitsTc) {
        recTile = {
          Br: tc.Br,
          Bc: tc.Bc,
          double_buffer: tc.db,
          c_p: tc.c_p,
          cta: tc.cta,
          fits: true,
          smem_kib: (tc.cta === 2) ? (fp.smem_tight_kib / 2.0) : reqSmem,
          acc_kib: (tc.cta === 2) ? (fp.rf_cons_kib / 2.0) : reqAcc,
          mode_label: tc.mode_label
        };
        break;
      }
    }
    if (!recTile) {
      recTile = {
        Br: null,
        Bc: null,
        double_buffer: false,
        c_p: null,
        cta: null,
        fits: false,
        smem_kib: null,
        acc_kib: null,
        mode_label: '无可行 Tile (须缩小头维或退回非吸收态)'
      };
    }

    // Exact G_min_ridge including fixed Q/O bytes X = d_k*b_Q + d_v*b_O:
    // 2*G*T*D / (T*c_kv + G*X) >= I_0  =>  G >= I_0*T*c_kv / (2*T*D - I_0*X)
    var xQoBytes = p.d_k_dec * p.bQDec + p.d_v_dec * p.bODec;
    var cKvPerGroup = p.bytesPerRecordMainDec / Math.max(1, p.H_kv_dec);
    var tRefRidge = Math.max(1.0, p.T_active);
    var gMinRidgeDenom = 2.0 * tRefRidge * (p.d_k_dec + p.d_v_dec) - p.ridgeFwd * xQoBytes;
    var gMinRidge = (gMinRidgeDenom > 1e-9)
      ? ((p.ridgeFwd * tRefRidge * cKvPerGroup) / gMinRidgeDenom)
      : Infinity;

    return {
      sfu: {
        raw_texps: hw.sfu_texps,
        eff_texps: fwdRes.peak_tflops / Math.max(1, fwdRes.r_hw),
        dk_dv_star_bf16: hw.r_hw_bf16 / 2.0,
        dk_dv_star_fp8: hw.native_fp8 ? (hw.r_hw_fp8 / 2.0) : null,
        dk_dv_star_fp4: hw.native_fp4 ? (hw.r_hw_fp4 / 2.0) : null,
        dk_dv_star_raw_active: fwdRes.peak_tflops / (2.0 * Math.max(0.05, hw.sfu_texps)),
        dk_dv_star_eff_active: fwdRes.r_hw / 2.0,
        dk_dv_85pct_active: sfuMinSum,
        bwd_3dk_2dv_star: bwdRes.r_hw / 2.0,
        bwd_3dk_2dv_actual: 3.0 * p.d_k_bwd + 2.0 * p.d_v_bwd,
        actual_dk_dv: p.d_k_dec + p.d_v_dec,
        sfu_tflops_cap: p.decPSfu,
        poly_exp2_applicable: (hw.id === 'b200_sxm') || (hw.tmem_kib > 0 && (hw.r_hw_fp8 >= 1024 || (hw.native_fp4 && hw.r_hw_fp4 >= 1024)))
      },
      onchip: {
        sram_label: hw.sram_label,
        smem_1cta_kib: hw.smem_kib,
        tmem_1cta_kib: hw.tmem_kib,
        rf_kib: hw.rf_kib,
        total_onchip_1cta_kib: hw.smem_kib + hw.tmem_kib + hw.rf_kib,
        has_2cta_mma: hw.has_2cta_mma,
        cta2_smem_kib: hw.cta2_smem_kib,
        cta2_tmem_kib: hw.cta2_tmem_kib,
        acc_store_1cta_kib: acc1ctaKib,
        acc_store_2cta_kib: acc2ctaKib,
        shared_dk_coeff: sharedDkCoeff,
        bwd_1cta_smem_tight_kib: smemActive.smem_tight_kib,
        bwd_1cta_smem_cons_kib: smemActive.smem_cons_kib,
        bwd_1cta_acc_kib: smemActive.rf_cons_kib,
        bwd_1cta_fits: bwd1ctaFits,
        bwd_2cta_per_sm_smem_kib: hw.has_2cta_mma ? (smemActive.smem_tight_kib / 2.0) : null,
        bwd_2cta_per_sm_tmem_kib: hw.has_2cta_mma ? (smemActive.rf_cons_kib / 2.0) : null,
        bwd_2cta_fits: bwd2ctaFits,
        max_dk_dv_sep_1cta_tight: maxDkDvSep1Tight,
        max_dk_dv_sep_1cta_cons: maxDkDvSep1Cons,
        max_dk_dv_sep_acc_1cta: maxDkDvSepAcc1,
        max_2dk_dv_shared_1cta_tight: max2DkDvSh1Tight,
        max_2dk_dv_shared_1cta_cons: max2DkDvSh1Cons,
        shared_smem_rhs_1cta_tight: max2DkDvSh1Tight,
        shared_smem_rhs_1cta_cons: max2DkDvSh1Cons,
        max_dk_acc_shared_1cta: maxDkAccSh1,
        max_dk_dv_sep_2cta_tight: maxDkDvSep2Tight,
        max_2dk_dv_shared_2cta_tight: max2DkDvSh2Tight,
        max_dk_acc_shared_2cta: maxDkAccSh2,
        max_dk_dv_sep_low64: maxDkDvSepLow64,
        max_2dk_dv_shared_low64: max2DkDvShLow64,
        max_dk_acc_shared_low64: maxDkAccShLow64
      },
      polytope_2d: {
        sfu_eta_gate: sfuEtaGate,
        sfu_min_sum: sfuMinSum,
        sep_1cta: polySep1,
        shared_1cta: polySh1,
        shared_1cta_rotary_free: polySh1Rf,
        shared_2cta: polySh2,
        shared_low64: polyShLow64,
        active_tile: polyActiveTile,
        empty_set_sep_kv: polySep1.is_empty,
        current_point: {
          d_k: p.d_k_smem,
          d_v: p.d_v_smem,
          shared_kv: p.shared_kv_smem,
          rotary_free_ok: rotaryFreeOkPoint,
          in_1cta_feasible_raw: in1ctaRaw,
          in_1cta_feasible: in1cta,
          in_2cta_feasible: in2cta,
          in_low64_feasible: inLow64,
          in_active_tile_feasible: inActiveTile
        }
      },
      fa_kernel: {
        arch_gen: hw.arch_gen,
        fa_gen: faGen,
        mma_inst: mmaInst,
        async_copy: asyncCopy,
        optimal_cp: (hw.tmem_kib > 0 || hw.smem_kib <= 164) ? 1 : 2,
        ab_swap_mma_util: abSwapUtil,
        ab_swap_ai_gain_pct: 0.0,
        ab_swap_recommended: (p.decMmaUtil < 0.99 && (p.decBottleneck === 'COMP' || p.decAiExact >= p.ridgeFwd * 0.5)),
        bwd_deterministic_cost_pct: 40.0,
        tmem_verdict: {
          rf_spill_relief: hw.tmem_kib > 0 ? 5 : (hw.rf_kib >= 512 ? 4 : 0),
          sfu_wall_relief: (hw.r_hw_fp8 <= 512 && hw.native_fp8) ? 5 : (hw.tmem_kib > 0 ? 2 : 1),
          smem_wall_relief: hw.has_2cta_mma ? 3 : 0,
          sparse_traversal_relief: 1
        }
      },
      operating_bounds: {
        g_min_mma: hw.mma_m / gcdInt(hw.mma_m, cfg.N_q),
        g_min_mma_one_tile: Math.ceil(hw.mma_m / cfg.N_q),
        g_min_ridge_1step: gMinRidge,
        g_min_qouter_fwd: p.gStarFwd,
        g_min_qouter_bwd: cfg.B_k * p.gOverBkStar,
        b_max_vram: p.bsMaxVram,
        b_max_usable: p.bsMaxVram,
        b_max_budget: p.bsMaxBudget,
        b_max_prefetch_zero_stall: bMaxPrefetch,
        b_max_prefetch_shared_k: bMaxPrefetchSharedK,
        b_max_fetch_only: bMaxFetchOnly,
        b_max_joint_zero_stall: bMaxJoint,
        recommended_tile: recTile
      }
    };
  }

  /**
   * Producer-attributed per-role TopK cap within a layer_topology group:
   * Reindex layers and their attributed Reuse layers cannot select more entries than min(nFull, hsi_pool)
   * ONLY when the indexer is active (indexer_enabled && sparse_enabled && H_I > 0).
   */
  function topoGroupRoleSplit(gr, nFullG, cfg, topoTopk) {
    if (!gr || !gr.global_attn || gr.layers <= 0) {
      return { full_layers: 0, reidx_layers: 0, t_full: 0, t_reidx: 0, avg_t_glob: 0 };
    }
    if (!cfg.sparse_enabled) {
      return { full_layers: gr.layers, reidx_layers: 0, t_full: nFullG, t_reidx: 0, avg_t_glob: nFullG };
    }
    var idxOn = Boolean(cfg.indexer_enabled && cfg.sparse_enabled && cfg.H_I > 0);
    var tFull = Math.min(nFullG, topoTopk);
    if (!idxOn) {
      return {
        full_layers: gr.layers,
        reidx_layers: 0,
        t_full: tFull,
        t_reidx: 0,
        avg_t_glob: tFull
      };
    }
    var nReidxPool = (cfg.hsi_pool > 0) ? Math.min(nFullG, cfg.hsi_pool) : nFullG;
    var tReidx = Math.min(nReidxPool, topoTopk);
    var nFullCalls = Math.max(0, gr.idx_full || 0);
    var nReidxCalls = Math.max(0, gr.idx_reindex || 0);
    var nReuse = Math.max(0, gr.idx_reuse || 0);
    var nProd = nFullCalls + nReidxCalls;
    var reidxLayers = 0;
    var fullLayers = gr.layers;
    if (nReidxCalls > 0 && nProd > 0) {
      reidxLayers = Math.min(gr.layers, nReidxCalls + nReuse * (nReidxCalls / nProd));
      fullLayers = Math.max(0, gr.layers - reidxLayers);
    }
    var avgTGlob = (fullLayers * tFull + reidxLayers * tReidx) / Math.max(1, gr.layers);
    return {
      full_layers: fullLayers,
      reidx_layers: reidxLayers,
      t_full: tFull,
      t_reidx: tReidx,
      avg_t_glob: avgTGlob
    };
  }

  /**
   * Evaluate one (tp, cp, cpScheme, useScaleUp) inference parallelism operating point
   * against single-card baseline context `ctx`. Returns canonical EvalPoint schema (#24).
   */
  function evaluateParallelPoint(ctx, tpRaw, cpRaw, cpSchemeRaw, useScaleUp) {
    var cfg = ctx.cfg;
    var hw = ctx.hw;
    var tp = Math.max(1, Math.round(posNum(tpRaw, 1)));
    var cp = Math.max(1, Math.round(posNum(cpRaw, 1)));
    var world = tp * cp;
    var cpScheme = normalizeCpScheme(cpSchemeRaw);
    var su = Boolean(useScaleUp);

    var tpLink = resolveInterconnectProfile(hw, su, tp);
    var cpLink = resolveInterconnectProfile(hw, su, cp);
    var domLink = resolveInterconnectProfile(hw, su, Math.max(tp, cp));

    var d_v_eff = (ctx.isLatentMode && cfg.d_v_train) ? cfg.d_v_train : cfg.d_v;
    var dModelComm = ctx.dModelComm;
    var bComm = precBytes(cfg.comm_prec);

    // 1. Constructive Head Placement & VRAM / KV Cache Replication (balanced-Q contiguous table!)
    var tpMainAlloc = allocateHeadPlacement(cfg.H_q, cfg.H_kv, tp);
    var tpDecAlloc = (ctx.H_kv_dec === cfg.H_kv) ? tpMainAlloc : allocateHeadPlacement(cfg.H_q, ctx.H_kv_dec, tp);
    var tpPreAlloc = (ctx.H_kv_pre === cfg.H_kv) ? tpMainAlloc : allocateHeadPlacement(cfg.H_q, ctx.H_kv_pre, tp);
    var tpIdxAlloc = (cfg.H_I > 0) ? allocateHeadPlacement(cfg.H_I, cfg.H_Ik, tp) : allocateHeadPlacement(0, cfg.H_Ik, tp);
    var ulyMainAlloc = (cpScheme === 'ulysses' && cp > 1) ? allocateUlyssesHeadPlacement(cfg.H_q, ctx.H_kv_pre, tp, cp) : null;
    var ulyStoreAlloc = (cpScheme === 'ulysses' && cp > 1)
      ? ((ctx.H_kv_pre === cfg.H_kv) ? ulyMainAlloc : allocateUlyssesHeadPlacement(cfg.H_q, cfg.H_kv, tp, cp))
      : null;
    var ulyIdxAlloc = (cpScheme === 'ulysses' && cp > 1 && cfg.H_I > 0) ? allocateUlyssesHeadPlacement(cfg.H_I, cfg.H_Ik, tp, cp) : null;

    var hQLoc = tpMainAlloc.q_max;
    var hQLocMin = tpMainAlloc.q_min;
    var hKvRingLoc = tpMainAlloc.j_max;
    var hIkLoc = (cfg.H_I > 0) ? tpIdxAlloc.j_max : Math.max(1, Math.ceil(cfg.H_Ik / tp));
    var kvPeakRatioMain = tpMainAlloc.kv_peak_ratio;
    var kvPeakRatioIdx = (cfg.H_I > 0) ? tpIdxAlloc.kv_peak_ratio : (hIkLoc / Math.max(1, cfg.H_Ik));
    var kvDupMain = tpMainAlloc.kv_dup_cluster;
    var kvDupIdx = (cfg.H_I > 0) ? tpIdxAlloc.kv_dup_cluster : ((tp * hIkLoc) / Math.max(1, cfg.H_Ik));
    var kvDupUlysses = ulyStoreAlloc ? ulyStoreAlloc.kv_dup_ulysses : ((cp * Math.max(1, Math.ceil(Math.max(1, hKvRingLoc) / cp))) / Math.max(1, hKvRingLoc));

    var mainGlobal1xGib = ctx.mainGlobal1xGib * cfg.B;
    var idxGlobal1xGib = ctx.idxGlobal1xGib * cfg.B;
    var swaBasePerGpuGib = 0.0;
    if (cfg.swa_enabled) {
      swaBasePerGpuGib = (ctx.L_swa * Math.min(cfg.N / cp, cfg.swa_window) * ctx.bytesPerRecordMainStorage * cfg.B) / GIB;
    } else if (ctx.topoInfo) {
      swaBasePerGpuGib = (ctx.topoInfo.swaPeakPerGpuBytes(cp) * cfg.B) / GIB;
    } else if (cfg.local_swa_window > 0) {
      swaBasePerGpuGib = (cfg.L * Math.min(cfg.N / cp, cfg.local_swa_window) * ctx.bytesPerRecordSwaLocalStorage * cfg.B) / GIB;
    }
    var swaClusterGib = (ctx.kvGibSwaSingle * cfg.B) * kvDupMain;

    // Exact per-rank KV summation: M_peak = max_r(main_r + idx_r + hot_r + swa_r) (no cross-rank max addition!)
    var perRankKvGib = [];
    var perRankFullGib = [];
    var perRankKvBreakdownGib = [];
    var peakRankIdx = 0;
    var peakActiveVal = -1.0;
    var peakFullVal = -1.0;
    var fallbackIdxRatio = (cfg.H_I > 0) ? 0.0 : (hIkLoc / Math.max(1, cfg.H_Ik));
    for (var rr = 0; rr < tp; rr++) {
      var rMainObj = tpMainAlloc.ranks[rr];
      var rIdxObj = tpIdxAlloc.ranks[rr];
      var rMainRatio = (rMainObj && tpMainAlloc.H_kv > 0) ? (rMainObj.kv_count / tpMainAlloc.H_kv) : 0.0;
      var rIdxRatio = (cfg.H_I > 0)
        ? ((rIdxObj && tpIdxAlloc.H_kv > 0) ? (rIdxObj.kv_count / tpIdxAlloc.H_kv) : 0.0)
        : fallbackIdxRatio;
      var rSwa = swaBasePerGpuGib * rMainRatio;
      var rMainFull = mainGlobal1xGib * rMainRatio / cp;
      var rIdxFull = idxGlobal1xGib * rIdxRatio / cp;
      var rFullTot = rMainFull + rIdxFull + rSwa;
      var rResMain = cfg.ssd_offload ? ((ctx.residentMainGib * cfg.B) * rMainRatio / cp) : rMainFull;
      var rResIdx = cfg.ssd_offload ? ((ctx.residentIdxGib * cfg.B) * rIdxRatio / cp) : rIdxFull;
      var rHot = cfg.ssd_offload ? ((ctx.hotPoolGib * cfg.B) * rMainRatio / cp) : 0.0;
      var rActiveTot = rResMain + rResIdx + rHot + rSwa;
      perRankKvGib.push(rActiveTot);
      perRankFullGib.push(rFullTot);
      perRankKvBreakdownGib.push({
        rank: rr,
        l0_l1_main: rResMain,
        indexer: rResIdx,
        hot_lru_pool: rHot,
        swa_local: rSwa,
        total_gib: rActiveTot
      });
      if (rActiveTot > peakActiveVal + 1e-12 || (Math.abs(rActiveTot - peakActiveVal) <= 1e-12 && rFullTot > peakFullVal + 1e-12)) {
        peakActiveVal = rActiveTot;
        peakFullVal = rFullTot;
        peakRankIdx = rr;
      }
    }
    var peakBd = perRankKvBreakdownGib[peakRankIdx] || { l0_l1_main: 0, indexer: 0, hot_lru_pool: 0, swa_local: 0, total_gib: 0 };
    var kvPerGpuGib = peakBd.total_gib;
    var kvFullPerGpuGib = (perRankFullGib.length > 0) ? Math.max.apply(null, perRankFullGib) : 0.0;
    var idxKvPerGpuGib = peakBd.indexer;
    var kvClusterGib = mainGlobal1xGib * kvDupMain + idxGlobal1xGib * kvDupIdx + swaClusterGib;
    var kvClusterHbmGib = cfg.ssd_offload
      ? ((ctx.residentMainGib + ctx.hotPoolGib) * cfg.B * kvDupMain + (ctx.residentIdxGib * cfg.B) * kvDupIdx + swaClusterGib)
      : kvClusterGib;
    var residentBreakdownPerGpuGib = {
      l0_l1_main: peakBd.l0_l1_main,
      indexer: peakBd.indexer,
      hot_lru_pool: peakBd.hot_lru_pool,
      swa_local: peakBd.swa_local
    };

    var kv1xTotalFullGib = Math.max(0, ctx.kvGibFullSingle * cfg.B);
    var kvWastePct = (kvClusterGib > 1e-12) ? Math.max(0, (1.0 - kv1xTotalFullGib / kvClusterGib) * 100.0) : 0.0;
    var kvOverheadPct = (kv1xTotalFullGib > 1e-12) ? Math.max(0, ((kvClusterGib / kv1xTotalFullGib) - 1.0) * 100.0) : 0.0;
    var weightShardFactor = 1.0 / tp;
    var vramCapGib = hw.vram_gb * 0.85;
    var effCapGpuGib = Math.min(ctx.budgetGib, vramCapGib);
    var kvPerGpuSingleReq = kvPerGpuGib / Math.max(1, cfg.B);
    var bsMaxPerGpuBudget = (kvPerGpuSingleReq > 1e-9) ? Math.floor(ctx.budgetGib / kvPerGpuSingleReq) : 9999;
    var bsMaxPerGpu = (kvPerGpuSingleReq > 1e-9) ? Math.floor(effCapGpuGib / kvPerGpuSingleReq) : 9999;

    // 2. Local Head Geometry, Decode AI, MMA Tile & Exact Per-Rank Bottleneck Roofline (max_r over ranks!)
    var hKvLoc = Math.max(1, tpDecAlloc.j_max);
    var gLoc = hQLoc / hKvLoc;
    var gCollapseX = ctx.G_dec / Math.max(1e-6, gLoc);
    var pSfuLoc = ctx.decSfuUtilCap * ctx.fwdRes.peak_tflops;
    var kvReadScaleTp = tpDecAlloc.kv_peak_ratio;

    function evalMainRankDecode(rkObj, cpDiv, nValOpt) {
      var qR = rkObj ? rkObj.q_count : 0;
      if (qR <= 0) {
        return { flops: 0.0, bytes: 0.0, us: 0.0, mma_util: 1.0, model_us: 0.0 };
      }
      var uR = computeRankMmaUtil(rkObj, cfg.N_q, hw.mma_m);
      var pMmaR = uR * ctx.fwdRes.peak_tflops;
      var kvScaleR = (tpDecAlloc.H_kv > 0) ? (rkObj.kv_count / tpDecAlloc.H_kv) : 0.0;
      var qOBytesR = qR * cfg.N_q * (ctx.d_k_dec * ctx.bQDec + ctx.d_v_dec * ctx.bODec);
      var nUse = (nValOpt !== undefined) ? nValOpt : cfg.N;
      var nGlobCompU = (cfg.kv_seq_compress > 1) ? Math.floor(nUse / cfg.kv_seq_compress) : nUse;
      var nonTopoCandU = (ctx.idxActive && cfg.hsi_pool > 0) ? Math.min(nGlobCompU, cfg.hsi_pool) : nGlobCompU;
      var tGlobDecU = cfg.sparse_enabled ? Math.min(nonTopoCandU, cfg.k * cfg.B_k) : nGlobCompU;
      var uGlobDecReqU = (tGlobDecU > 0)
        ? Math.min(Math.max(1, nGlobCompU), (cfg.N_q * tGlobDecU) / Math.max(1e-6, ctx.rhoReuseRaw))
        : 0.0;
      var rhoU = (uGlobDecReqU > 1e-9 && tGlobDecU > 0)
        ? ((cfg.N_q * tGlobDecU) / uGlobDecReqU)
        : ctx.rhoReuseRaw;

      if (ctx.topoInfo) {
        var dgsR = ctx.topoInfo.decode_groups;
        var tTopkR = cfg.sparse_enabled ? ctx.topoInfo.index_topk : nUse;
        var sumF = 0.0, sumB = 0.0, sumUs = 0.0, sumL = 0;
        for (var tgi = 0; tgi < dgsR.length; tgi++) {
          var tg = dgsR[tgi];
          var nGlobG = (tg.kv_compress > 1) ? Math.floor(nUse / tg.kv_compress) : nUse;
          var grpSwaLoc = (tg.local_swa !== null && tg.local_swa !== undefined) ? tg.local_swa : cfg.local_swa_window;
          var tLocG = (grpSwaLoc > 0) ? Math.min(nUse / cpDiv, grpSwaLoc) : 0;
          var splitG = topoGroupRoleSplit(tg, nGlobG, cfg, tTopkR);
          var subParts = [];
          if (splitG.full_layers > 0) subParts.push({ w: splitG.full_layers, tGlob: splitG.t_full });
          if (splitG.reidx_layers > 0) subParts.push({ w: splitG.reidx_layers, tGlob: splitG.t_reidx });
          if (subParts.length === 0) subParts.push({ w: tg.layers, tGlob: 0 });
          for (var spi = 0; spi < subParts.length; spi++) {
            var spW = subParts[spi].w;
            var tGlobG = subParts[spi].tGlob;
            var tGlobLocG = tGlobG / cpDiv;
            var fG = 2.0 * qR * cfg.N_q * (tGlobLocG + tLocG) * (ctx.d_k_dec + ctx.d_v_dec);
            var uGlobLocG = (tGlobLocG > 0)
              ? ((cpDiv === 1)
                ? Math.min(Math.max(1, nGlobG), (cfg.N_q * tGlobG) / Math.max(1e-6, ctx.rhoReuseRaw))
                : Math.min(nGlobG / cpDiv, (cfg.N_q * tGlobLocG) / Math.max(1e-6, rhoU)))
              : 0.0;
            var bKvG = (uGlobLocG * ctx.bytesPerRecordMainDec + tLocG * ctx.bytesPerRecordSwaLocalDec) * kvScaleR;
            var bG = bKvG + qOBytesR;
            var usG = Math.max(
              (cfg.B * fG) / (Math.max(1e-6, pMmaR) * 1e6),
              (cfg.B * bG) / (hw.bw_gbs * 1e3),
              (cfg.B * fG) / (Math.max(1e-6, pSfuLoc) * 1e6)
            );
            sumF += spW * fG;
            sumB += spW * bG;
            sumUs += spW * usG;
            sumL += spW;
          }
        }
        var lDen = Math.max(1, sumL);
        return { flops: sumF / lDen, bytes: sumB / lDen, us: sumUs / lDen, mma_util: uR, model_us: sumUs };
      }
      if (cfg.swa_enabled) {
        var tSwaLoc = Math.min(nUse / cpDiv, cfg.swa_window);
        var tFullLoc = tGlobDecU / cpDiv;
        var recDecR = ctx.bytesPerRecordMainDec * kvScaleR;
        var fSwaLoc = 2.0 * qR * cfg.N_q * tSwaLoc * (ctx.d_k_dec + ctx.d_v_dec);
        var bSwaLoc = tSwaLoc * recDecR + qOBytesR;
        var usSwaLoc = Math.max(
          (cfg.B * fSwaLoc) / (Math.max(1e-6, pMmaR) * 1e6),
          (cfg.B * bSwaLoc) / (hw.bw_gbs * 1e3),
          (cfg.B * fSwaLoc) / (Math.max(1e-6, pSfuLoc) * 1e6)
        );
        var fFullLoc = 2.0 * qR * cfg.N_q * tFullLoc * (ctx.d_k_dec + ctx.d_v_dec);
        var uFullLoc = Math.min(nGlobCompU / cpDiv, (cfg.N_q * tFullLoc) / Math.max(1e-6, rhoU));
        var bFullLoc = uFullLoc * recDecR + qOBytesR;
        var usFullLoc = Math.max(
          (cfg.B * fFullLoc) / (Math.max(1e-6, pMmaR) * 1e6),
          (cfg.B * bFullLoc) / (hw.bw_gbs * 1e3),
          (cfg.B * fFullLoc) / (Math.max(1e-6, pSfuLoc) * 1e6)
        );
        var avgUs = (ctx.L_swa * usSwaLoc + ctx.L_full * usFullLoc) / cfg.L;
        return {
          flops: (ctx.L_swa * fSwaLoc + ctx.L_full * fFullLoc) / cfg.L,
          bytes: (ctx.L_swa * bSwaLoc + ctx.L_full * bFullLoc) / cfg.L,
          us: avgUs,
          mma_util: uR,
          model_us: ctx.L_global_dec * avgUs
        };
      }
      var tGlobLoc = tGlobDecU / cpDiv;
      var tSwaAddonLoc = (cfg.local_swa_window > 0) ? Math.min(nUse / cpDiv, cfg.local_swa_window) : 0.0;
      var tLoc = tGlobLoc + tSwaAddonLoc;
      var fLocR = 2.0 * qR * cfg.N_q * tLoc * (ctx.d_k_dec + ctx.d_v_dec);
      var uGlobLoc = Math.min(nGlobCompU / cpDiv, (cfg.N_q * tGlobLoc) / Math.max(1e-6, rhoU));
      var bLocR = (uGlobLoc * ctx.bytesPerRecordMainDec + tSwaAddonLoc * ctx.bytesPerRecordSwaLocalDec) * kvScaleR + qOBytesR;
      var usLocR = Math.max(
        (cfg.B * fLocR) / (Math.max(1e-6, pMmaR) * 1e6),
        (cfg.B * bLocR) / (hw.bw_gbs * 1e3),
        (cfg.B * fLocR) / (Math.max(1e-6, pSfuLoc) * 1e6)
      );
      return {
        flops: fLocR,
        bytes: bLocR,
        us: usLocR,
        mma_util: uR,
        model_us: ctx.L_global_dec * usLocR
      };
    }

    var decFlopsMainLoc = 0.0, decBytesMainLoc = 0.0, aiDecLoc = 0.0, decLocalMainUs = -1.0;
    var mmaUtilLoc = 1.0;
    for (var rkd = 0; rkd < tpDecAlloc.ranks.length; rkd++) {
      var rkRes = evalMainRankDecode(tpDecAlloc.ranks[rkd], cp, cfg.N);
      if (tpDecAlloc.ranks[rkd].q_count <= 0) continue;
      if (rkRes.us > decLocalMainUs + 1e-12) {
        decLocalMainUs = rkRes.us;
        decFlopsMainLoc = rkRes.flops;
        decBytesMainLoc = rkRes.bytes;
        mmaUtilLoc = rkRes.mma_util;
      }
    }
    if (decLocalMainUs < 0) decLocalMainUs = 0.0;
    aiDecLoc = decFlopsMainLoc / Math.max(1, decBytesMainLoc);
    var decodeHbmBwAggGbs = hw.bw_gbs * cp / Math.max(1e-9, kvReadScaleTp);

    // Local Indexer Decode (exact per-rank bottleneck across tpIdxAlloc.ranks!)
    var hILoc = tpIdxAlloc.q_max;
    var idxReadScaleTp = kvPeakRatioIdx;
    var decLocalIdxUs = 0.0;
    var decLocalIdxTotalUs = 0.0;
    var topoIdxCalls = 0;
    var idxKeysPerBlockPar = Math.max(1.0, cfg.B_k / Math.max(1.0, cfg.C_idx));

    function evalIdxCallForRankUs(rkIdxObj, keysCount, isBoundedHsi, nBlocksCand, rolePrec) {
      var hIR = rkIdxObj ? rkIdxObj.q_count : 0;
      if (hIR <= 0) return 0.0;
      var rp = rolePrec || (isBoundedHsi ? ctx.idxRoleReidx : ctx.idxRoleFull);
      var rowsIR = cfg.shared_prefix_k ? (cfg.B * cfg.N_q * hIR) : (cfg.N_q * hIR);
      var utilIR = rowsIR / (Math.ceil(rowsIR / hw.mma_m) * hw.mma_m);
      var idxScaleIR = (tpIdxAlloc.H_kv > 0) ? (rkIdxObj.kv_count / tpIdxAlloc.H_kv) : 0.0;
      var fl = 2.0 * hIR * cfg.N_q * keysCount * cfg.d_I;
      var bK = keysCount * rp.record_read_bytes * idxScaleIR;
      var bScore = isBoundedHsi ? 0.0 : (cfg.N_q * ctx.gSel * nBlocksCand * 2.0);
      var by = bK + (hIR * cfg.N_q * cfg.d_I * 2.0) + bScore;
      var tC = (cfg.B * fl) / (Math.max(1e-6, utilIR * rp.tflops) * 1e6);
      var tB = (cfg.B * by) / (hw.bw_gbs * 1e3);
      return Math.max(tC, tB);
    }

    function evalIdxCallMaxRankUs(keysCount, isBoundedHsi, nBlocksCand, rolePrec) {
      var mx = 0.0;
      for (var ri = 0; ri < tpIdxAlloc.ranks.length; ri++) {
        var tR = evalIdxCallForRankUs(tpIdxAlloc.ranks[ri], keysCount, isBoundedHsi, nBlocksCand, rolePrec);
        if (tR > mx) mx = tR;
      }
      return mx;
    }

    if (ctx.idxActive) {
      if (ctx.topoInfo) {
        var dg = ctx.topoInfo.decode_groups;
        var hsiBlkPar = Math.max(1, ctx.topoInfo.hsi_block_size);
        for (var jg = 0; jg < dg.length; jg++) {
          var gr = dg[jg];
          var nFullG = (gr.kv_compress > 1) ? Math.floor(cfg.N / gr.kv_compress) : cfg.N;
          if (gr.idx_full > 0) {
            topoIdxCalls += gr.idx_full;
            decLocalIdxTotalUs += gr.idx_full * evalIdxCallMaxRankUs(nFullG / cp, false, Math.ceil((nFullG / cp) / hsiBlkPar), ctx.idxRoleFull);
          }
          if (gr.idx_reindex > 0) {
            topoIdxCalls += gr.idx_reindex;
            var isHsiBoundedG = (cfg.hsi_pool > 0);
            var nReidxG = isHsiBoundedG ? Math.min(nFullG, cfg.hsi_pool) : nFullG;
            var reidxRoleG = isHsiBoundedG ? ctx.idxRoleReidx : ctx.idxRoleFull;
            decLocalIdxTotalUs += gr.idx_reindex * evalIdxCallMaxRankUs(nReidxG / cp, isHsiBoundedG, Math.ceil((nReidxG / cp) / hsiBlkPar), reidxRoleG);
          }
        }
        decLocalIdxUs = (topoIdxCalls > 0) ? (decLocalIdxTotalUs / topoIdxCalls) : 0.0;
      } else {
        var idxKeysLoc = ctx.idxEffectiveKeys / cp;
        var nonTopoRole = (cfg.hsi_pool > 0) ? ctx.idxRoleReidx : ctx.idxRoleFull;
        decLocalIdxUs = evalIdxCallMaxRankUs(idxKeysLoc, cfg.hsi_pool > 0, Math.ceil(idxKeysLoc / idxKeysPerBlockPar), nonTopoRole);
        decLocalIdxTotalUs = ctx.L_idx_dec * decLocalIdxUs;
      }
    }

    // 3. Decode Collectives (Row-Parallel W_O TP AllReduce on d_model + CP Split-KV LSE Merge + Sparse TopK Merge)
    var decTpLatUs = 0.0;
    var decTpBwUs = 0.0;
    if (tp > 1) {
      var sTpDec = cfg.B * cfg.N_q * dModelComm * bComm;
      var vTpDec = 2.0 * ((tp - 1.0) / tp) * sTpDec;
      decTpLatUs = tpLink.alpha_ar_us;
      decTpBwUs = vTpDec / (tpLink.bw_eff_gbs * 1e3);
    }
    var decTpCommUs = decTpLatUs + decTpBwUs;
    var tpIdxSyncNote = (tp > 1 && ctx.idxActive)
      ? ('TP=' + tp + ' 切分 ' + cfg.H_I + ' 索引头须跨 TP 归约打分或各卡复制索引器')
      : '';

    var decCpLseLatUs = 0.0;
    var decCpLseBwUs = 0.0;
    var decCpTopkLatUs = 0.0;
    var decCpTopkBwUs = 0.0;
    var decCpTopkFullUs = 0.0;
    var decCpTopkReidxUs = 0.0;
    var idxCommTopkPayloadBytes = 0.0;
    var idxCommTopkFinalBytes = 0.0;
    var idxCommTopkCandBytes = 0.0;
    if (cp > 1) {
      var sLse = cfg.B * cfg.N_q * hQLoc * (d_v_eff * bComm + 4.0);
      var vLse = 2.0 * ((cp - 1.0) / cp) * sLse;
      decCpLseLatUs = cpLink.alpha_ar_us;
      decCpLseBwUs = vLse / (cpLink.bw_eff_gbs * 1e3);

      if (ctx.idxActive) {
        var sTopk = 0.0;
        if (ctx.topoInfo) {
          var hsiBlkTopk = Math.max(1, ctx.topoInfo.hsi_block_size);
          var finalPosCount = (cfg.hsi_pool > 0) ? Math.max(1, Math.min(ctx.topoTopk, cfg.hsi_pool)) : Math.max(1, ctx.topoTopk);
          var posEntryBytes = (cfg.packed_32bit_topk && ctx.packed32BitPosOk) ? 4.0 : 8.0;
          var fullEntryBytes = (cfg.packed_32bit_topk && ctx.packed32BitFullOk !== false) ? 4.0 : 8.0;
          idxCommTopkFinalBytes = cfg.B * cfg.N_q * ctx.gSel * finalPosCount * posEntryBytes;
          var candBlkCount = (cfg.hsi_pool > 0)
            ? Math.max(1, Math.min(Math.ceil(ctx.topoInfo.max_full_scan_span / hsiBlkTopk), Math.ceil(cfg.hsi_pool / hsiBlkTopk)))
            : Math.max(1, ctx.topoTopk);
          idxCommTopkCandBytes = cfg.B * cfg.N_q * ctx.gSel * candBlkCount * fullEntryBytes;
          var nFullCallsTopk = ctx.topoInfo.full_idx_calls;
          var nReidxCallsTopk = ctx.topoInfo.reidx_calls;
          var totCallsTopk = Math.max(1, nFullCallsTopk + nReidxCallsTopk);
          sTopk = (nFullCallsTopk * idxCommTopkCandBytes + nReidxCallsTopk * idxCommTopkFinalBytes) / totCallsTopk;
          decCpTopkFullUs = cpLink.alpha_topk_us + (2.0 * ((cp - 1.0) / cp) * idxCommTopkCandBytes) / (cpLink.bw_eff_gbs * 1e3);
          decCpTopkReidxUs = cpLink.alpha_topk_us + (2.0 * ((cp - 1.0) / cp) * idxCommTopkFinalBytes) / (cpLink.bw_eff_gbs * 1e3);
        } else {
          var effKComm = (cfg.hsi_pool > 0) ? Math.min(cfg.k, Math.ceil(cfg.hsi_pool / Math.max(1, cfg.B_k))) : cfg.k;
          sTopk = cfg.B * cfg.N_q * ctx.gSel * effKComm * ((cfg.packed_32bit_topk && ctx.packed32BitOk) ? 4.0 : 8.0);
          idxCommTopkFinalBytes = sTopk;
          idxCommTopkCandBytes = sTopk;
        }
        idxCommTopkPayloadBytes = sTopk;
        var vTopk = 2.0 * ((cp - 1.0) / cp) * sTopk;
        decCpTopkLatUs = cpLink.alpha_topk_us;
        decCpTopkBwUs = vTopk / (cpLink.bw_eff_gbs * 1e3);
      }
    }
    var decCpLseUs = decCpLseLatUs + decCpLseBwUs;
    var idxCommTopkUs = decCpTopkLatUs + decCpTopkBwUs;

    var idxCallsModel = ctx.topoInfo ? topoIdxCalls : ctx.L_idx_dec;
    var idxLayerWeight = idxCallsModel / Math.max(1, ctx.L_global_dec);
    var decLocalIdxAvgLayerUs = ctx.topoInfo ? (decLocalIdxTotalUs / Math.max(1, ctx.L_global_dec)) : (idxLayerWeight * decLocalIdxUs);
    var decLocalLayerUs = decLocalMainUs + decLocalIdxAvgLayerUs;
    var decCommLatLayerUs = decTpLatUs + decCpLseLatUs + idxLayerWeight * decCpTopkLatUs;
    var decCommBwLayerUs = decTpBwUs + decCpLseBwUs + idxLayerWeight * decCpTopkBwUs;
    var decCommLayerUs = decCommLatLayerUs + decCommBwLayerUs;
    var decTotalLayerUs = decLocalLayerUs + decCommLayerUs;
    var decTotalModelMs = (ctx.L_global_dec * decTotalLayerUs) / 1000.0;
    var decCommSharePct = (decTotalLayerUs > 1e-9) ? (decCommLayerUs / decTotalLayerUs) * 100.0 : 0.0;
    var decNetSpeedup = (decTotalModelMs > 1e-9) ? (ctx.decTSerialTotalMs / decTotalModelMs) : 1.0;

    // Unified Per-Layer Lookahead Timeline (strictly identical to single-GPU at TP=1, CP=1,
    // scaled by local TP KV head ratio (kvPeakRatioMain / cp) per GPU for SSD PCIe/DMA!)
    var pcieScalePerGpu = kvPeakRatioMain / cp;
    var pcieStepMbPerGpu = ctx.ssdOffloadActive ? ((ctx.pcieStepBytes / 1e6) * pcieScalePerGpu) : 0.0;
    var pcieStepMsPerGpu = ctx.ssdOffloadActive ? ((ctx.pcieStepBytes * pcieScalePerGpu) / (hw.pcie_gbs * 1e9)) * 1e3 : 0.0;
    var pcieStepMbCluster = ctx.ssdOffloadActive ? ((ctx.pcieStepBytes / 1e6) * kvDupMain) : 0.0;
    var pcieStepMbRangePerGpu = (ctx.topoInfo)
      ? [pcieStepMbPerGpu, ctx.ssdOffloadActive ? ((ctx.pcieStepBytesUpper / 1e6) * pcieScalePerGpu) : 0.0]
      : null;
    var pcieLayerLocUs = ctx.ssdOffloadActive ? (ctx.pcieLayerUs * pcieScalePerGpu) : 0.0;
    var nvmeLatLocUs = (ctx.ssdOffloadActive && ctx.pcieStepBytes > 0 && pcieScalePerGpu > 0) ? ctx.nvmeLatUs : 0.0;
    var tFetchLayerLocUs = nvmeLatLocUs + pcieLayerLocUs;
    var lOffFetchPar = (ctx.L_offloaded_fetch !== undefined) ? ctx.L_offloaded_fetch : ctx.L_offloaded;
    var parLayerEvents = null;
    if (ctx.topoInfo) {
      var hsiBlkEvPar = Math.max(1, ctx.topoInfo.hsi_block_size);
      parLayerEvents = buildTopoLayerEvents({
        decode_groups: ctx.topoInfo.decode_groups,
        idx_active: ctx.idxActive,
        ssd_offload_active: ctx.ssdOffloadActive,
        kv_sources: ctx.kvSources,
        L_res_sources: (ctx.L_res_sources !== undefined) ? ctx.L_res_sources : ctx.L_resident,
        t_fetch_layer_us: tFetchLayerLocUs,
        eval_src_fetch_us: function (src) {
          if (!ctx.ssdOffloadActive || src.pinned || !(src.fetch_bytes_active > 0) || !(pcieScalePerGpu > 0)) return 0.0;
          var pcieSrcUs = ((src.fetch_bytes_active * pcieScalePerGpu) / (hw.pcie_gbs * 1e3));
          return ctx.nvmeLatUs + pcieSrcUs;
        },
        eval_full_us: function (grE) {
          var nFG = (grE.kv_compress > 1) ? Math.floor(cfg.N / grE.kv_compress) : cfg.N;
          return evalIdxCallMaxRankUs(nFG / cp, false, Math.ceil((nFG / cp) / hsiBlkEvPar), ctx.idxRoleFull);
        },
        eval_reidx_us: function (grE) {
          var nFG = (grE.kv_compress > 1) ? Math.floor(cfg.N / grE.kv_compress) : cfg.N;
          var isHsiE = (cfg.hsi_pool > 0);
          var nRG = isHsiE ? Math.min(nFG, cfg.hsi_pool) : nFG;
          return evalIdxCallMaxRankUs(nRG / cp, isHsiE, Math.ceil((nRG / cp) / hsiBlkEvPar), isHsiE ? ctx.idxRoleReidx : ctx.idxRoleFull);
        },
        t_topk_full_us: decCpTopkFullUs,
        t_topk_reidx_us: decCpTopkReidxUs
      });
    }
    var parLookahead = computeLookaheadTimeline({
      source: (world > 1) ? 'parallel_active' : 'single_gpu',
      L_dec: ctx.L_global_dec,
      lookahead_layers: cfg.lookahead_layers,
      lookahead_window_us: ctx.lookaheadWindowUs,
      t_main_layer_us: decLocalMainUs,
      t_main_comm_layer_us: decTpCommUs + decCpLseUs,
      t_idx_layer_us: decLocalIdxUs,
      t_topk_comm_us: idxCommTopkUs,
      idx_layer_weight: idxLayerWeight,
      use_exact_idx_total: Boolean(ctx.topoInfo),
      t_idx_total_us: decLocalIdxTotalUs + idxCallsModel * idxCommTopkUs,
      L_idx_calls: idxCallsModel,
      ssd_offload_active: ctx.ssdOffloadActive,
      L_resident: ctx.L_resident,
      L_offloaded: lOffFetchPar,
      t_fetch_layer_us: tFetchLayerLocUs,
      t_nvme_us: nvmeLatLocUs,
      t_pcie_layer_us: pcieLayerLocUs,
      layer_events: parLayerEvents
    });
    var idxLookaheadOk = (cfg.lookahead_layers > 0) ? parLookahead.lookahead_hidden : (!ctx.idxActive && !ctx.ssdOffloadActive);
    var decLookaheadModelMs = parLookahead.crit_total_ms;
    var decLookaheadSpeedup = (decLookaheadModelMs > 1e-9) ? (ctx.decTLookaheadCritMs / decLookaheadModelMs) : 1.0;
    var decActivePathMode = (cfg.lookahead_layers > 0 || ctx.ssdOffloadActive) ? 'lookahead_crit' : 'serial_kernel';
    var decEffectiveSpeedup = (decActivePathMode === 'lookahead_crit') ? decLookaheadSpeedup : decNetSpeedup;
    var decStepWithMoeSpeedup = null;
    if (cfg.lookahead_layers > 0) {
      var moeTotalMs = (ctx.L_global_dec * cfg.moe_window_us) / 1000.0;
      decStepWithMoeSpeedup = (ctx.decTLookaheadCritMs + moeTotalMs) / Math.max(1e-9, decLookaheadModelMs + moeTotalMs);
    }

    var decCommRegime = 'NONE';
    if (decCommLayerUs > 1e-9) {
      decCommRegime = (decCommLatLayerUs >= decCommBwLayerUs) ? 'LATENCY_BOUND' : 'BW_BOUND';
    }

    // Exact CP Decode Break-Even Context Length N_breakeven via piecewise-knot + residue-class exact transition bands
    // over the exact discrete per-rank Decode evaluator at fixed TP: compares (tp, cp) vs (tp, 1).
    var nBreakeven = null;
    var nBreakevenSustained = null;
    var nBreakevenInterval = null;
    var nBreakevenIntervals = null;
    if (cp > 1) {
      var evalDecodeTotalUsAtN = function (nVal, cpDiv) {
        var mainModelUs = 0.0;
        for (var rkn = 0; rkn < tpDecAlloc.ranks.length; rkn++) {
          if (tpDecAlloc.ranks[rkn].q_count <= 0) continue;
          var rknRes = evalMainRankDecode(tpDecAlloc.ranks[rkn], cpDiv, nVal);
          if (rknRes.model_us > mainModelUs) mainModelUs = rknRes.model_us;
        }

        var idxModelUs = 0.0;
        var cpTopkModelUs = 0.0;
        if (ctx.idxActive) {
          var nGlobCompN = (cfg.kv_seq_compress > 1) ? Math.floor(nVal / cfg.kv_seq_compress) : nVal;
          if (ctx.topoInfo) {
            var dgiArr = ctx.topoInfo.decode_groups;
            var hsiBlkN = Math.max(1, ctx.topoInfo.hsi_block_size);
            var maxFullSpanN = 0;
            for (var ji = 0; ji < dgiArr.length; ji++) {
              var gr = dgiArr[ji];
              var nFullG = (gr.kv_compress > 1) ? Math.floor(nVal / gr.kv_compress) : nVal;
              if (gr.idx_full > 0) {
                idxModelUs += gr.idx_full * evalIdxCallMaxRankUs(nFullG / cpDiv, false, Math.ceil((nFullG / cpDiv) / hsiBlkN), ctx.idxRoleFull);
                if (nFullG > maxFullSpanN) maxFullSpanN = nFullG;
              }
              if (gr.idx_reindex > 0) {
                var isHsiN = (cfg.hsi_pool > 0);
                var nReidxG = isHsiN ? Math.min(nFullG, cfg.hsi_pool) : nFullG;
                idxModelUs += gr.idx_reindex * evalIdxCallMaxRankUs(nReidxG / cpDiv, isHsiN, Math.ceil((nReidxG / cpDiv) / hsiBlkN), isHsiN ? ctx.idxRoleReidx : ctx.idxRoleFull);
                if (!isHsiN && nFullG > maxFullSpanN) maxFullSpanN = nFullG;
              }
            }
            if (cpDiv > 1 && idxCallsModel > 0) {
              var rawPosN = cfg.sparse_enabled ? ctx.topoInfo.index_topk : nVal;
              var fPosN = (cfg.hsi_pool > 0) ? Math.max(1, Math.min(rawPosN, cfg.hsi_pool)) : Math.max(1, rawPosN);
              var posBytesN = (cfg.packed_32bit_topk && nVal <= 65536) ? 4.0 : 8.0;
              var fullBlkOkN = (maxFullSpanN <= 0) || (Math.ceil(Math.max(1, maxFullSpanN) / hsiBlkN) <= 65536);
              var fullBytesN = (cfg.packed_32bit_topk && fullBlkOkN) ? 4.0 : 8.0;
              var fBytesN = cfg.B * cfg.N_q * ctx.gSel * fPosN * posBytesN;
              var cBlkN = (cfg.hsi_pool > 0)
                ? Math.max(1, Math.min(Math.ceil(maxFullSpanN / hsiBlkN), Math.ceil(cfg.hsi_pool / hsiBlkN)))
                : Math.max(1, rawPosN);
              var cBytesN = cfg.B * cfg.N_q * ctx.gSel * cBlkN * fullBytesN;
              var nF = ctx.topoInfo.full_idx_calls;
              var nR = ctx.topoInfo.reidx_calls;
              var sTopkN = (nF * cBytesN + nR * fBytesN) / Math.max(1, nF + nR);
              var vTopkN = 2.0 * ((cpDiv - 1.0) / cpDiv) * sTopkN;
              cpTopkModelUs = idxCallsModel * (cpLink.alpha_topk_us + vTopkN / (cpLink.bw_eff_gbs * 1e3));
            }
          } else {
            var idxKeysN = (cfg.hsi_pool > 0)
              ? Math.min(nGlobCompN, cfg.hsi_pool)
              : ((cfg.C_idx > 1) ? Math.floor(nVal / cfg.C_idx) : nVal);
            var idxKeysLocN = idxKeysN / cpDiv;
            var ntRoleN = (cfg.hsi_pool > 0) ? ctx.idxRoleReidx : ctx.idxRoleFull;
            idxModelUs = ctx.L_idx_dec * evalIdxCallMaxRankUs(idxKeysLocN, cfg.hsi_pool > 0, Math.ceil(idxKeysLocN / idxKeysPerBlockPar), ntRoleN);
            if (cpDiv > 1 && idxCallsModel > 0) {
              var spanTopkN = (cfg.hsi_pool > 0) ? Math.min(nGlobCompN, cfg.hsi_pool) : nGlobCompN;
              var packedOkN = !cfg.sparse_enabled || (Math.ceil(Math.max(1, spanTopkN) / cfg.B_k) <= 65536);
              var effKN = (cfg.hsi_pool > 0) ? Math.min(cfg.k, Math.ceil(cfg.hsi_pool / Math.max(1, cfg.B_k))) : cfg.k;
              var sTopkN2 = cfg.B * cfg.N_q * ctx.gSel * effKN * ((cfg.packed_32bit_topk && packedOkN) ? 4.0 : 8.0);
              var vTopkN2 = 2.0 * ((cpDiv - 1.0) / cpDiv) * sTopkN2;
              cpTopkModelUs = idxCallsModel * (cpLink.alpha_topk_us + vTopkN2 / (cpLink.bw_eff_gbs * 1e3));
            }
          }
        }
        var tpCommModelUs = ctx.L_global_dec * decTpCommUs;
        var cpLseModelUs = (cpDiv > 1) ? (ctx.L_global_dec * decCpLseUs) : 0.0;
        return mainModelUs + idxModelUs + tpCommModelUs + cpLseModelUs + cpTopkModelUs;
      };

      // Structural kink & discontinuity breakpoints (exact packed-TopK overflow (65536*B_k+1)*C!)
      var decBps = [];
      var decPeriod = 1;
      if (cfg.kv_seq_compress > 1) decPeriod = lcmInt(decPeriod, cfg.kv_seq_compress);
      if (ctx.idxActive && !ctx.topoInfo && cfg.C_idx > 1) decPeriod = lcmInt(decPeriod, cfg.C_idx);
      if (cfg.swa_enabled) {
        decBps.push(cfg.swa_window, cp * cfg.swa_window);
      }
      if (cfg.local_swa_window > 0) {
        decBps.push(cfg.local_swa_window, cp * cfg.local_swa_window);
      }
      if (cfg.sparse_enabled) {
        var tSpanBp = cfg.k * cfg.B_k * cfg.kv_seq_compress;
        decBps.push(tSpanBp, cp * tSpanBp);
        if (cfg.packed_32bit_topk) {
          decBps.push(65536 * cfg.B_k * cfg.kv_seq_compress, (65536 * cfg.B_k + 1) * cfg.kv_seq_compress);
        }
      }
      if (cfg.hsi_pool > 0) {
        decBps.push(cfg.hsi_pool, cp * cfg.hsi_pool, cfg.hsi_pool * cfg.kv_seq_compress, cp * cfg.hsi_pool * cfg.kv_seq_compress);
      }
      if (ctx.topoInfo) {
        var hsiBlkBp = Math.max(1, ctx.topoInfo.hsi_block_size);
        for (var bgi = 0; bgi < ctx.topoInfo.decode_groups.length; bgi++) {
          var bg = ctx.topoInfo.decode_groups[bgi];
          if (bg.kv_compress > 1) decPeriod = lcmInt(decPeriod, bg.kv_compress);
          var gSwaBp = (bg.local_swa !== null && bg.local_swa !== undefined) ? bg.local_swa : cfg.local_swa_window;
          if (gSwaBp > 0) decBps.push(gSwaBp, cp * gSwaBp);
          if (bg.global_attn && cfg.sparse_enabled) {
            var gTopkBp = ctx.topoInfo.index_topk * bg.kv_compress;
            decBps.push(gTopkBp, cp * gTopkBp);
          }
          if (bg.idx_full > 0 && cfg.packed_32bit_topk) {
            decBps.push(65536 * hsiBlkBp * bg.kv_compress, (65536 * hsiBlkBp + 1) * bg.kv_compress, 65536, 65537);
          }
          if (bg.idx_reindex > 0 && cfg.hsi_pool > 0) {
            decBps.push(cfg.hsi_pool * bg.kv_compress, cp * cfg.hsi_pool * bg.kv_compress);
          }
        }
      }

      var decPred = function (nTest) {
        var tBaseUs = evalDecodeTotalUsAtN(nTest, 1);
        var tParUs = evalDecodeTotalUsAtN(nTest, cp);
        return (tParUs > 1e-12) ? ((tBaseUs / tParUs) >= (1.0 - 1e-12)) : true;
      };
      var decIntervals = solveExactIntervals(decPred, decBps, 64, 1e10, decPeriod <= 256 ? decPeriod : 1);
      nBreakevenIntervals = decIntervals;
      if (decIntervals.length === 0) {
        nBreakeven = Infinity;
        nBreakevenSustained = Infinity;
        nBreakevenInterval = null;
      } else {
        nBreakeven = decIntervals[0][0];
        var lastDecIv = decIntervals[decIntervals.length - 1];
        nBreakevenSustained = (!isFinite(lastDecIv[1])) ? lastDecIv[0] : Infinity;
        nBreakevenInterval = (decIntervals.length === 1 && isFinite(decIntervals[0][1])) ? decIntervals[0] : null;
      }
    }

    // 4. Prefill Collectives: Constructive TP + Ulysses Post-A2A Local Heads / Ring / Multi-Hop SWA / MagiSparse
    var tpQRatio = hQLoc / cfg.H_q;
    var tpIRatio = (cfg.H_I > 0) ? (hILoc / cfg.H_I) : 1.0;
    var kvPreReadScaleTp = tpPreAlloc.kv_peak_ratio;
    var pEffPreTf = Math.max(1e-6, ctx.preSfuCap * ctx.fwdRes.peak_tflops);

    // For Ulysses CP (cp > 1), after All-to-All each rank processes FULL sequence N on its constructive
    // post-A2A head slice (q_uly_max, j_uly_max) — replicated KV heads are NOT divided by CP!
    // Per-layer-group Roofline sum matches computeAll strictly so 1x1 === 1.0 on heterogeneous layers!
    var isUlyssesMulti = (cpScheme === 'ulysses' && cp > 1);
    var preMainLayerLocMs = 0.0;
    if (Array.isArray(ctx.preMainGroups) && ctx.preMainGroups.length > 0) {
      var preMainSumLocMs = 0.0;
      var preMainSumLayers = 0.0;
      for (var pmi = 0; pmi < ctx.preMainGroups.length; pmi++) {
        var pmg = ctx.preMainGroups[pmi];
        if (!(pmg.layers > 0)) continue;
        var gCompMs, gBytesLoc;
        if (isUlyssesMulti && ulyMainAlloc) {
          var ulyQRatioG = ulyMainAlloc.q_max / cfg.H_q;
          var ulyKvScaleG = ulyMainAlloc.kv_peak_ratio;
          gBytesLoc = pmg.qo_family_bytes * ulyQRatioG + pmg.kv_family_bytes * ulyKvScaleG;
          gCompMs = ((cfg.B * pmg.flops_layer * ulyQRatioG) / (pEffPreTf * 1e12)) * 1e3;
        } else {
          gBytesLoc = (pmg.qo_family_bytes * tpQRatio + pmg.kv_family_bytes * kvPreReadScaleTp) / cp;
          gCompMs = ((cfg.B * pmg.flops_layer * tpQRatio / cp) / (pEffPreTf * 1e12)) * 1e3;
        }
        var gBwMs = ((cfg.B * gBytesLoc) / (hw.bw_gbs * 1e9)) * 1e3;
        preMainSumLocMs += pmg.layers * Math.max(gCompMs, gBwMs);
        preMainSumLayers += pmg.layers;
      }
      preMainLayerLocMs = preMainSumLocMs / Math.max(1, preMainSumLayers);
    } else {
      var preMainQoFamilyBytes = ctx.preQoBytesLayer + ctx.preExtraQKvOuterBytesLayer + ctx.prePartialObufBytesLayer;
      var preMainKvFamilyBytes = ctx.preBytesKvGlobalLayer + ctx.preBytesKvLocalSwaLayer;
      var preMainBytesLoc, preMainCompLocMs;
      if (isUlyssesMulti && ulyMainAlloc) {
        var ulyQRatio = ulyMainAlloc.q_max / cfg.H_q;
        var ulyKvReadScale = ulyMainAlloc.kv_peak_ratio;
        preMainBytesLoc = preMainQoFamilyBytes * ulyQRatio + preMainKvFamilyBytes * ulyKvReadScale;
        preMainCompLocMs = ((cfg.B * ctx.preFlopsMainLayer * ulyQRatio) / (pEffPreTf * 1e12)) * 1e3;
      } else {
        preMainBytesLoc = (preMainQoFamilyBytes * tpQRatio + preMainKvFamilyBytes * kvPreReadScaleTp) / cp;
        preMainCompLocMs = ((cfg.B * ctx.preFlopsMainLayer * tpQRatio / cp) / (pEffPreTf * 1e12)) * 1e3;
      }
      var preMainBwLocMs = ((cfg.B * preMainBytesLoc) / (hw.bw_gbs * 1e9)) * 1e3;
      preMainLayerLocMs = Math.max(preMainCompLocMs, preMainBwLocMs);
    }

    var preIdxLayerLocMs = 0.0;
    if (ctx.L_idx_pre > 0) {
      var preIdxBytesLoc, preIdxCompLocMs;
      if (isUlyssesMulti && ulyIdxAlloc) {
        var ulyIRatio = (cfg.H_I > 0) ? (ulyIdxAlloc.q_max / cfg.H_I) : 1.0;
        var ulyIdxReadScale = ulyIdxAlloc.kv_peak_ratio;
        preIdxBytesLoc = ctx.preIdxQBytesLayer * ulyIRatio + ctx.preIdxKBytesLayer * ulyIdxReadScale;
        preIdxCompLocMs = ((cfg.B * ctx.preFlopsIdxLayer * ulyIRatio) / (Math.max(1e-6, ctx.preIdxEffPeakTflops) * 1e12)) * 1e3;
      } else {
        preIdxBytesLoc = (ctx.preIdxQBytesLayer * tpIRatio + ctx.preIdxKBytesLayer * idxReadScaleTp) / cp;
        preIdxCompLocMs = ((cfg.B * ctx.preFlopsIdxLayer * tpIRatio / cp) / (Math.max(1e-6, ctx.preIdxEffPeakTflops) * 1e12)) * 1e3;
      }
      var preIdxBwLocMs = ((cfg.B * preIdxBytesLoc) / (hw.bw_gbs * 1e9)) * 1e3;
      preIdxLayerLocMs = Math.max(preIdxCompLocMs, preIdxBwLocMs);
    }
    var idxPreWeight = ctx.L_idx_pre / Math.max(1, ctx.L_pre);
    var preLocalLayerMs = preMainLayerLocMs + idxPreWeight * preIdxLayerLocMs;

    var preTpLatMs = 0.0;
    var preTpBwMs = 0.0;
    if (tp > 1) {
      var vTpPre = 2.0 * ((tp - 1.0) / tp) * cfg.B * (cfg.N / cp) * dModelComm * bComm;
      preTpLatMs = tpLink.alpha_ar_us / 1e3;
      preTpBwMs = vTpPre / (tpLink.bw_eff_gbs * 1e6);
    }
    var preTpLayerMs = preTpLatMs + preTpBwMs;

    // Ulysses / USP head feasibility (q_min >= cp for Ulysses; q_min >= cp_u for USP)
    var uspInfDims = (cpScheme === 'usp' && cp > 1)
      ? resolveUspDims(cp, hQLocMin, cfg.train_usp_ulysses)
      : { cp_u: 1, cp_r: cp, auto_resolved: true };
    var ulyssesPrefillFeasible = (cpScheme === 'ulysses')
      ? ((cp <= 1) || (hQLocMin >= cp))
      : ((cpScheme === 'usp') ? ((cp <= 1) || (hQLocMin >= uspInfDims.cp_u)) : true);
    // Under sequence-sharded CP, Decode always falls back to Split-KV LSE merge regardless of N_q
    var ulyssesDecodeFallback = ((cpScheme === 'ulysses' || cpScheme === 'usp') && cp > 1);
    var ulyssesIdxHeadShort = ((cpScheme === 'ulysses' && cp > 1 && ctx.idxActive && tpIdxAlloc.q_min < cp) ||
      (cpScheme === 'usp' && uspInfDims.cp_u > 1 && ctx.idxActive && tpIdxAlloc.q_min < uspInfDims.cp_u));

    var kvStoreScaleTp = kvPeakRatioMain;
    var idxStoreScaleTp = kvPeakRatioIdx;

    var preCpRawLatMs = 0.0;
    var preCpRawBwMs = 0.0;
    var preCpExposedLayerMs = 0.0;
    var preRingRHide = null;
    var preRingRHideStep = null;
    var preRingRHideStepMain = null;
    var preRingRHideStepIdx = null;
    var nHideMain = null;
    var nHideIdx = null;
    var nHide = null;
    var nHideFirst = null;
    var nHideSustained = null;
    var nHideIntervals = null;
    var swaRingHops = 0;

    if (cp > 1) {
      if (cpScheme === 'usp') {
        var cpUInf = uspInfDims.cp_u;
        var cpRInf = uspInfDims.cp_r;
        var uspUlyAllocInf = (cpUInf > 1) ? allocateUlyssesHeadPlacement(cfg.H_q, cfg.H_kv, tp, cpUInf) : null;
        var kvDupUspInf = uspUlyAllocInf ? uspUlyAllocInf.kv_dup_ulysses : 1.0;
        var uspIntraLinkInf = resolveInterconnectProfile(hw, su, cpUInf);
        var uspCrossesDomInf = (world > hw.scale_up_domain_size);
        var uspInterLinkInf = (cpRInf > 1)
          ? (uspCrossesDomInf ? resolveScaleOutProfile(hw, cfg, cpRInf) : resolveInterconnectProfile(hw, su, cpRInf))
          : cpLink;
        var nPerRankUsp = cfg.N / cp;
        var uspIntraLatMs = 0.0;
        var uspIntraBwMs = 0.0;
        if (cpUInf > 1) {
          var fracU = (cpUInf - 1.0) / cpUInf;
          var vQU = fracU * cfg.B * nPerRankUsp * hQLoc * ctx.d_k_pre * ctx.bQDec;
          var vOU = fracU * cfg.B * nPerRankUsp * hQLoc * ctx.d_v_pre * bComm;
          var vKvU = kvDupUspInf * fracU * cfg.B * nPerRankUsp * ctx.bytesPerTokLayerMain * kvStoreScaleTp;
          uspIntraLatMs = 2.0 * (uspIntraLinkInf.alpha_a2a_us / 1e3);
          uspIntraBwMs = (vQU + vOU + vKvU) / (uspIntraLinkInf.bw_eff_a2a_gbs * 1e6);
          if (ctx.L_idx_pre > 0) {
            var uIdxAllocInf = (cfg.H_I > 0) ? allocateUlyssesHeadPlacement(cfg.H_I, cfg.H_Ik, tp, cpUInf) : null;
            var kvDupIdxU = uIdxAllocInf ? uIdxAllocInf.kv_dup_ulysses : cpUInf;
            var vIdxQU = fracU * cfg.B * nPerRankUsp * hILoc * cfg.d_I * 2.0;
            var vIdxKU = kvDupIdxU * fracU * cfg.B * nPerRankUsp * ctx.bytesPerTokLayerIdx * idxStoreScaleTp;
            uspIntraLatMs += idxPreWeight * (uspIntraLinkInf.alpha_a2a_us / 1e3);
            uspIntraBwMs += idxPreWeight * ((vIdxQU + vIdxKU) / (uspIntraLinkInf.bw_eff_a2a_gbs * 1e6));
          }
        }
        var uspInterLatMs = 0.0;
        var uspInterBwMs = 0.0;
        var uspInterExpMs = 0.0;
        if (cpRInf > 1) {
          var kvScaleUspR = kvDupUspInf / Math.max(1, cpUInf);
          var preBytesTokMainU = ctx.topoInfo ? ctx.topoInfo.prefill_main_bytes_per_tok : ctx.bytesPerTokLayerMain;
          var vKvRingU = cfg.B * cfg.N * preBytesTokMainU * kvStoreScaleTp * kvScaleUspR;
          uspInterLatMs = (cpRInf - 1.0) * (uspInterLinkInf.alpha_p2p_us / 1e3);
          uspInterBwMs = (((cpRInf - 1.0) / cpRInf) * vKvRingU) / (uspInterLinkInf.bw_eff_gbs * 1e6);
          var stepCompU = preMainLayerLocMs / cpRInf;
          var stepCommU = (uspInterLinkInf.alpha_p2p_us / 1e3) + (vKvRingU / cpRInf) / (uspInterLinkInf.bw_eff_gbs * 1e6);
          uspInterExpMs = (cpRInf - 1.0) * Math.max(0.0, stepCommU - stepCompU);
          preRingRHide = (uspInterLatMs + uspInterBwMs > 1e-12) ? (preMainLayerLocMs / (uspInterLatMs + uspInterBwMs)) : 999.0;
          preRingRHideStep = (stepCommU > 1e-12) ? (stepCompU / stepCommU) : 999.0;
          preRingRHideStepMain = preRingRHideStep;
        } else {
          preRingRHide = 0.0;
          preRingRHideStep = 0.0;
          preRingRHideStepMain = 0.0;
        }
        preCpRawLatMs = uspIntraLatMs + uspInterLatMs;
        preCpRawBwMs = uspIntraBwMs + uspInterBwMs;
        preCpExposedLayerMs = (uspIntraLatMs + uspIntraBwMs) + uspInterExpMs;
        nHideMain = (cpUInf > 1) ? Infinity : 0.0;
        nHideIdx = (ctx.L_idx_pre > 0 && cpUInf > 1) ? Infinity : 0.0;
        nHide = (cpUInf > 1) ? Infinity : 0.0;
        nHideFirst = nHide;
        nHideSustained = nHide;
        nHideIntervals = [];
      } else if (cpScheme === 'ulysses') {
        var fracCp = (cp - 1.0) / cp;
        var nPerRank = cfg.N / cp;
        var vQ = fracCp * cfg.B * nPerRank * hQLoc * ctx.d_k_pre * ctx.bQDec;
        var vO = fracCp * cfg.B * nPerRank * hQLoc * ctx.d_v_pre * bComm;
        var vKvUly = kvDupUlysses * fracCp * cfg.B * nPerRank * ctx.bytesPerTokLayerMain * kvStoreScaleTp;
        var ulyMainLatMs = 2.0 * (cpLink.alpha_a2a_us / 1e3);
        var ulyMainBwMs = (vQ + vO + vKvUly) / (cpLink.bw_eff_a2a_gbs * 1e6);

        var ulyIdxLatMs = 0.0;
        var ulyIdxBwMs = 0.0;
        if (ctx.L_idx_pre > 0) {
          var kvDupIdxUly = ulyIdxAlloc ? ulyIdxAlloc.kv_dup_ulysses : ((cp * Math.max(1, Math.ceil(Math.max(1, hIkLoc) / cp))) / Math.max(1, hIkLoc));
          var vIdxQ = fracCp * cfg.B * nPerRank * hILoc * cfg.d_I * 2.0;
          var vIdxK = kvDupIdxUly * fracCp * cfg.B * nPerRank * ctx.bytesPerTokLayerIdx * idxStoreScaleTp;
          ulyIdxLatMs = cpLink.alpha_a2a_us / 1e3;
          ulyIdxBwMs = (vIdxQ + vIdxK) / (cpLink.bw_eff_a2a_gbs * 1e6);
        }
        preCpRawLatMs = ulyMainLatMs + idxPreWeight * ulyIdxLatMs;
        preCpRawBwMs = ulyMainBwMs + idxPreWeight * ulyIdxBwMs;
        preCpExposedLayerMs = preCpRawLatMs + preCpRawBwMs; // Blocking All-to-All: 0% overlap
        preRingRHide = 0.0;
        preRingRHideStep = 0.0;
        preRingRHideStepMain = 0.0;
        nHideMain = Infinity;
        nHideIdx = (ctx.L_idx_pre > 0) ? Infinity : 0.0;
        nHide = Infinity;
        nHideFirst = Infinity;
        nHideSustained = Infinity;
        nHideIntervals = [];
      } else {
        // Single-source exact discrete Prefill Ring evaluator at arbitrary integer N
        var fPruneMain = (cpScheme === 'magisparse' && cfg.sparse_enabled && cfg.causal) ? 0.313 : 1.0;
        var fPruneIdx = 1.0;
        var preBytesTokMainConst = ctx.topoInfo ? ctx.topoInfo.prefill_main_bytes_per_tok : ctx.bytesPerTokLayerMain;
        var preBytesTokIdxConst = ctx.topoInfo ? ctx.topoInfo.prefill_idx_bytes_per_tok : ctx.bytesPerTokLayerIdx;
        var brAmort = Math.max(1, cfg.Br);

        var evalPrefillRingAtN = function (nVal) {
          var eDenseN = denseEdges(nVal, cfg.causal);
          var nGlobCompN = (cfg.kv_seq_compress > 1) ? Math.floor(nVal / cfg.kv_seq_compress) : nVal;
          var nonTopoCandN = (ctx.idxActive && cfg.hsi_pool > 0) ? Math.min(nGlobCompN, cfg.hsi_pool) : nGlobCompN;
          var preQoBytesN = nVal * cfg.H_q * (ctx.d_k_pre * ctx.bQDec + ctx.d_v_pre * ctx.bODec);

          var ringMainLatMsN = 0.0, ringMainBwMsN = 0.0, ringMainExposedMsN = 0.0;
          var rHideMainN = 999.0, rStepMainN = 999.0, swaHopsN = 0;
          var eIdxPreLayerN = 0.0;

          if (cfg.swa_enabled) {
            var chunkN = nVal / cp;
            var haloToks = Math.min(Math.max(0, nVal - chunkN), Math.max(0, cfg.swa_window - 1));
            swaHopsN = (haloToks > 0) ? Math.min(cp - 1, Math.ceil(haloToks / Math.max(1e-9, chunkN))) : 0;
            var vHaloSwa = cfg.B * haloToks * ctx.bytesPerRecordMainStorage * kvStoreScaleTp;
            var swaLatMs = swaHopsN * (cpLink.alpha_p2p_us / 1e3);
            var swaBwMs = vHaloSwa / (cpLink.bw_eff_gbs * 1e6);
            var swaCommMs = swaLatMs + swaBwMs;
            var eSwaN = swaPairs(nVal, cfg.swa_window, cfg.causal);
            var preFlopsSwaN = 2.0 * cfg.H_q * (ctx.d_k_pre + ctx.d_v_pre) * eSwaN;
            var preKvSwaN = (eSwaN / brAmort) * ctx.bytesPerRecordMainPre;
            var preSwaLocMsN = Math.max(
              ((cfg.B * preFlopsSwaN * tpQRatio / cp) / (pEffPreTf * 1e12)) * 1e3,
              ((cfg.B * (preQoBytesN * tpQRatio + preKvSwaN * kvPreReadScaleTp) / cp) / (hw.bw_gbs * 1e9)) * 1e3
            );
            var stepCompSwa = preSwaLocMsN / Math.max(1, swaHopsN + 1);
            var stepCommSwa = (swaHopsN > 0) ? (swaCommMs / swaHopsN) : 0.0;
            var swaExposedMs = (swaHopsN > 0) ? (swaHopsN * Math.max(0.0, stepCommSwa - stepCompSwa)) : 0.0;

            var fullLatMs = 0.0, fullBwMs = 0.0, fullExposedMs = 0.0, fullCommMs = 0.0;
            var stepCompFull = 0.0, stepCommFull = 0.0;
            var eFullN = 0.0;
            if (ctx.L_full > 0) {
              if (!cfg.sparse_enabled) {
                eFullN = (cfg.kv_seq_compress > 1) ? compressedGlobalEdges(nVal, cfg.kv_seq_compress, Infinity, cfg.causal) : eDenseN;
              } else {
                var fullCapN = (ctx.idxActive && cfg.hsi_pool > 0) ? Math.min(cfg.k * cfg.B_k, cfg.hsi_pool) : (cfg.k * cfg.B_k);
                eFullN = (cfg.kv_seq_compress > 1)
                  ? compressedGlobalEdges(nVal, cfg.kv_seq_compress, fullCapN, cfg.causal)
                  : tokenCapEdges(nVal, fullCapN, cfg.causal);
              }
              var sPairFull = 0.0;
              var extraQFullCand = 0.0, partialObufFullCand = 0.0;
              if (cfg.sparse_enabled) {
                sPairFull = (cfg.kv_seq_compress > 1)
                  ? compressedBlockSparsePairings(nVal, cfg.kv_seq_compress, cfg.B_k, cfg.k, cfg.causal)
                  : ((cfg.B_k === 1) ? eFullN : blockSparseQueryBlockPairings(nVal, cfg.B_k, cfg.k, cfg.causal));
                extraQFullCand = Math.max(0.0, sPairFull - nVal) * cfg.H_q * ctx.d_k_pre * ctx.bQDec;
                partialObufFullCand = 2.0 * sPairFull * cfg.H_q * (ctx.d_v_pre * ctx.b2Obuf + 4.0);
              }
              var bQFullN = preQoBytesN + eFullN * ctx.bytesPerRecordMainPre;
              var bKvFullN = preQoBytesN + (eFullN / brAmort) * ctx.bytesPerRecordMainPre + extraQFullCand + partialObufFullCand;
              var effFullTravN = (!cfg.sparse_enabled)
                ? 'Q-Outer'
                : ((cfg.traversal === 'auto') ? ((bQFullN <= bKvFullN) ? 'Q-Outer' : 'KV-Outer') : cfg.traversal);
              var kvAmortFullN = (cfg.sparse_enabled && effFullTravN === 'Q-Outer') ? 1.0 : brAmort;
              var extraQFullN = (cfg.sparse_enabled && effFullTravN === 'KV-Outer') ? extraQFullCand : 0.0;
              var partialObufFullN = (cfg.sparse_enabled && effFullTravN === 'KV-Outer') ? partialObufFullCand : 0.0;
              var preFlopsFullN = 2.0 * cfg.H_q * (ctx.d_k_pre + ctx.d_v_pre) * eFullN;
              var preKvFullN = (eFullN / kvAmortFullN) * ctx.bytesPerRecordMainPre;
              var preFullLocMsN = Math.max(
                ((cfg.B * preFlopsFullN * tpQRatio / cp) / (pEffPreTf * 1e12)) * 1e3,
                ((cfg.B * ((preQoBytesN + extraQFullN + partialObufFullN) * tpQRatio + preKvFullN * kvPreReadScaleTp) / cp) / (hw.bw_gbs * 1e9)) * 1e3
              );
              var vKvFullLayer = cfg.B * nVal * ctx.bytesPerTokLayerMain * kvStoreScaleTp * fPruneMain;
              fullLatMs = (cp - 1.0) * (cpLink.alpha_p2p_us / 1e3);
              fullBwMs = (((cp - 1.0) / cp) * vKvFullLayer) / (cpLink.bw_eff_gbs * 1e6);
              fullCommMs = fullLatMs + fullBwMs;
              stepCompFull = preFullLocMsN / cp;
              stepCommFull = (cpLink.alpha_p2p_us / 1e3) + (vKvFullLayer / cp) / (cpLink.bw_eff_gbs * 1e6);
              fullExposedMs = (cp - 1.0) * Math.max(0.0, stepCommFull - stepCompFull);
            }

            var wSwaL = ctx.L_swa / cfg.L;
            var wFullL = ctx.L_full / cfg.L;
            ringMainLatMsN = wSwaL * swaLatMs + wFullL * fullLatMs;
            ringMainBwMsN = wSwaL * swaBwMs + wFullL * fullBwMs;
            ringMainExposedMsN = wSwaL * swaExposedMs + wFullL * fullExposedMs;
            var avgCommMs = wSwaL * swaCommMs + wFullL * fullCommMs;
            var preMainAvgLocN = (nVal === cfg.N) ? preMainLayerLocMs : (wSwaL * preSwaLocMsN + wFullL * (ctx.L_full > 0 ? (stepCompFull * cp) : 0.0));
            rHideMainN = (avgCommMs > 1e-12) ? (preMainAvgLocN / avgCommMs) : 999.0;
            // Exact R_step = min_j (c_j / d_j) across ALL active branches with w_j * h_j > 0 && d_j > 0!
            rStepMainN = Infinity;
            if (ctx.L_swa > 0 && swaHopsN > 0 && stepCommSwa > 1e-12) {
              rStepMainN = Math.min(rStepMainN, stepCompSwa / stepCommSwa);
            }
            if (ctx.L_full > 0 && stepCommFull > 1e-12) {
              rStepMainN = Math.min(rStepMainN, stepCompFull / stepCommFull);
            }
            if (!isFinite(rStepMainN)) rStepMainN = 999.0;
          } else {
            var eGlobLayerN = 0.0, eLocSwaLayerN = 0.0;
            var sPairCandN = 0.0;
            var hasSparseGlobPreN = false;
            var chunkNonSwaN = nVal / cp;
            var locHaloToksN = 0.0;
            var locHaloHopsN = 0;
            var vLocHaloLayerN = 0.0;
            if (ctx.topoInfo) {
              var topoTopkP = cfg.sparse_enabled ? ctx.topoInfo.index_topk : nVal;
              var ePreGlobSum = 0.0, ePreLocSum = 0.0, eIdxSumN = 0.0, sPairPreSum = 0.0;
              var vLocHaloPreSum = 0.0;
              var pGroups = ctx.topoInfo.prefill_groups;
              for (var pgi = 0; pgi < pGroups.length; pgi++) {
                var pg = pGroups[pgi];
                var gLocSwaP = (pg.local_swa !== null && pg.local_swa !== undefined) ? pg.local_swa : cfg.local_swa_window;
                var eLocP = (gLocSwaP > 0) ? swaPairs(nVal, gLocSwaP, cfg.causal) : 0.0;
                if (gLocSwaP > 0 && pg.layers > 0) {
                  var gHaloToks = Math.min(Math.max(0, nVal - chunkNonSwaN), Math.max(0, gLocSwaP - 1));
                  var gHops = (gHaloToks > 0) ? Math.min(cp - 1, Math.ceil(gHaloToks / Math.max(1e-9, chunkNonSwaN))) : 0;
                  if (gHops > locHaloHopsN) locHaloHopsN = gHops;
                  vLocHaloPreSum += pg.layers * (cfg.B * gHaloToks * ctx.bytesPerRecordSwaLocalStorage * kvStoreScaleTp);
                }
                var eGlobGrpN = 0.0;
                if (pg.global_attn && pg.layers > 0) {
                  var nFullP = (pg.kv_compress > 1) ? Math.floor(nVal / pg.kv_compress) : nVal;
                  var spP = topoGroupRoleSplit(pg, nFullP, cfg, topoTopkP);
                  if (cfg.sparse_enabled) hasSparseGlobPreN = true;
                  var eF = (pg.kv_compress > 1)
                    ? compressedGlobalEdges(nVal, pg.kv_compress, cfg.sparse_enabled ? spP.t_full : Infinity, cfg.causal)
                    : (cfg.sparse_enabled ? tokenCapEdges(nVal, spP.t_full, cfg.causal) : eDenseN);
                  var eR = (spP.reidx_layers > 0)
                    ? ((pg.kv_compress > 1)
                      ? compressedGlobalEdges(nVal, pg.kv_compress, spP.t_reidx, cfg.causal)
                      : tokenCapEdges(nVal, spP.t_reidx, cfg.causal))
                    : 0.0;
                  eGlobGrpN = spP.full_layers * eF + spP.reidx_layers * eR;
                  if (cfg.sparse_enabled) {
                    var kF = Math.max(1, Math.ceil(spP.t_full / Math.max(1, cfg.B_k)));
                    var kR = Math.max(1, Math.ceil(spP.t_reidx / Math.max(1, cfg.B_k)));
                    var sF = compressedBlockSparsePairings(nVal, pg.kv_compress, cfg.B_k, kF, cfg.causal);
                    var sR = (spP.reidx_layers > 0) ? compressedBlockSparsePairings(nVal, pg.kv_compress, cfg.B_k, kR, cfg.causal) : 0.0;
                    sPairPreSum += spP.full_layers * sF + spP.reidx_layers * sR;
                  }
                }
                ePreGlobSum += eGlobGrpN;
                ePreLocSum += pg.layers * eLocP;
                if (ctx.idxActive && pg.idx_full > 0) {
                  eIdxSumN += pg.idx_full * ((pg.kv_compress > 1) ? compressedGlobalEdges(nVal, pg.kv_compress, Infinity, cfg.causal) : eDenseN);
                }
                if (ctx.idxActive && pg.idx_reindex > 0) {
                  var rCapP = (cfg.hsi_pool > 0) ? cfg.hsi_pool : Infinity;
                  eIdxSumN += pg.idx_reindex * ((pg.kv_compress > 1)
                    ? compressedGlobalEdges(nVal, pg.kv_compress, rCapP, cfg.causal)
                    : ((cfg.hsi_pool > 0) ? tokenCapEdges(nVal, cfg.hsi_pool, cfg.causal) : eDenseN));
                }
              }
              eGlobLayerN = ePreGlobSum / Math.max(1, ctx.L_pre);
              eLocSwaLayerN = ePreLocSum / Math.max(1, ctx.L_pre);
              sPairCandN = sPairPreSum / Math.max(1, ctx.L_pre);
              vLocHaloLayerN = vLocHaloPreSum / Math.max(1, ctx.L_pre);
              if (ctx.L_idx_pre > 0) eIdxPreLayerN = eIdxSumN / Math.max(1, ctx.L_idx_pre);
            } else {
              // Unified global + additive residual local SWA stream (dense or sparse!)
              if (!cfg.sparse_enabled) {
                eGlobLayerN = (cfg.kv_seq_compress > 1)
                  ? compressedGlobalEdges(nVal, cfg.kv_seq_compress, Infinity, cfg.causal)
                  : eDenseN;
              } else {
                hasSparseGlobPreN = true;
                var spCapN = (ctx.idxActive && cfg.hsi_pool > 0) ? Math.min(cfg.k * cfg.B_k, cfg.hsi_pool) : (cfg.k * cfg.B_k);
                if (cfg.kv_seq_compress > 1) {
                  eGlobLayerN = compressedGlobalEdges(nVal, cfg.kv_seq_compress, spCapN, cfg.causal);
                } else if (ctx.isForcedLocalBlock && !(ctx.idxActive && cfg.hsi_pool > 0 && cfg.k * cfg.B_k > cfg.hsi_pool)) {
                  eGlobLayerN = cfg.causal
                    ? blockSparseEdgesCausal(nVal, cfg.B_k, cfg.k)
                    : blockSparseEdgesNonCausal(nVal, cfg.B_k, cfg.k);
                } else {
                  eGlobLayerN = tokenCapEdges(nVal, spCapN, cfg.causal);
                }
                var effKPairN = (ctx.idxActive && cfg.hsi_pool > 0) ? Math.min(cfg.k, Math.ceil(cfg.hsi_pool / Math.max(1, cfg.B_k))) : cfg.k;
                sPairCandN = ctx.isForcedLocalBlock
                  ? blockSparseQueryBlockPairings(nVal, cfg.B_k, effKPairN, cfg.causal)
                  : ((cfg.kv_seq_compress > 1)
                    ? compressedBlockSparsePairings(nVal, cfg.kv_seq_compress, cfg.B_k, effKPairN, cfg.causal)
                    : ((cfg.B_k === 1) ? eGlobLayerN : blockSparseQueryBlockPairings(nVal, cfg.B_k, effKPairN, cfg.causal)));
              }
              eLocSwaLayerN = (cfg.local_swa_window > 0) ? swaPairs(nVal, cfg.local_swa_window, cfg.causal) : 0.0;
              if (cfg.local_swa_window > 0) {
                locHaloToksN = Math.min(Math.max(0, nVal - chunkNonSwaN), Math.max(0, cfg.local_swa_window - 1));
                locHaloHopsN = (locHaloToksN > 0) ? Math.min(cp - 1, Math.ceil(locHaloToksN / Math.max(1e-9, chunkNonSwaN))) : 0;
                vLocHaloLayerN = cfg.B * locHaloToksN * ctx.bytesPerRecordSwaLocalStorage * kvStoreScaleTp;
              }
            }

            var extraQCandN = hasSparseGlobPreN ? (Math.max(0.0, sPairCandN - nVal) * cfg.H_q * ctx.d_k_pre * ctx.bQDec) : 0.0;
            var partialObufCandN = hasSparseGlobPreN ? (2.0 * sPairCandN * cfg.H_q * (ctx.d_v_pre * ctx.b2Obuf + 4.0)) : 0.0;
            var preKvLocN = (eLocSwaLayerN / ctx.localSwaPrefillAmort) * ctx.bytesPerRecordSwaLocalPre;
            var bQBranchN = preQoBytesN + eGlobLayerN * ctx.bytesPerRecordMainPre + preKvLocN;
            var bKvBranchN = preQoBytesN + (eGlobLayerN / brAmort) * ctx.bytesPerRecordMainPre + preKvLocN + extraQCandN + partialObufCandN;
            var effFwdTravN = (!hasSparseGlobPreN)
              ? 'Q-Outer'
              : ((cfg.traversal === 'auto') ? ((bQBranchN <= bKvBranchN) ? 'Q-Outer' : 'KV-Outer') : cfg.traversal);
            var kvPosAmortN = (hasSparseGlobPreN && effFwdTravN === 'Q-Outer') ? 1.0 : brAmort;
            var extraQN = (hasSparseGlobPreN && effFwdTravN === 'KV-Outer') ? extraQCandN : 0.0;
            var partialObufN = (hasSparseGlobPreN && effFwdTravN === 'KV-Outer') ? partialObufCandN : 0.0;

            var preFlopsMainN = 2.0 * cfg.H_q * (ctx.d_k_pre + ctx.d_v_pre) * (eGlobLayerN + eLocSwaLayerN);
            var preKvGlobN = (eGlobLayerN / kvPosAmortN) * ctx.bytesPerRecordMainPre;
            var preMainLocMsN = Math.max(
              ((cfg.B * preFlopsMainN * tpQRatio / cp) / (pEffPreTf * 1e12)) * 1e3,
              ((cfg.B * ((preQoBytesN + extraQN + partialObufN) * tpQRatio + (preKvGlobN + preKvLocN) * kvPreReadScaleTp) / cp) / (hw.bw_gbs * 1e9)) * 1e3
            );

            var vKvLayerN = cfg.B * nVal * preBytesTokMainConst * kvStoreScaleTp * fPruneMain;
            swaHopsN = locHaloHopsN;
            ringMainLatMsN = (cp - 1.0) * (cpLink.alpha_p2p_us / 1e3);
            var globRingBwMsN = (((cp - 1.0) / cp) * vKvLayerN) / (cpLink.bw_eff_gbs * 1e6);
            var locHaloBwMsN = vLocHaloLayerN / (cpLink.bw_eff_gbs * 1e6);
            ringMainBwMsN = globRingBwMsN + locHaloBwMsN;
            var ringMainCommMsN = ringMainLatMsN + ringMainBwMsN;
            var stepCompMainN = preMainLocMsN / cp;
            var stepCommGlobN = (cpLink.alpha_p2p_us / 1e3) + (vKvLayerN / cp) / (cpLink.bw_eff_gbs * 1e6);
            if (locHaloHopsN > 0 && vLocHaloLayerN > 0) {
              var stepCommHeavyN = stepCommGlobN + (vLocHaloLayerN / locHaloHopsN) / (cpLink.bw_eff_gbs * 1e6);
              var lightHopsN = Math.max(0, (cp - 1) - locHaloHopsN);
              ringMainExposedMsN =
                locHaloHopsN * Math.max(0.0, stepCommHeavyN - stepCompMainN) +
                lightHopsN * Math.max(0.0, stepCommGlobN - stepCompMainN);
              rStepMainN = (stepCommHeavyN > 1e-12) ? (stepCompMainN / stepCommHeavyN) : 999.0;
            } else {
              ringMainExposedMsN = (cp - 1.0) * Math.max(0.0, stepCommGlobN - stepCompMainN);
              rStepMainN = (stepCommGlobN > 1e-12) ? (stepCompMainN / stepCommGlobN) : 999.0;
            }
            rHideMainN = (ringMainCommMsN > 1e-12) ? (preMainLocMsN / ringMainCommMsN) : 999.0;
          }

          var ringIdxLatMsN = 0.0, ringIdxBwMsN = 0.0, ringIdxExposedMsN = 0.0;
          var rStepIdxN = null;
          if (ctx.L_idx_pre > 0) {
            if (!ctx.topoInfo) {
              if (cfg.causal && ctx.isForcedLocalBlock && cfg.B_k >= cfg.C_idx) {
                eIdxPreLayerN = blockSparseIdxEdgesCausal(nVal, cfg.B_k, cfg.C_idx);
              } else if (cfg.C_idx > 1) {
                eIdxPreLayerN = compressedGlobalEdges(nVal, cfg.C_idx, Infinity, cfg.causal);
              } else {
                eIdxPreLayerN = eDenseN;
              }
            }
            var preFlopsIdxN = 2.0 * cfg.H_I * cfg.d_I * eIdxPreLayerN;
            var preIdxQN = nVal * cfg.H_I * cfg.d_I * 2.0;
            var preIdxKN = (eIdxPreLayerN / brAmort) * ctx.preIdxEffReadBytes;
            var preIdxLocMsN = Math.max(
              ((cfg.B * preFlopsIdxN * tpIRatio / cp) / (Math.max(1e-6, ctx.preIdxEffPeakTflops) * 1e12)) * 1e3,
              ((cfg.B * (preIdxQN * tpIRatio + preIdxKN * idxReadScaleTp) / cp) / (hw.bw_gbs * 1e9)) * 1e3
            );
            var vIdxKvN = cfg.B * nVal * preBytesTokIdxConst * idxStoreScaleTp * fPruneIdx;
            ringIdxLatMsN = (cp - 1.0) * (cpLink.alpha_p2p_us / 1e3);
            ringIdxBwMsN = (((cp - 1.0) / cp) * vIdxKvN) / (cpLink.bw_eff_gbs * 1e6);
            var stepCompIdxN = preIdxLocMsN / cp;
            var stepCommIdxN = (cpLink.alpha_p2p_us / 1e3) + (vIdxKvN / cp) / (cpLink.bw_eff_gbs * 1e6);
            ringIdxExposedMsN = (cp - 1.0) * Math.max(0.0, stepCommIdxN - stepCompIdxN);
            rStepIdxN = (stepCommIdxN > 1e-12) ? (stepCompIdxN / stepCommIdxN) : 999.0;
          }

          var rStepCombN = (rStepIdxN !== null) ? Math.min(rStepMainN, rStepIdxN) : rStepMainN;
          return {
            swa_hops: swaHopsN,
            main_lat_ms: ringMainLatMsN,
            main_bw_ms: ringMainBwMsN,
            main_exposed_ms: ringMainExposedMsN,
            idx_lat_ms: ringIdxLatMsN,
            idx_bw_ms: ringIdxBwMsN,
            idx_exposed_ms: ringIdxExposedMsN,
            total_exposed_ms: ringMainExposedMsN + idxPreWeight * ringIdxExposedMsN,
            r_hide: rHideMainN,
            r_step_main: rStepMainN,
            r_step_idx: rStepIdxN,
            r_step: rStepCombN
          };
        };

        var curRing = evalPrefillRingAtN(cfg.N);
        swaRingHops = curRing.swa_hops;
        preRingRHide = curRing.r_hide;
        preRingRHideStepMain = curRing.r_step_main;
        preRingRHideStepIdx = curRing.r_step_idx;
        preRingRHideStep = curRing.r_step;
        preCpRawLatMs = curRing.main_lat_ms + idxPreWeight * curRing.idx_lat_ms;
        preCpRawBwMs = curRing.main_bw_ms + idxPreWeight * curRing.idx_bw_ms;
        preCpExposedLayerMs = curRing.total_exposed_ms;

        // Structural kink breakpoints for exact Prefill Ring hiding intervals (incl. all SWA & local-SWA hop jumps!)
        var ringBps = [];
        var ringPeriod = 1;
        if (cfg.kv_seq_compress > 1) ringPeriod = lcmInt(ringPeriod, cfg.kv_seq_compress);
        if (ctx.idxActive && !ctx.topoInfo && cfg.C_idx > 1) ringPeriod = lcmInt(ringPeriod, cfg.C_idx);
        if (cfg.swa_enabled) {
          ringBps.push(cfg.swa_window, cp * cfg.swa_window);
          var wMinus1 = Math.max(0, cfg.swa_window - 1);
          for (var hJump = 1; hJump < cp; hJump++) {
            ringBps.push(Math.ceil((cp * wMinus1) / hJump));
          }
        }
        if (cfg.local_swa_window > 0) {
          ringBps.push(cfg.local_swa_window, cp * cfg.local_swa_window);
          var locWMinus1 = Math.max(0, cfg.local_swa_window - 1);
          for (var lhJump = 1; lhJump < cp; lhJump++) {
            ringBps.push(Math.ceil((cp * locWMinus1) / lhJump));
          }
        }
        if (cfg.sparse_enabled) {
          ringBps.push(cfg.k * cfg.B_k, cfg.k * cfg.B_k * cfg.kv_seq_compress);
        }
        if (cfg.hsi_pool > 0) ringBps.push(cfg.hsi_pool);
        if (ctx.topoInfo) {
          for (var pbi = 0; pbi < ctx.topoInfo.prefill_groups.length; pbi++) {
            var pbg = ctx.topoInfo.prefill_groups[pbi];
            if (pbg.kv_compress > 1) ringPeriod = lcmInt(ringPeriod, pbg.kv_compress);
            var pbLocSwa = (pbg.local_swa !== null && pbg.local_swa !== undefined) ? pbg.local_swa : cfg.local_swa_window;
            if (pbLocSwa > 0) {
              ringBps.push(pbLocSwa, cp * pbLocSwa);
              for (var tJump = 1; tJump < cp; tJump++) {
                ringBps.push(Math.ceil((cp * Math.max(0, pbLocSwa - 1)) / tJump));
              }
            }
            if (pbg.global_attn && cfg.sparse_enabled) ringBps.push(ctx.topoInfo.index_topk * pbg.kv_compress);
            if (pbg.idx_reindex > 0 && cfg.hsi_pool > 0) ringBps.push(cfg.hsi_pool * pbg.kv_compress);
          }
        }
        var ringPerUse = (ringPeriod <= 256) ? ringPeriod : 1;

        var hideIntervals = solveExactIntervals(function (nTest) {
          return evalPrefillRingAtN(nTest).total_exposed_ms <= 1e-10;
        }, ringBps, 64, 1e10, ringPerUse);
        nHideIntervals = hideIntervals;
        if (hideIntervals.length === 0) {
          nHideFirst = Infinity;
          nHideSustained = Infinity;
        } else {
          nHideFirst = hideIntervals[0][0];
          var lastHideIv = hideIntervals[hideIntervals.length - 1];
          nHideSustained = (!isFinite(lastHideIv[1])) ? lastHideIv[0] : Infinity;
        }
        nHide = nHideFirst;

        if (ctx.L_idx_pre > 0) {
          var mainHideIvs = solveExactIntervals(function (nTest) {
            return evalPrefillRingAtN(nTest).main_exposed_ms <= 1e-10;
          }, ringBps, 64, 1e10, ringPerUse);
          var idxHideIvs = solveExactIntervals(function (nTest) {
            return evalPrefillRingAtN(nTest).idx_exposed_ms <= 1e-10;
          }, ringBps, 64, 1e10, ringPerUse);
          nHideMain = (mainHideIvs.length > 0) ? mainHideIvs[0][0] : Infinity;
          nHideIdx = (idxHideIvs.length > 0) ? idxHideIvs[0][0] : Infinity;
        } else {
          nHideMain = nHide;
          nHideIdx = 0.0;
        }
      }
    }

    var preCommLayerMs = preTpLayerMs + preCpExposedLayerMs;
    var preCpExpLatMs = 0.0;
    var preCpExpBwMs = 0.0;
    var preCpRawTot = preCpRawLatMs + preCpRawBwMs;
    if (preCpExposedLayerMs > 0 && preCpRawTot > 1e-12) {
      preCpExpLatMs = preCpExposedLayerMs * (preCpRawLatMs / preCpRawTot);
      preCpExpBwMs = preCpExposedLayerMs * (preCpRawBwMs / preCpRawTot);
    }
    var preCommLatMs = preTpLatMs + preCpExpLatMs;
    var preCommBwMs = preTpBwMs + preCpExpBwMs;
    var preTotalLayerMs = preLocalLayerMs + preCommLayerMs;
    var preTotalMs = ctx.L_pre * preTotalLayerMs;
    var preCommOverheadPct = (preTotalLayerMs > 1e-9) ? (preCommLayerMs / preTotalLayerMs) * 100.0 : 0.0;
    var preNetSpeedup = (preTotalMs > 1e-9) ? (ctx.preTTotalEffMs / preTotalMs) : 1.0;

    // 5. Unified Feasibility Verdict, Invalid-Topology Gate, Storage C7 Gate & Interconnect Comm-Overload Gate
    var topoValid = (ctx.topoValid !== undefined) ? Boolean(ctx.topoValid) : true;
    var vramFail = (kvPerGpuGib > vramCapGib);
    var vramWarn = (!vramFail && kvPerGpuGib > ctx.budgetGib);
    var pcieDecFail = Boolean(world > 1 && !su && decEffectiveSpeedup < 0.85);
    var pciePreFail = Boolean(world > 1 && !su && preCommOverheadPct > 65.0);
    var pcieCommOverloadFail = Boolean(pcieDecFail || pciePreFail);
    var commOverloadPhase = (pcieDecFail && pciePreFail)
      ? 'both'
      : (pciePreFail ? 'prefill' : (pcieDecFail ? 'decode' : 'none'));

    var storageC7Reasons = [];
    if (ctx.ssdOffloadActive && pcieStepMbPerGpu > 1e-12) {
      if (ctx.ssdRaf > 1.25) {
        storageC7Reasons.push('SSD 4 KiB 读放大 RAF=' + ctx.ssdRaf.toFixed(2) + 'x (>1.25x, C7 FAIL)');
      }
      if (parLookahead.lookahead_state === 'spill' && (pcieStepMsPerGpu > 1.0 || parLookahead.look_spill_ms > 1.0)) {
        storageC7Reasons.push('NVMe+PCIe 卸载溢出 (' + parLookahead.pending_per_layer_us.toFixed(1) + ' us/L > ' + parLookahead.window_us.toFixed(0) + ' us, C7 FAIL)');
      }
    }
    var storageC7Fail = (storageC7Reasons.length > 0);
    var blockingConstraints = [];
    if (!topoValid) {
      blockingConstraints.push({ id: 'layer_topology', short_name: '层表校验', status: 'fail', summary: 'layer_topology 校验未通过' });
    }
    if (storageC7Fail) {
      blockingConstraints.push({ id: 'c7_storage_io', short_name: '存储 / 互联墙', status: 'fail', summary: storageC7Reasons.join('; ') });
    }
    if (Array.isArray(ctx.nonParallelHardFails)) {
      for (var nfi = 0; nfi < ctx.nonParallelHardFails.length; nfi++) {
        blockingConstraints.push(ctx.nonParallelHardFails[nfi]);
      }
    }

    var feasibleStatus = 'pass';
    var feasibleLabel = '可行';
    var notes = [];

    if (!topoValid) {
      feasibleStatus = 'fail';
      feasibleLabel = '层表配置无效';
      notes.push('layer_topology 存在结构或来源错误, 仅提供诊断预览, 禁止作为可行方案');
    } else if (!ulyssesPrefillFeasible) {
      feasibleStatus = 'fail';
      feasibleLabel = '不可行 (头数不足)';
      notes.push('Ulysses 要求每个 TP 分片 H_q_loc_min=' + hQLocMin + ' >= CP=' + cp);
    } else if (vramFail) {
      feasibleStatus = 'fail';
      feasibleLabel = '显存超限 (>85% 上限)';
      notes.push('单卡 KV ' + kvPerGpuGib.toFixed(1) + ' GiB 超出 85% 显存策略上限 (' + vramCapGib.toFixed(1) + ' GiB)');
    } else if (tp > 1 && kvOverheadPct >= 200 && !su) {
      feasibleStatus = 'fail';
      feasibleLabel = '负加速 + KV 膨胀';
      notes.push('无 Scale-Up 下 TP=' + tp + ' 触发 +' + kvOverheadPct.toFixed(0) + '% KV 复制与 PCIe 通信墙');
    } else if (pcieCommOverloadFail) {
      feasibleStatus = 'fail';
      if (commOverloadPhase === 'both') {
        feasibleLabel = 'PCIe 通信过载 (Decode+Prefill)';
        notes.push('PCIe-Only 下 Decode 有效 ' + decEffectiveSpeedup.toFixed(2) + 'x (<0.85x, 通信 ' + decCommSharePct.toFixed(1) + '%) 且 Prefill 通信占比 ' + preCommOverheadPct.toFixed(1) + '% (>65%, Prefill ' + preNetSpeedup.toFixed(2) + 'x)');
      } else if (commOverloadPhase === 'prefill') {
        feasibleLabel = 'PCIe Prefill 通信过载';
        notes.push('PCIe-Only 下 Prefill 通信占比 ' + preCommOverheadPct.toFixed(1) + '% (>65%, Prefill ' + preNetSpeedup.toFixed(2) + 'x; Decode 有效 ' + decEffectiveSpeedup.toFixed(2) + 'x / 通信 ' + decCommSharePct.toFixed(1) + '%)');
      } else {
        feasibleLabel = 'PCIe Decode 负加速墙';
        notes.push('PCIe-Only 下 Decode 有效 ' + decEffectiveSpeedup.toFixed(2) + 'x (<0.85x, 通信 ' + decCommSharePct.toFixed(1) + '%; Prefill ' + preNetSpeedup.toFixed(2) + 'x / 通信 ' + preCommOverheadPct.toFixed(1) + '%)');
      }
    } else if (world > 1 && decEffectiveSpeedup < 0.85 && preNetSpeedup < 1.2) {
      feasibleStatus = 'fail';
      feasibleLabel = '负加速通信墙';
      notes.push('Decode ' + decEffectiveSpeedup.toFixed(2) + 'x / Prefill ' + preNetSpeedup.toFixed(2) + 'x, 通信压垮收益');
    } else {
      if (storageC7Fail) {
        feasibleStatus = 'warn';
        notes.push('并行布局可达但存储约束 C7 未通过: ' + storageC7Reasons.join('; '));
      }
      if (vramWarn) {
        feasibleStatus = 'warn';
        notes.push('单卡 KV ' + kvPerGpuGib.toFixed(1) + ' GiB 超出预算 ' + ctx.budgetGib.toFixed(0) + ' GiB');
      }
      if (tp > 1 && gCollapseX > 1.01) {
        feasibleStatus = 'warn';
        notes.push('TP 导致 G_local 坍缩 ' + gCollapseX.toFixed(1) + 'x (MMA ' + (mmaUtilLoc * 100).toFixed(0) + '%, KV +' + kvOverheadPct.toFixed(0) + '%)');
      }
      if (world > 1 && decEffectiveSpeedup < 1.0) {
        feasibleStatus = 'warn';
        if (decActivePathMode === 'lookahead_crit' && decNetSpeedup >= 1.0) {
          notes.push('前瞻临界路径 Decode 倍率 ' + decLookaheadSpeedup.toFixed(2) + 'x (<1x, 串行核 ' + decNetSpeedup.toFixed(2) + 'x' + (decStepWithMoeSpeedup ? (', 含 MoE 整步参考 ' + decStepWithMoeSpeedup.toFixed(2) + 'x') : '') + ')');
        } else {
          notes.push('Decode 净加速 ' + decEffectiveSpeedup.toFixed(2) + 'x (<1x 负加速, 低于盈亏平衡)');
        }
      }
      if (world > 1 && preNetSpeedup < 1.0) {
        feasibleStatus = 'warn';
        notes.push('Prefill 净加速 ' + preNetSpeedup.toFixed(2) + 'x (<1x, 通信占比 ' + preCommOverheadPct.toFixed(1) + '%)');
      }
      if (cp > 1 && cpScheme !== 'ulysses' && preRingRHideStep !== null && preRingRHideStep < 1.0) {
        feasibleStatus = 'warn';
        notes.push('Prefill Ring 步级掩盖不足 (R_step=' + preRingRHideStep.toFixed(2) + ')');
      }
      if (cpScheme === 'magisparse' && cp > 1 && !cfg.causal) {
        notes.push('非因果模式下 MagiSparse 因果剪枝不适用 (f_prune=1.0)');
      }
      if (cpScheme === 'ulysses' && cp > 1 && kvDupUlysses > 1.01) {
        feasibleStatus = 'warn';
        notes.push('Ulysses All-to-All 触发 ' + kvDupUlysses.toFixed(0) + 'x KV 复制且无计算重叠');
      }
      if (ulyssesDecodeFallback) {
        notes.push('Decode 序列切分 KV 恒回退 Split-KV/Helix LSE 归并');
      }
      if (tpIdxSyncNote) {
        notes.push(tpIdxSyncNote);
      }
      if (storageC7Fail) {
        feasibleLabel = '并行受限 (存储 C7 FAIL)';
      } else if (feasibleStatus === 'warn') {
        feasibleLabel = '受限 / 警告';
      } else if (world === 1) {
        feasibleLabel = '单卡基线';
      } else {
        feasibleLabel = '推荐可行';
      }
    }
    var deploymentPass = Boolean(feasibleStatus !== 'fail' && blockingConstraints.length === 0);

    var verdictNote = (notes.length > 0)
      ? notes.join('; ') + '.'
      : (world === 1
        ? '单卡基线 (零跨卡通信), 单卡 KV ' + kvPerGpuGib.toFixed(2) + ' GiB.'
        : 'Decode ' + decEffectiveSpeedup.toFixed(2) + 'x (串行核 ' + decNetSpeedup.toFixed(2) + 'x) / Prefill ' + preNetSpeedup.toFixed(2) + 'x, 单卡 KV ' + kvPerGpuGib.toFixed(2) + ' GiB (零复制冗余).');

    return {
      tp: tp,
      cp: cp,
      world_size: world,
      cp_scheme: cpScheme,
      use_scale_up: su,
      d_model_used: dModelComm,
      tp_idx_sync_note: tpIdxSyncNote,
      link_label: domLink.link_label,
      is_synthetic_scale_up: domLink.is_synthetic_scale_up,
      bw_eff_gbs: domLink.bw_eff_gbs,
      bw_eff_a2a_gbs: domLink.bw_eff_a2a_gbs,
      alpha_ar_us: domLink.alpha_ar_us,
      alpha_p2p_us: domLink.alpha_p2p_us,
      alpha_a2a_us: domLink.alpha_a2a_us,
      head_placement: {
        main: tpMainAlloc,
        idx: tpIdxAlloc,
        ulysses_main: ulyMainAlloc,
        ulysses_idx: ulyIdxAlloc
      },
      kv_dup_main: kvDupMain,
      kv_dup_idx: kvDupIdx,
      kv_dup_ulysses: kvDupUlysses,
      kv_per_gpu_gib: kvPerGpuGib,
      kv_full_per_gpu_gib: kvFullPerGpuGib,
      kv_cluster_gib: kvClusterGib,
      kv_cluster_hbm_gib: kvClusterHbmGib,
      kv_waste_pct: kvWastePct,
      kv_overhead_pct: kvOverheadPct,
      per_rank_kv_gib: perRankKvGib,
      per_rank_kv_breakdown_gib: perRankKvBreakdownGib,
      peak_rank_idx: peakRankIdx,
      weight_shard_factor: weightShardFactor,
      bs_max_per_gpu: bsMaxPerGpu,
      bs_max_per_gpu_budget: bsMaxPerGpuBudget,
      resident_breakdown_per_gpu_gib: residentBreakdownPerGpuGib,
      pcie_step_mb_per_gpu: pcieStepMbPerGpu,
      pcie_step_ms_per_gpu: pcieStepMsPerGpu,
      pcie_step_mb_cluster: pcieStepMbCluster,
      pcie_step_mb_range_per_gpu: pcieStepMbRangePerGpu,
      h_q_loc: hQLoc,
      h_q_loc_min: hQLocMin,
      h_kv_loc: hKvLoc,
      g_loc: gLoc,
      g_collapse_x: gCollapseX,
      ai_dec_loc: aiDecLoc,
      mma_util_loc: mmaUtilLoc,
      decode_hbm_bw_agg_gbs: decodeHbmBwAggGbs,
      dec_local_main_us: decLocalMainUs,
      dec_local_idx_us: decLocalIdxUs,
      dec_local_layer_us: decLocalLayerUs,
      dec_tp_comm_us: decTpCommUs,
      dec_cp_lse_us: decCpLseUs,
      dec_comm_lat_layer_us: decCommLatLayerUs,
      dec_comm_bw_layer_us: decCommBwLayerUs,
      dec_comm_layer_us: decCommLayerUs,
      dec_comm_share_pct: decCommSharePct,
      dec_total_model_ms: decTotalModelMs,
      dec_lookahead_model_ms: decLookaheadModelMs,
      dec_net_speedup: decNetSpeedup,
      dec_lookahead_speedup: decLookaheadSpeedup,
      dec_active_path_mode: decActivePathMode,
      dec_effective_speedup: decEffectiveSpeedup,
      dec_step_with_moe_speedup: decStepWithMoeSpeedup,
      dec_comm_regime: decCommRegime,
      n_breakeven: nBreakeven,
      n_breakeven_sustained: nBreakevenSustained,
      n_breakeven_interval: nBreakevenInterval,
      n_breakeven_intervals: nBreakevenIntervals,
      idx_kv_per_gpu_gib: idxKvPerGpuGib,
      idx_comm_topk_us: idxCommTopkUs,
      idx_comm_topk_payload_bytes: idxCommTopkPayloadBytes,
      idx_comm_topk_final_bytes: idxCommTopkFinalBytes,
      idx_comm_topk_cand_bytes: idxCommTopkCandBytes,
      idx_lookahead_ok: idxLookaheadOk,
      lookahead: parLookahead,
      pre_local_layer_ms: preLocalLayerMs,
      pre_comm_lat_ms: preCommLatMs,
      pre_comm_bw_ms: preCommBwMs,
      pre_comm_layer_ms: preCommLayerMs,
      pre_comm_raw_layer_ms: preTpLayerMs + preCpRawLatMs + preCpRawBwMs,
      pre_total_ms: preTotalMs,
      pre_comm_overhead_pct: preCommOverheadPct,
      pre_ring_r_hide: preRingRHide,
      pre_ring_r_hide_step: preRingRHideStep,
      pre_ring_r_hide_step_main: preRingRHideStepMain,
      pre_ring_r_hide_step_idx: preRingRHideStepIdx,
      swa_ring_hops: swaRingHops,
      n_hide: nHide,
      n_hide_first: nHideFirst,
      n_hide_sustained: nHideSustained,
      n_hide_intervals: nHideIntervals,
      n_hide_main: nHideMain,
      n_hide_idx: nHideIdx,
      pre_net_speedup: preNetSpeedup,
      ulysses_prefill_feasible: ulyssesPrefillFeasible,
      ulysses_decode_fallback: ulyssesDecodeFallback,
      ulysses_idx_head_short: ulyssesIdxHeadShort,
      comm_overload_phase: commOverloadPhase,
      pcie_comm_overload_fail: pcieCommOverloadFail,
      storage_c7_fail: storageC7Fail,
      storage_c7_reasons: storageC7Reasons,
      deployment_pass: deploymentPass,
      blocking_constraints: blockingConstraints,
      feasible_status: feasibleStatus,
      feasible_label: feasibleLabel,
      verdict_note: verdictNote
    };
  }

  function buildScaleUpPairFromPoints(su, pcie) {
    var bwRatio = su.bw_eff_gbs / Math.max(1e-6, pcie.bw_eff_gbs);
    var latRatio = (su.alpha_ar_us > 1e-6) ? (pcie.alpha_ar_us / su.alpha_ar_us) : 1.0;
    var decRatio = su.dec_net_speedup / Math.max(1e-6, pcie.dec_net_speedup);
    var decEffRatio = su.dec_effective_speedup / Math.max(1e-6, pcie.dec_effective_speedup);
    var preRatio = su.pre_net_speedup / Math.max(1e-6, pcie.pre_net_speedup);
    var rHideRatio = (su.pre_ring_r_hide !== null && pcie.pre_ring_r_hide !== null && pcie.pre_ring_r_hide > 1e-6)
      ? (su.pre_ring_r_hide / pcie.pre_ring_r_hide)
      : null;
    var nBeRatio = (su.n_breakeven !== null && isFinite(su.n_breakeven) && su.n_breakeven > 0 && pcie.n_breakeven !== null && isFinite(pcie.n_breakeven))
      ? (pcie.n_breakeven / su.n_breakeven)
      : null;

    var verdict = '移除 Scale-Up 后有效集合带宽骤降 ' + bwRatio.toFixed(1) + 'x, 延迟抬升 ' + latRatio.toFixed(1) + 'x';
    if (pcie.dec_net_speedup < 1.0 && su.dec_net_speedup >= 1.0) {
      verdict += '; PCIe-Only 在 Decode 跌入负加速墙 (' + pcie.dec_net_speedup.toFixed(2) + 'x vs ' + su.dec_net_speedup.toFixed(2) + 'x).';
    } else if (pcie.pre_net_speedup < 1.0 && su.pre_net_speedup >= 1.0) {
      verdict += '; PCIe-Only 在 Prefill 跌入负加速墙 (' + pcie.pre_net_speedup.toFixed(2) + 'x vs ' + su.pre_net_speedup.toFixed(2) + 'x).';
    } else {
      verdict += '; Decode 净速差 ' + decRatio.toFixed(2) + 'x, Prefill 净速差 ' + preRatio.toFixed(2) + 'x.';
    }

    return {
      with_scale_up: su,
      without_scale_up: pcie,
      deltas: {
        bw_ratio_x: bwRatio,
        latency_ratio_x: latRatio,
        dec_speedup_ratio_x: decRatio,
        dec_effective_speedup_ratio_x: decEffRatio,
        dec_comm_overhead_diff_pct: pcie.dec_comm_share_pct - su.dec_comm_share_pct,
        pre_speedup_ratio_x: preRatio,
        pre_r_hide_ratio_x: rHideRatio,
        n_breakeven_ratio_x: nBeRatio,
        verdict: verdict
      }
    };
  }

  function scoreStrategyPoint(pt) {
    var stBonus = (pt.feasible_status === 'pass') ? 1000.0 : (pt.feasible_status === 'warn' ? 200.0 : -1e6);
    var decMetric = (typeof pt.dec_effective_speedup === 'number') ? pt.dec_effective_speedup : pt.dec_net_speedup;
    return stBonus + decMetric * 40.0 + pt.pre_net_speedup * 25.0 - pt.kv_waste_pct * 2.0;
  }

  function pickRecommendedStrategy(candidates, fieldKey, ctx, pRef) {
    var vramCapGib = ctx.hw.vram_gb * 0.85;
    var worldLimit = Math.max(1, Math.round(posNum(pRef, 8)));
    var activeDecMetric = (ctx.cfg.lookahead_layers > 0 || ctx.ssdOffloadActive) ? 'dec_lookahead_speedup' : 'dec_net_speedup';
    var scoringWeights = {
      pass_bonus: 1000,
      warn_bonus: 200,
      dec_weight: 40,
      pre_weight: 25,
      kv_waste_penalty: 2,
      decode_metric: activeDecMetric
    };
    if (ctx.topoValid === false) {
      return {
        feasible: false,
        id: null,
        candidate_id: null,
        display_id: null,
        status: 'fail',
        label: '无可行方案 (层表配置无效)',
        tp: null,
        cp: null,
        world_size: null,
        cp_scheme: null,
        min_kv_per_gpu_gib: 0.0,
        min_vram_deficit_gib: 0.0,
        min_cp_needed: null,
        min_pure_cp_needed: null,
        vram_feasible_fallback: null,
        storage_c7_fail: false,
        deployment_pass: false,
        blocking_constraints: [{ id: 'layer_topology', short_name: '层表校验', status: 'fail', summary: 'layer_topology 校验未通过' }],
        fail_reasons: ['层表配置无效'],
        scoring_weights: scoringWeights,
        reason: 'layer_topology 校验未通过, 禁止生成可行部署推荐 (仅提供诊断预览).'
      };
    }
    var feasibleRows = [];
    var failReasons = [];
    var failReasonSet = {};
    var vramFitFailReasons = [];
    var vramFitFailSet = {};
    var vramFitFallbackRow = null;
    var vramFitFallbackScore = -1e12;
    var minKv = Infinity;
    for (var i = 0; i < candidates.length; i++) {
      var row = candidates[i];
      var pt = row[fieldKey];
      var ptWorld = pt.world_size || (row.tp * row.cp);
      if (ptWorld > worldLimit) continue; // Hard device-pool guard: never recommend world_size > p_ref
      if (pt.kv_per_gpu_gib < minKv) minKv = pt.kv_per_gpu_gib;
      if (pt.feasible_status !== 'fail') {
        feasibleRows.push(row);
      } else {
        if (pt.feasible_label && !failReasonSet[pt.feasible_label]) {
          failReasonSet[pt.feasible_label] = true;
          failReasons.push(pt.feasible_label);
        }
        if (pt.kv_per_gpu_gib <= vramCapGib + 1e-9) {
          if (pt.feasible_label && !vramFitFailSet[pt.feasible_label]) {
            vramFitFailSet[pt.feasible_label] = true;
            vramFitFailReasons.push(pt.feasible_label);
          }
          var fbScore = pt.dec_effective_speedup * 40.0 + pt.pre_net_speedup * 25.0 - pt.kv_waste_pct * 2.0;
          if (!vramFitFallbackRow || fbScore > vramFitFallbackScore) {
            vramFitFallbackScore = fbScore;
            vramFitFallbackRow = row;
          }
        }
      }
    }

    if (feasibleRows.length === 0) {
      var vramExceededAll = isFinite(minKv) && (minKv > vramCapGib + 1e-9);
      var minDeficit = vramExceededAll ? Math.max(0.0, minKv - vramCapGib) : 0.0;
      var minCpNeeded = vramExceededAll ? solveMinCpForVram(ctx, vramCapGib) : null;
      var effectiveFailReasons = (!vramExceededAll && vramFitFailReasons.length > 0) ? vramFitFailReasons : failReasons;
      var failReasonStr = effectiveFailReasons.length > 0 ? effectiveFailReasons.join(' / ') : '可行性约束未通过';
      var reasonText;
      var failLabel;
      var vramFeasibleFallback = null;
      if (vramExceededAll) {
        failLabel = '无可行方案 (全部超限)';
        var cpHint = (minCpNeeded !== null)
          ? ('纯 CP (TP=1) 峰值分片至少需 CP>=' + minCpNeeded)
          : '即使按单卡 1 token 切分仍超显存';
        reasonText = '全部 <= ' + worldLimit + ' 卡候选方案均未通过可行性检查 (最低单卡 KV ' + minKv.toFixed(1) + ' GiB > 85% 显存上限 ' + vramCapGib.toFixed(1) + ' GiB, 至少缺 ' + minDeficit.toFixed(1) + ' GiB/卡, ' + cpHint + ' 或启用量化/SSD 卸载; 失败项: ' + failReasonStr + ').';
      } else {
        failLabel = '无可行方案 (非显存约束失败)';
        reasonText = '全部 <= ' + worldLimit + ' 卡候选方案均未通过可行性检查 (最低单卡 KV ' + (isFinite(minKv) ? minKv.toFixed(1) : '0.0') + ' GiB <= 85% 显存上限 ' + vramCapGib.toFixed(1) + ' GiB, 显存可达候选失败原因: ' + failReasonStr + ').';
        if (vramFitFallbackRow) {
          var fbPt = vramFitFallbackRow[fieldKey];
          vramFeasibleFallback = {
            id: vramFitFallbackRow.id,
            label: vramFitFallbackRow.label,
            tp: vramFitFallbackRow.tp,
            cp: vramFitFallbackRow.cp,
            world_size: vramFitFallbackRow.tp * vramFitFallbackRow.cp,
            cp_scheme: vramFitFallbackRow.cp_scheme,
            kv_per_gpu_gib: fbPt.kv_per_gpu_gib,
            policy_failed: true,
            fail_label: fbPt.feasible_label,
            comm_overload_phase: fbPt.comm_overload_phase
          };
        }
      }
      return {
        feasible: false,
        id: null,
        candidate_id: null,
        display_id: null,
        status: 'fail',
        label: failLabel,
        tp: null,
        cp: null,
        world_size: null,
        cp_scheme: null,
        min_kv_per_gpu_gib: isFinite(minKv) ? minKv : 0.0,
        min_vram_deficit_gib: minDeficit,
        min_cp_needed: minCpNeeded,
        min_pure_cp_needed: minCpNeeded,
        vram_feasible_fallback: vramFeasibleFallback,
        storage_c7_fail: false,
        deployment_pass: false,
        blocking_constraints: [],
        fail_reasons: effectiveFailReasons,
        scoring_weights: scoringWeights,
        reason: reasonText
      };
    }

    var best = null;
    var bestScore = -1e12;
    for (var j = 0; j < feasibleRows.length; j++) {
      var fRow = feasibleRows[j];
      var fPt = fRow[fieldKey];
      var score = scoreStrategyPoint(fPt);
      if (score > bestScore + 1e-9) {
        bestScore = score;
        var decEffDisp = fPt.dec_effective_speedup;
        var decStr = (fPt.dec_active_path_mode === 'lookahead_crit')
          ? ('Decode 前瞻 ' + decEffDisp.toFixed(2) + 'x (串行核 ' + fPt.dec_net_speedup.toFixed(2) + 'x)')
          : ('Decode ' + decEffDisp.toFixed(2) + 'x');
        var extraBlockNote = fPt.storage_c7_fail
          ? (' [注意: 存储 C7 FAIL - ' + fPt.storage_c7_reasons.join('; ') + ']')
          : '';
        best = {
          feasible: true,
          id: fRow.id,
          candidate_id: fRow.id,
          display_id: fRow.display_id || fRow.id,
          status: fPt.feasible_status,
          label: fRow.label,
          tp: fRow.tp,
          cp: fRow.cp,
          world_size: fRow.tp * fRow.cp,
          cp_scheme: fRow.cp_scheme,
          min_kv_per_gpu_gib: fPt.kv_per_gpu_gib,
          min_vram_deficit_gib: 0.0,
          min_cp_needed: fRow.cp,
          min_pure_cp_needed: null,
          vram_feasible_fallback: null,
          storage_c7_fail: Boolean(fPt.storage_c7_fail),
          deployment_pass: Boolean(fPt.deployment_pass),
          blocking_constraints: Array.isArray(fPt.blocking_constraints) ? fPt.blocking_constraints.slice() : [],
          fail_reasons: [],
          scoring_weights: scoringWeights,
          reason: fRow.label + ': ' + decStr + ', Prefill ' + fPt.pre_net_speedup.toFixed(2) + 'x, 单卡 KV ' + fPt.kv_per_gpu_gib.toFixed(2) + ' GiB (' + fPt.feasible_label + ').' + extraBlockNote
        };
      }
    }
    return best;
  }

  function buildParallelSuite(ctx) {
    var cfg = ctx.cfg;
    var hw = ctx.hw;
    var effectiveHasScaleUp = (cfg.scale_up_mode === 'force_on')
      ? true
      : (cfg.scale_up_mode === 'force_off' ? false : hw.has_nvlink);

    // Memoize evaluateParallelPoint across matrix, active, evalPoint, and scale-up pairs
    var ptCache = {};
    function evalPtCached(tpVal, cpVal, schemeVal, suFlag) {
      var key = tpVal + '|' + cpVal + '|' + normalizeCpScheme(schemeVal) + '|' + (suFlag ? 1 : 0);
      if (!ptCache[key]) {
        ptCache[key] = evaluateParallelPoint(ctx, tpVal, cpVal, schemeVal, suFlag);
      }
      return ptCache[key];
    }

    var world = cfg.tp_size * cfg.cp_size;
    var pRef = (world > 1) ? world : 8;
    var active = evalPtCached(cfg.tp_size, cfg.cp_size, cfg.cp_scheme, effectiveHasScaleUp);

    var compareTp = (world > 1) ? cfg.tp_size : 1;
    var compareCp = (world > 1) ? cfg.cp_size : pRef;
    var evalPoint = (world > 1) ? active : evalPtCached(compareTp, compareCp, cfg.cp_scheme, effectiveHasScaleUp);

    // Pure candidates (completely independent of entry tp_size, cp_size, cp_scheme!)
    var pureSpecs = [
      { id: 'single_1x', label: 'Single (1x 单卡基线)', tp: 1, cp: 1, cp_scheme: 'ring_splitkv' },
      { id: 'tp_only', label: 'TP=' + pRef + ' (纯张量并行)', tp: pRef, cp: 1, cp_scheme: 'ring_splitkv' },
      { id: 'cp_ring_splitkv', label: 'CP-Ring/SplitKV=' + pRef, tp: 1, cp: pRef, cp_scheme: 'ring_splitkv' },
      { id: 'cp_ulysses', label: 'CP-Ulysses=' + pRef, tp: 1, cp: pRef, cp_scheme: 'ulysses' }
    ];
    if (cfg.sparse_enabled) {
      pureSpecs.splice(3, 0, {
        id: 'cp_magisparse',
        label: 'CP-MagiSparse=' + pRef + ' (-68.7%)',
        tp: 1,
        cp: pRef,
        cp_scheme: 'magisparse'
      });
    }

    // Full proper divisor hybrid enumeration (tp * cp === pRef, 2 <= tp < pRef) independent of entry (tp, cp)!
    var hybridSchemes = cfg.sparse_enabled ? ['ring_splitkv', 'magisparse'] : ['ring_splitkv'];
    var hybridCandidates = [];
    for (var d = 2; d < pRef; d++) {
      if (pRef % d !== 0) continue;
      var candCp = pRef / d;
      for (var hsi = 0; hsi < hybridSchemes.length; hsi++) {
        var hSch = hybridSchemes[hsi];
        var hSuPt = evalPtCached(d, candCp, hSch, true);
        var hPciePt = evalPtCached(d, candCp, hSch, false);
        var hSuffix = (hSch === 'magisparse') ? ' (MagiSparse)' : '';
        hybridCandidates.push({
          id: 'hybrid_tp' + d + '_cp' + candCp + (hSch === 'magisparse' ? '_magisparse' : ''),
          display_id: 'hybrid_tpxcp',
          label: 'Hybrid TP=' + d + ' x CP=' + candCp + hSuffix,
          tp: d,
          cp: candCp,
          cp_scheme: hSch,
          active: effectiveHasScaleUp ? hSuPt : hPciePt,
          with_scale_up: hSuPt,
          without_scale_up: hPciePt
        });
      }
    }

    var matrix = [];
    for (var i = 0; i < pureSpecs.length; i++) {
      var sp = pureSpecs[i];
      var suPt = evalPtCached(sp.tp, sp.cp, sp.cp_scheme, true);
      var pciePt = evalPtCached(sp.tp, sp.cp, sp.cp_scheme, false);
      matrix.push({
        id: sp.id,
        candidate_id: sp.id,
        display_id: sp.id,
        link_scope: 'both',
        label: sp.label,
        tp: sp.tp,
        cp: sp.cp,
        cp_scheme: sp.cp_scheme,
        active: effectiveHasScaleUp ? suPt : pciePt,
        with_scale_up: suPt,
        without_scale_up: pciePt
      });
    }

    // Additive DP-Attention (TP=1 Attention, 0 Attention comm, 1.0x KV, EP/AFD FFN) & CP-USP candidate rows
    var singleSuPt = evalPtCached(1, 1, 'ring_splitkv', true);
    var singlePciePt = evalPtCached(1, 1, 'ring_splitkv', false);
    var makeDpAttnPt = function (basePt) {
      var fitsCap = (basePt.kv_per_gpu_gib <= hw.vram_gb * 0.85);
      var dpLabel = fitsCap
        ? ('DP-Attention x' + pRef + ' (0 Attn 通信 / 1.0x KV)')
        : 'DP-Attention (单卡显存超限)';
      var dpNote = fitsCap
        ? ('TP=1 注意力零跨卡通信 (0 us, 1.0x KV, 保持完整 G=' + ctx.G_dec.toFixed(0) + ' 与 MMA), ' + pRef + ' 路 DP 线性扩展吞吐; MoE FFN 侧可通过 EP/AFD 通信掩盖.')
        : ('单卡 KV ' + basePt.kv_per_gpu_gib.toFixed(1) + ' GiB 超出 85% 显存上限 (' + (hw.vram_gb * 0.85).toFixed(1) + ' GiB), 无法以 TP=1 DP-Attention 承载, 需改用 CP 或 SSD 卸载.');
      return Object.assign({}, basePt, {
        dp_size: pRef,
        is_dp_attn: true,
        link_label: 'DP-Attention (0 Attn Comm / EP' + pRef + ')',
        feasible_label: dpLabel,
        verdict_note: dpNote
      });
    };
    var dpSuPt = makeDpAttnPt(singleSuPt);
    var dpPciePt = makeDpAttnPt(singlePciePt);
    var dpAttnRow = {
      id: 'dp_attn',
      candidate_id: 'dp_attn',
      display_id: 'dp_attn',
      link_scope: 'both',
      is_dp_attn: true,
      dp_size: pRef,
      label: 'DP-Attention=' + pRef + ' (TP=1 零通信 / AFD)',
      tp: 1,
      cp: 1,
      cp_scheme: 'ring_splitkv',
      active: effectiveHasScaleUp ? dpSuPt : dpPciePt,
      with_scale_up: dpSuPt,
      without_scale_up: dpPciePt
    };
    var cpUspRow = null;
    if (pRef >= 4 && cfg.H_q >= 2) {
      var uspSuPt = evalPtCached(1, pRef, 'usp', true);
      var uspPciePt = evalPtCached(1, pRef, 'usp', false);
      var uspInfInfo = resolveUspDims(pRef, cfg.H_q, cfg.train_usp_ulysses);
      cpUspRow = {
        id: 'cp_usp',
        candidate_id: 'cp_usp',
        display_id: 'cp_usp',
        link_scope: 'both',
        label: 'CP-USP=' + pRef + ' (' + uspInfInfo.cp_u + 'u x ' + uspInfInfo.cp_r + 'r)',
        tp: 1,
        cp: pRef,
        cp_scheme: 'usp',
        active: effectiveHasScaleUp ? uspSuPt : uspPciePt,
        with_scale_up: uspSuPt,
        without_scale_up: uspPciePt
      };
    }

    // Full candidate pool for independent per-link-mode recommendation scoring
    // Keep default pool strictly unchanged when dp_attn_enabled=false & cp_scheme!=='usp'
    var fullCandidates = matrix.concat(hybridCandidates);
    if (cfg.dp_attn_enabled) {
      fullCandidates = fullCandidates.concat([dpAttnRow]);
    }
    if (cfg.cp_scheme === 'usp' && cpUspRow) {
      fullCandidates = fullCandidates.concat([cpUspRow]);
    }
    var recSu = pickRecommendedStrategy(fullCandidates, 'with_scale_up', ctx, pRef);
    var recPcie = pickRecommendedStrategy(fullCandidates, 'without_scale_up', ctx, pRef);
    var recActive = effectiveHasScaleUp ? recSu : recPcie;

    // Pick winning hybrid per link mode independently so SU & PCIe never collide on a shared hybrid_tpxcp row!
    if (hybridCandidates.length > 0) {
      var pickBestHybForField = function (fKey, recForLink) {
        if (recForLink && recForLink.feasible && recForLink.candidate_id) {
          for (var ri = 0; ri < hybridCandidates.length; ri++) {
            if (hybridCandidates[ri].id === recForLink.candidate_id) return hybridCandidates[ri];
          }
        }
        var bestH = null;
        var bestS = -1e12;
        for (var hi = 0; hi < hybridCandidates.length; hi++) {
          var hc = hybridCandidates[hi];
          var hPt = hc[fKey];
          var hSc = scoreStrategyPoint(hPt) + (hPt.kv_dup_main <= 1.001 ? 0.5 : 0.0);
          if (!bestH || hSc > bestS + 1e-9) {
            bestS = hSc;
            bestH = hc;
          }
        }
        return bestH;
      };
      var bestSuHyb = pickBestHybForField('with_scale_up', recSu);
      var bestPcieHyb = pickBestHybForField('without_scale_up', recPcie);
      var bestActHyb = effectiveHasScaleUp ? bestSuHyb : bestPcieHyb;
      var bestOtherHyb = effectiveHasScaleUp ? bestPcieHyb : bestSuHyb;
      if (bestActHyb) {
        var sameBoth = Boolean(bestOtherHyb && bestOtherHyb.id === bestActHyb.id);
        matrix.push({
          id: bestActHyb.id,
          candidate_id: bestActHyb.id,
          display_id: 'hybrid_tpxcp',
          link_scope: sameBoth ? 'both' : (effectiveHasScaleUp ? 'with_scale_up' : 'without_scale_up'),
          label: bestActHyb.label,
          tp: bestActHyb.tp,
          cp: bestActHyb.cp,
          cp_scheme: bestActHyb.cp_scheme,
          active: bestActHyb.active,
          with_scale_up: bestActHyb.with_scale_up,
          without_scale_up: bestActHyb.without_scale_up
        });
        if (bestOtherHyb && !sameBoth) {
          matrix.push({
            id: bestOtherHyb.id,
            candidate_id: bestOtherHyb.id,
            display_id: bestOtherHyb.id,
            link_scope: effectiveHasScaleUp ? 'without_scale_up' : 'with_scale_up',
            label: bestOtherHyb.label,
            tp: bestOtherHyb.tp,
            cp: bestOtherHyb.cp,
            cp_scheme: bestOtherHyb.cp_scheme,
            active: bestOtherHyb.active,
            with_scale_up: bestOtherHyb.with_scale_up,
            without_scale_up: bestOtherHyb.without_scale_up
          });
        }
      }
    }
    if (cpUspRow) {
      matrix.push(cpUspRow);
    }
    matrix.push(dpAttnRow);

    var activePair = buildScaleUpPairFromPoints(
      evalPtCached(compareTp, compareCp, cfg.cp_scheme, true),
      evalPtCached(compareTp, compareCp, cfg.cp_scheme, false)
    );
    var tpPair = buildScaleUpPairFromPoints(
      evalPtCached(pRef, 1, 'ring_splitkv', true),
      evalPtCached(pRef, 1, 'ring_splitkv', false)
    );
    var cpPair = buildScaleUpPairFromPoints(
      evalPtCached(1, pRef, cfg.cp_scheme, true),
      evalPtCached(1, pRef, cfg.cp_scheme, false)
    );

    return {
      inference_parallel: {
        tp_size: cfg.tp_size,
        cp_size: cfg.cp_size,
        world_size: world,
        p_ref: pRef,
        cp_scheme: cfg.cp_scheme,
        dp_attn_enabled: cfg.dp_attn_enabled,
        scale_up_mode: cfg.scale_up_mode,
        effective_has_scale_up: effectiveHasScaleUp,
        active: active,
        eval_point: evalPoint,
        strategy_matrix: matrix,
        hybrid_candidates: hybridCandidates,
        recommended_strategy: {
          active: recActive,
          with_scale_up: recSu,
          without_scale_up: recPcie
        }
      },
      scale_up_compare: {
        compare_tp: compareTp,
        compare_cp: compareCp,
        compare_world_size: compareTp * compareCp,
        is_reference_p: (world === 1),
        active_pair: activePair,
        tp_pair: tpPair,
        cp_pair: cpPair
      }
    };
  }

  function texNumSafe(v, dp) {
    if (typeof v !== 'number' || isNaN(v)) return '0';
    if (!isFinite(v)) return (v < 0 ? '-\\infty' : '\\infty');
    return (typeof dp === 'number') ? v.toFixed(dp) : String(Math.round(v));
  }

  /**
   * Evaluate Training Multi-GPU Attention Parallelism (TP+SP, Ring, ZigZag Ring, Ulysses, USP,
   * MagiSparse Dispatch, TopK-Union) across Scale-Up, Scale-Out RDMA, and PCIe-Only fabrics.
   */
  function evaluateTrainingParallelPoint(ctx, tpRaw, cpRaw, schemeRaw, fabricModeRaw, uspUReq, spEnabledRaw) {
    var cfg = ctx.cfg;
    var hw = ctx.hw;
    var tp = Math.max(1, Math.round(posNum(tpRaw, 1)));
    var cp = Math.max(1, Math.round(posNum(cpRaw, 1)));
    var world = tp * cp;
    var scheme = normalizeTrainCpScheme(schemeRaw);
    var fabricMode = String(fabricModeRaw || 'auto');
    var spEnabled = (spEnabledRaw !== undefined) ? Boolean(spEnabledRaw) : Boolean(cfg.train_sp_enabled);
    var effectiveHasScaleUp = (cfg.scale_up_mode === 'force_on')
      ? true
      : (cfg.scale_up_mode === 'force_off' ? false : hw.has_nvlink);
    var suDomain = Math.max(1, hw.scale_up_domain_size);
    var crossesScaleUp = (world > suDomain);

    // Resolve per-group links according to fabricMode
    var tpLink, cpLink, uspIntraLink, uspInterLink;
    if (fabricMode === 'scale_up') {
      tpLink = resolveInterconnectProfile(hw, true, tp);
      cpLink = resolveInterconnectProfile(hw, true, cp);
      uspIntraLink = resolveInterconnectProfile(hw, true, Math.min(8, cp));
      uspInterLink = resolveInterconnectProfile(hw, true, cp);
    } else if (fabricMode === 'pcie_only') {
      tpLink = resolveInterconnectProfile(hw, false, tp);
      cpLink = resolveInterconnectProfile(hw, false, cp);
      uspIntraLink = resolveInterconnectProfile(hw, false, Math.min(8, cp));
      uspInterLink = resolveInterconnectProfile(hw, false, cp);
    } else if (fabricMode === 'scale_out_rdma') {
      tpLink = (cp === 1 || tp > suDomain)
        ? resolveScaleOutProfile(hw, cfg, tp)
        : resolveInterconnectProfile(hw, effectiveHasScaleUp, tp);
      cpLink = resolveScaleOutProfile(hw, cfg, cp);
      uspIntraLink = resolveInterconnectProfile(hw, effectiveHasScaleUp, Math.min(8, cp));
      uspInterLink = resolveScaleOutProfile(hw, cfg, cp);
    } else {
      // 'auto': Scale-Up inside domain, Scale-Out RDMA when crossing domain, PCIe-Only if no Scale-Up
      if (!effectiveHasScaleUp) {
        tpLink = resolveInterconnectProfile(hw, false, tp);
        cpLink = (crossesScaleUp && cp > 1)
          ? resolveScaleOutProfile(hw, cfg, cp)
          : resolveInterconnectProfile(hw, false, cp);
        uspIntraLink = resolveInterconnectProfile(hw, false, Math.min(8, cp));
        uspInterLink = crossesScaleUp ? resolveScaleOutProfile(hw, cfg, cp) : resolveInterconnectProfile(hw, false, cp);
      } else {
        tpLink = (tp > suDomain) ? resolveScaleOutProfile(hw, cfg, tp) : resolveInterconnectProfile(hw, true, tp);
        cpLink = crossesScaleUp ? resolveScaleOutProfile(hw, cfg, cp) : resolveInterconnectProfile(hw, true, cp);
        uspIntraLink = resolveInterconnectProfile(hw, true, Math.min(8, cp));
        uspInterLink = crossesScaleUp ? resolveScaleOutProfile(hw, cfg, cp) : resolveInterconnectProfile(hw, true, cp);
      }
    }

    var L_tr = Math.max(1, ctx.L_bwd_total);
    var fwdScale = (ctx.L_pre > 0 && ctx.L_pre < L_tr) ? (L_tr / ctx.L_pre) : 1.0;
    var tFwd1xMs = ctx.preTTotalEffMs * fwdScale;
    var tFwdMain1xMs = ctx.preTMainEffMs * fwdScale;
    var tFwdIdx1xMs = ctx.preTIdxEffMs * fwdScale;
    var tBwd1xMs = ctx.bwdTTotalMs;
    var tComp1xMs = tFwd1xMs + tBwd1xMs;

    var tpMainAlloc = allocateHeadPlacement(cfg.H_q, cfg.H_kv, tp);
    var tpIdxAlloc = (cfg.H_I > 0) ? allocateHeadPlacement(cfg.H_I, cfg.H_Ik, tp) : allocateHeadPlacement(0, cfg.H_Ik, tp);
    var hQLoc = tpMainAlloc.q_max;
    var hQLocMin = tpMainAlloc.q_min;
    var hKvLoc = Math.max(1, tpMainAlloc.j_max);
    var kvDupMain = tpMainAlloc.kv_dup_cluster;
    var tpQRatio = hQLoc / Math.max(1, cfg.H_q);

    var uspDims = (scheme === 'usp' && cp > 1)
      ? resolveUspDims(cp, hQLocMin, uspUReq)
      : { cp_u: (scheme === 'ulysses' ? cp : 1), cp_r: (scheme === 'ulysses' ? 1 : cp), auto_resolved: true };
    var cpU = uspDims.cp_u;
    var cpR = uspDims.cp_r;

    var ulyMainAlloc = ((scheme === 'ulysses' || scheme === 'usp') && cpU > 1)
      ? allocateUlyssesHeadPlacement(cfg.H_q, cfg.H_kv, tp, cpU)
      : null;
    var ulyIdxAlloc = ((scheme === 'ulysses' || scheme === 'usp') && cpU > 1 && cfg.H_I > 0)
      ? allocateUlyssesHeadPlacement(cfg.H_I, cfg.H_Ik, tp, cpU)
      : null;
    var kvDupUlysses = ulyMainAlloc
      ? ulyMainAlloc.kv_dup_ulysses
      : ((cpU * Math.max(1, Math.ceil(hKvLoc / Math.max(1, cpU)))) / hKvLoc);

    var headFeasible = true;
    var headFailReason = '';
    if (scheme === 'ulysses' && cp > 1 && hQLocMin < cp) {
      headFeasible = false;
      headFailReason = 'Ulysses 要求 H_q_loc_min=' + hQLocMin + ' >= CP=' + cp;
    } else if (scheme === 'usp' && cp > 1 && hQLocMin < cpU) {
      headFeasible = false;
      headFailReason = 'USP 要求 H_q_loc_min=' + hQLocMin + ' >= CP_u=' + cpU;
    }
    var ulyIdxHeadShort = Boolean((scheme === 'ulysses' || scheme === 'usp') && cpU > 1 && ctx.idxActive && tpIdxAlloc.q_min < cpU);

    // Causal load imbalance: naive Ring has 1.85x imbalance when causal & !SWA-only; ZigZag / USP / Sparse = 1.0x
    var isPureSwa = Boolean(cfg.swa_enabled && ctx.L_full === 0);
    var causalLoadImbalanceX = (scheme === 'ring' && cp > 1 && cfg.causal && !isPureSwa) ? 1.85 : 1.0;

    // Local Fwd + Bwd compute time
    var localComputeFactor = (ulyMainAlloc && cpU > 1)
      ? ((ulyMainAlloc.q_max / Math.max(1, cfg.H_q)) / Math.max(1, cpR))
      : (tpQRatio / Math.max(1, cp));
    var tFwdLocalMs = (tFwd1xMs * localComputeFactor) * causalLoadImbalanceX;
    var tFwdMainLocalMs = (tFwdMain1xMs * localComputeFactor) * causalLoadImbalanceX;
    var tFwdIdxLocalMs = (tFwdIdx1xMs * localComputeFactor) * causalLoadImbalanceX;
    var tBwdLocalMs = (tBwd1xMs * localComputeFactor) * causalLoadImbalanceX;
    var tCompTotalMs = tFwdLocalMs + tBwdLocalMs;

    var tFwdLayerMs = tFwdLocalMs / L_tr;
    var tFwdMainLayerMs = tFwdMainLocalMs / L_tr;
    var tFwdIdxLayerMs = tFwdIdxLocalMs / L_tr;
    var tBwdLayerMs = tBwdLocalMs / L_tr;

    // 1. TP + SP Communication (Attention QKV+O Fwd+Bwd AG+RS = 4*B*(N/cp)*d_model*b_comm*(tp-1)/tp; full layer ref = 2x)
    var bComm = precBytes(cfg.comm_prec);
    var bGrad = precBytes(ctx.bwdRes.prec);
    var dModel = ctx.dModelComm;
    var nLoc = cfg.N / Math.max(1, cp);
    var tpCommBytesLayer = 0.0;
    var tpCommBytesFullLayer = 0.0;
    var tpCommFwdRawLayerMs = 0.0;
    var tpCommBwdRawLayerMs = 0.0;
    var tpOverlapFrac = 0.0;
    if (tp > 1) {
      tpCommBytesLayer = 4.0 * cfg.B * nLoc * dModel * bComm * ((tp - 1.0) / tp);
      tpCommBytesFullLayer = 2.0 * tpCommBytesLayer;
      var tpHalfBytes = 0.5 * tpCommBytesLayer;
      tpCommFwdRawLayerMs = (tpLink.alpha_ar_us / 1e3) + tpHalfBytes / (tpLink.bw_eff_gbs * 1e6);
      tpCommBwdRawLayerMs = (tpLink.alpha_ar_us / 1e3) + tpHalfBytes / (tpLink.bw_eff_gbs * 1e6);
      tpOverlapFrac = (spEnabled && tpLink.use_scale_up && !tpLink.is_scale_out) ? 0.30 : 0.0;
    }
    var tpCommRawMs = L_tr * (tpCommFwdRawLayerMs + tpCommBwdRawLayerMs);
    var tpCommFwdMs = L_tr * tpCommFwdRawLayerMs * (1.0 - tpOverlapFrac);
    var tpCommBwdMs = L_tr * tpCommBwdRawLayerMs * (1.0 - tpOverlapFrac);
    var tpCommExposedMs = tpCommFwdMs + tpCommBwdMs;

    // 2. Training CP Communication across all 6 protocols
    var dKvTrainComm = cfg.shared_kv ? cfg.d_k : (ctx.d_k_bwd + ctx.d_v_bwd);
    var kvSrcScale = ctx.topoInfo ? (ctx.topoInfo.L_kv_equiv / L_tr) : (cfg.cross_layer_kv_share / Math.max(1, cfg.kv_seq_compress));
    var sKvGlobalTok = hKvLoc * dKvTrainComm * bComm * kvSrcScale;
    var sKvRawTok = hKvLoc * dKvTrainComm * bComm;
    var idxWeight = ctx.idxActive ? (ctx.topoInfo ? (ctx.topoInfo.L_kv_equiv / L_tr) : (ctx.L_idx_pre / Math.max(1, ctx.L_pre))) : 0.0;
    var sIdxTok = (ctx.idxActive && idxWeight > 0)
      ? (ctx.bytesPerTokLayerIdx * tpIdxAlloc.kv_peak_ratio * idxWeight)
      : 0.0;
    var ringBwdMult = 1.0 + (bGrad / Math.max(1e-6, bComm)); // 2.0 for BF16/BF16 -> 3x total F+B Ring

    // Local SWA / Hybrid SWA halo tokens for Ring/ZigZag/Sparse
    var swaHaloHops = 0;
    var swaRatio = cfg.swa_enabled ? (ctx.L_swa / Math.max(1, cfg.L)) : 0.0;
    var fullRatio = cfg.swa_enabled ? (ctx.L_full / Math.max(1, cfg.L)) : 1.0;
    var swaHaloToks = (cfg.swa_enabled && cp > 1)
      ? Math.min(Math.max(0, cfg.N - nLoc), Math.max(0, cfg.swa_window - 1))
      : 0;
    var locSwaHaloToks = (!cfg.swa_enabled && cfg.local_swa_window > 0 && cp > 1)
      ? Math.min(Math.max(0, cfg.N - nLoc), Math.max(0, cfg.local_swa_window - 1))
      : 0;

    var cpBytesFwdLayer = 0.0;
    var cpBytesBwdLayer = 0.0;
    var cpRawFwdLayerMs = 0.0;
    var cpRawBwdLayerMs = 0.0;
    var cpExposedFwdLayerMs = 0.0;
    var cpExposedBwdLayerMs = 0.0;
    var rHideFwd = null;
    var rHideBwd = null;
    var rHideTrain = null;
    var fSparseEff = 1.0;
    var topkUnionSaturated = false;
    var magisparseDetail = null;
    var uspBreakdown = null;

    if (cp > 1) {
      if (scheme === 'ring' || scheme === 'zigzag_ring') {
        var fracCpR = (cp - 1.0) / cp;
        if (cfg.swa_enabled) {
          swaHaloHops = (swaHaloToks > 0) ? Math.min(cp - 1, Math.ceil(swaHaloToks / Math.max(1e-9, nLoc))) : 0;
          var vSwaFwd = cfg.B * swaHaloToks * sKvRawTok;
          var vFullFwd = fracCpR * cfg.B * cfg.N * (sKvGlobalTok + sIdxTok);
          cpBytesFwdLayer = swaRatio * vSwaFwd + fullRatio * vFullFwd;
          cpBytesBwdLayer = ringBwdMult * cpBytesFwdLayer;

          var swaLatFwd = swaHaloHops * (cpLink.alpha_p2p_us / 1e3);
          var swaBwFwd = vSwaFwd / (cpLink.bw_eff_gbs * 1e6);
          var swaBwBwd = (ringBwdMult * vSwaFwd) / (cpLink.bw_eff_gbs * 1e6);
          var fullLatFwd = (cp - 1.0) * (cpLink.alpha_p2p_us / 1e3);
          var fullBwFwd = vFullFwd / (cpLink.bw_eff_gbs * 1e6);
          var fullBwBwd = (ringBwdMult * vFullFwd) / (cpLink.bw_eff_gbs * 1e6);

          cpRawFwdLayerMs = swaRatio * (swaLatFwd + swaBwFwd) + fullRatio * (fullLatFwd + fullBwFwd);
          cpRawBwdLayerMs = swaRatio * (swaLatFwd + swaBwBwd) + fullRatio * (fullLatFwd + fullBwBwd);

          var stepCompSwaF = tFwdLayerMs / Math.max(1, swaHaloHops + 1);
          var stepCompSwaB = tBwdLayerMs / Math.max(1, swaHaloHops + 1);
          var stepCommSwaF = (swaHaloHops > 0) ? ((swaLatFwd + swaBwFwd) / swaHaloHops) : 0.0;
          var stepCommSwaB = (swaHaloHops > 0) ? ((swaLatFwd + swaBwBwd) / swaHaloHops) : 0.0;
          var expSwaF = (swaHaloHops > 0) ? (swaHaloHops * Math.max(0.0, stepCommSwaF - stepCompSwaF)) : 0.0;
          var expSwaB = (swaHaloHops > 0) ? (swaHaloHops * Math.max(0.0, stepCommSwaB - stepCompSwaB)) : 0.0;

          var stepCompFullF = tFwdLayerMs / cp;
          var stepCompFullB = tBwdLayerMs / cp;
          var stepCommFullF = (fullLatFwd + fullBwFwd) / (cp - 1.0);
          var stepCommFullB = (fullLatFwd + fullBwBwd) / (cp - 1.0);
          var expFullF = (cp - 1.0) * Math.max(0.0, stepCommFullF - stepCompFullF);
          var expFullB = (cp - 1.0) * Math.max(0.0, stepCommFullB - stepCompFullB);

          cpExposedFwdLayerMs = swaRatio * expSwaF + fullRatio * expFullF;
          cpExposedBwdLayerMs = swaRatio * expSwaB + fullRatio * expFullB;
          var rF = Infinity, rB = Infinity;
          if (swaRatio > 0 && stepCommSwaF > 1e-12) { rF = Math.min(rF, stepCompSwaF / stepCommSwaF); rB = Math.min(rB, stepCompSwaB / stepCommSwaB); }
          if (fullRatio > 0 && stepCommFullF > 1e-12) { rF = Math.min(rF, stepCompFullF / stepCommFullF); rB = Math.min(rB, stepCompFullB / stepCommFullB); }
          rHideFwd = isFinite(rF) ? rF : 999.0;
          rHideBwd = isFinite(rB) ? rB : 999.0;
        } else {
          var vGlobFwd = fracCpR * cfg.B * cfg.N * (sKvGlobalTok + sIdxTok);
          var vLocHaloFwd = (locSwaHaloToks > 0) ? (cfg.B * locSwaHaloToks * sKvRawTok) : 0.0;
          swaHaloHops = (locSwaHaloToks > 0) ? Math.min(cp - 1, Math.ceil(locSwaHaloToks / Math.max(1e-9, nLoc))) : 0;
          cpBytesFwdLayer = vGlobFwd + vLocHaloFwd;
          cpBytesBwdLayer = ringBwdMult * cpBytesFwdLayer;

          var latRing = (cp - 1.0) * (cpLink.alpha_p2p_us / 1e3);
          var bwRingF = cpBytesFwdLayer / (cpLink.bw_eff_gbs * 1e6);
          var bwRingB = cpBytesBwdLayer / (cpLink.bw_eff_gbs * 1e6);
          cpRawFwdLayerMs = latRing + bwRingF;
          cpRawBwdLayerMs = latRing + bwRingB;

          var stCompF = tFwdLayerMs / cp;
          var stCompB = tBwdLayerMs / cp;
          var stCommF = cpRawFwdLayerMs / (cp - 1.0);
          var stCommB = cpRawBwdLayerMs / (cp - 1.0);
          cpExposedFwdLayerMs = (cp - 1.0) * Math.max(0.0, stCommF - stCompF);
          cpExposedBwdLayerMs = (cp - 1.0) * Math.max(0.0, stCommB - stCompB);
          rHideFwd = (stCommF > 1e-12) ? (stCompF / stCommF) : 999.0;
          rHideBwd = (stCommB > 1e-12) ? (stCompB / stCommB) : 999.0;
        }
        rHideTrain = Math.min(rHideFwd, rHideBwd);
      } else if (scheme === 'ulysses') {
        var fracUly = (cp - 1.0) / cp;
        var sKvUlyMain = (ctx.isLatentMode && cfg.d_k_train)
          ? (hQLoc * (ctx.d_k_bwd + ctx.d_v_bwd) * bComm)
          : (kvDupUlysses * sKvGlobalTok);
        var vQoUly = fracUly * cfg.B * nLoc * hQLoc * (ctx.d_k_bwd + ctx.d_v_bwd) * bComm;
        var vKvUly = fracUly * cfg.B * nLoc * sKvUlyMain;
        var vIdxUly = 0.0;
        if (ctx.idxActive && idxWeight > 0) {
          var dupIdxU = ulyIdxAlloc ? ulyIdxAlloc.kv_dup_ulysses : cp;
          vIdxUly = fracUly * cfg.B * nLoc * (tpIdxAlloc.q_max * cfg.d_I * 2.0 * idxWeight + dupIdxU * sIdxTok);
        }
        cpBytesFwdLayer = vQoUly + vKvUly + vIdxUly;
        cpBytesBwdLayer = (bGrad / Math.max(1e-6, bComm)) * cpBytesFwdLayer;
        cpRawFwdLayerMs = 2.0 * (cpLink.alpha_a2a_us / 1e3) + cpBytesFwdLayer / (cpLink.bw_eff_a2a_gbs * 1e6);
        cpRawBwdLayerMs = 2.0 * (cpLink.alpha_a2a_us / 1e3) + cpBytesBwdLayer / (cpLink.bw_eff_a2a_gbs * 1e6);
        // Blocking All-to-All: 0% overlap
        cpExposedFwdLayerMs = cpRawFwdLayerMs;
        cpExposedBwdLayerMs = cpRawBwdLayerMs;
        rHideFwd = 0.0;
        rHideBwd = 0.0;
        rHideTrain = 0.0;
      } else if (scheme === 'usp') {
        // 2D hybrid: intra-node Ulysses (cpU, blocking) x inter-node ZigZag Ring (cpR, overlapped)
        var intraLink = (cpU > 1)
          ? ((fabricMode === 'pcie_only' || (!effectiveHasScaleUp && fabricMode !== 'scale_up'))
            ? resolveInterconnectProfile(hw, false, cpU)
            : ((tp * cpU > suDomain && fabricMode === 'auto') ? resolveScaleOutProfile(hw, cfg, cpU) : resolveInterconnectProfile(hw, true, cpU)))
          : uspIntraLink;
        var interLink = (cpR > 1)
          ? ((fabricMode === 'scale_up')
            ? resolveInterconnectProfile(hw, true, cpR)
            : ((fabricMode === 'pcie_only')
              ? resolveInterconnectProfile(hw, false, cpR)
              : ((fabricMode === 'scale_out_rdma' || crossesScaleUp) ? resolveScaleOutProfile(hw, cfg, cpR) : resolveInterconnectProfile(hw, effectiveHasScaleUp, cpR))))
          : uspInterLink;

        var vIntraFwd = 0.0, vIntraBwd = 0.0, tIntraFwd = 0.0, tIntraBwd = 0.0;
        if (cpU > 1) {
          var fracUu = (cpU - 1.0) / cpU;
          var sKvUspIntra = (ctx.isLatentMode && cfg.d_k_train)
            ? (hQLoc * (ctx.d_k_bwd + ctx.d_v_bwd) * bComm)
            : (kvDupUlysses * sKvGlobalTok);
          vIntraFwd = fracUu * cfg.B * nLoc * (hQLoc * (ctx.d_k_bwd + ctx.d_v_bwd) * bComm + sKvUspIntra);
          if (ctx.idxActive && idxWeight > 0) {
            var dupIdxUsp = ulyIdxAlloc ? ulyIdxAlloc.kv_dup_ulysses : cpU;
            vIntraFwd += fracUu * cfg.B * nLoc * (tpIdxAlloc.q_max * cfg.d_I * 2.0 * idxWeight + dupIdxUsp * sIdxTok);
          }
          vIntraBwd = (bGrad / Math.max(1e-6, bComm)) * vIntraFwd;
          tIntraFwd = 2.0 * (intraLink.alpha_a2a_us / 1e3) + vIntraFwd / (intraLink.bw_eff_a2a_gbs * 1e6);
          tIntraBwd = 2.0 * (intraLink.alpha_a2a_us / 1e3) + vIntraBwd / (intraLink.bw_eff_a2a_gbs * 1e6);
        }

        var vInterFwd = 0.0, vInterBwd = 0.0, tInterFwd = 0.0, tInterBwd = 0.0;
        var tInterExpFwd = 0.0, tInterExpBwd = 0.0;
        if (cpR > 1) {
          var fracUr = (cpR - 1.0) / cpR;
          // Key GQA vs MQA divergence: kvDupUlysses/cpU = 1/cpU for MHA/GQA (8x IB cut), 1.0 for H_kv=1 (0% IB cut!)
          var interKvRatio = kvDupUlysses / Math.max(1, cpU);
          vInterFwd = fracUr * cfg.B * cfg.N * interKvRatio * (sKvGlobalTok + sIdxTok);
          if (cfg.swa_enabled) {
            var haloUsp = Math.min(Math.max(0, cfg.N - cfg.N / cpR), Math.max(0, cfg.swa_window - 1));
            vInterFwd = swaRatio * (cfg.B * haloUsp * interKvRatio * sKvRawTok) + fullRatio * vInterFwd;
          }
          vInterBwd = ringBwdMult * vInterFwd;
          tInterFwd = (cpR - 1.0) * (interLink.alpha_p2p_us / 1e3) + vInterFwd / (interLink.bw_eff_gbs * 1e6);
          tInterBwd = (cpR - 1.0) * (interLink.alpha_p2p_us / 1e3) + vInterBwd / (interLink.bw_eff_gbs * 1e6);
          var stCompUF = tFwdLayerMs / cpR;
          var stCompUB = tBwdLayerMs / cpR;
          var stCommUF = tInterFwd / (cpR - 1.0);
          var stCommUB = tInterBwd / (cpR - 1.0);
          tInterExpFwd = (cpR - 1.0) * Math.max(0.0, stCommUF - stCompUF);
          tInterExpBwd = (cpR - 1.0) * Math.max(0.0, stCommUB - stCompUB);
          rHideFwd = (stCommUF > 1e-12) ? (stCompUF / stCommUF) : 999.0;
          rHideBwd = (stCommUB > 1e-12) ? (stCompUB / stCommUB) : 999.0;
          rHideTrain = Math.min(rHideFwd, rHideBwd);
        } else {
          rHideFwd = 0.0;
          rHideBwd = 0.0;
          rHideTrain = 0.0;
        }
        cpBytesFwdLayer = vIntraFwd + vInterFwd;
        cpBytesBwdLayer = vIntraBwd + vInterBwd;
        cpRawFwdLayerMs = tIntraFwd + tInterFwd;
        cpRawBwdLayerMs = tIntraBwd + tInterBwd;
        cpExposedFwdLayerMs = tIntraFwd + tInterExpFwd;
        cpExposedBwdLayerMs = tIntraBwd + tInterExpBwd;
        uspBreakdown = {
          cp_u: cpU,
          cp_r: cpR,
          kv_dup_usp: kvDupUlysses,
          inter_ring_kv_scale: kvDupUlysses / Math.max(1, cpU),
          intra_link_label: intraLink.link_label,
          inter_link_label: interLink.link_label,
          intra_bytes_fb_mb: (vIntraFwd + vIntraBwd) / 1e6,
          inter_bytes_fb_mb: (vInterFwd + vInterBwd) / 1e6,
          intra_exposed_ms: L_tr * (tIntraFwd + tIntraBwd),
          inter_exposed_ms: L_tr * (tInterExpFwd + tInterExpBwd)
        };
      } else if (scheme === 'sparse_dispatch') {
        // MagiSparse CP (MSA2 Sec 4.3, Figs 14-18; M4 Sec 3.2.3 Fig 10):
        // Varlen causal clipping on BOTH Main KV AND Indexer K (0.313 packed / 0.50 single-doc)
        // + Hierarchical 2-stage (-77.2% mean -> 0.228x) / 3-stage (-85.3% peak NIC -> 0.147x) when crossing domain
        // + Cross-branch overlap (Idx K || Main QKV, Main KV || Idx score+TopK) + KL backward prefetch overlap
        var fPrunePacked = cfg.causal ? 0.313 : 1.0;
        var fPruneSingleDoc = cfg.causal ? 0.50 : 1.0;
        var hierActive = Boolean(crossesScaleUp || fabricMode === 'scale_out_rdma');
        var fHier2Stage = 0.228;
        var fHier3Stage = 0.147;
        fSparseEff = hierActive
          ? (cfg.causal ? fHier3Stage : fHier2Stage)
          : (cfg.sparse_enabled ? fPrunePacked : fPruneSingleDoc);

        var fracSp = (cp - 1.0) / cp;
        var vMainSpFwd = fracSp * cfg.B * cfg.N * sKvGlobalTok * fSparseEff;
        var vIdxSpFwd = fracSp * cfg.B * cfg.N * sIdxTok * fSparseEff;
        if (cfg.swa_enabled) {
          var vSwaSp = cfg.B * swaHaloToks * sKvRawTok;
          vMainSpFwd = swaRatio * vSwaSp + fullRatio * vMainSpFwd;
        }
        cpBytesFwdLayer = vMainSpFwd + vIdxSpFwd;
        cpBytesBwdLayer = ringBwdMult * cpBytesFwdLayer;

        var spLat = Math.max(1.0, Math.min(cp - 1, 4)) * (cpLink.alpha_p2p_us / 1e3);
        var tMainSpFwd = spLat + vMainSpFwd / (cpLink.bw_eff_gbs * 1e6);
        var tIdxSpFwd = (vIdxSpFwd > 0) ? ((cpLink.alpha_p2p_us / 1e3) + vIdxSpFwd / (cpLink.bw_eff_gbs * 1e6)) : 0.0;
        var tSpBwd = spLat + cpBytesBwdLayer / (cpLink.bw_eff_gbs * 1e6);
        // Intra-node DMA fan-out / pre-striping cost when 3-stage hierarchical active
        var tIntraDmaMs = 0.0;
        if (hierActive && effectiveHasScaleUp) {
          var dmaLink = resolveInterconnectProfile(hw, true, Math.min(suDomain, cp));
          var vIntraDma = fracSp * cfg.B * cfg.N * (sKvGlobalTok + sIdxTok) * fPrunePacked * 0.25;
          tIntraDmaMs = (dmaLink.alpha_p2p_us / 1e3) + vIntraDma / (dmaLink.bw_eff_gbs * 1e6);
        }
        cpRawFwdLayerMs = tMainSpFwd + tIdxSpFwd + tIntraDmaMs;
        cpRawBwdLayerMs = tSpBwd + ringBwdMult * tIntraDmaMs;

        // Cross-branch overlap: Main KV overlaps Main comp + Idx score+TopK; Idx K overlaps Main QKV proj (~0.5*Main)
        var hideWinMainF = tFwdMainLayerMs + tFwdIdxLayerMs;
        var hideWinIdxF = 0.5 * tFwdMainLayerMs + tFwdIdxLayerMs;
        var klPrefetchBonus = (cfg.kl_bwd_enabled && ctx.idxActive) ? 1.35 : 1.0;
        var hideWinBwd = tBwdLayerMs * klPrefetchBonus;

        cpExposedFwdLayerMs = Math.max(0.0, tMainSpFwd - hideWinMainF) + Math.max(0.0, tIdxSpFwd - hideWinIdxF) + Math.max(0.0, tIntraDmaMs - 0.5 * tFwdLayerMs);
        cpExposedBwdLayerMs = Math.max(0.0, cpRawBwdLayerMs - hideWinBwd);
        rHideFwd = (cpRawFwdLayerMs > 1e-12) ? ((tFwdLayerMs + (ctx.idxActive ? 0.5 * tFwdMainLayerMs : 0.0)) / cpRawFwdLayerMs) : 999.0;
        rHideBwd = (cpRawBwdLayerMs > 1e-12) ? (hideWinBwd / cpRawBwdLayerMs) : 999.0;
        rHideTrain = Math.min(rHideFwd, rHideBwd);

        magisparseDetail = {
          f_prune_packed: fPrunePacked,
          f_prune_single_doc: fPruneSingleDoc,
          f_hier_2stage_mean: fHier2Stage,
          f_hier_3stage_peak: fHier3Stage,
          f_effective: fSparseEff,
          hier_active: hierActive,
          idx_clipped: true,
          cross_branch_overlap: true,
          kl_bwd_prefetch_overlap: Boolean(cfg.kl_bwd_enabled && ctx.idxActive)
        };
      } else {
        // topk_union (MSA2 Figs 16-17): 0.204x at N>=512K, saturating to >0.95x when N<100K!
        var fTopk = 1.0;
        if (!cfg.sparse_enabled) {
          fTopk = 1.0;
          topkUnionSaturated = true;
        } else if (cfg.N < 102400) {
          fTopk = 0.96;
          topkUnionSaturated = true;
        } else if (cfg.N >= 524288) {
          fTopk = 0.204;
          topkUnionSaturated = false;
        } else {
          var tLogU = (Math.log2(cfg.N) - Math.log2(102400)) / (Math.log2(524288) - Math.log2(102400));
          fTopk = 0.96 - clamp(tLogU, 0.0, 1.0) * (0.96 - 0.204);
          topkUnionSaturated = (fTopk >= 0.85);
        }
        fSparseEff = fTopk;
        var fracTu = (cp - 1.0) / cp;
        var vTuMain = fracTu * cfg.B * cfg.N * sKvGlobalTok * fTopk;
        var vTuIdx = fracTu * cfg.B * cfg.N * sIdxTok * (cfg.causal ? 0.313 : 1.0);
        cpBytesFwdLayer = vTuMain + vTuIdx;
        cpBytesBwdLayer = ringBwdMult * cpBytesFwdLayer;
        // Device-initiated per-layer metadata union overhead (+0.015 ms + alpha_a2a)
        var devMetaMs = 0.015 + (cpLink.alpha_a2a_us / 1e3);
        cpRawFwdLayerMs = devMetaMs + cpBytesFwdLayer / (cpLink.bw_eff_gbs * 1e6);
        cpRawBwdLayerMs = devMetaMs + cpBytesBwdLayer / (cpLink.bw_eff_gbs * 1e6);
        cpExposedFwdLayerMs = Math.max(devMetaMs, cpRawFwdLayerMs - tFwdLayerMs);
        cpExposedBwdLayerMs = Math.max(devMetaMs, cpRawBwdLayerMs - tBwdLayerMs);
        rHideFwd = (cpRawFwdLayerMs > 1e-12) ? (tFwdLayerMs / cpRawFwdLayerMs) : 999.0;
        rHideBwd = (cpRawBwdLayerMs > 1e-12) ? (tBwdLayerMs / cpRawBwdLayerMs) : 999.0;
        rHideTrain = Math.min(rHideFwd, rHideBwd);
      }
    }

    var cpCommRawMs = L_tr * (cpRawFwdLayerMs + cpRawBwdLayerMs);
    var cpCommExposedFwdMs = L_tr * cpExposedFwdLayerMs;
    var cpCommExposedBwdMs = L_tr * cpExposedBwdLayerMs;
    var cpCommExposedMs = cpCommExposedFwdMs + cpCommExposedBwdMs;

    var tCommRawMs = tpCommRawMs + cpCommRawMs;
    var tCommExposedMs = tpCommExposedMs + cpCommExposedMs;
    var tTotalMs = tCompTotalMs + tCommExposedMs;
    var commOverheadPct = (tTotalMs > 1e-9) ? (tCommExposedMs / tTotalMs) * 100.0 : 0.0;
    var trainNetSpeedup = (tTotalMs > 1e-9) ? (tComp1xMs / tTotalMs) : 1.0;
    var scalingEfficiencyPct = (world > 0) ? (trainNetSpeedup / world) * 100.0 : 100.0;

    // Training activation memory per GPU (GiB): SP shards input/residual by 1/tp; CP shards seq by 1/cp.
    // With recompute_p=true (FlashAttention selective checkpointing), only 1 active layer holds full QKV/O
    // while checkpointed layers retain compact input+residual hidden states (2 * d_model * actTpShard).
    var actTpShard = spEnabled ? (1.0 / tp) : 1.0;
    var actCheckpointLayerBytes = 2.0 * cfg.B * nLoc * dModel * bComm * actTpShard;
    var actAttnQkvLayerBytes = cfg.B * nLoc * (hQLoc * (ctx.d_k_bwd + ctx.d_v_bwd) * bComm + hKvLoc * dKvTrainComm * bComm + hQLoc * 4.0);
    var actQkvStoredLayers = cfg.recompute_p ? 1 : L_tr;
    var actMemPerGpuGib =
      ((L_tr * actCheckpointLayerBytes + actQkvStoredLayers * actAttnQkvLayerBytes) / GIB) +
      (ctx.oBufActiveGib / Math.max(1, cp)) +
      (ctx.pSavedModelTotalGib * (tpQRatio / Math.max(1, cp)));

    var vramCapGib = hw.vram_gb * 0.85;
    var feasibleStatus = 'pass';
    var feasibleLabel = (world === 1) ? '单卡基线' : '高效可行';
    var notes = [];

    if (!headFeasible) {
      feasibleStatus = 'fail';
      feasibleLabel = '不可行 (头数不足)';
      notes.push(headFailReason);
    } else if (actMemPerGpuGib > vramCapGib) {
      feasibleStatus = 'fail';
      feasibleLabel = '激活显存超限';
      notes.push('单卡激活显存 ' + actMemPerGpuGib.toFixed(1) + ' GiB 超出 85% 显存上限 (' + vramCapGib.toFixed(1) + ' GiB), 建议开启 SP/重计算或增大 CP');
    } else if (world > 1 && commOverheadPct > 55.0) {
      feasibleStatus = 'fail';
      feasibleLabel = '通信墙失速';
      notes.push('暴露通信占比达 ' + commOverheadPct.toFixed(1) + '% (>55%), 扩展效率仅 ' + scalingEfficiencyPct.toFixed(1) + '%');
    } else {
      if (world > 1 && (commOverheadPct > 25.0 || scalingEfficiencyPct < 55.0)) {
        feasibleStatus = 'warn';
        notes.push('暴露通信占比 ' + commOverheadPct.toFixed(1) + '% (扩展效率 ' + scalingEfficiencyPct.toFixed(1) + '%)');
      }
      if (causalLoadImbalanceX > 1.05) {
        feasibleStatus = 'warn';
        notes.push('朴素 Ring 存在 ' + causalLoadImbalanceX.toFixed(2) + 'x 因果负载失衡, 建议改用 ZigZag Ring');
      }
      if ((scheme === 'ulysses' || scheme === 'usp') && cpU > 1 && kvDupUlysses > 1.01) {
        feasibleStatus = 'warn';
        notes.push('H_kv=' + cfg.H_kv + ' 触发 ' + kvDupUlysses.toFixed(0) + 'x Ulysses KV 复制 (反 Ulysses 架构, 建议改用 Latent/Shared-KV Ring 或 MagiSparse CP)');
      }
      if (scheme === 'topk_union' && topkUnionSaturated) {
        feasibleStatus = 'warn';
        notes.push('N=' + formatContextLabel(cfg.N) + ' < 100K 时 TopK-Union 块并集饱和至 >95% 全量通信 (MSA2 Fig 16), 建议改用 MagiSparse 因果剪枝');
      }
      if (rHideTrain !== null && cp > 1 && scheme !== 'ulysses' && rHideTrain < 1.0) {
        if (feasibleStatus === 'pass') feasibleStatus = 'warn';
        notes.push('训练 CP 掩盖不足 (R_hide_fwd=' + (rHideFwd !== null ? rHideFwd.toFixed(2) : '0') + ', R_hide_bwd=' + (rHideBwd !== null ? rHideBwd.toFixed(2) : '0') + ')');
      }
      if (tp > 1 && !spEnabled) {
        if (feasibleStatus === 'pass') feasibleStatus = 'warn';
        notes.push('未开启 Megatron SP, 残差/LayerNorm 激活未按 1/TP 切分且无法重叠 GEMM-RS');
      }
      if (tp > 1 && kvDupMain > 1.01) {
        if (feasibleStatus === 'pass') feasibleStatus = 'warn';
        notes.push('TP=' + tp + ' 触发 ' + kvDupMain.toFixed(1) + 'x KV 复制');
      }
      if (crossesScaleUp && fabricMode === 'auto') {
        notes.push('world=' + world + ' 跨越 ' + suDomain + ' 卡 Scale-Up 域, CP 溢出至 ' + cpLink.link_label);
      }
      if (feasibleStatus === 'warn') {
        feasibleLabel = '受限 / 需调优';
      }
    }

    var activeFabricLabel = (cp > 1)
      ? ((scheme === 'usp' && uspBreakdown && cpU > 1 && cpR > 1)
        ? (uspBreakdown.intra_link_label + ' + ' + uspBreakdown.inter_link_label)
        : cpLink.link_label)
      : tpLink.link_label;

    var verdictNote = (notes.length > 0)
      ? notes.join('; ') + '.'
      : (world === 1
        ? ('单卡训练基线: Fwd+Bwd ' + tCompTotalMs.toFixed(1) + ' ms, 激活显存 ' + actMemPerGpuGib.toFixed(2) + ' GiB.')
        : ('净加速 ' + trainNetSpeedup.toFixed(2) + 'x (扩展效率 ' + scalingEfficiencyPct.toFixed(1) + '%), 暴露通信 ' + commOverheadPct.toFixed(1) + '%, 单卡激活 ' + actMemPerGpuGib.toFixed(2) + ' GiB.'));

    return {
      tp: tp,
      cp: cp,
      world_size: world,
      cp_scheme: scheme,
      fabric_mode: fabricMode,
      sp_enabled: spEnabled,
      usp_u: cpU,
      usp_r: cpR,
      crosses_scale_up_domain: crossesScaleUp,
      link_label: activeFabricLabel,
      tp_link_label: tpLink.link_label,
      cp_link_label: cpLink.link_label,
      bw_eff_gbs: (cp > 1) ? cpLink.bw_eff_gbs : tpLink.bw_eff_gbs,
      head_feasible: headFeasible,
      ulysses_idx_head_short: ulyIdxHeadShort,
      kv_dup_main: kvDupMain,
      kv_dup_ulysses: kvDupUlysses,
      causal_load_imbalance_x: causalLoadImbalanceX,
      t_fwd_local_ms: tFwdLocalMs,
      t_bwd_local_ms: tBwdLocalMs,
      t_comp_total_ms: tCompTotalMs,
      tp_comm_bytes_layer: tpCommBytesLayer,
      tp_comm_bytes_full_layer: tpCommBytesFullLayer,
      tp_comm_fwd_ms: tpCommFwdMs,
      tp_comm_bwd_ms: tpCommBwdMs,
      tp_comm_exposed_ms: tpCommExposedMs,
      cp_comm_bytes_fwd_layer: cpBytesFwdLayer,
      cp_comm_bytes_bwd_layer: cpBytesBwdLayer,
      cp_comm_bytes_layer: cpBytesFwdLayer + cpBytesBwdLayer,
      t_exposed_fwd_ms: tpCommFwdMs + cpCommExposedFwdMs,
      t_exposed_bwd_ms: tpCommBwdMs + cpCommExposedBwdMs,
      r_hide_fwd: rHideFwd,
      r_hide_bwd: rHideBwd,
      r_hide_train: rHideTrain,
      swa_halo_hops: swaHaloHops,
      f_sparse_eff: fSparseEff,
      topk_union_saturated: topkUnionSaturated,
      magisparse_detail: magisparseDetail,
      usp_breakdown: uspBreakdown,
      t_comm_raw_ms: tCommRawMs,
      t_comm_exposed_ms: tCommExposedMs,
      t_total_ms: tTotalMs,
      comm_overhead_pct: commOverheadPct,
      train_net_speedup: trainNetSpeedup,
      scaling_efficiency_pct: scalingEfficiencyPct,
      act_mem_per_gpu_gib: actMemPerGpuGib,
      feasible_status: feasibleStatus,
      feasible_label: feasibleLabel,
      verdict_note: verdictNote
    };
  }

  function buildTrainingParallelSuite(ctx) {
    var cfg = ctx.cfg;
    var hw = ctx.hw;
    var world = cfg.train_tp_size * cfg.train_cp_size;
    var pRef = (world > 1) ? world : 8;
    var evalTp = (world > 1) ? cfg.train_tp_size : 1;
    var evalCp = (world > 1) ? cfg.train_cp_size : 8;
    var suDomain = Math.max(1, hw.scale_up_domain_size);
    var scaleOutProfile = resolveScaleOutProfile(hw, cfg, Math.max(2, evalCp));

    var active = evaluateTrainingParallelPoint(
      ctx, cfg.train_tp_size, cfg.train_cp_size, cfg.train_cp_scheme, 'auto', cfg.train_usp_ulysses, cfg.train_sp_enabled
    );
    var evalPoint = (world > 1)
      ? active
      : evaluateTrainingParallelPoint(ctx, evalTp, evalCp, cfg.train_cp_scheme, 'auto', cfg.train_usp_ulysses, cfg.train_sp_enabled);

    var fabricCompare = {
      scale_up: evaluateTrainingParallelPoint(ctx, evalTp, evalCp, cfg.train_cp_scheme, 'scale_up', cfg.train_usp_ulysses, cfg.train_sp_enabled),
      scale_out_rdma: evaluateTrainingParallelPoint(ctx, evalTp, evalCp, cfg.train_cp_scheme, 'scale_out_rdma', cfg.train_usp_ulysses, cfg.train_sp_enabled),
      pcie_only: evaluateTrainingParallelPoint(ctx, evalTp, evalCp, cfg.train_cp_scheme, 'pcie_only', cfg.train_usp_ulysses, cfg.train_sp_enabled)
    };

    // Build clean strategy matrix across all protocols & fabrics
    var tpOnlyDeg = Math.min(pRef, 16);
    var hybTp = (pRef >= 8) ? 2 : ((pRef >= 4) ? 2 : 1);
    if (cfg.H_kv >= 4 && pRef >= 8) hybTp = Math.min(4, pRef / 2);
    var hybCp = Math.max(1, Math.floor(pRef / hybTp));
    var hybScheme = cfg.sparse_enabled ? 'sparse_dispatch' : 'zigzag_ring';

    var rowSpecs = [
      { id: 'single_1x', label: 'Single (1x 训练基线)', tp: 1, cp: 1, cp_scheme: 'zigzag_ring', sp: true },
      { id: 'tp_sp', label: 'TP=' + tpOnlyDeg + ' + Megatron SP', tp: tpOnlyDeg, cp: 1, cp_scheme: 'zigzag_ring', sp: true },
      { id: 'cp_ring', label: 'CP-Ring=' + pRef + ' (朴素环)', tp: 1, cp: pRef, cp_scheme: 'ring', sp: true },
      { id: 'cp_zigzag', label: 'CP-ZigZag=' + pRef + ' (均衡因果环)', tp: 1, cp: pRef, cp_scheme: 'zigzag_ring', sp: true },
      { id: 'cp_ulysses', label: 'CP-Ulysses=' + pRef + ' (A2A)', tp: 1, cp: pRef, cp_scheme: 'ulysses', sp: true },
      { id: 'cp_usp', label: 'CP-USP=' + pRef + ' (2D Ulysses x Ring)', tp: 1, cp: pRef, cp_scheme: 'usp', sp: true },
      { id: 'cp_sparse_dispatch', label: 'CP-MagiSparse=' + pRef + ' (因果剪枝+分层)', tp: 1, cp: pRef, cp_scheme: 'sparse_dispatch', sp: true },
      { id: 'cp_topk_union', label: 'CP-TopK-Union=' + pRef + ' (块并集)', tp: 1, cp: pRef, cp_scheme: 'topk_union', sp: true }
    ];
    if (hybTp > 1 && hybCp > 1 && hybTp * hybCp === pRef) {
      rowSpecs.push({
        id: 'hybrid_tp_cp',
        label: 'Hybrid TP=' + hybTp + ' x CP=' + hybCp + ' (' + (hybScheme === 'sparse_dispatch' ? 'MagiSparse' : 'ZigZag') + ')',
        tp: hybTp,
        cp: hybCp,
        cp_scheme: hybScheme,
        sp: true
      });
    }

    var strategyMatrix = [];
    for (var i = 0; i < rowSpecs.length; i++) {
      var sp = rowSpecs[i];
      var ptAuto = evaluateTrainingParallelPoint(ctx, sp.tp, sp.cp, sp.cp_scheme, 'auto', cfg.train_usp_ulysses, sp.sp);
      var ptSu = evaluateTrainingParallelPoint(ctx, sp.tp, sp.cp, sp.cp_scheme, 'scale_up', cfg.train_usp_ulysses, sp.sp);
      var ptSo = evaluateTrainingParallelPoint(ctx, sp.tp, sp.cp, sp.cp_scheme, 'scale_out_rdma', cfg.train_usp_ulysses, sp.sp);
      var ptPcie = evaluateTrainingParallelPoint(ctx, sp.tp, sp.cp, sp.cp_scheme, 'pcie_only', cfg.train_usp_ulysses, sp.sp);
      strategyMatrix.push({
        id: sp.id,
        label: sp.label,
        tp: sp.tp,
        cp: sp.cp,
        cp_scheme: sp.cp_scheme,
        sp_enabled: sp.sp,
        active: ptAuto,
        scale_up: ptSu,
        scale_out_rdma: ptSo,
        pcie_only: ptPcie
      });
    }

    var pickTrainRec = function (fieldKey) {
      var bestRow = null;
      var bestScore = -1e12;
      for (var ri = 0; ri < strategyMatrix.length; ri++) {
        var row = strategyMatrix[ri];
        var pt = row[fieldKey];
        if (!pt || pt.feasible_status === 'fail') continue;
        // Skip single_1x unless nothing multi-GPU is feasible
        var isMulti = (row.tp * row.cp > 1);
        var stBonus = (pt.feasible_status === 'pass') ? 1000.0 : 250.0;
        var multiBonus = isMulti ? 100.0 : 0.0;
        var sc = stBonus + multiBonus + pt.train_net_speedup * 40.0 - pt.comm_overhead_pct * 1.5 - (pt.kv_dup_main - 1.0) * 15.0;
        if (!bestRow || sc > bestScore + 1e-9) {
          bestScore = sc;
          bestRow = row;
        }
      }
      if (!bestRow) {
        // Fallback: pick lowest-activation, highest-speedup head-feasible candidate if all exceed 1-node VRAM
        for (var fi = 0; fi < strategyMatrix.length; fi++) {
          var fRow = strategyMatrix[fi];
          var fPt = fRow[fieldKey];
          if (!fPt || !fPt.head_feasible) continue;
          var fSc = fPt.train_net_speedup * 40.0 - fPt.act_mem_per_gpu_gib * 2.0 - fPt.comm_overhead_pct;
          if (!bestRow || fSc > bestScore + 1e-9) {
            bestScore = fSc;
            bestRow = fRow;
          }
        }
        if (!bestRow) bestRow = strategyMatrix[0];
      }
      var bPt = bestRow[fieldKey];
      return {
        feasible: bPt.feasible_status !== 'fail',
        id: bestRow.id,
        label: bestRow.label,
        tp: bestRow.tp,
        cp: bestRow.cp,
        cp_scheme: bestRow.cp_scheme,
        status: bPt.feasible_status,
        train_net_speedup: bPt.train_net_speedup,
        comm_overhead_pct: bPt.comm_overhead_pct,
        scaling_efficiency_pct: bPt.scaling_efficiency_pct,
        reason: bestRow.label + ': 净加速 ' + bPt.train_net_speedup.toFixed(2) + 'x, 暴露通信 ' + bPt.comm_overhead_pct.toFixed(1) + '%, 效率 ' + bPt.scaling_efficiency_pct.toFixed(1) + '% (' + bPt.feasible_label + ').'
      };
    };

    return {
      tp_size: cfg.train_tp_size,
      cp_size: cfg.train_cp_size,
      world_size: world,
      p_ref: pRef,
      eval_tp: evalTp,
      eval_cp: evalCp,
      cp_scheme: cfg.train_cp_scheme,
      usp_u: evalPoint.usp_u,
      usp_r: evalPoint.usp_r,
      sp_enabled: cfg.train_sp_enabled,
      crosses_scale_up_domain: (evalTp * evalCp > suDomain),
      active_crosses_scale_up_domain: (world > suDomain),
      scale_up_domain_size: suDomain,
      fabric_label: evalPoint.link_label,
      scale_out_profile: scaleOutProfile,
      active: active,
      eval_point: evalPoint,
      fabric_compare: fabricCompare,
      strategy_matrix: strategyMatrix,
      recommended_strategy: {
        active: pickTrainRec('active'),
        scale_up: pickTrainRec('scale_up'),
        scale_out: pickTrainRec('scale_out_rdma'),
        pcie_only: pickTrainRec('pcie_only')
      }
    };
  }

  /**
   * Evaluate Prefill-Decode (PD) Disaggregation KV-Transfer, MSA2 App A Eq 28 Prefix-Cache BW Law,
   * MFlashKV Tail Warm-Up (<= 512 MiB), and DP-Attention / AFD EP16 summary.
   */
  function evaluatePdDisagg(ctx, parActive) {
    var cfg = ctx.cfg;
    var hw = ctx.hw;
    var kvGibReq = Math.max(0.0, ctx.kvGibFullSingle);
    var kvBytesReq = kvGibReq * GIB;
    var kvBytesPerTok = kvBytesReq / Math.max(1, cfg.N);
    var kvMbReq = kvBytesReq / 1e6;
    var kvMibReq = kvBytesReq / MIB;
    var kvGbBatch = (kvBytesReq * cfg.B) / 1e9;

    var suLink = resolveInterconnectProfile(hw, true, 2);
    var soLink = resolveScaleOutProfile(hw, cfg, 2);
    var pcieLink = resolveInterconnectProfile(hw, false, 2);

    var tXferSuMs = (suLink.alpha_p2p_us / 1e3) + kvBytesReq / (suLink.bw_eff_gbs * 1e6);
    var tXferRdmaMs = (soLink.alpha_p2p_base_us / 1e3) + kvBytesReq / (soLink.bw_eff_gbs * 1e6);
    var tXferRdma400Ms = (5.0 / 1e3) + kvBytesReq / (40.0 * 1e6);
    var tXferRdma800Ms = (3.5 / 1e3) + kvBytesReq / (80.0 * 1e6);
    var tXferPcieMs = (pcieLink.alpha_p2p_us / 1e3) + kvBytesReq / (pcieLink.bw_eff_gbs * 1e6);

    var isMulti = (cfg.tp_size * cfg.cp_size > 1);
    var ttftPrefillMs = isMulti ? parActive.pre_total_ms : ctx.preTTotalEffMs;
    var xferToTtftRdmaPct = (ttftPrefillMs > 1e-9) ? (tXferRdmaMs / ttftPrefillMs) * 100.0 : 0.0;
    var xferToTtftSuPct = (ttftPrefillMs > 1e-9) ? (tXferSuMs / ttftPrefillMs) * 100.0 : 0.0;

    var lEff = Math.max(1, ctx.L_pre);
    var pipeHideBudgetMs = ((lEff - 1.0) / lEff) * ttftPrefillMs;
    var tExposedPipeRdmaMs = Math.max(0.0, tXferRdmaMs - pipeHideBudgetMs);
    var tExposedPipeSuMs = Math.max(0.0, tXferSuMs - pipeHideBudgetMs);

    // MSA2 App A Eq 28 Prefix-Cache Read-BW Constraint: b_p(h) = (h / (1-h)) * mu_p * s_tok <= B_io
    var muPTokS = (ttftPrefillMs > 1e-9) ? (cfg.N / (ttftPrefillMs * 1e-3)) : 0.0;
    var baseBwGbs = (muPTokS * kvBytesPerTok) / 1e9;
    var bwH50 = (0.50 / 0.50) * baseBwGbs;
    var bwH80 = (0.80 / 0.20) * baseBwGbs;
    var bwH90 = (0.90 / 0.10) * baseBwGbs;
    var hMaxRdma = (baseBwGbs > 1e-9) ? (soLink.bw_eff_gbs / (soLink.bw_eff_gbs + baseBwGbs)) : 0.999;

    // MFlashKV Tail Warm-Up (<= 512 MiB/req capped at 2048 blocks/L when SSD offload active, else full KV)
    var mflashkvTailMib = kvMibReq;
    if (ctx.ssdOffloadActive) {
      var blocksCapLayer = Math.min(2048, Math.ceil(cfg.N / Math.max(1, cfg.B_k)));
      var tailEstMib = (ctx.L_kv_physical_sources * blocksCapLayer * ctx.blockBytes) / MIB;
      mflashkvTailMib = Math.min(512.0, kvMibReq, Math.max(0.01, tailEstMib));
    }
    var mflashkvTailRdmaMs = (soLink.alpha_p2p_base_us / 1e3) + (mflashkvTailMib * MIB) / (soLink.bw_eff_gbs * 1e6);

    // DP-Attention + AFD EP16 / INT8 Combine summary
    var dpAttnSummary = {
      enabled: Boolean(cfg.dp_attn_enabled),
      attn_tp_comm_us: 0.0,
      attn_kv_dup_x: 1.0,
      g_loc: ctx.G_dec,
      mma_util: ctx.decMmaUtil,
      fits_single_gpu_vram: (ctx.kvGibBin <= hw.vram_gb * 0.85),
      afd_note: 'DP-Attention (TP=1 Attention, 0 Attention TP comm, 1.0x KV) + AFD EP16 / INT8 Combine (M4 Sec 3.3.3)'
    };

    // Recommended P:D instance ratio based on Prefill TTFT vs 64-token Decode window
    var decStepMs = Math.max(0.05, isMulti ? parActive.dec_lookahead_model_ms : ctx.decTLookaheadCritMs);
    var pdRawRatio = ttftPrefillMs / Math.max(1.0, decStepMs * 64.0);
    var recRatio = '1:1';
    if (pdRawRatio >= 3.5) recRatio = '4:1';
    else if (pdRawRatio >= 2.2) recRatio = '3:1';
    else if (pdRawRatio >= 1.4) recRatio = '2:1';
    else if (pdRawRatio <= 0.35) recRatio = '1:4';
    else if (pdRawRatio <= 0.65) recRatio = '1:2';

    var effTransferMs = ctx.ssdOffloadActive ? mflashkvTailRdmaMs : tXferRdmaMs;
    var effExposedMs = ctx.ssdOffloadActive ? Math.max(0.0, mflashkvTailRdmaMs - pipeHideBudgetMs) : tExposedPipeRdmaMs;
    var feasibleStatus = 'pass';
    var verdictNote = '';
    if (!ctx.ssdOffloadActive && (tXferRdmaMs > 5000.0 || (tExposedPipeRdmaMs > 0.25 * ttftPrefillMs && tXferRdmaMs > 2000.0))) {
      feasibleStatus = 'fail';
      verdictNote = '单请求全量 KV 达 ' + kvGibReq.toFixed(2) + ' GiB, ' + soLink.proto + ' 传输需 ' + tXferRdmaMs.toFixed(0) + ' ms (逐层流水后仍暴露 ' + tExposedPipeRdmaMs.toFixed(0) + ' ms), 强烈建议启用 MLA/Shared-KV/CSA2 压缩或 MFlashKV 尾块预热 (<=512 MiB).';
    } else if (!ctx.ssdOffloadActive && (tXferRdmaMs > 1000.0 || tExposedPipeRdmaMs > 0.05 * ttftPrefillMs || xferToTtftRdmaPct > 25.0)) {
      feasibleStatus = 'warn';
      verdictNote = '单请求 KV ' + kvGibReq.toFixed(2) + ' GiB 经 ' + soLink.proto + ' 传输需 ' + tXferRdmaMs.toFixed(1) + ' ms (占 TTFT ' + xferToTtftRdmaPct.toFixed(1) + '%, 流水暴露 ' + tExposedPipeRdmaMs.toFixed(1) + ' ms), 建议开启逐层异步流式传输或升级 800G RDMA / NVL72 域内 PD.';
    } else {
      verdictNote = ctx.ssdOffloadActive
        ? ('MFlashKV 尾块热启动仅迁移 ' + mflashkvTailMib.toFixed(1) + ' MiB (' + mflashkvTailRdmaMs.toFixed(1) + ' ms @ ' + soLink.proto + ', 全量逻辑 KV ' + kvGibReq.toFixed(2) + ' GiB 驻留共享 SSD 池), 完美规避 PD 跨机传输墙.')
        : ('单请求 KV 仅 ' + kvGibReq.toFixed(2) + ' GiB, ' + soLink.proto + ' 传输 ' + tXferRdmaMs.toFixed(1) + ' ms (占 TTFT ' + xferToTtftRdmaPct.toFixed(1) + '%, 逐层流水暴露 ' + tExposedPipeRdmaMs.toFixed(1) + ' ms), 支持高吞吐 PD 分离 (建议 P:D=' + recRatio + ').');
    }

    return {
      enabled: Boolean(cfg.pd_disagg_enabled),
      kv_bytes_per_tok_model: kvBytesPerTok,
      kv_transfer_bytes_per_req: kvBytesReq,
      kv_transfer_mb_per_req: kvMbReq,
      kv_transfer_mib_per_req: kvMibReq,
      kv_transfer_gib_per_req: kvGibReq,
      kv_transfer_gb_batch: kvGbBatch,
      scale_out_proto: soLink.proto,
      scale_out_bw_eff_gbs: soLink.bw_eff_gbs,
      scale_up_bw_eff_gbs: suLink.bw_eff_gbs,
      t_xfer_scaleup_ms: tXferSuMs,
      t_xfer_rdma_ms: tXferRdmaMs,
      t_xfer_rdma_400g_ms: tXferRdma400Ms,
      t_xfer_rdma_800g_ms: tXferRdma800Ms,
      t_xfer_pcie_ms: tXferPcieMs,
      ttft_prefill_ms: ttftPrefillMs,
      xfer_to_ttft_rdma_pct: xferToTtftRdmaPct,
      xfer_to_ttft_scaleup_pct: xferToTtftSuPct,
      t_exposed_pipeline_rdma_ms: tExposedPipeRdmaMs,
      t_exposed_pipeline_scaleup_ms: tExposedPipeSuMs,
      effective_xfer_rdma_ms: effTransferMs,
      effective_exposed_rdma_ms: effExposedMs,
      prefix_cache_bw_gbs: {
        h50: bwH50,
        h80: bwH80,
        h90: bwH90,
        mu_p_tok_s: muPTokS,
        rdma_bw_gbs: soLink.bw_eff_gbs,
        h_max_rdma: hMaxRdma
      },
      mflashkv_tail_warmup_mib: mflashkvTailMib,
      mflashkv_tail_warmup_t_rdma_ms: mflashkvTailRdmaMs,
      dp_attn_summary: dpAttnSummary,
      recommended_p_to_d_ratio: recRatio,
      feasible_status: feasibleStatus,
      verdict_note: verdictNote
    };
  }

  /**
   * Build the 6 structured Communication Constraint Cards (result.comm_constraints).
   * Strictly separate from constraints_check (length 7 locked!).
   * All formula_latex and formula_live_latex are strictly KaTeX-safe (pure ASCII inside \text{}, zero NaN/Infinity).
   */
  function buildCommConstraints(ctx, parSuite, trainPar, pdDisagg) {
    var cfg = ctx.cfg;
    var hw = ctx.hw;
    var parActive = parSuite.inference_parallel.active;
    var tpPairSu = parSuite.scale_up_compare.tp_pair.with_scale_up;
    var cpPairSu = parSuite.scale_up_compare.cp_pair.with_scale_up;
    var trainEval = trainPar.eval_point;
    var trainRefTp = Math.max(cfg.tp_size, cfg.train_tp_size, 1);
    var evalTpForCc1 = (trainRefTp > 1) ? trainRefTp : parSuite.inference_parallel.p_ref;
    var tpAllocCc1 = allocateHeadPlacement(cfg.H_q, cfg.H_kv, evalTpForCc1);
    var kvDupCc1 = tpAllocCc1.kv_dup_cluster;
    var gLocCc1 = tpAllocCc1.q_max / Math.max(1, tpAllocCc1.j_max);
    var gCollapseCc1 = ctx.G / Math.max(1e-6, gLocCc1);

    var cards = [];

    // CC1: TP KV Replication & G_loc Collapse
    var cc1ActiveTp = (cfg.tp_size > 1) ? cfg.tp_size : ((cfg.train_tp_size > 1) ? cfg.train_tp_size : 1);
    var cc1Status = 'pass';
    if (cc1ActiveTp > 1 && kvDupCc1 >= 4.0) cc1Status = 'fail';
    else if (kvDupCc1 > 1.01) cc1Status = (cc1ActiveTp > 1) ? 'warn' : 'warn';
    if (cfg.dp_attn_enabled && cfg.tp_size === 1 && cfg.train_tp_size === 1) cc1Status = 'pass';
    cards.push({
      id: 'cc1_tp_kv_dup',
      index: 1,
      name: '通信约束 1: TP KV 复制与 G_loc 坍缩墙',
      short_name: 'TP KV 复制墙',
      kicker: 'COMM 01 | TP KV REPLICATION',
      scope: 'Both',
      status: cc1Status,
      actual_str: 'TP=' + evalTpForCc1 + ': ' + kvDupCc1.toFixed(1) + 'x KV / G_loc=' + gLocCc1.toFixed(1),
      limit_str: 'TP <= H_kv (' + cfg.H_kv + ') -> 1.0x KV',
      margin_str: (kvDupCc1 <= 1.01) ? '零复制 (0% 冗余)' : ('+' + ((kvDupCc1 - 1.0) * 100).toFixed(0) + '% KV / AI 缩 ' + gCollapseCc1.toFixed(1) + 'x'),
      formula_latex: '\\mathrm{dup}_{\\mathrm{KV}} = \\frac{\\mathrm{TP}\\lceil H_{\\mathrm{kv}}/\\mathrm{TP}\\rceil}{H_{\\mathrm{kv}}}, \\quad G_{\\mathrm{loc}} = \\frac{H_q / \\mathrm{TP}}{\\lceil H_{\\mathrm{kv}}/\\mathrm{TP}\\rceil}',
      formula_live_latex: '\\mathrm{TP} = ' + texNumSafe(evalTpForCc1) + ', \\; H_{\\mathrm{kv}} = ' + texNumSafe(cfg.H_kv) + ' \\Rightarrow \\mathrm{dup}_{\\mathrm{KV}} = ' + texNumSafe(kvDupCc1, 1) + '\\times, \\; G_{\\mathrm{loc}} = ' + texNumSafe(gLocCc1, 1),
      bottleneck_cause: (kvDupCc1 > 1.01)
        ? ('H_kv=' + cfg.H_kv + ' 小于 TP=' + evalTpForCc1 + ', 强行张量切分导致集群 KV 复制 ' + kvDupCc1.toFixed(1) + 'x (+' + ((kvDupCc1 - 1.0) * 100).toFixed(0) + '%), 且单卡头共享比 G 从 ' + ctx.G.toFixed(0) + ' 坍缩至 ' + gLocCc1.toFixed(1) + ' (MMA 同步下降).')
        : ('H_kv=' + cfg.H_kv + ' >= TP=' + evalTpForCc1 + ', 张量切分无 KV 复制冗余且保持完整 G_loc=' + gLocCc1.toFixed(1) + '.'),
      recommendation: (cfg.H_kv === 1)
        ? '对 H_kv=1 (MLA/MSA2/CSA) 架构禁用重型 TP: 推理改用 DP-Attention + EP/AFD 或 CP Split-KV, 训练改用 PP+EP+Latent/MagiSparse CP.'
        : ('将 TP 严格限制在 TP <= ' + cfg.H_kv + ' 内, 超出部分交由 CP 切分序列长度 N.'),
      ref_doc: 'MSA2 Sec 4.3 / DeepSeek-V3 Sec 3.2 / M4 Sec 3.3.3'
    });

    // CC2: Ulysses / USP Head Divisibility & H_kv=1 Anti-Ulysses Wall
    var cpRefCc2 = Math.max(cfg.cp_size, cfg.train_cp_size, parSuite.inference_parallel.p_ref);
    var tpRefCc2 = Math.max(cfg.tp_size, cfg.train_tp_size, 1);
    var ulyAllocCc2 = allocateUlyssesHeadPlacement(cfg.H_q, cfg.H_kv, tpRefCc2, cpRefCc2);
    var hqMinCc2 = allocateHeadPlacement(cfg.H_q, cfg.H_kv, tpRefCc2).q_min;
    var ulyHeadOk = (hqMinCc2 >= cpRefCc2);
    var ulyKvDupCc2 = ulyAllocCc2.kv_dup_ulysses;
    var idxHeadCeiling = ctx.idxActive ? Math.floor(cfg.H_I / tpRefCc2) : null;
    var cc2Status = 'pass';
    if (!ulyHeadOk) cc2Status = 'fail';
    else if (ulyKvDupCc2 > 1.01 || (idxHeadCeiling !== null && idxHeadCeiling < cpRefCc2)) cc2Status = 'warn';
    cards.push({
      id: 'cc2_ulysses_heads',
      index: 2,
      name: '通信约束 2: Ulysses / USP 头整除与 MQA 反 Ulysses 墙',
      short_name: 'Ulysses 头数墙',
      kicker: 'COMM 02 | ULYSSES & USP HEADS',
      scope: 'Training',
      status: cc2Status,
      actual_str: 'H_q_loc=' + hqMinCc2 + ' vs CP=' + cpRefCc2 + ' (r_uly=' + ulyKvDupCc2.toFixed(1) + 'x)',
      limit_str: 'H_q_loc >= CP_u & r_uly = 1.0x',
      margin_str: !ulyHeadOk
        ? ('头数不足 (' + hqMinCc2 + ' < ' + cpRefCc2 + ')')
        : (ulyKvDupCc2 > 1.01 ? ('KV 复制 ' + ulyKvDupCc2.toFixed(0) + 'x (反 Ulysses)') : '零复制且头数充足'),
      formula_latex: 'H_{q,\\mathrm{loc}} \\ge \\mathrm{CP}_u, \\quad r_{\\mathrm{uly}} = \\frac{\\mathrm{CP}_u \\lceil H_{\\mathrm{kv},\\mathrm{loc}} / \\mathrm{CP}_u \\rceil}{H_{\\mathrm{kv},\\mathrm{loc}}}',
      formula_live_latex: 'H_{q,\\mathrm{loc}} = ' + texNumSafe(hqMinCc2) + (ulyHeadOk ? ' \\ge ' : ' < ') + texNumSafe(cpRefCc2) + ', \\quad r_{\\mathrm{uly}} = ' + texNumSafe(ulyKvDupCc2, 1) + '\\times' + (idxHeadCeiling !== null ? (', \\; H_{I,\\mathrm{loc}} = ' + texNumSafe(idxHeadCeiling)) : ''),
      bottleneck_cause: !ulyHeadOk
        ? ('每张 TP 卡最小查询头数 H_q_loc_min=' + hqMinCc2 + ' 小于 CP=' + cpRefCc2 + ', Ulysses All-to-All 存在空分片不可执行.')
        : (ulyKvDupCc2 > 1.01
          ? ('H_kv=' + cfg.H_kv + ' 触发 r_uly=' + ulyKvDupCc2.toFixed(0) + 'x KV 复制: Ulysses 不仅无法缩减 KV 通信, 还额外暴露巨量 Q/O 阻塞 All-to-All (且 USP 跨机 Ring 缩减归零).' + (idxHeadCeiling !== null && idxHeadCeiling < cpRefCc2 ? (' 索引头 H_I_loc=' + idxHeadCeiling + ' < CP=' + cpRefCc2 + ' 同步受限.') : ''))
          : ('H_q_loc=' + hqMinCc2 + ' >= CP=' + cpRefCc2 + ' 且 H_kv=' + cfg.H_kv + ' 满足零 KV 复制, 节点内 Ulysses / 跨机 USP 2D 混合可高效工作.')),
      recommendation: (cfg.H_kv === 1)
        ? 'MQA/MLA/MSA2/CSA (H_kv=1) 严禁使用纯 Ulysses 或 USP, 必须采用 Latent/Shared-KV ZigZag Ring 或 MagiSparse CP.'
        : 'MHA/GQA 在节点内用 Ulysses (CP_u <= min(8, H_kv)), 跨节点切换 USP 2D (CP_u x CP_r) 将跨机 Ring 带宽压低 CP_u 倍.',
      ref_doc: 'DeepSpeed-Ulysses Sec 3 / USP arXiv:2405.07719 / MSA2 Sec 4.3'
    });

    // CC3: Prefill & Training Ring Fwd/Bwd R_hide Overlap Wall
    var rPreHide = (cpPairSu.pre_ring_r_hide_step !== null) ? cpPairSu.pre_ring_r_hide_step : 999.0;
    var rTrainBwd = (trainEval.r_hide_bwd !== null) ? trainEval.r_hide_bwd : 0.0;
    var rTrainFwd = (trainEval.r_hide_fwd !== null) ? trainEval.r_hide_fwd : 0.0;
    var rTrainMin = (trainEval.r_hide_train !== null) ? trainEval.r_hide_train : 0.0;
    var cc3Status = 'pass';
    if (trainEval.cp_scheme === 'ulysses' && trainEval.cp > 1) {
      cc3Status = 'warn';
    } else if (rTrainMin < 0.70 || rPreHide < 0.70) {
      cc3Status = 'fail';
    } else if (rTrainMin < 1.0 || rPreHide < 1.0 || trainEval.causal_load_imbalance_x > 1.05) {
      cc3Status = 'warn';
    }
    cards.push({
      id: 'cc3_ring_overlap',
      index: 3,
      name: '通信约束 3: Ring / Sparse CP 前反向计算掩盖墙 (R_hide)',
      short_name: 'CP 掩盖墙',
      kicker: 'COMM 03 | RING & SPARSE OVERLAP',
      scope: 'Both',
      status: cc3Status,
      actual_str: 'Train R_fwd=' + rTrainFwd.toFixed(2) + 'x / R_bwd=' + rTrainBwd.toFixed(2) + 'x',
      limit_str: 'R_hide >= 1.00x (100% 掩盖)',
      margin_str: 'Prefill R_step=' + (rPreHide > 99 ? '>99x' : (rPreHide.toFixed(2) + 'x')) + ' / 失衡 ' + trainEval.causal_load_imbalance_x.toFixed(2) + 'x',
      formula_latex: 'R_{\\mathrm{hide}} = \\frac{T_{\\mathrm{comp,step}}}{T_{\\mathrm{comm,step}}} \\ge 1, \\quad R_{\\mathrm{hide}}^{\\mathrm{sparse}} \\propto \\frac{T_{\\mathrm{act}}}{f_{\\mathrm{sparse}} \\cdot \\mathrm{CP}}',
      formula_live_latex: 'R_{\\mathrm{fwd}} = ' + texNumSafe(Math.min(999, rTrainFwd), 2) + '\\times, \\; R_{\\mathrm{bwd}} = ' + texNumSafe(Math.min(999, rTrainBwd), 2) + '\\times, \\; R_{\\mathrm{pre}} = ' + texNumSafe(Math.min(999, rPreHide), 2) + '\\times',
      bottleneck_cause: (cfg.sparse_enabled)
        ? ('稀疏注意力计算量随 O(N*T/CP) 缩减而通信随 O(f_sparse*N), 导致 R_hide 与上下文 N 无关而随 CP 增大线性坍缩 (大 CP=64 跨机必撞通信墙); 反向重计算 KV+dKV 使 Ring 字节增至 2x (总 3x).')
        : ('稠密 Ring 需满足单卡上下文 N/CP >= (N/CP)_min 才可完全掩盖 P2P 通信; 朴素 Ring 因果掩码带来 1.85x 负载失衡, ZigZag Ring 将其消除至 1.0x.'),
      recommendation: cfg.sparse_enabled
        ? '启用 MagiSparse CP (因果 varlen 剪枝 0.313x + 跨机 2/3 阶段分层去重 0.228x/0.147x + 跨分支重叠与 KL 反向预取) 修复 CP=64 掩盖坍缩.'
        : '始终使用 ZigZag Ring 替代朴素 Ring, 并通过 Latent/Shared-KV 压缩降低每 token 通信载荷.',
      ref_doc: 'MSA2 Sec 4.3 Figs 15-18 / M4 Sec 3.2.3 Fig 10 / Ring Attn'
    });

    // CC4: Decode TP AR + CP Split-KV Latency-Bound Alpha Wall & N*
    var decCommUs = (cfg.tp_size * cfg.cp_size > 1) ? parActive.dec_comm_layer_us : tpPairSu.dec_comm_layer_us;
    var decCommPct = (cfg.tp_size * cfg.cp_size > 1) ? parActive.dec_comm_share_pct : tpPairSu.dec_comm_share_pct;
    var decSpd = (cfg.tp_size * cfg.cp_size > 1) ? parActive.dec_effective_speedup : tpPairSu.dec_effective_speedup;
    var nBeVal = cpPairSu.n_breakeven;
    var cc4Status = 'pass';
    if (cfg.dp_attn_enabled) {
      cc4Status = 'pass';
    } else if (cfg.tp_size * cfg.cp_size > 1 && decSpd < 0.85) {
      cc4Status = 'fail';
    } else if (decCommPct > 25.0 || (cfg.tp_size * cfg.cp_size > 1 && decSpd < 1.0)) {
      cc4Status = 'warn';
    }
    cards.push({
      id: 'cc4_decode_latency',
      index: 4,
      name: '通信约束 4: Decode 延迟受限 Alpha 墙与盈亏平衡 N*',
      short_name: 'Decode 延迟墙',
      kicker: 'COMM 04 | DECODE ALPHA WALL',
      scope: 'Inference',
      status: cc4Status,
      actual_str: cfg.dp_attn_enabled
        ? 'DP-Attention: 0.00 us (0%)'
        : ('通信 ' + decCommUs.toFixed(2) + ' us/L (' + decCommPct.toFixed(1) + '%)'),
      limit_str: 'Decode >= 1.0x (N >= N*)',
      margin_str: cfg.dp_attn_enabled
        ? '0 Attn 同步 (AFD/EP)'
        : ('CP N*=' + (nBeVal !== null && isFinite(nBeVal) ? formatContextLabel(nBeVal) : 'Inf') + ' / 加速 ' + decSpd.toFixed(2) + 'x'),
      formula_latex: 'T_{\\mathrm{dec,comm}} = \\alpha_{\\mathrm{AR}}(P) + \\frac{2(P-1)}{P}\\frac{B N_q S_{\\mathrm{msg}}}{B_{\\mathrm{eff}}}, \\quad N \\ge N^*',
      formula_live_latex: cfg.dp_attn_enabled
        ? 'T_{\\mathrm{attn,comm}}^{\\mathrm{DP}} = 0.00\\,\\mu\\mathrm{s}, \\quad \\mathrm{dup}_{\\mathrm{KV}} = 1.0\\times'
        : ('T_{\\mathrm{comm}} = ' + texNumSafe(decCommUs, 2) + '\\,\\mu\\mathrm{s/L}\\;(' + texNumSafe(decCommPct, 1) + '\\%), \\; S_{\\mathrm{dec}} = ' + texNumSafe(decSpd, 2) + '\\times'),
      bottleneck_cause: cfg.dp_attn_enabled
        ? '已启用 DP-Attention: 注意力层保持 TP=1 零跨卡 AllReduce (0 us, 1.0x KV), 同步转移至 MoE EP/AFD All-to-All 并在微批次间隐藏.'
        : ('小批量 Decode 每步仅传数 KiB (TP AR ~24 KiB / CP LSE ~57-225 KiB), >95% 时间消耗在固定集合启动延迟 alpha_AR (' + (cfg.tp_size * cfg.cp_size > 1 ? parActive.alpha_ar_us : tpPairSu.alpha_ar_us).toFixed(1) + ' us); 当 N < N* 或无 Scale-Up 时直接跌入负加速墙.'),
      recommendation: '优先采用 DP-Attention + Wide-EP/AFD (0 Attention 通信); 仅当 N >= N* 或单卡显存不足时启用 CP Split-KV / Helix, 小批量单请求 TP 可使用 Fast MegaEngine 核内 peer-arena 折叠 RS+AG.',
      ref_doc: 'M4 Sec 3.3.3 & 3.3.5 / DeepSeek-V3 Serving / Helix'
    });

    // CC5: Scale-Up Domain Boundary & RDMA Bandwidth Cliff
    var maxWorld = Math.max(cfg.tp_size * cfg.cp_size, cfg.train_tp_size * cfg.train_cp_size, trainPar.eval_tp * trainPar.eval_cp);
    var activeWorld = Math.max(cfg.tp_size * cfg.cp_size, cfg.train_tp_size * cfg.train_cp_size);
    var domainSz = hw.scale_up_domain_size;
    var activeSpills = (activeWorld > domainSz);
    var suBwEff = resolveInterconnectProfile(hw, true, 8).bw_eff_gbs;
    var soBwEff = trainPar.scale_out_profile.bw_eff_gbs;
    var bwCliffX = suBwEff / Math.max(1e-6, soBwEff);
    var cc5Status = 'pass';
    if (!hw.has_nvlink && activeWorld > 1) {
      cc5Status = 'fail';
    } else if (activeSpills) {
      cc5Status = (trainPar.active.feasible_status === 'fail') ? 'fail' : 'warn';
    } else if (bwCliffX >= 8.0 && maxWorld > domainSz) {
      cc5Status = 'warn';
    }
    cards.push({
      id: 'cc5_scale_out_spill',
      index: 5,
      name: '通信约束 5: Scale-Up 域边界与 Scale-Out RDMA 断崖墙',
      short_name: 'Scale-Out 断崖墙',
      kicker: 'COMM 05 | SCALE-UP VS SCALE-OUT',
      scope: 'Both',
      status: cc5Status,
      actual_str: '域=' + domainSz + ' 卡 / RDMA ' + soBwEff.toFixed(0) + ' GB/s (' + bwCliffX.toFixed(1) + 'x 落差)',
      limit_str: 'world <= D_su (' + domainSz + ' 卡域内)',
      margin_str: activeSpills ? ('已跨机溢出 (world=' + activeWorld + ')') : ('域内安全 (world=' + activeWorld + ')'),
      formula_latex: 'P_{\\mathrm{world}} \\le D_{\\mathrm{su}}, \\quad \\gamma_{\\mathrm{cliff}} = \\frac{B_{\\mathrm{eff}}^{\\mathrm{SU}}}{B_{\\mathrm{eff}}^{\\mathrm{RDMA}}}, \\quad f_{\\mathrm{3stage}} = 0.147',
      formula_live_latex: 'D_{\\mathrm{su}} = ' + texNumSafe(domainSz) + ', \\; B_{\\mathrm{SU}} = ' + texNumSafe(suBwEff, 0) + '\\,\\mathrm{GB/s}, \\; B_{\\mathrm{RDMA}} = ' + texNumSafe(soBwEff, 0) + '\\,\\mathrm{GB/s}\\;(' + texNumSafe(bwCliffX, 1) + '\\times)',
      bottleneck_cause: activeSpills
        ? ('当前并行规模 world=' + activeWorld + ' 超过 ' + hw.short_name + ' 单域 ' + domainSz + ' 卡上限, 跨机集合带宽骤降 ' + bwCliffX.toFixed(1) + 'x 至 ' + trainPar.scale_out_profile.proto + ' (' + soBwEff.toFixed(1) + ' GB/s 有效).')
        : (hw.has_nvlink
          ? (hw.short_name + ' 拥有 ' + domainSz + ' 卡 Scale-Up 域 (' + suBwEff.toFixed(0) + ' GB/s 有效), 一旦并行度跨越 ' + domainSz + ' 卡将面临 ' + bwCliffX.toFixed(1) + 'x RDMA 断崖.')
          : (hw.short_name + ' 无 Scale-Up 互联 (D_su=1), 任意多卡并行均受限于 PCIe/RDMA 带宽与跨 NUMA 延迟.')),
      recommendation: '将 TP 严格留在 Scale-Up 域内; 跨机 CP 采用 MagiSparse 2/3 阶段分层通信 (跨机均值 -77.2%, 峰值 NIC -85.3%) 或在 GQA/MHA 上使用 USP 2D (节点内 Ulysses + 跨机 Ring), 或迁移至 NVL72 大 Scale-Up 域.',
      ref_doc: 'MSA2 Sec 4.3.3 Fig 18 / M4 Sec 3.2 / NVL72 SuperNode'
    });

    // CC6: PD Disaggregation KV-Transfer TTFT, Layer-Pipeline & Prefix-Cache BW Law
    var cc6Status = pdDisagg.feasible_status;
    var h80Bw = pdDisagg.prefix_cache_bw_gbs.h80;
    var rdmaCap = pdDisagg.prefix_cache_bw_gbs.rdma_bw_gbs;
    if (cc6Status === 'pass' && h80Bw > rdmaCap * 1.5 && !ctx.ssdOffloadActive) {
      cc6Status = 'warn';
    }
    cards.push({
      id: 'cc6_pd_kv_transfer',
      index: 6,
      name: '通信约束 6: PD 分离 KV 迁移与 Prefix-Cache 带宽定律',
      short_name: 'PD 迁移 / 缓存墙',
      kicker: 'COMM 06 | PD DISAGG & PREFIX BW',
      scope: 'PD-Disagg',
      status: cc6Status,
      actual_str: pdDisagg.kv_transfer_gib_per_req.toFixed(2) + ' GiB/req (' + pdDisagg.t_xfer_rdma_ms.toFixed(1) + ' ms RDMA)',
      limit_str: 'T_exp <= 5% TTFT & b_p(h) <= B_io',
      margin_str: ctx.ssdOffloadActive
        ? ('MFlashKV 尾块 ' + pdDisagg.mflashkv_tail_warmup_mib.toFixed(0) + ' MiB (' + pdDisagg.mflashkv_tail_warmup_t_rdma_ms.toFixed(1) + ' ms)')
        : ('流水暴露 ' + pdDisagg.t_exposed_pipeline_rdma_ms.toFixed(1) + ' ms / P:D ' + pdDisagg.recommended_p_to_d_ratio),
      formula_latex: 'T_{\\mathrm{exp}}^{\\mathrm{PD}} = \\max\\!\\left(0,\\; T_{\\mathrm{xfer}} - \\frac{L-1}{L}T_{\\mathrm{pre}}\\right), \\quad b_p(h) = \\frac{h}{1-h}\\mu_p s_{\\mathrm{tok}} \\le B_{\\mathrm{io}}',
      formula_live_latex: 'V_{\\mathrm{KV}} = ' + texNumSafe(pdDisagg.kv_transfer_gib_per_req, 2) + '\\,\\mathrm{GiB}, \\; T_{\\mathrm{RDMA}} = ' + texNumSafe(pdDisagg.t_xfer_rdma_ms, 1) + '\\,\\mathrm{ms}, \\; b_p(0.8) = ' + texNumSafe(h80Bw, 1) + '\\,\\mathrm{GB/s}',
      bottleneck_cause: '单请求 ' + formatContextLabel(cfg.N) + ' 全量逻辑 KV 为 ' + pdDisagg.kv_transfer_gib_per_req.toFixed(2) + ' GiB (' + Math.round(pdDisagg.kv_bytes_per_tok_model) + ' B/tok), 经 ' + pdDisagg.scale_out_proto + ' 迁移需 ' + pdDisagg.t_xfer_rdma_ms.toFixed(1) + ' ms (占 TTFT ' + pdDisagg.xfer_to_ttft_rdma_pct.toFixed(1) + '%, 逐层流水后暴露 ' + pdDisagg.t_exposed_pipeline_rdma_ms.toFixed(1) + ' ms); 在 h=80% 前缀缓存命中下 Prefill 读带宽需求达 ' + h80Bw.toFixed(1) + ' GB/s (RDMA 上限 ' + rdmaCap.toFixed(1) + ' GB/s, 可支撑最高命中率 h_max=' + (pdDisagg.prefix_cache_bw_gbs.h_max_rdma * 100).toFixed(1) + '%).',
      recommendation: ctx.ssdOffloadActive
        ? '已启用 MFlashKV 共享 SSD + 尾块预热 (<=512 MiB/req), 彻底消除长上下文全量 KV 迁移开销.'
        : '压缩单 token KV 字节 s_tok (MLA 576B / MSA2 274B / CSA2 890B 全模型), 开启逐层流式异步迁移或 MFlashKV 尾块热启动 (<=512 MiB), 并优先在 NVL72 Scale-Up 域内做 PD 分离.',
      ref_doc: 'MSA2 App A Eq 28 / MFlashKV Sec 6.3 / DistServe'
    });

    return cards;
  }

  /**
   * Core physics engine: evaluates Forward Decode, Forward Prefill, Training Backward,
   * Indexer diagnostics, Memory/Storage/Parallelism, Hardware Envelopes, and all 7 GPU Constraints.
   */
  function computeAll(rawCfg, rawHw) {
    var cfg = normalizeConfig(rawCfg);
    var hw = normalizeHw(rawHw);
    var topoValidation = validateLayerTopology(cfg, rawCfg ? rawCfg.layer_topology : undefined);
    var topoDegraded = Boolean(cfg.mode === 'CSA2' && !cfg.layer_topology);

    // 1. Precision & Ridge Point Resolution
    var fwdRes = resolveComputePrec(cfg.fwd_prec, hw);
    var bwdRes = resolveComputePrec(cfg.bwd_prec, hw);

    var ridgeFwd = (fwdRes.peak_tflops * 1000.0) / hw.bw_gbs;
    var ridgeBwd = (bwdRes.peak_tflops * 1000.0) / hw.bw_gbs;

    // Effective KV read precision on this hardware:
    // FP8 KV falls back to BF16 if hardware lacks native FP8 (matching attn.md Sec 4.3 on 910B2/A10),
    // while explicit FP4s uses software dequantization on non-FP4 cards (flagged as needs_sw_dequant_fp4).
    var kvPrecReq = String(cfg.kv_prec || 'FP8').toUpperCase();
    var effectiveKvPrec = kvPrecReq;
    var kvPrecFallback = false;
    if (kvPrecReq === 'FP8' && !hw.native_fp8) {
      effectiveKvPrec = 'BF16';
      kvPrecFallback = true;
    }
    var bKvDecode = precBytes(effectiveKvPrec);
    var bKvStorage = precBytes(kvPrecReq); // model architecture's configured storage format
    var isFp4Kv = (kvPrecReq === 'FP4S' || kvPrecReq === 'FP4' || kvPrecReq === 'MXFP4');
    var needsSwDequantFp4 = isFp4Kv && !hw.native_fp4;

    // 2. Dimensions for Decode vs Prefill/Train (handles MLA/DSA absorbed vs non-absorbed)
    var isLatentMode = (cfg.mode === 'MLA' || cfg.mode === 'DSA');
    var isDsaAbsorbedSparse = (cfg.mode === 'DSA' && cfg.sparse_enabled && cfg.mla_absorbed);
    var decAbsorbed = isLatentMode ? cfg.mla_absorbed : false;

    var d_k_dec = (isLatentMode && !decAbsorbed && cfg.d_k_train) ? cfg.d_k_train : cfg.d_k;
    var d_v_dec = (isLatentMode && !decAbsorbed && cfg.d_v_train) ? cfg.d_v_train : cfg.d_v;
    var H_kv_dec = (isLatentMode && !decAbsorbed && cfg.d_k_train) ? cfg.H_q : cfg.H_kv;
    var shared_kv_dec = (isLatentMode && !decAbsorbed && cfg.d_k_train) ? false : cfg.shared_kv;
    var G_dec = cfg.H_q / H_kv_dec;
    var G = cfg.H_q / cfg.H_kv;

    var d_k_dense = (isLatentMode && cfg.d_k_train) ? cfg.d_k_train : cfg.d_k;
    var d_v_dense = (isLatentMode && cfg.d_v_train) ? cfg.d_v_train : cfg.d_v;
    var d_k_pre = isDsaAbsorbedSparse ? cfg.d_k : d_k_dense;
    var d_v_pre = isDsaAbsorbedSparse ? cfg.d_v : d_v_dense;
    var d_v_comm_eff = (isLatentMode && cfg.d_v_train) ? cfg.d_v_train : cfg.d_v;
    var dModelComm = cfg.d_model || (cfg.H_q * d_v_comm_eff);

    // Physical record byte widths (exact ceil(d/2)+ceil(d/g) for FP4s/MXFP4 + extra scale/RoPE bytes)
    var dKvStoreMem = cfg.shared_kv ? cfg.d_k : (cfg.d_k + cfg.d_v);
    var dKvStoreDec = shared_kv_dec ? d_k_dec : (d_k_dec + d_v_dec);
    var bytesPerRecordMainStorage = cfg.H_kv * recordElemBytes(dKvStoreMem, kvPrecReq) + cfg.kv_record_extra_bytes;
    var applyExtraToDec = (!kvPrecFallback && shared_kv_dec === cfg.shared_kv && H_kv_dec === cfg.H_kv);
    var bytesPerRecordMainDec = H_kv_dec * recordElemBytes(dKvStoreDec, effectiveKvPrec) + (applyExtraToDec ? cfg.kv_record_extra_bytes : 0);
    // For FP4 global KV + local SWA window (e.g. CSA2), local SWA retains FP8 + per-128 FP32 scales (528 B @ d=512)
    var bytesPerRecordSwaLocalStorage = isFp4Kv
      ? (cfg.H_kv * dKvStoreMem * 1.0 + Math.max(cfg.kv_record_extra_bytes, cfg.H_kv * Math.ceil(dKvStoreMem / 128.0) * 4.0))
      : bytesPerRecordMainStorage;
    var bytesPerRecordSwaLocalDec = isFp4Kv
      ? (hw.native_fp8 ? bytesPerRecordSwaLocalStorage : (H_kv_dec * dKvStoreDec * 2.0))
      : bytesPerRecordMainDec;

    var idxActive = Boolean(cfg.indexer_enabled && cfg.sparse_enabled && cfg.H_I > 0);
    var idxPrecReq = String(cfg.idx_prec || 'FP4s').toUpperCase();
    var idxRoleFull = resolveIdxRolePrec(idxPrecReq, hw, 'full');
    var idxRoleReidx = resolveIdxRolePrec(idxPrecReq, hw, 'reindex');
    var bIdxMem = precBytes(idxPrecReq);
    var bytesPerRecordIdxStorage = idxActive
      ? (cfg.H_Ik * recordElemBytes(cfg.d_I, idxPrecReq) + cfg.idx_record_extra_bytes)
      : 0;
    idxRoleFull.record_read_bytes = idxActive
      ? (cfg.H_Ik * recordElemBytes(cfg.d_I, idxRoleFull.eff) + (!idxRoleFull.fallback ? cfg.idx_record_extra_bytes : 0))
      : 0;
    idxRoleReidx.record_read_bytes = idxActive
      ? (cfg.H_Ik * recordElemBytes(cfg.d_I, idxRoleReidx.eff) + (!idxRoleReidx.fallback ? cfg.idx_record_extra_bytes : 0))
      : 0;
    var idxPeakTflops = idxRoleFull.tflops;
    var bIdxRead = idxRoleFull.bytes;
    var bytesPerRecordIdxRead = idxRoleFull.record_read_bytes;
    var gSel = cfg.idx_selection_groups || cfg.H_kv;

    // Optional explicit per-layer role topology (e.g., CSA2 DeepSeek-V4.1-Flash 20E + 20D)
    var topo = cfg.layer_topology;
    var topoInfo = null;
    var topoOverrides = [];
    var topoHsiBlkResolved = cfg.B_k;
    var topoIndexTopkResolved = cfg.k * cfg.B_k;
    if (topo) {
      if (topo.hsi_block_size !== null && topo.hsi_block_size !== undefined) {
        topoHsiBlkResolved = topo.hsi_block_size;
        if (topoHsiBlkResolved !== cfg.B_k) topoOverrides.push('hsi_block_size');
      }
      if (topo.index_topk !== null && topo.index_topk !== undefined) {
        topoIndexTopkResolved = topo.index_topk;
        if (topoIndexTopkResolved !== cfg.k * cfg.B_k) topoOverrides.push('index_topk');
      }
    }
    var topoTopk = cfg.sparse_enabled ? topoIndexTopkResolved : cfg.N;
    if (topo && Array.isArray(topo.groups) && topo.groups.length > 0) {
      var preStages = topo.prefill_stages || ['encoder'];
      var decStages = topo.decode_stages || ['encoder', 'decoder'];
      var preGroups = [];
      var decGroups = [];
      var decOnlyGroups = [];
      var totalTopoLayers = 0;
      var preTopoLayers = 0;
      var decTopoLayers = 0;
      var lKvEquivTopo = 0.0;
      var lKvPhysSourcesTopo = 0;
      var lIdxPreEquivTopo = 0.0;
      var lIdxDecCallsTopo = 0;
      var fullIdxCallsTopo = 0;
      var reidxCallsTopo = 0;
      var encFullCallsTopo = 0;
      var decFullCallsTopo = 0;
      var otherFullCallsTopo = 0;
      var maxFullScanSpan = 0;
      var maxHsiSpan = 0;
      var preMainKvWeightedComp = 0.0;
      var preMainKvLayerSum = 0.0;
      var preIdxCompWeighted = 0.0;
      var preIdxFullCount = 0;
      var preIdxReidxCount = 0;
      var preIdxQuadCount = 0;
      var mainGlobalBytesSingleTopo = 0.0;
      var idxGlobalBytesSingleTopo = 0.0;
      var swaBytesSingleTopo = 0.0;
      var hasGroupLocalSwaOverride = false;

      // Resolve canonical per-group index and physical KV source ownership
      for (var rgi = 0; rgi < topo.groups.length; rgi++) {
        var rg = topo.groups[rgi];
        rg.group_idx = rgi;
        rg.resolved_kv_source_group = null;
        if (rg.kv_sources > 0) {
          rg.resolved_kv_source_group = rgi;
        } else if (rg.kv_source_group !== null && rg.kv_source_group !== undefined &&
          rg.kv_source_group >= 0 && rg.kv_source_group < rgi &&
          topo.groups[rg.kv_source_group] && topo.groups[rg.kv_source_group].kv_sources > 0 &&
          topo.groups[rg.kv_source_group].kv_compress === rg.kv_compress) {
          rg.resolved_kv_source_group = rg.kv_source_group;
        }
      }

      for (var tgi = 0; tgi < topo.groups.length; tgi++) {
        var gItem = topo.groups[tgi];
        var gLocalSwa = (gItem.local_swa !== null && gItem.local_swa !== undefined) ? gItem.local_swa : cfg.local_swa_window;
        if (gItem.local_swa !== null && gItem.local_swa !== undefined && gItem.local_swa !== cfg.local_swa_window) {
          hasGroupLocalSwaOverride = true;
        }
        totalTopoLayers += gItem.layers;
        lKvEquivTopo += gItem.kv_sources / gItem.kv_compress;
        lKvPhysSourcesTopo += gItem.kv_sources;
        var slotsG = (gItem.kv_compress > 1)
          ? ((gLocalSwa >= gItem.kv_compress) ? Math.floor(cfg.N / gItem.kv_compress) : Math.ceil(cfg.N / gItem.kv_compress))
          : cfg.N;
        gItem.resolved_slots = slotsG;
        if (gItem.kv_sources > 0) {
          mainGlobalBytesSingleTopo += gItem.kv_sources * slotsG * bytesPerRecordMainStorage;
          if (idxActive) {
            idxGlobalBytesSingleTopo += gItem.kv_sources * slotsG * bytesPerRecordIdxStorage;
          }
        }
        if (gLocalSwa > 0) {
          swaBytesSingleTopo += gItem.layers * Math.min(cfg.N, gLocalSwa) * bytesPerRecordSwaLocalStorage;
        }
        if (preStages.indexOf(gItem.stage) >= 0) {
          preGroups.push(gItem);
          preTopoLayers += gItem.layers;
          if (gItem.global_attn) {
            preMainKvWeightedComp += gItem.layers / gItem.kv_compress;
            preMainKvLayerSum += gItem.layers;
          }
          if (idxActive && gItem.idx_full > 0) {
            lIdxPreEquivTopo += gItem.idx_full / gItem.kv_compress;
            preIdxCompWeighted += gItem.idx_full * gItem.kv_compress;
            preIdxFullCount += gItem.idx_full;
            preIdxQuadCount += gItem.idx_full;
          }
          if (idxActive && gItem.idx_reindex > 0) {
            preIdxReidxCount += gItem.idx_reindex;
            if (cfg.hsi_pool === 0) {
              lIdxPreEquivTopo += gItem.idx_reindex / gItem.kv_compress;
              preIdxCompWeighted += gItem.idx_reindex * gItem.kv_compress;
              preIdxQuadCount += gItem.idx_reindex;
            }
          }
        }
        if (decStages.indexOf(gItem.stage) >= 0) {
          decGroups.push(gItem);
          decTopoLayers += gItem.layers;
          if (idxActive) {
            lIdxDecCallsTopo += gItem.idx_full + gItem.idx_reindex;
            fullIdxCallsTopo += gItem.idx_full;
            reidxCallsTopo += gItem.idx_reindex;
            if (gItem.idx_full > 0) {
              if (gItem.stage === 'encoder') encFullCallsTopo += gItem.idx_full;
              else if (gItem.stage === 'decoder') decFullCallsTopo += gItem.idx_full;
              else otherFullCallsTopo += gItem.idx_full;
              var spanG = (gItem.kv_compress > 1) ? Math.floor(cfg.N / gItem.kv_compress) : cfg.N;
              if (spanG > maxFullScanSpan) maxFullScanSpan = spanG;
            }
            if (gItem.idx_reindex > 0) {
              var spanReidxFullG = (gItem.kv_compress > 1) ? Math.floor(cfg.N / gItem.kv_compress) : cfg.N;
              if (cfg.hsi_pool > 0) {
                var spanHsiG = Math.min(spanReidxFullG, cfg.hsi_pool);
                if (spanHsiG > maxHsiSpan) maxHsiSpan = spanHsiG;
              } else {
                if (spanReidxFullG > maxFullScanSpan) maxFullScanSpan = spanReidxFullG;
              }
            }
          }
        }
        if (gItem.stage === 'decoder') {
          decOnlyGroups.push(gItem);
        }
      }
      if (hasGroupLocalSwaOverride) topoOverrides.push('group_local_swa');

      var avgPreCompress = (preMainKvLayerSum > 0 && preMainKvWeightedComp > 0)
        ? (preMainKvLayerSum / preMainKvWeightedComp)
        : 1.0;
      var avgPreIdxCompress = (preIdxQuadCount > 0) ? (preIdxCompWeighted / preIdxQuadCount) : 1.0;

      topoInfo = {
        groups: topo.groups,
        prefill_groups: preGroups,
        decode_groups: decGroups,
        decoder_only_groups: decOnlyGroups,
        total_layers: Math.max(1, totalTopoLayers),
        L_pre: Math.max(1, preTopoLayers),
        L_dec: Math.max(1, decTopoLayers),
        L_kv_equiv: lKvEquivTopo,
        L_kv_physical_sources: lKvPhysSourcesTopo,
        L_idx_pre_calls: preIdxFullCount + preIdxReidxCount,
        L_idx_pre_full_calls: preIdxFullCount,
        L_idx_pre_reidx_calls: preIdxReidxCount,
        L_idx_pre_equiv: lIdxPreEquivTopo,
        L_idx_dec_calls: lIdxDecCallsTopo,
        full_idx_calls: fullIdxCallsTopo,
        reidx_calls: reidxCallsTopo,
        enc_full_calls: encFullCallsTopo,
        dec_full_calls: decFullCallsTopo,
        other_full_calls: otherFullCallsTopo,
        max_full_scan_span: maxFullScanSpan,
        max_hsi_span: maxHsiSpan,
        hsi_block_size: topoHsiBlkResolved,
        index_topk: topoIndexTopkResolved,
        overrides: topoOverrides,
        pre_main_kv_weighted_comp: preMainKvWeightedComp,
        main_global_bytes_single: mainGlobalBytesSingleTopo,
        idx_global_bytes_single: idxGlobalBytesSingleTopo,
        swa_bytes_single: swaBytesSingleTopo,
        prefill_kv_compress: avgPreCompress,
        prefill_idx_compress: avgPreIdxCompress,
        prefill_main_bytes_per_tok: bytesPerRecordMainStorage / avgPreCompress,
        prefill_idx_bytes_per_tok: bytesPerRecordIdxStorage / avgPreIdxCompress,
        swaPeakPerGpuBytes: function (cpDiv) {
          var s = 0.0;
          for (var qi = 0; qi < topo.groups.length; qi++) {
            var qSwa = (topo.groups[qi].local_swa !== null && topo.groups[qi].local_swa !== undefined)
              ? topo.groups[qi].local_swa
              : cfg.local_swa_window;
            if (qSwa > 0) {
              s += topo.groups[qi].layers * Math.min(cfg.N / Math.max(1, cpDiv), qSwa) * bytesPerRecordSwaLocalStorage;
            }
          }
          return s;
        }
      };
    }

    // Layer counts for SWA Hybrid, CED, cross-layer reuse, or explicit layer_topology
    var L_swa = (!topoInfo && cfg.swa_enabled) ? Math.round(cfg.L * cfg.swa_layer_ratio) : 0;
    var L_full = (!topoInfo) ? Math.max(0, cfg.L - L_swa) : 0;
    var cedIgnoredUnderSwa = Boolean(!topoInfo && cfg.swa_enabled && cfg.ced_prefill_ratio < 0.999);
    var hasCedSplit = (!topoInfo && !cfg.swa_enabled && cfg.ced_prefill_ratio < 0.999);
    var L_pre = topoInfo
      ? topoInfo.L_pre
      : (cfg.swa_enabled ? cfg.L : Math.max(1, Math.round(cfg.L * cfg.ced_prefill_ratio)));
    var L_global_dec = topoInfo
      ? topoInfo.L_dec
      : (hasCedSplit ? Math.max(1, Math.round(cfg.L * (1.0 - cfg.ced_prefill_ratio))) : cfg.L);
    var L_kv_unique = topoInfo ? topoInfo.L_kv_equiv : Math.ceil(L_global_dec * cfg.cross_layer_kv_share - 1e-9);
    var L_global_kv = topoInfo
      ? topoInfo.L_kv_equiv
      : (cfg.swa_enabled ? Math.ceil(L_full * cfg.cross_layer_kv_share - 1e-9) : L_kv_unique);
    var L_kv_physical_sources = topoInfo ? topoInfo.L_kv_physical_sources : L_global_kv;
    var L_idx_pre = topoInfo
      ? topoInfo.L_idx_pre_calls
      : (idxActive ? (cfg.swa_enabled ? L_full : L_pre) * (1.0 - cfg.cross_layer_idx_reuse) : 0);
    var L_idx_dec = topoInfo
      ? topoInfo.L_idx_dec_calls
      : (idxActive ? (cfg.swa_enabled ? L_full : L_global_dec) * (1.0 - cfg.cross_layer_idx_reuse) : 0);

    // Integer physical compressed slots (storage) vs completed compressed records (compute)
    var N_global_entries = cfg.N / cfg.kv_seq_compress;
    var N_global_compute = (cfg.kv_seq_compress > 1) ? Math.floor(cfg.N / cfg.kv_seq_compress) : cfg.N;
    var N_global_storage_slots = (cfg.kv_seq_compress > 1)
      ? ((cfg.local_swa_window >= cfg.kv_seq_compress) ? Math.floor(cfg.N / cfg.kv_seq_compress) : Math.ceil(cfg.N / cfg.kv_seq_compress))
      : cfg.N;
    var N_idx_storage_slots = (cfg.C_idx > 1) ? Math.ceil(cfg.N / cfg.C_idx) : cfg.N;

    // Active sparse / compressed / SWA token budgets (no artificial min(N, ...) cap on two distinct KV streams;
    // HSI candidate pool caps Reindex & attributed Reuse layers cleanly ONLY when idxActive is true!)
    var topkExceedsHsiPool = Boolean(
      cfg.sparse_enabled && idxActive && cfg.hsi_pool > 0 &&
      (topoInfo ? (topoInfo.reidx_calls > 0 && topoTopk > cfg.hsi_pool) : (cfg.k * cfg.B_k > cfg.hsi_pool))
    );
    var hsiTopkEffective = (idxActive && cfg.hsi_pool > 0)
      ? Math.min(topoInfo ? topoTopk : (cfg.k * cfg.B_k), cfg.hsi_pool)
      : (topoInfo ? topoTopk : (cfg.k * cfg.B_k));
    var T_budget = cfg.sparse_enabled ? (cfg.k * cfg.B_k) : N_global_compute;
    var nonTopoCandCap = (idxActive && cfg.hsi_pool > 0) ? Math.min(N_global_compute, cfg.hsi_pool) : N_global_compute;
    var T_global_dec = cfg.sparse_enabled ? Math.min(nonTopoCandCap, cfg.k * cfg.B_k) : N_global_compute;
    var T_local_swa_dec = (!cfg.swa_enabled && cfg.local_swa_window > 0) ? Math.min(cfg.N, cfg.local_swa_window) : 0;
    var T_swa_dec = cfg.swa_enabled ? Math.min(cfg.N, cfg.swa_window) : 0;
    var T_full_dec = T_global_dec + T_local_swa_dec;
    var T_active = cfg.swa_enabled
      ? ((L_swa * T_swa_dec + L_full * T_full_dec) / cfg.L)
      : T_full_dec;
    if (topoInfo) {
      var topoActSum = 0.0;
      for (var ta = 0; ta < topoInfo.decode_groups.length; ta++) {
        var tgA = topoInfo.decode_groups[ta];
        var nGA = (tgA.kv_compress > 1) ? Math.floor(cfg.N / tgA.kv_compress) : cfg.N;
        var spA = topoGroupRoleSplit(tgA, nGA, cfg, topoTopk);
        var gSwaA = (tgA.local_swa !== null && tgA.local_swa !== undefined) ? tgA.local_swa : cfg.local_swa_window;
        var tLA = (gSwaA > 0) ? Math.min(cfg.N, gSwaA) : 0;
        topoActSum += spA.full_layers * spA.t_full + spA.reidx_layers * spA.t_reidx + tgA.layers * tLA;
      }
      T_active = topoActSum / topoInfo.L_dec;
    }
    var sparsityRatio = T_active / cfg.N;

    // =========================================================================
    // 3. FORWARD DECODE (Main Branch + Indexer Branch + Combined Roofline)
    // =========================================================================
    var rhoReuseRaw = speculativeReuseFactor(cfg.N_q, cfg.sparse_enabled);
    // Clamp unique tokens read by N_q speculative queries to available history (<= N_global_compute)
    var uGlobalDecReq = (T_global_dec > 0)
      ? Math.min(Math.max(1, N_global_compute), (cfg.N_q * T_global_dec) / Math.max(1e-6, rhoReuseRaw))
      : 0.0;
    var rhoReuse = (uGlobalDecReq > 1e-9 && T_global_dec > 0)
      ? ((cfg.N_q * T_global_dec) / uGlobalDecReq)
      : rhoReuseRaw;
    var bQDec = precBytes(fwdRes.prec);
    // Decoupled final output precision out_prec (resolved independently against hardware native support!)
    var outPrecReq = String(cfg.out_prec || 'BF16').toUpperCase();
    var effectiveOutPrec = outPrecReq;
    var outPrecFallback = false;
    if (outPrecReq === 'FP8' && !hw.native_fp8) {
      effectiveOutPrec = 'BF16';
      outPrecFallback = true;
    } else if ((outPrecReq === 'FP4' || outPrecReq === 'FP4S' || outPrecReq === 'MXFP4') && !hw.native_fp4) {
      effectiveOutPrec = hw.native_fp8 ? 'FP8' : 'BF16';
      outPrecFallback = true;
    }
    var bODec = precBytes(effectiveOutPrec);

    var decBytesQLayerReq = cfg.H_q * cfg.N_q * d_k_dec * bQDec;
    var decBytesOLayerReq = cfg.H_q * cfg.N_q * d_v_dec * bODec;

    // Three-wall Combined Roofline (exact per-KV-group MMA padding matching allocateHeadPlacement 1x1!)
    var singleDecAlloc = allocateHeadPlacement(cfg.H_q, H_kv_dec, 1);
    var singleDecRank0 = singleDecAlloc.ranks[0];
    var decMmaUtil = computeRankMmaUtil(singleDecRank0, cfg.N_q, hw.mma_m);
    var decHeadsDivisible = (cfg.H_q % Math.max(1, H_kv_dec) === 0);
    var mmaRowsDec = cfg.N_q * G_dec;
    var mmaTotalActualRowsDec = cfg.N_q * cfg.H_q;
    var mmaTotalPaddedRowsDec = 0;
    var nqZeroPadSingle = 1;
    if (singleDecRank0 && singleDecRank0.kv_groups.length > 0) {
      for (var mgi = 0; mgi < singleDecRank0.kv_groups.length; mgi++) {
        var qGrpCnt = singleDecRank0.kv_groups[mgi].q_count;
        mmaTotalPaddedRowsDec += Math.ceil((cfg.N_q * qGrpCnt) / hw.mma_m) * hw.mma_m;
        var nqNeedG = hw.mma_m / gcdInt(hw.mma_m, qGrpCnt);
        nqZeroPadSingle = lcmInt(nqZeroPadSingle, nqNeedG);
      }
    } else {
      mmaTotalPaddedRowsDec = Math.ceil(mmaRowsDec / hw.mma_m) * hw.mma_m;
      nqZeroPadSingle = hw.mma_m / gcdInt(hw.mma_m, Math.max(1, Math.round(G_dec)));
    }

    var decFlopsPerExp = 2.0 * (d_k_dec + d_v_dec);
    var decSfuUtilCap = Math.min(1.0, decFlopsPerExp / fwdRes.r_hw);
    var decSplitKvExpMult = (cfg.cp_size > 1 && cfg.cp_scheme !== 'ulysses')
      ? (1.0 + cfg.cp_size / Math.max(1.0, T_active))
      : 1.0;
    var decFlopsPerExpEff = decFlopsPerExp / decSplitKvExpMult;
    var decSfuUtilCapEff = Math.min(1.0, decFlopsPerExpEff / fwdRes.r_hw);

    var decPMma = decMmaUtil * fwdRes.peak_tflops;
    var decPSfu = decSfuUtilCap * fwdRes.peak_tflops;

    var decFlopsMainLayerReq = 0.0, decBytesKvLayerReq = 0.0, decBytesMainLayerReq = 0.0;
    var decTCompLayerMs = 0.0, decTBwLayerMs = 0.0, decTSfuLayerMs = 0.0, decTMainLayerMs = 0.0;
    var decTMainTotalMs = 0.0;
    var decDecoderOnlyMainMs = null;

    if (topoInfo) {
      var tSumFlops = 0.0, tSumKvB = 0.0, tSumB = 0.0;
      var tSumCompMs = 0.0, tSumBwMs = 0.0, tSumSfuMs = 0.0, tSumMainMs = 0.0;
      var decOnlyMainMsAcc = 0.0;
      for (var dgi = 0; dgi < topoInfo.decode_groups.length; dgi++) {
        var dg = topoInfo.decode_groups[dgi];
        var nGlobD = (dg.kv_compress > 1) ? Math.floor(cfg.N / dg.kv_compress) : cfg.N;
        var spD = topoGroupRoleSplit(dg, nGlobD, cfg, topoTopk);
        var gSwaD = (dg.local_swa !== null && dg.local_swa !== undefined) ? dg.local_swa : cfg.local_swa_window;
        var tLocD = (gSwaD > 0) ? Math.min(cfg.N, gSwaD) : 0;
        var subD = [];
        if (spD.full_layers > 0) subD.push({ w: spD.full_layers, tGlob: spD.t_full });
        if (spD.reidx_layers > 0) subD.push({ w: spD.reidx_layers, tGlob: spD.t_reidx });
        if (subD.length === 0) subD.push({ w: dg.layers, tGlob: 0 });
        for (var sdi = 0; sdi < subD.length; sdi++) {
          var wD = subD[sdi].w;
          var tGlobD = subD[sdi].tGlob;
          var flD = 2.0 * cfg.H_q * cfg.N_q * (tGlobD + tLocD) * (d_k_dec + d_v_dec);
          var uGlobD = (tGlobD > 0) ? Math.min(Math.max(1, nGlobD), (cfg.N_q * tGlobD) / Math.max(1e-6, rhoReuseRaw)) : 0.0;
          // Dense local SWA window shares prefix across N_q queries
          var bKvD = uGlobD * bytesPerRecordMainDec + tLocD * bytesPerRecordSwaLocalDec;
          var bTotD = bKvD + decBytesQLayerReq + decBytesOLayerReq;
          var tcD = ((cfg.B * flD) / (decPMma * 1e12)) * 1e3;
          var tbD = ((cfg.B * bTotD) / (hw.bw_gbs * 1e9)) * 1e3;
          var tsD = ((cfg.B * flD) / (decPSfu * 1e12)) * 1e3;
          var tmD = Math.max(tcD, tbD, tsD);
          tSumFlops += wD * flD;
          tSumKvB += wD * bKvD;
          tSumB += wD * bTotD;
          tSumCompMs += wD * tcD;
          tSumBwMs += wD * tbD;
          tSumSfuMs += wD * tsD;
          tSumMainMs += wD * tmD;
          if (dg.stage === 'decoder') decOnlyMainMsAcc += wD * tmD;
        }
      }
      decFlopsMainLayerReq = tSumFlops / topoInfo.L_dec;
      decBytesKvLayerReq = tSumKvB / topoInfo.L_dec;
      decBytesMainLayerReq = tSumB / topoInfo.L_dec;
      decTCompLayerMs = tSumCompMs / topoInfo.L_dec;
      decTBwLayerMs = tSumBwMs / topoInfo.L_dec;
      decTSfuLayerMs = tSumSfuMs / topoInfo.L_dec;
      decTMainLayerMs = tSumMainMs / topoInfo.L_dec;
      decTMainTotalMs = tSumMainMs;
      decDecoderOnlyMainMs = decOnlyMainMsAcc;
    } else if (cfg.swa_enabled) {
      var decFlopsSwa = 2.0 * cfg.H_q * cfg.N_q * T_swa_dec * (d_k_dec + d_v_dec);
      // Dense SWA window shares prefix across N_q
      var decBytesKvSwa = T_swa_dec * bytesPerRecordMainDec;
      var decBytesSwa = decBytesKvSwa + decBytesQLayerReq + decBytesOLayerReq;
      var tCompSwaMs = ((cfg.B * decFlopsSwa) / (decPMma * 1e12)) * 1e3;
      var tBwSwaMs = ((cfg.B * decBytesSwa) / (hw.bw_gbs * 1e9)) * 1e3;
      var tSfuSwaMs = ((cfg.B * decFlopsSwa) / (decPSfu * 1e12)) * 1e3;
      var tMainSwaMs = Math.max(tCompSwaMs, tBwSwaMs, tSfuSwaMs);

      var decFlopsFull = 2.0 * cfg.H_q * cfg.N_q * T_full_dec * (d_k_dec + d_v_dec);
      var decBytesKvFull = uGlobalDecReq * bytesPerRecordMainDec + T_local_swa_dec * bytesPerRecordSwaLocalDec;
      var decBytesFull = decBytesKvFull + decBytesQLayerReq + decBytesOLayerReq;
      var tCompFullMs = ((cfg.B * decFlopsFull) / (decPMma * 1e12)) * 1e3;
      var tBwFullMs = ((cfg.B * decBytesFull) / (hw.bw_gbs * 1e9)) * 1e3;
      var tSfuFullMs = ((cfg.B * decFlopsFull) / (decPSfu * 1e12)) * 1e3;
      var tMainFullMs = Math.max(tCompFullMs, tBwFullMs, tSfuFullMs);

      decFlopsMainLayerReq = (L_swa * decFlopsSwa + L_full * decFlopsFull) / cfg.L;
      decBytesKvLayerReq = (L_swa * decBytesKvSwa + L_full * decBytesKvFull) / cfg.L;
      decBytesMainLayerReq = (L_swa * decBytesSwa + L_full * decBytesFull) / cfg.L;
      decTCompLayerMs = (L_swa * tCompSwaMs + L_full * tCompFullMs) / cfg.L;
      decTBwLayerMs = (L_swa * tBwSwaMs + L_full * tBwFullMs) / cfg.L;
      decTSfuLayerMs = (L_swa * tSfuSwaMs + L_full * tSfuFullMs) / cfg.L;
      decTMainLayerMs = (L_swa * tMainSwaMs + L_full * tMainFullMs) / cfg.L;
      decTMainTotalMs = L_global_dec * decTMainLayerMs;
    } else {
      decFlopsMainLayerReq = 2.0 * cfg.H_q * cfg.N_q * T_active * (d_k_dec + d_v_dec);
      // Global sparse uses clamped uGlobalDecReq; dense local SWA shares prefix across N_q
      decBytesKvLayerReq = uGlobalDecReq * bytesPerRecordMainDec + T_local_swa_dec * bytesPerRecordSwaLocalDec;
      decBytesMainLayerReq = decBytesKvLayerReq + decBytesQLayerReq + decBytesOLayerReq;
      decTCompLayerMs = ((cfg.B * decFlopsMainLayerReq) / (decPMma * 1e12)) * 1e3;
      decTBwLayerMs = ((cfg.B * decBytesMainLayerReq) / (hw.bw_gbs * 1e9)) * 1e3;
      decTSfuLayerMs = ((cfg.B * decFlopsMainLayerReq) / (decPSfu * 1e12)) * 1e3;
      decTMainLayerMs = Math.max(decTCompLayerMs, decTBwLayerMs, decTSfuLayerMs);
      decTMainTotalMs = L_global_dec * decTMainLayerMs;
    }

    var decAiExact = decFlopsMainLayerReq / Math.max(1, decBytesMainLayerReq);
    var decAiAsym = (2.0 * cfg.H_q * (d_k_dec + d_v_dec) * rhoReuse) / Math.max(1e-6, bytesPerRecordMainDec);
    var decPBw = (hw.bw_gbs / 1000.0) * decAiExact;
    var decAggregateRooflineTflops = Math.min(decPMma, decPBw, decPSfu);
    var decEffectiveTflops = (decTMainTotalMs > 1e-12)
      ? (((decFlopsMainLayerReq * L_global_dec * cfg.B) / (decTMainTotalMs * 1e-3)) / 1e12)
      : decAggregateRooflineTflops;
    var decAttainableTflops = decEffectiveTflops;
    var decMixedLayerBottleneck = Math.abs(decEffectiveTflops - decAggregateRooflineTflops) / Math.max(1e-9, decAggregateRooflineTflops) > 1e-5;
    var decPeakUtilPct = (decAttainableTflops / fwdRes.peak_tflops) * 100.0;

    var decBottleneck = 'BW';
    if (decTCompLayerMs >= decTBwLayerMs && decTCompLayerMs >= decTSfuLayerMs) {
      decBottleneck = 'COMP';
    } else if (decTSfuLayerMs >= decTBwLayerMs && decTSfuLayerMs >= decTCompLayerMs) {
      decBottleneck = 'SFU';
    }

    // Indexer Decode Model (Independent-K default vs shared-K reference, gSel groups & CSA2 layer_topology!)
    var idxEffectiveKeys = 0;
    var decFlopsIdxLayerReq = 0;
    var decFlopsIdxModelReq = 0;
    var decFlopsIdxDecOnlyReq = null;
    var decBytesIdxLayerReq = 0;
    var decBytesIdxScoreWriteReq = 0;
    var decIdxAi = 0;
    var decIdxMmaUtil = 1.0;
    var decIdxMmaUtilSharedK = 1.0;
    var decTIdxCompLayerMs = 0;
    var decTIdxBwLayerMs = 0;
    var decTIdxLayerMs = 0;
    var decTIdxLayerSharedKMs = 0;
    var decTIdxTotalMs = 0;
    var decDecoderOnlyIdxMs = null;
    var decIdxBottleneck = 'NONE';
    var topoIdxBreakdown = null;
    var maxIdxCallFlopsReq = 0.0;
    var maxIdxCallBytesReq = 0.0;
    var maxIdxCallPeakTflops = idxRoleFull.tflops;
    var evalSingleIdxCall = null;

    if (idxActive) {
      var idxMmaRowsIndep = cfg.N_q * cfg.H_I;
      var idxMmaRowsSharedK = cfg.B * cfg.N_q * cfg.H_I;
      var idxMmaUtilIndep = idxMmaRowsIndep / (Math.ceil(idxMmaRowsIndep / hw.mma_m) * hw.mma_m);
      decIdxMmaUtilSharedK = idxMmaRowsSharedK / (Math.ceil(idxMmaRowsSharedK / hw.mma_m) * hw.mma_m);
      decIdxMmaUtil = cfg.shared_prefix_k ? decIdxMmaUtilSharedK : idxMmaUtilIndep;
      var decBytesIdxQ = cfg.H_I * cfg.N_q * cfg.d_I * 2.0; // BF16/FP16 index query

      var idxKeysPerBlock = Math.max(1.0, cfg.B_k / Math.max(1.0, cfg.C_idx));
      evalSingleIdxCall = function (keysCount, isBoundedHsi, nBlocksCand, rolePrec) {
        var rp = rolePrec || (isBoundedHsi ? idxRoleReidx : idxRoleFull);
        var fl = 2.0 * cfg.H_I * cfg.N_q * keysCount * cfg.d_I;
        var bK = keysCount * rp.record_read_bytes;
        var bScore = isBoundedHsi ? 0.0 : (cfg.N_q * gSel * nBlocksCand * 2.0);
        var by = bK + decBytesIdxQ + bScore;
        var tCompAct = ((cfg.B * fl) / (Math.max(1e-6, decIdxMmaUtil * rp.tflops) * 1e12)) * 1e3;
        var tCompShared = ((cfg.B * fl) / (Math.max(1e-6, decIdxMmaUtilSharedK * rp.tflops) * 1e12)) * 1e3;
        var tBw = ((cfg.B * by) / (hw.bw_gbs * 1e9)) * 1e3;
        return {
          flops: fl,
          bytes: by,
          score_bytes: bScore,
          role_tflops: rp.tflops,
          t_comp_ms: tCompAct,
          t_bw_ms: tBw,
          t_ms: Math.max(tCompAct, tBw),
          t_shared_k_ms: Math.max(tCompShared, tBw)
        };
      };

      if (topoInfo) {
        var sumIdxFl = 0.0, sumIdxBy = 0.0, sumIdxScore = 0.0, sumIdxComp = 0.0, sumIdxBw = 0.0, sumIdxMs = 0.0, sumIdxSharedMs = 0.0;
        var decOnlyIdxFl = 0.0, decOnlyIdxMsAcc = 0.0;
        var sumKeysModel = 0.0, decOnlyKeys = 0.0;
        var reidxSampleMs = 0.0, reidxSampleSharedMs = 0.0, fullEncSampleMs = 0.0, fullDecSampleMs = 0.0;
        var worstIdxCallMs = -1.0;
        var hsiBlkSz = Math.max(1, topoInfo.hsi_block_size);
        for (var iti = 0; iti < topoInfo.decode_groups.length; iti++) {
          var grI = topoInfo.decode_groups[iti];
          var nFullI = (grI.kv_compress > 1) ? Math.floor(cfg.N / grI.kv_compress) : cfg.N;
          if (grI.idx_full > 0) {
            var resFull = evalSingleIdxCall(nFullI, false, Math.ceil(nFullI / hsiBlkSz), idxRoleFull);
            sumIdxFl += grI.idx_full * resFull.flops;
            sumIdxBy += grI.idx_full * resFull.bytes;
            sumIdxScore += grI.idx_full * resFull.score_bytes;
            sumIdxComp += grI.idx_full * resFull.t_comp_ms;
            sumIdxBw += grI.idx_full * resFull.t_bw_ms;
            sumIdxMs += grI.idx_full * resFull.t_ms;
            sumIdxSharedMs += grI.idx_full * resFull.t_shared_k_ms;
            sumKeysModel += grI.idx_full * nFullI;
            if (resFull.t_ms > worstIdxCallMs) {
              worstIdxCallMs = resFull.t_ms;
              maxIdxCallFlopsReq = resFull.flops;
              maxIdxCallBytesReq = resFull.bytes;
              maxIdxCallPeakTflops = resFull.role_tflops;
            }
            if (grI.stage === 'encoder') fullEncSampleMs = resFull.t_ms;
            if (grI.stage === 'decoder') {
              fullDecSampleMs = resFull.t_ms;
              decOnlyIdxFl += grI.idx_full * resFull.flops;
              decOnlyIdxMsAcc += grI.idx_full * resFull.t_ms;
              decOnlyKeys += grI.idx_full * nFullI;
            }
          }
          if (grI.idx_reindex > 0) {
            var isHsiBoundedRe = (cfg.hsi_pool > 0);
            var nReidxI = isHsiBoundedRe ? Math.min(nFullI, cfg.hsi_pool) : nFullI;
            var resRe = evalSingleIdxCall(nReidxI, isHsiBoundedRe, Math.ceil(nReidxI / hsiBlkSz), isHsiBoundedRe ? idxRoleReidx : idxRoleFull);
            sumIdxFl += grI.idx_reindex * resRe.flops;
            sumIdxBy += grI.idx_reindex * resRe.bytes;
            sumIdxScore += grI.idx_reindex * resRe.score_bytes;
            sumIdxComp += grI.idx_reindex * resRe.t_comp_ms;
            sumIdxBw += grI.idx_reindex * resRe.t_bw_ms;
            sumIdxMs += grI.idx_reindex * resRe.t_ms;
            sumIdxSharedMs += grI.idx_reindex * resRe.t_shared_k_ms;
            sumKeysModel += grI.idx_reindex * nReidxI;
            if (resRe.t_ms > worstIdxCallMs) {
              worstIdxCallMs = resRe.t_ms;
              maxIdxCallFlopsReq = resRe.flops;
              maxIdxCallBytesReq = resRe.bytes;
              maxIdxCallPeakTflops = resRe.role_tflops;
            }
            reidxSampleMs = resRe.t_ms;
            reidxSampleSharedMs = resRe.t_shared_k_ms;
            if (grI.stage === 'decoder') {
              decOnlyIdxFl += grI.idx_reindex * resRe.flops;
              decOnlyIdxMsAcc += grI.idx_reindex * resRe.t_ms;
              decOnlyKeys += grI.idx_reindex * nReidxI;
            }
          }
        }
        var cDen = Math.max(1, topoInfo.L_idx_dec_calls);
        idxEffectiveKeys = sumKeysModel / cDen;
        decFlopsIdxModelReq = sumIdxFl;
        decFlopsIdxDecOnlyReq = decOnlyIdxFl;
        decFlopsIdxLayerReq = sumIdxFl / cDen;
        decBytesIdxLayerReq = sumIdxBy / cDen;
        decBytesIdxScoreWriteReq = sumIdxScore / cDen;
        decIdxAi = decFlopsIdxLayerReq / Math.max(1, decBytesIdxLayerReq);
        decTIdxCompLayerMs = sumIdxComp / cDen;
        decTIdxBwLayerMs = sumIdxBw / cDen;
        decTIdxLayerMs = sumIdxMs / cDen;
        decTIdxLayerSharedKMs = sumIdxSharedMs / cDen;
        decTIdxTotalMs = sumIdxMs;
        decDecoderOnlyIdxMs = decOnlyIdxMsAcc;
        decIdxBottleneck = (decTIdxCompLayerMs >= decTIdxBwLayerMs) ? 'COMP' : 'BW';
        topoIdxBreakdown = {
          full_calls: topoInfo.full_idx_calls,
          reindex_calls: topoInfo.reidx_calls,
          total_keys_backbone: sumKeysModel,
          total_keys_decoder_only: decOnlyKeys,
          flops_backbone: sumIdxFl,
          flops_decoder_only: decOnlyIdxFl,
          t_full_enc_layer_ms: fullEncSampleMs,
          t_full_dec_layer_ms: fullDecSampleMs,
          t_reindex_layer_ms: reidxSampleMs,
          t_reindex_layer_shared_k_ms: reidxSampleSharedMs,
          decoder_only_main_ms: decDecoderOnlyMainMs,
          decoder_only_idx_ms: decDecoderOnlyIdxMs,
          decoder_only_ms: (decDecoderOnlyMainMs || 0) + (decDecoderOnlyIdxMs || 0)
        };
      } else {
        idxEffectiveKeys = (cfg.hsi_pool > 0)
          ? Math.min(N_global_compute, cfg.hsi_pool)
          : ((cfg.C_idx > 1) ? Math.floor(cfg.N / cfg.C_idx) : cfg.N);
        var ntRoleSingle = (cfg.hsi_pool > 0) ? idxRoleReidx : idxRoleFull;
        var singleIdx = evalSingleIdxCall(idxEffectiveKeys, cfg.hsi_pool > 0, Math.ceil(idxEffectiveKeys / idxKeysPerBlock), ntRoleSingle);
        decFlopsIdxLayerReq = singleIdx.flops;
        decFlopsIdxModelReq = L_idx_dec * singleIdx.flops;
        decBytesIdxLayerReq = singleIdx.bytes;
        decBytesIdxScoreWriteReq = singleIdx.score_bytes;
        maxIdxCallFlopsReq = singleIdx.flops;
        maxIdxCallBytesReq = singleIdx.bytes;
        maxIdxCallPeakTflops = singleIdx.role_tflops;
        decIdxAi = decFlopsIdxLayerReq / Math.max(1, decBytesIdxLayerReq);
        decTIdxCompLayerMs = singleIdx.t_comp_ms;
        decTIdxBwLayerMs = singleIdx.t_bw_ms;
        decTIdxLayerMs = singleIdx.t_ms;
        decTIdxLayerSharedKMs = singleIdx.t_shared_k_ms;
        decTIdxTotalMs = L_idx_dec * decTIdxLayerMs;
        decIdxBottleneck = (decTIdxCompLayerMs >= decTIdxBwLayerMs) ? 'COMP' : 'BW';
      }
    }

    var decTSerialTotalMs = decTMainTotalMs + decTIdxTotalMs;

    // Lookahead hiding window (attn_bound.md Table 5.1: m=1 -> 406, m=2 -> 812, m=3 -> 1624 us)
    var lookaheadWindowUs = (cfg.lookahead_layers <= 0)
      ? 0
      : (cfg.lookahead_layers === 1
        ? (cfg.moe_window_us * 0.5)
        : (cfg.moe_window_us * (cfg.lookahead_layers - 1)));

    // =========================================================================
    // 4. FORWARD PREFILL (Exact Discrete Visible Edges + Realistic Roofline)
    // =========================================================================
    var causalFactor = cfg.causal ? 0.5 : 1.0;
    var eDenseLayer = denseEdges(cfg.N, cfg.causal);
    var preFlopsDenseLayer = 2.0 * cfg.H_q * (d_k_dense + d_v_dense) * eDenseLayer;
    var preFlopsDenseTotalReq = cfg.L * preFlopsDenseLayer;

    var isForcedLocalBlock = Boolean(
      !topoInfo && cfg.sparse_enabled && cfg.local_tokens > 0 &&
      cfg.local_swa_window === 0 && !cfg.swa_enabled && cfg.kv_seq_compress === 1
    );

    var T_pre = T_active;
    var eMainSwaLayer = 0.0;
    var eMainFullLayer = 0.0;
    var eMainPreTotal = 0.0;
    var eMainPreGlobalTotal = 0.0;
    var eMainPreLocalSwaTotal = 0.0;
    var eMainBwdTotal = 0.0;
    var eMainBwdGlobalTotal = 0.0;
    var eMainBwdLocalSwaTotal = 0.0;
    var eBwdLayerMax = 0.0;
    var eMainPreLayer = 0.0;
    var eIdxPreTotal = 0.0;
    var eIdxPreFullTotal = 0.0;
    var eIdxPreReidxTotal = 0.0;
    var eIdxPreLayer = 0.0;
    var preFlopsSwaLayer = 0.0;
    var preFlopsFullLayer = 0.0;
    var preFlopsMainLayer = 0.0;
    var preFlopsMainTotalReq = 0.0;
    var preFlopsIdxLayer = 0.0;
    var preFlopsIdxTotalReq = 0.0;
    var sFwdPairingsTopoPreSum = 0.0;
    var sFwdExtraQTopoPreSum = 0.0;
    var hasSparsePreTopo = false;
    var hasSparseBwdTopo = false;
    var kEffTopoAllMax = 0;
    var kEffTopoPreMax = 0;
    var topoPreGroupSpecs = [];
    var topoBwdGroupSpecs = [];

    if (topoInfo) {
      // Prefill executes prefill_stages (e.g., CSA2 20E Encoder); Backward executes ALL 40 layers!
      for (var pgi = 0; pgi < topoInfo.groups.length; pgi++) {
        var pg = topoInfo.groups[pgi];
        var gLocSwaP = (pg.local_swa !== null && pg.local_swa !== undefined) ? pg.local_swa : cfg.local_swa_window;
        var eLocP = (gLocSwaP > 0) ? swaPairs(cfg.N, gLocSwaP, cfg.causal) : 0.0;
        var nFullP = (pg.kv_compress > 1) ? Math.floor(cfg.N / pg.kv_compress) : cfg.N;
        var spP = topoGroupRoleSplit(pg, nFullP, cfg, topoTopk);
        var eGlobFullP = 0.0;
        var eGlobReidxP = 0.0;
        var sPairFullP = 0.0;
        var sPairReidxP = 0.0;
        var kFMax = 0;
        var kRMax = 0;
        if (pg.global_attn) {
          if (spP.full_layers > 0) {
            eGlobFullP = (pg.kv_compress > 1)
              ? compressedGlobalEdges(cfg.N, pg.kv_compress, cfg.sparse_enabled ? spP.t_full : Infinity, cfg.causal)
              : (cfg.sparse_enabled ? tokenCapEdges(cfg.N, spP.t_full, cfg.causal) : eDenseLayer);
            if ((eGlobFullP + eLocP) > eBwdLayerMax) eBwdLayerMax = eGlobFullP + eLocP;
          }
          if (spP.reidx_layers > 0) {
            eGlobReidxP = (pg.kv_compress > 1)
              ? compressedGlobalEdges(cfg.N, pg.kv_compress, cfg.sparse_enabled ? spP.t_reidx : Infinity, cfg.causal)
              : (cfg.sparse_enabled ? tokenCapEdges(cfg.N, spP.t_reidx, cfg.causal) : eDenseLayer);
            if ((eGlobReidxP + eLocP) > eBwdLayerMax) eBwdLayerMax = eGlobReidxP + eLocP;
          }
          if (cfg.sparse_enabled && pg.layers > 0) {
            hasSparseBwdTopo = true;
            kFMax = (spP.full_layers > 0) ? Math.ceil(Math.max(1, spP.t_full) / Math.max(1, cfg.B_k)) : 0;
            kRMax = (spP.reidx_layers > 0) ? Math.ceil(Math.max(1, spP.t_reidx) / Math.max(1, cfg.B_k)) : 0;
            if (Math.max(kFMax, kRMax) > kEffTopoAllMax) kEffTopoAllMax = Math.max(kFMax, kRMax);
            if (spP.full_layers > 0) {
              sPairFullP = compressedBlockSparsePairings(cfg.N, pg.kv_compress, cfg.B_k, Math.max(1, kFMax), cfg.causal);
            }
            if (spP.reidx_layers > 0) {
              sPairReidxP = compressedBlockSparsePairings(cfg.N, pg.kv_compress, cfg.B_k, Math.max(1, kRMax), cfg.causal);
            }
          }
        } else if (pg.layers > 0 && eLocP > eBwdLayerMax) {
          eBwdLayerMax = eLocP;
        }
        if (pg.layers > 0) {
          if (pg.global_attn) {
            if (spP.full_layers > 0) {
              topoBwdGroupSpecs.push({ layers: spP.full_layers, e_glob: eGlobFullP, e_loc: eLocP, sparse_glob: cfg.sparse_enabled, s_pair: sPairFullP });
            }
            if (spP.reidx_layers > 0) {
              topoBwdGroupSpecs.push({ layers: spP.reidx_layers, e_glob: eGlobReidxP, e_loc: eLocP, sparse_glob: cfg.sparse_enabled, s_pair: sPairReidxP });
            }
          } else {
            topoBwdGroupSpecs.push({ layers: pg.layers, e_glob: 0.0, e_loc: eLocP, sparse_glob: false, s_pair: 0.0 });
          }
        }
        var eGrpGlobTotal = spP.full_layers * eGlobFullP + spP.reidx_layers * eGlobReidxP;
        var eGrpLocTotal = pg.layers * eLocP;
        var eGrpTotal = eGrpGlobTotal + eGrpLocTotal;
        eMainBwdTotal += eGrpTotal;
        eMainBwdGlobalTotal += eGrpGlobTotal;
        eMainBwdLocalSwaTotal += eGrpLocTotal;
        if (topoInfo.prefill_groups.indexOf(pg) >= 0) {
          eMainPreTotal += eGrpTotal;
          eMainPreGlobalTotal += eGrpGlobTotal;
          eMainPreLocalSwaTotal += eGrpLocTotal;
          if (pg.layers > 0) {
            if (pg.global_attn) {
              if (spP.full_layers > 0) {
                topoPreGroupSpecs.push({ layers: spP.full_layers, e_glob: eGlobFullP, e_loc: eLocP, sparse_glob: cfg.sparse_enabled, s_pair: sPairFullP });
              }
              if (spP.reidx_layers > 0) {
                topoPreGroupSpecs.push({ layers: spP.reidx_layers, e_glob: eGlobReidxP, e_loc: eLocP, sparse_glob: cfg.sparse_enabled, s_pair: sPairReidxP });
              }
            } else {
              topoPreGroupSpecs.push({ layers: pg.layers, e_glob: 0.0, e_loc: eLocP, sparse_glob: false, s_pair: 0.0 });
            }
          }
          if (pg.global_attn && cfg.sparse_enabled && pg.layers > 0) {
            hasSparsePreTopo = true;
            if (Math.max(kFMax, kRMax) > kEffTopoPreMax) kEffTopoPreMax = Math.max(kFMax, kRMax);
            if (spP.full_layers > 0) {
              sFwdPairingsTopoPreSum += spP.full_layers * sPairFullP;
              sFwdExtraQTopoPreSum += spP.full_layers * Math.max(0.0, sPairFullP - cfg.N);
            }
            if (spP.reidx_layers > 0) {
              sFwdPairingsTopoPreSum += spP.reidx_layers * sPairReidxP;
              sFwdExtraQTopoPreSum += spP.reidx_layers * Math.max(0.0, sPairReidxP - cfg.N);
            }
          }
          if (idxActive && pg.idx_full > 0) {
            var eFullIdxG = (pg.kv_compress > 1)
              ? compressedGlobalEdges(cfg.N, pg.kv_compress, Infinity, cfg.causal)
              : eDenseLayer;
            eIdxPreFullTotal += pg.idx_full * eFullIdxG;
            eIdxPreTotal += pg.idx_full * eFullIdxG;
          }
          if (idxActive && pg.idx_reindex > 0) {
            var reidxCapP = (cfg.hsi_pool > 0) ? cfg.hsi_pool : Infinity;
            var eReidxIdxG = (pg.kv_compress > 1)
              ? compressedGlobalEdges(cfg.N, pg.kv_compress, reidxCapP, cfg.causal)
              : ((cfg.hsi_pool > 0) ? tokenCapEdges(cfg.N, cfg.hsi_pool, cfg.causal) : eDenseLayer);
            if (cfg.hsi_pool > 0) eIdxPreReidxTotal += pg.idx_reindex * eReidxIdxG;
            else eIdxPreFullTotal += pg.idx_reindex * eReidxIdxG;
            eIdxPreTotal += pg.idx_reindex * eReidxIdxG;
          }
        }
      }
      eMainPreLayer = eMainPreTotal / Math.max(1, L_pre);
      preFlopsMainTotalReq = 2.0 * cfg.H_q * (d_k_pre + d_v_pre) * eMainPreTotal;
      preFlopsMainLayer = preFlopsMainTotalReq / Math.max(1, L_pre);
      if (idxActive && L_idx_pre > 0) {
        eIdxPreLayer = eIdxPreTotal / Math.max(1, L_idx_pre);
        preFlopsIdxTotalReq = 2.0 * cfg.H_I * cfg.d_I * eIdxPreTotal;
        preFlopsIdxLayer = preFlopsIdxTotalReq / Math.max(1, L_idx_pre);
      }
    } else if (cfg.swa_enabled) {
      eMainSwaLayer = swaPairs(cfg.N, cfg.swa_window, cfg.causal);
      if (!cfg.sparse_enabled) {
        eMainFullLayer = (cfg.kv_seq_compress > 1)
          ? compressedGlobalEdges(cfg.N, cfg.kv_seq_compress, Infinity, cfg.causal)
          : eDenseLayer;
      } else {
        var swaFullCap = (idxActive && cfg.hsi_pool > 0) ? Math.min(cfg.k * cfg.B_k, cfg.hsi_pool) : (cfg.k * cfg.B_k);
        eMainFullLayer = (cfg.kv_seq_compress > 1)
          ? compressedGlobalEdges(cfg.N, cfg.kv_seq_compress, swaFullCap, cfg.causal)
          : tokenCapEdges(cfg.N, swaFullCap, cfg.causal);
      }
      preFlopsSwaLayer = 2.0 * cfg.H_q * (d_k_pre + d_v_pre) * eMainSwaLayer;
      preFlopsFullLayer = 2.0 * cfg.H_q * (d_k_pre + d_v_pre) * eMainFullLayer;
      eMainPreGlobalTotal = L_full * eMainFullLayer;
      eMainPreLocalSwaTotal = L_swa * eMainSwaLayer;
      eMainPreTotal = eMainPreGlobalTotal + eMainPreLocalSwaTotal;
      eMainBwdGlobalTotal = eMainPreGlobalTotal;
      eMainBwdLocalSwaTotal = eMainPreLocalSwaTotal;
      eMainBwdTotal = eMainPreTotal;
      eBwdLayerMax = Math.max(L_swa > 0 ? eMainSwaLayer : 0, L_full > 0 ? eMainFullLayer : 0);
      eMainPreLayer = eMainPreTotal / Math.max(1, L_pre);
      preFlopsMainTotalReq = L_swa * preFlopsSwaLayer + L_full * preFlopsFullLayer;
      preFlopsMainLayer = preFlopsMainTotalReq / Math.max(1, L_pre);
    } else {
      // Unified global stream (dense / compressed / block-sparse / token-sparse) + additive residual local SWA
      var globPairsLayer = 0.0;
      if (!cfg.sparse_enabled) {
        globPairsLayer = (cfg.kv_seq_compress > 1)
          ? compressedGlobalEdges(cfg.N, cfg.kv_seq_compress, Infinity, cfg.causal)
          : eDenseLayer;
      } else {
        var ntSpCap = (idxActive && cfg.hsi_pool > 0) ? Math.min(cfg.k * cfg.B_k, cfg.hsi_pool) : (cfg.k * cfg.B_k);
        if (cfg.kv_seq_compress > 1) {
          globPairsLayer = compressedGlobalEdges(cfg.N, cfg.kv_seq_compress, ntSpCap, cfg.causal);
        } else if (isForcedLocalBlock && !(idxActive && cfg.hsi_pool > 0 && cfg.k * cfg.B_k > cfg.hsi_pool)) {
          globPairsLayer = cfg.causal
            ? blockSparseEdgesCausal(cfg.N, cfg.B_k, cfg.k)
            : blockSparseEdgesNonCausal(cfg.N, cfg.B_k, cfg.k);
        } else {
          globPairsLayer = tokenCapEdges(cfg.N, ntSpCap, cfg.causal);
        }
      }
      var locSwaPairsLayer = (cfg.local_swa_window > 0) ? swaPairs(cfg.N, cfg.local_swa_window, cfg.causal) : 0.0;
      eMainPreLayer = globPairsLayer + locSwaPairsLayer;
      eMainPreGlobalTotal = L_pre * globPairsLayer;
      eMainPreLocalSwaTotal = L_pre * locSwaPairsLayer;
      eMainPreTotal = L_pre * eMainPreLayer;
      eMainBwdGlobalTotal = cfg.L * globPairsLayer;
      eMainBwdLocalSwaTotal = cfg.L * locSwaPairsLayer;
      eMainBwdTotal = cfg.L * eMainPreLayer;
      eBwdLayerMax = eMainPreLayer;
      preFlopsMainLayer = 2.0 * cfg.H_q * (d_k_pre + d_v_pre) * eMainPreLayer;
      preFlopsMainTotalReq = L_pre * preFlopsMainLayer;
    }

    if (!topoInfo && idxActive && L_idx_pre > 0) {
      if (cfg.causal && isForcedLocalBlock && cfg.B_k >= cfg.C_idx) {
        eIdxPreLayer = blockSparseIdxEdgesCausal(cfg.N, cfg.B_k, cfg.C_idx);
      } else if (cfg.C_idx > 1) {
        eIdxPreLayer = compressedGlobalEdges(cfg.N, cfg.C_idx, Infinity, cfg.causal);
      } else {
        eIdxPreLayer = eDenseLayer;
      }
      eIdxPreTotal = L_idx_pre * eIdxPreLayer;
      // Homogeneous non-topology Prefill scans unbounded history to build candidate pool -> Full-scan role!
      eIdxPreFullTotal = eIdxPreTotal;
      eIdxPreReidxTotal = 0.0;
      preFlopsIdxLayer = 2.0 * cfg.H_I * cfg.d_I * eIdxPreLayer;
      preFlopsIdxTotalReq = L_idx_pre * preFlopsIdxLayer;
    }

    var preFlopsTotalReq = preFlopsMainTotalReq + preFlopsIdxTotalReq;
    // Batch-consistent model Prefill FLOPs (* cfg.B, matching bwd_train.flops_model_total & latency!)
    var preFlopsDenseTotal = cfg.B * preFlopsDenseTotalReq;
    var preFlopsMainTotal = cfg.B * preFlopsMainTotalReq;
    var preFlopsIdxTotal = cfg.B * preFlopsIdxTotalReq;
    var preFlopsTotal = cfg.B * preFlopsTotalReq;
    var preIdxSharePct = (preFlopsIdxTotalReq / Math.max(1, preFlopsTotalReq)) * 100.0;
    var preSpeedupVsDense = (preFlopsTotalReq > 0) ? (preFlopsDenseTotalReq / preFlopsTotalReq) : null;

    var preAsymptoticCap = 1.0;
    if (topoInfo) {
      var quadDenseTopo = topoInfo.total_layers * cfg.H_q * (d_k_dense + d_v_dense);
      var quadMainTopo = (!cfg.sparse_enabled)
        ? (topoInfo.pre_main_kv_weighted_comp * cfg.H_q * (d_k_pre + d_v_pre))
        : 0.0;
      var quadIdxTopo = (idxActive && topoInfo.L_idx_pre_equiv > 0)
        ? (topoInfo.L_idx_pre_equiv * cfg.H_I * cfg.d_I)
        : 0.0;
      preAsymptoticCap = ((quadMainTopo + quadIdxTopo) > 1e-12)
        ? (quadDenseTopo / (quadMainTopo + quadIdxTopo))
        : Infinity;
    } else if (cfg.swa_enabled && !cfg.sparse_enabled) {
      preAsymptoticCap = (L_full === 0) ? Infinity : (cfg.L / L_full) * cfg.kv_seq_compress;
    } else if (!cfg.sparse_enabled && cfg.kv_seq_compress > 1) {
      preAsymptoticCap = (cfg.L / Math.max(1, L_pre)) * cfg.kv_seq_compress;
    } else if (cfg.sparse_enabled) {
      if (idxActive && L_idx_pre > 0) {
        preAsymptoticCap = (cfg.L / L_idx_pre) * ((cfg.C_idx * cfg.H_q * (d_k_dense + d_v_dense)) / (cfg.H_I * cfg.d_I));
      } else {
        preAsymptoticCap = Infinity; // sparse without O(N^2) indexer
      }
    } else if (L_pre < cfg.L) {
      preAsymptoticCap = cfg.L / Math.max(1, L_pre);
    }

    // Forward Traversal Crossover G* (analytical reference, v1v2.md Eq. 4.3-4.4) & exact Prefill Q/KV-Outer bytes selection
    var b1Fwd = precBytes(fwdRes.prec);
    var b2Obuf = precBytes(cfg.obuf_prec);
    var hasActiveSparsePreGlobal = topoInfo
      ? hasSparsePreTopo
      : (cfg.swa_enabled ? Boolean(cfg.sparse_enabled && L_full > 0) : Boolean(cfg.sparse_enabled));
    var hasActiveSparseBwdGlobal = topoInfo
      ? hasSparseBwdTopo
      : (cfg.swa_enabled ? Boolean(cfg.sparse_enabled && L_full > 0) : Boolean(cfg.sparse_enabled));
    var effKNonTopo = (idxActive && cfg.hsi_pool > 0)
      ? Math.min(cfg.k, Math.ceil(cfg.hsi_pool / Math.max(1, cfg.B_k)))
      : cfg.k;
    var kEff = cfg.sparse_enabled
      ? Math.min(effKNonTopo, Math.ceil(Math.max(1, N_global_compute) / cfg.B_k))
      : Math.ceil(Math.max(1, N_global_compute) / cfg.B_k);
    var kEffActive = topoInfo
      ? kEffTopoAllMax
      : ((hasActiveSparsePreGlobal || hasActiveSparseBwdGlobal) ? kEff : 0);
    var kEffPreActive = topoInfo
      ? kEffTopoPreMax
      : (hasActiveSparsePreGlobal ? kEff : 0);
    var dKvStoreFwd = cfg.shared_kv ? cfg.d_k : (cfg.d_k + cfg.d_v);

    var gStarNum = dKvStoreFwd * bKvDecode * Math.max(1, T_active - 1);
    var gStarDen = Math.max(1e-6, kEff * (b1Fwd * cfg.d_k + 2.0 * b2Obuf * cfg.d_v) - b1Fwd * cfg.d_k);
    var gStarFwd = gStarNum / gStarDen;

    // Exact Forward AI for Q-Outer vs KV-Outer (per query head, rho_reuse = 1, using bODec for final O write!)
    var fwdHeadFlops = 2.0 * T_active * (cfg.d_k + cfg.d_v);
    var fwdHeadBytesQ = b1Fwd * cfg.d_k + bODec * cfg.d_v + (dKvStoreFwd * bKvDecode * T_active) / G;
    var fwdHeadBytesKV = kEff * (b1Fwd * cfg.d_k + 2.0 * b2Obuf * cfg.d_v) + bODec * cfg.d_v + (dKvStoreFwd * bKvDecode) / G;
    var aiFwdQOuter = fwdHeadFlops / fwdHeadBytesQ;
    var aiFwdKVOuter = fwdHeadFlops / fwdHeadBytesKV;

    // Prefill Main AI & Bytes:
    // - Dense/SWA/HCA and KV-Outer sparse amortize KV reads across Br query rows; Q-Outer sparse uses kvPosAmort = 1.0.
    // - Contiguous local SWA stream uses its own physical record width (528 B on FP8 hw for FP4s-global CSA2) and Br tile reuse,
    //   while also exporting unamortized local-SWA bytes & BW time for direct comparison.
    // - Forward KV-Outer sparse uses exact compressed-K & pure-SWA-guarded pairings for O_buf + LSE & Q re-reads,
    //   and 'auto' selects the cheaper Prefill branch between exact Q-Outer and KV-Outer predicted bytes!
    var dKvStorePre = (isLatentMode && !isDsaAbsorbedSparse && cfg.d_k_train) ? (d_k_pre + d_v_pre) : (cfg.shared_kv ? d_k_pre : (d_k_pre + d_v_pre));
    var H_kv_pre = (isLatentMode && !isDsaAbsorbedSparse && cfg.d_k_train) ? cfg.H_q : cfg.H_kv;
    var bytesPerRecordMainPre = (isLatentMode && !isDsaAbsorbedSparse && cfg.d_k_train)
      ? (H_kv_pre * dKvStorePre * bKvDecode)
      : bytesPerRecordMainDec;
    var bytesPerRecordSwaLocalPre = (!cfg.swa_enabled && isFp4Kv)
      ? bytesPerRecordSwaLocalDec
      : bytesPerRecordMainPre;
    var localSwaPrefillAmort = Math.max(1, cfg.Br);
    var eMainPreGlobalLayer = eMainPreGlobalTotal / Math.max(1, L_pre);
    var eMainPreLocalSwaLayer = eMainPreLocalSwaTotal / Math.max(1, L_pre);
    var preQoBytesLayer = cfg.N * cfg.H_q * (d_k_pre * bQDec + d_v_pre * bODec);
    var preBytesKvLocalSwaLayer = (eMainPreLocalSwaLayer / localSwaPrefillAmort) * bytesPerRecordSwaLocalPre;
    var preBytesKvLocalSwaUnamortLayer = eMainPreLocalSwaLayer * bytesPerRecordSwaLocalPre;

    var sFwdPairingsLayer = 0.0;
    var sFwdExtraQPairingsLayer = 0.0;
    var sFwdPairingsFullLayer = 0.0;
    if (hasActiveSparsePreGlobal) {
      if (topoInfo) {
        sFwdPairingsLayer = sFwdPairingsTopoPreSum / Math.max(1, L_pre);
        sFwdExtraQPairingsLayer = sFwdExtraQTopoPreSum / Math.max(1, L_pre);
      } else if (cfg.swa_enabled) {
        sFwdPairingsFullLayer = (cfg.kv_seq_compress > 1)
          ? compressedBlockSparsePairings(cfg.N, cfg.kv_seq_compress, cfg.B_k, effKNonTopo, cfg.causal)
          : ((cfg.B_k === 1) ? eMainFullLayer : blockSparseQueryBlockPairings(cfg.N, cfg.B_k, effKNonTopo, cfg.causal));
        sFwdPairingsLayer = (L_full / cfg.L) * sFwdPairingsFullLayer;
        sFwdExtraQPairingsLayer = (L_full / cfg.L) * Math.max(0.0, sFwdPairingsFullLayer - cfg.N);
      } else {
        sFwdPairingsLayer = isForcedLocalBlock
          ? blockSparseQueryBlockPairings(cfg.N, cfg.B_k, effKNonTopo, cfg.causal)
          : ((cfg.kv_seq_compress > 1)
            ? compressedBlockSparsePairings(cfg.N, cfg.kv_seq_compress, cfg.B_k, effKNonTopo, cfg.causal)
            : ((cfg.B_k === 1) ? eMainPreGlobalLayer : blockSparseQueryBlockPairings(cfg.N, cfg.B_k, effKNonTopo, cfg.causal)));
        sFwdExtraQPairingsLayer = Math.max(0.0, sFwdPairingsLayer - cfg.N);
      }
    }
    var preExtraQKvOuterCand = hasActiveSparsePreGlobal ? (sFwdExtraQPairingsLayer * cfg.H_q * d_k_pre * bQDec) : 0.0;
    var prePartialObufCand = hasActiveSparsePreGlobal ? (2.0 * sFwdPairingsLayer * cfg.H_q * (d_v_pre * b2Obuf + 4.0)) : 0.0;
    var preBytesMainQOuter = preQoBytesLayer + eMainPreGlobalLayer * bytesPerRecordMainPre + preBytesKvLocalSwaLayer;
    var preBytesMainKVOuter = preQoBytesLayer + (eMainPreGlobalLayer / Math.max(1, cfg.Br)) * bytesPerRecordMainPre + preBytesKvLocalSwaLayer + preExtraQKvOuterCand + prePartialObufCand;
    var recommendedFwdTraversal = (!hasActiveSparsePreGlobal || preBytesMainQOuter <= preBytesMainKVOuter) ? 'Q-Outer' : 'KV-Outer';
    var effectiveFwdTraversal = (cfg.traversal === 'auto') ? recommendedFwdTraversal : cfg.traversal;

    var kvPosAmort = (hasActiveSparsePreGlobal && effectiveFwdTraversal === 'Q-Outer') ? 1.0 : Math.max(1, cfg.Br);
    var preBytesKvGlobalLayer = (eMainPreGlobalLayer / kvPosAmort) * bytesPerRecordMainPre;
    var preBytesMainWithoutObufLayer = preQoBytesLayer + preBytesKvGlobalLayer + preBytesKvLocalSwaLayer;
    var preExtraQKvOuterBytesLayer = (hasActiveSparsePreGlobal && effectiveFwdTraversal === 'KV-Outer') ? preExtraQKvOuterCand : 0.0;
    var prePartialObufBytesLayer = (hasActiveSparsePreGlobal && effectiveFwdTraversal === 'KV-Outer') ? prePartialObufCand : 0.0;
    var preBytesMainLayer = preBytesMainWithoutObufLayer + preExtraQKvOuterBytesLayer + prePartialObufBytesLayer;
    var preBytesSwaLayer = cfg.swa_enabled ? (preQoBytesLayer + (eMainSwaLayer / Math.max(1, cfg.Br)) * bytesPerRecordMainPre) : 0.0;
    var preFullExtraQ = (cfg.swa_enabled && hasActiveSparsePreGlobal && effectiveFwdTraversal === 'KV-Outer')
      ? (Math.max(0.0, sFwdPairingsFullLayer - cfg.N) * cfg.H_q * d_k_pre * bQDec)
      : 0.0;
    var preFullPartialObuf = (cfg.swa_enabled && hasActiveSparsePreGlobal && effectiveFwdTraversal === 'KV-Outer')
      ? (2.0 * sFwdPairingsFullLayer * cfg.H_q * (d_v_pre * b2Obuf + 4.0))
      : 0.0;
    var preBytesFullLayer = cfg.swa_enabled
      ? (preQoBytesLayer + (eMainFullLayer / kvPosAmort) * bytesPerRecordMainPre + preFullExtraQ + preFullPartialObuf)
      : 0.0;
    var preIdxRoleReidxEff = (cfg.hsi_pool > 0) ? idxRoleReidx : idxRoleFull;
    var preIdxEffReadBytes = (eIdxPreTotal > 0)
      ? ((eIdxPreFullTotal * idxRoleFull.record_read_bytes + eIdxPreReidxTotal * preIdxRoleReidxEff.record_read_bytes) / eIdxPreTotal)
      : idxRoleFull.record_read_bytes;
    var preIdxQBytesLayer = (idxActive && L_idx_pre > 0) ? (cfg.N * cfg.H_I * cfg.d_I * 2.0) : 0.0;
    var preIdxKBytesLayer = (idxActive && L_idx_pre > 0) ? ((eIdxPreLayer / Math.max(1, cfg.Br)) * preIdxEffReadBytes) : 0.0;
    var preBytesIdxLayer = preIdxQBytesLayer + preIdxKBytesLayer;
    var preAiMain = preFlopsMainLayer / Math.max(1, preBytesMainLayer);

    var preCombineExpMult = (cfg.sparse_enabled && effectiveFwdTraversal === 'KV-Outer' && hasActiveSparsePreGlobal)
      ? (1.0 + 1.0 / Math.max(1.0, cfg.B_k))
      : 1.0;
    var preCombineExpMultExact = (hasActiveSparsePreGlobal && effectiveFwdTraversal === 'KV-Outer' && eMainPreLayer > 0)
      ? (1.0 + sFwdPairingsLayer / Math.max(1.0, eMainPreLayer))
      : 1.0;
    var preFlopsPerExpRaw = 2.0 * (d_k_pre + d_v_pre);
    var preFlopsPerExp = preFlopsPerExpRaw / preCombineExpMult;
    var preSfuCap = Math.min(1.0, preFlopsPerExp / fwdRes.r_hw);

    // Pure-compute lower bound (uniform fwdRes.peak_tflops) AND exact per-layer-group 3-wall Roofline:
    // sum_g L_g * max(t_comp_g, t_sfu_g, t_bw_g) prevents underestimating heterogeneous SWA+Global mixes!
    var preMainGroups = [];
    if (topoInfo && topoPreGroupSpecs.length > 0) {
      for (var tpi = 0; tpi < topoPreGroupSpecs.length; tpi++) {
        var tps = topoPreGroupSpecs[tpi];
        var gFlops = 2.0 * cfg.H_q * (d_k_pre + d_v_pre) * (tps.e_glob + tps.e_loc);
        var gKvAmort = (tps.sparse_glob && effectiveFwdTraversal === 'Q-Outer') ? 1.0 : Math.max(1, cfg.Br);
        var gKvGlob = (tps.e_glob / gKvAmort) * bytesPerRecordMainPre;
        var gKvLoc = (tps.e_loc / localSwaPrefillAmort) * bytesPerRecordSwaLocalPre;
        var gExtraQ = (tps.sparse_glob && effectiveFwdTraversal === 'KV-Outer')
          ? (Math.max(0.0, tps.s_pair - cfg.N) * cfg.H_q * d_k_pre * bQDec)
          : 0.0;
        var gPartOb = (tps.sparse_glob && effectiveFwdTraversal === 'KV-Outer')
          ? (2.0 * tps.s_pair * cfg.H_q * (d_v_pre * b2Obuf + 4.0))
          : 0.0;
        preMainGroups.push({
          layers: tps.layers,
          flops_layer: gFlops,
          qo_family_bytes: preQoBytesLayer + gExtraQ + gPartOb,
          kv_family_bytes: gKvGlob + gKvLoc
        });
      }
    } else if (cfg.swa_enabled) {
      if (L_swa > 0) {
        preMainGroups.push({
          layers: L_swa,
          flops_layer: preFlopsSwaLayer,
          qo_family_bytes: preQoBytesLayer,
          kv_family_bytes: (eMainSwaLayer / Math.max(1, cfg.Br)) * bytesPerRecordMainPre
        });
      }
      if (L_full > 0) {
        preMainGroups.push({
          layers: L_full,
          flops_layer: preFlopsFullLayer,
          qo_family_bytes: preQoBytesLayer + preFullExtraQ + preFullPartialObuf,
          kv_family_bytes: (eMainFullLayer / kvPosAmort) * bytesPerRecordMainPre
        });
      }
    } else {
      preMainGroups.push({
        layers: L_pre,
        flops_layer: preFlopsMainLayer,
        qo_family_bytes: preQoBytesLayer + preExtraQKvOuterBytesLayer + prePartialObufBytesLayer,
        kv_family_bytes: preBytesKvGlobalLayer + preBytesKvLocalSwaLayer
      });
    }

    var preTMainCompMs = (preFlopsMainTotal / (fwdRes.peak_tflops * 1e12)) * 1e3;
    var preTIdxCompLowerMs = (preFlopsIdxTotal / (fwdRes.peak_tflops * 1e12)) * 1e3;
    var preTCompLowerMs = preTMainCompMs + preTIdxCompLowerMs;

    var preTMainSfuMs = (preFlopsMainTotal / (preSfuCap * fwdRes.peak_tflops * 1e12)) * 1e3;
    var preTMainBwMs = ((cfg.B * L_pre * preBytesMainLayer) / (hw.bw_gbs * 1e9)) * 1e3;
    var preTMainBwWithoutObufMs = ((cfg.B * L_pre * preBytesMainWithoutObufLayer) / (hw.bw_gbs * 1e9)) * 1e3;
    var preTMainBwUnamortLocalMs = ((cfg.B * L_pre * (preQoBytesLayer + preBytesKvGlobalLayer + preBytesKvLocalSwaUnamortLayer + preExtraQKvOuterBytesLayer + prePartialObufBytesLayer)) / (hw.bw_gbs * 1e9)) * 1e3;
    var preTMainEffMs = 0.0;
    for (var pmgi = 0; pmgi < preMainGroups.length; pmgi++) {
      var pmgItem = preMainGroups[pmgi];
      if (!(pmgItem.layers > 0)) continue;
      var gComp = ((cfg.B * pmgItem.layers * pmgItem.flops_layer) / (fwdRes.peak_tflops * 1e12)) * 1e3;
      var gSfu = ((cfg.B * pmgItem.layers * pmgItem.flops_layer) / (preSfuCap * fwdRes.peak_tflops * 1e12)) * 1e3;
      var gBw = ((cfg.B * pmgItem.layers * (pmgItem.qo_family_bytes + pmgItem.kv_family_bytes)) / (hw.bw_gbs * 1e9)) * 1e3;
      preTMainEffMs += Math.max(gComp, gSfu, gBw);
    }

    var preFlopsIdxFullTotal = cfg.B * 2.0 * cfg.H_I * cfg.d_I * eIdxPreFullTotal;
    var preFlopsIdxReidxTotal = cfg.B * 2.0 * cfg.H_I * cfg.d_I * eIdxPreReidxTotal;
    var preTIdxPrecCompMs = (L_idx_pre > 0)
      ? (((preFlopsIdxFullTotal / (Math.max(1e-6, idxRoleFull.tflops) * 1e12)) + (preFlopsIdxReidxTotal / (Math.max(1e-6, preIdxRoleReidxEff.tflops) * 1e12))) * 1e3)
      : 0.0;
    var preIdxEffPeakTflops = (preFlopsIdxTotal > 0 && preTIdxPrecCompMs > 1e-12)
      ? (preFlopsIdxTotal / (preTIdxPrecCompMs * 1e9))
      : idxRoleFull.tflops;
    var preTIdxBwMs = (L_idx_pre > 0) ? (((cfg.B * L_idx_pre * preBytesIdxLayer) / (hw.bw_gbs * 1e9)) * 1e3) : 0.0;
    var preTIdxEffMs = Math.max(preTIdxPrecCompMs, preTIdxBwMs);

    var preTTotalEffMs = preTMainEffMs + preTIdxEffMs;
    var preTMainMs = preTMainEffMs;
    var preTIdxMs = preTIdxEffMs;
    var preTTotalMs = preTTotalEffMs;
    var preTTotalSfuMs = preTTotalEffMs;

    var preBottleneck = 'COMP';
    if (preTMainBwMs >= Math.max(preTMainCompMs, preTMainSfuMs) && preTMainBwMs > 0) {
      preBottleneck = 'BW';
    } else if (preTMainSfuMs > preTMainCompMs * 1.001) {
      preBottleneck = 'SFU';
    }

    // =========================================================================
    // 5. TRAINING BACKWARD ANALYSIS (Shared Exact Edges, Recompute-P, Fwd/Bwd Split, SMEM/RF)
    // =========================================================================
    var d_k_bwd = isDsaAbsorbedSparse ? cfg.d_k : ((isLatentMode && cfg.d_k_train) ? cfg.d_k_train : cfg.d_k);
    var d_v_bwd = isDsaAbsorbedSparse ? cfg.d_v : ((isLatentMode && cfg.d_v_train) ? cfg.d_v_train : cfg.d_v);
    var H_kv_bwd = isDsaAbsorbedSparse ? cfg.H_kv : ((isLatentMode && cfg.d_k_train) ? cfg.H_q : cfg.H_kv);
    var shared_kv_bwd = isDsaAbsorbedSparse ? cfg.shared_kv : ((isLatentMode && cfg.d_k_train) ? false : cfg.shared_kv);
    var G_bwd = cfg.H_q / H_kv_bwd;

    // Training SMEM/RF strictly matches the actual training backward geometry (d_k_bwd, d_v_bwd);
    // MLA absorbed-geometry SMEM is reported separately as an explicit counterfactual.
    var d_k_smem = d_k_bwd;
    var d_v_smem = d_v_bwd;
    var shared_kv_smem = shared_kv_bwd;

    // Exact Backward GEMM count per query-key pair:
    // Recompute QK^T (2 d_k) + dP (2 d_v) + dV (2 d_v) + dQ (2 d_k) + dK (2 d_k) = 2*(3 d_k + 2 d_v)
    var bwdGemmCoeff = cfg.recompute_p ? (3.0 * d_k_bwd + 2.0 * d_v_bwd) : (2.0 * d_k_bwd + 2.0 * d_v_bwd);
    var bwdToFwdRatio = bwdGemmCoeff / (d_k_bwd + d_v_bwd);

    // Exact Backward edge set shared with Forward Prefill (and all 40L for CED/layer_topology!)
    var L_bwd_total = topoInfo ? topoInfo.total_layers : cfg.L;
    var eBwdLayerAvg = eMainBwdTotal / Math.max(1, L_bwd_total);
    var T_bwd_eff = eBwdLayerAvg / Math.max(1, cfg.N);
    var bwdFlopsTokLayer = 2.0 * cfg.H_q * T_bwd_eff * bwdGemmCoeff;
    var bwdFlopsModelTotal = cfg.B * 2.0 * cfg.H_q * bwdGemmCoeff * eMainBwdTotal;

    // Forward Traversal Crossover G* and effectiveFwdTraversal already computed above in Section 4.

    // Precision-aware Backward Dimensionless Crossover (G / B_k)*:
    // Q-Outer inner <= KV-Outer inner <=> (G / B_k) >= (b + 8)*d_s / (b*(d_k+d_v) + 8*d_k)
    var bBwd = precBytes(bwdRes.prec);
    var dKvIoBwd = shared_kv_bwd ? d_k_bwd : (d_k_bwd + d_v_bwd);
    var gOverBkActual = G_bwd / cfg.B_k;
    var bwdCrossDen = Math.max(1e-6, bBwd * (d_k_bwd + d_v_bwd) + 8.0 * d_k_bwd);
    var gOverBkStarShared = ((bBwd + 8.0) * d_k_bwd) / bwdCrossDen;
    var gOverBkStarSep = ((bBwd + 8.0) * (d_k_bwd + d_v_bwd)) / bwdCrossDen;
    var gOverBkStar = shared_kv_bwd ? gOverBkStarShared : gOverBkStarSep;

    // Exact Backward IO per token per layer for BOTH Q-Outer and KV-Outer:
    // - Saved-P peak checks the HEAVIEST single layer (eBwdLayerMax) while avg IO uses eBwdLayerAvg.
    // - Dense SWA/local streams ALWAYS preserve Br tile reuse (qTileAmort=Br), while sparse global
    //   streams use qTileAmort=1, so heterogeneous SWA+Global Q-Outer bytes are strictly additive!
    // - Block-sparse KV-Outer counts exact non-empty (query, block) pairings S = sum min(ceil(i/B_k), k).
    var qTileAmort = hasActiveSparseBwdGlobal ? 1.0 : Math.max(1, cfg.Br);
    var brBwdAmort = Math.max(1, cfg.Br);
    var bcBwdAmort = Math.max(1, cfg.Bc);
    var tBwdGlobPerTok = (eMainBwdGlobalTotal / Math.max(1, L_bwd_total)) / Math.max(1, cfg.N);
    var tBwdLocPerTok = (eMainBwdLocalSwaTotal / Math.max(1, L_bwd_total)) / Math.max(1, cfg.N);
    var tBwdQAmortPerTok = (tBwdGlobPerTok / qTileAmort) + (tBwdLocPerTok / brBwdAmort);
    var kvOuterPairingsPerTok;
    if (isForcedLocalBlock) {
      kvOuterPairingsPerTok = blockSparseQueryBlockPairings(cfg.N, cfg.B_k, effKNonTopo, cfg.causal) / Math.max(1, cfg.N);
    } else if (hasActiveSparseBwdGlobal) {
      var globBwdPerTok = tBwdGlobPerTok;
      var locBwdPerTok = tBwdLocPerTok;
      if (cfg.B_k === 1) {
        kvOuterPairingsPerTok = globBwdPerTok + (locBwdPerTok / bcBwdAmort);
      } else if (topoInfo) {
        var topoPairSum = 0.0;
        for (var bti = 0; bti < topoInfo.groups.length; bti++) {
          var bg = topoInfo.groups[bti];
          if (bg.global_attn && bg.layers > 0) {
            var nGlobB = (bg.kv_compress > 1) ? Math.floor(cfg.N / bg.kv_compress) : cfg.N;
            var spB = topoGroupRoleSplit(bg, nGlobB, cfg, topoTopk);
            if (spB.full_layers > 0) {
              var kGrpBF = Math.max(1, Math.ceil(spB.t_full / Math.max(1, cfg.B_k)));
              topoPairSum += spB.full_layers * (compressedBlockSparsePairings(cfg.N, bg.kv_compress, cfg.B_k, kGrpBF, cfg.causal) / Math.max(1, cfg.N));
            }
            if (spB.reidx_layers > 0) {
              var kGrpBR = Math.max(1, Math.ceil(spB.t_reidx / Math.max(1, cfg.B_k)));
              topoPairSum += spB.reidx_layers * (compressedBlockSparsePairings(cfg.N, bg.kv_compress, cfg.B_k, kGrpBR, cfg.causal) / Math.max(1, cfg.N));
            }
          }
        }
        kvOuterPairingsPerTok = (topoPairSum / Math.max(1, L_bwd_total)) + (locBwdPerTok / bcBwdAmort);
      } else if (cfg.swa_enabled) {
        var fullPairPerTok = (L_full > 0)
          ? (compressedBlockSparsePairings(cfg.N, cfg.kv_seq_compress, cfg.B_k, effKNonTopo, cfg.causal) / Math.max(1, cfg.N))
          : 0.0;
        kvOuterPairingsPerTok = ((L_full * fullPairPerTok) / Math.max(1, L_bwd_total)) + (locBwdPerTok / bcBwdAmort);
      } else {
        kvOuterPairingsPerTok = (compressedBlockSparsePairings(cfg.N, cfg.kv_seq_compress, cfg.B_k, effKNonTopo, cfg.causal) / Math.max(1, cfg.N)) +
          (locBwdPerTok / bcBwdAmort);
      }
    } else {
      kvOuterPairingsPerTok = T_bwd_eff / bcBwdAmort;
    }

    var bwdPReadBytes = cfg.recompute_p ? 0.0 : (cfg.H_q * T_bwd_eff * bBwd);
    var pSavedLayerAvgGib = cfg.recompute_p ? 0.0 : ((cfg.B * cfg.H_q * eBwdLayerAvg * bBwd) / GIB);
    var pSavedLayerPeakGib = cfg.recompute_p ? 0.0 : ((cfg.B * cfg.H_q * eBwdLayerMax * bBwd) / GIB);
    var pSavedModelTotalGib = cfg.recompute_p ? 0.0 : ((cfg.B * cfg.H_q * eMainBwdTotal * bBwd) / GIB);
    var pSavedLayerGib = pSavedLayerPeakGib;

    var bwdQInnerReadBytes = H_kv_bwd * tBwdQAmortPerTok * dKvIoBwd * bBwd + bwdPReadBytes;
    var bwdQAtomicBytes = H_kv_bwd * tBwdQAmortPerTok * dKvIoBwd * 8.0;
    var bwdQOuterBytes = cfg.H_q * (2.0 * d_k_bwd + d_v_bwd) * bBwd;
    var bwdQInnerTotalBytes = bwdQInnerReadBytes + bwdQAtomicBytes;
    var bwdQTotalBytes = bwdQInnerTotalBytes + bwdQOuterBytes;
    var bwdAiQInner = bwdFlopsTokLayer / Math.max(1, bwdQInnerTotalBytes);
    var bwdAiQTotal = bwdFlopsTokLayer / Math.max(1, bwdQTotalBytes);

    var bwdKVInnerReadBytes = (cfg.H_q * kvOuterPairingsPerTok) * (d_k_bwd + d_v_bwd) * bBwd + bwdPReadBytes;
    var bwdKVAtomicBytes = (cfg.H_q * kvOuterPairingsPerTok) * d_k_bwd * 8.0;
    var bwdKVOuterBytes = H_kv_bwd * 2.0 * dKvIoBwd * bBwd;
    var bwdKVInnerTotalBytes = bwdKVInnerReadBytes + bwdKVAtomicBytes;
    var bwdKVTotalBytes = bwdKVInnerTotalBytes + bwdKVOuterBytes;
    var bwdAiKVInner = bwdFlopsTokLayer / Math.max(1, bwdKVInnerTotalBytes);
    var bwdAiKVTotal = bwdFlopsTokLayer / Math.max(1, bwdKVTotalBytes);

    // Choose Backward traversal by exact total IO (precision-aware, fixes FP8 & dense edge cases!)
    var recommendedTraversal = (bwdQTotalBytes <= bwdKVTotalBytes) ? 'Q-Outer' : 'KV-Outer';
    var effectiveTraversal = (cfg.traversal === 'auto') ? recommendedTraversal : cfg.traversal;

    // Selected traversal metrics
    var bwdActiveInnerAi = (effectiveTraversal === 'Q-Outer') ? bwdAiQInner : bwdAiKVInner;
    var bwdActiveTotalAi = (effectiveTraversal === 'Q-Outer') ? bwdAiQTotal : bwdAiKVTotal;
    var bwdActiveTotalBytes = (effectiveTraversal === 'Q-Outer') ? bwdQTotalBytes : bwdKVTotalBytes;
    var bwdActiveTotalIoMib = bwdActiveTotalBytes / MIB;
    var bwdActiveAtomicMib = ((effectiveTraversal === 'Q-Outer') ? bwdQAtomicBytes : bwdKVAtomicBytes) / MIB;
    var bwdAtomicSharePct = (bwdActiveAtomicMib / Math.max(1e-9, bwdActiveTotalIoMib)) * 100.0;
    var bwdTraversalIoRatio = bwdKVTotalBytes / Math.max(1, bwdQTotalBytes); // >1 means Q-Outer wins

    // Shared-KV Atomic Write Savings & Sink Block 0 Contention (v1v2.md Sec 4.5)
    var atomicSavingsPct = shared_kv_bwd ? ((d_v_bwd / (d_k_bwd + d_v_bwd)) * 100.0) : 0.0;
    var sinkBlockKib = (cfg.B_k * dKvIoBwd * 4.0) / KIB;
    var sinkAtomicSepScalar = (cfg.N / cfg.cp_size) * cfg.B_k * (d_k_bwd + d_v_bwd);
    var sinkVecFactor = cfg.fake_accumulator ? 4.0 : 1.0;
    var sinkSharedFactor = shared_kv_bwd ? ((d_k_bwd + d_v_bwd) / d_k_bwd) : 1.0;
    var sinkTotalReductionX = sinkSharedFactor * sinkVecFactor;
    var sinkAtomicActual = sinkAtomicSepScalar / sinkTotalReductionX;
    var sinkContentionApplicable = Boolean(cfg.sparse_enabled && effectiveTraversal === 'Q-Outer');

    // Shared-KV slice & Rotary-Free d_R validation (d_v <= d_k always; d_v <= d_k - d_R when !vo_rope, incl. d_R === 0!)
    var sharedKvSliceViolation = Boolean(cfg.shared_kv && cfg.d_v > cfg.d_k);
    var rotaryFreeViolation = Boolean(cfg.shared_kv && (cfg.d_v > cfg.d_k || (!cfg.vo_rope && cfg.d_v > (cfg.d_k - cfg.d_R))));

    // O_buf + LSE_buf Peak Memory driven by INDEPENDENT Forward traversal & active prefill sparse layers!
    // Also export full-stack counterfactual peak (kEffActive across all layers) for training reference.
    var oBufUnchunkedGib = (cfg.B * kEffPreActive * cfg.N * cfg.H_q * d_v_bwd * b2Obuf) / GIB;
    var lseBufUnchunkedGib = (cfg.B * kEffPreActive * cfg.N * cfg.H_q * 4.0) / GIB;
    var oBufChunkedGib = (cfg.chunk_Nc > 0 && cfg.chunk_Nc < cfg.N)
      ? (cfg.B * kEffPreActive * cfg.chunk_Nc * cfg.H_q * d_v_bwd * b2Obuf) / GIB
      : oBufUnchunkedGib;
    var lseBufChunkedGib = (cfg.chunk_Nc > 0 && cfg.chunk_Nc < cfg.N)
      ? (cfg.B * kEffPreActive * cfg.chunk_Nc * cfg.H_q * 4.0) / GIB
      : lseBufUnchunkedGib;
    var oBufActiveGib = (hasActiveSparsePreGlobal && effectiveFwdTraversal === 'KV-Outer') ? oBufChunkedGib : 0.0;
    var lseBufActiveGib = (hasActiveSparsePreGlobal && effectiveFwdTraversal === 'KV-Outer') ? lseBufChunkedGib : 0.0;
    var partialBufActiveGib = oBufActiveGib + lseBufActiveGib;
    var fullStackNUse = (cfg.chunk_Nc > 0 && cfg.chunk_Nc < cfg.N) ? cfg.chunk_Nc : cfg.N;
    var partialBufFullStackGib = (hasActiveSparseBwdGlobal && effectiveFwdTraversal === 'KV-Outer')
      ? ((cfg.B * kEffActive * fullStackNUse * cfg.H_q * (d_v_bwd * b2Obuf + 4.0)) / GIB)
      : 0.0;
    var oBufIsCounterfactual = !(hasActiveSparsePreGlobal && effectiveFwdTraversal === 'KV-Outer');
    var fwdBwdTraversalSplit = (effectiveFwdTraversal !== effectiveTraversal);

    // On-Chip SMEM & RF Analysis: active (Br, Bc), low-SMEM (64, 32), and MLA absorbed counterfactual
    var smemActive = computeSmemFootprint(cfg.Br, cfg.Bc, d_k_smem, d_v_smem, shared_kv_smem, cfg.double_buffer, bBwd);
    var smemLowTile = computeSmemFootprint(64, 32, d_k_smem, d_v_smem, shared_kv_smem, true, bBwd);
    var smemLowSingle = computeSmemFootprint(64, 32, d_k_smem, d_v_smem, shared_kv_smem, false, bBwd);
    var smemNonAbsorbed = (isLatentMode && cfg.d_k_train)
      ? computeSmemFootprint(cfg.Br, cfg.Bc, cfg.d_k_train, cfg.d_v_train, false, cfg.double_buffer, bBwd)
      : null;
    var smemAbsorbedCounterfactual = (isLatentMode && !isDsaAbsorbedSparse)
      ? computeSmemFootprint(cfg.Br, cfg.Bc, cfg.d_k, cfg.d_v, cfg.shared_kv, cfg.double_buffer, bBwd)
      : null;

    var smemHeadroomKib = hw.smem_kib - smemActive.smem_cons_kib;
    var smemHeadroomTightKib = hw.smem_kib - smemActive.smem_tight_kib;
    var accLimitKib = Math.max(hw.rf_kib, hw.tmem_kib);
    var rfHeadroomKib = accLimitKib - smemActive.rf_cons_kib;

    var smemStatus = 'PASS';
    if (smemActive.smem_tight_kib > hw.smem_kib || smemActive.rf_tight_kib > accLimitKib) {
      smemStatus = 'SPILL';
    } else if (smemActive.smem_cons_kib > hw.smem_kib || smemActive.rf_cons_kib > accLimitKib || smemHeadroomKib < 16.0) {
      smemStatus = 'WARN';
    }
    var lowTileFits100Kib = (smemLowTile.smem_tight_kib <= 100.0);
    var smemHeadroomBelowReduceBuf = (smemStatus !== 'SPILL') && (smemHeadroomKib < smemActive.tma_reduce_kib);
    // TMA Fake Accumulator recommendation strictly gated on hardware TMA support (hw.has_tma)!
    var needsFakeAccumulator = Boolean(hw.has_tma && smemHeadroomBelowReduceBuf);

    // Backward Attainable TFLOPS & Exact Per-Layer-Group Latency (when !recompute_p, no SFU exp2 recompute!)
    var bwdFlopsPerExp = cfg.recompute_p ? (2.0 * bwdGemmCoeff) : Infinity;
    var bwdSfuCap = cfg.recompute_p ? Math.min(1.0, bwdFlopsPerExp / bwdRes.r_hw) : 1.0;
    var bwdPBw = (hw.bw_gbs / 1000.0) * bwdActiveTotalAi;
    var bwdPSfu = bwdSfuCap * bwdRes.peak_tflops;

    var emptyVisibleSet = Boolean(eMainPreTotal <= 0 || eMainBwdTotal <= 0);
    var bwdGroupSpecs = [];
    if (topoInfo && topoBwdGroupSpecs.length > 0) {
      for (var tbi = 0; tbi < topoBwdGroupSpecs.length; tbi++) {
        var tbs = topoBwdGroupSpecs[tbi];
        var gTGlob = tbs.e_glob / Math.max(1, cfg.N);
        var gTLoc = tbs.e_loc / Math.max(1, cfg.N);
        var gPairTok = tbs.sparse_glob
          ? ((cfg.B_k === 1 ? gTGlob : (tbs.s_pair / Math.max(1, cfg.N))) + (gTLoc / bcBwdAmort))
          : ((gTGlob + gTLoc) / bcBwdAmort);
        bwdGroupSpecs.push({
          layers: tbs.layers,
          e_glob: tbs.e_glob,
          e_loc: tbs.e_loc,
          q_amort_tok: (gTGlob / (tbs.sparse_glob ? 1.0 : brBwdAmort)) + (gTLoc / brBwdAmort),
          kv_pair_tok: gPairTok
        });
      }
    } else if (cfg.swa_enabled) {
      if (L_swa > 0) {
        var tSwaTok = eMainSwaLayer / Math.max(1, cfg.N);
        bwdGroupSpecs.push({
          layers: L_swa,
          e_glob: 0.0,
          e_loc: eMainSwaLayer,
          q_amort_tok: tSwaTok / brBwdAmort,
          kv_pair_tok: tSwaTok / bcBwdAmort
        });
      }
      if (L_full > 0) {
        var tFulTok = eMainFullLayer / Math.max(1, cfg.N);
        var fulPairTok = cfg.sparse_enabled
          ? ((cfg.B_k === 1) ? tFulTok : (compressedBlockSparsePairings(cfg.N, cfg.kv_seq_compress, cfg.B_k, effKNonTopo, cfg.causal) / Math.max(1, cfg.N)))
          : (tFulTok / bcBwdAmort);
        bwdGroupSpecs.push({
          layers: L_full,
          e_glob: eMainFullLayer,
          e_loc: 0.0,
          q_amort_tok: tFulTok / (cfg.sparse_enabled ? 1.0 : brBwdAmort),
          kv_pair_tok: fulPairTok
        });
      }
    } else {
      bwdGroupSpecs.push({
        layers: L_bwd_total,
        e_glob: eMainBwdGlobalTotal / Math.max(1, L_bwd_total),
        e_loc: eMainBwdLocalSwaTotal / Math.max(1, L_bwd_total),
        q_amort_tok: tBwdQAmortPerTok,
        kv_pair_tok: kvOuterPairingsPerTok
      });
    }

    var bwdTMainMs = 0.0;
    if (bwdFlopsModelTotal > 0) {
      for (var bgi2 = 0; bgi2 < bwdGroupSpecs.length; bgi2++) {
        var bgSpec = bwdGroupSpecs[bgi2];
        if (!(bgSpec.layers > 0)) continue;
        var eGrpL = bgSpec.e_glob + bgSpec.e_loc;
        if (!(eGrpL > 0)) continue;
        var tGrpEff = eGrpL / Math.max(1, cfg.N);
        var flGrpTok = 2.0 * cfg.H_q * tGrpEff * bwdGemmCoeff;
        var pReadGrp = cfg.recompute_p ? 0.0 : (cfg.H_q * tGrpEff * bBwd);
        var qTotGrp = H_kv_bwd * bgSpec.q_amort_tok * dKvIoBwd * (bBwd + 8.0) + pReadGrp + bwdQOuterBytes;
        var kvTotGrp = (cfg.H_q * bgSpec.kv_pair_tok) * ((d_k_bwd + d_v_bwd) * bBwd + d_k_bwd * 8.0) + pReadGrp + bwdKVOuterBytes;
        var actBytesGrp = (effectiveTraversal === 'Q-Outer') ? qTotGrp : kvTotGrp;
        var aiGrp = flGrpTok / Math.max(1, actBytesGrp);
        var attGrp = Math.min(bwdRes.peak_tflops, (hw.bw_gbs / 1000.0) * aiGrp, bwdPSfu);
        var flGrpModel = cfg.B * bgSpec.layers * 2.0 * cfg.H_q * bwdGemmCoeff * eGrpL;
        if (attGrp > 0) bwdTMainMs += (flGrpModel / (attGrp * 1e12)) * 1e3;
      }
    }
    var bwdAttainableTflops = (bwdFlopsModelTotal > 0 && bwdTMainMs > 1e-12)
      ? ((bwdFlopsModelTotal / (bwdTMainMs * 1e-3)) / 1e12)
      : Math.min(bwdRes.peak_tflops, bwdPBw, bwdPSfu);
    // KL backward teacher QK^T support strictly excludes forced local block (causal & non-causal!) / local SWA!
    var eKlTotal = 0.0;
    if (cfg.kl_bwd_enabled && cfg.sparse_enabled && idxActive) {
      if (isForcedLocalBlock) {
        var qFullKl = Math.floor(cfg.N / cfg.B_k);
        var remKl = cfg.N - qFullKl * cfg.B_k;
        var eForcedLocalLayer = cfg.causal
          ? (qFullKl * (0.5 * cfg.B_k * (cfg.B_k + 1.0)) + 0.5 * remKl * (remKl + 1.0))
          : (qFullKl * (cfg.B_k * cfg.B_k) + remKl * remKl);
        eKlTotal = (cfg.k <= 1) ? 0.0 : Math.max(0.0, eMainBwdTotal - L_bwd_total * eForcedLocalLayer);
      } else {
        eKlTotal = Math.max(0.0, eMainBwdGlobalTotal);
      }
    }
    var klBwdRatio = (eKlTotal > 0 && eMainBwdTotal > 0)
      ? ((d_k_bwd * eKlTotal) / (bwdGemmCoeff * eMainBwdTotal))
      : 0.0;
    var bwdFlopsKlTotal = (eKlTotal > 0) ? (cfg.B * 2.0 * cfg.H_q * d_k_bwd * eKlTotal) : 0.0;
    var tKlEff = (eKlTotal / Math.max(1, L_bwd_total)) / Math.max(1, cfg.N);
    var klBytesTokLayer = cfg.H_q * d_k_bwd * bBwd + H_kv_bwd * (tKlEff / qTileAmort) * d_k_bwd * bBwd;
    var klAi = (tKlEff > 0) ? ((2.0 * cfg.H_q * tKlEff * d_k_bwd) / Math.max(1, klBytesTokLayer)) : 0.0;
    var bwdKlSfuCap = Math.min(1.0, (2.0 * d_k_bwd) / Math.max(1.0, bwdRes.r_hw));
    var bwdKlPerfTflops = Math.max(1e-6, Math.min(bwdRes.peak_tflops, bwdKlSfuCap * bwdRes.peak_tflops, (hw.bw_gbs / 1000.0) * klAi));
    var bwdTKlMs = (bwdFlopsKlTotal > 0) ? ((bwdFlopsKlTotal / (bwdKlPerfTflops * 1e12)) * 1e3) : 0.0;
    var bwdTTotalMs = bwdTMainMs + bwdTKlMs;

    var bwdBottleneck = 'COMP';
    if (smemStatus === 'SPILL') {
      bwdBottleneck = 'SMEM_SPILL';
    } else if (bwdPBw < Math.min(bwdRes.peak_tflops, bwdPSfu)) {
      bwdBottleneck = 'BW';
    } else if (bwdPSfu < bwdRes.peak_tflops) {
      bwdBottleneck = 'SFU';
    }

    // VO-RoPE Low-Precision Error Amplification (v1v2.md Eq. 4.1 & Table 6.2; inactive when d_R === 0!)
    var uBf16 = Math.pow(2, -8);
    var uFp8 = Math.pow(2, -4);
    var rfErrBf16Pct = KAPPA * uBf16 * 100.0; // 0.166%
    var rfErrFp8Pct = KAPPA * uFp8 * 100.0;   // 2.654%
    var voRhoLevels = [1, 10, 100, 1000, 10000];
    var voSweep = [];
    for (var vi = 0; vi < voRhoLevels.length; vi++) {
      var rho = voRhoLevels[vi];
      voSweep.push({
        rho_ch: rho,
        rf_bf16_pct: rfErrBf16Pct,
        rf_fp8_pct: rfErrFp8Pct,
        vorope_bf16_full_pct: KAPPA * uBf16 * rho * 100.0,
        vorope_bf16_fused_pct: (KAPPA * uBf16 * rho * 100.0) / Math.SQRT2,
        vorope_fp8_full_pct: KAPPA * uFp8 * rho * 100.0,
        vorope_fp8_fused_pct: (KAPPA * uFp8 * rho * 100.0) / Math.SQRT2
      });
    }
    var voRopeEffective = Boolean(cfg.vo_rope && cfg.d_R > 0);
    var voRopeContradictionNote = (cfg.vo_rope && cfg.d_R === 0)
      ? 'd_R=0 无旋转维度, VO-RoPE 逆旋转误差项自动失效'
      : '';
    var voRopeAnalysis = {
      enabled: voRopeEffective,
      requested: cfg.vo_rope,
      contradiction_note: voRopeContradictionNote,
      bf16_err_at_1e3_pct: voRopeEffective ? (KAPPA * uBf16 * 1000 * 100.0) : rfErrBf16Pct,
      fp8_err_at_1e3_pct: voRopeEffective ? (KAPPA * uFp8 * 1000 * 100.0) : rfErrFp8Pct,
      bf16_err_at_1e4_pct: voRopeEffective ? (KAPPA * uBf16 * 10000 * 100.0) : rfErrBf16Pct,
      fp8_err_at_1e4_pct: voRopeEffective ? (KAPPA * uFp8 * 10000 * 100.0) : rfErrFp8Pct,
      status: voRopeEffective ? 'fail' : 'pass',
      sweep: voSweep
    };

    // =========================================================================
    // 6. MEMORY, STORAGE, SSD 4 KiB RAF, PCIe OFFLOAD, UNIFIED LOOKAHEAD & TP/CP
    // =========================================================================
    var bytesPerTokLayerMain = bytesPerRecordMainStorage / cfg.kv_seq_compress;
    var L_idx_storage = topoInfo
      ? (idxActive ? topoInfo.L_kv_equiv : 0)
      : (idxActive ? ((cfg.hsi_pool > 0) ? L_global_kv : Math.ceil(L_idx_dec - 1e-9)) : 0);
    var bytesPerTokLayerIdx = idxActive ? (bytesPerRecordIdxStorage / cfg.C_idx) : 0;

    var mainGlobal1xGib = 0.0;
    var idxGlobal1xGib = 0.0;
    var kvGibSwaSingle = 0.0;
    if (topoInfo) {
      mainGlobal1xGib = topoInfo.main_global_bytes_single / GIB;
      idxGlobal1xGib = topoInfo.idx_global_bytes_single / GIB;
      kvGibSwaSingle = topoInfo.swa_bytes_single / GIB;
    } else {
      mainGlobal1xGib = (L_global_kv * N_global_storage_slots * bytesPerRecordMainStorage) / GIB;
      idxGlobal1xGib = (L_idx_storage * N_idx_storage_slots * bytesPerRecordIdxStorage) / GIB;
      if (cfg.swa_enabled) {
        kvGibSwaSingle = (L_swa * Math.min(cfg.N, cfg.swa_window) * bytesPerRecordMainStorage) / GIB;
      } else if (cfg.local_swa_window > 0) {
        kvGibSwaSingle = (cfg.L * Math.min(cfg.N, cfg.local_swa_window) * bytesPerRecordSwaLocalStorage) / GIB;
      }
    }
    var kvGibGlobalSingle = mainGlobal1xGib + idxGlobal1xGib;
    var bytesPerTokGlobal = (kvGibGlobalSingle * GIB) / cfg.N;
    var kvGibFullSingle = kvGibGlobalSingle + kvGibSwaSingle;
    var bytesPerTokModelFull = (kvGibFullSingle * GIB) / cfg.N;

    // Per-stream effective HBM footprint if hardware lacks native FP8 and pre-expands FP8 streams to BF16
    // (does NOT multiply FP4s indexer or unrelated streams by 2x!)
    var mainHbmScale = kvPrecFallback
      ? (recordElemBytes(dKvStoreMem, effectiveKvPrec) / Math.max(1e-6, recordElemBytes(dKvStoreMem, kvPrecReq)))
      : 1.0;
    var idxPrecFallback = Boolean(idxActive && (idxRoleFull.fallback || idxRoleReidx.fallback));
    var idxHbmScale = idxPrecFallback
      ? (idxRoleFull.record_read_bytes / Math.max(1e-6, bytesPerRecordIdxStorage))
      : 1.0;
    var swaHbmScale = (cfg.swa_enabled || !isFp4Kv)
      ? mainHbmScale
      : (hw.native_fp8 ? 1.0 : (bytesPerRecordSwaLocalDec / Math.max(1e-6, bytesPerRecordSwaLocalStorage)));
    var kvGibEffectiveHbmSingle =
      mainGlobal1xGib * mainHbmScale +
      idxGlobal1xGib * idxHbmScale +
      kvGibSwaSingle * swaHbmScale;

    // SSD 4 KiB Physical Page Alignment & RAF (computed before physical KV source inventory)
    var blockBytesAllGroups = Math.max(1, cfg.B_k) * bytesPerRecordMainStorage;
    var blockBytesPerGroup = Math.max(1, cfg.B_k) * (bytesPerRecordMainStorage / Math.max(1, cfg.H_kv));
    var blockBytes = (cfg.sparse_enabled && gSel > 1) ? blockBytesPerGroup : blockBytesAllGroups;
    var ssdPagesPerBlock = Math.ceil(blockBytes / SSD_PAGE);
    var ssdRaf = (ssdPagesPerBlock * SSD_PAGE) / blockBytes;
    var ssdRafPackedExpected = expectedPackedRaf(blockBytes);
    var ssdWastePct = (1.0 - 1.0 / ssdRaf) * 100.0;
    var effPcieRaf = cfg.sparse_enabled ? ssdRaf : 1.0;

    // MFlashKV SSD Offload HBM Residency Model + Single Ordered Physical kvSources[] for layer_topology!
    var ssdOffloadActive = Boolean(cfg.ssd_offload);
    var singleIdxCalls = topoInfo ? topoInfo.L_idx_dec_calls : L_idx_dec;
    var qHotTokens = Math.min(cfg.N, 32768);
    var T_pcie_entries = cfg.swa_enabled ? T_full_dec : T_global_dec;
    var workingSetEntries = Math.min(Math.max(1, N_global_compute), (cfg.N_q * T_pcie_entries) / Math.max(1e-6, rhoReuse));
    // Exact integer hot-pool slot count matching physical storage slot rule (never exceeds backing!)
    var qHotSlots = Math.min(
      N_global_storage_slots,
      (cfg.kv_seq_compress > 1)
        ? ((cfg.local_swa_window >= cfg.kv_seq_compress) ? Math.floor(qHotTokens / cfg.kv_seq_compress) : Math.ceil(qHotTokens / cfg.kv_seq_compress))
        : qHotTokens
    );
    var qHotEntries = qHotSlots;
    var hitRatePhysicalCap = (cfg.N <= qHotTokens) ? 1.0 : Math.min(1.0, qHotEntries / Math.max(1.0, workingSetEntries));
    var lruHitRateIfOffload = (cfg.N <= qHotTokens) ? 1.0 : Math.min(cfg.lru_hit_rate, hitRatePhysicalCap);
    var effectiveLruHitRate = ssdOffloadActive ? lruHitRateIfOffload : 0.0;
    var lruHitRateClamped = Boolean(ssdOffloadActive && cfg.N > qHotTokens && cfg.lru_hit_rate > hitRatePhysicalCap + 1e-9);
    var pcieMissRateIfOffload = 1.0 - lruHitRateIfOffload;
    var pcieMissRate = ssdOffloadActive ? pcieMissRateIfOffload : 0.0;

    var kvSources = null;
    var L_resident = Math.min(L_global_kv, Math.max(0, cfg.lookahead_layers));
    var L_offloaded = Math.max(0, L_global_kv - L_resident);
    var L_res_sources = Math.min(L_kv_physical_sources, Math.max(0, cfg.lookahead_layers));
    var L_off_sources = Math.max(0, L_kv_physical_sources - L_res_sources);
    var L_offloaded_fetch = L_offloaded;
    var residentMainGib = (L_global_kv > 0) ? (mainGlobal1xGib * (L_resident / L_global_kv)) : 0.0;
    var residentIdxGib = idxGlobal1xGib;
    var offloadedMainGibIfOff = (L_global_kv > 0) ? (mainGlobal1xGib * (L_offloaded / L_global_kv)) : 0.0;
    var hotPoolGib = Math.min(offloadedMainGibIfOff, (L_offloaded * qHotSlots * bytesPerRecordMainStorage) / GIB);
    var pcieStepBytesIfOffload = cfg.B * L_offloaded_fetch * workingSetEntries * bytesPerRecordMainStorage * effPcieRaf * pcieMissRateIfOffload;
    var pcieStepBytesColdMissIfOffload = cfg.B * L_offloaded_fetch * workingSetEntries * bytesPerRecordMainStorage * effPcieRaf;
    var pcieStepBytesUpperIfOffload = pcieStepBytesIfOffload;
    var bytesPerTokSsdWriteIfOffload = L_offloaded * bytesPerTokLayerMain;

    if (topoInfo) {
      kvSources = [];
      var topoResEquiv = 0.0, topoOffEquiv = 0.0;
      var topoResBytes = 0.0, topoOffBytes = 0.0, topoHotBytes = 0.0;
      var topoPcieIfOff = 0.0, topoPcieColdIfOff = 0.0, topoPcieUpperIfOff = 0.0;
      var topoHitNum = 0.0, topoHitDen = 0.0;
      var topoAnyClamped = false;
      var topoResSrcCnt = 0, topoOffSrcCnt = 0, topoActiveOffFetchCnt = 0;

      // Mark which physical source groups are actively read during decode_stages (direct or via kv_source_group)
      var activeDecSourceGroupSet = {};
      for (var dsi = 0; dsi < topoInfo.decode_groups.length; dsi++) {
        var dgSrc = topoInfo.decode_groups[dsi];
        if (dgSrc.layers <= 0) continue;
        if (dgSrc.kv_sources > 0) {
          activeDecSourceGroupSet[dgSrc.group_idx] = true;
        } else if (dgSrc.resolved_kv_source_group !== null && dgSrc.resolved_kv_source_group !== undefined) {
          activeDecSourceGroupSet[dgSrc.resolved_kv_source_group] = true;
        }
      }

      for (var giSrc = 0; giSrc < topoInfo.groups.length; giSrc++) {
        var gSrc = topoInfo.groups[giSrc];
        var nSrcG = Math.max(0, Math.round(gSrc.kv_sources || 0));
        if (nSrcG <= 0) continue;
        var inDecStageG = Boolean(activeDecSourceGroupSet[giSrc]);
        var gSwaSrc = (gSrc.local_swa !== null && gSrc.local_swa !== undefined) ? gSrc.local_swa : cfg.local_swa_window;
        var slotsSrc = (gSrc.kv_compress > 1)
          ? ((gSwaSrc >= gSrc.kv_compress) ? Math.floor(cfg.N / gSrc.kv_compress) : Math.ceil(cfg.N / gSrc.kv_compress))
          : cfg.N;
        var storageBytesSrc = slotsSrc * bytesPerRecordMainStorage;
        var qHotSlotsSrc = Math.min(
          slotsSrc,
          (gSrc.kv_compress > 1)
            ? ((gSwaSrc >= gSrc.kv_compress) ? Math.floor(qHotTokens / gSrc.kv_compress) : Math.ceil(qHotTokens / gSrc.kv_compress))
            : qHotTokens
        );
        var hotBytesSrc = qHotSlotsSrc * bytesPerRecordMainStorage;
        var nGlobSrc = (gSrc.kv_compress > 1) ? Math.floor(cfg.N / gSrc.kv_compress) : cfg.N;
        var spSrc = topoGroupRoleSplit(gSrc, nGlobSrc, cfg, topoTopk);
        var tSrc = gSrc.global_attn ? (spSrc.full_layers > 0 ? spSrc.t_full : spSrc.t_reidx) : 0;
        var wsSrc = (tSrc > 0) ? Math.min(Math.max(1, nGlobSrc), (cfg.N_q * tSrc) / Math.max(1e-6, rhoReuseRaw)) : 0.0;
        var hitCapSrc = (cfg.N <= qHotTokens) ? 1.0 : Math.min(1.0, qHotSlotsSrc / Math.max(1.0, wsSrc));
        var hitIfOffSrc = (cfg.N <= qHotTokens) ? 1.0 : Math.min(cfg.lru_hit_rate, hitCapSrc);
        var missIfOffSrc = 1.0 - hitIfOffSrc;
        var clampedSrc = Boolean(ssdOffloadActive && cfg.N > qHotTokens && cfg.lru_hit_rate > hitCapSrc + 1e-9);
        var fetchPerReqIfOff = wsSrc * bytesPerRecordMainStorage * effPcieRaf * missIfOffSrc;
        var fetchPerReqCold = wsSrc * bytesPerRecordMainStorage * effPcieRaf;
        var nSelG = idxActive ? (gSrc.idx_full + gSrc.idx_reindex) : 0;
        var selCallsPerSrc = (nSelG > 0) ? (nSelG / nSrcG) : 1.0;

        for (var siSrc = 0; siSrc < nSrcG; siSrc++) {
          var srcIdx = kvSources.length;
          var isPinnedSrc = (srcIdx < cfg.lookahead_layers);
          var eqW = 1.0 / gSrc.kv_compress;
          var srcKey = giSrc + ':' + siSrc;
          var fetchActiveSrc = (ssdOffloadActive && !isPinnedSrc && inDecStageG) ? (cfg.B * fetchPerReqIfOff) : 0.0;
          kvSources.push({
            source_idx: srcIdx,
            group_idx: giSrc,
            local_source_idx: siSrc,
            source_key: srcKey,
            in_decode_stage: inDecStageG,
            stage: gSrc.stage,
            kv_compress: gSrc.kv_compress,
            equiv_weight: eqW,
            slots: slotsSrc,
            storage_bytes_single: storageBytesSrc,
            storage_mib_single: storageBytesSrc / MIB,
            q_hot_slots: qHotSlotsSrc,
            hot_pool_bytes_single: isPinnedSrc ? 0.0 : hotBytesSrc,
            hot_pool_mib_single: isPinnedSrc ? 0.0 : (hotBytesSrc / MIB),
            pinned: isPinnedSrc,
            sel_calls: selCallsPerSrc,
            working_set_entries: wsSrc,
            lru_hit_rate_if_offload: hitIfOffSrc,
            pcie_miss_rate_if_offload: missIfOffSrc,
            lru_hit_rate_clamped: clampedSrc,
            fetch_bytes_per_req_if_offload: fetchPerReqIfOff,
            fetch_bytes_if_offload: cfg.B * fetchPerReqIfOff,
            fetch_bytes_cold_miss_if_offload: cfg.B * fetchPerReqCold,
            fetch_bytes_active: fetchActiveSrc
          });
          if (isPinnedSrc) {
            topoResSrcCnt++;
            topoResEquiv += eqW;
            topoResBytes += storageBytesSrc;
          } else {
            topoOffSrcCnt++;
            topoOffEquiv += eqW;
            topoOffBytes += storageBytesSrc;
            topoHotBytes += hotBytesSrc;
            if (inDecStageG) {
              topoActiveOffFetchCnt++;
              topoPcieIfOff += cfg.B * fetchPerReqIfOff;
              topoPcieColdIfOff += cfg.B * fetchPerReqCold;
              topoPcieUpperIfOff += cfg.B * Math.max(1.0, selCallsPerSrc) * fetchPerReqIfOff;
              topoHitNum += hitIfOffSrc * Math.max(1.0, wsSrc);
              topoHitDen += Math.max(1.0, wsSrc);
              if (clampedSrc) topoAnyClamped = true;
            }
          }
        }
      }
      L_res_sources = topoResSrcCnt;
      L_off_sources = topoOffSrcCnt;
      L_offloaded_fetch = topoActiveOffFetchCnt;
      L_resident = topoResEquiv;
      L_offloaded = topoOffEquiv;
      residentMainGib = topoResBytes / GIB;
      offloadedMainGibIfOff = topoOffBytes / GIB;
      hotPoolGib = Math.min(offloadedMainGibIfOff, topoHotBytes / GIB);
      pcieStepBytesIfOffload = topoPcieIfOff;
      pcieStepBytesColdMissIfOffload = topoPcieColdIfOff;
      pcieStepBytesUpperIfOffload = topoPcieUpperIfOff;
      bytesPerTokSsdWriteIfOffload = topoOffBytes / Math.max(1, cfg.N);
      if (topoHitDen > 0) {
        lruHitRateIfOffload = topoHitNum / topoHitDen;
        pcieMissRateIfOffload = 1.0 - lruHitRateIfOffload;
      }
      effectiveLruHitRate = ssdOffloadActive ? lruHitRateIfOffload : 0.0;
      pcieMissRate = ssdOffloadActive ? pcieMissRateIfOffload : 0.0;
      lruHitRateClamped = topoAnyClamped;
    }

    var kvGibResidentSingle = residentMainGib + residentIdxGib + hotPoolGib + kvGibSwaSingle;
    var kvGibEffectiveHbmResidentSingle =
      (residentMainGib + hotPoolGib) * mainHbmScale +
      residentIdxGib * idxHbmScale +
      kvGibSwaSingle * swaHbmScale;
    var kvGibSsdSingle = ssdOffloadActive ? offloadedMainGibIfOff : 0.0;
    var kvGibSsdColdOnlySingle = ssdOffloadActive ? Math.max(0.0, kvGibSsdSingle - hotPoolGib) : 0.0;
    var kvGibSsdBin = kvGibSsdSingle * cfg.B;
    var kvGibSsdColdOnlyBin = kvGibSsdColdOnlySingle * cfg.B;

    var kvGibSingle = ssdOffloadActive ? kvGibResidentSingle : kvGibFullSingle;
    var kvGibBin = kvGibSingle * cfg.B;
    var kvGbDec = (kvGibBin * GIB) / 1e9;
    var bytesPerTokModel = (kvGibSingle * GIB) / cfg.N;

    var vramPolicyCapGib = hw.vram_gb * 0.85;
    var budgetGib = (cfg.vram_kv_budget_gib > 0) ? cfg.vram_kv_budget_gib : (hw.vram_gb * 0.5);
    var effectiveKvCapGib = Math.min(budgetGib, vramPolicyCapGib);
    var bsMaxBudget = (kvGibSingle > 0) ? Math.floor(budgetGib / kvGibSingle) : 9999;
    var bsMaxPolicy = (kvGibSingle > 0) ? Math.floor(vramPolicyCapGib / kvGibSingle) : 9999;
    var bsMaxVram = Math.min(bsMaxBudget, bsMaxPolicy);
    var budgetExceedsPolicy = (budgetGib > vramPolicyCapGib + 1e-9);
    var budgetExceedsVram = (budgetGib > hw.vram_gb + 1e-9);

    // Constructive TP Replication Penalty (exact balanced-Q contiguous head placement, matching parActive!)
    var tpMainAllocMem = allocateHeadPlacement(cfg.H_q, cfg.H_kv, cfg.tp_size);
    var tpIdxAllocMem = allocateHeadPlacement(cfg.H_I, cfg.H_Ik, cfg.tp_size);
    var tpMainRep = tpMainAllocMem.kv_dup_cluster;
    var tpIdxRep = idxActive ? tpIdxAllocMem.kv_dup_cluster : 1.0;
    var tpClusterKvGib = (mainGlobal1xGib * tpMainRep + idxGlobal1xGib * tpIdxRep + kvGibSwaSingle * tpMainRep) * cfg.B;
    var tpReplicationOverheadPct = (kvGibFullSingle > 0)
      ? ((tpClusterKvGib / (kvGibFullSingle * cfg.B)) - 1.0) * 100.0
      : 0.0;

    // Unified peak per-GPU KV under CP (consistent with evaluateParallelPoint.kv_per_gpu_gib!)
    var swaCpPeakGibSingle = 0.0;
    if (cfg.swa_enabled) {
      swaCpPeakGibSingle = (L_swa * Math.min(cfg.N / cfg.cp_size, cfg.swa_window) * bytesPerRecordMainStorage) / GIB;
    } else if (topoInfo) {
      swaCpPeakGibSingle = topoInfo.swaPeakPerGpuBytes(cfg.cp_size) / GIB;
    } else if (cfg.local_swa_window > 0) {
      swaCpPeakGibSingle = (cfg.L * Math.min(cfg.N / cfg.cp_size, cfg.local_swa_window) * bytesPerRecordSwaLocalStorage) / GIB;
    }
    var cpPerGpuKvGib = ssdOffloadActive
      ? ((((residentMainGib + residentIdxGib + hotPoolGib) / cfg.cp_size) + swaCpPeakGibSingle) * cfg.B)
      : ((((mainGlobal1xGib + idxGlobal1xGib) / cfg.cp_size) + swaCpPeakGibSingle) * cfg.B);

    var pcieStepBytes = ssdOffloadActive ? pcieStepBytesIfOffload : 0.0;
    var pcieStepBytesUpper = (ssdOffloadActive && topoInfo) ? pcieStepBytesUpperIfOffload : pcieStepBytes;
    var pcieStepMb = pcieStepBytes / 1e6; // Decimal MB (matches attn.md Sec 4.5: 34.60 MB, 2.15 MB)
    var pcieStepMbRange = topoInfo ? [pcieStepMb, pcieStepBytesUpper / 1e6] : null;
    var pcieStepMs = (pcieStepBytes / (hw.pcie_gbs * 1e9)) * 1e3;
    var pcieLayerUs = (L_offloaded_fetch > 0 && ssdOffloadActive)
      ? ((pcieStepMs * 1000.0) / L_offloaded_fetch)
      : 0.0;
    var nvmeLatUs = (ssdOffloadActive && pcieStepBytes > 0) ? (hw.pcie_gbs >= 40 ? 80.0 : 100.0) : 0.0;
    var tFetchLayerUs = nvmeLatUs + pcieLayerUs;

    // 5-year TLC SSD DWPD @ 100K new prefill tok/s, 50% duty, 8x15.36TB (122.88TB), WAF=1.5 (host vs media!)
    // Strictly ceteris-paribus: only offloaded physical main KV sources are written to SSD.
    var ssdDwpdIfOffloaded100k = (bytesPerTokSsdWriteIfOffload * 6.48e9) / 122.88e12;
    var ssdDwpd100k = ssdOffloadActive ? ssdDwpdIfOffloaded100k : 0.0;
    var ssdDwpdHost100k = ssdDwpd100k / 1.5;

    // Unified Per-Layer Lookahead Critical Path Timeline (strictly identical to TP=1, CP=1 parallel,
    // and using deterministic ordered layer_events + kvSources for heterogeneous layer_topology!)
    var singleLayerEvents = null;
    if (topoInfo) {
      var hsiBlkEvSingle = Math.max(1, topoInfo.hsi_block_size);
      singleLayerEvents = buildTopoLayerEvents({
        decode_groups: topoInfo.decode_groups,
        idx_active: idxActive,
        ssd_offload_active: ssdOffloadActive,
        kv_sources: kvSources,
        L_res_sources: L_res_sources,
        t_fetch_layer_us: tFetchLayerUs,
        eval_src_fetch_us: function (src) {
          if (!ssdOffloadActive || src.pinned || !(src.fetch_bytes_active > 0)) return 0.0;
          return nvmeLatUs + (src.fetch_bytes_active / (hw.pcie_gbs * 1e3));
        },
        eval_full_us: function (grS) {
          if (!evalSingleIdxCall) return 0.0;
          var nFS = (grS.kv_compress > 1) ? Math.floor(cfg.N / grS.kv_compress) : cfg.N;
          return evalSingleIdxCall(nFS, false, Math.ceil(nFS / hsiBlkEvSingle), idxRoleFull).t_ms * 1000.0;
        },
        eval_reidx_us: function (grS) {
          if (!evalSingleIdxCall) return 0.0;
          var nFS = (grS.kv_compress > 1) ? Math.floor(cfg.N / grS.kv_compress) : cfg.N;
          var isHsiS = (cfg.hsi_pool > 0);
          var nRS = isHsiS ? Math.min(nFS, cfg.hsi_pool) : nFS;
          return evalSingleIdxCall(nRS, isHsiS, Math.ceil(nRS / hsiBlkEvSingle), isHsiS ? idxRoleReidx : idxRoleFull).t_ms * 1000.0;
        },
        t_topk_full_us: 0.0,
        t_topk_reidx_us: 0.0
      });
    }
    var singleLookahead = computeLookaheadTimeline({
      source: 'single_gpu',
      L_dec: L_global_dec,
      lookahead_layers: cfg.lookahead_layers,
      lookahead_window_us: lookaheadWindowUs,
      t_main_layer_us: decTMainLayerMs * 1000.0,
      t_main_comm_layer_us: 0.0,
      t_idx_layer_us: decTIdxLayerMs * 1000.0,
      t_topk_comm_us: 0.0,
      idx_layer_weight: singleIdxCalls / Math.max(1, L_global_dec),
      use_exact_idx_total: Boolean(topoInfo),
      t_idx_total_us: decTIdxTotalMs * 1000.0,
      L_idx_calls: singleIdxCalls,
      ssd_offload_active: ssdOffloadActive,
      L_resident: L_resident,
      L_offloaded: L_offloaded_fetch,
      t_fetch_layer_us: tFetchLayerUs,
      t_nvme_us: nvmeLatUs,
      t_pcie_layer_us: pcieLayerUs,
      layer_events: singleLayerEvents
    });
    var decTLookaheadCritMs = singleLookahead.crit_total_ms;

    // Indexer Diagnostics & TopK Bit-Width (strictly active-role domains: omit non-existent HSI/Full under topoInfo!)
    var topkSpanEntries = (cfg.hsi_pool > 0) ? Math.min(N_global_compute, cfg.hsi_pool) : N_global_compute;
    var topkBlkSize = topoInfo ? topoInfo.hsi_block_size : cfg.B_k;
    var hasFullScanCalls = topoInfo
      ? Boolean(cfg.sparse_enabled && idxActive && (topoInfo.full_idx_calls > 0 || (topoInfo.reidx_calls > 0 && cfg.hsi_pool === 0)))
      : Boolean(cfg.sparse_enabled && cfg.hsi_pool === 0);
    var hasHsiDomain = topoInfo
      ? Boolean(cfg.sparse_enabled && idxActive && topoInfo.reidx_calls > 0 && cfg.hsi_pool > 0)
      : Boolean(cfg.sparse_enabled && cfg.hsi_pool > 0);
    var hsiBlocksTotal = topoInfo
      ? (hasHsiDomain ? Math.ceil(Math.max(1, topoInfo.max_hsi_span) / topkBlkSize) : null)
      : (cfg.sparse_enabled ? Math.ceil(Math.max(1, topkSpanEntries) / cfg.B_k) : 0);
    var fullScanBlocksTotal = topoInfo
      ? (hasFullScanCalls ? Math.ceil(Math.max(1, topoInfo.max_full_scan_span) / topkBlkSize) : null)
      : (cfg.sparse_enabled ? Math.ceil(Math.max(1, N_global_compute) / cfg.B_k) : 0);
    var blocksTotal = topoInfo
      ? (hasHsiDomain ? hsiBlocksTotal : (hasFullScanCalls ? fullScanBlocksTotal : 0))
      : (hsiBlocksTotal || 0);
    var packed32BitHsiOk = topoInfo
      ? (hasHsiDomain ? (hsiBlocksTotal <= 65536) : null)
      : (!cfg.sparse_enabled || (hsiBlocksTotal <= 65536));
    var packed32BitFullOk = topoInfo
      ? (hasFullScanCalls ? (fullScanBlocksTotal <= 65536) : null)
      : (!cfg.sparse_enabled || !hasFullScanCalls || (fullScanBlocksTotal <= 65536));
    var packed32BitPosOk = !cfg.sparse_enabled || (cfg.N <= 65536);
    var packed32BitOk = !cfg.sparse_enabled ||
      ((packed32BitHsiOk !== false) && (packed32BitFullOk !== false));
    var hsiBitsNeeded = (hsiBlocksTotal !== null && hsiBlocksTotal > 0)
      ? ((hsiBlocksTotal > 1) ? Math.ceil(Math.log2(hsiBlocksTotal)) : 1)
      : null;
    var fullScanBitsNeeded = (fullScanBlocksTotal !== null && fullScanBlocksTotal > 0)
      ? ((fullScanBlocksTotal > 1) ? Math.ceil(Math.log2(fullScanBlocksTotal)) : 1)
      : null;
    var idxBitsNeeded = (blocksTotal > 1) ? Math.ceil(Math.log2(blocksTotal)) : 1;
    var posBitsNeeded = Math.ceil(Math.log2(Math.max(2, cfg.N)));
    var idxCompressNonDivisible = Boolean(
      cfg.sparse_enabled && idxActive && cfg.B_k >= cfg.C_idx &&
      (Math.round(cfg.B_k) % Math.max(1, Math.round(cfg.C_idx)) !== 0)
    );
    var decBytesMainModelReq = L_global_dec * decBytesMainLayerReq;
    var decBytesIdxModelReq = singleIdxCalls * decBytesIdxLayerReq;
    var idxBwShareDecodePct = (decBytesMainModelReq + decBytesIdxModelReq) > 0
      ? (decBytesIdxModelReq / (decBytesMainModelReq + decBytesIdxModelReq)) * 100.0
      : 0.0;
    var idxBwShareDecodePerCallPct = (decBytesMainLayerReq + decBytesIdxLayerReq) > 0
      ? (decBytesIdxLayerReq / (decBytesMainLayerReq + decBytesIdxLayerReq)) * 100.0
      : 0.0;

    // =========================================================================
    // 6.5 HARDWARE ENVELOPE & INFERENCE PARALLELISM (TP / CP / SCALE-UP)
    // =========================================================================
    var hwEnvelope = buildHwEnvelope({
      cfg: cfg,
      hw: hw,
      fwdRes: fwdRes,
      bwdRes: bwdRes,
      smemActive: smemActive,
      bBwd: bBwd,
      d_k_dec: d_k_dec,
      d_v_dec: d_v_dec,
      H_kv_dec: H_kv_dec,
      shared_kv_dec: shared_kv_dec,
      d_k_bwd: d_k_bwd,
      d_v_bwd: d_v_bwd,
      d_k_smem: d_k_smem,
      d_v_smem: d_v_smem,
      shared_kv_smem: shared_kv_smem,
      decPSfu: decPSfu,
      mmaRowsDec: mmaRowsDec,
      decMmaUtil: decMmaUtil,
      decBottleneck: decBottleneck,
      decAiExact: decAiExact,
      ridgeFwd: ridgeFwd,
      bQDec: bQDec,
      bODec: bODec,
      bKvDecode: bKvDecode,
      bytesPerRecordMainDec: bytesPerRecordMainDec,
      T_active: T_active,
      gStarFwd: gStarFwd,
      gOverBkStar: gOverBkStar,
      bsMaxVram: bsMaxVram,
      bsMaxBudget: bsMaxBudget,
      ssdOffloadActive: ssdOffloadActive,
      L_offloaded: L_offloaded,
      L_offloaded_fetch: L_offloaded_fetch,
      L_global_dec: L_global_dec,
      L_look: singleLookahead.L_look,
      idxActive: idxActive,
      decFlopsIdxLayerReq: decFlopsIdxLayerReq,
      decBytesIdxLayerReq: decBytesIdxLayerReq,
      maxIdxCallFlopsReq: maxIdxCallFlopsReq,
      maxIdxCallBytesReq: maxIdxCallBytesReq,
      idxPeakTflops: maxIdxCallPeakTflops,
      lookaheadWindowUs: lookaheadWindowUs,
      blockBytes: blockBytes,
      ssdRaf: ssdRaf,
      pcieMissRate: pcieMissRate,
      T_pcie_entries: T_pcie_entries,
      bytesPerRecordMainStorage: bytesPerRecordMainStorage,
      effPcieRaf: effPcieRaf,
      rhoReuse: rhoReuse
    });

    var parCtx = {
      cfg: cfg,
      hw: hw,
      fwdRes: fwdRes,
      bKvDecode: bKvDecode,
      bKvStorage: bKvStorage,
      b1Fwd: b1Fwd,
      b2Obuf: b2Obuf,
      dKvStoreFwd: dKvStoreFwd,
      G: G,
      isLatentMode: isLatentMode,
      dModelComm: dModelComm,
      gSel: gSel,
      topoInfo: topoInfo,
      topoTopk: topoTopk,
      topoValid: topoValidation.valid,
      ssdRaf: ssdRaf,
      pcieStepBytesUpper: pcieStepBytesUpper,
      preMainGroups: preMainGroups,
      nonParallelHardFails: [],
      d_k_dec: d_k_dec,
      d_v_dec: d_v_dec,
      H_kv_dec: H_kv_dec,
      G_dec: G_dec,
      d_k_pre: d_k_pre,
      d_v_pre: d_v_pre,
      d_k_dense: d_k_dense,
      d_v_dense: d_v_dense,
      N_global_compute: N_global_compute,
      T_budget: T_budget,
      T_active: T_active,
      T_global_dec: T_global_dec,
      T_swa_dec: T_swa_dec,
      T_full_dec: T_full_dec,
      T_local_swa_dec: T_local_swa_dec,
      T_pre: T_pre,
      L_swa: L_swa,
      L_full: L_full,
      L_pre: L_pre,
      L_global_dec: L_global_dec,
      L_kv_unique: L_kv_unique,
      L_global_kv: L_global_kv,
      L_kv_physical_sources: L_kv_physical_sources,
      L_res_sources: L_res_sources,
      L_offloaded_fetch: L_offloaded_fetch,
      L_idx_pre: L_idx_pre,
      L_idx_dec: L_idx_dec,
      L_idx_storage: L_idx_storage,
      rhoReuse: rhoReuse,
      rhoReuseRaw: rhoReuseRaw,
      dKvStoreDec: dKvStoreDec,
      dKvStoreMem: dKvStoreMem,
      bQDec: bQDec,
      bODec: bODec,
      decSfuUtilCap: decSfuUtilCap,
      decTSerialTotalMs: decTSerialTotalMs,
      decTLookaheadCritMs: decTLookaheadCritMs,
      idxActive: idxActive,
      idxEffectiveKeys: idxEffectiveKeys,
      idxPeakTflops: idxPeakTflops,
      idxRoleFull: idxRoleFull,
      idxRoleReidx: idxRoleReidx,
      preIdxEffPeakTflops: preIdxEffPeakTflops,
      preIdxEffReadBytes: preIdxEffReadBytes,
      bIdxRead: bIdxRead,
      bIdxMem: bIdxMem,
      bytesPerRecordMainStorage: bytesPerRecordMainStorage,
      bytesPerRecordMainDec: bytesPerRecordMainDec,
      bytesPerRecordSwaLocalStorage: bytesPerRecordSwaLocalStorage,
      bytesPerRecordSwaLocalDec: bytesPerRecordSwaLocalDec,
      bytesPerRecordIdxStorage: bytesPerRecordIdxStorage,
      bytesPerRecordIdxRead: bytesPerRecordIdxRead,
      packed32BitOk: packed32BitOk,
      packed32BitFullOk: packed32BitFullOk,
      packed32BitPosOk: packed32BitPosOk,
      kvSources: kvSources,
      lookaheadWindowUs: lookaheadWindowUs,
      ssdOffloadActive: ssdOffloadActive,
      pcieStepBytes: pcieStepBytes,
      pcieLayerUs: pcieLayerUs,
      nvmeLatUs: nvmeLatUs,
      preFlopsMainLayer: preFlopsMainLayer,
      preFlopsSwaLayer: preFlopsSwaLayer,
      preFlopsFullLayer: preFlopsFullLayer,
      preFlopsIdxLayer: preFlopsIdxLayer,
      preBytesMainLayer: preBytesMainLayer,
      preQoBytesLayer: preQoBytesLayer,
      preBytesKvGlobalLayer: preBytesKvGlobalLayer,
      preBytesKvLocalSwaLayer: preBytesKvLocalSwaLayer,
      preExtraQKvOuterBytesLayer: preExtraQKvOuterBytesLayer,
      prePartialObufBytesLayer: prePartialObufBytesLayer,
      preBytesSwaLayer: preBytesSwaLayer,
      preBytesFullLayer: preBytesFullLayer,
      preIdxQBytesLayer: preIdxQBytesLayer,
      preIdxKBytesLayer: preIdxKBytesLayer,
      preBytesIdxLayer: preBytesIdxLayer,
      H_kv_pre: H_kv_pre,
      bytesPerRecordMainPre: bytesPerRecordMainPre,
      bytesPerRecordSwaLocalPre: bytesPerRecordSwaLocalPre,
      kvPosAmort: kvPosAmort,
      localSwaPrefillAmort: localSwaPrefillAmort,
      isForcedLocalBlock: isForcedLocalBlock,
      preSfuCap: preSfuCap,
      preTTotalEffMs: preTTotalEffMs,
      causalFactor: causalFactor,
      bytesPerTokLayerMain: bytesPerTokLayerMain,
      bytesPerTokLayerIdx: bytesPerTokLayerIdx,
      mainGlobal1xGib: mainGlobal1xGib,
      idxGlobal1xGib: idxGlobal1xGib,
      kvGibSwaSingle: kvGibSwaSingle,
      kvGibGlobalSingle: kvGibGlobalSingle,
      kvGibFullSingle: kvGibFullSingle,
      kvGibResidentSingle: kvGibResidentSingle,
      residentMainGib: residentMainGib,
      residentIdxGib: residentIdxGib,
      hotPoolGib: hotPoolGib,
      L_resident: L_resident,
      L_offloaded: L_offloaded,
      budgetGib: budgetGib,
      bwdRes: bwdRes,
      d_k_bwd: d_k_bwd,
      d_v_bwd: d_v_bwd,
      L_bwd_total: L_bwd_total,
      preTMainEffMs: preTMainEffMs,
      preTIdxEffMs: preTIdxEffMs,
      bwdTTotalMs: bwdTTotalMs,
      oBufActiveGib: oBufActiveGib,
      pSavedModelTotalGib: pSavedModelTotalGib,
      blockBytes: blockBytes,
      decMmaUtil: decMmaUtil,
      kvGibBin: kvGibBin
    };
    var parSuite = buildParallelSuite(parCtx);
    var parActive = parSuite.inference_parallel.active;
    var trainParSuite = buildTrainingParallelSuite(parCtx);
    var pdDisaggRes = evaluatePdDisagg(parCtx, parActive);
    var commConstraints = buildCommConstraints(parCtx, parSuite, trainParSuite, pdDisaggRes);

    // Bind active lookahead timeline & unified per-GPU PCIe bytes (parallel when TP*CP > 1, single-GPU when 1x1)
    var isMultiGpu = (cfg.tp_size * cfg.cp_size > 1);
    var activeLA = isMultiGpu ? parActive.lookahead : singleLookahead;
    var lookaheadTotalPerLayerUs = activeLA.pending_per_layer_us;
    var lookaheadHidden = activeLA.lookahead_hidden;
    var lookaheadState = activeLA.lookahead_state;
    var lookaheadApplicable = activeLA.lookahead_applicable;
    var lookaheadMarginX = activeLA.margin_x;
    var activeFetchLayerUs = activeLA.t_fetch_layer_us;
    var activeNvmeLatUs = activeLA.t_nvme_us;
    var activePcieLayerUs = activeLA.t_pcie_layer_us;
    var activePcieStepMs = isMultiGpu ? parActive.pcie_step_ms_per_gpu : pcieStepMs;
    var activePcieStepMb = isMultiGpu ? parActive.pcie_step_mb_per_gpu : pcieStepMb;
    var activePcieStepMbCluster = isMultiGpu ? parActive.pcie_step_mb_cluster : pcieStepMb;

    // Active-Layout Zero-Stall Operating Bounds (exact match to active TPxCP incl. local TP head ratio!)
    var solveLayoutZeroStallBounds = function (tpVal, cpVal, cpLinkObj, vramMaxB) {
      var res = {
        b_max_fetch_only: null,
        b_max_prefetch_zero_stall: null,
        b_max_prefetch_shared_k: null,
        b_max_joint_zero_stall: null
      };
      if (cfg.lookahead_layers <= 0) return res;
      var lFront = Math.min(L_global_dec, cfg.lookahead_layers);
      var lLook = Math.max(0, L_global_dec - lFront);
      if (lLook <= 0) return res;
      var tpMainB = allocateHeadPlacement(cfg.H_q, cfg.H_kv, tpVal);
      var tpIdxB = (cfg.H_I > 0) ? allocateHeadPlacement(cfg.H_I, cfg.H_Ik, tpVal) : allocateHeadPlacement(0, cfg.H_Ik, tpVal);
      var pcieScaleB = tpMainB.kv_peak_ratio / cpVal;
      var idxKeysPerBlockB = Math.max(1.0, cfg.B_k / Math.max(1.0, cfg.C_idx));
      var nvmeLatB = (hw.pcie_gbs >= 40) ? 80.0 : 100.0;
      var hsiBlkB = topoInfo ? Math.max(1, topoInfo.hsi_block_size) : cfg.B_k;

      var evalIdxAtB = function (keysCount, isBoundedHsi, nBlocksCand, rolePrec, bVal, sharedKMode) {
        var rp = rolePrec || (isBoundedHsi ? idxRoleReidx : idxRoleFull);
        var mx = 0.0;
        for (var rbi = 0; rbi < tpIdxB.ranks.length; rbi++) {
          var rkB = tpIdxB.ranks[rbi];
          if (!rkB || rkB.q_count <= 0) continue;
          var hIRB = rkB.q_count;
          var idxScaleRB = (tpIdxB.H_kv > 0) ? (rkB.kv_count / tpIdxB.H_kv) : 0.0;
          var fl = 2.0 * hIRB * cfg.N_q * keysCount * cfg.d_I;
          var bK = keysCount * rp.record_read_bytes * idxScaleRB;
          var bScore = isBoundedHsi ? 0.0 : (cfg.N_q * gSel * nBlocksCand * 2.0);
          var by = bK + (hIRB * cfg.N_q * cfg.d_I * 2.0) + bScore;
          var rows = sharedKMode ? (bVal * cfg.N_q * hIRB) : (cfg.N_q * hIRB);
          var util = rows / (Math.ceil(rows / hw.mma_m) * hw.mma_m);
          var tC = (bVal * fl) / (Math.max(1e-6, util * rp.tflops) * 1e6);
          var tB = (bVal * by) / (hw.bw_gbs * 1e3);
          var tR = Math.max(tC, tB);
          if (tR > mx) mx = tR;
        }
        return mx;
      };

      var topkPerBFull = 0.0, topkPerBReidx = 0.0, topkPerBNonTopo = 0.0;
      if (cpVal > 1 && idxActive && cpLinkObj) {
        if (topoInfo) {
          var fPosB = (cfg.hsi_pool > 0) ? Math.max(1, Math.min(topoTopk, cfg.hsi_pool)) : Math.max(1, topoTopk);
          var posByB = (cfg.packed_32bit_topk && packed32BitPosOk) ? 4.0 : 8.0;
          var fullByB = (cfg.packed_32bit_topk && packed32BitFullOk !== false) ? 4.0 : 8.0;
          var cBlkB = (cfg.hsi_pool > 0)
            ? Math.max(1, Math.min(Math.ceil(topoInfo.max_full_scan_span / hsiBlkB), Math.ceil(cfg.hsi_pool / hsiBlkB)))
            : Math.max(1, topoTopk);
          topkPerBFull = cfg.N_q * gSel * cBlkB * fullByB;
          topkPerBReidx = cfg.N_q * gSel * fPosB * posByB;
        } else {
          var effKB = (cfg.hsi_pool > 0) ? Math.min(cfg.k, Math.ceil(cfg.hsi_pool / Math.max(1, cfg.B_k))) : cfg.k;
          topkPerBNonTopo = cfg.N_q * gSel * effKB * ((cfg.packed_32bit_topk && packed32BitOk) ? 4.0 : 8.0);
        }
      }
      var topkUsAtB = function (perBBytes, bVal) {
        if (cpVal <= 1 || !cpLinkObj || !idxActive) return 0.0;
        return cpLinkObj.alpha_topk_us + (2.0 * ((cpVal - 1.0) / cpVal) * (bVal * perBBytes)) / (cpLinkObj.bw_eff_gbs * 1e3);
      };

      var bytesPerReqNonTopo = (ssdOffloadActive && pcieMissRate > 0 && L_offloaded_fetch > 0)
        ? (workingSetEntries * bytesPerRecordMainStorage * effPcieRaf * pcieMissRate)
        : 0.0;

      var evalMaxPendingUs = function (bVal, sharedKMode, fetchOnly) {
        if (lLook <= 0) return 0.0;
        if (topoInfo) {
          var evs = buildTopoLayerEvents({
            decode_groups: topoInfo.decode_groups,
            idx_active: (!fetchOnly && idxActive),
            ssd_offload_active: ssdOffloadActive,
            kv_sources: kvSources,
            L_res_sources: L_res_sources,
            t_fetch_layer_us: 0.0,
            eval_src_fetch_us: function (src) {
              if (!ssdOffloadActive || src.pinned || !(src.fetch_bytes_per_req_if_offload > 0) || !(pcieScaleB > 0)) return 0.0;
              return nvmeLatB + ((bVal * src.fetch_bytes_per_req_if_offload * pcieScaleB) / (hw.pcie_gbs * 1e3));
            },
            eval_full_us: function (grE) {
              var nFG = (grE.kv_compress > 1) ? Math.floor(cfg.N / grE.kv_compress) : cfg.N;
              return evalIdxAtB(nFG / cpVal, false, Math.ceil((nFG / cpVal) / hsiBlkB), idxRoleFull, bVal, sharedKMode);
            },
            eval_reidx_us: function (grE) {
              var nFG = (grE.kv_compress > 1) ? Math.floor(cfg.N / grE.kv_compress) : cfg.N;
              var isHsiE = (cfg.hsi_pool > 0);
              var nRG = isHsiE ? Math.min(nFG, cfg.hsi_pool) : nFG;
              return evalIdxAtB(nRG / cpVal, isHsiE, Math.ceil((nRG / cpVal) / hsiBlkB), isHsiE ? idxRoleReidx : idxRoleFull, bVal, sharedKMode);
            },
            t_topk_full_us: fetchOnly ? 0.0 : topkUsAtB(topkPerBFull, bVal),
            t_topk_reidx_us: fetchOnly ? 0.0 : topkUsAtB(topkPerBReidx, bVal)
          });
          var mx = 0.0;
          for (var ei = 0; ei < evs.length; ei++) {
            if (evs[ei].layer_idx >= lFront) {
              var tot = evs[ei].t_idx_us + evs[ei].t_fetch_us;
              if (tot > mx) mx = tot;
            }
          }
          return mx;
        }
        var tFetch = (bytesPerReqNonTopo > 0 && pcieScaleB > 0)
          ? (nvmeLatB + ((bVal * bytesPerReqNonTopo * pcieScaleB) / (hw.pcie_gbs * 1e3)))
          : 0.0;
        if (fetchOnly) return tFetch;
        var tIdx = 0.0;
        if (idxActive && singleIdxCalls > 0) {
          var isHsiN = (cfg.hsi_pool > 0);
          var keysLoc = idxEffectiveKeys / cpVal;
          tIdx = evalIdxAtB(keysLoc, isHsiN, Math.ceil(keysLoc / idxKeysPerBlockB), isHsiN ? idxRoleReidx : idxRoleFull, bVal, sharedKMode) +
            topkUsAtB(topkPerBNonTopo, bVal);
        }
        return tIdx + tFetch;
      };

      var pFetch1 = evalMaxPendingUs(1, false, true);
      var pAll1 = evalMaxPendingUs(1, false, false);
      var hasFetchL = (pFetch1 > 1e-12);
      var hasIdxL = (pAll1 > pFetch1 + 1e-12);

      var solveMonotoneB = function (sharedKMode, fetchOnly) {
        var checkB = function (bVal) {
          return evalMaxPendingUs(bVal, sharedKMode, fetchOnly) <= lookaheadWindowUs + 1e-9;
        };
        if (!checkB(1)) return 0;
        var lo = 1;
        var hi = 2;
        while (hi < 10000000 && checkB(hi)) {
          lo = hi;
          hi = Math.min(10000000, hi * 2);
        }
        while (lo < hi) {
          var mid = Math.ceil((lo + hi) / 2);
          if (checkB(mid)) lo = mid;
          else hi = mid - 1;
        }
        var bestB = lo;
        if (sharedKMode && !fetchOnly) {
          var probeCap = Math.min(10000000, lo + Math.max(hw.mma_m, 256));
          for (var pb = lo + 1; pb <= probeCap; pb++) {
            if (checkB(pb)) bestB = pb;
          }
        }
        return bestB;
      };

      if (hasFetchL) {
        res.b_max_fetch_only = solveMonotoneB(false, true);
      }
      if (hasFetchL || hasIdxL) {
        res.b_max_prefetch_zero_stall = solveMonotoneB(Boolean(cfg.shared_prefix_k), false);
        res.b_max_prefetch_shared_k = solveMonotoneB(true, false);
        res.b_max_joint_zero_stall = Math.min(vramMaxB, res.b_max_prefetch_zero_stall);
      }
      return res;
    };

    var ob = hwEnvelope.operating_bounds;
    var singleBoundsExact = topoInfo
      ? solveLayoutZeroStallBounds(1, 1, null, bsMaxVram)
      : {
        b_max_fetch_only: ob.b_max_fetch_only,
        b_max_prefetch_zero_stall: ob.b_max_prefetch_zero_stall,
        b_max_prefetch_shared_k: ob.b_max_prefetch_shared_k,
        b_max_joint_zero_stall: ob.b_max_joint_zero_stall
      };
    var activeCpLinkForBounds = isMultiGpu
      ? resolveInterconnectProfile(hw, parSuite.inference_parallel.effective_has_scale_up, cfg.cp_size)
      : null;
    var activeVramMaxB = isMultiGpu ? parActive.bs_max_per_gpu : bsMaxVram;
    var activeBudgetMaxB = isMultiGpu ? parActive.bs_max_per_gpu_budget : bsMaxBudget;
    var activeBoundsExact = isMultiGpu
      ? solveLayoutZeroStallBounds(cfg.tp_size, cfg.cp_size, activeCpLinkForBounds, activeVramMaxB)
      : singleBoundsExact;

    ob.b_max_vram_single = bsMaxVram;
    ob.b_max_usable_single = bsMaxVram;
    ob.b_max_budget_single = bsMaxBudget;
    ob.b_max_fetch_only_single = singleBoundsExact.b_max_fetch_only;
    ob.b_max_prefetch_zero_stall_single = singleBoundsExact.b_max_prefetch_zero_stall;
    ob.b_max_prefetch_shared_k_single = singleBoundsExact.b_max_prefetch_shared_k;
    ob.b_max_joint_zero_stall_single = singleBoundsExact.b_max_joint_zero_stall;

    ob.b_max_vram = activeVramMaxB;
    ob.b_max_usable = activeVramMaxB;
    ob.b_max_budget = activeBudgetMaxB;
    ob.b_max_fetch_only = activeBoundsExact.b_max_fetch_only;
    ob.b_max_prefetch_zero_stall = activeBoundsExact.b_max_prefetch_zero_stall;
    ob.b_max_prefetch_shared_k = activeBoundsExact.b_max_prefetch_shared_k;
    ob.b_max_joint_zero_stall = activeBoundsExact.b_max_joint_zero_stall;

    ob.b_max_usable_active = activeVramMaxB;
    ob.b_max_prefetch_zero_stall_active = activeBoundsExact.b_max_prefetch_zero_stall;
    ob.b_max_joint_zero_stall_active = activeBoundsExact.b_max_joint_zero_stall;
    ob.bounds_scope = isMultiGpu ? 'parallel_active' : 'single_gpu';
    ob.active_tp = cfg.tp_size;
    ob.active_cp = cfg.cp_size;

    // =========================================================================
    // 7. ALL 7 GPU HARDWARE CONSTRAINTS DIAGNOSTICS (Chinese, half-width punct)
    // =========================================================================
    var constraints = [];
    var safeBudget = Math.max(0.01, budgetGib);
    var safeRidge = Math.max(1e-6, ridgeFwd);
    var safeRhw = Math.max(1.0, fwdRes.r_hw);
    var safeSmem = Math.max(1.0, hw.smem_kib);
    function texNum(v, dp) {
      if (typeof v !== 'number' || isNaN(v)) return '0';
      if (!isFinite(v)) return (v < 0 ? '-\\infty' : '\\infty');
      return (typeof dp === 'number') ? v.toFixed(dp) : String(Math.round(v));
    }

    // C1: VRAM Capacity Wall (layout-bound under TP/CP, effective cap min(budget, 85% policy), exact sharded breakdown!)
    var c1KvGib = isMultiGpu ? parActive.kv_per_gpu_gib : kvGibBin;
    var c1BsMax = isMultiGpu ? parActive.bs_max_per_gpu : bsMaxVram;
    var c1BsMaxBudget = isMultiGpu ? parActive.bs_max_per_gpu_budget : bsMaxBudget;
    var c1ResBd = parActive.resident_breakdown_per_gpu_gib;
    var safeEffCap = Math.max(0.01, effectiveKvCapGib);
    var c1CapNote = budgetExceedsPolicy
      ? (' (用户预算 ' + budgetGib.toFixed(1) + ' GiB 超出 85% 策略上限 ' + vramPolicyCapGib.toFixed(1) + ' GiB, 安全并发按策略线截断至 B_max=' + c1BsMax + ', 仅按预算为 ' + c1BsMaxBudget + ')')
      : '';
    var c1Status = 'pass';
    var c1Rec = cfg.ssd_offload
      ? ('MFlashKV SSD 卸载已启用: 单卡常驻 ' + c1KvGib.toFixed(2) + ' GiB HBM (' + (isMultiGpu ? '集群逻辑 ' : '逻辑 ') + (kvGibFullSingle * cfg.B).toFixed(2) + ' GiB, ' + (isMultiGpu ? '集群 ' : '') + 'SSD 后备副本 ' + kvGibSsdBin.toFixed(2) + ' GiB, 纯冷 ' + kvGibSsdColdOnlyBin.toFixed(2) + ' GiB), 可安全支持 B_max=' + c1BsMax + c1CapNote + '.')
      : (isMultiGpu
        ? ('TP' + cfg.tp_size + 'xCP' + cfg.cp_size + ' 切分后单卡 KV 仅 ' + c1KvGib.toFixed(2) + ' GiB (单卡基线 ' + kvGibBin.toFixed(2) + ' GiB), 可安全支持 B_max=' + c1BsMax + c1CapNote + '.')
        : ('KV 缓存稳居安全线内, 可安全支持 B_max=' + c1BsMax + c1CapNote + '.'));
    if (!topoValidation.valid) {
      c1Status = 'fail';
      c1Rec = '层表配置无效 (仅诊断预览): ' + (topoValidation.errors.length > 0 ? topoValidation.errors[0].message : 'layer_topology 校验未通过') + '. 修复层表前禁止作为可行方案.';
    } else if (c1KvGib > vramPolicyCapGib) {
      c1Status = 'fail';
      c1Rec = '单卡 KV 超出 85% 显存策略上限 (未计权重与激活, 实际物理 OOM 更早; 安全上限 B_max=' + c1BsMax + ')! 建议启用 Shared-KV, 量化至 FP8/FP4s, 或开启 MFlashKV SSD 卸载 / CP 切分.';
    } else if (c1KvGib > budgetGib) {
      c1Status = 'warn';
      c1Rec = '超出单卡 KV 预算 (' + budgetGib.toFixed(1) + ' GiB), 并发受限至 B_max=' + c1BsMax + '. 建议开启 SSD 卸载, 跨层 KV 共享或 CP 切分.';
    }
    var c1UtilPct = clamp((c1KvGib / safeEffCap) * 100.0, 0, 9999);
    var c1HeadroomPct = clamp((1.0 - c1KvGib / safeEffCap) * 100.0, -9999, 100);
    var c1BdParts =
      (Math.round(L_resident) > 0 ? ('L0-L' + (Math.round(L_resident) - 1)) : '0L 主KV') + ' ' + c1ResBd.l0_l1_main.toFixed(2) +
      ' + 索引 ' + c1ResBd.indexer.toFixed(2) +
      ' + LRU 热池 ' + c1ResBd.hot_lru_pool.toFixed(2) +
      (c1ResBd.swa_local > 0.001 ? (' + SWA ' + c1ResBd.swa_local.toFixed(2)) : '') + ' GiB';
    var c1Cause = (!topoValidation.valid)
      ? ('层表 layer_topology 校验未通过 (' + (topoValidation.errors.length > 0 ? topoValidation.errors[0].code : 'INVALID') + '), 仅提供诊断预览, 禁止作为有效显存合规结论.')
      : ((c1Status === 'fail')
        ? ('当前单卡 KV 达 ' + c1KvGib.toFixed(2) + ' GiB, 超过 ' + hw.short_name + ' ' + hw.vram_gb + ' GiB 显存 85% 策略安全线 (' + vramPolicyCapGib.toFixed(1) + ' GiB, 未扣权重与激活; 安全上限 B_max=' + c1BsMax + '), 主因是 ' + Math.round(bytesPerTokModel) + ' B/tok 在 N=' + formatContextLabel(cfg.N) + ' 线性膨胀.')
        : (c1Status === 'warn'
          ? ('单卡 KV 占 ' + c1KvGib.toFixed(2) + ' GiB 高于设定的 ' + budgetGib.toFixed(1) + ' GiB 预算, 挤压并发上限至 B_max=' + c1BsMax + '.')
          : (cfg.ssd_offload
            ? ('MFlashKV 单卡常驻 HBM 仅 ' + c1KvGib.toFixed(2) + ' GiB (' + c1BdParts + '; ' + (isMultiGpu ? '集群 ' : '') + 'SSD 后备副本 ' + kvGibSsdBin.toFixed(2) + ' GiB, 纯冷 ' + kvGibSsdColdOnlyBin.toFixed(2) + ' GiB), 可安全承载 B_max=' + c1BsMax + c1CapNote + '.')
            : ('单卡仅占 ' + c1KvGib.toFixed(2) + ' GiB (' + (isMultiGpu ? ('单卡基线 ' + kvGibBin.toFixed(2) + ' GiB, ') : '') + Math.round(bytesPerTokModel) + ' B/tok), 在有效安全上限 ' + effectiveKvCapGib.toFixed(1) + ' GiB 内可承载 B_max=' + c1BsMax + ' 条并发' + c1CapNote + '.'))));
    var c1HasExtraTerms = Boolean(idxActive || cfg.kv_seq_compress > 1 || cfg.local_swa_window > 0 || topoInfo || cfg.kv_record_extra_bytes > 0);
    var c1NonOffloadLatex = cfg.swa_enabled
      ? 'M_{\\mathrm{KV}} = B\\big(L_{\\mathrm{full}} N + L_{\\mathrm{SWA}} \\min(N, W)\\big) b_{\\mathrm{rec}} \\le M_{\\mathrm{cap}}'
      : (c1HasExtraTerms
        ? 'M_{\\mathrm{KV}} = B\\left(L_{\\mathrm{eff}} \\frac{N}{C_{\\mathrm{kv}}} b_{\\mathrm{rec}}' + (idxActive ? (' + L_{\\mathrm{idx}} \\frac{N}{C_{\\mathrm{idx}}} b_{\\mathrm{idx}}') : '') + ((cfg.local_swa_window > 0 || topoInfo) ? ' + L_{\\mathrm{loc}} \\min(N, W_{\\mathrm{loc}}) b_{\\mathrm{loc}}' : '') + '\\right) \\le M_{\\mathrm{cap}}'
        : 'M_{\\mathrm{KV}} = B \\cdot N \\cdot L_{\\mathrm{eff}} \\cdot H_{\\mathrm{kv}} \\cdot d_{\\mathrm{store}} \\cdot b_{\\mathrm{kv}} \\le M_{\\mathrm{cap}}');
    var c1CapTagLatex = budgetExceedsPolicy ? '\\;(\\mathrm{85\\%\\,cap})' : '';
    constraints.push({
      id: 'c1_vram',
      index: 1,
      name: '约束 1: HBM / GDDR 容量墙 (KV Cache)',
      short_name: 'HBM 容量墙',
      kicker: 'WALL 01 | HBM CAPACITY',
      direction: 'lower_safer',
      status: c1Status,
      actual: c1KvGib,
      limit: effectiveKvCapGib,
      budget_limit: budgetGib,
      policy_limit: vramPolicyCapGib,
      binding_limit_source: budgetExceedsPolicy ? 'vram_85pct_policy' : 'user_budget',
      budget_headroom_gib: budgetGib - c1KvGib,
      policy_headroom_gib: vramPolicyCapGib - c1KvGib,
      effective_headroom_gib: effectiveKvCapGib - c1KvGib,
      ratio: c1KvGib / safeEffCap,
      util_pct: c1UtilPct,
      headroom_pct: c1HeadroomPct,
      actual_str: cfg.ssd_offload
        ? (c1KvGib.toFixed(2) + ' GiB HBM / 逻辑 ' + (kvGibFullSingle * cfg.B).toFixed(2) + ' (B_max=' + c1BsMax + ')')
        : (c1KvGib.toFixed(2) + ' GiB (B_max=' + c1BsMax + ')'),
      limit_str: budgetExceedsPolicy
        ? ('有效上限 ' + effectiveKvCapGib.toFixed(1) + ' GiB (85% 策略线; 预算 ' + budgetGib.toFixed(1) + ' / ' + hw.vram_gb + ' GiB 卡)')
        : (budgetGib.toFixed(1) + ' GiB 预算 / ' + hw.vram_gb + ' GiB 卡 (85% 策略线 ' + vramPolicyCapGib.toFixed(1) + ' GiB)'),
      margin_str: c1KvGib <= effectiveKvCapGib
        ? ('余量 +' + (effectiveKvCapGib - c1KvGib).toFixed(2) + ' GiB')
        : ('超限 +' + (c1KvGib - effectiveKvCapGib).toFixed(2) + ' GiB'),
      formula: 'M_KV = B * [L_eff*(N/C_kv)*b_rec + L_idx*(N/C_idx)*b_idx + M_SWA] <= min(Budget, 0.85*VRAM)',
      formula_latex: cfg.ssd_offload
        ? 'M_{\\mathrm{HBM}} = B\\big(L_{\\mathrm{res}} N b_{\\mathrm{KV}} + L_{\\mathrm{idx}} N b_{\\mathrm{idx}} + L_{\\mathrm{off}} Q_{\\mathrm{hot}} b_{\\mathrm{KV}} + M_{\\mathrm{SWA}}\\big) \\le M_{\\mathrm{cap}}'
        : c1NonOffloadLatex,
      formula_live_latex: cfg.ssd_offload
        ? ('M_{\\mathrm{HBM}} = ' + texNum(c1KvGib, 2) + '\\,\\mathrm{GiB} ' + (c1KvGib <= effectiveKvCapGib ? '\\le' : '>') + ' ' + texNum(effectiveKvCapGib, 1) + '\\,\\mathrm{GiB}' + c1CapTagLatex + ' \\;\\big(M_{\\mathrm{SSD}} = ' + texNum(kvGibSsdBin, 2) + '\\,\\mathrm{GiB},\\; B_{\\max} = ' + texNum(c1BsMax) + '\\big)')
        : ('M_{\\mathrm{KV}} = ' + texNum(c1KvGib, 2) + '\\,\\mathrm{GiB} ' + (c1KvGib <= effectiveKvCapGib ? '\\le' : '>') + ' ' + texNum(effectiveKvCapGib, 1) + '\\,\\mathrm{GiB}' + c1CapTagLatex + ', \\quad B_{\\max} = ' + texNum(c1BsMax)),
      bottleneck_cause: c1Cause,
      hw_context: [
        hw.vram_gb + ' GiB ' + (hw.bw_gbs >= 2000 ? 'HBM' : 'GDDR'),
        Math.round(bytesPerTokModel) + ' B/tok',
        'B_max=' + c1BsMax,
        cfg.ssd_offload
          ? ('MFlashKV SSD ' + kvGibSsdBin.toFixed(2) + ' GiB (纯冷 ' + kvGibSsdColdOnlyBin.toFixed(2) + ', DWPD ' + ssdDwpd100k.toFixed(2) + ')')
          : (cfg.swa_enabled ? ('SWA ' + kvGibSwaSingle.toFixed(2) + ' + Full ' + kvGibGlobalSingle.toFixed(2) + ' GiB') : (isMultiGpu ? ('TP' + cfg.tp_size + 'xCP' + cfg.cp_size + ' 切分') : '纯片内 HBM 驻留'))
      ],
      hw_mitigation: [
        '降低 H_kv -> 1 (MQA/Shared-KV) 或跨层 KV 共享, 压低每 token 字节密度',
        '量化 KV 至 FP8/FP4s 或开启 MFlashKV 4 KiB SSD 异步卸载 + 全局 LRU',
        '长上下文使用 CP 线性 1/CP 切分 KV (严禁对 H_kv=1 使用重型 TP)'
      ],
      ref_doc: 'attn.md Sec 1.1 & 4.2 / attn_bound.md Sec 5.1',
      recommendation: c1Rec
    });

    // C2: HBM Bandwidth Wall & Decode AI
    var c2Ratio = decAiExact / safeRidge;
    var c2Status = (c2Ratio >= 1.0) ? 'pass' : (c2Ratio >= 0.40 ? 'warn' : 'fail');
    var c2Rec = (c2Status === 'pass')
      ? '单步 Decode 已跨过芯片 Roofline 拐点, 进入高算力利用区!'
      : (c2Status === 'warn'
        ? '处于中高带宽利用率区间 (' + (c2Ratio * 100).toFixed(1) + '% 拐点). 开启 N_q>=4 投机解码或 Prefix Caching 可进一步打满算力.'
        : '严重受困 HBM 带宽墙 (仅达拐点 ' + (c2Ratio * 100).toFixed(1) + '%). 建议拉高 G->128, 启用 Shared-KV, 降精度至 FP8/FP4s 或投机解码.');
    var gMinRidgeStr = isFinite(hwEnvelope.operating_bounds.g_min_ridge_1step)
      ? String(Math.ceil(hwEnvelope.operating_bounds.g_min_ridge_1step))
      : 'Inf';
    var c2Cause = (c2Status === 'pass')
      ? ('Decode AI ' + decAiExact.toFixed(1) + ' FLOPs/B 跨过 ' + hw.short_name + ' ' + fwdRes.prec + ' 拐点 I*=' + ridgeFwd.toFixed(1) + ', 摆脱 HBM 带宽束缚 (当前活跃瓶颈: ' + decBottleneck + ').')
      : ('Decode 仅达芯片拐点 ' + (c2Ratio * 100).toFixed(1) + '% (G_dec=' + G_dec.toFixed(0) + ', KV=' + effectiveKvPrec + '), 每加载 1 B KV 仅产生 ' + decAiExact.toFixed(1) + ' FLOPs, 需 G>=' + gMinRidgeStr + ' 或投机解码跨过 I*=' + ridgeFwd.toFixed(1) + '.');
    constraints.push({
      id: 'c2_hbm_bw',
      index: 2,
      name: '约束 2: HBM 带宽墙与算术强度 (Decode AI)',
      short_name: 'HBM 带宽墙',
      kicker: 'WALL 02 | HBM BANDWIDTH & AI',
      direction: 'higher_better',
      direction_label: '越高越优 (>=100% 拐点)',
      status: c2Status,
      actual: decAiExact,
      limit: ridgeFwd,
      ratio: c2Ratio,
      util_pct: clamp(c2Ratio * 100.0, 0, 999),
      headroom_pct: clamp((c2Ratio - 1.0) * 100.0, -100, 999),
      actual_str: decAiExact.toFixed(2) + ' FLOPs/B (渐近 ' + decAiAsym.toFixed(1) + ')',
      limit_str: '拐点 I*=' + ridgeFwd.toFixed(1) + ' (' + fwdRes.prec + ')',
      margin_str: (c2Ratio >= 1.0)
        ? ('超拐点 ' + c2Ratio.toFixed(2) + 'x (' + decBottleneck + '-Bound)')
        : ('距拐点 ' + (c2Ratio * 100).toFixed(1) + '% (Memory-Bound)'),
      formula: 'I_dec = FLOPs / Bytes_HBM  vs  I* = P_TC / BW_HBM',
      formula_latex: 'I_{\\mathrm{dec}} = \\frac{\\mathrm{FLOPs}_{\\mathrm{dec}}}{\\mathrm{Bytes}_{\\mathrm{HBM}}} \\;\\text{vs}\\; I^* = \\frac{P_{\\mathrm{TC}}}{B_{\\mathrm{HBM}}}, \\quad I_{\\mathrm{asym}} = \\frac{2 H_q (d_k + d_v)\\rho_{\\mathrm{reuse}}}{b_{\\mathrm{rec}}}',
      formula_live_latex: 'I_{\\mathrm{dec}} = ' + texNum(decAiExact, 2) + ' ' + (decAiExact >= ridgeFwd ? '\\ge' : '<') + ' I^* = \\frac{' + texNum(fwdRes.peak_tflops, 0) + ' \\times 10^3}{' + texNum(hw.bw_gbs, 0) + '} = ' + texNum(ridgeFwd, 1) + '\\,\\mathrm{FLOPs/B} \\;\\big(I_{\\mathrm{asym}} = ' + texNum(decAiAsym, 1) + '\\big)',
      bottleneck_cause: c2Cause,
      hw_context: [
        'BW ' + hw.bw_gbs + ' GB/s',
        fwdRes.prec + ' ' + fwdRes.peak_tflops.toFixed(0) + ' TF',
        'I*=' + ridgeFwd.toFixed(1) + ' FLOPs/B',
        'G_min_ridge=' + gMinRidgeStr
      ],
      hw_mitigation: [
        '拉高跨头共享比 G -> 128 并启用 Shared-KV (直接将渐近 AI 翻倍)',
        '降低 KV 精度至 FP8/FP4s (单卡需原生支持或低开销寄存器解包)',
        '开启 N_q>=4 投机解码 / Prefix Caching, 或通过 CP 聚合 CP*BW_card HBM 带宽'
      ],
      ref_doc: 'attn.md Sec 1.2 & 4.3 / v1v2.md Sec 6.1',
      recommendation: c2Rec
    });

    // C3: MMA Tile Zero-Padding Wall (exact per-KV-group padding & LCM zero-pad N_q!)
    var c3Status = (decMmaUtil >= 0.999) ? 'pass' : (decMmaUtil >= 0.50 ? 'warn' : 'fail');
    var c3WastePct = (1.0 - decMmaUtil) * 100.0;
    var nqZeroPad = nqZeroPadSingle;
    var mmaTailRows = Math.round(mmaRowsDec) % hw.mma_m;
    var mmaRowsLabel = decHeadsDivisible
      ? ('N_q*G=' + mmaRowsDec)
      : ('总行 ' + mmaTotalActualRowsDec + '/' + mmaTotalPaddedRowsDec + ' (非整除分组)');
    var c3Rec = (c3Status === 'pass')
      ? (decHeadsDivisible ? ('N_q * G = ' + mmaRowsDec) : ('分组行 ' + mmaTotalActualRowsDec)) + ' 完美填满硬件 M=' + hw.mma_m + ' Tensor Core Tile, 零填充浪费.'
      : '单步解码存在 ' + c3WastePct.toFixed(1) + '% MMA 零填充浪费! 建议将头共享比 G 调整为 ' + hw.mma_m + ' 的整倍数, 或开启投机解码令 N_q 为 ' + nqZeroPad + ' 的整倍数 (最小 N_q=' + nqZeroPad + ' 消除尾块填充).';
    var c3Cause = (c3Status === 'pass')
      ? ('单组查询行数 ' + mmaRowsLabel + ' 整除 ' + hw.short_name + ' ' + hwEnvelope.fa_kernel.mma_inst + ' (M=' + hw.mma_m + '), 零填充空转.')
      : ((!decHeadsDivisible
        ? ('H_q=' + cfg.H_q + ' 无法整除 H_kv=' + H_kv_dec + ', 独立分组填充后有效/填充行 ' + mmaTotalActualRowsDec + '/' + mmaTotalPaddedRowsDec)
        : (mmaRowsDec < hw.mma_m
          ? ('N_q*G=' + mmaRowsDec + ' 小于 M=' + hw.mma_m + ' 软件行块粒度')
          : ('N_q*G=' + mmaRowsDec + ' 非 M=' + hw.mma_m + ' 整倍数 (尾块 ' + mmaTailRows + '/' + hw.mma_m + ' 行)'))) +
        ', ' + c3WastePct.toFixed(1) + '% MMA 槽位补零空转; AB Swap 2-GEMM 综合形状效率 ' + (hwEnvelope.fa_kernel.ab_swap_mma_util * 100).toFixed(1) + '% (0% HBM AI 增益).');
    constraints.push({
      id: 'c3_mma_tile',
      index: 3,
      name: '约束 3: Tensor Core / MMA Tile 零填充墙',
      short_name: 'MMA Tile 墙',
      kicker: 'WALL 03 | TENSOR CORE MMA TILE',
      direction: 'higher_better',
      direction_label: '越高越优 (100% 零填充)',
      status: c3Status,
      actual: decMmaUtil * 100.0,
      limit: 100.0,
      ratio: decMmaUtil,
      util_pct: decMmaUtil * 100.0,
      headroom_pct: (decMmaUtil - 1.0) * 100.0,
      actual_str: (decMmaUtil * 100.0).toFixed(1) + '% (' + mmaRowsLabel + ')',
      limit_str: 'M_MMA=' + hw.mma_m + ' (需 100%)',
      margin_str: c3WastePct > 0.05 ? ('浪费 ' + c3WastePct.toFixed(1) + '% 算力') : '零填充浪费',
      formula: 'eta_MMA = (N_q * G) / (M_MMA * ceil(N_q * G / M_MMA))',
      formula_latex: '\\eta_{\\mathrm{MMA}} = \\frac{N_q G}{M_{\\mathrm{MMA}} \\lceil N_q G / M_{\\mathrm{MMA}} \\rceil}, \\quad G = \\frac{H_q}{H_{\\mathrm{kv}}}',
      formula_live_latex: decHeadsDivisible
        ? ('\\eta_{\\mathrm{MMA}} = \\frac{' + texNum(cfg.N_q) + ' \\times ' + texNum(G_dec, 0) + '}{' + texNum(hw.mma_m) + ' \\times ' + texNum(Math.max(1, Math.ceil(mmaRowsDec / Math.max(1, hw.mma_m)))) + '} = ' + texNum(decMmaUtil * 100.0, 1) + '\\%')
        : ('\\eta_{\\mathrm{MMA}} = \\frac{' + texNum(mmaTotalActualRowsDec) + '}{' + texNum(Math.max(1, mmaTotalPaddedRowsDec)) + '} = ' + texNum(decMmaUtil * 100.0, 1) + '\\%'),
      bottleneck_cause: c3Cause,
      hw_context: [
        hwEnvelope.fa_kernel.mma_inst,
        'M_MMA=' + hw.mma_m,
        mmaRowsLabel,
        'AB-Swap ' + (hwEnvelope.fa_kernel.ab_swap_mma_util * 100).toFixed(1) + '% (0% AI)'
      ],
      hw_mitigation: [
        '将头共享比 G 设为 M_MMA (' + hw.mma_m + ') 整倍数, 避免 TP 切分令 G_local 坍缩',
        '开启 N_q 为 ' + nqZeroPad + ' 整倍数的投机解码或跨请求前缀共享拼行 (零尾块最小 N_q=' + nqZeroPad + ')',
        '在 H20 等低拐点算力受限卡上启用 AB Swap (仅修补 MMA 形状, 不提升 HBM AI)'
      ],
      ref_doc: 'gqa.md Sec 3-4 / attn_bound.md Sec 4.1.2',
      recommendation: c3Rec
    });

    // C4: SFU (exp) / Softmax Wall (Multi-Phase x Multi-Precision + Combine exp2 + Indexer Role + Active Bottleneck)
    var sfuStatusOf = function (etaVal) {
      return (etaVal >= 0.85) ? 'pass' : (etaVal >= 0.60 ? 'warn' : 'fail');
    };
    var fp4LabelHw = (hw.tmem_kib > 0 || hw.arch_gen.indexOf('Blackwell') >= 0 || hw.arch_gen.indexOf('Rubin') >= 0) ? 'NVFP4' : 'FP4';
    var precDisplayName = function (pName) {
      return (pName === 'FP4') ? fp4LabelHw : pName;
    };
    var klBwdActive = Boolean(cfg.kl_bwd_enabled && cfg.sparse_enabled && idxActive && eKlTotal > 0);
    var klFlopsPerExp = 2.0 * d_k_bwd;
    var safeBwdRhw = Math.max(1.0, bwdRes.r_hw);

    var sfuPhasePrefill = {
      id: 'prefill',
      label: 'Prefill',
      d_k: d_k_pre,
      d_v: d_v_pre,
      rho_raw: preFlopsPerExpRaw,
      rho_eff: preFlopsPerExp,
      exp_mult: preCombineExpMult,
      exp_mult_exact: preCombineExpMultExact,
      extra_exp_note: (preCombineExpMult > 1.0001)
        ? ('KV-Outer Combine +' + ((preCombineExpMult - 1.0) * 100.0).toFixed(2) + '% exp2 (1+1/B_k)')
        : ((cfg.local_swa_window > 0 || topoInfo) ? 'Global + Local SWA 双流在线 Softmax' : 'Q-Outer 单次在线 Softmax'),
      r_hw: fwdRes.r_hw,
      prec: fwdRes.prec,
      prec_label: precDisplayName(fwdRes.prec),
      eta: preSfuCap,
      coverage_pct: clamp((preFlopsPerExp / safeRhw) * 100.0, 0, 999),
      status: sfuStatusOf(preSfuCap),
      bottleneck: preBottleneck,
      is_actual_bottleneck: (preBottleneck === 'SFU')
    };
    var sfuPhaseDecode = {
      id: 'decode',
      label: 'Decode',
      d_k: d_k_dec,
      d_v: d_v_dec,
      rho_raw: decFlopsPerExp,
      rho_eff: decFlopsPerExpEff,
      exp_mult: decSplitKvExpMult,
      extra_exp_note: (decSplitKvExpMult > 1.0001)
        ? ('Split-KV CP=' + cfg.cp_size + ' Combine +' + ((decSplitKvExpMult - 1.0) * 100.0).toFixed(2) + '% exp2')
        : (isLatentMode && cfg.mla_absorbed ? '吸收态宽头 (576/512) 充分摊薄 exp' : ((cfg.local_swa_window > 0 || topoInfo) ? 'Global + Local SWA 双流在线 Softmax' : '单次在线 Softmax')),
      r_hw: fwdRes.r_hw,
      prec: fwdRes.prec,
      prec_label: precDisplayName(fwdRes.prec),
      eta: decSfuUtilCapEff,
      coverage_pct: clamp((decFlopsPerExpEff / safeRhw) * 100.0, 0, 999),
      status: sfuStatusOf(decSfuUtilCapEff),
      bottleneck: decBottleneck,
      is_actual_bottleneck: (decBottleneck === 'SFU')
    };
    var sfuPhaseBwd = {
      id: 'bwd',
      label: 'Backward',
      active: Boolean(cfg.recompute_p),
      recompute_p: Boolean(cfg.recompute_p),
      d_k: d_k_bwd,
      d_v: d_v_bwd,
      rho_raw: bwdFlopsPerExp,
      rho_eff: bwdFlopsPerExp,
      exp_mult: 1.0,
      extra_exp_note: cfg.recompute_p ? '5-GEMM 重算 P: 2(3d_k+2d_v) 高度摊薄' : '未开 recompute_p (无反向 exp, 换取 HBM 存 P)',
      r_hw: bwdRes.r_hw,
      prec: bwdRes.prec,
      prec_label: precDisplayName(bwdRes.prec),
      eta: bwdSfuCap,
      coverage_pct: cfg.recompute_p ? clamp((bwdFlopsPerExp / safeBwdRhw) * 100.0, 0, 999) : 999,
      status: sfuStatusOf(bwdSfuCap),
      bottleneck: bwdBottleneck,
      is_actual_bottleneck: (bwdBottleneck === 'SFU')
    };
    var sfuPhaseKl = {
      id: 'kl_bwd',
      label: 'KL 教师反向',
      active: klBwdActive,
      d_k: d_k_bwd,
      d_v: 0,
      rho_raw: klFlopsPerExp,
      rho_eff: klFlopsPerExp,
      exp_mult: 1.0,
      extra_exp_note: klBwdActive
        ? '仅教师 QK^T + Softmax (无 PV GEMM), rho_KL=2*d_k 减半'
        : ('未启用 (若开启则无 PV GEMM, rho_KL=2*d_k=' + Math.round(klFlopsPerExp) + ')'),
      r_hw: bwdRes.r_hw,
      prec: bwdRes.prec,
      prec_label: precDisplayName(bwdRes.prec),
      eta: bwdKlSfuCap,
      coverage_pct: clamp((klFlopsPerExp / safeBwdRhw) * 100.0, 0, 999),
      status: sfuStatusOf(bwdKlSfuCap),
      bottleneck: (bwdKlSfuCap < 1.0) ? 'SFU' : 'COMP',
      is_actual_bottleneck: Boolean(klBwdActive && bwdKlSfuCap < 1.0 && (bwdKlSfuCap * bwdRes.peak_tflops <= (hw.bw_gbs / 1000.0) * klAi))
    };

    var rhoFwdGov = Math.min(preFlopsPerExp, decFlopsPerExpEff);
    var sfuPrecMatrix = [];
    var sfuPrecCandidates = [
      { prec: 'BF16', label: 'BF16', r_hw: hw.r_hw_bf16, supported: true },
      { prec: 'FP8',  label: 'FP8',  r_hw: hw.r_hw_fp8,  supported: hw.native_fp8 },
      { prec: 'FP4',  label: fp4LabelHw, r_hw: hw.r_hw_fp4, supported: hw.native_fp4 }
    ];
    var fp8PrecRow = null;
    var fp4PrecRow = null;
    var lowPrecWorstRow = null;
    for (var spci = 0; spci < sfuPrecCandidates.length; spci++) {
      var spc = sfuPrecCandidates[spci];
      if (!spc.supported) continue;
      var safePRhw = Math.max(1.0, spc.r_hw);
      var pEtaPre = Math.min(1.0, preFlopsPerExp / safePRhw);
      var pEtaDec = Math.min(1.0, decFlopsPerExpEff / safePRhw);
      var pEtaGov = Math.min(pEtaPre, pEtaDec);
      var pRow = {
        prec: spc.prec,
        label: spc.label,
        is_active: (fwdRes.prec === spc.prec),
        r_hw: spc.r_hw,
        dk_dv_star: spc.r_hw / 2.0,
        eta: pEtaGov,
        eta_pre: pEtaPre,
        eta_dec: pEtaDec,
        coverage_pct: clamp((rhoFwdGov / safePRhw) * 100.0, 0, 999),
        status: sfuStatusOf(pEtaGov)
      };
      sfuPrecMatrix.push(pRow);
      if (spc.prec === 'FP8') fp8PrecRow = pRow;
      if (spc.prec === 'FP4') fp4PrecRow = pRow;
      if (!pRow.is_active && pRow.r_hw > fwdRes.r_hw) {
        if (!lowPrecWorstRow || pRow.eta < lowPrecWorstRow.eta - 1e-9 || (Math.abs(pRow.eta - lowPrecWorstRow.eta) <= 1e-9 && pRow.r_hw > lowPrecWorstRow.r_hw)) {
          lowPrecWorstRow = pRow;
        }
      }
    }

    var idxCounterfactualRho = 2.0 * cfg.d_I;
    var idxCfEtaActive = Math.min(1.0, idxCounterfactualRho / safeRhw);
    var idxCfEtaFp8 = hw.native_fp8 ? Math.min(1.0, idxCounterfactualRho / Math.max(1.0, hw.r_hw_fp8)) : null;
    var idxCfEtaFp4 = hw.native_fp4 ? Math.min(1.0, idxCounterfactualRho / Math.max(1.0, hw.r_hw_fp4)) : null;
    var idxSfuModeLabel = '无稀疏索引器';
    if (idxActive) {
      if (cfg.C_idx > 1 && cfg.hsi_pool === 0) {
        idxSfuModeLabel = '无检索 exp (写 KV 一次性 4x 池化, 检索 Max-Max)';
      } else if (cfg.hsi_pool > 0) {
        idxSfuModeLabel = '无检索 exp (HSI 层次索引免 Softmax)';
      } else if (cfg.H_I >= 32) {
        idxSfuModeLabel = '无检索 exp (ReLU 线性打分免 Softmax)';
      } else {
        idxSfuModeLabel = '无检索 exp (原始 Max-Max 块打分)';
      }
    } else if (cfg.swa_enabled || cfg.local_swa_window > 0) {
      idxSfuModeLabel = '无索引器 (SWA 窗口与全局共享标准 Softmax)';
    }
    var idxSfuNote = idxActive
      ? ('索引器无 PV GEMM, 若含 Softmax 则 rho_idx=2*d_I=' + Math.round(idxCounterfactualRho) + ' (当前 ' + precDisplayName(fwdRes.prec) + ' 仅 ' + (idxCfEtaActive * 100.0).toFixed(1) + '%' + (idxCfEtaFp8 !== null ? (', FP8 仅 ' + (idxCfEtaFp8 * 100.0).toFixed(1) + '%') : '') + (idxCfEtaFp4 !== null ? (', ' + fp4LabelHw + ' 仅 ' + (idxCfEtaFp4 * 100.0).toFixed(1) + '%') : '') + '), 故架构刻意剔除检索 Softmax.')
      : '当前架构无独立稀疏索引器, 全部 SFU 指数开销集中于主注意力分支.';
    var sfuIndexerInfo = {
      has_indexer: Boolean(idxActive),
      uses_exp: false,
      mode_label: idxSfuModeLabel,
      H_I: cfg.H_I,
      d_I: cfg.d_I,
      counterfactual_rho: idxCounterfactualRho,
      counterfactual_eta_active: idxCfEtaActive,
      counterfactual_eta_fp8: idxCfEtaFp8,
      counterfactual_eta_fp4: idxCfEtaFp4,
      note: idxSfuNote
    };

    // Determine governing active phase across Prefill, Decode, Backward (if recompute_p), and KL Backward (if active)
    var worstActivePhaseObj = sfuPhasePrefill;
    if (sfuPhaseDecode.eta < worstActivePhaseObj.eta - 1e-9 ||
        (Math.abs(sfuPhaseDecode.eta - worstActivePhaseObj.eta) <= 1e-9 && sfuPhaseDecode.rho_eff < worstActivePhaseObj.rho_eff - 1e-9)) {
      worstActivePhaseObj = sfuPhaseDecode;
    }
    if (sfuPhaseBwd.active && sfuPhaseBwd.eta < worstActivePhaseObj.eta - 1e-9) {
      worstActivePhaseObj = sfuPhaseBwd;
    }
    if (sfuPhaseKl.active && sfuPhaseKl.eta < worstActivePhaseObj.eta - 1e-9) {
      worstActivePhaseObj = sfuPhaseKl;
    }

    var legacyBf16Trap = Boolean(
      fwdRes.prec === 'BF16' &&
      ((fp8PrecRow && fp8PrecRow.eta < 0.85) || (fp4PrecRow && fp4PrecRow.eta < 0.60))
    );
    var fp8ToFp4Risk = Boolean(fwdRes.prec === 'FP8' && fp4PrecRow && fp4PrecRow.eta < 0.85);
    var anyActualSfuBottleneck = Boolean(
      sfuPhasePrefill.is_actual_bottleneck ||
      sfuPhaseDecode.is_actual_bottleneck ||
      sfuPhaseBwd.is_actual_bottleneck ||
      sfuPhaseKl.is_actual_bottleneck
    );

    var c4Status = 'pass';
    if (worstActivePhaseObj.eta < 0.60) {
      c4Status = 'fail';
    } else if (worstActivePhaseObj.eta < 0.85) {
      c4Status = 'warn';
    } else if (legacyBf16Trap) {
      c4Status = 'warn';
    }

    var worstActiveRho = worstActivePhaseObj.rho_eff;
    var worstActiveRhw = worstActivePhaseObj.r_hw;
    var worstActiveEta = worstActivePhaseObj.eta;
    var worstActivePrecLabel = worstActivePhaseObj.prec_label;
    var c4CoveragePct = clamp((worstActiveRho / Math.max(1.0, worstActiveRhw)) * 100.0, 0, 999);
    var c4HeadroomPct = clamp(((worstActiveRho / Math.max(1.0, worstActiveRhw)) - 1.0) * 100.0, -100, 999);
    var c4StarActive = worstActiveRhw / 2.0;
    var c4Min85Active = 0.85 * c4StarActive;
    var rhoDecStr = (decSplitKvExpMult > 1.0001) ? decFlopsPerExpEff.toFixed(1) : String(Math.round(decFlopsPerExpEff));
    var rhoPreStr = (preCombineExpMult > 1.0001) ? preFlopsPerExp.toFixed(1) : String(Math.round(preFlopsPerExp));
    var rhoGovStr = (worstActivePhaseObj.exp_mult > 1.0001) ? worstActiveRho.toFixed(1) : String(Math.round(worstActiveRho));

    var sfuBreakdown = {
      phases: {
        prefill: sfuPhasePrefill,
        decode: sfuPhaseDecode,
        bwd: sfuPhaseBwd,
        kl_bwd: sfuPhaseKl
      },
      precision_matrix: sfuPrecMatrix,
      indexer_sfu: sfuIndexerInfo,
      worst_active_phase: worstActivePhaseObj.id,
      worst_active_label: worstActivePhaseObj.label,
      worst_active_eta: worstActiveEta,
      worst_active_rho: worstActiveRho,
      worst_active_r_hw: worstActiveRhw,
      worst_active_prec: worstActivePhaseObj.prec,
      legacy_bf16_trap: legacyBf16Trap,
      fp8_to_fp4_risk: fp8ToFp4Risk,
      low_prec_risk: Boolean(legacyBf16Trap || fp8ToFp4Risk),
      low_prec_worst_prec: lowPrecWorstRow ? lowPrecWorstRow.prec : null,
      low_prec_worst_label: lowPrecWorstRow ? lowPrecWorstRow.label : null,
      low_prec_worst_eta: lowPrecWorstRow ? lowPrecWorstRow.eta : null,
      low_prec_worst_r_hw: lowPrecWorstRow ? lowPrecWorstRow.r_hw : null,
      any_actual_sfu_bottleneck: anyActualSfuBottleneck
    };
    hwEnvelope.sfu.breakdown = sfuBreakdown;

    var actualBnSummary = '实际 Roofline 瓶颈: Prefill=' + preBottleneck + ', Decode=' + decBottleneck + (sfuPhaseBwd.active ? (', Bwd=' + bwdBottleneck) : '');
    var c4ActualStr = rhoGovStr + ' FLOPs/exp (' + worstActivePhaseObj.label + ' ' + (worstActiveEta * 100.0).toFixed(1) + '% 上限)';
    var c4LimitStr = 'R_HW=' + worstActiveRhw + ' (' + worstActivePrecLabel + ')';
    var c4MarginStr = '';
    if (worstActiveEta < 0.85) {
      c4MarginStr = worstActivePhaseObj.label + ' SFU 截断 -' + ((1.0 - worstActiveEta) * 100.0).toFixed(1) + '%';
    } else if (legacyBf16Trap && lowPrecWorstRow) {
      c4MarginStr = '当前 BF16 免疫 / 升 ' + lowPrecWorstRow.label + ' 仅 ' + (lowPrecWorstRow.eta * 100.0).toFixed(1) + '%';
    } else if (fp8ToFp4Risk && fp4PrecRow) {
      c4MarginStr = '当前 FP8 达标 / ' + fp4PrecRow.label + ' 仅 ' + (fp4PrecRow.eta * 100.0).toFixed(1) + '%';
    } else {
      c4MarginStr = worstActiveRho >= worstActiveRhw
        ? ('全阶段免疫 SFU 墙 (+' + Math.round(worstActiveRho - worstActiveRhw) + ')')
        : ('全阶段达标 (' + (worstActiveEta * 100.0).toFixed(1) + '% >= 85%)');
    }

    var c4Cause = '';
    var c4Rec = '';
    if (worstActivePhaseObj.id === 'kl_bwd' && worstActiveEta < 0.85) {
      c4Cause = 'KL 教师反向仅做 QK^T + Softmax (无 PV GEMM), 有效配比骤降至 rho_KL=2*d_k=' + Math.round(klFlopsPerExp) + ' vs ' + hw.short_name + ' ' + worstActivePrecLabel + ' R_HW=' + worstActiveRhw + ', SFU 上限被截断至 ' + (worstActiveEta * 100.0).toFixed(1) + '% (前向 Prefill/Decode 为 ' + (preSfuCap * 100.0).toFixed(1) + '%/' + (decSfuUtilCapEff * 100.0).toFixed(1) + '%). ' + actualBnSummary + '.';
      c4Rec = 'KL 教师反向受无 PV 的 SFU 指数墙锁死在 ' + (worstActiveEta * 100.0).toFixed(1) + '%! 建议将 KL 蒸馏限于少量层或低频步, 或拓宽 d_k >= ' + Math.ceil(c4Min85Active) + ' 摊薄无 PV 指数耗时.';
    } else if (worstActiveEta < 0.85) {
      var phaseDiffNote = (d_k_pre !== d_k_dec || d_v_pre !== d_v_dec)
        ? (' (Decode 吸收态 ' + rhoDecStr + ' 达 ' + (decSfuUtilCapEff * 100.0).toFixed(1) + '%, 但 Prefill 非吸收 ' + d_k_pre + '/' + d_v_pre + ' 仅 ' + rhoPreStr + ' FLOPs/exp)')
        : (preCombineExpMult > 1.0001 ? (' (含 KV-Outer Combine 1+1/B_k=' + preCombineExpMult.toFixed(4) + 'x 额外 exp2)') : '');
      c4Cause = hw.short_name + ' ' + worstActivePrecLabel + ' 有效 SFU ' + hwEnvelope.sfu.eff_texps.toFixed(2) + ' TExp/s (裸 ' + hw.sfu_texps.toFixed(1) + ' TExp/s, R_HW=' + worstActiveRhw + ') 要求 d_k+d_v>=' + Math.round(c4StarActive) + ' (85% 门槛 ' + Math.ceil(c4Min85Active) + '), 当前 ' + worstActivePhaseObj.label + ' 仅 ' + rhoGovStr + ' FLOPs/exp -> 上限 ' + (worstActiveEta * 100.0).toFixed(1) + '%' + phaseDiffNote + '. ' + actualBnSummary + (anyActualSfuBottleneck ? ' (当前已触及真实 SFU 瓶颈!).' : ' (当前尚被 BW/MMA 掩蔽, 一旦算强提升将直接撞 SFU 墙).');
      c4Rec = worstActivePhaseObj.label + ' 阶段受非对称 SFU 指数墙截断至 ' + (worstActiveEta * 100.0).toFixed(1) + '%! ' + (isLatentMode && worstActivePhaseObj.id === 'prefill' ? '非吸收 Prefill 无法享受 576/512 宽头保护, 需配合 DSA 吸收态或 FA4 多项式 exp2 缓解.' : '建议拓宽 (d_k, d_v) 至 (256, 192)+ 配合 Shared-KV, 并在索引器中彻底剔除 exp.');
    } else if (legacyBf16Trap && lowPrecWorstRow) {
      var trapDetails = [];
      if (fp8PrecRow && fp8PrecRow.eta < 0.85) trapDetails.push('FP8 (R_HW=' + fp8PrecRow.r_hw + ') -> ' + (fp8PrecRow.eta * 100.0).toFixed(1) + '%');
      if (fp4PrecRow && fp4PrecRow.eta < 0.85) trapDetails.push(fp4PrecRow.label + ' (R_HW=' + fp4PrecRow.r_hw + ') -> ' + (fp4PrecRow.eta * 100.0).toFixed(1) + '%');
      c4Cause = '窄头 (' + d_k_pre + '/' + d_v_pre + ', rho=' + rhoGovStr + (preCombineExpMult > 1.0001 ? ', 含 KV-Outer Combine 1+1/B_k=' + preCombineExpMult.toFixed(4) + 'x' : '') + ') 仅因当前停留在 BF16 (R_HW=' + worstActiveRhw + ') 暂避 SFU 墙; 一旦启用 ' + hw.short_name + ' 原生低精度将撞 SFU 墙: ' + trapDetails.join(', ') + '. ' + actualBnSummary + ' (BF16 浪费 2x-' + (hw.native_fp4 ? '6x' : '2x') + ' Tensor Core 算力).';
      c4Rec = '存在低精度 SFU 陷阱: 当前 BF16 看似免疫, 但 ' + d_k_pre + '/' + d_v_pre + ' 窄头在 ' + hw.short_name + ' 切至 ' + lowPrecWorstRow.label + ' 将暴跌至 ' + (lowPrecWorstRow.eta * 100.0).toFixed(1) + '% (' + lowPrecWorstRow.status.toUpperCase() + ')! 建议按 MSA2 范式拓宽头维至 (256, 192)+ 并启用 Shared-KV 协同切换 FP8/NVFP4.';
    } else {
      var fp4AdvNote = (fp8ToFp4Risk && fp4PrecRow)
        ? (' (注: 若升级至 ' + fp4PrecRow.label + ' R_HW=' + fp4PrecRow.r_hw + ', 上限将降至 ' + (fp4PrecRow.eta * 100.0).toFixed(1) + '% ' + fp4PrecRow.status.toUpperCase() + ')')
        : '';
      c4Cause = hw.short_name + ' ' + worstActivePrecLabel + ' 有效 SFU ' + hwEnvelope.sfu.eff_texps.toFixed(2) + ' TExp/s (裸 ' + hw.sfu_texps.toFixed(1) + ' TExp/s, R_HW=' + worstActiveRhw + '), 全阶段最紧 ' + worstActivePhaseObj.label + ' rho=' + rhoGovStr + ' 达成 ' + (worstActiveEta * 100.0).toFixed(1) + '% 上限' + fp4AdvNote + '. ' + actualBnSummary + '.';
      c4Rec = '当前 ' + worstActivePrecLabel + ' 下 Prefill/Decode/Bwd 全阶段 SFU 达标 (最紧 ' + worstActivePhaseObj.label + ' ' + (worstActiveEta * 100.0).toFixed(1) + '%).' + (fp8ToFp4Risk && fp4PrecRow ? (' 若未来切至 ' + fp4PrecRow.label + ' (下界 ' + Math.round(fp4PrecRow.dk_dv_star) + '), 需进一步拓宽头维或借助 FA4 多项式 exp2.') : '');
    }

    var c4FormulaLatex = klBwdActive
      ? '\\rho_{\\mathrm{SFU}} = \\frac{2(d_k+d_v)}{e_{\\mathrm{exp}}} \\;\\text{vs}\\; R_{\\mathrm{HW}}, \\quad \\eta_{\\mathrm{all}} = \\min(\\eta_{\\mathrm{pre}},\\, \\eta_{\\mathrm{dec}},\\, \\eta_{\\mathrm{bwd}},\\, \\eta_{\\mathrm{KL}})'
      : '\\rho_{\\mathrm{SFU}} = \\frac{2(d_k+d_v)}{e_{\\mathrm{exp}}} \\;\\text{vs}\\; R_{\\mathrm{HW}}, \\quad \\eta_{\\mathrm{SFU}} = \\min\\!\\left(1,\\, \\frac{\\rho_{\\mathrm{SFU}}}{R_{\\mathrm{HW}}}\\right), \\quad \\eta_{\\mathrm{all}} = \\min(\\eta_{\\mathrm{pre}},\\, \\eta_{\\mathrm{dec}},\\, \\eta_{\\mathrm{bwd}})';

    var c4LiveLatex = '';
    if (worstActivePhaseObj.id === 'kl_bwd') {
      c4LiveLatex = '\\rho_{\\mathrm{KL}} = 2(' + texNum(d_k_bwd) + ') = ' + texNum(klFlopsPerExp) + ' ' + (klFlopsPerExp >= safeBwdRhw ? '\\ge' : '<') + ' R_{\\mathrm{HW}}(\\mathrm{' + worstActivePrecLabel + '}) = ' + texNum(worstActiveRhw) + ' \\;\\Longrightarrow\\; \\eta_{\\mathrm{KL}} = ' + texNum(worstActiveEta * 100.0, 1) + '\\%';
    } else if (d_k_pre !== d_k_dec || d_v_pre !== d_v_dec) {
      c4LiveLatex = '\\mathrm{Pre}:\\,' + texNum(preFlopsPerExp, preCombineExpMult > 1.0001 ? 1 : 0) + '\\;(' + texNum(preSfuCap * 100.0, 1) + '\\%),\\; \\mathrm{Dec}:\\,' + texNum(decFlopsPerExpEff, decSplitKvExpMult > 1.0001 ? 1 : 0) + '\\;(' + texNum(decSfuUtilCapEff * 100.0, 1) + '\\%) \\;\\text{vs}\\; R_{\\mathrm{HW}}(\\mathrm{' + precDisplayName(fwdRes.prec) + '}) = ' + texNum(fwdRes.r_hw);
    } else {
      var rhoExprTex = (preCombineExpMult > 1.0001)
        ? ('\\frac{2(' + texNum(d_k_pre) + '+' + texNum(d_v_pre) + ')}{' + texNum(preCombineExpMult, 3) + '} = ' + texNum(preFlopsPerExp, 1))
        : (decSplitKvExpMult > 1.0001
          ? ('\\frac{2(' + texNum(d_k_dec) + '+' + texNum(d_v_dec) + ')}{' + texNum(decSplitKvExpMult, 3) + '} = ' + texNum(decFlopsPerExpEff, 1))
          : ('2(' + texNum(d_k_dec) + '+' + texNum(d_v_dec) + ') = ' + texNum(decFlopsPerExp)));
      var lowPrecSuffixTex = ((legacyBf16Trap || fp8ToFp4Risk) && lowPrecWorstRow)
        ? (' \\;\\big(\\mathrm{' + lowPrecWorstRow.label + '}:\\,' + texNum(rhoFwdGov, preCombineExpMult > 1.0001 ? 1 : 0) + '/' + texNum(lowPrecWorstRow.r_hw) + ' = ' + texNum(lowPrecWorstRow.eta * 100.0, 1) + '\\%\\big)')
        : (' \\;\\Longrightarrow\\; \\eta_{\\mathrm{SFU}} = ' + texNum(worstActiveEta * 100.0, 1) + '\\%');
      c4LiveLatex = rhoExprTex + ' ' + (worstActiveRho >= worstActiveRhw ? '\\ge' : '<') + ' R_{\\mathrm{HW}}(\\mathrm{' + worstActivePrecLabel + '}) = ' + texNum(worstActiveRhw) + lowPrecSuffixTex;
    }

    var tightestPrecLabel = hw.native_fp4 ? fp4LabelHw : (hw.native_fp8 ? 'FP8' : 'BF16');
    var tightestPrecRhw = hw.native_fp4 ? hw.r_hw_fp4 : (hw.native_fp8 ? hw.r_hw_fp8 : hw.r_hw_bf16);
    var tightestPrecStar = Math.round(tightestPrecRhw / 2.0);
    var targetDkDvRec = Math.ceil(0.85 * ((legacyBf16Trap && lowPrecWorstRow) ? lowPrecWorstRow.dk_dv_star : c4StarActive));

    constraints.push({
      id: 'c4_sfu_exp',
      index: 4,
      name: '约束 4: SFU (exp) / Softmax 非对称算力墙',
      short_name: 'SFU 指数墙',
      kicker: 'WALL 04 | SFU EXP2 / SOFTMAX',
      direction: 'higher_better',
      direction_label: '越高越优 (>=85% 达标, 100% 免疫)',
      status: c4Status,
      actual: worstActiveRho,
      limit: worstActiveRhw,
      ratio: worstActiveEta,
      util_pct: c4CoveragePct,
      headroom_pct: c4HeadroomPct,
      actual_str: c4ActualStr,
      limit_str: c4LimitStr,
      margin_str: c4MarginStr,
      formula: 'rho_SFU = 2*(d_k+d_v)/e_exp vs R_HW; eta_all = min(eta_pre, eta_dec, eta_bwd[, eta_KL])',
      formula_latex: c4FormulaLatex,
      formula_live_latex: c4LiveLatex,
      bottleneck_cause: c4Cause,
      hw_context: [
        'SFU ' + hwEnvelope.sfu.eff_texps.toFixed(2) + ' / ' + hw.sfu_texps.toFixed(1) + ' TExp/s',
        'Pre/Dec ' + (preSfuCap * 100.0).toFixed(0) + '%/' + (decSfuUtilCapEff * 100.0).toFixed(0) + '%',
        '实际瓶颈 ' + preBottleneck + '/' + decBottleneck,
        (lowPrecWorstRow ? (lowPrecWorstRow.label + ' ' + (lowPrecWorstRow.eta * 100.0).toFixed(0) + '%') : ('(d_k+d_v)*=' + Math.round(c4StarActive)))
      ],
      hw_mitigation: [
        '拓宽头维至 d_k+d_v >= ' + targetDkDvRec + ' (并配合 Shared-KV 避开反向 SMEM 墙' + (legacyBf16Trap && lowPrecWorstRow ? (', 以抵御 ' + lowPrecWorstRow.label + ' 下界 ' + Math.round(lowPrecWorstRow.dk_dv_star)) : '') + ')',
        idxActive
          ? ('稀疏索引器已剔除检索 Softmax (' + idxSfuModeLabel + '; 若含 exp 仅 ' + (idxCfEtaActive * 100.0).toFixed(1) + '% 上限)')
          : '在稀疏索引器中彻底剔除 Softmax/exp (采用原始 Max-Max 或 ReLU 打分)',
        hw.has_2cta_mma
          ? (hw.short_name + ' (' + hwEnvelope.fa_kernel.fa_gen + ' 2-CTA ' + Math.round(hw.cta2_smem_kib) + 'K SMEM / ' + Math.round(hw.cta2_tmem_kib) + 'K TMEM) 可解锁宽头抵御 ' + tightestPrecLabel + ' 下界 ' + tightestPrecStar + (hwEnvelope.sfu.poly_exp2_applicable ? ' (配合 FA4 多项式 exp2 缓解)' : ''))
          : 'Blackwell/Rubin FA4+ 可启用 FMA 多项式 exp2 模拟与条件重缩放'
      ],
      sfu_breakdown: sfuBreakdown,
      ref_doc: 'attn_bound.md Sec 2.1 / flashattn.md Sec 5.1',
      recommendation: c4Rec
    });

    // C5: On-Chip SMEM / RF, Independent Fwd Partial Buffer (O_buf+LSE), Saved-P OOM & VO-RoPE Wall
    var c5Status = 'pass';
    var c5Reasons = [];
    if (smemStatus === 'SPILL') {
      c5Status = 'fail';
      c5Reasons.push('反向 SMEM/RF 溢出 (' + smemActive.smem_tight_kib.toFixed(0) + '-' + smemActive.smem_cons_kib.toFixed(0) + ' KiB > ' + hw.smem_kib + ' KiB)' + (isLatentMode && cfg.mla_absorbed ? ', 吸收态无法反向须退回非吸收 (' + (cfg.d_k_train || cfg.d_k) + '/' + (cfg.d_v_train || cfg.d_v) + ')' : ', 需缩小 (Br,Bc) 至 (64,32) 或启用 Shared-KV'));
    } else if (smemStatus === 'WARN') {
      c5Status = 'warn';
      c5Reasons.push('SMEM 余量偏紧 (' + smemHeadroomKib.toFixed(1) + ' KiB)');
    }
    if (partialBufActiveGib > hw.vram_gb * 0.5) {
      c5Status = 'fail';
      c5Reasons.push('前向 KV-Outer 临时缓冲 (O_buf+LSE) 高达 ' + partialBufActiveGib.toFixed(1) + ' GiB 击穿显存, 建议提升 G > ' + gStarFwd.toFixed(1) + ' 切回 Q-Outer 或设 chunk_Nc=32768');
    } else if (partialBufActiveGib > 4.0 && c5Status === 'pass') {
      c5Status = 'warn';
      c5Reasons.push('前向 KV-Outer 仍需 ' + partialBufActiveGib.toFixed(1) + ' GiB (O_buf ' + oBufActiveGib.toFixed(1) + ' + LSE ' + lseBufActiveGib.toFixed(2) + ' GiB) 中间缓冲');
    }
    if (!cfg.recompute_p && pSavedLayerPeakGib > hw.vram_gb * 0.5) {
      c5Status = 'fail';
      c5Reasons.push('关闭 P 重算须在 HBM 保存完整概率矩阵 (最重单层 ' + pSavedLayerPeakGib.toFixed(1) + ' GiB > ' + (hw.vram_gb * 0.5).toFixed(0) + ' GiB 显存上限, 全模型合计 ' + pSavedModelTotalGib.toFixed(1) + ' GiB), 必须开启 recompute_p');
    } else if (!cfg.recompute_p && pSavedLayerPeakGib > 4.0 && c5Status === 'pass') {
      c5Status = 'warn';
      c5Reasons.push('关闭 P 重算最重单层需额外保存 ' + pSavedLayerPeakGib.toFixed(1) + ' GiB 概率矩阵 (全模型合计 ' + pSavedModelTotalGib.toFixed(1) + ' GiB)');
    }
    if (sharedKvSliceViolation) {
      c5Status = 'fail';
      c5Reasons.push('Shared-KV 切片物理要求 d_v <= d_k (' + cfg.d_k + '), 当前 d_v=' + cfg.d_v + ' 超过存储维度');
    }
    if (voRopeEffective) {
      c5Status = (fwdRes.prec !== 'BF16') ? 'fail' : (c5Status === 'fail' ? 'fail' : 'warn');
      c5Reasons.push('VO-RoPE 在离群通道下引发低精度逆旋转误差爆炸 (最坏界 FP8 >' + voRopeAnalysis.fp8_err_at_1e3_pct.toFixed(0) + '%), 建议改用无旋转值向量');
    } else if (!sharedKvSliceViolation && rotaryFreeViolation) {
      if (c5Status === 'pass') c5Status = 'warn';
      c5Reasons.push('Shared-KV 无旋转要求 d_v <= d_k - d_R (' + (cfg.d_k - cfg.d_R) + '), 当前 d_v=' + cfg.d_v + ' 侵入 RoPE 段存在 VO-RoPE 风险');
    }
    if (needsFakeAccumulator && !cfg.fake_accumulator && c5Status === 'pass') {
      c5Status = 'warn';
      c5Reasons.push('SMEM 余量 (' + smemHeadroomKib.toFixed(0) + ' KiB) 小于 TMA 归约需求 (' + smemActive.tma_reduce_kib.toFixed(0) + ' KiB), 建议启用 4-FP32 Fake Accumulator 或等效片上归约方案');
    }
    var c5Rec = (c5Reasons.length > 0)
      ? c5Reasons.join('; ') + '.'
      : '反向 SMEM/RF 零溢出 (前向 ' + effectiveFwdTraversal + ' / 反向 ' + effectiveTraversal + ', O_buf+LSE=' + partialBufActiveGib.toFixed(1) + ' GiB)' + (needsFakeAccumulator ? ', 已配 Fake Accumulator 绕过 TMA 限制.' : '.');

    var c5Cause;
    if (smemStatus === 'SPILL') {
      if (hw.has_2cta_mma && hwEnvelope.onchip.bwd_2cta_fits) {
        c5Cause = '1-CTA 反向 SMEM 溢出 (' + smemActive.smem_tight_kib.toFixed(0) + ' > ' + hw.smem_kib + ' KiB), 但 ' + hw.short_name + ' 可借 ' + hwEnvelope.fa_kernel.fa_gen + ' 2-CTA 池化 (' + hwEnvelope.onchip.bwd_2cta_per_sm_smem_kib.toFixed(0) + 'K SMEM / ' + hwEnvelope.onchip.bwd_2cta_per_sm_tmem_kib.toFixed(0) + 'K TMEM per SM) 解锁!';
      } else if (hw.smem_kib <= 100) {
        c5Cause = hw.short_name + ' 仅配 ' + hw.smem_kib + ' KiB 片上 ' + (hw.fa_gen.indexOf('CK-') === 0 ? 'LDS' : 'SMEM') + ' 且无 TMEM, (' + cfg.Br + ',' + cfg.Bc + ') 溢出; 缩至 (64,32) 需 ' + smemLowTile.smem_tight_kib.toFixed(0) + ' KiB (' + (lowTileFits100Kib ? '可落入 100K 生存楔' : '仍溢出') + ').';
      } else {
        c5Cause = '反向 (' + cfg.Br + ',' + cfg.Bc + ') 占用 ' + smemActive.smem_tight_kib.toFixed(0) + '-' + smemActive.smem_cons_kib.toFixed(0) + ' KiB SMEM / ' + smemActive.rf_cons_kib.toFixed(0) + ' KiB Acc, 超出 ' + hw.sram_label + ' 硬顶.';
      }
    } else {
      c5Cause = '反向在 ' + hw.sram_label + ' 上零溢出 (余量 ' + smemHeadroomKib.toFixed(0) + ' KiB), 遍历策略 前向 ' + effectiveFwdTraversal + ' / 反向 ' + effectiveTraversal + ' (G/B_k=' + gOverBkActual.toFixed(2) + ' vs ' + gOverBkStar.toFixed(2) + '), O_buf+LSE=' + partialBufActiveGib.toFixed(1) + ' GiB.';
    }
    var c5Ctx = [
      hw.sram_label,
      hw.has_2cta_mma ? ('2-CTA ' + hw.cta2_smem_kib + 'K/' + hw.cta2_tmem_kib + 'K') : ('RF ' + hw.rf_kib + 'K'),
      effectiveTraversal + ' (G/B_k=' + gOverBkActual.toFixed(2) + ')',
      hwEnvelope.polytope_2d.empty_set_sep_kv ? 'Sep-KV 空集定理' : 'Sep-KV 非空'
    ];
    constraints.push({
      id: 'c5_smem_bwd',
      index: 5,
      name: '约束 5: 片上 SRAM/RF 与反向遍历/原子墙',
      short_name: 'SMEM / 反向墙',
      kicker: 'WALL 05 | ON-CHIP SRAM & BWD',
      direction: 'lower_safer',
      status: c5Status,
      actual: smemActive.smem_cons_kib,
      limit: hw.smem_kib,
      ratio: smemActive.smem_cons_kib / safeSmem,
      util_pct: clamp((smemActive.smem_cons_kib / safeSmem) * 100.0, 0, 999),
      headroom_pct: clamp((smemHeadroomKib / safeSmem) * 100.0, -999, 100),
      actual_str: smemActive.smem_tight_kib.toFixed(0) + '-' + smemActive.smem_cons_kib.toFixed(0) + ' KiB (' + effectiveTraversal + ')',
      limit_str: hw.smem_kib + ' KiB SMEM / ' + accLimitKib + ' KiB ' + (hw.tmem_kib > hw.rf_kib ? 'TMEM' : 'RF'),
      margin_str: smemHeadroomKib >= 0
        ? ('余量 +' + smemHeadroomKib.toFixed(0) + ' KiB, O_buf ' + oBufActiveGib.toFixed(1) + ' GiB')
        : ('溢出 ' + smemHeadroomKib.toFixed(0) + ' KiB'),
      formula: 'M_SMEM_bwd = b*[Br*(d_k+d_v) + m*Bc*d_store + c_p*Br*Bc] <= S_SMEM; G/B_k > (G/B_k)*',
      formula_latex: 'M_{\\mathrm{SMEM}}^{\\mathrm{bwd}} = b\\big[B_r(d_k+d_v) + m B_c d_{\\mathrm{store}} + c_p B_r B_c\\big] \\le S_{\\mathrm{SMEM}}, \\quad \\frac{G}{B_k} > \\left(\\frac{G}{B_k}\\right)^*',
      formula_live_latex: 'M_{\\mathrm{SMEM}}^{\\mathrm{bwd}} = ' + texNum(smemActive.smem_tight_kib, 0) + '\\text{--}' + texNum(smemActive.smem_cons_kib, 0) + '\\,\\mathrm{KiB} ' + (smemActive.smem_cons_kib <= hw.smem_kib ? '\\le' : '>') + ' ' + texNum(hw.smem_kib, 0) + '\\,\\mathrm{KiB}, \\; ' + (hw.tmem_kib > hw.rf_kib ? 'S_{\\mathrm{TMEM}}' : 'S_{\\mathrm{RF}}') + ': ' + texNum(smemActive.rf_cons_kib, 0) + ' ' + (smemActive.rf_cons_kib <= accLimitKib ? '\\le' : '>') + ' ' + texNum(accLimitKib, 0) + '\\,\\mathrm{KiB}, \\; \\frac{G}{B_k} = ' + texNum(gOverBkActual, 2) + ' ' + (gOverBkActual > gOverBkStar ? '>' : '\\le') + ' ' + texNum(gOverBkStar, 2),
      bottleneck_cause: c5Cause,
      hw_context: c5Ctx,
      hw_mitigation: [
        '启用 Shared-KV 旋转 SMEM 上界斜率 (-1 -> -2), 打破 Sep-KV 空集并减 -42.9% 反向原子写',
        '令 G/B_k > ' + gOverBkStar.toFixed(2) + ' 切回 Q-Outer 清零 O_buf, 并配 4-FP32 Fake Accumulator 降 7x Sink 争用',
        hw.has_2cta_mma ? (hw.short_name + ' 开启 ' + hwEnvelope.fa_kernel.fa_gen + ' 2-CTA (cta_group::2) 池化 ' + Math.round(hw.cta2_smem_kib) + 'K SMEM + ' + Math.round(hw.cta2_tmem_kib) + 'K TMEM') : '100K/64K 卡缩 Tile 至 (64,32) DB c_p=1 或 SB 守住片上红线'
      ],
      ref_doc: 'attn_bound.md Sec 2.2-2.3 / flashattn.md Sec 4.4 & 5.3',
      recommendation: c5Rec
    });

    // C6: O(N^2) Scaling, SWA / HCA Compression & Indexer Domination / 32-bit TopK 2^16 Wall
    var c6Status = 'pass';
    var c6Rec = '稀疏主分支与高效索引器成功压制长上下文二次算力膨胀.';
    var isHcaHeavy = (!cfg.sparse_enabled && !cfg.swa_enabled && cfg.kv_seq_compress >= 16);
    var isPureSwa = (cfg.swa_enabled && !cfg.sparse_enabled && L_full === 0);
    var isHybridSwa = (cfg.swa_enabled && !cfg.sparse_enabled && L_full > 0);
    var topkPackViolation = Boolean(cfg.sparse_enabled && cfg.packed_32bit_topk && !packed32BitOk);
    var topkOverflowBlks = (packed32BitFullOk === false) ? (fullScanBlocksTotal || 0) : (hsiBlocksTotal || 0);
    var topkOverflowBits = (packed32BitFullOk === false) ? (fullScanBitsNeeded || 1) : (hsiBitsNeeded || 1);
    var topkOverflowScope = (packed32BitFullOk === false && packed32BitHsiOk !== false) ? 'Full 扫描候选块数' : '候选块数';
    var c6BatchTag = (cfg.B > 1) ? (', B=' + cfg.B + ' 整批 ' + (preFlopsTotal / 1e15).toFixed(1) + ' PFLOPs') : '';
    var preSpeedupStr1 = (preSpeedupVsDense !== null && isFinite(preSpeedupVsDense)) ? (preSpeedupVsDense.toFixed(1) + 'x') : 'N/A';
    var preSpeedupStr2 = (preSpeedupVsDense !== null && isFinite(preSpeedupVsDense)) ? (preSpeedupVsDense.toFixed(2) + 'x') : 'N/A';

    // Dynamic topology role summary from active decode_groups (never hardcoded 3E+1D!)
    var topoRoleSummaryStr = '';
    if (topoInfo) {
      var roleParts = [];
      if (topoInfo.enc_full_calls > 0) roleParts.push(topoInfo.enc_full_calls + ' Enc Full');
      if (topoInfo.dec_full_calls > 0) roleParts.push(topoInfo.dec_full_calls + ' Dec Full');
      if (topoInfo.other_full_calls > 0) roleParts.push(topoInfo.other_full_calls + ' Full');
      if (topoInfo.reidx_calls > 0) roleParts.push(topoInfo.reidx_calls + ' Reindex');
      var domParts = [];
      if (hasFullScanCalls && fullScanBlocksTotal !== null) {
        domParts.push('Full ' + fullScanBlocksTotal + ' 块 ' + fullScanBitsNeeded + '-bit');
      }
      if (hasHsiDomain && hsiBlocksTotal !== null) {
        domParts.push('HSI ' + hsiBlocksTotal + ' 块');
      } else if (!hasHsiDomain) {
        domParts.push('HSI N/A');
      }
      if (roleParts.length > 0 || domParts.length > 0) {
        topoRoleSummaryStr = ' (' + (roleParts.length > 0 ? (roleParts.join(' + ') + ', ') : '') + domParts.join(' / ') + ')';
      }
    }

    if (emptyVisibleSet) {
      c6Status = 'warn';
      c6Rec = '当前上下文长度小于压缩步长且无局部窗口, 有效可见注意力集合为空 (0 条有效边, FLOPs 加速比无定义 N/A).';
    } else if (isPureSwa) {
      c6Status = 'pass';
      c6Rec = '纯滑窗 SWA (W=' + cfg.swa_window + ') 彻底消除 O(N^2) 与索引器开销 (单请求 ' + (preFlopsTotalReq / 1e15).toFixed(2) + ' PFLOPs' + c6BatchTag + ', 加速 ' + preSpeedupStr1 + '), 注意单层感受野截断于 W.';
    } else if (isHybridSwa) {
      if (preFlopsTotalReq >= 100e15) {
        c6Status = 'fail';
        c6Rec = '混合滑窗 SWA (' + L_swa + ' SWA + ' + L_full + ' Full) 的 ' + L_full + ' 层全量注意力在 N=' + formatContextLabel(cfg.N) + ' 单请求仍产生 ' + (preFlopsTotalReq / 1e15).toFixed(1) + ' PFLOPs' + c6BatchTag + ' (渐近上限 ' + preAsymptoticCap.toFixed(1) + 'x), 建议对 Full 层叠加原生稀疏.';
      } else if (cfg.N >= 131072) {
        c6Status = 'warn';
        c6Rec = '混合滑窗 SWA 将算力压降 ' + preSpeedupStr2 + ' (单请求 ' + (preFlopsTotalReq / 1e15).toFixed(2) + ' PFLOPs' + c6BatchTag + '), 但保留 ' + L_full + ' 层 O(N^2) 尾 (上限 ' + preAsymptoticCap.toFixed(1) + 'x).';
      } else {
        c6Rec = '混合滑窗 SWA (' + L_swa + ' SWA + ' + L_full + ' Full) 当前上下文无二次算力压力.';
      }
    } else if (isHcaHeavy) {
      if (preFlopsTotalReq >= 150e15) {
        c6Status = 'fail';
        c6Rec = '重度序列压缩 HCA (m=' + cfg.kv_seq_compress + 'x) 在 N=' + formatContextLabel(cfg.N) + ' 单请求二次残余仍达 ' + (preFlopsTotalReq / 1e15).toFixed(1) + ' PFLOPs' + c6BatchTag + ', 建议与稀疏层混合.';
      } else if (preFlopsTotalReq >= 20e15) {
        c6Status = 'warn';
        c6Rec = 'HCA (m=' + cfg.kv_seq_compress + 'x, 零索引器) 实现 ' + preSpeedupStr1 + ' 加速 (单请求 ' + (preFlopsTotalReq / 1e15).toFixed(1) + ' PFLOPs' + c6BatchTag + '), 但粗粒度有损压缩须与 CSA 交替部署.';
      } else {
        c6Rec = 'HCA (m=' + cfg.kv_seq_compress + 'x, 零索引器) 将单请求 Prefill 压至 ' + (preFlopsTotalReq / 1e15).toFixed(2) + ' PFLOPs' + c6BatchTag + ' (' + preSpeedupStr1 + ' 加速).';
      }
    } else if (!cfg.sparse_enabled) {
      if (cfg.N >= 131072) {
        c6Status = 'fail';
        c6Rec = '稠密注意力 O(N^2) 撞击算力墙 (单请求 ' + (preFlopsTotalReq / 1e15).toFixed(1) + ' PFLOPs' + c6BatchTag + ', Prefill ' + (preTTotalEffMs / 1000).toFixed(1) + ' s)! 建议开启原生块稀疏.';
      } else if (cfg.N >= 32768) {
        c6Status = 'warn';
        c6Rec = '稠密注意力在 32K+ 区间开始凸显二次算力压力, 建议引入稀疏块选择.';
      }
    } else {
      var c6Reasons = [];
      if (topkPackViolation) {
        c6Status = 'fail';
        c6Reasons.push(topkOverflowScope + ' ' + topkOverflowBlks + ' 超过 2^16 (65,536), 32-bit 打包 TopK 发生 ' + topkOverflowBits + '-bit 溢出! 建议改用分段两级 32-bit TopK 或全宽 ID');
      }
      if (topkExceedsHsiPool) {
        if (c6Status === 'pass') c6Status = 'warn';
        c6Reasons.push('TopK 选区 (' + (topoInfo ? topoTopk : (cfg.k * cfg.B_k)) + ') 超出 HSI 候选池 (' + cfg.hsi_pool + '), 实际 Reindex/复用选区已按池上限截断至 ' + hsiTopkEffective);
      }
      if (preIdxSharePct >= 85.0) {
        c6Status = 'fail';
        c6Reasons.push('索引器反客为主, 吞噬 ' + preIdxSharePct.toFixed(1) + '% Prefill FLOPs (上限锁死 ' + (isFinite(preAsymptoticCap) ? (preAsymptoticCap.toFixed(1) + 'x') : '无界') + ')! 建议启用 4x Softmax Pool 键压缩或 HSI 16K 有界池');
      } else if (preIdxSharePct >= 65.0) {
        if (c6Status === 'pass') c6Status = 'warn';
        c6Reasons.push('Prefill 索引器 FLOP 占比偏高 (' + preIdxSharePct.toFixed(1) + '% >= 65%, 独立于 Decode 前瞻隐藏), 建议进一步压缩索引键或减少全量索引层');
      }
      if (lookaheadState === 'spill') {
        if (c6Status === 'pass') c6Status = 'warn';
        c6Reasons.push('Decode 前瞻窗口溢出' + (isMultiGpu ? (' (TP' + cfg.tp_size + 'xCP' + cfg.cp_size + ' 并行)') : '') + ' (' + lookaheadTotalPerLayerUs.toFixed(1) + ' us/L > ' + lookaheadWindowUs.toFixed(0) + ' us), 将暴露至关键路径');
      }
      if (c6Reasons.length > 0) {
        c6Rec = c6Reasons.join('; ') + '.';
      }
    }
    var c6UtilPct = emptyVisibleSet
      ? 0.0
      : (cfg.sparse_enabled
        ? (!topkPackViolation ? clamp(preIdxSharePct, 0, 100) : clamp((topkOverflowBlks / 65536.0) * 100.0, 100, 999))
        : (isPureSwa ? clamp((cfg.swa_window / Math.max(1, cfg.N)) * 100.0, 0, 100) : (isHybridSwa ? clamp((L_full / cfg.L) * 100.0, 0, 100) : (isHcaHeavy ? clamp((100.0 / cfg.kv_seq_compress) * (preFlopsTotalReq / 20e15), 0, 100) : 100.0))));
    var c6HeadroomPct = emptyVisibleSet
      ? 0.0
      : (cfg.sparse_enabled
        ? (!topkPackViolation ? clamp(85.0 - preIdxSharePct, -100, 85) : clamp(((65536.0 - topkOverflowBlks) / 65536.0) * 100.0, -999, 0))
        : (isPureSwa ? 100.0 : (isHybridSwa ? clamp((1.0 - preFlopsTotalReq / 100e15) * 100.0, -999, 100) : (isHcaHeavy ? clamp((1.0 - preFlopsTotalReq / 150e15) * 100.0, -999, 100) : -100.0))));
    var c6Cause = emptyVisibleSet
      ? ('当前 N=' + formatContextLabel(cfg.N) + ' 在压缩步长 ' + cfg.kv_seq_compress + 'x 且无局部窗下可见注意力集合为空 (0.00 PFLOPs, 加速比 N/A).')
      : (isPureSwa
        ? ('纯 SWA (W=' + cfg.swa_window + ') 复杂度为 O(NW), 在 N=' + formatContextLabel(cfg.N) + ' 仅耗 ' + (preFlopsTotalReq / 1e15).toFixed(2) + ' PFLOPs (加速 ' + preSpeedupStr1 + ', 零索引开销).')
        : (isHybridSwa
          ? ('混合 SWA (' + L_swa + ' SWA W=' + cfg.swa_window + ' + ' + L_full + ' Full) 加速 ' + preSpeedupStr2 + ' (' + (preFlopsTotalReq / 1e15).toFixed(1) + ' PFLOPs), 渐近上限受 Full 层锁定在 ' + preAsymptoticCap.toFixed(1) + 'x.')
          : (isHcaHeavy
            ? ('HCA 以 m=' + cfg.kv_seq_compress + 'x 非重叠压缩实现零索引器稠密注意 (' + (preFlopsTotalReq / 1e15).toFixed(2) + ' PFLOPs, 加速 ' + preSpeedupStr1 + ', 上限 ' + preAsymptoticCap.toFixed(0) + 'x).')
            : (!cfg.sparse_enabled
              ? ('稠密 O(N^2) 在 N=' + formatContextLabel(cfg.N) + ' 产生 ' + (preFlopsTotalReq / 1e15).toFixed(2) + ' PFLOPs (Prefill ' + (preTTotalEffMs / 1000).toFixed(1) + ' s), 缺乏稀疏剪枝.')
              : (topkPackViolation
                ? (topkOverflowScope + ' ' + topkOverflowBlks + ' 超出 2^16=65536, 触发 ' + topkOverflowBits + '-bit 打包 TopK 溢出.')
                : ('稀疏加速 ' + preSpeedupStr1 + ' (渐近上限 ' + (isFinite(preAsymptoticCap) ? preAsymptoticCap.toFixed(0) + 'x' : '无界') + '), 索引占 Prefill ' + preIdxSharePct.toFixed(1) + '% / Decode 带宽 ' + idxBwShareDecodePct.toFixed(1) + '%' + (topoInfo ? topoRoleSummaryStr : (!cfg.packed_32bit_topk && !packed32BitOk ? (' (全宽 ' + idxBitsNeeded + '-bit TopK ID)') : '')) + '.'))))));
    var swaRelLatex = (cfg.swa_window * 4 < cfg.N) ? '\\ll' : (cfg.swa_window < cfg.N ? '<' : (cfg.swa_window === cfg.N ? '=' : '>'));
    var c6SparseFormulaLatex = topoInfo
      ? ('S_{\\max} = \\frac{L}{L_{\\mathrm{idx,eq}}}\\frac{H_q (d_k+d_v)}{H_I d_I}, \\quad N_{\\mathrm{blk}}^{\\mathrm{HSI}} = \\left\\lceil \\frac{\\min(N/C_{\\mathrm{kv}}, P_{\\mathrm{HSI}})}{B_k} \\right\\rceil, \\; N_{\\mathrm{blk}}^{\\mathrm{full}} = \\left\\lceil \\frac{N_{\\mathrm{full}}}{B_k} \\right\\rceil' + (cfg.packed_32bit_topk ? ' \\le 2^{16}' : ''))
      : ((cfg.hsi_pool > 0)
        ? 'S_{\\max} = \\frac{L}{L_{\\mathrm{idx,eq}}}\\frac{C_{\\mathrm{idx}} H_q (d_k+d_v)}{H_I d_I}, \\quad N_{\\mathrm{blk}}^{\\mathrm{HSI}} = \\left\\lceil \\frac{\\min(N/C_{\\mathrm{kv}}, P_{\\mathrm{HSI}})}{B_k} \\right\\rceil'
        : ('S_{\\max} = \\frac{L}{L_{\\mathrm{idx}}}\\frac{C_{\\mathrm{idx}} H_q (d_k+d_v)}{H_I d_I}, \\quad N_{\\mathrm{blk}} = \\left\\lceil \\frac{N}{C_{\\mathrm{kv}} B_k} \\right\\rceil' + (cfg.packed_32bit_topk ? ' \\le 2^{16}' : '')));
    var c6TopoLiveDomLatex = [];
    if (topoInfo) {
      if (hasHsiDomain && hsiBlocksTotal !== null) {
        c6TopoLiveDomLatex.push('N_{\\mathrm{blk}}^{\\mathrm{HSI}} = ' + texNum(hsiBlocksTotal));
      } else {
        c6TopoLiveDomLatex.push('N_{\\mathrm{blk}}^{\\mathrm{HSI}} = \\mathrm{N/A}');
      }
      if (hasFullScanCalls && fullScanBlocksTotal !== null) {
        c6TopoLiveDomLatex.push('N_{\\mathrm{blk}}^{\\mathrm{full}} = ' + texNum(fullScanBlocksTotal) + (cfg.packed_32bit_topk ? (' ' + (packed32BitFullOk !== false ? '\\le' : '>') + ' 2^{16}') : ('\\;(' + texNum(fullScanBitsNeeded) + '\\text{-bit})')));
      } else {
        c6TopoLiveDomLatex.push('N_{\\mathrm{blk}}^{\\mathrm{full}} = \\mathrm{N/A}');
      }
    }
    var c6SparseLiveLatex = 'S_{\\mathrm{pre}} = ' + (preSpeedupVsDense !== null ? (texNum(preSpeedupVsDense, 1) + '\\times') : '\\mathrm{N/A}') + '\\;(\\mathrm{cap}\\;' + (isFinite(preAsymptoticCap) ? (texNum(preAsymptoticCap, 0) + '\\times') : '\\infty') + '), \\quad ' +
      (topoInfo
        ? c6TopoLiveDomLatex.join(',\\; ')
        : (cfg.packed_32bit_topk
          ? ('N_{\\mathrm{blk}} = ' + texNum(blocksTotal) + ' ' + (packed32BitOk ? '\\le' : '>') + ' 2^{16}')
          : ('N_{\\mathrm{blk}} = ' + texNum(blocksTotal) + '\\;(' + texNum(idxBitsNeeded) + '\\text{-bit ID})')));
    var c6TopoLimitStr = (hasFullScanCalls ? ('Full ' + fullScanBlocksTotal) : 'Full N/A') + ' / ' + (hasHsiDomain ? ('HSI ' + hsiBlocksTotal) : 'HSI N/A');
    var c6TopoCtxStr = (hasHsiDomain ? ('HSI ' + hsiBlocksTotal) : 'HSI N/A') + ' / ' + (hasFullScanCalls ? ('Full ' + fullScanBlocksTotal) : 'Full N/A');
    var c6TopoFullBitsDisp = (fullScanBitsNeeded !== null) ? fullScanBitsNeeded : idxBitsNeeded;
    constraints.push({
      id: 'c6_scaling_idx',
      index: 6,
      name: '约束 6: O(N^2) 算力墙与索引器反噬/TopK 墙',
      short_name: 'O(N^2) / 索引墙',
      kicker: 'WALL 06 | O(N^2) & INDEXER',
      direction: 'lower_safer',
      status: c6Status,
      actual: cfg.sparse_enabled ? preIdxSharePct : c6UtilPct,
      limit: 65.0,
      ratio: cfg.sparse_enabled ? (preIdxSharePct / 100.0) : (c6UtilPct / 100.0),
      util_pct: c6UtilPct,
      headroom_pct: c6HeadroomPct,
      actual_str: emptyVisibleSet
        ? 'N/A (空可见集, 0.00 PFLOPs)'
        : (cfg.sparse_enabled
          ? ('加速 ' + preSpeedupStr1 + ' / 索引占 ' + preIdxSharePct.toFixed(1) + '%')
          : ((isPureSwa || isHybridSwa || isHcaHeavy)
            ? ('加速 ' + preSpeedupStr1 + ' (' + (preFlopsTotalReq / 1e15).toFixed(2) + ' PFLOPs, 零索引)')
            : ('稠密 1.0x (' + (preFlopsTotalReq / 1e15).toFixed(1) + ' PFLOPs)'))),
      limit_str: cfg.sparse_enabled
        ? (cfg.packed_32bit_topk ? ((topoInfo ? c6TopoLimitStr : ('块数 ' + blocksTotal)) + ' <= 65536 (2^16)') : ('全宽 ' + (topoInfo ? c6TopoFullBitsDisp : idxBitsNeeded) + '-bit ID / 索引 < 85%'))
        : (isPureSwa ? ('O(NW) W=' + cfg.swa_window) : (isHybridSwa ? ('上限 ' + preAsymptoticCap.toFixed(1) + 'x') : (isHcaHeavy ? ('m=' + cfg.kv_seq_compress + 'x 压缩') : 'N >= 128K 需稀疏化'))),
      margin_str: emptyVisibleSet
        ? '无有效注意力边 (N/A)'
        : (cfg.sparse_enabled
          ? (!topkPackViolation ? ((cfg.packed_32bit_topk ? '32-bit TopK 正常' : ((topoInfo ? c6TopoFullBitsDisp : idxBitsNeeded) + '-bit 全宽 ID')) + ', 渐近 ' + (isFinite(preAsymptoticCap) ? preAsymptoticCap.toFixed(0) + 'x' : '无界')) : (topkOverflowBits + '-bit 打包 TopK 溢出!'))
          : ('Prefill ' + (preTTotalEffMs / 1000).toFixed(1) + ' s')),
      formula: 'S_max = C_idx*H_q*(d_k+d_v)/(H_I*d_I);  N_blk = ceil(min(N/C_kv, P_HSI)/B_k)',
      formula_latex: isPureSwa
        ? ('\\mathrm{FLOPs}_{\\mathrm{SWA}} = O(NW), \\quad W ' + swaRelLatex + ' N')
        : (isHybridSwa
          ? '\\mathrm{FLOPs}_{\\mathrm{hyb}} = L_{\\mathrm{SWA}} O(NW) + L_{\\mathrm{full}} O(N^2), \\quad S_{\\max} = \\frac{L}{L_{\\mathrm{full}}}'
          : (isHcaHeavy
            ? '\\mathrm{FLOPs}_{\\mathrm{HCA}} = O\\!\\left(\\frac{N^2}{C_{\\mathrm{kv}}}\\right), \\quad S_{\\max} = C_{\\mathrm{kv}}'
            : (!cfg.sparse_enabled
              ? (cfg.causal
                ? '\\mathrm{FLOPs}_{\\mathrm{dense}} = 2 L H_q \\frac{N(N+1)}{2}(d_k + d_v) = O(N^2)'
                : '\\mathrm{FLOPs}_{\\mathrm{dense}} = 2 L H_q N^2 (d_k + d_v) = O(N^2)')
              : c6SparseFormulaLatex))),
      formula_live_latex: emptyVisibleSet
        ? 'S_{\\mathrm{pre}} = \\mathrm{N/A}, \\quad \\mathrm{FLOPs}_{\\mathrm{pre}} = 0.00\\,\\mathrm{PFLOPs}'
        : (isPureSwa
          ? ('W = ' + texNum(cfg.swa_window) + ' ' + swaRelLatex + ' N = ' + texNum(cfg.N) + ', \\quad \\mathrm{FLOPs}_{\\mathrm{pre}} = ' + texNum(preFlopsTotalReq / 1e15, 2) + '\\,\\mathrm{PFLOPs}\\;(' + texNum(preSpeedupVsDense, 1) + '\\times)')
          : ((isHybridSwa || isHcaHeavy)
            ? ('S_{\\mathrm{pre}} = ' + texNum(preSpeedupVsDense, 1) + '\\times\\;(\\mathrm{cap}\\;' + (isFinite(preAsymptoticCap) ? (texNum(preAsymptoticCap, 1) + '\\times') : '\\infty') + '), \\quad \\mathrm{FLOPs}_{\\mathrm{pre}} = ' + texNum(preFlopsTotalReq / 1e15, 2) + '\\,\\mathrm{PFLOPs}')
            : (!cfg.sparse_enabled
              ? ('\\mathrm{FLOPs}_{\\mathrm{pre}} = ' + texNum(preFlopsTotalReq / 1e15, 2) + '\\,\\mathrm{PFLOPs}, \\quad T_{\\mathrm{pre}} = ' + texNum(preTTotalEffMs / 1000.0, 2) + '\\,\\mathrm{s}')
              : c6SparseLiveLatex))),
      bottleneck_cause: c6Cause,
      hw_context: [
        cfg.sparse_enabled
          ? ('T=' + Math.round(T_active) + ' (' + (sparsityRatio * 100).toFixed(2) + '%)')
          : (cfg.swa_enabled ? ('SWA W=' + cfg.swa_window + ' (' + L_swa + '/' + cfg.L + 'L)') : (isHcaHeavy ? ('HCA m=' + cfg.kv_seq_compress + 'x (T=' + Math.round(T_active) + ')') : 'Dense 100%')),
        idxActive ? (topoInfo ? ('层表接管 / ' + cfg.idx_prec) : ('C_idx=' + cfg.C_idx + 'x / ' + cfg.idx_prec)) : '无索引器 (0%)',
        cfg.sparse_enabled ? (topoInfo ? c6TopoCtxStr : ('TopK ' + blocksTotal + ' (' + idxBitsNeeded + '-bit)')) : '免 TopK',
        lookaheadState === 'no_lookahead_layers'
          ? ('前瞻 ' + cfg.lookahead_layers + 'L (无后续层)')
          : (cfg.lookahead_layers > 0 ? ('前瞻 ' + cfg.lookahead_layers + 'L (' + lookaheadWindowUs.toFixed(0) + ' us)') : '同步无前瞻')
      ],
      hw_mitigation: [
        '启用 4x Softmax Pool 压缩索引键 (C_idx=4) 与 FP4s 存储, 打破索引器反客为主瓶颈',
        '开启 m=2 Pre-MoE 前瞻调度或 CSA2 有界 HSI 16K 池, 将索引扫描移出关键路径',
        '在 2M+ 上下文采用分段两级 32-bit TopK 或全宽 ID 规避 16-bit 打包溢出'
      ],
      ref_doc: 'v1v2.md Sec 5 & 6.4 / attn_bound.md Sec 6.1-6.3',
      recommendation: c6Rec
    });

    // C7: 4 KiB SSD Page Alignment, PCIe Offload (ONLY when ssdOffloadActive!) & Scale-Up / TP-CP Interconnect Wall
    var c7Status = 'pass';
    var c7Issues = [];
    if (ssdOffloadActive) {
      if (pcieStepBytes <= 0) {
        if (ssdRaf > 1.01) {
          if (c7Status === 'pass') c7Status = 'warn';
          c7Issues.push('当前全部命中 HBM 热池 (活跃 PCIe=0.00 MB/step), 但冷未命中或长上下文溢出时单块 ' + blockBytes + ' B 将触发 4 KiB 跨页读放大 (RAF=' + ssdRaf.toFixed(2) + 'x, 浪费 ' + ssdWastePct.toFixed(1) + '% 带宽), 建议令 B_k*b_rec 对齐 4096 B 整倍数');
        }
      } else if (ssdRaf > 1.25) {
        c7Status = 'fail';
        c7Issues.push('SSD 4 KiB 跨页撕裂严重 (RAF=' + ssdRaf.toFixed(2) + 'x, 浪费 ' + ssdWastePct.toFixed(1) + '% 带宽), 须令单块 B_k*b_rec 对齐 4096 B 整倍数');
      } else if (ssdRaf > 1.01) {
        c7Status = 'warn';
        c7Issues.push('单块 ' + blockBytes + ' B 非 4 KiB 整倍数 (RAF=' + ssdRaf.toFixed(2) + 'x, 浪费 ' + ssdWastePct.toFixed(1) + '%)');
      }
      if (lruHitRateClamped) {
        c7Issues.push('热池物理命中率受工作集截断至 ' + (effectiveLruHitRate * 100).toFixed(2) + '% (设定 ' + (cfg.lru_hit_rate * 100).toFixed(1) + '%)');
      }
      if ((lookaheadState === 'spill' || lookaheadState === 'sync_disabled') && (activePcieStepMs > 1.0 || (pcieStepBytes > 0 && activeLA.look_spill_ms > 1.0))) {
        c7Status = 'fail';
        c7Issues.push('PCIe/NVMe 卸载未隐藏' + (isMultiGpu ? (' (TP' + cfg.tp_size + 'xCP' + cfg.cp_size + ' 并行)') : '') + ' (单层待掩盖 ' + lookaheadTotalPerLayerUs.toFixed(1) + ' us > 窗口 ' + lookaheadWindowUs.toFixed(0) + ' us, ' + (isMultiGpu ? '单卡' : '') + '整步 ' + activePcieStepMs.toFixed(2) + ' ms / ' + activePcieStepMb.toFixed(2) + ' MB)');
      } else if ((lookaheadState === 'spill' || lookaheadState === 'sync_disabled') && pcieStepBytes > 0) {
        if (c7Status === 'pass') c7Status = 'warn';
        c7Issues.push('单层索引+取数' + (isMultiGpu ? (' (TP' + cfg.tp_size + 'xCP' + cfg.cp_size + ')') : '') + ' ' + lookaheadTotalPerLayerUs.toFixed(1) + ' us (取数 ' + activeFetchLayerUs.toFixed(1) + ' us) 超出前瞻窗口 (' + lookaheadWindowUs.toFixed(0) + ' us), 未完全隐藏');
      }
    }
    var effScaleUp = parSuite.inference_parallel.effective_has_scale_up;
    if (tpReplicationOverheadPct >= 200 && !effScaleUp) {
      c7Status = 'fail';
      c7Issues.push('无 Scale-Up 卡开启 TP=' + cfg.tp_size + ' 触发 +' + tpReplicationOverheadPct.toFixed(0) + '% KV 全量复制惩罚, 必须改用 CP/DP');
    } else if (tpReplicationOverheadPct > 0 && c7Status === 'pass') {
      c7Status = 'warn';
      c7Issues.push('TP=' + cfg.tp_size + ' 导致 +' + tpReplicationOverheadPct.toFixed(0) + '% 集群 KV 复制冗余, 长上下文建议改用 CP');
    }
    if (isMultiGpu) {
      if (!parActive.ulysses_prefill_feasible) {
        c7Status = 'fail';
        c7Issues.push('CP-Ulysses 不可行: H_q_loc_min=' + parActive.h_q_loc_min + ' < CP=' + cfg.cp_size);
      } else if (parActive.pcie_comm_overload_fail) {
        c7Status = 'fail';
        if (parActive.comm_overload_phase === 'prefill') {
          c7Issues.push('PCIe-Only 下 TP=' + cfg.tp_size + 'xCP=' + cfg.cp_size + ' 触发 Prefill 通信过载墙 (Prefill 通信占比 ' + parActive.pre_comm_overhead_pct.toFixed(1) + '% > 65%, Prefill 净加速 ' + parActive.pre_net_speedup.toFixed(2) + 'x)');
        } else if (parActive.comm_overload_phase === 'both') {
          c7Issues.push('PCIe-Only 下 TP=' + cfg.tp_size + 'xCP=' + cfg.cp_size + ' 同时触发 Prefill/Decode 通信过载墙 (Prefill 通信 ' + parActive.pre_comm_overhead_pct.toFixed(1) + '% > 65%, Decode 有效 ' + parActive.dec_effective_speedup.toFixed(2) + 'x < 0.85x)');
        } else {
          c7Issues.push('PCIe-Only 下 TP=' + cfg.tp_size + 'xCP=' + cfg.cp_size + ' 触发 Decode 通信负加速墙 (Decode 有效 ' + parActive.dec_effective_speedup.toFixed(2) + 'x / 串行 ' + parActive.dec_net_speedup.toFixed(2) + 'x, 通信占比 ' + parActive.dec_comm_share_pct.toFixed(1) + '%)');
        }
      } else if (c7Status === 'pass' && ((cfg.tp_size > 1 && parActive.dec_effective_speedup < 1.0) || (cfg.cp_size > 1 && parActive.dec_active_path_mode === 'lookahead_crit' && parActive.dec_effective_speedup < 0.85) || (cfg.cp_size > 1 && cfg.cp_scheme !== 'ulysses' && parActive.pre_ring_r_hide_step !== null && parActive.pre_ring_r_hide_step < 1.0))) {
        c7Status = 'warn';
        c7Issues.push('多卡并行通信未完全掩盖 (Decode 有效 ' + parActive.dec_effective_speedup.toFixed(2) + 'x / 串行 ' + parActive.dec_net_speedup.toFixed(2) + 'x, Prefill ' + parActive.pre_net_speedup.toFixed(2) + 'x)');
      }
    }
    // Opt-in C7 hooks ONLY when pd_disagg_enabled or non-default training parallelism is explicitly active
    if (cfg.pd_disagg_enabled) {
      if (pdDisaggRes.feasible_status === 'fail') {
        c7Status = 'fail';
        c7Issues.push('PD 分离 KV 迁移超限: ' + pdDisaggRes.kv_transfer_gib_per_req.toFixed(1) + ' GiB 经 ' + pdDisaggRes.scale_out_proto + ' 暴露 ' + pdDisaggRes.t_exposed_pipeline_rdma_ms.toFixed(0) + ' ms');
      } else if (pdDisaggRes.feasible_status === 'warn' && c7Status === 'pass') {
        c7Status = 'warn';
        c7Issues.push('PD 分离 KV 迁移占 TTFT ' + pdDisaggRes.xfer_to_ttft_rdma_pct.toFixed(1) + '% (流水暴露 ' + pdDisaggRes.t_exposed_pipeline_rdma_ms.toFixed(1) + ' ms)');
      }
    }
    if (cfg.workload_mode !== 'inference' && (cfg.train_tp_size * cfg.train_cp_size > 1)) {
      if (trainParSuite.active.feasible_status === 'fail') {
        c7Status = 'fail';
        c7Issues.push('训练并行 TP' + cfg.train_tp_size + 'xCP' + cfg.train_cp_size + ' (' + cfg.train_cp_scheme + ') 不可行: ' + trainParSuite.active.feasible_label);
      } else if (trainParSuite.active.feasible_status === 'warn' && c7Status === 'pass') {
        c7Status = 'warn';
        c7Issues.push('训练并行 TP' + cfg.train_tp_size + 'xCP' + cfg.train_cp_size + ' 通信受限 (暴露 ' + trainParSuite.active.comm_overhead_pct.toFixed(1) + '%)');
      }
    }
    var c7Rec = (c7Issues.length > 0)
      ? c7Issues.join('; ') + '.'
      : (ssdOffloadActive
        ? (lookaheadHidden
          ? ('4 KiB SSD 物理页零读放大 (RAF=1.00x), ' + (isMultiGpu ? ('TP' + cfg.tp_size + 'xCP' + cfg.cp_size + ' 单卡') : '单层') + ' NVMe+PCIe 预取 ' + activeFetchLayerUs.toFixed(1) + ' us (含索引 ' + lookaheadTotalPerLayerUs.toFixed(1) + ' us <= 窗口 ' + lookaheadWindowUs.toFixed(0) + ' us) 已完全隐藏, 5 年介质 DWPD=' + ssdDwpd100k.toFixed(2) + ' (主机 ' + ssdDwpdHost100k.toFixed(2) + ').')
          : ('4 KiB SSD 物理页零读放大 (RAF=1.00x), 全部热点命中 HBM 热池 (0.00 MB/step), 5 年介质 DWPD=' + ssdDwpd100k.toFixed(2) + (cfg.lookahead_layers > 0 ? ' (纯索引前瞻超时归由 C6 诊断)' : '') + '.'))
        : '全 HBM 驻留免 PCIe/SSD 卸载 (实际 0.00 MB/step), 无 TP 复制冗余.');

    var c7UtilPct = ssdOffloadActive
      ? clamp(ssdRaf * 100.0, 0, 999)
      : clamp(100.0 + tpReplicationOverheadPct + (isMultiGpu ? parActive.dec_comm_share_pct : 0), 0, 999);
    var c7HeadroomPct = ssdOffloadActive
      ? clamp(((1.0 / Math.max(1e-6, ssdRaf)) - 1.0) * 100.0, -999, 100)
      : clamp(-tpReplicationOverheadPct, -999, 100);
    var c7ProtoClean = hw.scale_up_proto.replace(/\s*\(\d+G\)/, '').trim();
    var c7DecSpdSummary = (parActive.dec_active_path_mode === 'lookahead_crit' && parActive.dec_lookahead_speedup !== null)
      ? ('Decode 有效 ' + parActive.dec_effective_speedup.toFixed(2) + 'x (前瞻关键路径; 串行无取数 ' + parActive.dec_net_speedup.toFixed(2) + 'x)')
      : ('Decode 净加速 ' + parActive.dec_net_speedup.toFixed(2) + 'x');
    var c7Cause = isMultiGpu
      ? ('当前 TP=' + cfg.tp_size + 'xCP=' + cfg.cp_size + ' (' + parActive.link_label + ', BW_eff ' + parActive.bw_eff_gbs.toFixed(1) + ' GB/s, alpha=' + parActive.alpha_ar_us.toFixed(1) + ' us, d_model=' + dModelComm + '): ' + c7DecSpdSummary + ' (通信占 ' + parActive.dec_comm_share_pct.toFixed(1) + '%), 集群 KV 冗余 +' + parActive.kv_overhead_pct.toFixed(0) + '%' + (ssdOffloadActive ? ('; 单卡预取 ' + activeFetchLayerUs.toFixed(1) + ' us/L (待掩盖 ' + lookaheadTotalPerLayerUs.toFixed(1) + ' us vs 窗口 ' + lookaheadWindowUs.toFixed(0) + ' us)') : '') + '.')
      : (ssdOffloadActive
        ? ('单块 ' + blockBytes + ' B 对应 4 KiB SSD 对齐 RAF=' + ssdRaf.toFixed(2) + 'x (紧排随机偏移期望 ' + ssdRafPackedExpected.toFixed(2) + 'x), 单层 NVMe ' + activeNvmeLatUs.toFixed(0) + ' us + PCIe ' + activePcieLayerUs.toFixed(1) + ' us = ' + activeFetchLayerUs.toFixed(1) + ' us/L (含索引 ' + lookaheadTotalPerLayerUs.toFixed(1) + ' us vs 窗口 ' + lookaheadWindowUs.toFixed(0) + ' us, 介质 DWPD ' + ssdDwpd100k.toFixed(2) + ').')
        : ('全 HBM 驻留零 SSD/PCIe 卸载; ' + hw.short_name + ' 互联 ' + (hw.has_nvlink ? (c7ProtoClean + ' ' + hw.nvlink_gbs + ' GB/s') : ('无 Scale-Up (PCIe ' + hw.pcie_gbs + ' GB/s)')) + '.'));

    constraints.push({
      id: 'c7_storage_io',
      index: 7,
      name: '约束 7: 4 KiB SSD 页对齐, PCIe 与 TP/CP 互联墙',
      short_name: '存储 / 互联墙',
      kicker: 'WALL 07 | STORAGE & SCALE-UP',
      direction: 'lower_safer',
      status: c7Status,
      actual: ssdOffloadActive ? ssdRaf : 1.0,
      limit: 1.0,
      ratio: ssdOffloadActive ? ssdRaf : 1.0,
      util_pct: c7UtilPct,
      headroom_pct: c7HeadroomPct,
      actual_str: ssdOffloadActive
        ? ('RAF=' + ssdRaf.toFixed(2) + 'x / Fetch ' + activeFetchLayerUs.toFixed(1) + ' us/L')
        : (isMultiGpu
          ? ('TP' + cfg.tp_size + 'xCP' + cfg.cp_size + ' Decode ' + parActive.dec_effective_speedup.toFixed(2) + 'x')
          : '全 HBM 驻留 (PCIe 0.00 ms)'),
      limit_str: '4 KiB 对齐 (1.00x) / TP 冗余 0%',
      margin_str: ssdOffloadActive
        ? ('浪费 ' + ssdWastePct.toFixed(1) + '% / DWPD ' + ssdDwpd100k.toFixed(2))
        : ('免卸载 / TP +' + tpReplicationOverheadPct.toFixed(0) + '%'),
      formula: 'RAF = ceil(S_blk/4096)/(S_blk/4096);  T_idx + T_fetch <= T_win',
      formula_latex: '\\mathrm{RAF} = \\frac{\\lceil S_{\\mathrm{blk}}/4096\\rceil \\cdot 4096}{S_{\\mathrm{blk}}}, \\quad T_{\\mathrm{idx}} + T_{\\mathrm{fetch}} \\le T_{\\mathrm{win}}, \\quad \\mathrm{dup}_{\\mathrm{KV}} = \\frac{\\mathrm{TP}\\lceil H_{\\mathrm{kv}}/\\mathrm{TP}\\rceil}{H_{\\mathrm{kv}}}',
      formula_live_latex: (ssdOffloadActive && isMultiGpu)
        ? ('\\mathrm{RAF} = ' + texNum(ssdRaf, 2) + '\\times, \\; T_{\\mathrm{fetch}} = ' + texNum(activeFetchLayerUs, 1) + '\\,\\mu\\mathrm{s}, \\; T_{\\mathrm{pending}} = ' + texNum(lookaheadTotalPerLayerUs, 1) + '\\,\\mu\\mathrm{s} ' + (lookaheadHidden ? '\\le' : '>') + ' ' + texNum(lookaheadWindowUs, 0) + '\\,\\mu\\mathrm{s}, \\; \\mathrm{dup}_{\\mathrm{KV}} = ' + texNum(tpMainRep, 1) + '\\times, \\; S_{\\mathrm{dec}} = ' + texNum(parActive.dec_effective_speedup, 2) + '\\times')
        : (ssdOffloadActive
          ? ('\\mathrm{RAF} = ' + texNum(ssdRaf, 2) + '\\times\\;(S_{\\mathrm{blk}} = ' + texNum(blockBytes) + '\\,\\mathrm{B}), \\quad T_{\\mathrm{fetch}} = ' + texNum(activeFetchLayerUs, 1) + '\\,\\mu\\mathrm{s}, \\; T_{\\mathrm{pending}} = ' + texNum(lookaheadTotalPerLayerUs, 1) + '\\,\\mu\\mathrm{s} ' + (lookaheadHidden ? '\\le' : '>') + ' ' + texNum(lookaheadWindowUs, 0) + '\\,\\mu\\mathrm{s}')
          : (isMultiGpu
            ? ('\\mathrm{dup}_{\\mathrm{KV}} = ' + texNum(tpMainRep, 1) + '\\times\\;(+' + texNum(tpReplicationOverheadPct, 0) + '\\%), \\quad S_{\\mathrm{dec}} = ' + texNum(parActive.dec_effective_speedup, 2) + '\\times, \\quad B_{\\mathrm{eff}} = ' + texNum(parActive.bw_eff_gbs, 1) + '\\,\\mathrm{GB/s}')
            : ('T_{\\mathrm{PCIe}} = 0.00\\,\\mathrm{ms}, \\quad \\mathrm{dup}_{\\mathrm{KV}} = 1.0\\times, \\quad S_{\\mathrm{blk}} = ' + texNum(blockBytes) + '\\,\\mathrm{B}\\;(\\mathrm{RAF} = ' + texNum(ssdRaf, 2) + '\\times)'))),
      bottleneck_cause: c7Cause,
      hw_context: [
        hw.has_nvlink ? (c7ProtoClean + ' ' + hw.nvlink_gbs + 'G') : 'No Scale-Up (PCIe-Only)',
        'PCIe ' + hw.pcie_gbs + ' GB/s (NVMe ' + (hw.pcie_gbs >= 40 ? '80' : '100') + ' us)',
        'Blk ' + blockBytes + ' B (RAF ' + ssdRaf.toFixed(2) + 'x)',
        'TP' + cfg.tp_size + 'xCP' + cfg.cp_size
      ],
      hw_mitigation: [
        '令单块 B_k * d_store * b_kv 对齐 4096 B 整倍数 (单页/2 次幂更优, 消除 MLA 奇素因子 9 与亚页撕裂)',
        '对 H_kv=1 架构禁用重型 TP, 改用 CP Split-KV/Ring/MagiSparse 消除 +700% KV 复制与 MMA 坍缩',
        '无 Scale-Up (PCIe-Only) 节点避免跨 NUMA TP AllReduce, 仅在 N >= N_breakeven 时启用 CP'
      ],
      ref_doc: 'attn.md Sec 1.7 & 4.5 / v1v2.md Sec 6.5 / attn_bound.md Sec 5',
      recommendation: c7Rec
    });

    var passCount = 0;
    var warnCount = 0;
    var failCount = 0;
    for (var ci = 0; ci < constraints.length; ci++) {
      if (constraints[ci].status === 'pass') passCount++;
      else if (constraints[ci].status === 'warn') warnCount++;
      else failCount++;
    }

    return {
      cfg: cfg,
      hw: hw,
      meta: {
        G: G,
        G_dec: G_dec,
        d_model_used: dModelComm,
        T_active: T_active,
        sparsity_ratio: sparsityRatio,
        effective_fwd_prec: fwdRes.prec,
        fwd_prec_fallback: fwdRes.fallback,
        fwd_prec_fallback_reason: fwdRes.fallback_reason,
        effective_bwd_prec: bwdRes.prec,
        effective_kv_prec: effectiveKvPrec,
        kv_prec_fallback: kvPrecFallback,
        requested_out_prec: outPrecReq,
        effective_out_prec: effectiveOutPrec,
        out_prec_fallback: outPrecFallback,
        needs_sw_dequant_fp4: needsSwDequantFp4,
        peak_fwd_tflops: fwdRes.peak_tflops,
        peak_bwd_tflops: bwdRes.peak_tflops,
        r_hw_fwd: fwdRes.r_hw,
        r_hw_bwd: bwdRes.r_hw,
        ridge_fwd: ridgeFwd,
        ridge_bwd: ridgeBwd,
        L_swa: L_swa,
        L_full: L_full,
        L_pre: L_pre,
        L_global_dec: L_global_dec,
        L_kv_unique: L_kv_unique,
        L_global_kv: L_global_kv,
        L_kv_physical_sources: L_kv_physical_sources,
        L_idx_storage: L_idx_storage,
        L_idx_dec_calls: singleIdxCalls,
        has_layer_topology: Boolean(topoInfo),
        topology_validation: topoValidation,
        config_valid: topoValidation.valid,
        diagnostic_preview_only: !topoValidation.valid,
        ced_ignored_under_swa: cedIgnoredUnderSwa,
        topology_degraded: topoDegraded,
        empty_visible_set: emptyVisibleSet,
        topo_index_topk: topoInfo ? topoInfo.index_topk : null,
        topo_hsi_block_size: topoInfo ? topoInfo.hsi_block_size : null,
        topo_overrides: topoInfo ? topoInfo.overrides : [],
        pass_count: passCount,
        warn_count: warnCount,
        fail_count: failCount
      },
      fwd_decode: {
        rho_reuse: rhoReuse,
        rho_reuse_raw: rhoReuseRaw,
        flops_main_layer: decFlopsMainLayerReq,
        flops_main_model: decFlopsMainLayerReq * L_global_dec * cfg.B,
        flops_idx_layer: decFlopsIdxLayerReq,
        flops_idx_model: decFlopsIdxModelReq * cfg.B,
        flops_idx_decoder_only: (decFlopsIdxDecOnlyReq !== null) ? (decFlopsIdxDecOnlyReq * cfg.B) : null,
        bytes_kv_layer: decBytesKvLayerReq,
        bytes_q_layer: decBytesQLayerReq,
        bytes_o_layer: decBytesOLayerReq,
        bytes_main_layer: decBytesMainLayerReq,
        bytes_idx_layer: decBytesIdxLayerReq,
        ai_exact: decAiExact,
        ai_asym: decAiAsym,
        mma_util: decMmaUtil,
        nq_zero_pad: nqZeroPad,
        flops_per_exp: decFlopsPerExp,
        flops_per_exp_eff: decFlopsPerExpEff,
        split_kv_exp_mult: decSplitKvExpMult,
        sfu_util_cap: decSfuUtilCap,
        sfu_util_cap_eff: decSfuUtilCapEff,
        p_mma_tflops: decPMma,
        p_bw_tflops: decPBw,
        p_sfu_tflops: decPSfu,
        attainable_tflops: decAttainableTflops,
        aggregate_roofline_tflops: decAggregateRooflineTflops,
        mixed_layer_bottleneck: decMixedLayerBottleneck,
        peak_util_pct: decPeakUtilPct,
        t_comp_layer_ms: decTCompLayerMs,
        t_bw_layer_ms: decTBwLayerMs,
        t_sfu_layer_ms: decTSfuLayerMs,
        t_main_layer_ms: decTMainLayerMs,
        t_idx_layer_ms: decTIdxLayerMs,
        t_idx_layer_shared_k_ms: decTIdxLayerSharedKMs,
        t_comp_ms: decTCompLayerMs * L_global_dec,
        t_bw_ms: decTBwLayerMs * L_global_dec,
        t_sfu_ms: decTSfuLayerMs * L_global_dec,
        t_main_ms: decTMainTotalMs,
        t_idx_ms: decTIdxTotalMs,
        t_total_serial_ms: decTSerialTotalMs,
        t_lookahead_crit_ms: decTLookaheadCritMs,
        decoder_only_ms: topoIdxBreakdown ? topoIdxBreakdown.decoder_only_ms : null,
        topo_breakdown: topoIdxBreakdown,
        bottleneck: decBottleneck,
        idx_bottleneck: decIdxBottleneck,
        meets_ridge: decAiExact >= ridgeFwd
      },
      fwd_prefill: {
        flops_dense_total: preFlopsDenseTotal,
        flops_req_main_total: preFlopsMainTotalReq,
        flops_req_idx_total: preFlopsIdxTotalReq,
        flops_req_total: preFlopsTotalReq,
        pflops_req_total: preFlopsTotalReq / 1e15,
        flops_main_layer: preFlopsMainLayer,
        flops_main_total: preFlopsMainTotal,
        flops_idx_layer: preFlopsIdxLayer,
        flops_idx_total: preFlopsIdxTotal,
        flops_total: preFlopsTotal,
        pflops_main: preFlopsMainTotal / 1e15,
        pflops_idx: preFlopsIdxTotal / 1e15,
        pflops_total: preFlopsTotal / 1e15,
        idx_share_pct: preIdxSharePct,
        ai_main: preAiMain,
        bytes_kv_local_swa_layer: preBytesKvLocalSwaLayer,
        bytes_kv_local_swa_unamort_layer: preBytesKvLocalSwaUnamortLayer,
        local_swa_prefill_amort: localSwaPrefillAmort,
        bytes_partial_obuf_layer: prePartialObufBytesLayer,
        flops_per_exp: preFlopsPerExp,
        flops_per_exp_raw: preFlopsPerExpRaw,
        combine_exp_mult: preCombineExpMult,
        combine_exp_mult_exact: preCombineExpMultExact,
        sfu_cap: preSfuCap,
        t_main_comp_ms: preTMainCompMs,
        t_main_sfu_ms: preTMainSfuMs,
        t_main_bw_ms: preTMainBwMs,
        t_main_bw_without_obuf_ms: preTMainBwWithoutObufMs,
        t_main_bw_unamort_local_ms: preTMainBwUnamortLocalMs,
        t_main_eff_ms: preTMainEffMs,
        t_idx_eff_ms: preTIdxEffMs,
        t_comp_lower_ms: preTCompLowerMs,
        t_total_eff_ms: preTTotalEffMs,
        t_main_ms: preTMainMs,
        t_idx_ms: preTIdxMs,
        t_total_ms: preTTotalMs,
        t_total_sfu_ms: preTTotalSfuMs,
        speedup_vs_dense_flops: preSpeedupVsDense,
        asymptotic_prefill_cap: preAsymptoticCap,
        bottleneck: preBottleneck
      },
      bwd_train: {
        d_k_bwd: d_k_bwd,
        d_v_bwd: d_v_bwd,
        d_k_smem: d_k_smem,
        d_v_smem: d_v_smem,
        G_bwd: G_bwd,
        flops_tok_layer: bwdFlopsTokLayer,
        flops_tok_layer_m: bwdFlopsTokLayer / 1e6,
        flops_model_total: bwdFlopsModelTotal,
        pflops_total: bwdFlopsModelTotal / 1e15,
        bwd_to_fwd_ratio: bwdToFwdRatio,
        g_star_fwd: gStarFwd,
        ai_fwd_q_outer: aiFwdQOuter,
        ai_fwd_kv_outer: aiFwdKVOuter,
        recommended_fwd_traversal: recommendedFwdTraversal,
        effective_fwd_traversal: effectiveFwdTraversal,
        g_over_bk_actual: gOverBkActual,
        g_over_bk_star_shared: gOverBkStarShared,
        g_over_bk_star_sep: gOverBkStarSep,
        g_over_bk_star: gOverBkStar,
        recommended_traversal: recommendedTraversal,
        effective_traversal: effectiveTraversal,
        ai_q_inner: bwdAiQInner,
        ai_q_total: bwdAiQTotal,
        ai_kv_inner: bwdAiKVInner,
        ai_kv_total: bwdAiKVTotal,
        ai_active_inner: bwdActiveInnerAi,
        ai_active_total: bwdActiveTotalAi,
        io_q_read_mib: bwdQInnerReadBytes / MIB,
        io_q_atomic_mib: bwdQAtomicBytes / MIB,
        io_q_total_mib: bwdQTotalBytes / MIB,
        io_kv_read_mib: bwdKVInnerReadBytes / MIB,
        io_kv_atomic_mib: bwdKVAtomicBytes / MIB,
        io_kv_total_mib: bwdKVTotalBytes / MIB,
        io_active_total_mib: bwdActiveTotalIoMib,
        io_active_atomic_mib: bwdActiveAtomicMib,
        atomic_share_pct: bwdAtomicSharePct,
        traversal_io_ratio: bwdTraversalIoRatio,
        atomic_savings_pct: atomicSavingsPct,
        shared_kv_slice_ok: !sharedKvSliceViolation,
        rotary_free_ok: !rotaryFreeViolation,
        empty_visible_set: emptyVisibleSet,
        sink_block_kib: sinkBlockKib,
        sink_atomic_sep_scalar: sinkAtomicSepScalar,
        sink_atomic_actual: sinkAtomicActual,
        sink_reduction_x: sinkTotalReductionX,
        sink_contention_applicable: sinkContentionApplicable,
        o_buf_unchunked_gib: oBufUnchunkedGib,
        lse_buf_unchunked_gib: lseBufUnchunkedGib,
        o_buf_chunked_gib: oBufChunkedGib,
        lse_buf_chunked_gib: lseBufChunkedGib,
        o_buf_active_gib: oBufActiveGib,
        lse_buf_active_gib: lseBufActiveGib,
        partial_buf_active_gib: partialBufActiveGib,
        partial_buf_full_stack_gib: partialBufFullStackGib,
        o_buf_is_counterfactual: oBufIsCounterfactual,
        fwd_bwd_traversal_split: fwdBwdTraversalSplit,
        kv_outer_pairings_per_tok: kvOuterPairingsPerTok,
        p_saved_layer_gib: pSavedLayerGib,
        p_saved_layer_peak_gib: pSavedLayerPeakGib,
        p_saved_layer_avg_gib: pSavedLayerAvgGib,
        p_saved_model_total_gib: pSavedModelTotalGib,
        smem: smemActive,
        smem_low_tile: smemLowTile,
        smem_low_single: smemLowSingle,
        smem_non_absorbed: smemNonAbsorbed,
        smem_absorbed_counterfactual: smemAbsorbedCounterfactual,
        smem_headroom_kib: smemHeadroomKib,
        smem_headroom_tight_kib: smemHeadroomTightKib,
        rf_headroom_kib: rfHeadroomKib,
        smem_status: smemStatus,
        low_tile_fits_100kib: lowTileFits100Kib,
        needs_fake_accumulator: needsFakeAccumulator,
        smem_headroom_below_reduce_buf: smemHeadroomBelowReduceBuf,
        flops_per_exp: bwdFlopsPerExp,
        sfu_cap: bwdSfuCap,
        attainable_tflops: bwdAttainableTflops,
        t_bwd_main_ms: bwdTMainMs,
        t_bwd_kl_ms: bwdTKlMs,
        kl_bwd_ratio_pct: klBwdRatio * 100.0,
        t_bwd_total_ms: bwdTTotalMs,
        bwd_bottleneck: bwdBottleneck,
        vo_rope_analysis: voRopeAnalysis
      },
      indexer: {
        active: idxActive,
        prefill_idx_role: topoInfo ? 'per_group_role' : 'full_scan_pool_build',
        hsi_applicable: hasHsiDomain,
        role_prec: {
          full: idxRoleFull,
          reindex: idxRoleReidx
        },
        topk_exceeds_hsi_pool: topkExceedsHsiPool,
        hsi_topk_effective: hsiTopkEffective,
        blocks_total: blocksTotal,
        hsi_blocks_total: hsiBlocksTotal,
        full_scan_blocks_total: fullScanBlocksTotal,
        packed_32bit_ok: packed32BitOk,
        packed_32bit_hsi_ok: packed32BitHsiOk,
        packed_32bit_full_ok: packed32BitFullOk,
        packed_32bit_pos_ok: packed32BitPosOk,
        idx_bits_needed: idxBitsNeeded,
        hsi_bits_needed: hsiBitsNeeded,
        full_scan_bits_needed: fullScanBitsNeeded,
        pos_bits_needed: posBitsNeeded,
        idx_compress_non_divisible: idxCompressNonDivisible,
        idx_selection_groups: gSel,
        score_write_bytes_layer: decBytesIdxScoreWriteReq,
        effective_keys: idxEffectiveKeys,
        idx_decode_ai: decIdxAi,
        idx_mma_util: decIdxMmaUtil,
        idx_mma_util_shared_k: decIdxMmaUtilSharedK,
        idx_flops_share_prefill_pct: preIdxSharePct,
        idx_bw_share_decode_pct: idxBwShareDecodePct,
        idx_bw_share_decode_per_call_pct: idxBwShareDecodePerCallPct,
        lookahead_window_us: lookaheadWindowUs,
        lookahead_total_per_layer_us: lookaheadTotalPerLayerUs,
        lookahead_hidden: lookaheadHidden,
        lookahead_applicable: lookaheadApplicable,
        lookahead_state: lookaheadState,
        lookahead_margin_x: lookaheadMarginX,
        lookahead_source: isMultiGpu ? 'parallel_active' : 'single_gpu',
        lookahead_single: singleLookahead,
        lookahead_active: activeLA,
        topo_breakdown: topoIdxBreakdown
      },
      memory_storage: {
        bytes_per_tok_layer_main: bytesPerTokLayerMain,
        bytes_per_tok_layer_idx: bytesPerTokLayerIdx,
        bytes_per_tok_global: bytesPerTokGlobal,
        bytes_per_tok_model: bytesPerTokModel,
        bytes_per_tok_model_full: bytesPerTokModelFull,
        kv_gib_single: kvGibSingle,
        kv_gib_full_single: kvGibFullSingle,
        kv_gib_effective_hbm_single: kvGibEffectiveHbmSingle,
        kv_gib_effective_hbm_resident_single: kvGibEffectiveHbmResidentSingle,
        kv_gib_resident_single: kvGibResidentSingle,
        kv_gib_swa_single: kvGibSwaSingle,
        kv_gib_global_single: kvGibGlobalSingle,
        kv_gib_ssd_single: kvGibSsdSingle,
        kv_gib_ssd_cold_only_single: kvGibSsdColdOnlySingle,
        kv_gib_ssd_bin: kvGibSsdBin,
        kv_gib_ssd_cold_only_bin: kvGibSsdColdOnlyBin,
        kv_gib_bin: kvGibBin,
        kv_gb_dec: kvGbDec,
        L_resident: L_resident,
        L_offloaded: L_offloaded,
        kv_sources: kvSources,
        q_hot_tokens: qHotTokens,
        lru_hit_rate_effective: effectiveLruHitRate,
        lru_hit_rate_clamped: lruHitRateClamped,
        resident_breakdown_gib: ssdOffloadActive
          ? {
            l0_l1_main: residentMainGib,
            indexer: residentIdxGib,
            hot_lru_pool: hotPoolGib,
            swa_local: kvGibSwaSingle
          }
          : {
            l0_l1_main: mainGlobal1xGib,
            indexer: idxGlobal1xGib,
            hot_lru_pool: 0.0,
            swa_local: kvGibSwaSingle
          },
        resident_breakdown_if_offloaded_gib: {
          l0_l1_main: residentMainGib,
          indexer: residentIdxGib,
          hot_lru_pool: hotPoolGib,
          swa_local: kvGibSwaSingle
        },
        resident_breakdown_per_gpu_gib: c1ResBd,
        vram_kv_budget_gib: budgetGib,
        vram_policy_cap_gib: vramPolicyCapGib,
        effective_kv_cap_gib: effectiveKvCapGib,
        bs_max_budget: bsMaxBudget,
        bs_max_policy: bsMaxPolicy,
        bs_max_vram: bsMaxVram,
        bs_max_usable: bsMaxVram,
        budget_exceeds_policy: budgetExceedsPolicy,
        budget_exceeds_vram: budgetExceedsVram,
        tp_main_rep: tpMainRep,
        tp_idx_rep: tpIdxRep,
        tp_cluster_kv_gib: tpClusterKvGib,
        tp_replication_overhead_pct: tpReplicationOverheadPct,
        cp_per_gpu_kv_gib: cpPerGpuKvGib,
        active_per_gpu_kv_gib: isMultiGpu ? parActive.kv_per_gpu_gib : kvGibBin,
        per_rank_kv_gib: parActive.per_rank_kv_gib,
        per_rank_kv_breakdown_gib: parActive.per_rank_kv_breakdown_gib,
        peak_rank_idx: parActive.peak_rank_idx,
        block_bytes: blockBytes,
        block_bytes_all_groups: blockBytesAllGroups,
        block_bytes_per_group: blockBytesPerGroup,
        ssd_pages_per_block: ssdPagesPerBlock,
        ssd_raf: ssdRaf,
        ssd_raf_packed_expected: ssdRafPackedExpected,
        ssd_waste_pct: ssdWastePct,
        needs_offload: ssdOffloadActive,
        ssd_offload_active: ssdOffloadActive,
        pcie_step_mb: pcieStepMb,
        pcie_step_ms: pcieStepMs,
        pcie_step_mb_range: pcieStepMbRange,
        active_pcie_step_mb_per_gpu: activePcieStepMb,
        active_pcie_step_ms_per_gpu: activePcieStepMs,
        active_pcie_step_mb_cluster: activePcieStepMbCluster,
        active_pcie_layer_us: activePcieLayerUs,
        active_nvme_lat_us: activeNvmeLatUs,
        active_t_fetch_layer_us: activeFetchLayerUs,
        pcie_if_offloaded_mb: pcieStepBytesIfOffload / 1e6,
        pcie_if_offloaded_ms: (pcieStepBytesIfOffload / (hw.pcie_gbs * 1e9)) * 1e3,
        pcie_cold_miss_if_offloaded_mb: pcieStepBytesColdMissIfOffload / 1e6,
        pcie_cold_miss_if_offloaded_ms: (pcieStepBytesColdMissIfOffload / (hw.pcie_gbs * 1e9)) * 1e3,
        pcie_layer_us: pcieLayerUs,
        nvme_lat_us: nvmeLatUs,
        t_fetch_layer_us: tFetchLayerUs,
        ssd_dwpd_100k: ssdDwpd100k,
        ssd_dwpd_host_100k: ssdDwpdHost100k,
        ssd_dwpd_if_offloaded_100k: ssdDwpdIfOffloaded100k
      },
      hw_envelope: hwEnvelope,
      inference_parallel: parSuite.inference_parallel,
      scale_up_compare: parSuite.scale_up_compare,
      training_parallel: trainParSuite,
      pd_disagg: pdDisaggRes,
      comm_constraints: commConstraints,
      constraints_check: constraints
    };
  }

  /**
   * Sweep context length N across 4K..2M (or custom lengths) for scaling charts.
   */
  function sweepContext(cfg, hw, lengths) {
    var lens = (Array.isArray(lengths) && lengths.length > 0)
      ? lengths
      : [4096, 16384, 32768, 131072, 262144, 524288, 1048576, 2097152];
    var out = [];
    for (var i = 0; i < lens.length; i++) {
      var n = lens[i];
      var subCfg = Object.assign({}, cfg, { N: n });
      var r = computeAll(subCfg, hw);
      out.push({
        N: n,
        label: formatContextLabel(n),
        kv_gib: r.memory_storage.kv_gib_bin,
        kv_gib_full: r.memory_storage.kv_gib_full_single * r.cfg.B,
        kv_gib_resident: r.memory_storage.kv_gib_resident_single * r.cfg.B,
        kv_gib_swa: r.memory_storage.kv_gib_swa_single * r.cfg.B,
        kv_gib_global: r.memory_storage.kv_gib_global_single * r.cfg.B,
        o_buf_gib: r.bwd_train.o_buf_active_gib,
        o_buf_unchunked_gib: r.bwd_train.o_buf_unchunked_gib,
        prefill_main_pflops: r.fwd_prefill.pflops_main,
        prefill_idx_pflops: r.fwd_prefill.pflops_idx,
        prefill_total_pflops: r.fwd_prefill.pflops_total,
        prefill_idx_share_pct: r.fwd_prefill.idx_share_pct,
        prefill_speedup: r.fwd_prefill.speedup_vs_dense_flops,
        prefill_total_s: r.fwd_prefill.t_total_ms / 1000.0,
        decode_main_ms: r.fwd_decode.t_main_ms,
        decode_idx_ms: r.fwd_decode.t_idx_ms,
        decode_serial_ms: r.fwd_decode.t_total_serial_ms,
        decode_lookahead_ms: r.fwd_decode.t_lookahead_crit_ms,
        decode_ai: r.fwd_decode.ai_exact,
        blocks_total: r.indexer.blocks_total,
        packed_32bit_ok: r.indexer.packed_32bit_ok
      });
    }
    return out;
  }

  /**
   * Evaluate the active Attention config simultaneously across a list of GPUs/NPUs.
   */
  function compareHardwareMatrix(cfg, hwList) {
    var list = hwList;
    if (!Array.isArray(list) || list.length === 0) {
      var all = (ns.PRESETS && ns.PRESETS.HARDWARE_PRESETS) ? ns.PRESETS.HARDWARE_PRESETS : [];
      list = [];
      for (var k = 0; k < all.length; k++) {
        if (!all[k].is_custom) list.push(all[k]);
      }
    }
    var rows = [];
    for (var i = 0; i < list.length; i++) {
      var hw = list[i];
      var r = computeAll(cfg, hw);
      var isPar = (r.cfg.tp_size * r.cfg.cp_size > 1);
      var pa = r.inference_parallel.active;
      var actDecSerialMs = isPar ? pa.dec_total_model_ms : r.fwd_decode.t_total_serial_ms;
      var actDecLookMs = isPar ? pa.dec_lookahead_model_ms : r.fwd_decode.t_lookahead_crit_ms;
      var actPreMs = isPar ? pa.pre_total_ms : r.fwd_prefill.t_total_ms;
      rows.push({
        hw: r.hw,
        meta: r.meta,
        decode_ai: r.fwd_decode.ai_exact,
        active_decode_ai: isPar ? pa.ai_dec_loc : r.fwd_decode.ai_exact,
        ridge_fwd: r.meta.ridge_fwd,
        meets_ridge: r.fwd_decode.meets_ridge,
        attainable_tflops: r.fwd_decode.attainable_tflops,
        peak_util_pct: r.fwd_decode.peak_util_pct,
        decode_serial_ms: r.fwd_decode.t_total_serial_ms,
        decode_lookahead_ms: r.fwd_decode.t_lookahead_crit_ms,
        active_decode_serial_ms: actDecSerialMs,
        active_decode_lookahead_ms: actDecLookMs,
        decode_layer_main_us: r.fwd_decode.t_main_layer_ms * 1000.0,
        decode_layer_idx_us: r.fwd_decode.t_idx_layer_ms * 1000.0,
        decode_bottleneck: r.fwd_decode.bottleneck,
        prefill_s: r.fwd_prefill.t_total_ms / 1000.0,
        active_prefill_ms: actPreMs,
        active_prefill_s: actPreMs / 1000.0,
        bwd_smem_kib: r.bwd_train.smem.smem_cons_kib,
        bwd_smem_status: r.bwd_train.smem_status,
        bwd_ai: r.bwd_train.ai_active_total,
        kv_gib: r.memory_storage.kv_gib_bin,
        bs_max_vram: r.memory_storage.bs_max_vram,
        kv_gib_single_gpu: r.memory_storage.kv_gib_bin,
        bs_max_single_gpu: r.memory_storage.bs_max_vram,
        active_kv_gib: r.memory_storage.active_per_gpu_kv_gib,
        active_bs_max: r.hw_envelope.operating_bounds.b_max_vram,
        active_tp: r.cfg.tp_size,
        active_cp: r.cfg.cp_size,
        is_parallel_active: isPar,
        pcie_step_ms: r.memory_storage.pcie_step_ms,
        active_pcie_step_mb: r.memory_storage.active_pcie_step_mb_per_gpu,
        active_pcie_step_ms: r.memory_storage.active_pcie_step_ms_per_gpu,
        active_dec_effective_speedup: pa.dec_effective_speedup,
        active_pre_net_speedup: pa.pre_net_speedup,
        pass_count: r.meta.pass_count,
        warn_count: r.meta.warn_count,
        fail_count: r.meta.fail_count,
        constraints_check: r.constraints_check,
        full_result: r
      });
    }
    return rows;
  }

  /**
   * Sweep grouping ratio G for Q-Outer vs KV-Outer crossover chart (both Forward & Backward).
   */
  function sweepTraversalG(cfg, hw, gValues) {
    var base = computeAll(cfg, hw);
    var c = base.cfg;
    var gs = (Array.isArray(gValues) && gValues.length > 0)
      ? gValues
      : [4, 8, 16, 32, 48, 64, 96, 128, 192, 256];

    var points = [];
    for (var i = 0; i < gs.length; i++) {
      var g = gs[i];
      var subCfg = Object.assign({}, c, {
        H_q: g,
        H_kv: 1
      });
      var r = computeAll(subCfg, hw);
      points.push({
        G: g,
        G_over_Bk: g / c.B_k,
        ai_fwd_q: r.bwd_train.ai_fwd_q_outer,
        ai_fwd_kv: r.bwd_train.ai_fwd_kv_outer,
        ai_bwd_q_inner: r.bwd_train.ai_q_inner,
        ai_bwd_kv_inner: r.bwd_train.ai_kv_inner
      });
    }
    var isMlaUnfolded = Boolean((c.mode === 'MLA' || c.mode === 'DSA') && !(c.mode === 'DSA' && c.sparse_enabled && c.mla_absorbed) && c.d_k_train);
    return {
      current_G: base.meta.G,
      current_G_bwd: base.bwd_train.G_bwd,
      current_G_over_Bk: base.bwd_train.g_over_bk_actual,
      is_dense: !c.sparse_enabled,
      is_mla_unfolded: isMlaUnfolded,
      g_star_fwd: base.bwd_train.g_star_fwd,
      g_over_bk_star_shared: base.bwd_train.g_over_bk_star_shared,
      g_over_bk_star_sep: base.bwd_train.g_over_bk_star_sep,
      g_over_bk_star: base.bwd_train.g_over_bk_star,
      points: points
    };
  }

  /**
   * Compare two complete configurations (Snapshot A vs Current B) for A/B diff view.
   */
  function compareConfigs(cfgA, hwA, cfgB, hwB) {
    var a = computeAll(cfgA, hwA);
    var b = computeAll(cfgB, hwB);

    function ratio(vb, va) {
      if (!isFinite(va) || Math.abs(va) < 1e-12) return null;
      return vb / va;
    }

    return {
      a: a,
      b: b,
      deltas: {
        decode_ai_ratio: ratio(b.fwd_decode.ai_exact, a.fwd_decode.ai_exact),
        decode_serial_speedup: ratio(a.fwd_decode.t_total_serial_ms, b.fwd_decode.t_total_serial_ms),
        decode_lookahead_speedup: ratio(a.fwd_decode.t_lookahead_crit_ms, b.fwd_decode.t_lookahead_crit_ms),
        active_decode_serial_speedup: ratio(a.inference_parallel.active.dec_total_model_ms, b.inference_parallel.active.dec_total_model_ms),
        active_decode_lookahead_speedup: ratio(a.inference_parallel.active.dec_lookahead_model_ms, b.inference_parallel.active.dec_lookahead_model_ms),
        active_prefill_speedup: ratio(a.inference_parallel.active.pre_total_ms, b.inference_parallel.active.pre_total_ms),
        active_kv_mem_reduction_x: ratio(a.memory_storage.active_per_gpu_kv_gib, b.memory_storage.active_per_gpu_kv_gib),
        prefill_flops_speedup: ratio(a.fwd_prefill.flops_total, b.fwd_prefill.flops_total),
        prefill_flops_ratio: ratio(b.fwd_prefill.flops_total, a.fwd_prefill.flops_total),
        prefill_req_flops_speedup: ratio(a.fwd_prefill.flops_req_total, b.fwd_prefill.flops_req_total),
        bwd_ai_ratio: ratio(b.bwd_train.ai_active_total, a.bwd_train.ai_active_total),
        bwd_ai_total_ratio: ratio(b.bwd_train.ai_active_total, a.bwd_train.ai_active_total),
        bwd_ai_inner_ratio: ratio(b.bwd_train.ai_active_inner, a.bwd_train.ai_active_inner),
        bwd_smem_diff_kib: b.bwd_train.smem.smem_cons_kib - a.bwd_train.smem.smem_cons_kib,
        kv_mem_reduction_x: ratio(a.memory_storage.kv_gib_bin, b.memory_storage.kv_gib_bin),
        pass_count_diff: b.meta.pass_count - a.meta.pass_count
      }
    };
  }

  /**
   * Convenience wrapper returning only the hardware envelope object for (cfg, hw).
   */
  function computeHwEnvelope(cfg, hw) {
    return computeAll(cfg, hw).hw_envelope;
  }

  /**
   * Sweep total head dimension sum (d_k + d_v) for SFU ramp & on-chip SMEM/TMEM cutoff curves.
   */
  function sweepEnvelopeDim(cfg, hw, dimValues) {
    var base = computeAll(cfg, hw);
    var c = base.cfg;
    var h = base.hw;
    var env = base.hw_envelope;
    var dims = (Array.isArray(dimValues) && dimValues.length > 0)
      ? dimValues
      : [128, 192, 256, 320, 384, 448, 512, 576, 640, 768, 896, 960, 1088, 1280];

    // Exact symmetric Shared-KV (d_k = d_v = S/2) cutoff for general (Br, Bc, double_buffer):
    // (1 + m*Bc/Br)*d_k + d_v = ((2*Br + m*Bc) / (2*Br)) * (d_k + d_v) <= RHS
    var mBufSw = c.double_buffer ? 2 : 1;
    var symFactor = (2.0 * c.Br) / Math.max(1e-6, 2.0 * c.Br + mBufSw * c.Bc);
    var cutSep1Smem = env.onchip.max_dk_dv_sep_1cta_cons;
    var cutSep1 = Math.min(cutSep1Smem, env.onchip.max_dk_dv_sep_acc_1cta);
    var cutSh1Smem = env.onchip.max_2dk_dv_shared_1cta_cons * symFactor;
    var cutSh1 = Math.min(cutSh1Smem, env.onchip.max_dk_acc_shared_1cta * 2.0);
    var cutSh2Smem = h.has_2cta_mma ? (env.onchip.max_2dk_dv_shared_2cta_tight * symFactor) : null;
    var cutSh2 = h.has_2cta_mma
      ? Math.min(cutSh2Smem, env.onchip.max_dk_acc_shared_2cta * 2.0)
      : null;
    var cutLow64Smem = env.onchip.max_2dk_dv_shared_low64 / 1.5;
    var cutLow64 = Math.min(cutLow64Smem, env.onchip.max_dk_acc_shared_low64 * 2.0);

    var points = [];
    for (var i = 0; i < dims.length; i++) {
      var s = dims[i];
      var fpe = 2.0 * s;
      var uBf16 = Math.min(1.0, fpe / Math.max(1.0, h.r_hw_bf16));
      var uFp8 = h.native_fp8 ? Math.min(1.0, fpe / Math.max(1.0, h.r_hw_fp8)) : null;
      var uFp4 = h.native_fp4 ? Math.min(1.0, fpe / Math.max(1.0, h.r_hw_fp4)) : null;
      points.push({
        dim_sum: s,
        util_bf16_pct: uBf16 * 100.0,
        util_fp8_pct: (uFp8 !== null) ? (uFp8 * 100.0) : null,
        util_fp4_pct: (uFp4 !== null) ? (uFp4 * 100.0) : null,
        tflops_bf16: uBf16 * h.bf16_tflops,
        tflops_fp8: (uFp8 !== null) ? (uFp8 * h.fp8_tflops) : null,
        tflops_fp4: (uFp4 !== null) ? (uFp4 * h.fp4_tflops) : null,
        fits_sep_1cta: s <= cutSep1,
        fits_shared_1cta: s <= cutSh1,
        fits_shared_2cta: (cutSh2 !== null) ? (s <= cutSh2) : false,
        fits_shared_low64: s <= cutLow64
      });
    }

    return {
      hw_id: h.id,
      prec: base.meta.effective_fwd_prec,
      r_hw_bf16: h.r_hw_bf16,
      r_hw_fp8: h.native_fp8 ? h.r_hw_fp8 : null,
      r_hw_fp4: h.native_fp4 ? h.r_hw_fp4 : null,
      cutoffs: {
        sep_1cta: cutSep1,
        shared_1cta: cutSh1,
        shared_2cta: cutSh2,
        shared_low64: cutLow64
      },
      cutoffs_smem_only: {
        sep_1cta: cutSep1Smem,
        shared_1cta: cutSh1Smem,
        shared_2cta: cutSh2Smem,
        shared_low64: cutLow64Smem
      },
      points: points
    };
  }

  /**
   * Sweep context length N (4K..2M) for TP vs CP x (Scale-Up vs PCIe-Only) speedup & hiding curves.
   */
  function sweepParallelContext(cfg, hw, lengths) {
    var base = computeAll(cfg, hw);
    var c = base.cfg;
    var pRef = base.inference_parallel.p_ref;
    var lens = (Array.isArray(lengths) && lengths.length > 0)
      ? lengths
      : [4096, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152];

    var points = [];
    for (var i = 0; i < lens.length; i++) {
      var n = lens[i];
      var sub = computeAll(Object.assign({}, c, { N: n }), hw);
      var tpPair = sub.scale_up_compare.tp_pair;
      var cpPair = sub.scale_up_compare.cp_pair;
      var findTrRow = function (id) {
        var rows = (sub.training_parallel && sub.training_parallel.strategy_matrix) ? sub.training_parallel.strategy_matrix : [];
        for (var ti = 0; ti < rows.length; ti++) {
          if (rows[ti].id === id) return rows[ti];
        }
        return null;
      };
      var trTpRow = findTrRow('tp_sp');
      var trZzRow = findTrRow('cp_zigzag');
      var trUspRow = findTrRow('cp_usp');
      var trSpRow = findTrRow('cp_sparse_dispatch');
      points.push({
        N: n,
        label: formatContextLabel(n),
        tp_su_dec_x: tpPair.with_scale_up.dec_net_speedup,
        tp_pcie_dec_x: tpPair.without_scale_up.dec_net_speedup,
        cp_su_dec_x: cpPair.with_scale_up.dec_net_speedup,
        cp_pcie_dec_x: cpPair.without_scale_up.dec_net_speedup,
        tp_su_dec_eff_x: tpPair.with_scale_up.dec_effective_speedup,
        tp_pcie_dec_eff_x: tpPair.without_scale_up.dec_effective_speedup,
        cp_su_dec_eff_x: cpPair.with_scale_up.dec_effective_speedup,
        cp_pcie_dec_eff_x: cpPair.without_scale_up.dec_effective_speedup,
        tp_su_pre_x: tpPair.with_scale_up.pre_net_speedup,
        tp_pcie_pre_x: tpPair.without_scale_up.pre_net_speedup,
        cp_su_pre_x: cpPair.with_scale_up.pre_net_speedup,
        cp_pcie_pre_x: cpPair.without_scale_up.pre_net_speedup,
        cp_su_r_hide: cpPair.with_scale_up.pre_ring_r_hide,
        cp_pcie_r_hide: cpPair.without_scale_up.pre_ring_r_hide,
        cp_su_r_hide_step: cpPair.with_scale_up.pre_ring_r_hide_step,
        cp_pcie_r_hide_step: cpPair.without_scale_up.pre_ring_r_hide_step,
        train_tp_su_x: trTpRow ? trTpRow.scale_up.train_net_speedup : 1.0,
        train_zigzag_su_x: trZzRow ? trZzRow.scale_up.train_net_speedup : 1.0,
        train_usp_su_x: trUspRow ? trUspRow.scale_up.train_net_speedup : 1.0,
        train_sparse_su_x: trSpRow ? trSpRow.scale_up.train_net_speedup : 1.0,
        train_zigzag_rdma_x: trZzRow ? trZzRow.scale_out_rdma.train_net_speedup : 1.0,
        train_r_hide_bwd_su: (trZzRow && trZzRow.scale_up.r_hide_bwd !== null) ? trZzRow.scale_up.r_hide_bwd : 0.0,
        pd_xfer_rdma_ms: sub.pd_disagg.t_xfer_rdma_ms,
        pd_xfer_su_ms: sub.pd_disagg.t_xfer_scaleup_ms,
        pd_xfer_pct_ttft: sub.pd_disagg.xfer_to_ttft_rdma_pct
      });
    }

    var baseCp = base.scale_up_compare.cp_pair;
    return {
      p_ref: pRef,
      cp_scheme: c.cp_scheme,
      points: points,
      n_breakeven_su: baseCp.with_scale_up.n_breakeven,
      n_breakeven_pcie: baseCp.without_scale_up.n_breakeven,
      n_breakeven_interval_su: baseCp.with_scale_up.n_breakeven_interval,
      n_breakeven_interval_pcie: baseCp.without_scale_up.n_breakeven_interval,
      n_breakeven_intervals_su: baseCp.with_scale_up.n_breakeven_intervals,
      n_breakeven_intervals_pcie: baseCp.without_scale_up.n_breakeven_intervals,
      n_hide_su: baseCp.with_scale_up.n_hide,
      n_hide_pcie: baseCp.without_scale_up.n_hide,
      n_hide_sustained_su: baseCp.with_scale_up.n_hide_sustained,
      n_hide_sustained_pcie: baseCp.without_scale_up.n_hide_sustained,
      n_hide_intervals_su: baseCp.with_scale_up.n_hide_intervals,
      n_hide_intervals_pcie: baseCp.without_scale_up.n_hide_intervals
    };
  }

  /**
   * Sweep parallelism degree P in [1, 2, 4, 8, 16] across TP, CP-Ring/SplitKV, CP-Ulysses x (Scale-Up, PCIe-Only).
   */
  function sweepParallelism(cfg, hw, degrees) {
    var degs = (Array.isArray(degrees) && degrees.length > 0)
      ? degrees
      : [1, 2, 4, 8, 16];
    var points = [];
    for (var i = 0; i < degs.length; i++) {
      var p = Math.max(1, Math.round(posNum(degs[i], 1)));
      var rTp = computeAll(Object.assign({}, cfg, { tp_size: p, cp_size: 1, cp_scheme: 'ring_splitkv' }), hw);
      var rCpRing = computeAll(Object.assign({}, cfg, { tp_size: 1, cp_size: p, cp_scheme: 'ring_splitkv' }), hw);
      var rCpUly = computeAll(Object.assign({}, cfg, { tp_size: 1, cp_size: p, cp_scheme: 'ulysses' }), hw);
      var tpPair = (p === 1) ? { with_scale_up: rTp.inference_parallel.active, without_scale_up: rTp.inference_parallel.active } : rTp.scale_up_compare.active_pair;
      var ringPair = (p === 1) ? { with_scale_up: rCpRing.inference_parallel.active, without_scale_up: rCpRing.inference_parallel.active } : rCpRing.scale_up_compare.active_pair;
      var ulyPair = (p === 1) ? { with_scale_up: rCpUly.inference_parallel.active, without_scale_up: rCpUly.inference_parallel.active } : rCpUly.scale_up_compare.active_pair;
      points.push({
        P: p,
        tp_su: tpPair.with_scale_up,
        tp_pcie: tpPair.without_scale_up,
        cp_ring_su: ringPair.with_scale_up,
        cp_ring_pcie: ringPair.without_scale_up,
        cp_uly_su: ulyPair.with_scale_up,
        cp_uly_pcie: ulyPair.without_scale_up
      });
    }
    return {
      degrees: degs,
      points: points
    };
  }

  var Engine = {
    computeAll: computeAll,
    normalizeConfig: normalizeConfig,
    normalizeHw: normalizeHw,
    resolveScaleOutProfile: resolveScaleOutProfile,
    validateLayerTopology: validateLayerTopology,
    allocateHeadPlacement: allocateHeadPlacement,
    compressedBlockSparsePairings: compressedBlockSparsePairings,
    blockSparseEdgesNonCausal: blockSparseEdgesNonCausal,
    computeHwEnvelope: computeHwEnvelope,
    sweepEnvelopeDim: sweepEnvelopeDim,
    sweepParallelContext: sweepParallelContext,
    sweepParallelism: sweepParallelism,
    sweepContext: sweepContext,
    compareHardwareMatrix: compareHardwareMatrix,
    sweepTraversalG: sweepTraversalG,
    compareConfigs: compareConfigs,
    computeSmemFootprint: computeSmemFootprint,
    precBytes: precBytes,
    recordElemBytes: recordElemBytes,
    swaPairs: swaPairs,
    formatContextLabel: formatContextLabel
  };

  ns.Engine = Engine;

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = Engine;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
