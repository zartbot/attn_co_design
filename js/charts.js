(function (root) {
  'use strict';

  var ns = (root.AttnCodesign = root.AttnCodesign || {});

  // ===========================================================================
  // Defensive Math, Formatting, XML Escaping & Tooltip Helpers
  // ===========================================================================
  function safeNum(val, fallback) {
    var n = Number(val);
    return isFinite(n) ? n : (fallback !== undefined ? fallback : 0);
  }

  function safePos(val, fallback) {
    var n = Number(val);
    if (isFinite(n) && n > 0) return n;
    return (fallback !== undefined && isFinite(fallback) && fallback > 0) ? fallback : 1;
  }

  function clamp(val, lo, hi) {
    var n = safeNum(val, lo);
    if (n < lo) return lo;
    if (n > hi) return hi;
    return n;
  }

  function gcdInt(a, b) {
    var x = Math.abs(Math.round(safeNum(a, 0)));
    var y = Math.abs(Math.round(safeNum(b, 0)));
    if (x === 0) return y || 1;
    if (y === 0) return x;
    while (y !== 0) {
      var t = x % y;
      x = y;
      y = t;
    }
    return x || 1;
  }

  function safeLog10(val) {
    return Math.log10(Math.max(1e-9, safePos(val, 1e-9)));
  }

  function fx(val) {
    var n = safeNum(val, 0);
    return Number(n.toFixed(2));
  }

  function escXml(val) {
    return String(val === undefined || val === null ? '' : val)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function fmtNum(val, digits) {
    if (typeof val !== 'number' || !isFinite(val)) return '--';
    var d = digits !== undefined ? digits : 1;
    return val.toFixed(d);
  }

  function fmtCompact(val) {
    if (typeof val !== 'number' || !isFinite(val)) return '--';
    var abs = Math.abs(val);
    if (abs === 0) return '0';
    if (abs >= 10000) return Math.round(val).toString();
    if (abs >= 1000) return val.toFixed(0);
    if (abs >= 100) return val.toFixed(1);
    if (abs >= 10) return val.toFixed(1);
    if (abs >= 1) return val.toFixed(2);
    if (abs >= 0.01) return val.toFixed(3);
    return val.toExponential(1);
  }

  function fmtTick(val) {
    if (typeof val !== 'number' || !isFinite(val)) return '';
    if (val >= 1000 && val % 1000 === 0) return (val / 1000) + 'k';
    if (val >= 1) return Math.abs(val - Math.round(val)) < 1e-6 ? String(Math.round(val)) : val.toFixed(1);
    if (val >= 0.1) return val.toFixed(1);
    if (val >= 0.01) return val.toFixed(2);
    return val.toFixed(3);
  }

  function fmtBytesShort(bytes) {
    var b = safeNum(bytes, 0);
    if (b >= 1048576) return (b / 1048576).toFixed(2) + ' MiB';
    if (b >= 1024) return (b / 1024).toFixed(b % 1024 === 0 ? 0 : 2) + ' KiB';
    return Math.round(b) + ' B';
  }

  function ttAttrs(title, rows) {
    var cleanRows = [];
    for (var i = 0; i < rows.length; i++) {
      cleanRows.push([String(rows[i][0] || ''), String(rows[i][1] || '')]);
    }
    return ' class="svg-hover-target" style="cursor:pointer" data-tt-title="' +
      escXml(title) + '" data-tt-rows="' + escXml(JSON.stringify(cleanRows)) + '"';
  }

  function statusColorVar(status) {
    var s = String(status || '').toLowerCase();
    if (s === 'pass' || s === 'ok') return 'var(--color-pass)';
    if (s === 'warn') return 'var(--color-warn)';
    if (s === 'fail' || s === 'spill') return 'var(--color-fail)';
    return 'var(--chart-c1)';
  }

  function isCjkCode(code) {
    return (code >= 0x2E80 && code <= 0x9FFF) ||
      (code >= 0xF900 && code <= 0xFAFF) ||
      (code >= 0xFF00 && code <= 0xFFEF);
  }

  function estimateTextWidth(str, fontSize) {
    var s = String(str || '');
    var fs = safePos(fontSize, 10);
    var w = 0;
    for (var i = 0; i < s.length; i++) {
      var code = s.charCodeAt(i);
      if (isCjkCode(code)) {
        w += fs * 1.04;
      } else if (code > 255) {
        w += fs * 0.65;
      } else {
        w += fs * 0.62;
      }
    }
    return w;
  }

  function svgMath(str) {
    var s = String(str === undefined || str === null ? '' : str);
    if (!s) return '';
    return s
      .replace(/2\^16/g, '2\u00B9\u2076')
      .replace(/O\(N\^2\)/g, 'O(N\u00B2)')
      .replace(/QK\^T/g, 'QK\u1D40')
      .replace(/<=/g, '\u2264')
      .replace(/>=/g, '\u2265')
      .replace(/->/g, '\u2192')
      .replace(/(^|[^A-Za-z0-9_])Inf(?=$|[^A-Za-z0-9_])/g, '$1\u221E')
      .replace(/(\d)\s+x\s+(\d)/g, '$1 \u00D7 $2')
      .replace(/([A-Za-z0-9_])\s*\*\s*(N_q|G|H_I)(?=$|[^A-Za-z0-9_])/g, '$1\u00B7$2')
      .replace(/(N_q)\s*\*\s*([A-Za-z0-9_])/g, '$1\u00B7$2')
      .replace(/(^|[\d\s(])us(?=$|[^A-Za-z0-9_])/g, '$1\u03BCs')
      .replace(/(^|[^A-Za-z0-9_])alpha(?=$|[^A-Za-z0-9_])/g, '$1\u03B1')
      .replace(/(^|[^A-Za-z0-9_])beta(?=$|[^A-Za-z0-9_])/g, '$1\u03B2')
      .replace(/(^|[^A-Za-z0-9_])eta(?=$|[^A-Za-z0-9_])/g, '$1\u03B7')
      .replace(/(^|[^A-Za-z0-9_])rho(?=$|[^A-Za-z0-9_])/g, '$1\u03C1');
  }

  function svgSub(str) {
    var s = escXml(svgMath(str));
    if (!s) return '';
    var subOpen = '<tspan dy="2.2" font-size="74%">';
    var subClose = '</tspan><tspan dy="-2.2">&#8203;</tspan>';
    var supStar = '<tspan dy="-2.6" font-size="76%">*</tspan><tspan dy="2.6">&#8203;</tspan>';
    s = s.replace(/(^|[^A-Za-z0-9_])G_bwd\*/g,
      '$1G' + subOpen + 'bwd</tspan><tspan dy="-4.8" font-size="76%">*</tspan><tspan dy="2.6">&#8203;</tspan>');
    s = s.replace(/(^|[^A-Za-z0-9_])(M_MMA|O_buf|R_hide|R_step|N_hide|N_lo|N_hi|B_max|G_local|G_loc|G_bwd|H_kv|H_q|H_I|d_k|d_v|d_R|d_I|B_k|B_r|B_c|N_q|N_c|c_p|R_HW)(?=$|[^A-Za-z0-9_])/g,
      function (_, pre, tok) {
        var idx = tok.indexOf('_');
        return pre + tok.slice(0, idx) + subOpen + tok.slice(idx + 1) + subClose;
      });
    s = s.replace(/(^|[^A-Za-z0-9_])Log2(?=$|[^A-Za-z0-9_])/g, '$1Log' + subOpen + '2' + subClose);
    s = s.replace(/(^|[^A-Za-z0-9_])([IGN])\*/g, '$1$2' + supStar);
    s = s.replace(/\)\*/g, ')' + supStar);
    return s;
  }

  function renderPillBadge(x, y, text, colorVar, alignRight) {
    var label = String(text || '');
    var estW = Math.max(44, estimateTextWidth(svgMath(label), 9.5) + 16);
    var bx = alignRight ? (x - estW) : x;
    var h = 18;
    var out = '';
    out += '<g>';
    out += '<rect x="' + fx(bx) + '" y="' + fx(y) + '" width="' + fx(estW) + '" height="' + h +
      '" rx="9" fill="' + colorVar + '" fill-opacity="0.14" stroke="' + colorVar +
      '" stroke-opacity="0.55" stroke-width="1" />';
    out += '<text x="' + fx(bx + estW / 2) + '" y="' + fx(y + 12.5) +
      '" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" font-weight="700" fill="' +
      colorVar + '">' + svgSub(label) + '</text>';
    out += '</g>';
    return { svg: out, width: estW };
  }

  function getLogTicks(minVal, maxVal) {
    var loExp = Math.floor(safeLog10(minVal));
    var hiExp = Math.ceil(safeLog10(maxVal));
    var mults = (hiExp - loExp > 4) ? [1] : [1, 2, 5];
    var ticks = [];
    for (var e = loExp; e <= hiExp; e++) {
      var base = Math.pow(10, e);
      for (var m = 0; m < mults.length; m++) {
        var v = base * mults[m];
        if (v >= minVal * 0.999 && v <= maxVal * 1.001) {
          ticks.push(v);
        }
      }
    }
    if (ticks.length < 2) {
      ticks = [minVal, maxVal];
    }
    return ticks;
  }

  function resolveTooltipEl(tooltipEl) {
    if (tooltipEl) return tooltipEl;
    if (typeof document !== 'undefined' && typeof document.getElementById === 'function') {
      return document.getElementById('svg-tooltip');
    }
    return null;
  }

  function bindTooltips(container, tooltipEl) {
    if (!container || typeof container.querySelectorAll !== 'function') return;
    var tt = resolveTooltipEl(tooltipEl);
    if (!tt) return;

    var targets = container.querySelectorAll('.svg-hover-target');
    if (!targets || !targets.length) return;

    function positionTooltip(evt) {
      var vw = (typeof window !== 'undefined' && window.innerWidth) ? window.innerWidth : 1280;
      var vh = (typeof window !== 'undefined' && window.innerHeight) ? window.innerHeight : 800;
      var tw = tt.offsetWidth || 260;
      var th = tt.offsetHeight || 120;
      var cx = safeNum(evt && evt.clientX, 0);
      var cy = safeNum(evt && evt.clientY, 0);
      var left = cx + 14;
      var top = cy + 14;
      if (left + tw > vw - 12) {
        left = Math.max(12, cx - tw - 14);
      }
      if (top + th > vh - 12) {
        top = Math.max(12, cy - th - 14);
      }
      if (tt.style) {
        tt.style.left = Math.round(left) + 'px';
        tt.style.top = Math.round(top) + 'px';
      }
    }

    function showTooltip(el, evt) {
      var title = el.getAttribute('data-tt-title') || '';
      var rawRows = el.getAttribute('data-tt-rows') || '[]';
      var rows = [];
      try {
        rows = JSON.parse(rawRows);
      } catch (e) {
        rows = [];
      }
      function renderTtMath(val) {
        var s = String(val === undefined || val === null ? '' : val);
        if (ns.Latex && typeof ns.Latex.renderProse === 'function') {
          return ns.Latex.renderProse(s);
        }
        return escXml(s);
      }
      var html = '<div class="tt-title">' + renderTtMath(title) + '</div>';
      for (var i = 0; i < rows.length; i++) {
        html += '<div class="tt-row"><span>' + renderTtMath(rows[i][0]) + '</span><strong>' +
          renderTtMath(rows[i][1]) + '</strong></div>';
      }
      tt.innerHTML = html;
      if (tt.classList && typeof tt.classList.add === 'function') {
        tt.classList.add('visible');
      }
      if (typeof tt.setAttribute === 'function') {
        tt.setAttribute('aria-hidden', 'false');
      }
      positionTooltip(evt);
    }

    function hideTooltip() {
      if (tt.classList && typeof tt.classList.remove === 'function') {
        tt.classList.remove('visible');
      }
      if (typeof tt.setAttribute === 'function') {
        tt.setAttribute('aria-hidden', 'true');
      }
    }

    for (var i = 0; i < targets.length; i++) {
      (function (el) {
        if (typeof el.addEventListener !== 'function') return;
        el.addEventListener('mouseenter', function (evt) { showTooltip(el, evt); });
        el.addEventListener('mousemove', function (evt) { positionTooltip(evt); });
        el.addEventListener('mouseleave', hideTooltip);
      })(targets[i]);
    }
  }

  // ===========================================================================
  // 1. renderRoofline(container, result, hwMatrix, tooltipEl)
  // ===========================================================================
  function renderRoofline(container, result, hwMatrix, tooltipEl) {
    if (!container || !result) return;

    var cfg = result.cfg || {};
    var hw = result.hw || {};
    var meta = result.meta || {};
    var dec = result.fwd_decode || {};
    var pre = result.fwd_prefill || {};
    var bwd = result.bwd_train || {};
    var idx = result.indexer || {};

    var W = 920;
    var H = 430;
    var padL = 68;
    var padR = 140;
    var padT = 50;
    var padB = 50;
    var plotW = W - padL - padR;
    var plotH = H - padT - padB;

    var peakFwd = safePos(meta.peak_fwd_tflops, safePos(hw.bf16_tflops, 500));
    var peakBwd = safePos(meta.peak_bwd_tflops, peakFwd);
    var bwGbs = safePos(hw.bw_gbs, 3350);

    // Gather up to 5 key reference chips BEFORE computing axis bounds so no ref curve clips
    var refIds = ['b300_sxm', 'h800_sxm', 'rtx_pro_6000_bw', 'h20_sxm', 'l4_pcie', 'b200_sxm'];
    var sourceList = (Array.isArray(hwMatrix) && hwMatrix.length > 0)
      ? hwMatrix
      : ((ns.PRESETS && ns.PRESETS.HARDWARE_PRESETS) ? ns.PRESETS.HARDWARE_PRESETS : []);
    var refMeta = [];
    for (var ri = 0; ri < refIds.length && refMeta.length < 5; ri++) {
      var targetId = refIds[ri];
      if (targetId === hw.id) continue;
      for (var si = 0; si < sourceList.length; si++) {
        var row = sourceList[si];
        var chip = row && row.hw ? row.hw : row;
        if (!chip || chip.id !== targetId) continue;
        var chipPeak = safePos(
          (row && row.meta && row.meta.peak_fwd_tflops) ||
          ((String(cfg.fwd_prec || 'FP8').toUpperCase() === 'FP4' && chip.native_fp4 && chip.fp4_tflops > 0) ? chip.fp4_tflops :
            ((String(cfg.fwd_prec || 'FP8').toUpperCase() !== 'BF16' && chip.native_fp8 && chip.fp8_tflops > 0) ? chip.fp8_tflops : chip.bf16_tflops)),
          chip.bf16_tflops
        );
        var chipPrec = (row && row.meta && row.meta.effective_fwd_prec)
          ? row.meta.effective_fwd_prec
          : (chipPeak === chip.fp4_tflops && chip.native_fp4 ? 'FP4' : (chipPeak === chip.fp8_tflops && chip.native_fp8 ? 'FP8' : 'BF16'));
        var chipBw = safePos(chip.bw_gbs, 1000);
        refMeta.push({
          id: chip.id,
          name: chip.short_name || chip.name,
          fullName: chip.name || chip.short_name,
          bw: chipBw,
          peak: chipPeak,
          prec: chipPrec,
          ridge: (chipPeak * 1000.0) / chipBw
        });
        break;
      }
    }

    var maxPeak = Math.max(peakFwd, peakBwd);
    var maxRidge = Math.max((peakFwd * 1000.0) / bwGbs, (peakBwd * 1000.0) / bwGbs);
    for (var rmi = 0; rmi < refMeta.length; rmi++) {
      if (refMeta[rmi].peak > maxPeak) maxPeak = refMeta[rmi].peak;
      if (refMeta[rmi].ridge > maxRidge) maxRidge = refMeta[rmi].ridge;
    }

    var aiMin = 0.5;
    var aiMax = 3000;
    if (maxRidge > 9000) {
      aiMax = Math.ceil((maxRidge * 1.2) / 5000) * 5000;
    } else if (maxRidge > 4500) {
      aiMax = 10000;
    } else if (maxRidge > 2600) {
      aiMax = 5000;
    }

    var yMin = 1;
    var yMax = 6000;
    if (maxPeak > 45000) {
      yMax = Math.ceil((maxPeak * 1.25) / 10000) * 10000;
    } else if (maxPeak > 24000) {
      yMax = 50000;
    } else if (maxPeak > 16000) {
      yMax = 30000;
    } else if (maxPeak > 9200) {
      yMax = 20000;
    } else if (maxPeak > 5400) {
      yMax = 10000;
    }

    var logXMin = safeLog10(aiMin);
    var logXMax = safeLog10(aiMax);
    var logYMin = safeLog10(yMin);
    var logYMax = safeLog10(yMax);

    function xOf(ai) {
      var clamped = clamp(safePos(ai, aiMin), aiMin, aiMax);
      return padL + ((safeLog10(clamped) - logXMin) / (logXMax - logXMin)) * plotW;
    }

    function yOf(tf) {
      var clamped = clamp(safePos(tf, yMin), yMin, yMax);
      return padT + plotH - ((safeLog10(clamped) - logYMin) / (logYMax - logYMin)) * plotH;
    }

    function buildRooflineCoords(bw, peak) {
      var safeBw = safePos(bw, 1000);
      var safePeak = safePos(peak, 100);
      var ridge = (safePeak * 1000.0) / safeBw;
      var pts = [];

      var yAtMin = (safeBw / 1000.0) * aiMin;
      var startAi = aiMin;
      var startY = Math.min(safePeak, yAtMin);
      if (startY < yMin) {
        startAi = clamp((yMin * 1000.0) / safeBw, aiMin, aiMax);
        startY = Math.min(safePeak, (safeBw / 1000.0) * startAi);
      }
      pts.push({ x: xOf(startAi), y: yOf(startY), ai: startAi, tf: startY });

      if (ridge > startAi && ridge < aiMax) {
        pts.push({ x: xOf(ridge), y: yOf(safePeak), ai: ridge, tf: safePeak });
      }
      var endY = Math.min(safePeak, (safeBw / 1000.0) * aiMax);
      pts.push({ x: xOf(aiMax), y: yOf(endY), ai: aiMax, tf: endY });

      var d = 'M ' + fx(pts[0].x) + ' ' + fx(pts[0].y);
      for (var i = 1; i < pts.length; i++) {
        d += ' L ' + fx(pts[i].x) + ' ' + fx(pts[i].y);
      }
      return {
        d: d,
        pts: pts,
        ridge: ridge,
        kneeX: xOf(ridge),
        kneeY: yOf(safePeak),
        endY: pts[pts.length - 1].y
      };
    }

    var refCurves = [];
    for (var rcIdx = 0; rcIdx < refMeta.length; rcIdx++) {
      var rm = refMeta[rcIdx];
      refCurves.push({
        id: rm.id,
        name: rm.name,
        fullName: rm.fullName,
        bw: rm.bw,
        peak: rm.peak,
        prec: rm.prec,
        curve: buildRooflineCoords(rm.bw, rm.peak)
      });
    }

    var activeFwd = buildRooflineCoords(bwGbs, peakFwd);
    var showBwdCurve = Math.abs(peakBwd - peakFwd) / Math.max(1, peakFwd) > 0.02;
    var activeBwd = showBwdCurve ? buildRooflineCoords(bwGbs, peakBwd) : null;

    var svg = [];
    svg.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
      '" role="img" aria-label="多芯片 Log-Log Roofline 模型图">');
    svg.push('<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="var(--chart-bg)" />');

    // Top inline legend bar (dynamic spacing via estimateTextWidth)
    svg.push('<g font-family="var(--font-sans)" font-size="10.5">');
    var activeFwdLegText = (hw.short_name || 'GPU') + ' Fwd (' + (meta.effective_fwd_prec || 'FP8') + ')';
    svg.push('<line x1="' + padL + '" y1="22" x2="' + (padL + 18) + '" y2="22" stroke="var(--chart-c1)" stroke-width="2.8" />');
    svg.push('<text x="' + (padL + 24) + '" y="26" fill="var(--chart-text)" font-weight="600">' +
      escXml(activeFwdLegText) + '</text>');

    var legX = padL + 24 + estimateTextWidth(activeFwdLegText, 10.5) + 16;
    if (showBwdCurve) {
      var activeBwdLegText = 'Bwd (' + (meta.effective_bwd_prec || 'BF16') + ')';
      svg.push('<line x1="' + fx(legX) + '" y1="22" x2="' + fx(legX + 18) + '" y2="22" stroke="var(--chart-c3)" stroke-width="2" stroke-dasharray="5,3" />');
      svg.push('<text x="' + fx(legX + 24) + '" y="26" fill="var(--chart-muted)">' +
        escXml(activeBwdLegText) + '</text>');
      legX += 24 + estimateTextWidth(activeBwdLegText, 10.5) + 14;
    }
    var refLegText = '参考芯片';
    svg.push('<line x1="' + fx(legX) + '" y1="22" x2="' + fx(legX + 16) + '" y2="22" stroke="var(--chart-axis)" stroke-width="1.3" stroke-opacity="0.65" />');
    svg.push('<text x="' + fx(legX + 22) + '" y="26" fill="var(--chart-muted)">' + escXml(refLegText) + '</text>');
    legX += 22 + estimateTextWidth(refLegText, 10.5) + 16;

    // Operating point legend dots
    var opLegend = [
      { label: 'Decode Main', color: 'var(--chart-c1)' },
      { label: 'Decode Idx', color: 'var(--chart-c4)' },
      { label: 'Prefill Main', color: 'var(--chart-c5)' },
      { label: 'Train Bwd', color: 'var(--chart-c3)' }
    ];
    for (var li = 0; li < opLegend.length; li++) {
      svg.push('<circle cx="' + fx(legX + 5) + '" cy="22" r="4" fill="' + opLegend[li].color + '" />');
      svg.push('<text x="' + fx(legX + 13) + '" y="26" fill="var(--chart-muted)">' + escXml(opLegend[li].label) + '</text>');
      legX += 13 + estimateTextWidth(opLegend[li].label, 10.5) + 14;
    }
    svg.push('</g>');

    // Plot surface
    svg.push('<rect x="' + padL + '" y="' + padT + '" width="' + plotW + '" height="' + plotH +
      '" rx="4" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');

    // X grid & ticks
    var xTicks = (aiMax >= 5000)
      ? [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
      : [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 3000];
    if (aiMax >= 10000) xTicks.push(10000);
    if (aiMax > 10000) xTicks.push(aiMax);
    for (var xi = 0; xi < xTicks.length; xi++) {
      var xv = xTicks[xi];
      if (xv > aiMax) continue;
      var xp = xOf(xv);
      var isMajorX = (xv === 1 || xv === 10 || xv === 100 || xv === 1000 || xv === 10000);
      svg.push('<line x1="' + fx(xp) + '" y1="' + padT + '" x2="' + fx(xp) + '" y2="' + (padT + plotH) +
        '" stroke="var(--chart-grid)" stroke-width="' + (isMajorX ? '1.1' : '0.7') + '" ' +
        (isMajorX ? '' : 'stroke-dasharray="2,3" ') + '/>');
      svg.push('<text x="' + fx(xp) + '" y="' + (padT + plotH + 16) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--chart-muted)">' +
        escXml(fmtTick(xv)) + '</text>');
    }

    // Y grid & ticks
    var yTicks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
    if (yMax >= 10000) yTicks.push(10000);
    if (yMax >= 20000) yTicks.push(20000);
    if (yMax >= 30000) yTicks.push(30000);
    if (yMax >= 50000) yTicks.push(50000);
    if (yMax >= 100000) yTicks.push(100000);
    if (yMax >= 200000) yTicks.push(200000);
    for (var yi = 0; yi < yTicks.length; yi++) {
      var yv = yTicks[yi];
      if (yv > yMax) continue;
      var yp = yOf(yv);
      var isMajorY = (yv === 1 || yv === 10 || yv === 100 || yv === 1000 || yv === 10000 || yv === 100000);
      svg.push('<line x1="' + padL + '" y1="' + fx(yp) + '" x2="' + (padL + plotW) + '" y2="' + fx(yp) +
        '" stroke="var(--chart-grid)" stroke-width="' + (isMajorY ? '1.1' : '0.7') + '" ' +
        (isMajorY ? '' : 'stroke-dasharray="2,3" ') + '/>');
      svg.push('<text x="' + (padL - 8) + '" y="' + fx(yp + 3.5) +
        '" text-anchor="end" font-family="var(--font-mono)" font-size="10" fill="var(--chart-muted)">' +
        escXml(fmtTick(yv)) + '</text>');
    }

    // Region annotations inside plot
    svg.push('<text x="' + (padL + 12) + '" y="' + (padT + plotH - 12) +
      '" font-family="var(--font-sans)" font-size="10" font-weight="600" fill="var(--chart-muted)" fill-opacity="0.72">' +
      escXml('Memory-Bound (带宽受限区)') + '</text>');
    svg.push('<text x="' + (padL + plotW - 12) + '" y="' + (padT + plotH - 12) +
      '" text-anchor="end" font-family="var(--font-sans)" font-size="10" font-weight="600" fill="var(--chart-muted)" fill-opacity="0.72">' +
      escXml('Compute-Bound (算力受限区)') + '</text>');

    // Reference chip curves (muted)
    var rightLabels = [];
    for (var rci = 0; rci < refCurves.length; rci++) {
      var rc = refCurves[rci];
      svg.push('<path d="' + rc.curve.d + '" fill="none" stroke="var(--chart-axis)" stroke-width="1.25" stroke-opacity="0.45" />');
      rightLabels.push({
        y: rc.curve.endY,
        text: rc.name + ' ' + fmtCompact(rc.peak) + ' TF',
        color: 'var(--chart-muted)',
        bold: false,
        tt: ttAttrs(rc.fullName + ' (' + rc.prec + ')', [
          ['HBM 带宽', fmtCompact(rc.bw) + ' GB/s'],
          ['峰值算力', fmtCompact(rc.peak) + ' TFLOPS'],
          ['Roofline 拐点 I*', fmtCompact(rc.curve.ridge) + ' FLOPs/B']
        ])
      });
    }

    // Active GPU shaded area + bold Fwd Roofline
    var areaPts = activeFwd.d + ' L ' + fx(padL + plotW) + ' ' + fx(padT + plotH) +
      ' L ' + fx(activeFwd.pts[0].x) + ' ' + fx(padT + plotH) + ' Z';
    svg.push('<path d="' + areaPts + '" fill="var(--chart-c1)" fill-opacity="0.07" />');
    svg.push('<path d="' + activeFwd.d + '" fill="none" stroke="var(--chart-c1)" stroke-width="2.8" stroke-linejoin="round" />');

    // Active Bwd Roofline (dashed)
    if (activeBwd) {
      svg.push('<path d="' + activeBwd.d + '" fill="none" stroke="var(--chart-c3)" stroke-width="2" stroke-dasharray="6,4" stroke-linejoin="round" />');
      if (activeBwd.ridge >= aiMin && activeBwd.ridge <= aiMax) {
        svg.push('<circle cx="' + fx(activeBwd.kneeX) + '" cy="' + fx(activeBwd.kneeY) +
          '" r="3.8" fill="var(--chart-bg)" stroke="var(--chart-c3)" stroke-width="2" />');
      }
      rightLabels.push({
        y: activeBwd.endY,
        text: 'Bwd ' + (meta.effective_bwd_prec || 'BF16') + ' ' + fmtCompact(peakBwd),
        color: 'var(--chart-c3)',
        bold: true,
        tt: ''
      });
    }

    // Active Fwd right-edge label
    rightLabels.push({
      y: activeFwd.endY,
      text: (hw.short_name || 'GPU') + ' ' + fmtCompact(peakFwd) + ' TF',
      color: 'var(--chart-c1)',
      bold: true,
      tt: ''
    });

    // De-conflict right-gutter labels vertically
    rightLabels.sort(function (a, b) { return a.y - b.y; });
    for (var rli = 0; rli < rightLabels.length; rli++) {
      var minY = (rli === 0) ? (padT + 8) : (rightLabels[rli - 1].placedY + 14);
      rightLabels[rli].placedY = Math.max(minY, rightLabels[rli].y);
    }
    for (var rlj = rightLabels.length - 1; rlj >= 0; rlj--) {
      var maxY = (rlj === rightLabels.length - 1) ? (padT + plotH - 4) : (rightLabels[rlj + 1].placedY - 14);
      if (rightLabels[rlj].placedY > maxY) rightLabels[rlj].placedY = maxY;
    }
    for (var rlk = 0; rlk < rightLabels.length; rlk++) {
      var rl = rightLabels[rlk];
      svg.push('<line x1="' + (padL + plotW + 1) + '" y1="' + fx(rl.y) + '" x2="' + (padL + plotW + 7) +
        '" y2="' + fx(rl.placedY) + '" stroke="' + rl.color + '" stroke-width="0.9" stroke-opacity="0.55" />');
      svg.push('<text x="' + (padL + plotW + 10) + '" y="' + fx(rl.placedY + 3.5) +
        '" font-family="var(--font-mono)" font-size="' + (rl.bold ? '10' : '9.2') +
        '" font-weight="' + (rl.bold ? '700' : '500') + '" fill="' + rl.color + '"' + rl.tt + '>' +
        escXml(rl.text) + '</text>');
    }

    // Active Fwd Ridge Knee drop-line & marker
    if (activeFwd.ridge >= aiMin && activeFwd.ridge <= aiMax) {
      svg.push('<line x1="' + fx(activeFwd.kneeX) + '" y1="' + fx(activeFwd.kneeY) + '" x2="' + fx(activeFwd.kneeX) +
        '" y2="' + (padT + plotH) + '" stroke="var(--chart-c1)" stroke-width="1.2" stroke-dasharray="3,3" stroke-opacity="0.6" />');
      svg.push('<rect x="' + fx(clamp(activeFwd.kneeX - 36, padL + 2, padL + plotW - 74)) +
        '" y="' + (padT + plotH - 18) + '" width="72" height="15" rx="3" fill="var(--chart-bg)" stroke="var(--chart-c1)" stroke-opacity="0.45" stroke-width="1" />');
      svg.push('<text x="' + fx(clamp(activeFwd.kneeX, padL + 38, padL + plotW - 38)) +
        '" y="' + (padT + plotH - 7.5) + '" text-anchor="middle" font-family="var(--font-mono)" font-size="9" font-weight="700" fill="var(--chart-c1)">' +
        svgSub('I*=' + fmtCompact(activeFwd.ridge)) + '</text>');
      svg.push('<circle cx="' + fx(activeFwd.kneeX) + '" cy="' + fx(activeFwd.kneeY) +
        '" r="5" fill="var(--chart-bg)" stroke="var(--chart-c1)" stroke-width="2.4"' +
        ttAttrs((hw.name || 'GPU') + ' Fwd Ridge Knee', [
          ['有效精度', String(meta.effective_fwd_prec || 'FP8')],
          ['峰值算力', fmtCompact(peakFwd) + ' TFLOPS'],
          ['HBM 带宽', fmtCompact(bwGbs) + ' GB/s'],
          ['拐点 I*', fmtCompact(activeFwd.ridge) + ' FLOPs/B']
        ]) + ' />');
    }

    // SFU Cap Horizontal Annotation (if sfu_util_cap < 1.0)
    var sfuCap = safeNum(dec.sfu_util_cap, 1.0);
    if (sfuCap < 0.999) {
      var pSfu = safePos(dec.p_sfu_tflops, peakFwd * sfuCap);
      var sfuY = yOf(pSfu);
      var sfuStartAi = clamp((pSfu * 1000.0) / bwGbs, aiMin, aiMax);
      var sfuX1 = xOf(sfuStartAi);
      svg.push('<line x1="' + fx(sfuX1) + '" y1="' + fx(sfuY) + '" x2="' + (padL + plotW) + '" y2="' + fx(sfuY) +
        '" stroke="var(--color-warn)" stroke-width="1.6" stroke-dasharray="5,3" />');
      svg.push('<rect x="' + fx(padL + plotW - 188) + '" y="' + fx(clamp(sfuY - 17, padT + 4, padT + plotH - 20)) +
        '" width="182" height="15" rx="3" fill="var(--chart-bg)" fill-opacity="0.92" stroke="var(--color-warn)" stroke-opacity="0.5" stroke-width="0.9" />');
      svg.push('<text x="' + fx(padL + plotW - 97) + '" y="' + fx(clamp(sfuY - 6.5, padT + 14.5, padT + plotH - 9.5)) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="9" font-weight="700" fill="var(--color-warn)">' +
        escXml('SFU 墙上限: ' + fmtNum(sfuCap * 100, 1) + '% (' + fmtCompact(pSfu) + ' TF)') + '</text>');
    }

    // Build Operating Points
    var opPoints = [];

    // 1. Fwd Decode Main
    var decAi = safePos(dec.ai_exact, 1);
    var decTf = safePos(dec.attainable_tflops, 1);
    opPoints.push({
      id: 'dec_main',
      label: 'Fwd Decode Main',
      shortVal: 'AI=' + fmtCompact(decAi) + ' | ' + fmtCompact(decTf) + ' TF',
      x: xOf(decAi),
      y: yOf(decTf),
      color: 'var(--chart-c1)',
      shape: 'circle',
      tt: ttAttrs('Fwd Decode Main (' + (dec.bottleneck || 'BW') + ')', [
        ['精确 AI', fmtCompact(decAi) + ' FLOPs/B'],
        ['渐近 AI', fmtCompact(dec.ai_asym) + ' FLOPs/B'],
        ['可达算力', fmtCompact(decTf) + ' TFLOPS (' + fmtNum(dec.peak_util_pct, 1) + '%)'],
        ['MMA Tile 利用率', fmtNum(safeNum(dec.mma_util, 1) * 100, 1) + '%'],
        ['SFU 软顶上限', fmtNum(sfuCap * 100, 1) + '%'],
        ['单层主干耗时', fmtCompact(safeNum(dec.t_main_layer_ms, 0) * 1000) + ' us']
      ])
    });

    // 2. Fwd Decode Indexer (if active)
    if (idx.active && safeNum(idx.idx_decode_ai, 0) > 0 && safeNum(dec.t_idx_layer_ms, 0) > 0) {
      var idxAi = safePos(idx.idx_decode_ai, 1);
      var idxTfRaw = (safePos(cfg.B, 1) * safePos(dec.flops_idx_layer, 1)) / (safePos(dec.t_idx_layer_ms, 1) * 1e9);
      var idxTf = clamp(safePos(idxTfRaw, 1), yMin, yMax);
      opPoints.push({
        id: 'dec_idx',
        label: 'Fwd Decode Indexer',
        shortVal: 'AI=' + fmtCompact(idxAi) + ' | ' + fmtCompact(idxTf) + ' TF',
        x: xOf(idxAi),
        y: yOf(idxTf),
        color: 'var(--chart-c4)',
        shape: 'diamond',
        tt: ttAttrs('Fwd Decode Indexer (' + (dec.idx_bottleneck || 'BW') + ')', [
          ['索引器 AI', fmtCompact(idxAi) + ' FLOPs/B'],
          ['可达算力', fmtCompact(idxTf) + ' TFLOPS'],
          ['索引 MMA 利用率', fmtNum(safeNum(idx.idx_mma_util, 1) * 100, 1) + '%'],
          ['Decode 带宽占比', fmtNum(safeNum(idx.idx_bw_share_decode_pct, 0), 1) + '%'],
          ['单层索引耗时', fmtCompact(safeNum(dec.t_idx_layer_ms, 0) * 1000) + ' us']
        ])
      });
    }

    // 3. Fwd Prefill Main
    var preAi = safePos(pre.ai_main, 100);
    var preSfuCap = safeNum(pre.sfu_cap, 1.0);
    var preCompCapTf = peakFwd * preSfuCap;
    var preBwCapTf = (bwGbs / 1000.0) * preAi;
    var preTf = Math.min(preCompCapTf, preBwCapTf);
    preTf = safePos(preTf, 1);
    var preBot = pre.bottleneck;
    if (!preBot) {
      preBot = (preBwCapTf < preCompCapTf - 1e-6) ? 'BW' : ((preSfuCap < 0.999) ? 'SFU' : 'COMP');
    }
    var preMainEffMs = safeNum(pre.t_main_eff_ms, safeNum(pre.t_main_ms, 0));
    var preTotalEffMs = safeNum(pre.t_total_eff_ms, safeNum(pre.t_total_ms, 0));
    var preCompLowerMs = safeNum(pre.t_comp_lower_ms, safeNum(pre.t_total_ms, 0));
    var prePfStr = fmtCompact(pre.pflops_main) + ' / ' + fmtCompact(pre.pflops_total);
    if (safePos(cfg.B, 1) > 1 && safeNum(pre.pflops_req_total, 0) > 0) {
      prePfStr += ' (单请求 ' + fmtCompact(pre.pflops_req_total) + ')';
    }
    opPoints.push({
      id: 'pre_main',
      label: 'Fwd Prefill (' + preBot + ')',
      shortVal: 'AI=' + fmtCompact(preAi) + ' | ' + fmtCompact(preTf) + ' TF',
      x: xOf(preAi),
      y: yOf(preTf),
      color: 'var(--chart-c5)',
      shape: 'triangle',
      tt: ttAttrs('Fwd Prefill Main (' + preBot + ')', [
        ['Prefill 主干 AI', fmtCompact(preAi) + ' FLOPs/B'],
        ['可达算力 / 瓶颈', fmtCompact(preTf) + ' TFLOPS (' + preBot + ')'],
        ['Roofline 有效耗时', '主干 ' + fmtCompact(preMainEffMs) + ' / 总计 ' + fmtCompact(preTotalEffMs) + ' ms'],
        ['纯算力下界耗时', fmtCompact(preCompLowerMs) + ' ms'],
        ['主干 / 总计 PFLOPs', prePfStr],
        ['较 Dense 理论加速', (typeof pre.speedup_vs_dense_flops === 'number' && isFinite(pre.speedup_vs_dense_flops)) ? (fmtCompact(pre.speedup_vs_dense_flops) + 'x') : 'N/A (空可见集)'],
        ['SFU 软顶上限', fmtNum(preSfuCap * 100, 1) + '%']
      ])
    });

    // 4. Train Bwd (Active Traversal)
    var bwdAi = safePos(bwd.ai_active_total, 10);
    var bwdTf = safePos(bwd.attainable_tflops, 1);
    var bwdTrav = String(bwd.effective_traversal || 'Q-Outer');
    opPoints.push({
      id: 'train_bwd',
      label: 'Train Bwd (' + bwdTrav + ')',
      shortVal: 'AI=' + fmtCompact(bwdAi) + ' | ' + fmtCompact(bwdTf) + ' TF',
      x: xOf(bwdAi),
      y: yOf(bwdTf),
      color: 'var(--chart-c3)',
      shape: 'square',
      tt: ttAttrs('Train Bwd - ' + bwdTrav + ' (' + (bwd.bwd_bottleneck || 'COMP') + ')', [
        ['反向总 AI', fmtCompact(bwdAi) + ' FLOPs/B'],
        ['反向内层 AI', fmtCompact(bwd.ai_active_inner) + ' FLOPs/B'],
        ['可达算力', fmtCompact(bwdTf) + ' TFLOPS'],
        ['片上 SMEM 状态', String(bwd.smem_status || 'PASS')],
        ['反向总耗时', fmtCompact(bwd.t_bwd_total_ms) + ' ms']
      ])
    });

    // Anti-overlap callout box layout solver
    var placedBoxes = [];
    var boxW = 148;
    var boxH = 31;
    var candidateOffsets = [
      { dx: 16, dy: -42 },
      { dx: -16 - boxW, dy: -42 },
      { dx: 16, dy: 14 },
      { dx: -16 - boxW, dy: 14 },
      { dx: -boxW / 2, dy: -48 },
      { dx: -boxW / 2, dy: 18 },
      { dx: 22, dy: -78 },
      { dx: -22 - boxW, dy: -78 },
      { dx: 22, dy: 48 },
      { dx: -22 - boxW, dy: 48 },
      { dx: 18, dy: -112 },
      { dx: -18 - boxW, dy: 82 }
    ];

    function boxesOverlap(a, b) {
      return !(a.x + a.w + 4 < b.x || b.x + b.w + 4 < a.x || a.y + a.h + 4 < b.y || b.y + b.h + 4 < a.y);
    }

    for (var pi = 0; pi < opPoints.length; pi++) {
      var pt = opPoints[pi];
      var bestBox = null;
      var bestScore = Infinity;

      for (var ci = 0; ci < candidateOffsets.length; ci++) {
        var off = candidateOffsets[ci];
        var bx = clamp(pt.x + off.dx, padL + 6, padL + plotW - boxW - 6);
        var by = clamp(pt.y + off.dy, padT + 6, padT + plotH - boxH - 22);
        var cand = { x: bx, y: by, w: boxW, h: boxH };
        var score = 0;
        for (var bi = 0; bi < placedBoxes.length; bi++) {
          if (boxesOverlap(cand, placedBoxes[bi])) score += 10000;
        }
        for (var oi = 0; oi < opPoints.length; oi++) {
          var op = opPoints[oi];
          if (op.x >= cand.x - 10 && op.x <= cand.x + cand.w + 10 &&
              op.y >= cand.y - 10 && op.y <= cand.y + cand.h + 10) {
            score += 2500;
          }
        }
        var cx = cand.x + cand.w / 2;
        var cy = cand.y + cand.h / 2;
        score += Math.hypot(cx - pt.x, cy - pt.y) * 0.5;
        if (score < bestScore) {
          bestScore = score;
          bestBox = cand;
        }
      }
      pt.box = bestBox;
      placedBoxes.push(bestBox);
    }

    // Draw leader lines & callout badges first, then points on top
    for (var di = 0; di < opPoints.length; di++) {
      var dp = opPoints[di];
      var b = dp.box;
      var anchorX = clamp(dp.x, b.x, b.x + b.w);
      var anchorY = clamp(dp.y, b.y, b.y + b.h);
      svg.push('<line x1="' + fx(dp.x) + '" y1="' + fx(dp.y) + '" x2="' + fx(anchorX) + '" y2="' + fx(anchorY) +
        '" stroke="' + dp.color + '" stroke-width="1.2" stroke-opacity="0.75" />');
      svg.push('<g' + dp.tt + '>');
      svg.push('<rect x="' + fx(b.x) + '" y="' + fx(b.y) + '" width="' + b.w + '" height="' + b.h +
        '" rx="5" fill="var(--chart-bg)" fill-opacity="0.94" stroke="' + dp.color +
        '" stroke-opacity="0.65" stroke-width="1.1" />');
      svg.push('<rect x="' + fx(b.x) + '" y="' + fx(b.y) + '" width="3.5" height="' + b.h +
        '" rx="1.5" fill="' + dp.color + '" />');
      svg.push('<text x="' + fx(b.x + 9) + '" y="' + fx(b.y + 12.5) +
        '" font-family="var(--font-sans)" font-size="9.6" font-weight="700" fill="' + dp.color + '">' +
        escXml(dp.label) + '</text>');
      svg.push('<text x="' + fx(b.x + 9) + '" y="' + fx(b.y + 24.5) +
        '" font-family="var(--font-mono)" font-size="9.2" fill="var(--chart-text)">' +
        escXml(dp.shortVal) + '</text>');
      svg.push('</g>');
    }

    // Operating point markers
    for (var mi = 0; mi < opPoints.length; mi++) {
      var mp = opPoints[mi];
      svg.push('<g' + mp.tt + '>');
      svg.push('<circle cx="' + fx(mp.x) + '" cy="' + fx(mp.y) + '" r="11" fill="' + mp.color + '" fill-opacity="0.16" />');
      if (mp.shape === 'diamond') {
        var r = 6.8;
        svg.push('<polygon points="' +
          fx(mp.x) + ',' + fx(mp.y - r) + ' ' +
          fx(mp.x + r) + ',' + fx(mp.y) + ' ' +
          fx(mp.x) + ',' + fx(mp.y + r) + ' ' +
          fx(mp.x - r) + ',' + fx(mp.y) +
          '" fill="' + mp.color + '" stroke="var(--chart-bg)" stroke-width="1.8" />');
      } else if (mp.shape === 'triangle') {
        var tr = 7;
        svg.push('<polygon points="' +
          fx(mp.x) + ',' + fx(mp.y - tr) + ' ' +
          fx(mp.x + tr * 0.9) + ',' + fx(mp.y + tr * 0.72) + ' ' +
          fx(mp.x - tr * 0.9) + ',' + fx(mp.y + tr * 0.72) +
          '" fill="' + mp.color + '" stroke="var(--chart-bg)" stroke-width="1.8" />');
      } else if (mp.shape === 'square') {
        svg.push('<rect x="' + fx(mp.x - 5.5) + '" y="' + fx(mp.y - 5.5) +
          '" width="11" height="11" rx="2" fill="' + mp.color + '" stroke="var(--chart-bg)" stroke-width="1.8" />');
      } else {
        svg.push('<circle cx="' + fx(mp.x) + '" cy="' + fx(mp.y) +
          '" r="6" fill="' + mp.color + '" stroke="var(--chart-bg)" stroke-width="2" />');
      }
      svg.push('</g>');
    }

    // Axis titles
    svg.push('<text x="' + fx(padL + plotW / 2) + '" y="' + (H - 12) +
      '" text-anchor="middle" font-family="var(--font-sans)" font-size="11" font-weight="600" fill="var(--chart-muted)">' +
      escXml('Arithmetic Intensity 算术强度 AI (FLOPs / Byte, Log Scale)') + '</text>');
    svg.push('<text x="18" y="' + fx(padT + plotH / 2) +
      '" text-anchor="middle" transform="rotate(-90 18 ' + fx(padT + plotH / 2) +
      ')" font-family="var(--font-sans)" font-size="11" font-weight="600" fill="var(--chart-muted)">' +
      escXml('Attainable Performance (TFLOPS, Log Scale)') + '</text>');

    svg.push('</svg>');
    container.innerHTML = svg.join('');
    bindTooltips(container, tooltipEl);
  }

  // ===========================================================================
  // 2. renderWallsSmem(container, result, tooltipEl)
  // ===========================================================================
  function renderWallsSmem(container, result, tooltipEl) {
    if (!container || !result) return;

    var cfg = result.cfg || {};
    var hw = result.hw || {};
    var bwd = result.bwd_train || {};
    var smem = bwd.smem || {};
    var smemLow = bwd.smem_low_tile || {};
    var smemLowSingle = bwd.smem_low_single || {};

    var W = 600;
    var H = 330;
    var plotL = 138;
    var plotR = 114;
    var plotW = W - plotL - plotR;
    var plotTop = 58;
    var plotBot = 248;

    var hwSmem = safePos(hw.smem_kib, 228);
    var hwRf = safePos(hw.rf_kib, 256);
    var hwTmem = Math.max(0, safeNum(hw.tmem_kib, 0));
    var hwAccLimit = Math.max(hwRf, hwTmem);
    var useTmemAcc = hwTmem > hwRf;
    var accShort = useTmemAcc ? 'TMEM' : 'RF';
    var lowRef = 100;

    var br = safePos(smem.Br, safePos(cfg.Br, 128));
    var bc = safePos(smem.Bc, safePos(cfg.Bc, 64));
    var dkSmem = safePos(bwd.d_k_smem, safePos(cfg.d_k, 128));
    var dKvEff = safePos(smem.d_kv_eff, dkSmem);
    var hasTma = Boolean(hw.has_tma);
    var tmaKib = hasTma ? safeNum(smem.tma_reduce_kib, 64) : 0;

    // Exact RF breakdown matching engine.js computeSmemFootprint
    var rfQKib = (4 * br * dkSmem) / 1024;
    var rfKvKib = (4 * bc * dKvEff) / 1024;
    var rfPsKib = (4 * br * bc) / 1024;
    var rfConsTotal = safeNum(smem.rf_cons_kib, rfQKib + rfKvKib + rfPsKib);
    var rfTightTotal = safeNum(smem.rf_tight_kib, rfConsTotal);

    var consTotal = safeNum(smem.smem_cons_kib, 0);
    var tightTotal = safeNum(smem.smem_tight_kib, 0);
    var lowConsTotal = safeNum(smemLow.smem_cons_kib, 0);
    var lowTightTotal = safeNum(smemLow.smem_tight_kib, 0);

    var showTmaHatched = hasTma && !cfg.fake_accumulator;
    var maxVal = Math.max(
      hwSmem,
      hwAccLimit,
      lowRef,
      consTotal + (showTmaHatched ? tmaKib : 0),
      rfConsTotal,
      lowConsTotal,
      256
    );
    var xMax = Math.ceil((maxVal * 1.12) / 50) * 50;

    function xOf(kib) {
      return plotL + (clamp(safeNum(kib, 0), 0, xMax) / xMax) * plotW;
    }

    function wOf(kib) {
      return (Math.max(0, safeNum(kib, 0)) / xMax) * plotW;
    }

    var consStatus = String(bwd.smem_status || 'PASS').toUpperCase();
    var tightStatus = (tightTotal > hwSmem) ? 'SPILL' : ((tightTotal > hwSmem - 16) ? 'WARN' : 'PASS');
    var rfStatus = (rfTightTotal > hwAccLimit) ? 'SPILL' : ((rfConsTotal > hwAccLimit) ? 'WARN' : 'PASS');
    var lowStatus = (lowTightTotal <= lowRef) ? 'PASS' : ((safeNum(smemLowSingle.smem_tight_kib, 999) <= lowRef) ? 'WARN' : 'SPILL');

    var rows = [
      {
        label: 'Tile (' + br + ',' + bc + ') 保守',
        sub: cfg.double_buffer ? 'DB SMEM' : 'SB SMEM',
        segs: [
          { name: 'Q + dO', val: safeNum(smem.smem_q_do_kib, 0), color: 'var(--chart-c1)' },
          { name: 'KV Cache', val: safeNum(smem.smem_kv_kib, 0), color: 'var(--chart-c2)' },
          { name: 'P / dS (2x)', val: safeNum(smem.smem_ps_cons_kib, 0), color: 'var(--chart-c4)' }
        ],
        tmaCap: hasTma ? tmaKib : 0,
        tmaActive: showTmaHatched,
        total: consTotal,
        limit: hwSmem,
        status: consStatus,
        tt: ttAttrs('当前 Tile (' + br + ',' + bc + ') 保守 SMEM', [
          ['Q + dO', fmtNum(smem.smem_q_do_kib, 1) + ' KiB'],
          ['KV 缓冲区', fmtNum(smem.smem_kv_kib, 1) + ' KiB'],
          ['P / dS 保守', fmtNum(smem.smem_ps_cons_kib, 1) + ' KiB'],
          ['合计 SMEM', fmtNum(consTotal, 1) + ' KiB / ' + hwSmem + ' KiB'],
          hasTma
            ? ['TMA 归约附加', '+' + fmtNum(tmaKib, 0) + ' KiB (' + (cfg.fake_accumulator ? 'Fake Acc 已绕过' : '需预留') + ')']
            : ['TMA 归约附加', '0 KiB (无硬件 TMA 单元)']
        ])
      },
      {
        label: 'Tile (' + br + ',' + bc + ') 紧凑',
        sub: 'Tight SMEM',
        segs: [
          { name: 'Q + dO', val: safeNum(smem.smem_q_do_kib, 0), color: 'var(--chart-c1)' },
          { name: 'KV Cache', val: safeNum(smem.smem_kv_kib, 0), color: 'var(--chart-c2)' },
          { name: 'P / dS (1x)', val: safeNum(smem.smem_ps_tight_kib, 0), color: 'var(--chart-c4)' }
        ],
        tmaCap: 0,
        tmaActive: false,
        total: tightTotal,
        limit: hwSmem,
        status: tightStatus,
        tt: ttAttrs('当前 Tile (' + br + ',' + bc + ') 紧凑 SMEM', [
          ['Q + dO', fmtNum(smem.smem_q_do_kib, 1) + ' KiB'],
          ['KV 缓冲区', fmtNum(smem.smem_kv_kib, 1) + ' KiB'],
          ['P / dS 紧凑', fmtNum(smem.smem_ps_tight_kib, 1) + ' KiB'],
          ['紧凑 SMEM 合计', fmtNum(tightTotal, 1) + ' KiB / ' + hwSmem + ' KiB'],
          ['紧约束余量', fmtNum(hwSmem - tightTotal, 1) + ' KiB']
        ])
      },
      {
        label: useTmemAcc ? '张量内存 TMEM' : '寄存器文件 RF',
        sub: 'FP32 Acc + P/dS',
        segs: [
          { name: 'dQ/Q Acc', val: rfQKib, color: 'var(--chart-c3)' },
          { name: 'dK/dV Acc', val: rfKvKib, color: 'var(--chart-c2)' },
          { name: 'P/dS ' + accShort, val: rfPsKib, color: 'var(--chart-c4)' }
        ],
        tmaCap: 0,
        tmaActive: false,
        total: rfConsTotal,
        limit: hwAccLimit,
        status: rfStatus,
        tt: ttAttrs('当前 Tile (' + br + ',' + bc + ') ' + (useTmemAcc ? '张量内存 TMEM' : '寄存器 RF'), [
          ['dQ/Q FP32 Acc', fmtNum(rfQKib, 1) + ' KiB'],
          ['dK/dV FP32 Acc', fmtNum(rfKvKib, 1) + ' KiB'],
          ['P/dS 临时累加', fmtNum(rfPsKib, 1) + ' KiB'],
          ['保守 / 紧凑 ' + accShort, fmtNum(rfConsTotal, 1) + ' / ' + fmtNum(rfTightTotal, 1) + ' KiB'],
          ['SM ' + (useTmemAcc ? 'TMEM' : '寄存器') + '上限', hwAccLimit + ' KiB (余量 ' + fmtNum(hwAccLimit - rfConsTotal, 1) + ' KiB)']
        ])
      },
      {
        label: '低端卡 (64,32) DB',
        sub: 'vs 100 KiB 线',
        segs: [
          { name: 'Q + dO', val: safeNum(smemLow.smem_q_do_kib, 0), color: 'var(--chart-c1)' },
          { name: 'KV Cache', val: safeNum(smemLow.smem_kv_kib, 0), color: 'var(--chart-c2)' },
          { name: 'P / dS', val: safeNum(smemLow.smem_ps_tight_kib, 0), color: 'var(--chart-c4)' }
        ],
        tmaCap: 0,
        tmaActive: false,
        total: lowTightTotal,
        limit: lowRef,
        status: lowStatus,
        tt: ttAttrs('低端卡 (64,32) 双缓冲 SMEM', [
          ['Q + dO', fmtNum(smemLow.smem_q_do_kib, 1) + ' KiB'],
          ['KV 双缓冲', fmtNum(smemLow.smem_kv_kib, 1) + ' KiB'],
          ['P / dS 紧凑', fmtNum(smemLow.smem_ps_tight_kib, 1) + ' KiB'],
          ['紧凑 / 保守合计', fmtNum(lowTightTotal, 1) + ' / ' + fmtNum(lowConsTotal, 1) + ' KiB'],
          ['单缓冲降级 (64,32)', fmtNum(smemLowSingle.smem_tight_kib, 1) + ' KiB (vs 100 KiB)']
        ])
      }
    ];

    var svg = [];
    svg.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
      '" role="img" aria-label="片上 SMEM 与寄存器 RF 占用堆叠条形图">');
    svg.push('<defs>');
    svg.push('<pattern id="smem-tma-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">');
    svg.push('<rect width="6" height="6" fill="var(--color-fail)" fill-opacity="0.12" />');
    svg.push('<line x1="0" y1="0" x2="0" y2="6" stroke="var(--color-fail)" stroke-width="1.8" stroke-opacity="0.65" />');
    svg.push('</pattern>');
    svg.push('</defs>');

    svg.push('<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="var(--chart-bg)" />');

    // Top Legend
    var legItems = [
      { label: 'Q+dO / dQ', color: 'var(--chart-c1)', hatch: false },
      { label: 'KV 缓冲', color: 'var(--chart-c2)', hatch: false },
      { label: 'P/dS', color: 'var(--chart-c4)', hatch: false },
      { label: useTmemAcc ? 'TMEM dQ' : 'RF dQ Acc', color: 'var(--chart-c3)', hatch: false }
    ];
    if (hasTma && tmaKib > 0) {
      legItems.push({ label: '+' + Math.round(tmaKib) + 'K TMA', color: 'var(--color-fail)', hatch: true });
    }
    var lx = 14;
    svg.push('<g font-family="var(--font-sans)" font-size="10">');
    for (var li = 0; li < legItems.length; li++) {
      var it = legItems[li];
      svg.push('<rect x="' + fx(lx) + '" y="11" width="11" height="10" rx="2" fill="' +
        (it.hatch ? 'url(#smem-tma-hatch)' : it.color) + '" stroke="' + it.color + '" stroke-width="0.8" />');
      svg.push('<text x="' + fx(lx + 15) + '" y="19.5" fill="var(--chart-muted)">' + escXml(it.label) + '</text>');
      lx += 78;
    }
    svg.push('</g>');

    // Plot surface
    svg.push('<rect x="' + plotL + '" y="' + plotTop + '" width="' + plotW + '" height="' + (plotBot - plotTop) +
      '" rx="4" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');

    // Vertical grid ticks
    var step = xMax <= 300 ? 50 : (xMax <= 600 ? 100 : 150);
    for (var tick = 0; tick <= xMax; tick += step) {
      var tx = xOf(tick);
      svg.push('<line x1="' + fx(tx) + '" y1="' + plotTop + '" x2="' + fx(tx) + '" y2="' + plotBot +
        '" stroke="var(--chart-grid)" stroke-width="0.9" stroke-dasharray="2,3" />');
      svg.push('<text x="' + fx(tx) + '" y="' + (plotBot + 14) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" fill="var(--chart-muted)">' +
        tick + '</text>');
    }
    svg.push('<text x="' + fx(plotL + plotW) + '" y="' + (plotBot + 14) +
      '" text-anchor="end" font-family="var(--font-mono)" font-size="9" fill="var(--chart-muted)">KiB</text>');

    // Bars
    var rowStep = 46;
    var barH = 22;
    for (var ri = 0; ri < rows.length; ri++) {
      var r = rows[ri];
      var ry = plotTop + 13 + ri * rowStep;

      // Left row label
      svg.push('<text x="' + (plotL - 8) + '" y="' + fx(ry + 10) +
        '" text-anchor="end" font-family="var(--font-sans)" font-size="10.5" font-weight="600" fill="var(--chart-text)">' +
        escXml(r.label) + '</text>');
      svg.push('<text x="' + (plotL - 8) + '" y="' + fx(ry + 21) +
        '" text-anchor="end" font-family="var(--font-mono)" font-size="8.8" fill="var(--chart-muted)">' +
        escXml(r.sub) + '</text>');

      // Stacked segments
      svg.push('<g' + r.tt + '>');
      var cursorX = plotL;
      for (var si = 0; si < r.segs.length; si++) {
        var seg = r.segs[si];
        var sw = wOf(seg.val);
        if (sw <= 0.3) continue;
        var drawW = Math.min(sw, plotL + plotW - cursorX);
        if (drawW > 0.3) {
          svg.push('<rect x="' + fx(cursorX) + '" y="' + fx(ry) + '" width="' + fx(drawW) + '" height="' + barH +
            '" rx="2" fill="' + seg.color + '" fill-opacity="0.88" stroke="var(--chart-bg)" stroke-width="0.8" />');
          if (drawW >= 32) {
            svg.push('<text x="' + fx(cursorX + drawW / 2) + '" y="' + fx(ry + 14.5) +
              '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.8" font-weight="700" fill="#ffffff">' +
              Math.round(seg.val) + '</text>');
          }
        }
        cursorX += sw;
      }

      // Optional +TMA Reduce hatched cap on Row 0
      if (r.tmaCap > 0) {
        var tmaW = Math.min(wOf(r.tmaCap), Math.max(0, plotL + plotW - cursorX));
        if (tmaW > 1) {
          if (r.tmaActive) {
            svg.push('<rect x="' + fx(cursorX) + '" y="' + fx(ry) + '" width="' + fx(tmaW) + '" height="' + barH +
              '" rx="2" fill="url(#smem-tma-hatch)" stroke="var(--color-fail)" stroke-width="1.1" stroke-dasharray="3,2" />');
            if (tmaW >= 28) {
              svg.push('<text x="' + fx(cursorX + tmaW / 2) + '" y="' + fx(ry + 14.5) +
                '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.4" font-weight="700" fill="var(--color-fail)">+' +
                Math.round(r.tmaCap) + '</text>');
            }
          } else {
            svg.push('<rect x="' + fx(cursorX) + '" y="' + fx(ry) + '" width="' + fx(tmaW) + '" height="' + barH +
              '" rx="2" fill="none" stroke="var(--color-pass)" stroke-width="1" stroke-dasharray="3,2" stroke-opacity="0.7" />');
          }
        }
      }
      svg.push('</g>');

      // Right readout + PASS / WARN / SPILL pill
      var badgeColor = statusColorVar(r.status);
      svg.push('<text x="' + (plotL + plotW + 8) + '" y="' + fx(ry + 14.5) +
        '" font-family="var(--font-mono)" font-size="10" font-weight="700" fill="var(--chart-text)">' +
        escXml(fmtNum(r.total, 0) + 'K') + '</text>');
      var pill = renderPillBadge(W - 10, ry + 2, r.status, badgeColor, true);
      svg.push(pill.svg);
    }

    // Reference limit lines (100 KiB amber, hw.smem_kib red, max(rf,tmem) purple)
    var refLines = [
      { val: lowRef, label: '100K', color: 'var(--color-warn)', dash: '4,3' },
      { val: hwSmem, label: 'SMEM ' + Math.round(hwSmem) + 'K', color: 'var(--color-fail)', dash: '5,3' },
      { val: hwAccLimit, label: accShort + ' ' + Math.round(hwAccLimit) + 'K', color: 'var(--chart-c3)', dash: '2,3' }
    ];
    refLines.sort(function (a, b) { return a.val - b.val; });
    var prevLabelX = -999;
    var prevRow = 0;
    for (var fli = 0; fli < refLines.length; fli++) {
      var fl = refLines[fli];
      var lxPos = xOf(fl.val);
      svg.push('<line x1="' + fx(lxPos) + '" y1="' + (plotTop - 4) + '" x2="' + fx(lxPos) + '" y2="' + (plotBot + 2) +
        '" stroke="' + fl.color + '" stroke-width="1.6" stroke-dasharray="' + fl.dash + '" />');
      var labelY = plotTop - 8;
      if (Math.abs(lxPos - prevLabelX) < 58 && prevRow === 0) {
        labelY = plotTop - 20;
        prevRow = 1;
      } else {
        prevRow = 0;
      }
      prevLabelX = lxPos;
      svg.push('<text x="' + fx(clamp(lxPos, plotL + 16, plotL + plotW - 16)) + '" y="' + labelY +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="9" font-weight="700" fill="' +
        fl.color + '">' + escXml(fl.label) + '</text>');
    }

    // Bottom Fake Accumulator & Headroom Annotation Card
    var headroom = safeNum(bwd.smem_headroom_kib, hwSmem - consTotal);
    var needsFake = hasTma && Boolean(
      bwd.needs_fake_accumulator !== undefined
        ? bwd.needs_fake_accumulator
        : (consStatus !== 'SPILL' && headroom >= 0 && headroom < tmaKib)
    );
    var bannerColor = 'var(--color-pass)';
    var bannerTag = 'SMEM OK';
    var bannerLine1 = '';
    var bannerLine2 = '';

    if (consStatus === 'SPILL') {
      bannerColor = 'var(--color-fail)';
      bannerTag = 'SMEM SPILL';
      bannerLine1 = 'Tile (' + br + ',' + bc + ') 保守 SMEM ' + fmtNum(consTotal, 0) + ' KiB 溢出 ' +
        hwSmem + ' KiB (缺口 ' + fmtNum(Math.abs(headroom), 0) + ' KiB).';
      if (bwd.smem_non_absorbed) {
        var modeTag = String(cfg.mode || 'MLA');
        var dkTr = Math.round(safePos(cfg.d_k_train, 192));
        var dvTr = Math.round(safePos(cfg.d_v_train, 128));
        bannerLine2 = modeTag + ' 吸收态无法反向: 须退回非吸收 (' + dkTr + '/' + dvTr + ') SMEM = ' +
          fmtNum(bwd.smem_non_absorbed.smem_cons_kib, 0) + ' KiB.';
      } else {
        bannerLine2 = '建议缩减至 (64,32) Tile (' + fmtNum(lowTightTotal, 0) + ' KiB) 或开启 Shared-KV.';
      }
    } else if (needsFake) {
      bannerColor = cfg.fake_accumulator ? 'var(--color-pass)' : 'var(--color-warn)';
      bannerTag = cfg.fake_accumulator ? 'FAKE ACC ON' : 'NEED FAKE ACC';
      bannerLine1 = '余量 ' + (headroom >= 0 ? '+' : '') + fmtNum(headroom, 0) + ' KiB < ' + Math.round(tmaKib) +
        ' KiB TMA: ' + (cfg.fake_accumulator ? '已配 Fake Accumulator 绕过限制.' : '建议启用 Fake Accumulator.');
      bannerLine2 = '低端卡 (64,32) DB SMEM = ' + fmtNum(lowTightTotal, 0) + ' KiB (' +
        (bwd.low_tile_fits_100kib ? '适配 100 KiB 边缘卡' : '超出 100 KiB 需单缓冲') + ').';
    } else {
      var accHeadroom = safeNum(bwd.rf_headroom_kib, hwAccLimit - rfConsTotal);
      if (consStatus === 'WARN') {
        bannerColor = 'var(--color-warn)';
        bannerTag = 'SMEM TIGHT';
        bannerLine1 = hasTma
          ? ('SMEM 余量 ' + (headroom >= 0 ? '+' : '') + fmtNum(headroom, 0) + ' KiB (紧凑模式可行, 余量偏紧).')
          : ('SMEM 余量 ' + (headroom >= 0 ? '+' : '') + fmtNum(headroom, 0) + ' KiB (紧凑可行, 无硬件 TMA 归约开销).');
      } else {
        bannerLine1 = hasTma
          ? ('SMEM 余量 +' + fmtNum(headroom, 0) + ' KiB >= ' + Math.round(tmaKib) + ' KiB TMA 需求, 片上零溢出.')
          : ('SMEM 余量 +' + fmtNum(headroom, 0) + ' KiB (无硬件 TMA 归约开销), 片上零溢出.');
      }
      bannerLine2 = '低端卡 (64,32) DB SMEM = ' + fmtNum(lowTightTotal, 0) + ' KiB | ' + accShort + ' 余量 ' +
        (accHeadroom >= 0 ? '+' : '') + fmtNum(accHeadroom, 0) + ' KiB.';
    }

    svg.push('<rect x="14" y="274" width="' + (W - 28) + '" height="46" rx="6" fill="' + bannerColor +
      '" fill-opacity="0.09" stroke="' + bannerColor + '" stroke-opacity="0.45" stroke-width="1" />');
    var bPill = renderPillBadge(22, 287, bannerTag, bannerColor, false);
    svg.push(bPill.svg);
    var textX = 22 + bPill.width + 10;
    svg.push('<text x="' + fx(textX) + '" y="293" font-family="var(--font-sans)" font-size="10.2" font-weight="600" fill="var(--chart-text)">' +
      svgSub(bannerLine1) + '</text>');
    svg.push('<text x="' + fx(textX) + '" y="309" font-family="var(--font-sans)" font-size="9.5" fill="var(--chart-muted)">' +
      svgSub(bannerLine2) + '</text>');

    svg.push('</svg>');
    container.innerHTML = svg.join('');
    bindTooltips(container, tooltipEl);
  }

  // ===========================================================================
  // 3. renderTileSsd(container, result, tooltipEl)
  // ===========================================================================
  function renderTileSsd(container, result, tooltipEl) {
    if (!container || !result) return;

    var cfg = result.cfg || {};
    var hw = result.hw || {};
    var meta = result.meta || {};
    var dec = result.fwd_decode || {};
    var idx = result.indexer || {};
    var mem = result.memory_storage || {};

    var W = 600;
    var H = 330;

    var mmaM = Math.max(16, Math.round(safePos(hw.mma_m, 128)));
    var gDec = safePos(meta.G_dec, safePos(meta.G, 1));
    var nq = safePos(cfg.N_q, 1);
    var activeRows = Math.round(nq * gDec);
    var numTiles = Math.max(1, Math.ceil(activeRows / mmaM));
    var paddedRows = numTiles * mmaM;
    var mmaUtil = clamp(safeNum(dec.mma_util, activeRows / paddedRows), 0, 1);
    var mmaWastePct = (1 - mmaUtil) * 100;
    var tailActive = activeRows - (numTiles - 1) * mmaM;
    if (tailActive <= 0 && activeRows > 0) tailActive = mmaM;

    var mainStatus = mmaUtil >= 0.999 ? 'pass' : (mmaUtil >= 0.5 ? 'warn' : 'fail');
    var mainColor = statusColorVar(mainStatus);

    var idxActive = Boolean(idx.active);
    var bBatchMma = Math.max(1, Math.round(safePos(cfg.B, 1)));
    var sharedPrefixK = Boolean(cfg.shared_prefix_k);
    var idxRowsIndep = Math.round(nq * safeNum(cfg.H_I, 0));
    var idxRowsShared = Math.round(bBatchMma * nq * safeNum(cfg.H_I, 0));
    var idxPaddedIndep = Math.max(1, Math.ceil(Math.max(1, idxRowsIndep) / mmaM)) * mmaM;
    var idxPaddedShared = Math.max(1, Math.ceil(Math.max(1, idxRowsShared) / mmaM)) * mmaM;
    var idxUtilIndep = idxRowsIndep > 0 ? clamp(idxRowsIndep / idxPaddedIndep, 0, 1) : 0;
    var idxUtilShared = clamp(safeNum(idx.idx_mma_util_shared_k, idxRowsShared > 0 ? (idxRowsShared / idxPaddedShared) : 0), 0, 1);
    var idxUtil = clamp(safeNum(idx.idx_mma_util, sharedPrefixK ? idxUtilShared : idxUtilIndep), 0, 1);
    var idxStatus = idxUtil >= 0.999 ? 'pass' : (idxUtil >= 0.5 ? 'warn' : 'fail');

    var svg = [];
    svg.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
      '" role="img" aria-label="MMA Tile 行填充率与 4 KiB NVMe SSD 物理页对齐图">');
    svg.push('<defs>');
    svg.push('<pattern id="ssd-waste-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">');
    svg.push('<rect width="6" height="6" fill="var(--color-fail)" fill-opacity="0.14" />');
    svg.push('<line x1="0" y1="0" x2="0" y2="6" stroke="var(--color-fail)" stroke-width="1.6" stroke-opacity="0.6" />');
    svg.push('</pattern>');
    svg.push('</defs>');

    svg.push('<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="var(--chart-bg)" />');

    // =========================================================================
    // TOP PANEL: MMA Tile Row Utilization Grid (y: 10..164)
    // =========================================================================
    svg.push('<rect x="12" y="10" width="' + (W - 24) + '" height="154" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="24" y="30" font-family="var(--font-sans)" font-size="11.5" font-weight="700" fill="var(--chart-text)">' +
      svgSub('Tensor Core MMA Tile 行填充率 (M_MMA = ' + mmaM + ')') + '</text>');

    var mainBadge = renderPillBadge(W - 22, 16, 'Main ' + fmtNum(mmaUtil * 100, 1) + '%', mainColor, true);
    svg.push(mainBadge.svg);
    if (idxActive) {
      var idxBadge = renderPillBadge(W - 22 - mainBadge.width - 6, 16,
        'Idx ' + fmtNum(idxUtil * 100, 1) + '%', statusColorVar(idxStatus), true);
      svg.push(idxBadge.svg);
    } else {
      var idxOffBadge = renderPillBadge(W - 22 - mainBadge.width - 6, 16, 'Idx OFF', 'var(--chart-muted)', true);
      svg.push(idxOffBadge.svg);
    }

    // Draw MMA cell matrix (represent tail tile of mmaM rows; cap visual cells at 128)
    var displayCells = Math.min(128, mmaM);
    var cols = 16;
    var gridRows = Math.max(1, Math.ceil(displayCells / cols));
    var scaledActiveCells = Math.round((tailActive / mmaM) * displayCells);

    var gridX = 24;
    var gridY = 44;
    var gridW = 356;
    var gridH = 88;
    var gap = 3;
    var cellW = (gridW - (cols - 1) * gap) / cols;
    var cellH = (gridH - (gridRows - 1) * gap) / gridRows;

    svg.push('<g' + ttAttrs('Main Attention MMA Tile 矩阵', [
      ['硬件 M_MMA 粒度', mmaM + ' rows'],
      ['有效行数 (N_q * G)', activeRows + ' rows'],
      ['末 Tile 有效 / 零填充', tailActive + ' / ' + Math.max(0, mmaM - tailActive) + ' rows'],
      ['实际 Tile 利用率', fmtNum(mmaUtil * 100, 1) + '%'],
      ['零填充算力浪费', fmtNum(mmaWastePct, 1) + '%']
    ]) + '>');

    for (var ci = 0; ci < displayCells; ci++) {
      var rIdx = Math.floor(ci / cols);
      var cIdx = ci % cols;
      var cx = gridX + cIdx * (cellW + gap);
      var cy = gridY + rIdx * (cellH + gap);
      var isAct = ci < scaledActiveCells;
      svg.push('<rect x="' + fx(cx) + '" y="' + fx(cy) + '" width="' + fx(cellW) + '" height="' + fx(cellH) +
        '" rx="2" fill="' + (isAct ? (mmaUtil >= 0.999 ? 'var(--color-pass)' : 'var(--chart-c1)') : 'var(--color-fail)') +
        '" fill-opacity="' + (isAct ? '0.88' : '0.14') +
        '" stroke="' + (isAct ? 'none' : 'var(--color-fail)') + '" stroke-opacity="0.4" stroke-width="0.7" />');
    }
    svg.push('</g>');

    // Right-side summary metrics inside Top Panel
    var infoX = 396;
    svg.push('<text x="' + infoX + '" y="56" font-family="var(--font-sans)" font-size="9.5" fill="var(--chart-muted)">' + svgSub('主干有效行数 (N_q * G)') + '</text>');
    svg.push('<text x="' + (W - 24) + '" y="56" text-anchor="end" font-family="var(--font-mono)" font-size="10.5" font-weight="700" fill="var(--chart-text)">' +
      activeRows + ' / ' + paddedRows + '</text>');

    svg.push('<text x="' + infoX + '" y="76" font-family="var(--font-sans)" font-size="9.5" fill="var(--chart-muted)">零填充浪费</text>');
    svg.push('<text x="' + (W - 24) + '" y="76" text-anchor="end" font-family="var(--font-mono)" font-size="10.5" font-weight="700" fill="' +
      (mmaWastePct > 0.1 ? 'var(--color-fail)' : 'var(--color-pass)') + '">' + fmtNum(mmaWastePct, 1) + '%</text>');

    // Indexer MMA mini bar inside right-side summary
    var idxLabelStr = sharedPrefixK ? '共享K: B*N_q*H_I' : '独立K: N_q*H_I';
    var idxReadoutStr = '未启用';
    if (idxActive) {
      if (sharedPrefixK) {
        idxReadoutStr = idxRowsShared + '/' + idxPaddedShared + ' (' + fmtNum(idxUtil * 100, 1) + '%)';
      } else {
        idxReadoutStr = (bBatchMma > 1 ? (bBatchMma + 'x' + idxRowsIndep) : String(idxRowsIndep)) +
          '/' + idxPaddedIndep + ' (' + fmtNum(idxUtil * 100, 1) + '%)';
      }
    }
    var idxTtRows = sharedPrefixK
      ? [
          ['K 前缀模式', '共享前缀 K (Batch 合批 GEMM)'],
          ['合并有效行 B*N_q*H_I', idxRowsShared + ' / ' + idxPaddedShared + ' rows'],
          ['硬件 M_MMA', mmaM + ' rows'],
          ['Indexer 利用率', fmtNum(idxUtil * 100, 1) + '%'],
          ['独立 K 对照 (N_q*H_I)', idxRowsIndep + '/' + idxPaddedIndep + ' = ' + fmtNum(idxUtilIndep * 100, 1) + '%']
        ]
      : [
          ['K 前缀模式', '独立 K (每请求独立 GEMM)'],
          ['单 GEMM 行数 N_q*H_I', idxRowsIndep + ' / ' + idxPaddedIndep + ' rows (' + bBatchMma + 'x 请求)'],
          ['硬件 M_MMA', mmaM + ' rows'],
          ['当前 Indexer 利用率', fmtNum(idxUtil * 100, 1) + '%'],
          ['共享前缀 K 反事实', idxRowsShared + '/' + idxPaddedShared + ' = ' + fmtNum(idxUtilShared * 100, 1) + '%']
        ];

    svg.push('<text x="' + infoX + '" y="98" font-family="var(--font-sans)" font-size="9.0" fill="var(--chart-muted)">' + svgSub(idxLabelStr) + '</text>');
    svg.push('<text x="' + (W - 24) + '" y="98" text-anchor="end" font-family="var(--font-mono)" font-size="9.3" font-weight="700" fill="' +
      (idxActive ? statusColorVar(idxStatus) : 'var(--chart-muted)') + '">' +
      escXml(idxReadoutStr) + '</text>');

    var miniBarW = W - 24 - infoX;
    svg.push('<g' + (idxActive ? ttAttrs('Indexer MMA Tile 利用率', idxTtRows) : '') + '>');
    svg.push('<rect x="' + infoX + '" y="106" width="' + miniBarW + '" height="10" rx="5" fill="var(--chart-grid)" />');
    if (idxActive) {
      svg.push('<rect x="' + infoX + '" y="106" width="' + fx(miniBarW * idxUtil) + '" height="10" rx="5" fill="' +
        statusColorVar(idxStatus) + '" />');
    }
    svg.push('</g>');

    // Top Panel footer caption
    var nqZeroPad = Math.max(1, Math.round(safePos(dec.nq_zero_pad, mmaM / gcdInt(mmaM, Math.round(gDec)))));
    var mmaFoot = (mmaUtil >= 0.999)
      ? ('主干满载零填充 (' + numTiles + ' 个 M=' + mmaM + ' Tile 100% 有效).')
      : ('存在 ' + fmtNum(mmaWastePct, 1) + '% 零填充浪费: 建议拉高 G 或使 N_q 为 ' + nqZeroPad + ' 的整倍数 (最小 N_q=' + nqZeroPad + ').');
    svg.push('<rect x="24" y="140" width="9" height="9" rx="2" fill="' + (mmaUtil >= 0.999 ? 'var(--color-pass)' : 'var(--chart-c1)') + '" />');
    svg.push('<text x="37" y="148" font-family="var(--font-sans)" font-size="9.3" fill="var(--chart-muted)">有效行</text>');
    svg.push('<rect x="76" y="140" width="9" height="9" rx="2" fill="var(--color-fail)" fill-opacity="0.18" stroke="var(--color-fail)" stroke-width="0.7" />');
    svg.push('<text x="89" y="148" font-family="var(--font-sans)" font-size="9.3" fill="var(--chart-muted)">零填充行</text>');
    svg.push('<text x="148" y="148" font-family="var(--font-sans)" font-size="9.5" fill="var(--chart-text)">' +
      svgSub(mmaFoot) + '</text>');

    // =========================================================================
    // BOTTOM PANEL: 4 KiB NVMe SSD Physical Page Alignment Track (y: 174..322)
    // =========================================================================
    var bkVal = safePos(cfg.B_k, 16);
    var blockBytes = safePos(mem.block_bytes, 4096);
    var recBytes = blockBytes / bkVal;
    var recBytesStr = (Math.abs(recBytes - Math.round(recBytes)) < 0.05) ? String(Math.round(recBytes)) : fmtCompact(recBytes);
    var pages = Math.max(1, Math.round(safePos(mem.ssd_pages_per_block, Math.ceil(blockBytes / 4096))));
    var totalPageBytes = pages * 4096;
    var wasteBytes = Math.max(0, totalPageBytes - blockBytes);
    var raf = safePos(mem.ssd_raf, totalPageBytes / blockBytes);
    var wastePct = clamp(safeNum(mem.ssd_waste_pct, (1 - 1 / raf) * 100), 0, 100);
    var ssdOffloadOn = Boolean(cfg.ssd_offload);
    var fullBytesPerTok = safeNum(mem.bytes_per_tok_model_full, safeNum(mem.bytes_per_tok_model, 9999));
    var isSub1Kb = !ssdOffloadOn && fullBytesPerTok < 1024;
    var bBatch = safePos(cfg.B, 1);
    var fullKvBatchGib = safeNum(mem.kv_gib_full_single, safeNum(mem.kv_gib_single, 0)) * bBatch;
    var resKvBatchGib = safeNum(mem.kv_gib_resident_single, safeNum(mem.kv_gib_single, 0)) * bBatch;
    var isTokenLevelRaf = (bkVal === 1 && raf > 1.5);

    // Decouple SSD-offload state from HBM capacity fit (C1 effective cap = min(budget, 85% VRAM))
    var constraintsArr = Array.isArray(result.constraints_check) ? result.constraints_check : [];
    var c1Obj = null;
    for (var ci1 = 0; ci1 < constraintsArr.length; ci1++) {
      if (constraintsArr[ci1] && constraintsArr[ci1].id === 'C1') {
        c1Obj = constraintsArr[ci1];
        break;
      }
    }
    if (!c1Obj && constraintsArr.length > 0) c1Obj = constraintsArr[0];
    var parActSsd = (result.inference_parallel && result.inference_parallel.active) ? result.inference_parallel.active : null;
    var activeTpSsd = Math.max(1, Math.round(safePos(cfg.tp_size, 1)));
    var activeCpSsd = Math.max(1, Math.round(safePos(cfg.cp_size, 1)));
    var isParSsd = (activeTpSsd * activeCpSsd) > 1;
    var activePerGpuKv = safeNum(
      mem.active_per_gpu_kv_gib,
      parActSsd ? safeNum(parActSsd.kv_per_gpu_gib, resKvBatchGib) : resKvBatchGib
    );
    var vramGbSsd = safePos(hw.vram_gb, 80);
    var policyCapGib = safePos(mem.vram_policy_cap_gib, vramGbSsd * 0.85);
    var budgetGib = safePos(cfg.vram_kv_budget_gib, safePos(mem.vram_kv_budget_gib, vramGbSsd * 0.5));
    var effKvCapGib = Math.min(budgetGib, policyCapGib);
    var c1Status = (c1Obj && c1Obj.status) ? String(c1Obj.status).toLowerCase() : (
      activePerGpuKv > policyCapGib + 1e-9 ? 'fail'
        : (activePerGpuKv > budgetGib + 1e-9 ? 'warn' : 'pass')
    );
    var hbmExceedsPolicy = (c1Status === 'fail') || (activePerGpuKv > policyCapGib + 1e-9);
    var hbmExceedsBudget = !hbmExceedsPolicy && ((c1Status === 'warn') || (activePerGpuKv > budgetGib + 1e-9));
    var hbmFitsC1 = !hbmExceedsPolicy && !hbmExceedsBudget && (c1Status === 'pass') && (activePerGpuKv <= effKvCapGib + 1e-9);

    var rafStatus = (raf <= 1.01) ? 'pass' : ((raf <= 1.25) ? 'warn' : 'fail');
    var rafColor = statusColorVar(rafStatus);

    svg.push('<rect x="12" y="174" width="' + (W - 24) + '" height="148" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="24" y="194" font-family="var(--font-sans)" font-size="11.5" font-weight="700" fill="var(--chart-text)">' +
      svgSub('4 KiB SSD 物理页对齐 (B_k = ' + bkVal + ')') + '</text>');

    var rafPill = renderPillBadge(W - 22, 180, 'RAF ' + fmtNum(raf, 2) + 'x', rafColor, true);
    svg.push(rafPill.svg);
    var wastePill = renderPillBadge(W - 22 - rafPill.width - 6, 180,
      '浪费 ' + fmtNum(wastePct, 1) + '%', rafColor, true);
    svg.push(wastePill.svg);

    var modePillRight = W - 22 - rafPill.width - wastePill.width - 12;
    if (ssdOffloadOn) {
      var cfgLruHit = safeNum(cfg.lru_hit_rate, 0.938);
      var effLruHit = safeNum(mem.lru_hit_rate_effective, cfgLruHit);
      var lruCapped = effLruHit < cfgLruHit - 1e-4;
      if (hbmExceedsPolicy) {
        var mflashFailPill = renderPillBadge(modePillRight, 180,
          'SSD ON | HBM 超限', 'var(--color-fail)', true);
        svg.push(mflashFailPill.svg);
      } else if (hbmExceedsBudget) {
        var mflashWarnPill = renderPillBadge(modePillRight, 180,
          'SSD ON | HBM 超预算', 'var(--color-warn)', true);
        svg.push(mflashWarnPill.svg);
      } else {
        var mflashPill = renderPillBadge(modePillRight, 180,
          'MFlashKV ON (LRU ' + fmtNum(effLruHit * 100, 1) + (lruCapped ? '% 上限)' : '%)'), 'var(--chart-c1)', true);
        svg.push(mflashPill.svg);
      }
    } else if (hbmExceedsPolicy) {
      var hbmFailPill = renderPillBadge(modePillRight, 180,
        'HBM 超限 (需 CP 或 SSD 卸载)', 'var(--color-fail)', true);
      svg.push(hbmFailPill.svg);
    } else if (hbmExceedsBudget) {
      var hbmWarnPill = renderPillBadge(modePillRight, 180,
        'SSD OFF | HBM 超预算', 'var(--color-warn)', true);
      svg.push(hbmWarnPill.svg);
    } else if (hbmFitsC1) {
      var hbmPassPill = renderPillBadge(modePillRight, 180,
        isSub1Kb ? 'HBM 可全驻留 (<1KB/tok)' : 'HBM 可全驻留', 'var(--color-pass)', true);
      svg.push(hbmPassPill.svg);
    } else {
      var resPill = renderPillBadge(modePillRight, 180,
        '未启用 SSD 卸载', 'var(--chart-c2)', true);
      svg.push(resPill.svg);
    }

    // Physical page slot track
    var trackX = 24;
    var trackY = 212;
    var trackW = W - 48;
    var trackH = 50;

    var parActLaSsd = (parActSsd && parActSsd.lookahead) ? parActSsd.lookahead : null;
    var activePcieStepMb = (typeof mem.active_pcie_step_mb_per_gpu === 'number' && isFinite(mem.active_pcie_step_mb_per_gpu))
      ? mem.active_pcie_step_mb_per_gpu
      : ((parActSsd && typeof parActSsd.pcie_step_mb_per_gpu === 'number' && isFinite(parActSsd.pcie_step_mb_per_gpu))
        ? parActSsd.pcie_step_mb_per_gpu
        : safeNum(mem.pcie_step_mb, 0));
    var activePcieStepMs = (typeof mem.active_pcie_step_ms_per_gpu === 'number' && isFinite(mem.active_pcie_step_ms_per_gpu))
      ? mem.active_pcie_step_ms_per_gpu
      : ((parActSsd && typeof parActSsd.pcie_step_ms_per_gpu === 'number' && isFinite(parActSsd.pcie_step_ms_per_gpu))
        ? parActSsd.pcie_step_ms_per_gpu
        : safeNum(mem.pcie_step_ms, 0));
    var activeNvmeLatUs = (typeof mem.active_nvme_lat_us === 'number' && isFinite(mem.active_nvme_lat_us))
      ? mem.active_nvme_lat_us
      : ((parActLaSsd && typeof parActLaSsd.t_nvme_us === 'number' && isFinite(parActLaSsd.t_nvme_us))
        ? parActLaSsd.t_nvme_us
        : safeNum(mem.nvme_lat_us, 0));
    var activeFetchLayerUs = (typeof mem.active_t_fetch_layer_us === 'number' && isFinite(mem.active_t_fetch_layer_us))
      ? mem.active_t_fetch_layer_us
      : ((parActLaSsd && typeof parActLaSsd.t_fetch_layer_us === 'number' && isFinite(parActLaSsd.t_fetch_layer_us))
        ? parActLaSsd.t_fetch_layer_us
        : safeNum(mem.t_fetch_layer_us, 0));
    var activePcieLayerUs = (typeof mem.active_pcie_layer_us === 'number' && isFinite(mem.active_pcie_layer_us))
      ? mem.active_pcie_layer_us
      : ((parActLaSsd && typeof parActLaSsd.t_pcie_layer_us === 'number' && isFinite(parActLaSsd.t_pcie_layer_us))
        ? parActLaSsd.t_pcie_layer_us
        : ((typeof mem.t_pcie_layer_us === 'number' && isFinite(mem.t_pcie_layer_us))
          ? mem.t_pcie_layer_us
          : Math.max(0, activeFetchLayerUs - activeNvmeLatUs)));
    var pcieUnitSuffix = isParSsd ? ' MB/卡' : ' MB';

    var hbmFitDiag = hbmExceedsPolicy
      ? ('HBM 超限 FAIL: ' + fmtCompact(activePerGpuKv) + ' > 生效上限 ' + fmtCompact(effKvCapGib) + ' GiB (需 CP 或 SSD 卸载)')
      : (hbmExceedsBudget
        ? ('HBM 超预算 WARN: ' + fmtCompact(activePerGpuKv) + ' > 预算 ' + fmtCompact(budgetGib) + ' GiB (85% 上限 ' + fmtCompact(policyCapGib) + ' GiB)')
        : ('HBM 可全驻留 PASS: ' + fmtCompact(activePerGpuKv) + ' <= 生效上限 ' + fmtCompact(effKvCapGib) + ' GiB'));
    var ssdTtRows = [
      ['单块实际字节', Math.round(blockBytes) + ' B (' + fmtBytesShort(blockBytes) + ')'],
      ['单物理记录 / 摊销', recBytesStr + ' B/rec | ' + fmtCompact(mem.bytes_per_tok_layer_main) + ' B/tok/L'],
      ['占用 4 KiB 物理页', pages + ' 页 (' + fmtBytesShort(totalPageBytes) + ')'],
      ['尾部浪费字节', Math.round(wasteBytes) + ' B (' + fmtNum(wastePct, 1) + '%)'],
      ['读放大系数 RAF', fmtNum(raf, 3) + 'x' + (isTokenLevelRaf ? ' (Token 级离散访存)' : '')],
      ['卸载模式', ssdOffloadOn
        ? ('MFlashKV ON | 每卡 HBM 常驻 ' + fmtCompact(activePerGpuKv) + ' GiB (单卡全量 ' + fmtCompact(fullKvBatchGib) + ' GiB)')
        : '未启用 SSD 卸载 (PCIe 0 MB)'],
      ['HBM 容量适配 (C1)', hbmFitDiag],
      ['PCIe 单步卸载', ssdOffloadOn
        ? (fmtNum(activePcieStepMb, 2) + pcieUnitSuffix + ' (' + fmtNum(activePcieStepMs, 3) + ' ms)')
        : '0.00 ms (未启用 SSD 卸载)']
    ];
    if (ssdOffloadOn && (activeNvmeLatUs > 0 || activePcieLayerUs > 0 || activeFetchLayerUs > 0)) {
      ssdTtRows.push(['NVMe / DMA / 单层回捞', 'NVMe ' + fmtNum(activeNvmeLatUs, 1) + ' us + DMA ' + fmtNum(activePcieLayerUs, 1) + ' us = Fetch ' + fmtNum(activeFetchLayerUs, 1) + ' us/L']);
    }
    var ssdTt = ttAttrs('4 KiB NVMe SSD 块页对齐详情', ssdTtRows);

    svg.push('<g' + ssdTt + '>');
    if (pages <= 6) {
      var pGap = 6;
      var slotW = (trackW - (pages - 1) * pGap) / pages;
      for (var pi = 0; pi < pages; pi++) {
        var sx = trackX + pi * (slotW + pGap);
        var bytesBefore = pi * 4096;
        var filledInPage = clamp(blockBytes - bytesBefore, 0, 4096);
        var fillRatio = filledInPage / 4096;
        var fillW = slotW * fillRatio;
        var wasteW = slotW - fillW;
        var pageSubTxt = Math.round(filledInPage) + ' B' + (wasteW > 0.8 ? (' | 废 ' + Math.round(4096 - filledInPage) + ' B') : ' (满页)');

        svg.push('<rect x="' + fx(sx) + '" y="' + trackY + '" width="' + fx(slotW) + '" height="' + trackH +
          '" rx="5" fill="var(--chart-bg)" stroke="var(--chart-axis)" stroke-width="1.1" />');
        if (fillW > 0.5) {
          svg.push('<rect x="' + fx(sx + 1) + '" y="' + (trackY + 1) + '" width="' + fx(Math.max(0, fillW - 2)) +
            '" height="' + (trackH - 2) + '" rx="4" fill="var(--chart-c2)" fill-opacity="0.82" />');
        }
        if (wasteW > 0.8) {
          svg.push('<rect x="' + fx(sx + fillW) + '" y="' + (trackY + 1) + '" width="' + fx(Math.max(0, wasteW - 1)) +
            '" height="' + (trackH - 2) + '" rx="3" fill="url(#ssd-waste-hatch)" stroke="var(--color-fail)" stroke-width="0.9" />');
        }
        if (wasteW > 0.8 && fillRatio <= 0.55) {
          var lblBgW = Math.min(slotW - 12, Math.max(118, Math.ceil(estimateTextWidth(pageSubTxt, 8.8) + 18)));
          svg.push('<rect x="' + fx(sx + (slotW - lblBgW) / 2) + '" y="' + (trackY + 9) +
            '" width="' + fx(lblBgW) + '" height="33" rx="4" fill="var(--chart-bg)" fill-opacity="0.88" />');
        }
        svg.push('<text x="' + fx(sx + slotW / 2) + '" y="' + (trackY + 21) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" font-weight="700" fill="' +
          (fillRatio > 0.55 ? '#ffffff' : 'var(--chart-text)') + '">Page ' + (pi + 1) + ' (4 KiB)</text>');
        svg.push('<text x="' + fx(sx + slotW / 2) + '" y="' + (trackY + 37) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.8" fill="' +
          (fillRatio > 0.55 ? '#ffffff' : 'var(--chart-muted)') + '">' + escXml(pageSubTxt) + '</text>');
      }
    } else {
      // Compact 4-slot representation: Page 1, Page 2, ... +N pages ..., Tail Page #pages
      var gapC = 6;
      var sW = (trackW - 3 * gapC) / 4;
      var tailFilled = blockBytes - (pages - 1) * 4096;
      var tailRatio = clamp(tailFilled / 4096, 0, 1);

      var compactSlots = [
        { title: 'Page 1 (4 KiB)', sub: '4096 B (满页)', ratio: 1, ellipsis: false },
        { title: 'Page 2 (4 KiB)', sub: '4096 B (满页)', ratio: 1, ellipsis: false },
        { title: '... +' + (pages - 3) + ' 满页 ...', sub: fmtBytesShort((pages - 3) * 4096), ratio: 1, ellipsis: true },
        { title: '末页 #' + pages, sub: Math.round(tailFilled) + ' B / 4096 B', ratio: tailRatio, ellipsis: false }
      ];
      for (var cs = 0; cs < compactSlots.length; cs++) {
        var sl = compactSlots[cs];
        var csx = trackX + cs * (sW + gapC);
        if (sl.ellipsis) {
          svg.push('<rect x="' + fx(csx) + '" y="' + trackY + '" width="' + fx(sW) + '" height="' + trackH +
            '" rx="5" fill="var(--chart-bg)" stroke="var(--chart-axis)" stroke-dasharray="4,3" stroke-width="1" />');
          svg.push('<text x="' + fx(csx + sW / 2) + '" y="' + (trackY + 22) +
            '" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" font-weight="700" fill="var(--chart-muted)">' +
            escXml(sl.title) + '</text>');
          svg.push('<text x="' + fx(csx + sW / 2) + '" y="' + (trackY + 37) +
            '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.8" fill="var(--chart-muted)">' +
            escXml(sl.sub) + '</text>');
        } else {
          var fw = sW * sl.ratio;
          var ww = sW - fw;
          svg.push('<rect x="' + fx(csx) + '" y="' + trackY + '" width="' + fx(sW) + '" height="' + trackH +
            '" rx="5" fill="var(--chart-bg)" stroke="var(--chart-axis)" stroke-width="1.1" />');
          if (fw > 0.5) {
            svg.push('<rect x="' + fx(csx + 1) + '" y="' + (trackY + 1) + '" width="' + fx(Math.max(0, fw - 2)) +
              '" height="' + (trackH - 2) + '" rx="4" fill="var(--chart-c2)" fill-opacity="0.82" />');
          }
          if (ww > 0.8) {
            svg.push('<rect x="' + fx(csx + fw) + '" y="' + (trackY + 1) + '" width="' + fx(Math.max(0, ww - 1)) +
              '" height="' + (trackH - 2) + '" rx="3" fill="url(#ssd-waste-hatch)" stroke="var(--color-fail)" stroke-width="0.9" />');
          }
          if (ww > 0.8 && sl.ratio <= 0.55) {
            var cLblBgW = Math.min(sW - 8, 122);
            svg.push('<rect x="' + fx(csx + (sW - cLblBgW) / 2) + '" y="' + (trackY + 9) +
              '" width="' + fx(cLblBgW) + '" height="33" rx="4" fill="var(--chart-bg)" fill-opacity="0.88" />');
          }
          svg.push('<text x="' + fx(csx + sW / 2) + '" y="' + (trackY + 21) +
            '" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" font-weight="700" fill="' +
            (sl.ratio > 0.55 ? '#ffffff' : 'var(--chart-text)') + '">' + escXml(sl.title) + '</text>');
          svg.push('<text x="' + fx(csx + sW / 2) + '" y="' + (trackY + 37) +
            '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.6" fill="' +
            (sl.ratio > 0.55 ? '#ffffff' : 'var(--chart-muted)') + '">' + escXml(sl.sub) + '</text>');
        }
      }
    }
    svg.push('</g>');

    // Bottom metrics bar inside SSD panel
    var mY1 = 284;
    var mY2 = 304;
    svg.push('<text x="24" y="' + mY1 + '" font-family="var(--font-sans)" font-size="9.5" fill="var(--chart-muted)">单块 KV 体积:</text>');
    svg.push('<text x="94" y="' + mY1 + '" font-family="var(--font-mono)" font-size="9.8" font-weight="700" fill="var(--chart-text)">' +
      svgSub(Math.round(blockBytes) + ' B (' + bkVal + ' x ' + recBytesStr + ' B)') + '</text>');

    svg.push('<text x="320" y="' + mY1 + '" font-family="var(--font-sans)" font-size="9.5" fill="var(--chart-muted)">对齐物理页:</text>');
    svg.push('<text x="382" y="' + mY1 + '" font-family="var(--font-mono)" font-size="9.8" font-weight="700" fill="var(--chart-text)">' +
      svgSub(pages + ' x 4,096 B (尾废 ' + Math.round(wasteBytes) + ' B)') + '</text>');

    var capScopeLbl = isParSsd ? ('每卡 ' + fmtCompact(activePerGpuKv)) : fmtCompact(activePerGpuKv);
    var ssdNote = '';
    var ssdNoteColor = 'var(--chart-muted)';
    if (ssdOffloadOn) {
      var ssdFetchTail = (activeFetchLayerUs > 0 || activePcieLayerUs > 0)
        ? (', DMA ' + fmtNum(activePcieLayerUs, 1) + ' us, Fetch ' + fmtNum(activeFetchLayerUs, 1) + ' us/L')
        : '';
      if (hbmExceedsPolicy) {
        ssdNote = 'MFlashKV ON | HBM 超限 (' + capScopeLbl + ' > 上限 ' + fmtCompact(effKvCapGib) +
          ' GiB, 需降 B 或扩 CP) | PCIe ' + fmtNum(activePcieStepMb, 2) + pcieUnitSuffix + ' (' + fmtNum(activePcieStepMs, 2) + ' ms' + ssdFetchTail + ').';
        ssdNoteColor = 'var(--color-fail)';
      } else if (isTokenLevelRaf) {
        ssdNote = 'MFlashKV ON (HBM ' + capScopeLbl + '/' + fmtCompact(effKvCapGib) +
          ' GiB) | Token 级离散访存 (B_k=1) 页效仅 ' + fmtNum(100 / raf, 1) + '% | PCIe ' + fmtNum(activePcieStepMb, 2) + pcieUnitSuffix + ' (' + fmtNum(activePcieStepMs, 2) + ' ms' + ssdFetchTail + ').';
        ssdNoteColor = 'var(--color-fail)';
      } else if (hbmExceedsBudget) {
        ssdNote = 'MFlashKV ON | 超 KV 预算 (' + capScopeLbl + ' > ' + fmtCompact(budgetGib) +
          ' GiB) | PCIe ' + fmtNum(activePcieStepMb, 2) + pcieUnitSuffix + ' (' + fmtNum(activePcieStepMs, 3) + ' ms' + ssdFetchTail + ').';
        ssdNoteColor = 'var(--color-warn)';
      } else {
        ssdNote = 'MFlashKV ON (HBM ' + capScopeLbl + ' / 逻辑 ' + fmtCompact(fullKvBatchGib) +
          ' GiB, PASS) | PCIe ' + fmtNum(activePcieStepMb, 2) + pcieUnitSuffix + ' (' + fmtNum(activePcieStepMs, 3) + ' ms' + ssdFetchTail + ').';
        ssdNoteColor = 'var(--chart-c1)';
      }
    } else if (hbmExceedsPolicy) {
      ssdNote = '未启用 SSD 卸载 (PCIe 0 MB) | HBM 超限 (' + capScopeLbl + ' > ' + fmtCompact(effKvCapGib) +
        ' GiB, 需 CP 或 SSD 卸载)' + (isTokenLevelRaf ? (' | B_k=1 RAF ' + fmtNum(raf, 2) + 'x') : '') + '.';
      ssdNoteColor = 'var(--color-fail)';
    } else if (hbmExceedsBudget) {
      ssdNote = '未启用 SSD 卸载 (PCIe 0 MB) | 超 KV 预算 (' + capScopeLbl + ' > ' + fmtCompact(budgetGib) +
        ' GiB, 85% 上限 ' + fmtCompact(policyCapGib) + ' GiB).';
      ssdNoteColor = 'var(--color-warn)';
    } else if (isTokenLevelRaf) {
      ssdNote = '未启用 SSD 卸载 (HBM 可全驻留 ' + capScopeLbl + ' GiB) | 若卸载 SSD 则 B_k=1 页效仅 ' +
        fmtNum(100 / raf, 1) + '% (RAF ' + fmtNum(raf, 2) + 'x).';
      ssdNoteColor = 'var(--color-warn)';
    } else if (hbmFitsC1 && isSub1Kb) {
      ssdNote = '未启用 SSD 卸载 (PCIe 0 MB) | HBM 可全驻留 (' + capScopeLbl + ' GiB, ' + fmtCompact(fullBytesPerTok) + ' B/tok < 1 KB).';
      ssdNoteColor = 'var(--color-pass)';
    } else if (hbmFitsC1) {
      ssdNote = '未启用 SSD 卸载 (PCIe 0 MB) | HBM 可全驻留 (' + capScopeLbl + ' GiB); 若开启卸载单步 ' + fmtCompact(mem.pcie_if_offloaded_mb) + ' MB.';
      ssdNoteColor = 'var(--color-pass)';
    } else {
      ssdNote = '未启用 SSD 卸载 (PCIe 0 MB) | 当前 KV ' + capScopeLbl + ' GiB; 若开启卸载单步 ' + fmtCompact(mem.pcie_if_offloaded_mb) + ' MB.';
    }
    var ssdNoteEst90 = estimateTextWidth(svgMath(ssdNote), 9.0);
    var ssdNoteFs = '9.0';
    if (ssdNoteEst90 > (W - 48)) {
      ssdNoteFs = String(Math.max(7.2, Number((9.0 * (W - 50) / Math.max(1, ssdNoteEst90)).toFixed(1))));
    }
    svg.push('<text x="24" y="' + mY2 + '" font-family="var(--font-sans)" font-size="' + ssdNoteFs + '" fill="' +
      ssdNoteColor + '">' + svgSub(ssdNote) + '</text>');

    svg.push('</svg>');
    container.innerHTML = svg.join('');
    bindTooltips(container, tooltipEl);
  }

  // ===========================================================================
  // 4. renderBwdCrossover(container, result, traversalSweep, tooltipEl)
  // ===========================================================================
  function renderBwdCrossover(container, result, traversalSweep, tooltipEl) {
    if (!container || !result) return;

    var cfg = result.cfg || {};
    var bwd = result.bwd_train || {};
    var sweep = traversalSweep;
    if (!sweep || !Array.isArray(sweep.points) || sweep.points.length === 0) {
      if (ns.Engine && typeof ns.Engine.sweepTraversalG === 'function') {
        sweep = ns.Engine.sweepTraversalG(cfg, result.hw);
      } else {
        sweep = {
          current_G: safePos(result.meta && result.meta.G, 128),
          current_G_over_Bk: safePos(bwd.g_over_bk_actual, 8),
          g_star_fwd: safePos(bwd.g_star_fwd, 28.6),
          g_over_bk_star: safePos(bwd.g_over_bk_star, 0.87),
          points: [{
            G: safePos(result.meta && result.meta.G, 128),
            G_over_Bk: safePos(bwd.g_over_bk_actual, 8),
            ai_fwd_q: safePos(bwd.ai_fwd_q_outer, 100),
            ai_fwd_kv: safePos(bwd.ai_fwd_kv_outer, 50),
            ai_bwd_q_inner: safePos(bwd.ai_q_inner, 100),
            ai_bwd_kv_inner: safePos(bwd.ai_kv_inner, 50)
          }]
        };
      }
    }

    var pts = sweep.points;
    var W = 920;
    var H = 400;

    // Left Panel bounds: x 10..536, y 10..390
    var lPadL = 62;
    var lPadR = 20;
    var lPadT = 62;
    var lPadB = 48;
    var lPlotX = 10 + lPadL;
    var lPlotY = 10 + lPadT;
    var lPlotW = 526 - lPadL - lPadR;
    var lPlotH = 380 - lPadT - lPadB;

    var gMin = safePos(pts[0].G, 4);
    var gMax = safePos(pts[pts.length - 1].G, 256);
    if (gMax <= gMin) gMax = gMin * 4;
    var logGMin = safeLog10(gMin);
    var logGMax = safeLog10(gMax);

    var minAi = Infinity;
    var maxAi = 0;
    for (var i = 0; i < pts.length; i++) {
      var vals = [pts[i].ai_bwd_q_inner, pts[i].ai_bwd_kv_inner, pts[i].ai_fwd_q, pts[i].ai_fwd_kv];
      for (var j = 0; j < vals.length; j++) {
        if (isFinite(vals[j]) && vals[j] > 0) {
          if (vals[j] < minAi) minAi = vals[j];
          if (vals[j] > maxAi) maxAi = vals[j];
        }
      }
    }
    if (!isFinite(minAi) || minAi <= 0) minAi = 1;
    if (maxAi <= minAi) maxAi = minAi * 10;
    var yAiMin = Math.max(0.5, minAi * 0.72);
    var yAiMax = maxAi * 1.45;
    var logYMin = safeLog10(yAiMin);
    var logYMax = safeLog10(yAiMax);

    function lxOf(g) {
      var cg = clamp(safePos(g, gMin), gMin, gMax);
      return lPlotX + ((safeLog10(cg) - logGMin) / (logGMax - logGMin)) * lPlotW;
    }

    function lyOf(ai) {
      var ca = clamp(safePos(ai, yAiMin), yAiMin, yAiMax);
      return lPlotY + lPlotH - ((safeLog10(ca) - logYMin) / (logYMax - logYMin)) * lPlotH;
    }

    function buildSeriesPath(key) {
      var d = '';
      for (var k = 0; k < pts.length; k++) {
        var px = lxOf(pts[k].G);
        var py = lyOf(pts[k][key]);
        d += (k === 0 ? 'M ' : ' L ') + fx(px) + ' ' + fx(py);
      }
      return d;
    }

    var svg = [];
    svg.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
      '" role="img" aria-label="Q-Outer 与 KV-Outer 临界交叉曲线及反向 IO 原子写分析">');
    svg.push('<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="var(--chart-bg)" />');

    // =========================================================================
    // LEFT PANEL: Q-Outer vs KV-Outer AI Crossover Curve
    // =========================================================================
    svg.push('<rect x="10" y="10" width="526" height="380" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="24" y="30" font-family="var(--font-sans)" font-size="12" font-weight="700" fill="var(--chart-text)">' +
      escXml('前向 / 反向遍历 AI 交叉曲线 (随头共享比 G 变化, 越高 IO 越低)') + '</text>');

    // Inline legend
    var legSpec = [
      { label: 'Bwd Q-Outer', color: 'var(--chart-c1)', dash: '' },
      { label: 'Bwd KV-Outer', color: 'var(--chart-c4)', dash: '' },
      { label: 'Fwd Q-Outer', color: 'var(--chart-c2)', dash: '5,3' },
      { label: 'Fwd KV-Outer', color: 'var(--chart-c3)', dash: '5,3' }
    ];
    var cxLeg = 24;
    for (var ls = 0; ls < legSpec.length; ls++) {
      var sp = legSpec[ls];
      svg.push('<line x1="' + cxLeg + '" y1="46" x2="' + (cxLeg + 16) + '" y2="46" stroke="' + sp.color +
        '" stroke-width="' + (sp.dash ? '1.8' : '2.4') + '" ' + (sp.dash ? 'stroke-dasharray="' + sp.dash + '" ' : '') + '/>');
      svg.push('<text x="' + (cxLeg + 21) + '" y="50" font-family="var(--font-sans)" font-size="9.8" fill="var(--chart-muted)">' +
        escXml(sp.label) + '</text>');
      cxLeg += 116;
    }

    // Plot area background
    svg.push('<rect x="' + lPlotX + '" y="' + lPlotY + '" width="' + lPlotW + '" height="' + lPlotH +
      '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

    // Shaded winner zones & crossover thresholds (sparse vs dense FA vs MLA unfolded)
    var isMlaUnfolded = Boolean(sweep.is_mla_unfolded !== undefined
      ? sweep.is_mla_unfolded
      : ((cfg.mode === 'MLA' || cfg.mode === 'DSA') && !(cfg.mode === 'DSA' && cfg.sparse_enabled && cfg.mla_absorbed) && cfg.d_k_train));
    var isDenseBwd = Boolean(sweep.is_dense !== undefined ? sweep.is_dense : !cfg.sparse_enabled);
    var bk = safePos(cfg.B_k, 16);
    var brBwd = Math.round(safePos(cfg.Br, 128));
    var bcBwd = Math.round(safePos(cfg.Bc, 64));
    var gOverBkStar = safePos(sweep.g_over_bk_star, 0.87);
    var gBwdStar = isDenseBwd ? ((bcBwd / Math.max(1, brBwd)) * gOverBkStar) : (bk * gOverBkStar);
    var gFwdStar = safePos(sweep.g_star_fwd, 28.6);
    var curG = safePos(sweep.current_G, safePos(result.meta && result.meta.G, 128));
    var curGBwd = safePos(sweep.current_G_bwd, safePos(bwd.G_bwd, curG));
    var curQAi = safePos(bwd.ai_q_inner, 10);
    var curKVAi = safePos(bwd.ai_kv_inner, 10);

    if (isMlaUnfolded) {
      var mlaTint = (curQAi >= curKVAi) ? 'var(--chart-c1)' : 'var(--chart-c4)';
      svg.push('<rect x="' + lPlotX + '" y="' + lPlotY + '" width="' + lPlotW + '" height="' + lPlotH +
        '" fill="' + mlaTint + '" fill-opacity="0.05" />');
    } else {
      var splitX = lxOf(gBwdStar);
      if (splitX > lPlotX + 2) {
        svg.push('<rect x="' + lPlotX + '" y="' + lPlotY + '" width="' + fx(splitX - lPlotX) + '" height="' + lPlotH +
          '" fill="var(--chart-c4)" fill-opacity="0.06" />');
      }
      if (splitX < lPlotX + lPlotW - 2) {
        svg.push('<rect x="' + fx(splitX) + '" y="' + lPlotY + '" width="' + fx(lPlotX + lPlotW - splitX) + '" height="' + lPlotH +
          '" fill="var(--chart-c1)" fill-opacity="0.05" />');
      }
    }

    // Gridlines X (powers of 2)
    var gTicks = [4, 8, 16, 32, 64, 128, 256];
    for (var gi = 0; gi < gTicks.length; gi++) {
      var gv = gTicks[gi];
      if (gv < gMin * 0.99 || gv > gMax * 1.01) continue;
      var gx = lxOf(gv);
      svg.push('<line x1="' + fx(gx) + '" y1="' + lPlotY + '" x2="' + fx(gx) + '" y2="' + (lPlotY + lPlotH) +
        '" stroke="var(--chart-grid)" stroke-width="0.9" stroke-dasharray="2,3" />');
      svg.push('<text x="' + fx(gx) + '" y="' + (lPlotY + lPlotH + 15) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" fill="var(--chart-muted)">' + gv + '</text>');
    }

    // Gridlines Y (log)
    var yAiTicks = getLogTicks(yAiMin, yAiMax);
    for (var yi = 0; yi < yAiTicks.length; yi++) {
      var yv = yAiTicks[yi];
      var yp = lyOf(yv);
      svg.push('<line x1="' + lPlotX + '" y1="' + fx(yp) + '" x2="' + (lPlotX + lPlotW) + '" y2="' + fx(yp) +
        '" stroke="var(--chart-grid)" stroke-width="0.9" stroke-dasharray="2,3" />');
      svg.push('<text x="' + (lPlotX - 7) + '" y="' + fx(yp + 3.5) +
        '" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--chart-muted)">' +
        escXml(fmtTick(yv)) + '</text>');
    }

    // Crossover vertical markers: Bwd regime badge / (G/B_k)* and Fwd G*
    var bwdStarBelowMin = gBwdStar < gMin;
    var bwdStarAboveMax = gBwdStar > gMax;
    var bwdStarX = lxOf(gBwdStar);
    var bwdStarLabel = '';
    var bwdBadgeCol = 'var(--color-fail)';
    var drawBwdSplitLine = false;
    if (isMlaUnfolded) {
      bwdStarLabel = 'MLA 非吸收训练: 恒定 G_bwd=1 (与推理 G 无关)';
      bwdBadgeCol = 'var(--chart-c1)';
      bwdStarX = lPlotX + lPlotW * 0.5;
    } else if (isDenseBwd) {
      if (bwdStarBelowMin) {
        bwdStarLabel = 'Dense FA (B_r=' + brBwd + ', B_c=' + bcBwd + '): 全区 Q-Outer';
        bwdBadgeCol = 'var(--color-pass)';
      } else if (bwdStarAboveMax) {
        bwdStarLabel = 'Dense FA: G_bwd* > ' + Math.round(gMax) + ' (全区 KV-Outer)';
        bwdBadgeCol = 'var(--color-fail)';
      } else {
        bwdStarLabel = 'Dense 反向交叉 G_bwd*=' + fmtNum(gBwdStar, 1);
        bwdBadgeCol = 'var(--color-fail)';
        drawBwdSplitLine = true;
      }
    } else {
      bwdStarLabel = bwdStarBelowMin
        ? ('(G/B_k)* < ' + Math.round(gMin) + ' (全区 Q-Outer)')
        : (bwdStarAboveMax
          ? ('G_bwd* > ' + Math.round(gMax) + ' (全区 KV-Outer)')
          : ('(G/B_k)*=' + fmtNum(gOverBkStar, 2) + ' (G=' + fmtNum(gBwdStar, 1) + ')'));
      bwdBadgeCol = bwdStarBelowMin ? 'var(--color-pass)' : 'var(--color-fail)';
      drawBwdSplitLine = (!bwdStarBelowMin && !bwdStarAboveMax);
    }

    var bwdBadgeW = Math.min(lPlotW - 12, Math.max(132, Math.ceil(estimateTextWidth(svgMath(bwdStarLabel), 8.8) + 14)));
    var bwdBadgeX = clamp(bwdStarX, lPlotX + bwdBadgeW / 2 + 4, lPlotX + lPlotW - bwdBadgeW / 2 - 4);
    if (drawBwdSplitLine) {
      svg.push('<line x1="' + fx(bwdStarX) + '" y1="' + lPlotY + '" x2="' + fx(bwdStarX) + '" y2="' + (lPlotY + lPlotH) +
        '" stroke="var(--color-fail)" stroke-width="1.6" stroke-dasharray="5,3" />');
    }
    svg.push('<rect x="' + fx(bwdBadgeX - bwdBadgeW / 2) + '" y="' + (lPlotY + 6) +
      '" width="' + fx(bwdBadgeW) + '" height="16" rx="3" fill="var(--chart-bg)" stroke="' + bwdBadgeCol + '" stroke-opacity="0.65" stroke-width="0.9" />');
    svg.push('<text x="' + fx(bwdBadgeX) + '" y="' + (lPlotY + 17) +
      '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.8" font-weight="700" fill="' + bwdBadgeCol + '">' +
      svgSub(bwdStarLabel) + '</text>');

    var fwdStarBelowMin = gFwdStar < gMin;
    var fwdStarAboveMax = gFwdStar > gMax;
    var fwdStarX = lxOf(gFwdStar);
    if (!fwdStarBelowMin && !fwdStarAboveMax) {
      svg.push('<line x1="' + fx(fwdStarX) + '" y1="' + lPlotY + '" x2="' + fx(fwdStarX) + '" y2="' + (lPlotY + lPlotH) +
        '" stroke="var(--chart-c2)" stroke-width="1.4" stroke-dasharray="3,3" />');
    }
    var fwdStarLbl = 'Fwd G*=' + fmtNum(gFwdStar, gFwdStar < 10 ? 2 : 1) +
      (fwdStarBelowMin ? (' (<' + Math.round(gMin) + ')') : (fwdStarAboveMax ? (' (>' + Math.round(gMax) + ')') : ''));
    var fwdBadgeW = Math.min(lPlotW - 12, Math.max(88, Math.ceil(estimateTextWidth(svgMath(fwdStarLbl), 8.8) + 12)));
    var fwdBadgeX = clamp(fwdStarX, lPlotX + fwdBadgeW / 2 + 4, lPlotX + lPlotW - fwdBadgeW / 2 - 4);
    var fwdLabelY = Math.abs(fwdBadgeX - bwdBadgeX) < (bwdBadgeW / 2 + fwdBadgeW / 2 + 6) ? (lPlotY + 26) : (lPlotY + 6);
    svg.push('<rect x="' + fx(fwdBadgeX - fwdBadgeW / 2) + '" y="' + fwdLabelY +
      '" width="' + fx(fwdBadgeW) + '" height="16" rx="3" fill="var(--chart-bg)" stroke="var(--chart-c2)" stroke-opacity="0.6" stroke-width="0.9" />');
    svg.push('<text x="' + fx(fwdBadgeX) + '" y="' + (fwdLabelY + 11) +
      '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.8" font-weight="700" fill="var(--chart-c2)">' +
      svgSub(fwdStarLbl) + '</text>');

    // 4 curves
    svg.push('<path d="' + buildSeriesPath('ai_fwd_q') + '" fill="none" stroke="var(--chart-c2)" stroke-width="1.8" stroke-dasharray="5,3" />');
    svg.push('<path d="' + buildSeriesPath('ai_fwd_kv') + '" fill="none" stroke="var(--chart-c3)" stroke-width="1.8" stroke-dasharray="5,3" />');
    svg.push('<path d="' + buildSeriesPath('ai_bwd_kv_inner') + '" fill="none" stroke="var(--chart-c4)" stroke-width="2.5" />');
    svg.push('<path d="' + buildSeriesPath('ai_bwd_q_inner') + '" fill="none" stroke="var(--chart-c1)" stroke-width="2.6" />');

    // Current G operating point highlight
    var curX = lxOf(curG);
    svg.push('<line x1="' + fx(curX) + '" y1="' + lPlotY + '" x2="' + fx(curX) + '" y2="' + (lPlotY + lPlotH) +
      '" stroke="var(--color-pass)" stroke-width="1.8" stroke-opacity="0.7" />');
    svg.push('<circle cx="' + fx(curX) + '" cy="' + fx(lyOf(curQAi)) +
      '" r="5.5" fill="var(--chart-c1)" stroke="var(--chart-bg)" stroke-width="2" />');
    svg.push('<circle cx="' + fx(curX) + '" cy="' + fx(lyOf(curKVAi)) +
      '" r="5.5" fill="var(--chart-c4)" stroke="var(--chart-bg)" stroke-width="2" />');

    var curTagText = isMlaUnfolded
      ? ('推理 G=' + fmtCompact(curG) + ' | 训练 G_bwd=' + fmtCompact(curGBwd) + ' (' + String(bwd.effective_traversal || 'Q-Outer') + ')')
      : (curG < gMin
        ? ('当前 G=' + fmtCompact(curG) + ' (<' + Math.round(gMin) + ', ' + String(bwd.effective_traversal || 'Q-Outer') + ')')
        : ('当前 G=' + fmtCompact(curG) + ' (' + String(bwd.effective_traversal || 'Q-Outer') + ')'));
    var curTagW = Math.min(lPlotW - 8, Math.max(132, Math.ceil(estimateTextWidth(svgMath(curTagText), 8.6) + 16)));
    var curTagX = clamp(curX, lPlotX + curTagW / 2 + 4, lPlotX + lPlotW - curTagW / 2 - 4);
    svg.push('<rect x="' + fx(curTagX - curTagW / 2) + '" y="' + (lPlotY + lPlotH - 22) +
      '" width="' + fx(curTagW) + '" height="17" rx="8.5" fill="var(--color-pass)" fill-opacity="0.16" stroke="var(--color-pass)" stroke-width="1" />');
    svg.push('<text x="' + fx(curTagX) + '" y="' + (lPlotY + lPlotH - 10.5) +
      '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.6" font-weight="700" fill="var(--color-pass)">' +
      svgSub(curTagText) + '</text>');

    // Hover dots for each G sweep point
    for (var hi = 0; hi < pts.length; hi++) {
      var hp = pts[hi];
      var hx = lxOf(hp.G);
      var winner = (hp.ai_bwd_q_inner >= hp.ai_bwd_kv_inner) ? 'Q-Outer 胜' : 'KV-Outer 胜';
      var ptTitle = isMlaUnfolded
        ? ('推理 G = ' + hp.G + ' (训练恒定 G_bwd = ' + fmtCompact(curGBwd) + ') - ' + winner)
        : (isDenseBwd
          ? ('G = ' + hp.G + ' (Dense B_r/B_c = ' + brBwd + '/' + bcBwd + ') - ' + winner)
          : ('G = ' + hp.G + ' (G/B_k = ' + fmtNum(hp.G_over_Bk, 2) + ') - ' + winner));
      var ptTt = ttAttrs(ptTitle, [
        ['Bwd Q-Outer AI', fmtCompact(hp.ai_bwd_q_inner) + ' FLOPs/B'],
        ['Bwd KV-Outer AI', fmtCompact(hp.ai_bwd_kv_inner) + ' FLOPs/B'],
        ['Fwd Q-Outer AI', fmtCompact(hp.ai_fwd_q) + ' FLOPs/B'],
        ['Fwd KV-Outer AI', fmtCompact(hp.ai_fwd_kv) + ' FLOPs/B']
      ]);
      svg.push('<circle cx="' + fx(hx) + '" cy="' + fx(lyOf(hp.ai_bwd_q_inner)) + '" r="3.2" fill="var(--chart-c1)" />');
      svg.push('<circle cx="' + fx(hx) + '" cy="' + fx(lyOf(hp.ai_bwd_kv_inner)) + '" r="3.2" fill="var(--chart-c4)" />');
      svg.push('<rect x="' + fx(hx - 14) + '" y="' + lPlotY + '" width="28" height="' + lPlotH +
        '" fill="transparent"' + ptTt + ' />');
    }

    // Left panel axis titles
    svg.push('<text x="' + fx(lPlotX + lPlotW / 2) + '" y="382" text-anchor="middle" font-family="var(--font-sans)" font-size="10.2" font-weight="600" fill="var(--chart-muted)">' +
      svgSub('头共享比 G = H_q / H_kv (Log2 Scale)') + '</text>');
    svg.push('<text x="24" y="' + fx(lPlotY + lPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 24 ' +
      fx(lPlotY + lPlotH / 2) + ')" font-family="var(--font-sans)" font-size="10.2" font-weight="600" fill="var(--chart-muted)">' +
      escXml('Arithmetic Intensity (FLOPs/B)') + '</text>');

    // =========================================================================
    // RIGHT PANEL: Backward IO & FP32 Atomic Write Breakdown (x: 548..910)
    // =========================================================================
    var rX = 548;
    var rW = 362;
    svg.push('<rect x="' + rX + '" y="10" width="' + rW + '" height="380" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="' + (rX + 14) + '" y="30" font-family="var(--font-sans)" font-size="12" font-weight="700" fill="var(--chart-text)">' +
      escXml('反向 IO 拆解与 FP32 原子写对比 (MiB/tok/L)') + '</text>');

    // Legend for stacked IO bars
    svg.push('<rect x="' + (rX + 14) + '" y="40" width="10" height="9" rx="2" fill="var(--chart-c1)" />');
    svg.push('<text x="' + (rX + 28) + '" y="48" font-family="var(--font-sans)" font-size="9.2" fill="var(--chart-muted)">内层读取 IO</text>');
    svg.push('<rect x="' + (rX + 100) + '" y="40" width="10" height="9" rx="2" fill="var(--chart-c6)" />');
    svg.push('<text x="' + (rX + 114) + '" y="48" font-family="var(--font-sans)" font-size="9.2" fill="var(--chart-muted)">FP32 原子写 (8B R+W)</text>');
    svg.push('<rect x="' + (rX + 228) + '" y="40" width="10" height="9" rx="2" fill="var(--chart-axis)" />');
    svg.push('<text x="' + (rX + 242) + '" y="48" font-family="var(--font-sans)" font-size="9.2" fill="var(--chart-muted)">外层 IO</text>');

    var ioQRead = safeNum(bwd.io_q_read_mib, 0);
    var ioQAtom = safeNum(bwd.io_q_atomic_mib, 0);
    var ioQTotal = Math.max(ioQRead + ioQAtom, safeNum(bwd.io_q_total_mib, 0));
    var ioQOuter = Math.max(0, ioQTotal - ioQRead - ioQAtom);

    var ioKVRead = safeNum(bwd.io_kv_read_mib, 0);
    var ioKVAtom = safeNum(bwd.io_kv_atomic_mib, 0);
    var ioKVTotal = Math.max(ioKVRead + ioKVAtom, safeNum(bwd.io_kv_total_mib, 0));
    var ioKVOuter = Math.max(0, ioKVTotal - ioKVRead - ioKVAtom);

    var maxIo = Math.max(ioQTotal, ioKVTotal, 1e-4);
    var ioBarX = rX + 14;
    var ioBarW = rW - 108;

    var effTrav = String(bwd.effective_traversal || 'Q-Outer');
    var ioItems = [
      {
        title: 'Q-Outer' + (effTrav === 'Q-Outer' ? ' (当前)' : ''),
        active: effTrav === 'Q-Outer',
        read: ioQRead,
        atom: ioQAtom,
        outer: ioQOuter,
        total: ioQTotal,
        y: 74
      },
      {
        title: 'KV-Outer' + (effTrav === 'KV-Outer' ? ' (当前)' : ''),
        active: effTrav === 'KV-Outer',
        read: ioKVRead,
        atom: ioKVAtom,
        outer: ioKVOuter,
        total: ioKVTotal,
        y: 124
      }
    ];

    for (var ii = 0; ii < ioItems.length; ii++) {
      var it = ioItems[ii];
      var atomPct = (it.total > 0) ? (it.atom / it.total) * 100 : 0;
      svg.push('<text x="' + ioBarX + '" y="' + (it.y - 6) +
        '" font-family="var(--font-sans)" font-size="10.2" font-weight="' + (it.active ? '700' : '500') +
        '" fill="' + (it.active ? 'var(--chart-c1)' : 'var(--chart-text)') + '">' + escXml(it.title) + '</text>');
      svg.push('<text x="' + (rX + rW - 14) + '" y="' + (it.y - 6) +
        '" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--chart-muted)">' +
        escXml('原子占 ' + fmtNum(atomPct, 1) + '%') + '</text>');

      svg.push('<g' + ttAttrs(it.title + ' 反向 HBM IO 明细', [
        ['内层读取 IO', fmtCompact(it.read) + ' MiB/tok/L'],
        ['FP32 原子写 IO', fmtCompact(it.atom) + ' MiB/tok/L (' + fmtNum(atomPct, 1) + '%)'],
        ['外层 IO', fmtCompact(it.outer) + ' MiB/tok/L'],
        ['总访存 IO', fmtCompact(it.total) + ' MiB/tok/L']
      ]) + '>');
      svg.push('<rect x="' + ioBarX + '" y="' + it.y + '" width="' + ioBarW + '" height="20" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');
      var wRead = (it.read / maxIo) * ioBarW;
      var wAtom = (it.atom / maxIo) * ioBarW;
      var wOut = (it.outer / maxIo) * ioBarW;
      if (wRead > 0.4) {
        svg.push('<rect x="' + ioBarX + '" y="' + it.y + '" width="' + fx(wRead) + '" height="20" rx="3" fill="var(--chart-c1)" fill-opacity="0.88" />');
      }
      if (wAtom > 0.4) {
        svg.push('<rect x="' + fx(ioBarX + wRead) + '" y="' + it.y + '" width="' + fx(wAtom) + '" height="20" rx="2" fill="var(--chart-c6)" fill-opacity="0.88" />');
      }
      if (wOut > 0.4) {
        svg.push('<rect x="' + fx(ioBarX + wRead + wAtom) + '" y="' + it.y + '" width="' + fx(wOut) + '" height="20" rx="2" fill="var(--chart-axis)" fill-opacity="0.65" />');
      }
      svg.push('</g>');

      svg.push('<text x="' + (ioBarX + ioBarW + 8) + '" y="' + (it.y + 13.5) +
        '" font-family="var(--font-mono)" font-size="9.8" font-weight="700" fill="var(--chart-text)">' +
        escXml(fmtCompact(it.total) + ' MiB') + '</text>');
    }

    // Divider
    svg.push('<line x1="' + (rX + 14) + '" y1="162" x2="' + (rX + rW - 14) + '" y2="162" stroke="var(--chart-grid)" stroke-width="1" />');

    // Section B: Shared-KV vs Separate-KV Atomic Write Comparison
    var dkBwd = safePos(bwd.d_k_bwd, safePos(cfg.d_k, 128));
    var dvBwd = safePos(bwd.d_v_bwd, safePos(cfg.d_v, 128));
    var sharedIsActive = safeNum(bwd.atomic_savings_pct, 0) > 0.01;
    var sepAtomic = sharedIsActive ? (ioQAtom * ((dkBwd + dvBwd) / dkBwd)) : ioQAtom;
    var sharedAtomic = sharedIsActive ? ioQAtom : (ioQAtom * (dkBwd / (dkBwd + dvBwd)));
    var potentialSavPct = (dvBwd / (dkBwd + dvBwd)) * 100.0;
    var maxAtomComp = Math.max(sepAtomic, sharedAtomic, 1e-4);

    svg.push('<text x="' + (rX + 14) + '" y="182" font-family="var(--font-sans)" font-size="11" font-weight="700" fill="var(--chart-text)">' +
      escXml('Shared-KV vs Separate-KV 原子写体积') + '</text>');
    var savPill = renderPillBadge(rX + rW - 14, 169,
      '省 -' + fmtNum(potentialSavPct, 2) + '%', sharedIsActive ? 'var(--color-pass)' : 'var(--color-warn)', true);
    svg.push(savPill.svg);

    var atomBars = [
      {
        label: 'Separate K+V' + (!sharedIsActive ? ' (当前)' : ''),
        val: sepAtomic,
        color: 'var(--color-fail)',
        y: 206
      },
      {
        label: 'Shared-KV 合并' + (sharedIsActive ? ' (当前)' : ' (潜在)'),
        val: sharedAtomic,
        color: 'var(--color-pass)',
        y: 248
      }
    ];

    for (var ai = 0; ai < atomBars.length; ai++) {
      var ab = atomBars[ai];
      var aw = (ab.val / maxAtomComp) * ioBarW;
      svg.push('<text x="' + ioBarX + '" y="' + (ab.y - 5) +
        '" font-family="var(--font-sans)" font-size="9.6" font-weight="600" fill="var(--chart-text)">' +
        escXml(ab.label) + '</text>');
      svg.push('<g' + ttAttrs(ab.label + ' FP32 原子写', [
        ['Q-Outer 原子写体积', fmtCompact(ab.val) + ' MiB/tok/L'],
        ['维度 d_k / d_v', dkBwd + ' / ' + dvBwd],
        ['Shared-KV 理论节省', '-' + fmtNum(potentialSavPct, 2) + '%']
      ]) + '>');
      svg.push('<rect x="' + ioBarX + '" y="' + ab.y + '" width="' + ioBarW + '" height="17" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');
      svg.push('<rect x="' + ioBarX + '" y="' + ab.y + '" width="' + fx(Math.max(2, aw)) + '" height="17" rx="3" fill="' +
        ab.color + '" fill-opacity="0.82" />');
      svg.push('</g>');
      svg.push('<text x="' + (ioBarX + ioBarW + 8) + '" y="' + (ab.y + 12) +
        '" font-family="var(--font-mono)" font-size="9.6" font-weight="700" fill="var(--chart-text)">' +
        escXml(fmtCompact(ab.val) + ' MiB') + '</text>');
    }

    // Section C: O_buf GiB & Sink Block 0 Callout Cards
    var oBufAct = safeNum(bwd.o_buf_active_gib, 0);
    var oBufUnch = safeNum(bwd.o_buf_unchunked_gib, 0);
    var oBufChunked = safeNum(bwd.o_buf_chunked_gib, oBufUnch);
    var effFwdTrav = String(bwd.effective_fwd_traversal || effTrav);
    var oBufIsCounterfactual = (bwd.o_buf_is_counterfactual !== undefined)
      ? Boolean(bwd.o_buf_is_counterfactual)
      : (effFwdTrav !== 'KV-Outer');
    var oBufColor = oBufAct <= 0.01 ? 'var(--color-pass)' : (oBufAct > safePos(result.hw && result.hw.vram_gb, 80) * 0.5 ? 'var(--color-fail)' : 'var(--color-warn)');
    var cardY = 286;
    var cardH = 90;
    var halfW = (rW - 36) / 2;

    // Card 1: O_buf
    svg.push('<g' + ttAttrs('O_buf 中间累加缓冲显存', [
      ['反向 / 前向遍历', effTrav + ' / ' + effFwdTrav],
      ['当前生效 O_buf', fmtCompact(oBufAct) + ' GiB'],
      [oBufIsCounterfactual ? '未分块 O_buf [前向 KV-Outer 反事实]' : '未分块 KV-Outer O_buf', fmtCompact(oBufUnch) + ' GiB'],
      [oBufIsCounterfactual ? '分块后 O_buf [前向 KV-Outer 反事实]' : '分块后 O_buf', fmtCompact(oBufChunked) + ' GiB']
    ]) + '>');
    svg.push('<rect x="' + (rX + 14) + '" y="' + cardY + '" width="' + fx(halfW) + '" height="' + cardH +
      '" rx="6" fill="var(--chart-bg)" stroke="' + oBufColor + '" stroke-opacity="0.55" stroke-width="1.1" />');
    svg.push('<text x="' + (rX + 24) + '" y="' + (cardY + 20) + '" font-family="var(--font-sans)" font-size="9.5" font-weight="600" fill="var(--chart-muted)">' + svgSub('当前生效 O_buf') + '</text>');
    svg.push('<text x="' + (rX + 24) + '" y="' + (cardY + 46) + '" font-family="var(--font-mono)" font-size="18" font-weight="700" fill="' + oBufColor + '">' +
      escXml(fmtCompact(oBufAct) + ' GiB') + '</text>');
    if (oBufIsCounterfactual) {
      svg.push('<text x="' + (rX + 24) + '" y="' + (cardY + 66) + '" font-family="var(--font-sans)" font-size="8.3" fill="var(--chart-muted)">' +
        escXml('[前向 KV-Outer 反事实]') + '</text>');
      svg.push('<text x="' + (rX + 24) + '" y="' + (cardY + 80) + '" font-family="var(--font-mono)" font-size="8.3" fill="var(--chart-muted)">' +
        escXml('全量 ' + fmtCompact(oBufUnch) + (Math.abs(oBufChunked - oBufUnch) > 0.01 ? (' / 分块 ' + fmtCompact(oBufChunked)) : '') + ' GiB') + '</text>');
    } else {
      svg.push('<text x="' + (rX + 24) + '" y="' + (cardY + 66) + '" font-family="var(--font-mono)" font-size="8.8" fill="var(--chart-muted)">' +
        escXml('KV-Outer 全量: ' + fmtCompact(oBufUnch) + ' GiB') + '</text>');
      svg.push('<text x="' + (rX + 24) + '" y="' + (cardY + 80) + '" font-family="var(--font-sans)" font-size="8.8" fill="var(--chart-muted)">' +
        escXml(oBufAct <= 0.01 ? 'Q-Outer 零中间缓冲' : '建议分块或切回 Q-Outer') + '</text>');
    }
    svg.push('</g>');

    // Card 2: Sink Block 0 Contention
    var sinkRed = safePos(bwd.sink_reduction_x, 1);
    var sinkKib = safeNum(bwd.sink_block_kib, 0);
    var card2X = rX + 22 + halfW;
    svg.push('<g' + ttAttrs('Attention Sink Block 0 原子竞争', [
      ['Sink 单块 FP32 体积', fmtCompact(sinkKib) + ' KiB'],
      ['原子指令压缩倍率', fmtNum(sinkRed, 2) + 'x'],
      ['Shared-KV 合并', sharedIsActive ? '已开启' : '未开启'],
      ['4-FP32 Fake Acc', cfg.fake_accumulator ? '已开启 (4x 向量化)' : '未开启 (1x 标量)']
    ]) + '>');
    svg.push('<rect x="' + fx(card2X) + '" y="' + cardY + '" width="' + fx(halfW) + '" height="' + cardH +
      '" rx="6" fill="var(--chart-bg)" stroke="var(--chart-c2)" stroke-opacity="0.5" stroke-width="1.1" />');
    svg.push('<text x="' + fx(card2X + 10) + '" y="' + (cardY + 20) + '" font-family="var(--font-sans)" font-size="9.5" font-weight="600" fill="var(--chart-muted)">Sink 原子竞争减压</text>');
    svg.push('<text x="' + fx(card2X + 10) + '" y="' + (cardY + 46) + '" font-family="var(--font-mono)" font-size="18" font-weight="700" fill="var(--chart-c2)">' +
      escXml(fmtNum(sinkRed, 2) + 'x') + '</text>');
    svg.push('<text x="' + fx(card2X + 10) + '" y="' + (cardY + 66) + '" font-family="var(--font-mono)" font-size="8.8" fill="var(--chart-muted)">' +
      escXml('Block 0: ' + fmtCompact(sinkKib) + ' KiB') + '</text>');
    svg.push('<text x="' + fx(card2X + 10) + '" y="' + (cardY + 80) + '" font-family="var(--font-sans)" font-size="8.8" fill="var(--chart-muted)">' +
      escXml('Fake Acc: ' + (cfg.fake_accumulator ? '4x 向量化 ON' : 'OFF')) + '</text>');
    svg.push('</g>');

    svg.push('</svg>');
    container.innerHTML = svg.join('');
    bindTooltips(container, tooltipEl);
  }

  // ===========================================================================
  // 5. renderScaling(container, sweepData, hw, tooltipEl)
  // ===========================================================================
  function renderScaling(container, sweepData, hw, tooltipEl) {
    if (!container || !Array.isArray(sweepData) || sweepData.length === 0) return;

    var hwObj = (hw && hw.hw) ? hw.hw : (hw || {});
    var cfgObj = (hw && hw.cfg) ? hw.cfg : {};
    var memObj = (hw && hw.memory_storage) ? hw.memory_storage : {};
    var parActObj = (hw && hw.inference_parallel && hw.inference_parallel.active) ? hw.inference_parallel.active : null;
    var tpScale = Math.max(1, Math.round(safePos(cfgObj.tp_size, 1)));
    var cpScale = Math.max(1, Math.round(safePos(cfgObj.cp_size, 1)));
    var isParScale = (tpScale * cpScale) > 1;
    var scaleLayoutLbl = isParScale
      ? (tpScale > 1 && cpScale > 1
          ? ('TP' + tpScale + 'xCP' + cpScale)
          : (cpScale > 1 ? ('CP' + cpScale) : ('TP' + tpScale)))
      : '单卡 1x1';
    var curNScale = safePos(cfgObj.N, 0);
    var activePerGpuKvScale = isParScale
      ? safeNum(memObj.active_per_gpu_kv_gib, parActObj ? safeNum(parActObj.kv_per_gpu_gib, NaN) : NaN)
      : NaN;
    var hasActiveParMarker = isParScale && isFinite(activePerGpuKvScale) && activePerGpuKvScale > 0 && curNScale > 0;
    var curSingleKvScale = safeNum(memObj.kv_gib_bin, safeNum(memObj.kv_gib_resident_single, 0) * safePos(cfgObj.B, 1));
    var vramGb = safePos(hwObj.vram_gb, 80);
    var policyCapGb = safePos(
      memObj.vram_policy_cap_gib,
      vramGb * 0.85
    );
    var kvBudget = safePos(
      (hw && hw.cfg && hw.cfg.vram_kv_budget_gib) ||
      memObj.vram_kv_budget_gib ||
      hwObj.vram_kv_budget_gib ||
      hwObj.kv_budget_gib,
      vramGb * 0.5
    );
    var budgetExceedsPolicy = kvBudget > policyCapGb + 1e-6;
    var effCapGbTop = Math.min(kvBudget, policyCapGb);
    var swaEnabled = Boolean(cfgObj.swa_enabled);
    var swaW = safePos(cfgObj.swa_window, 4096);
    var swaRatio = clamp(safeNum(cfgObj.swa_layer_ratio, 0.75), 0, 1);

    function fmtSwaW(w) {
      if (w >= 1024 && w % 1024 === 0) return (w / 1024) + 'K';
      return String(Math.round(w));
    }

    var W = 920;
    var H = 400;
    var nCount = sweepData.length;

    function interpSweepX(targetN, xFn) {
      if (nCount < 2 || !isFinite(targetN) || targetN <= 0) return null;
      var n0 = safePos(sweepData[0].N, 4096);
      var nLast = safePos(sweepData[nCount - 1].N, 2097152);
      if (targetN < n0 || targetN > nLast) return null;
      for (var k = 0; k < nCount - 1; k++) {
        var nk = safePos(sweepData[k].N, 1);
        var nk1 = safePos(sweepData[k + 1].N, nk * 2);
        if (targetN >= nk && targetN <= nk1) {
          if (targetN === nk || nk1 <= nk) return xFn(k);
          var frac = (safeLog10(targetN) - safeLog10(nk)) / (safeLog10(nk1) - safeLog10(nk));
          return xFn(k + clamp(frac, 0, 1));
        }
      }
      return xFn(nCount - 1);
    }

    // -------------------------------------------------------------------------
    // Left Panel: Prefill FLOPs (PFLOPs, Left Log-Y) & Decode Latency (ms, Right Log-Y)
    // -------------------------------------------------------------------------
    var lBoxX = 10;
    var lBoxW = 448;
    var lPlotX = lBoxX + 54;
    var lPlotY = 66;
    var lPlotW = lBoxW - 108;
    var lPlotH = 266;

    var hasIdxPrefill = false;
    var minPflops = Infinity;
    var maxPflops = 0;
    var minMs = Infinity;
    var maxMs = 0;
    var firstTopkOverflowIdx = -1;

    for (var i = 0; i < nCount; i++) {
      var pt = sweepData[i];
      if (pt.prefill_idx_pflops > 0) hasIdxPrefill = true;
      var pfVals = [pt.prefill_main_pflops, pt.prefill_idx_pflops];
      for (var pfi = 0; pfi < pfVals.length; pfi++) {
        if (isFinite(pfVals[pfi]) && pfVals[pfi] > 0) {
          if (pfVals[pfi] < minPflops) minPflops = pfVals[pfi];
          if (pfVals[pfi] > maxPflops) maxPflops = pfVals[pfi];
        }
      }
      var msVals = [pt.decode_serial_ms, pt.decode_lookahead_ms];
      for (var msi = 0; msi < msVals.length; msi++) {
        if (isFinite(msVals[msi]) && msVals[msi] > 0) {
          if (msVals[msi] < minMs) minMs = msVals[msi];
          if (msVals[msi] > maxMs) maxMs = msVals[msi];
        }
      }
      if (firstTopkOverflowIdx < 0 && pt.packed_32bit_ok === false) {
        firstTopkOverflowIdx = i;
      }
    }

    if (!isFinite(minPflops) || minPflops <= 0) minPflops = 0.01;
    if (maxPflops <= minPflops) maxPflops = minPflops * 10;
    var pfMin = Math.max(1e-4, minPflops * 0.55);
    var pfMax = maxPflops * 1.65;
    var logPfMin = safeLog10(pfMin);
    var logPfMax = safeLog10(pfMax);

    if (!isFinite(minMs) || minMs <= 0) minMs = 0.1;
    if (maxMs <= minMs) maxMs = minMs * 10;
    var msMin = Math.max(0.01, minMs * 0.55);
    var msMax = maxMs * 1.65;
    var logMsMin = safeLog10(msMin);
    var logMsMax = safeLog10(msMax);

    function lxAt(idxPos) {
      if (nCount <= 1) return lPlotX + lPlotW / 2;
      return lPlotX + (idxPos / (nCount - 1)) * lPlotW;
    }

    function lyPf(val) {
      var cv = clamp(safePos(val, pfMin), pfMin, pfMax);
      return lPlotY + lPlotH - ((safeLog10(cv) - logPfMin) / (logPfMax - logPfMin)) * lPlotH;
    }

    function lyMs(val) {
      var cv = clamp(safePos(val, msMin), msMin, msMax);
      return lPlotY + lPlotH - ((safeLog10(cv) - logMsMin) / (logMsMax - logMsMin)) * lPlotH;
    }

    // -------------------------------------------------------------------------
    // Right Panel: KV+Index Cache & Unchunked O_buf (GiB, Log-Y)
    // -------------------------------------------------------------------------
    var rBoxX = 468;
    var rBoxW = 442;
    var rPlotX = rBoxX + 56;
    var rPlotY = 66;
    var rPlotW = rBoxW - 76;
    var rPlotH = 266;

    var minMem = Math.min(kvBudget, vramGb, policyCapGb);
    var maxMem = Math.max(kvBudget, vramGb, policyCapGb);
    var hasActiveObuf = false;
    var activeObufDiffers = false;
    var ssdOffloadOn = Boolean(cfgObj.ssd_offload);
    var hasFullField = false;
    var dualKvDiffers = false;
    for (var j0 = 0; j0 < nCount; j0++) {
      var mp0 = sweepData[j0];
      if (isFinite(mp0.kv_gib_full) && mp0.kv_gib_full > 0) hasFullField = true;
      if (isFinite(mp0.kv_gib_full) && isFinite(mp0.kv_gib) && mp0.kv_gib_full > mp0.kv_gib * 1.01) {
        dualKvDiffers = true;
      }
    }
    var hasDualKv = (ssdOffloadOn && hasFullField) || dualKvDiffers;
    for (var j = 0; j < nCount; j++) {
      var mp = sweepData[j];
      var mVals = hasDualKv
        ? [mp.kv_gib, mp.kv_gib_full, mp.kv_gib_resident, mp.o_buf_unchunked_gib, mp.o_buf_gib]
        : [mp.kv_gib, mp.o_buf_unchunked_gib, mp.o_buf_gib];
      for (var mv = 0; mv < mVals.length; mv++) {
        if (isFinite(mVals[mv]) && mVals[mv] > 0) {
          if (mVals[mv] < minMem) minMem = mVals[mv];
          if (mVals[mv] > maxMem) maxMem = mVals[mv];
        }
      }
      if (mp.o_buf_gib > 0.001) {
        hasActiveObuf = true;
        if (Math.abs(mp.o_buf_gib - mp.o_buf_unchunked_gib) > 0.01) {
          activeObufDiffers = true;
        }
      }
    }
    if (hasActiveParMarker) {
      if (activePerGpuKvScale < minMem) minMem = activePerGpuKvScale;
      if (activePerGpuKvScale > maxMem) maxMem = activePerGpuKvScale;
    }
    var memMin = Math.max(0.01, minMem * 0.5);
    var memMax = Math.max(vramGb * 1.5, maxMem * 1.55);
    var logMemMin = safeLog10(memMin);
    var logMemMax = safeLog10(memMax);

    function rxAt(idxPos) {
      if (nCount <= 1) return rPlotX + rPlotW / 2;
      return rPlotX + (idxPos / (nCount - 1)) * rPlotW;
    }

    function ryMem(val) {
      var cv = clamp(safePos(val, memMin), memMin, memMax);
      return rPlotY + rPlotH - ((safeLog10(cv) - logMemMin) / (logMemMax - logMemMin)) * rPlotH;
    }

    function buildCurve(xFn, yFn, key) {
      var d = '';
      var started = false;
      for (var k = 0; k < nCount; k++) {
        var v = sweepData[k][key];
        if (!isFinite(v) || v <= 0) continue;
        d += (!started ? 'M ' : ' L ') + fx(xFn(k)) + ' ' + fx(yFn(v));
        started = true;
      }
      return d;
    }

    var svg = [];
    svg.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
      '" role="img" aria-label="4K 到 2M 上下文扩展性仿真双面板图">');
    svg.push('<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="var(--chart-bg)" />');

    // === LEFT PANEL RENDER ===
    svg.push('<rect x="' + lBoxX + '" y="10" width="' + lBoxW + '" height="380" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="' + (lBoxX + 14) + '" y="30" font-family="var(--font-sans)" font-size="11.3" font-weight="700" fill="var(--chart-text)">' +
      escXml(isParScale
        ? 'Prefill 算力 (PFLOPs) 与 Decode 延迟 (ms, 单卡 1x1 基准)'
        : 'Prefill 算力 (PFLOPs) 与 Decode 延迟 (ms)') + '</text>');

    // Left Legend
    svg.push('<g font-family="var(--font-sans)" font-size="9.4">');
    svg.push('<line x1="' + (lBoxX + 14) + '" y1="48" x2="' + (lBoxX + 28) + '" y2="48" stroke="var(--chart-c1)" stroke-width="2.4" />');
    svg.push('<text x="' + (lBoxX + 32) + '" y="51.5" fill="var(--chart-muted)">Prefill 主干</text>');
    svg.push('<line x1="' + (lBoxX + 102) + '" y1="48" x2="' + (lBoxX + 116) + '" y2="48" stroke="var(--chart-c4)" stroke-width="2.2" />');
    svg.push('<text x="' + (lBoxX + 120) + '" y="51.5" fill="var(--chart-muted)">' + escXml(hasIdxPrefill ? 'Prefill 索引' : '索引关闭') + '</text>');
    svg.push('<line x1="' + (lBoxX + 190) + '" y1="48" x2="' + (lBoxX + 204) + '" y2="48" stroke="var(--chart-c6)" stroke-width="2" stroke-dasharray="4,2" />');
    svg.push('<text x="' + (lBoxX + 208) + '" y="51.5" fill="var(--chart-muted)">Decode 串行</text>');
    svg.push('<line x1="' + (lBoxX + 282) + '" y1="48" x2="' + (lBoxX + 296) + '" y2="48" stroke="var(--chart-c5)" stroke-width="2.2" />');
    svg.push('<text x="' + (lBoxX + 300) + '" y="51.5" fill="var(--chart-muted)">前瞻关键路径</text>');
    svg.push('</g>');

    svg.push('<rect x="' + lPlotX + '" y="' + lPlotY + '" width="' + lPlotW + '" height="' + lPlotH +
      '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

    // Left Y ticks (PFLOPs)
    var pfTicks = getLogTicks(pfMin, pfMax);
    for (var pti = 0; pti < pfTicks.length; pti++) {
      var py = lyPf(pfTicks[pti]);
      svg.push('<line x1="' + lPlotX + '" y1="' + fx(py) + '" x2="' + (lPlotX + lPlotW) + '" y2="' + fx(py) +
        '" stroke="var(--chart-grid)" stroke-width="0.9" stroke-dasharray="2,3" />');
      svg.push('<text x="' + (lPlotX - 6) + '" y="' + fx(py + 3.5) +
        '" text-anchor="end" font-family="var(--font-mono)" font-size="9.2" fill="var(--chart-c1)">' +
        escXml(fmtTick(pfTicks[pti])) + '</text>');
    }

    // Right Y ticks (Decode ms)
    var msTicks = getLogTicks(msMin, msMax);
    for (var mti = 0; mti < msTicks.length; mti++) {
      var my = lyMs(msTicks[mti]);
      svg.push('<text x="' + (lPlotX + lPlotW + 6) + '" y="' + fx(my + 3.5) +
        '" text-anchor="start" font-family="var(--font-mono)" font-size="9.2" fill="var(--chart-c5)">' +
        escXml(fmtTick(msTicks[mti])) + '</text>');
    }

    // X ticks (Left panel)
    for (var xi = 0; xi < nCount; xi++) {
      var xp = lxAt(xi);
      svg.push('<line x1="' + fx(xp) + '" y1="' + lPlotY + '" x2="' + fx(xp) + '" y2="' + (lPlotY + lPlotH) +
        '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
      svg.push('<text x="' + fx(xp) + '" y="' + (lPlotY + lPlotH + 15) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="9.2" fill="var(--chart-muted)">' +
        escXml(sweepData[xi].label) + '</text>');
    }

    // 32-bit TopK 2^16 overflow vertical indicator
    if (firstTopkOverflowIdx >= 0) {
      var ovX = lxAt(firstTopkOverflowIdx);
      svg.push('<line x1="' + fx(ovX) + '" y1="' + lPlotY + '" x2="' + fx(ovX) + '" y2="' + (lPlotY + lPlotH) +
        '" stroke="var(--color-fail)" stroke-width="1.5" stroke-dasharray="4,3" />');
      var ovBx = clamp(ovX, lPlotX + 46, lPlotX + lPlotW - 46);
      svg.push('<rect x="' + fx(ovBx - 44) + '" y="' + (lPlotY + 5) +
        '" width="88" height="15" rx="3" fill="var(--chart-bg)" stroke="var(--color-fail)" stroke-width="0.9" />');
      svg.push('<text x="' + fx(ovBx) + '" y="' + (lPlotY + 15.5) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.4" font-weight="700" fill="var(--color-fail)">' + svgSub('TopK > 2^16!') + '</text>');
    }

    // SWA N=W vertical marker on Left Panel (when W falls within plotted [4K..2M] domain)
    if (swaEnabled) {
      var lSwaX = interpSweepX(swaW, lxAt);
      if (lSwaX !== null) {
        svg.push('<line x1="' + fx(lSwaX) + '" y1="' + lPlotY + '" x2="' + fx(lSwaX) + '" y2="' + (lPlotY + lPlotH) +
          '" stroke="var(--chart-c3)" stroke-width="1.4" stroke-dasharray="4,3" />');
        var lSwaTxt = 'N=W (' + fmtSwaW(swaW) + ')';
        var lSwaW = Math.max(54, Math.ceil(estimateTextWidth(lSwaTxt, 8.2) + 10));
        var lSwaBx = clamp(lSwaX - lSwaW / 2, lPlotX + 4, lPlotX + lPlotW - lSwaW - 4);
        var lSwaBy = (firstTopkOverflowIdx >= 0 && Math.abs(lSwaX - lxAt(firstTopkOverflowIdx)) < 90) ? (lPlotY + 23) : (lPlotY + 5);
        svg.push('<rect x="' + fx(lSwaBx) + '" y="' + fx(lSwaBy) + '" width="' + fx(lSwaW) +
          '" height="14" rx="3" fill="var(--chart-bg)" fill-opacity="0.92" stroke="var(--chart-c3)" stroke-width="0.9" />');
        svg.push('<text x="' + fx(lSwaBx + lSwaW / 2) + '" y="' + fx(lSwaBy + 10) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.2" font-weight="700" fill="var(--chart-c3)">' +
          escXml(lSwaTxt) + '</text>');
      }
    }

    // Curves (Left Panel)
    var dPreMain = buildCurve(lxAt, lyPf, 'prefill_main_pflops');
    var dPreIdx = hasIdxPrefill ? buildCurve(lxAt, lyPf, 'prefill_idx_pflops') : '';
    var dDecSer = buildCurve(lxAt, lyMs, 'decode_serial_ms');
    var dDecLook = buildCurve(lxAt, lyMs, 'decode_lookahead_ms');

    if (dPreMain) svg.push('<path d="' + dPreMain + '" fill="none" stroke="var(--chart-c1)" stroke-width="2.4" />');
    if (dPreIdx) svg.push('<path d="' + dPreIdx + '" fill="none" stroke="var(--chart-c4)" stroke-width="2.1" />');
    if (dDecSer) svg.push('<path d="' + dDecSer + '" fill="none" stroke="var(--chart-c6)" stroke-width="2" stroke-dasharray="5,3" />');
    if (dDecLook) svg.push('<path d="' + dDecLook + '" fill="none" stroke="var(--chart-c5)" stroke-width="2.2" />');

    // Dots & hover bands (Left Panel)
    var bandW = nCount > 1 ? (lPlotW / (nCount - 1)) : 40;
    for (var li = 0; li < nCount; li++) {
      var lp = sweepData[li];
      var px = lxAt(li);
      if (lp.prefill_main_pflops > 0) {
        svg.push('<circle cx="' + fx(px) + '" cy="' + fx(lyPf(lp.prefill_main_pflops)) + '" r="3.4" fill="var(--chart-c1)" stroke="var(--chart-bg)" stroke-width="1.2" />');
      }
      if (hasIdxPrefill && lp.prefill_idx_pflops > 0) {
        svg.push('<circle cx="' + fx(px) + '" cy="' + fx(lyPf(lp.prefill_idx_pflops)) + '" r="3.2" fill="var(--chart-c4)" stroke="var(--chart-bg)" stroke-width="1.2" />');
      }
      if (lp.decode_serial_ms > 0) {
        svg.push('<rect x="' + fx(px - 2.8) + '" y="' + fx(lyMs(lp.decode_serial_ms) - 2.8) + '" width="5.6" height="5.6" fill="var(--chart-c6)" />');
      }
      if (lp.decode_lookahead_ms > 0) {
        svg.push('<circle cx="' + fx(px) + '" cy="' + fx(lyMs(lp.decode_lookahead_ms)) + '" r="3.2" fill="var(--chart-c5)" stroke="var(--chart-bg)" stroke-width="1.2" />');
      }

      var lTt = ttAttrs('上下文 N = ' + lp.label + ' (算力与延迟)', [
        ['Prefill 主干', fmtCompact(lp.prefill_main_pflops) + ' PFLOPs'],
        ['Prefill 索引', hasIdxPrefill ? (fmtCompact(lp.prefill_idx_pflops) + ' PFLOPs (' + fmtNum(lp.prefill_idx_share_pct, 1) + '%)') : 'OFF'],
        ['Prefill 较 Dense 加速', fmtCompact(lp.prefill_speedup) + 'x'],
        ['Decode 串行耗时', fmtCompact(lp.decode_serial_ms) + ' ms'],
        ['Decode 前瞻关键路径', fmtCompact(lp.decode_lookahead_ms) + ' ms'],
        ['32-bit TopK 块数', lp.blocks_total + (lp.packed_32bit_ok ? ' (OK)' : ' (>65536 溢出!)')]
      ]);
      svg.push('<rect x="' + fx(Math.max(lPlotX, px - bandW / 2)) + '" y="' + lPlotY +
        '" width="' + fx(Math.min(bandW, lPlotW)) + '" height="' + lPlotH + '" fill="transparent"' + lTt + ' />');
    }

    // Axis labels (Left Panel)
    svg.push('<text x="' + fx(lPlotX + lPlotW / 2) + '" y="382" text-anchor="middle" font-family="var(--font-sans)" font-size="10" font-weight="600" fill="var(--chart-muted)">上下文长度 N</text>');
    svg.push('<text x="22" y="' + fx(lPlotY + lPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 22 ' +
      fx(lPlotY + lPlotH / 2) + ')" font-family="var(--font-sans)" font-size="9.8" font-weight="600" fill="var(--chart-c1)">Prefill (PFLOPs)</text>');
    svg.push('<text x="' + (lBoxX + lBoxW - 10) + '" y="' + fx(lPlotY + lPlotH / 2) +
      '" text-anchor="middle" transform="rotate(90 ' + (lBoxX + lBoxW - 10) + ' ' +
      fx(lPlotY + lPlotH / 2) + ')" font-family="var(--font-sans)" font-size="9.8" font-weight="600" fill="var(--chart-c5)">Decode Latency (ms)</text>');

    // === RIGHT PANEL RENDER ===
    svg.push('<rect x="' + rBoxX + '" y="10" width="' + rBoxW + '" height="380" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    var rTitleTxt = isParScale
      ? (hasDualKv
        ? ('单卡 1x1 KV 基准 vs ' + scaleLayoutLbl + ' 每卡标注 (GiB, Log)')
        : ('单卡 1x1 KV 基准与 O_buf 演进 (' + scaleLayoutLbl + ' 每卡标注)'))
      : (hasDualKv
        ? 'MFlashKV 逻辑总 KV vs HBM 常驻演进 (GiB, Log)'
        : 'KV+Index 显存与未分块 O_buf 演进 (GiB, Log Scale)');
    svg.push('<text x="' + (rBoxX + 14) + '" y="30" font-family="var(--font-sans)" font-size="' + (isParScale ? '11.0' : '11.5') + '" font-weight="700" fill="var(--chart-text)">' +
      svgSub(rTitleTxt) + '</text>');

    // Right Legend
    var rLegItems = hasDualKv
      ? [
          { lbl: isParScale ? '单卡常驻 KV' : 'HBM 常驻 KV', col: 'var(--chart-c2)', dash: '', w: '2.5' },
          { lbl: isParScale ? '单卡总 KV(SSD)' : '逻辑总 KV(含SSD)', col: 'var(--chart-c4)', dash: '5,3', w: '2.1' },
          { lbl: '未分块 O_buf', col: 'var(--chart-c6)', dash: '5,3', w: '2.0' },
          { lbl: 'VRAM', col: 'var(--color-fail)', dash: '4,2', w: '1.6' },
          { lbl: '预算', col: 'var(--color-warn)', dash: '4,2', w: '1.6' }
        ]
      : [
          { lbl: isParScale ? '单卡 1x1 KV' : 'KV+Idx 显存', col: 'var(--chart-c2)', dash: '', w: '2.5' },
          { lbl: '未分块 O_buf', col: 'var(--chart-c6)', dash: '5,3', w: '2.2' },
          { lbl: 'VRAM 上限', col: 'var(--color-fail)', dash: '4,2', w: '1.6' },
          { lbl: 'KV 预算', col: 'var(--color-warn)', dash: '4,2', w: '1.6' }
        ];
    var rLegFont = hasDualKv ? 8.8 : 9.4;
    var rLegGap = hasDualKv ? 9 : 14;
    var rLegX = rBoxX + 14;
    svg.push('<g font-family="var(--font-sans)" font-size="' + rLegFont + '">');
    for (var rli = 0; rli < rLegItems.length; rli++) {
      var rl = rLegItems[rli];
      svg.push('<line x1="' + fx(rLegX) + '" y1="48" x2="' + fx(rLegX + 13) + '" y2="48" stroke="' + rl.col +
        '" stroke-width="' + rl.w + '"' + (rl.dash ? (' stroke-dasharray="' + rl.dash + '"') : '') + ' />');
      svg.push('<text x="' + fx(rLegX + 16) + '" y="51.5" fill="var(--chart-muted)">' + svgSub(rl.lbl) + '</text>');
      rLegX += 16 + estimateTextWidth(svgMath(rl.lbl), rLegFont) + rLegGap;
    }
    svg.push('</g>');

    svg.push('<rect x="' + rPlotX + '" y="' + rPlotY + '" width="' + rPlotW + '" height="' + rPlotH +
      '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

    // Right Panel Y ticks (GiB)
    var memTicks = getLogTicks(memMin, memMax);
    for (var mki = 0; mki < memTicks.length; mki++) {
      var myPos = ryMem(memTicks[mki]);
      svg.push('<line x1="' + rPlotX + '" y1="' + fx(myPos) + '" x2="' + (rPlotX + rPlotW) + '" y2="' + fx(myPos) +
        '" stroke="var(--chart-grid)" stroke-width="0.9" stroke-dasharray="2,3" />');
      svg.push('<text x="' + (rPlotX - 6) + '" y="' + fx(myPos + 3.5) +
        '" text-anchor="end" font-family="var(--font-mono)" font-size="9.2" fill="var(--chart-muted)">' +
        escXml(fmtTick(memTicks[mki])) + '</text>');
    }

    // X ticks (Right Panel)
    for (var rxi = 0; rxi < nCount; rxi++) {
      var rxp = rxAt(rxi);
      svg.push('<line x1="' + fx(rxp) + '" y1="' + rPlotY + '" x2="' + fx(rxp) + '" y2="' + (rPlotY + rPlotH) +
        '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
      svg.push('<text x="' + fx(rxp) + '" y="' + (rPlotY + rPlotH + 15) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="9.2" fill="var(--chart-muted)">' +
        escXml(sweepData[rxi].label) + '</text>');
    }

    // Horizontal hardware limit lines: hw.vram_gb (red), kv_budget (amber), & 85% policy cap (when exceeded)
    var vramY = ryMem(vramGb);
    var budgetY = ryMem(kvBudget);
    var vramLabelText = (hwObj.short_name || 'GPU') + ' VRAM ' + fmtCompact(vramGb) + ' GB';
    var vramBoxW = Math.min(rPlotW - 12, Math.max(96, Math.ceil(estimateTextWidth(vramLabelText, 8.6) + 14)));
    var vramBoxX = rPlotX + rPlotW - vramBoxW - 4;
    svg.push('<line x1="' + rPlotX + '" y1="' + fx(vramY) + '" x2="' + (rPlotX + rPlotW) + '" y2="' + fx(vramY) +
      '" stroke="var(--color-fail)" stroke-width="1.6" stroke-dasharray="5,3" />');
    svg.push('<rect x="' + fx(vramBoxX) + '" y="' + fx(clamp(vramY - 16, rPlotY + 3, rPlotY + rPlotH - 18)) +
      '" width="' + fx(vramBoxW) + '" height="14" rx="3" fill="var(--chart-bg)" fill-opacity="0.92" stroke="var(--color-fail)" stroke-opacity="0.5" stroke-width="0.8" />');
    svg.push('<text x="' + fx(vramBoxX + vramBoxW / 2) + '" y="' + fx(clamp(vramY - 6, rPlotY + 13, rPlotY + rPlotH - 8)) +
      '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.6" font-weight="700" fill="var(--color-fail)">' +
      escXml(vramLabelText) + '</text>');

    svg.push('<line x1="' + rPlotX + '" y1="' + fx(budgetY) + '" x2="' + (rPlotX + rPlotW) + '" y2="' + fx(budgetY) +
      '" stroke="var(--color-warn)" stroke-width="1.5" stroke-dasharray="4,3" />');
    var budLabelY = Math.abs(budgetY - vramY) < 18 ? (budgetY + 4) : (budgetY - 16);
    var budLabelClampedY = clamp(budLabelY, rPlotY + 3, rPlotY + rPlotH - 18);
    var budLabelText = 'KV 预算 ' + fmtCompact(kvBudget) + ' GiB' + (budgetExceedsPolicy ? ' (封顶)' : '');
    var budBoxW = Math.min(rPlotW - 12, Math.max(92, Math.ceil(estimateTextWidth(budLabelText, 8.6) + 14)));
    svg.push('<rect x="' + (rPlotX + 6) + '" y="' + fx(budLabelClampedY) +
      '" width="' + fx(budBoxW) + '" height="14" rx="3" fill="var(--chart-bg)" fill-opacity="0.92" stroke="var(--color-warn)" stroke-opacity="0.5" stroke-width="0.8" />');
    svg.push('<text x="' + fx(rPlotX + 6 + budBoxW / 2) + '" y="' + fx(budLabelClampedY + 10) +
      '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.6" font-weight="700" fill="var(--color-warn)">' +
      escXml(budLabelText) + '</text>');

    if (budgetExceedsPolicy) {
      var policyY = ryMem(policyCapGb);
      var polLabelText = '85% 策略上限 ' + fmtCompact(policyCapGb) + ' GiB';
      var polBoxW = Math.min(rPlotW - 12, Math.max(104, Math.ceil(estimateTextWidth(polLabelText, 8.4) + 14)));
      var polBoxX = rPlotX + rPlotW - polBoxW - 4;
      var polBoxY = clamp(policyY + 4, rPlotY + 3, rPlotY + rPlotH - 18);
      svg.push('<line x1="' + rPlotX + '" y1="' + fx(policyY) + '" x2="' + (rPlotX + rPlotW) + '" y2="' + fx(policyY) +
        '" stroke="var(--chart-c3)" stroke-width="1.6" stroke-dasharray="2,2" />');
      svg.push('<rect x="' + fx(polBoxX) + '" y="' + fx(polBoxY) +
        '" width="' + fx(polBoxW) + '" height="14" rx="3" fill="var(--chart-bg)" fill-opacity="0.92" stroke="var(--chart-c3)" stroke-opacity="0.65" stroke-width="0.85" />');
      svg.push('<text x="' + fx(polBoxX + polBoxW / 2) + '" y="' + fx(polBoxY + 10) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.4" font-weight="700" fill="var(--chart-c3)">' +
        escXml(polLabelText) + '</text>');
    }

    // SWA N=W vertical marker on Right Panel (when W falls within plotted [4K..2M] domain)
    if (swaEnabled) {
      var rSwaX = interpSweepX(swaW, rxAt);
      if (rSwaX !== null) {
        svg.push('<line x1="' + fx(rSwaX) + '" y1="' + rPlotY + '" x2="' + fx(rSwaX) + '" y2="' + (rPlotY + rPlotH) +
          '" stroke="var(--chart-c3)" stroke-width="1.5" stroke-dasharray="4,3" />');
        var rSwaTxt = 'N=W (' + fmtSwaW(swaW) + ')';
        var rSwaW = Math.max(54, Math.ceil(estimateTextWidth(rSwaTxt, 8.2) + 10));
        var rSwaBx = clamp(rSwaX - rSwaW / 2, rPlotX + 4, rPlotX + rPlotW - rSwaW - 4);
        var rSwaBy = rPlotY + 5;
        if (Math.abs(rSwaBy - budLabelClampedY) < 17 && rSwaBx < rPlotX + 6 + budBoxW + 4) {
          rSwaBy = budLabelClampedY + 18;
        }
        svg.push('<rect x="' + fx(rSwaBx) + '" y="' + fx(rSwaBy) + '" width="' + fx(rSwaW) +
          '" height="14" rx="3" fill="var(--chart-bg)" fill-opacity="0.92" stroke="var(--chart-c3)" stroke-width="0.9" />');
        svg.push('<text x="' + fx(rSwaBx + rSwaW / 2) + '" y="' + fx(rSwaBy + 10) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.2" font-weight="700" fill="var(--chart-c3)">' +
          escXml(rSwaTxt) + '</text>');
      }
    }

    // KV Cache shaded area / MFlashKV savings band + curves
    var dKvRes = hasDualKv ? (buildCurve(rxAt, ryMem, 'kv_gib_resident') || buildCurve(rxAt, ryMem, 'kv_gib')) : buildCurve(rxAt, ryMem, 'kv_gib');
    var dKvFull = hasDualKv ? buildCurve(rxAt, ryMem, 'kv_gib_full') : '';
    var dObufUnch = buildCurve(rxAt, ryMem, 'o_buf_unchunked_gib');
    var dObufAct = (hasActiveObuf && activeObufDiffers) ? buildCurve(rxAt, ryMem, 'o_buf_gib') : '';

    if (hasDualKv) {
      var bandUpper = [];
      var bandLower = [];
      for (var bk2 = 0; bk2 < nCount; bk2++) {
        var bp = sweepData[bk2];
        var fv = safeNum(bp.kv_gib_full, bp.kv_gib);
        var rv = safeNum(bp.kv_gib_resident, bp.kv_gib);
        if (!isFinite(fv) || fv <= 0 || !isFinite(rv) || rv <= 0) continue;
        bandUpper.push(fx(rxAt(bk2)) + ' ' + fx(ryMem(Math.max(fv, rv))));
        bandLower.push(fx(rxAt(bk2)) + ' ' + fx(ryMem(Math.min(fv, rv))));
      }
      if (bandUpper.length >= 2) {
        var bandPath = 'M ' + bandUpper.join(' L ') + ' L ' + bandLower.reverse().join(' L ') + ' Z';
        svg.push('<path d="' + bandPath + '" fill="var(--color-pass)" fill-opacity="0.14" />');
      }
    }

    if (dKvRes) {
      var kvArea = dKvRes + ' L ' + fx(rxAt(nCount - 1)) + ' ' + fx(rPlotY + rPlotH) +
        ' L ' + fx(rxAt(0)) + ' ' + fx(rPlotY + rPlotH) + ' Z';
      svg.push('<path d="' + kvArea + '" fill="var(--chart-c2)" fill-opacity="' + (hasDualKv ? '0.08' : '0.1') + '" />');
      svg.push('<path d="' + dKvRes + '" fill="none" stroke="var(--chart-c2)" stroke-width="' + (hasDualKv ? '2.6' : '2.5') + '" />');
    }
    if (dKvFull) {
      svg.push('<path d="' + dKvFull + '" fill="none" stroke="var(--chart-c4)" stroke-width="2.1" stroke-dasharray="5,3" />');
    }
    if (dObufUnch) {
      svg.push('<path d="' + dObufUnch + '" fill="none" stroke="var(--chart-c6)" stroke-width="2.2" stroke-dasharray="6,3" />');
    }
    if (dObufAct) {
      svg.push('<path d="' + dObufAct + '" fill="none" stroke="var(--chart-c3)" stroke-width="2.1" />');
    }

    // Bottom badges inside Right Panel (SWA plateau, MFlashKV savings, Q-Outer O_buf=0)
    if (swaEnabled) {
      var swaPct = Math.round(swaRatio * 100);
      var swaPillTxt = (swaPct >= 100 ? 'Pure SWA ' : ('SWA ' + swaPct + '% ')) + 'O(W=' + fmtSwaW(swaW) + ') 平台';
      var swaPill = renderPillBadge(rPlotX + 6, rPlotY + rPlotH - 24, swaPillTxt, 'var(--chart-c3)', false);
      svg.push(swaPill.svg);
    }
    if (hasDualKv) {
      var lastPt = sweepData[nCount - 1];
      var lastFull = safeNum(lastPt.kv_gib_full, lastPt.kv_gib);
      var lastRes = safeNum(lastPt.kv_gib_resident, lastPt.kv_gib);
      var mfSavePct = lastFull > 0 ? Math.max(0, (1 - lastRes / lastFull) * 100) : 0;
      var mfPillY = swaEnabled ? (rPlotY + rPlotH - 46) : (rPlotY + rPlotH - 24);
      var mfPill = renderPillBadge(rPlotX + 6, mfPillY,
        'MFlashKV ' + (lastPt.label || '2M') + ' 省 ' + fmtNum(mfSavePct, 0) + '% HBM', 'var(--color-pass)', false);
      svg.push(mfPill.svg);
    }
    if (!hasActiveObuf) {
      var qOuterPill = renderPillBadge(rPlotX + rPlotW - 6, rPlotY + rPlotH - 24,
        'Q-Outer 生效: O_buf = 0 GiB', 'var(--color-pass)', true);
      svg.push(qOuterPill.svg);
    }

    // Active TPxCP per-GPU KV callout badge when parallel layout is active
    var parActCol = 'var(--color-pass)';
    if (hasActiveParMarker) {
      parActCol = (activePerGpuKvScale > policyCapGb + 1e-9)
        ? 'var(--color-fail)'
        : ((activePerGpuKvScale > kvBudget + 1e-9) ? 'var(--color-warn)' : 'var(--color-pass)');
      var parPillY = !hasActiveObuf ? (rPlotY + rPlotH - 46) : (rPlotY + rPlotH - 24);
      var parActPill = renderPillBadge(rPlotX + rPlotW - 6, parPillY,
        '当前 ' + scaleLayoutLbl + ' 每卡 ' + fmtCompact(activePerGpuKvScale) + ' GiB', parActCol, true);
      svg.push(parActPill.svg);
    }

    // Dots & hover bands (Right Panel)
    var rBandW = nCount > 1 ? (rPlotW / (nCount - 1)) : 40;
    for (var ri = 0; ri < nCount; ri++) {
      var rp = sweepData[ri];
      var rx = rxAt(ri);
      var dotResVal = hasDualKv ? safeNum(rp.kv_gib_resident, rp.kv_gib) : rp.kv_gib;
      if (dotResVal > 0) {
        svg.push('<circle cx="' + fx(rx) + '" cy="' + fx(ryMem(dotResVal)) + '" r="3.6" fill="var(--chart-c2)" stroke="var(--chart-bg)" stroke-width="1.3" />');
      }
      if (hasDualKv && rp.kv_gib_full > 0) {
        svg.push('<circle cx="' + fx(rx) + '" cy="' + fx(ryMem(rp.kv_gib_full)) + '" r="3.1" fill="var(--chart-c4)" stroke="var(--chart-bg)" stroke-width="1.2" />');
      }
      if (rp.o_buf_unchunked_gib > 0) {
        svg.push('<circle cx="' + fx(rx) + '" cy="' + fx(ryMem(rp.o_buf_unchunked_gib)) + '" r="3.2" fill="var(--chart-c6)" stroke="var(--chart-bg)" stroke-width="1.2" />');
      }
      if (dObufAct && rp.o_buf_gib > 0) {
        svg.push('<circle cx="' + fx(rx) + '" cy="' + fx(ryMem(rp.o_buf_gib)) + '" r="3.2" fill="var(--chart-c3)" stroke="var(--chart-bg)" stroke-width="1.2" />');
      }

      var rTtRows = [];
      if (hasDualKv) {
        var fullVal = safeNum(rp.kv_gib_full, rp.kv_gib);
        var resVal = safeNum(rp.kv_gib_resident, rp.kv_gib);
        var savedGib = Math.max(0, fullVal - resVal);
        var savedPct = fullVal > 0 ? (savedGib / fullVal) * 100 : 0;
        rTtRows.push([isParScale ? '单卡 1x1 HBM 常驻 KV' : 'HBM 常驻 KV (MFlashKV)', fmtCompact(resVal) + ' GiB']);
        rTtRows.push([isParScale ? '单卡 1x1 逻辑总 KV' : '逻辑总 KV (SSD+HBM)', fmtCompact(fullVal) + ' GiB']);
        rTtRows.push(['SSD 卸载节省', fmtCompact(savedGib) + ' GiB (-' + fmtNum(savedPct, 1) + '%)']);
      } else {
        rTtRows.push([isParScale ? '单卡 1x1 KV 基准' : 'KV + Index Cache', fmtCompact(rp.kv_gib) + ' GiB']);
      }
      if (isFinite(rp.kv_gib_swa) && rp.kv_gib_swa > 0.0001) {
        var globVal = isFinite(rp.kv_gib_global) ? rp.kv_gib_global : Math.max(0, safeNum(rp.kv_gib_full, rp.kv_gib) - rp.kv_gib_swa);
        rTtRows.push(['SWA 滑窗 / 全局 KV', fmtCompact(rp.kv_gib_swa) + ' / ' + fmtCompact(globVal) + ' GiB']);
      }
      var effCapGb = effCapGbTop;
      if (hasActiveParMarker) {
        var actFitTxt = (activePerGpuKvScale > policyCapGb + 1e-9)
          ? '超 85% 上限 FAIL'
          : ((activePerGpuKvScale > kvBudget + 1e-9) ? '超预算 WARN' : 'PASS');
        rTtRows.push(['当前 ' + scaleLayoutLbl + ' 每卡 (N=' + fmtNTokens(curNScale) + ')', fmtCompact(activePerGpuKvScale) + ' GiB/卡 (' + actFitTxt + ')']);
        rTtRows.push(['单卡 1x1 基准 vs 每卡上限', fmtCompact(dotResVal) + ' vs ' + fmtCompact(effCapGb) + ' GiB (未切分)']);
      } else {
        rTtRows.push(['单卡 KV 预算', fmtCompact(kvBudget) + ' GiB (' + (dotResVal <= effCapGb ? 'PASS' : (dotResVal <= kvBudget ? '超 85% 上限' : '超预算')) + ')']);
      }
      if (budgetExceedsPolicy) {
        rTtRows.push(['85% 策略上限 (每卡生效)', fmtCompact(policyCapGb) + ' GiB (预算已封顶)']);
      }
      rTtRows.push(['硬件总 VRAM', fmtCompact(vramGb) + ' GB']);
      rTtRows.push(['未分块 KV-Outer O_buf', fmtCompact(rp.o_buf_unchunked_gib) + ' GiB']);
      rTtRows.push(['当前生效 O_buf', fmtCompact(rp.o_buf_gib) + ' GiB']);
      var rTt = ttAttrs('上下文 N = ' + rp.label + (isParScale ? ' (单卡 1x1 基准)' : ' (显存与缓冲)'), rTtRows);
      svg.push('<rect x="' + fx(Math.max(rPlotX, rx - rBandW / 2)) + '" y="' + rPlotY +
        '" width="' + fx(Math.min(rBandW, rPlotW)) + '" height="' + rPlotH + '" fill="transparent"' + rTt + ' />');
    }

    // Active TPxCP per-GPU diamond marker drawn above hover bands so it stays directly inspectable
    if (hasActiveParMarker) {
      var actMarkX = interpSweepX(curNScale, rxAt);
      if (actMarkX === null) {
        actMarkX = (curNScale < safePos(sweepData[0].N, 4096)) ? (rPlotX + 6) : (rPlotX + rPlotW - 6);
      }
      var actMarkY = ryMem(activePerGpuKvScale);
      if (curSingleKvScale > 0) {
        var singleMarkY = ryMem(curSingleKvScale);
        if (Math.abs(singleMarkY - actMarkY) > 6) {
          svg.push('<line x1="' + fx(actMarkX) + '" y1="' + fx(singleMarkY) + '" x2="' + fx(actMarkX) + '" y2="' + fx(actMarkY) +
            '" stroke="' + parActCol + '" stroke-width="1.4" stroke-dasharray="3,2" stroke-opacity="0.78" />');
        }
      }
      var actMarkerFit = (activePerGpuKvScale > policyCapGb + 1e-9)
        ? 'FAIL (超 85% 策略上限)'
        : ((activePerGpuKvScale > kvBudget + 1e-9) ? 'WARN (超 KV 预算)' : 'PASS');
      var parMarkTt = ttAttrs('当前 ' + scaleLayoutLbl + ' 每卡活跃 KV (N=' + fmtNTokens(curNScale) + ')', [
        ['当前每卡 KV (' + scaleLayoutLbl + ')', fmtCompact(activePerGpuKvScale) + ' GiB/卡'],
        ['单卡 1x1 KV 基准 (同 N)', fmtCompact(curSingleKvScale) + ' GiB'],
        ['每卡生效上限 (C1)', fmtCompact(effCapGbTop) + ' GiB (' + actMarkerFit + ')'],
        ['曲线口径说明', '折线为单卡 1x1 KV 基准; 菱形为当前 ' + scaleLayoutLbl + ' 每卡实测点']
      ]);
      var dPts = fx(actMarkX) + ',' + fx(actMarkY - 5.8) + ' ' +
        fx(actMarkX + 5.8) + ',' + fx(actMarkY) + ' ' +
        fx(actMarkX) + ',' + fx(actMarkY + 5.8) + ' ' +
        fx(actMarkX - 5.8) + ',' + fx(actMarkY);
      svg.push('<g' + parMarkTt + '>');
      svg.push('<circle cx="' + fx(actMarkX) + '" cy="' + fx(actMarkY) + '" r="9.5" fill="' + parActCol + '" fill-opacity="0.18" />');
      svg.push('<polygon points="' + dPts + '" fill="' + parActCol + '" stroke="var(--chart-bg)" stroke-width="1.6" />');
      svg.push('</g>');
    }

    // Axis labels (Right Panel)
    svg.push('<text x="' + fx(rPlotX + rPlotW / 2) + '" y="382" text-anchor="middle" font-family="var(--font-sans)" font-size="10" font-weight="600" fill="var(--chart-muted)">上下文长度 N</text>');
    svg.push('<text x="' + (rBoxX + 16) + '" y="' + fx(rPlotY + rPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 ' +
      (rBoxX + 16) + ' ' + fx(rPlotY + rPlotH / 2) + ')" font-family="var(--font-sans)" font-size="9.8" font-weight="600" fill="var(--chart-muted)">Memory Footprint (GiB, Log)</text>');

    svg.push('</svg>');
    container.innerHTML = svg.join('');
    bindTooltips(container, tooltipEl);
  }

  // ===========================================================================
  // Helper: Format token counts (e.g. N_breakeven, N_hide) cleanly
  // ===========================================================================
  function fmtNTokens(n) {
    if (typeof n !== 'number' || !isFinite(n) || n <= 0) return '不可达';
    if (n >= 1048576) {
      var m = n / 1048576;
      return (m >= 10 ? m.toFixed(0) : m.toFixed(1)) + 'M';
    }
    if (n >= 1024) {
      var k = n / 1024;
      return (k >= 100 ? Math.round(k) : k.toFixed(1)) + 'K';
    }
    return String(Math.round(n));
  }

  // ===========================================================================
  // Helper: Fallback Hardware Envelope derivation when hw_envelope is absent
  // ===========================================================================
  function resolveEnvelopeData(result) {
    if (result && result.hw_envelope && result.hw_envelope.sfu && result.hw_envelope.onchip) {
      return result.hw_envelope;
    }
    var cfg = (result && result.cfg) || {};
    var hw = (result && result.hw) || {};
    var meta = (result && result.meta) || {};
    var dec = (result && result.fwd_decode) || {};
    var bwd = (result && result.bwd_train) || {};
    var smem = bwd.smem || {};

    var smemKib = safePos(hw.smem_kib, 228);
    var tmemKib = Math.max(0, safeNum(hw.tmem_kib, 0));
    var rfKib = safePos(hw.rf_kib, 256);
    var has2Cta = Boolean(hw.has_2cta_mma);
    var cta2Smem = has2Cta ? safePos(hw.cta2_smem_kib, smemKib * 2) : 0;
    var cta2Tmem = has2Cta ? safePos(hw.cta2_tmem_kib, tmemKib * 2) : 0;
    var rHwFwd = safePos(meta.r_hw_fwd, safePos(hw.r_hw_fp8, 1024));
    var peakFwd = safePos(meta.peak_fwd_tflops, safePos(hw.bf16_tflops, 500));
    var rawSfu = safePos(hw.sfu_texps, peakFwd / rHwFwd);
    var br = safePos(cfg.Br, 128);
    var bc = safePos(cfg.Bc, 64);
    var mBuf = cfg.double_buffer !== false ? 2 : 1;
    var bBytes = 2.0;

    function sepCap(sKib, cp, r, c) {
      return Math.max(0, (sKib * 1024 - cp * bBytes * r * c) / (bBytes * (r + mBuf * c)));
    }
    function sharedCap(sKib, cp, r, c) {
      return Math.max(0, (sKib * 1024 - cp * bBytes * r * c) / (bBytes * r));
    }
    function accDkCap(sAccKib, r, c) {
      return Math.max(0, (sAccKib * 1024 - 4 * r * c) / (4 * (r + c)));
    }

    var acc1 = Math.max(rfKib, tmemKib);
    var smemTight = safeNum(smem.smem_tight_kib, 192);
    var smemCons = safeNum(smem.smem_cons_kib, 208);
    var rfCons = safeNum(smem.rf_cons_kib, 224);
    var dkSmem = safePos(bwd.d_k_smem, safePos(cfg.d_k, 256));
    var dvSmem = safePos(bwd.d_v_smem, safePos(cfg.d_v, 192));
    var sfuMin = 0.85 * (rHwFwd / 2.0);
    var sepCons = sepCap(smemKib, 2, br, bc);

    return {
      sfu: {
        raw_texps: rawSfu,
        eff_texps: peakFwd / rHwFwd,
        dk_dv_star_bf16: safePos(hw.r_hw_bf16, 512) / 2.0,
        dk_dv_star_fp8: hw.native_fp8 ? (safePos(hw.r_hw_fp8, 1024) / 2.0) : null,
        dk_dv_star_fp4: hw.native_fp4 ? (safePos(hw.r_hw_fp4, 2048) / 2.0) : null,
        dk_dv_star_raw_active: peakFwd / (2.0 * rawSfu),
        dk_dv_star_eff_active: rHwFwd / 2.0,
        dk_dv_85pct_active: sfuMin,
        actual_dk_dv: safePos(cfg.d_k, 256) + safePos(cfg.d_v, 192),
        sfu_tflops_cap: safePos(dec.p_sfu_tflops, peakFwd * safeNum(dec.sfu_util_cap, 1)),
        poly_exp2_applicable: (hw.id === 'b200_sxm') || (tmemKib > 0 && safeNum(hw.r_hw_fp8, 1024) >= 1024)
      },
      onchip: {
        sram_label: hw.sram_label || ('SMEM ' + Math.round(smemKib) + 'K'),
        smem_1cta_kib: smemKib,
        tmem_1cta_kib: tmemKib,
        rf_kib: rfKib,
        total_onchip_1cta_kib: smemKib + tmemKib + rfKib,
        has_2cta_mma: has2Cta,
        cta2_smem_kib: cta2Smem,
        cta2_tmem_kib: cta2Tmem,
        acc_store_1cta_kib: acc1,
        acc_store_2cta_kib: has2Cta ? Math.max(rfKib, cta2Tmem) : 0,
        bwd_1cta_smem_tight_kib: smemTight,
        bwd_1cta_smem_cons_kib: smemCons,
        bwd_1cta_acc_kib: rfCons,
        bwd_1cta_fits: smemTight <= smemKib && rfCons <= acc1,
        bwd_2cta_per_sm_smem_kib: has2Cta ? smemTight / 2.0 : null,
        bwd_2cta_per_sm_tmem_kib: has2Cta ? rfCons / 2.0 : null,
        bwd_2cta_fits: has2Cta ? (smemTight / 2.0 <= smemKib && rfCons / 2.0 <= tmemKib) : false,
        max_dk_dv_sep_1cta_tight: sepCap(smemKib, 1, br, bc),
        max_dk_dv_sep_1cta_cons: sepCons,
        max_2dk_dv_shared_1cta_tight: sharedCap(smemKib, 1, br, bc),
        max_2dk_dv_shared_1cta_cons: sharedCap(smemKib, 2, br, bc),
        max_dk_acc_shared_1cta: accDkCap(acc1, br, bc),
        max_dk_dv_sep_2cta_tight: has2Cta ? sepCap(cta2Smem, 1, br, bc) : 0,
        max_2dk_dv_shared_2cta_tight: has2Cta ? sharedCap(cta2Smem, 1, br, bc) : 0,
        max_dk_acc_shared_2cta: has2Cta ? accDkCap(cta2Tmem, br, bc) : 0,
        max_dk_dv_sep_low64: sepCap(smemKib, 1, 64, 32),
        max_2dk_dv_shared_low64: sharedCap(smemKib, 1, 64, 32)
      },
      polytope_2d: {
        sfu_eta_gate: 0.85,
        sfu_min_sum: sfuMin,
        sep_1cta: { vertices: [], area: 0, is_empty: sepCons < sfuMin },
        shared_1cta: { vertices: [], area: 0, is_empty: true },
        shared_2cta: { vertices: [], area: 0, is_empty: true },
        shared_low64: { vertices: [], area: 0, is_empty: true },
        empty_set_sep_kv: sepCons < sfuMin,
        current_point: {
          d_k: dkSmem,
          d_v: dvSmem,
          shared_kv: Boolean(cfg.shared_kv),
          in_1cta_feasible: false,
          in_2cta_feasible: false,
          in_low64_feasible: false
        }
      },
      fa_kernel: {
        arch_gen: hw.arch_gen || 'GPU',
        fa_gen: hw.fa_gen || 'FA2',
        mma_inst: (String(hw.fa_gen || '') === 'FA4+' || String(hw.fa_gen || '') === 'FA5')
          ? 'tcgen05+ UMMA (sm_107)'
          : (has2Cta ? 'tcgen05.mma UMMA' : (hw.has_tma ? 'wgmma / mma.sync' : 'mma.sync')),
        async_copy: has2Cta ? 'TMA + DSMEM 2-CTA' : (hw.has_tma ? 'TMA Async' : 'cp.async'),
        optimal_cp: (tmemKib > 0 || smemKib <= 164) ? 1 : 2,
        ab_swap_mma_util: 1.0,
        ab_swap_ai_gain_pct: 0.0,
        ab_swap_recommended: false,
        tmem_verdict: {
          rf_spill_relief: tmemKib > 0 ? 5 : (rfKib >= 512 ? 4 : 0),
          sfu_wall_relief: (safeNum(hw.r_hw_fp8, 1024) <= 512 && hw.native_fp8) ? 5 : (tmemKib > 0 ? 2 : 1),
          smem_wall_relief: has2Cta ? 3 : 0,
          sparse_traversal_relief: 1
        }
      },
      operating_bounds: {
        g_min_mma: safePos(hw.mma_m, 128) / gcdInt(safePos(hw.mma_m, 128), Math.round(safePos(cfg.N_q, 1))),
        g_min_mma_one_tile: Math.ceil(safePos(hw.mma_m, 128) / safePos(cfg.N_q, 1)),
        g_min_ridge_1step: safePos(meta.ridge_fwd, 300) / 2.0,
        g_min_qouter_fwd: safePos(bwd.g_star_fwd, 51.8),
        g_min_qouter_bwd: safePos(cfg.B_k, 16) * safePos(bwd.g_over_bk_star, 0.87),
        bounds_scope: (safePos(cfg.tp_size, 1) * safePos(cfg.cp_size, 1) > 1) ? 'parallel_active' : 'single_gpu',
        active_tp: Math.max(1, Math.round(safePos(cfg.tp_size, 1))),
        active_cp: Math.max(1, Math.round(safePos(cfg.cp_size, 1))),
        b_max_vram: safeNum(result && result.memory_storage && result.memory_storage.bs_max_vram, 0),
        b_max_usable: safeNum(result && result.memory_storage && (result.memory_storage.bs_max_usable !== undefined ? result.memory_storage.bs_max_usable : result.memory_storage.bs_max_vram), 0),
        b_max_usable_single: safeNum(result && result.memory_storage && (result.memory_storage.bs_max_usable !== undefined ? result.memory_storage.bs_max_usable : result.memory_storage.bs_max_vram), 0),
        b_max_usable_active: safeNum(
          result && result.inference_parallel && result.inference_parallel.active && result.inference_parallel.active.bs_max_per_gpu,
          safeNum(result && result.memory_storage && (result.memory_storage.bs_max_usable !== undefined ? result.memory_storage.bs_max_usable : result.memory_storage.bs_max_vram), 0)
        ),
        b_max_prefetch_zero_stall: null,
        b_max_prefetch_zero_stall_active: null,
        b_max_prefetch_zero_stall_single: null,
        b_max_joint_zero_stall: null,
        b_max_joint_zero_stall_active: null,
        b_max_joint_zero_stall_single: null,
        recommended_tile: { Br: br, Bc: bc, c_p: 1, mode_label: '(' + br + ',' + bc + ')' }
      }
    };
  }

  // ===========================================================================
  // 6. renderHardwareEnvelope(container, result, hwMatrix, mode, tooltipEl)
  //    Modes: 'dual' (default) | 'multi_gpu' | 'polytope_2d'
  // ===========================================================================
  function renderHardwareEnvelope(container, result, hwMatrix, mode, tooltipEl) {
    if (!container || !result) return;

    var actualMode = mode;
    var actualTooltip = tooltipEl;
    if (mode && typeof mode !== 'string') {
      actualTooltip = mode;
      actualMode = 'dual';
    }
    var m = String(actualMode || 'dual').toLowerCase();
    if (m !== 'dual' && m !== 'multi_gpu' && m !== 'polytope_2d') {
      m = 'dual';
    }

    var cfg = result.cfg || {};
    var hw = result.hw || {};
    var meta = result.meta || {};
    var dec = result.fwd_decode || {};
    var bwd = result.bwd_train || {};
    var env = resolveEnvelopeData(result);
    var sfu = env.sfu || {};
    var onchip = env.onchip || {};
    var poly = env.polytope_2d || {};
    var fak = env.fa_kernel || {};
    var opb = env.operating_bounds || {};

    var W = 920;
    var H = 420;
    var svg = [];
    svg.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
      '" role="img" aria-label="多硬件微架构包络边界图">');
    svg.push('<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="var(--chart-bg)" />');

    // Compute exact symmetric Shared-KV max (d_k + d_v) for arbitrary (Br, Bc, double_buffer)
    var brAct = safePos(cfg.Br, 128);
    var bcAct = safePos(cfg.Bc, 64);
    var mBufAct = cfg.double_buffer !== false ? 2 : 1;
    var symFactor = (2.0 * brAct) / (2.0 * brAct + mBufAct * bcAct);
    var maxSumSep1 = safeNum(onchip.max_dk_dv_sep_1cta_cons, 392);
    var maxSumShared1 = Math.min(
      symFactor * safeNum(onchip.max_2dk_dv_shared_1cta_tight, 848),
      2.0 * safeNum(onchip.max_dk_acc_shared_1cta, 298.7)
    );
    var maxSumLow64 = (2.0 / 3.0) * safeNum(onchip.max_2dk_dv_shared_low64, 768);
    var maxSum2Cta = onchip.has_2cta_mma
      ? Math.min(
          symFactor * safeNum(onchip.max_2dk_dv_shared_2cta_tight, 1760),
          2.0 * safeNum(onchip.max_dk_acc_shared_2cta, 640)
        )
      : 0;

    var curSum = safePos(sfu.actual_dk_dv, safePos(cfg.d_k, 256) + safePos(cfg.d_v, 192));
    var curSfuPct = clamp(safeNum(dec.sfu_util_cap, 1.0) * 100.0, 0, 100);
    var actPrec = String(meta.effective_fwd_prec || 'FP8');

    // =========================================================================
    // MODE 1: 'dual' - Left SFU + SMEM Cutoff Ramp | Right On-Chip & FA Verdict
    // =========================================================================
    if (m === 'dual') {
      var lX = 10;
      var lW = 526;
      var lPlotX = 62;
      var lPlotY = 66;
      var lPlotW = 456;
      var lPlotH = 286;

      var xMin = 128;
      var xMax = (onchip.has_2cta_mma && maxSum2Cta > 1280) ? 1536 : 1280;
      function sxOf(dimSum) {
        return lPlotX + ((clamp(safeNum(dimSum, xMin), xMin, xMax) - xMin) / (xMax - xMin)) * lPlotW;
      }
      function syOf(pct) {
        return lPlotY + lPlotH - (clamp(safeNum(pct, 0), 0, 100) / 100.0) * lPlotH;
      }

      // Left container
      svg.push('<rect x="' + lX + '" y="10" width="' + lW + '" height="400" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
      svg.push('<text x="24" y="30" font-family="var(--font-sans)" font-size="11.8" font-weight="700" fill="var(--chart-text)">' +
        escXml((hw.short_name || 'GPU') + ' SFU 指数包络与反向 SMEM/TMEM 截断线') + '</text>');

      // Top inline legend (precisions)
      var precs = [
        { key: 'BF16', label: 'BF16', rHw: safePos(hw.r_hw_bf16, 512), peak: safePos(hw.bf16_tflops, 100), color: 'var(--chart-c2)', ok: true },
        { key: 'FP8', label: 'FP8', rHw: safePos(hw.r_hw_fp8, 1024), peak: safeNum(hw.fp8_tflops, 0), color: 'var(--chart-c1)', ok: Boolean(hw.native_fp8 && hw.fp8_tflops > 0) },
        { key: 'FP4', label: 'FP4', rHw: safePos(hw.r_hw_fp4, 2048), peak: safeNum(hw.fp4_tflops, 0), color: 'var(--chart-c3)', ok: Boolean(hw.native_fp4 && hw.fp4_tflops > 0) }
      ];
      var legX = 24;
      for (var pli = 0; pli < precs.length; pli++) {
        var pr = precs[pli];
        if (!pr.ok) continue;
        var isActP = (pr.key === actPrec);
        svg.push('<line x1="' + fx(legX) + '" y1="47" x2="' + fx(legX + 16) + '" y2="47" stroke="' + pr.color +
          '" stroke-width="' + (isActP ? '2.8' : '1.6') + '" ' + (isActP ? '' : 'stroke-dasharray="4,2" ') + '/>');
        var pLbl = pr.label + (isActP ? ' (当前)' : '');
        svg.push('<text x="' + fx(legX + 20) + '" y="50.5" font-family="var(--font-sans)" font-size="9.5" font-weight="' +
          (isActP ? '700' : '500') + '" fill="' + (isActP ? 'var(--chart-text)' : 'var(--chart-muted)') + '">' + escXml(pLbl) + '</text>');
        legX += 24 + estimateTextWidth(pLbl, 9.5) + 12;
      }
      svg.push('<rect x="' + fx(legX) + '" y="42" width="10" height="9" rx="2" fill="var(--color-pass)" fill-opacity="0.22" stroke="var(--color-pass)" stroke-width="0.9" />');
      svg.push('<text x="' + fx(legX + 14) + '" y="50.5" font-family="var(--font-sans)" font-size="9.4" fill="var(--chart-muted)">可行包络带</text>');

      // Plot surface
      svg.push('<rect x="' + lPlotX + '" y="' + lPlotY + '" width="' + lPlotW + '" height="' + lPlotH +
        '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

      // Shaded feasible band [dk_dv_85pct_active .. best feasible ceiling]
      var feasLo = safeNum(sfu.dk_dv_85pct_active, 435.2);
      var feasHi = onchip.has_2cta_mma
        ? maxSum2Cta
        : (safeNum(hw.smem_kib, 228) <= 164 ? Math.max(maxSumShared1, maxSumLow64) : maxSumShared1);
      if (feasHi > feasLo) {
        var bandX1 = sxOf(feasLo);
        var bandX2 = sxOf(feasHi);
        svg.push('<rect x="' + fx(bandX1) + '" y="' + lPlotY + '" width="' + fx(Math.max(2, bandX2 - bandX1)) + '" height="' + lPlotH +
          '" fill="var(--color-pass)" fill-opacity="0.09" />');
      }

      // Grid X ticks
      var xTicksD = (xMax > 1280)
        ? [128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536]
        : [128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280];
      for (var xi = 0; xi < xTicksD.length; xi++) {
        var xv = xTicksD[xi];
        var xp = sxOf(xv);
        svg.push('<line x1="' + fx(xp) + '" y1="' + lPlotY + '" x2="' + fx(xp) + '" y2="' + (lPlotY + lPlotH) +
          '" stroke="var(--chart-grid)" stroke-width="0.85" stroke-dasharray="2,3" />');
        svg.push('<text x="' + fx(xp) + '" y="' + (lPlotY + lPlotH + 14) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="9" fill="var(--chart-muted)">' + xv + '</text>');
      }

      // Grid Y ticks
      var yTicksD = [0, 20, 40, 60, 80, 100];
      for (var yi = 0; yi < yTicksD.length; yi++) {
        var yv = yTicksD[yi];
        var yp = syOf(yv);
        svg.push('<line x1="' + lPlotX + '" y1="' + fx(yp) + '" x2="' + (lPlotX + lPlotW) + '" y2="' + fx(yp) +
          '" stroke="var(--chart-grid)" stroke-width="0.85" stroke-dasharray="2,3" />');
        svg.push('<text x="' + (lPlotX - 7) + '" y="' + fx(yp + 3.5) +
          '" text-anchor="end" font-family="var(--font-mono)" font-size="9.2" fill="var(--chart-muted)">' + yv + '%</text>');
      }

      // 85% SFU engineering pass line
      var y85 = syOf(85);
      svg.push('<line x1="' + lPlotX + '" y1="' + fx(y85) + '" x2="' + (lPlotX + lPlotW) + '" y2="' + fx(y85) +
        '" stroke="var(--color-pass)" stroke-width="1.2" stroke-dasharray="4,3" stroke-opacity="0.8" />');
      svg.push('<text x="' + (lPlotX + 5) + '" y="' + fx(y85 - 4) +
        '" font-family="var(--font-mono)" font-size="8.6" font-weight="700" fill="var(--color-pass)">85% SFU 达标线</text>');

      // Vertical backward SMEM / TMEM cutoff walls
      var walls = [];
      if (maxSumSep1 >= xMin && maxSumSep1 <= xMax) {
        walls.push({ x: maxSumSep1, label: 'Sep-1CTA ' + Math.round(maxSumSep1), color: 'var(--color-warn)', dash: '4,3' });
      }
      if (safeNum(hw.smem_kib, 228) <= 164 && maxSumLow64 >= xMin && maxSumLow64 <= xMax) {
        walls.push({ x: maxSumLow64, label: 'Shared(64,32) ' + Math.round(maxSumLow64), color: 'var(--color-fail)', dash: '5,2' });
      } else if (maxSumShared1 >= xMin && maxSumShared1 <= xMax) {
        walls.push({ x: maxSumShared1, label: 'Shared-1CTA ' + Math.round(maxSumShared1), color: 'var(--color-fail)', dash: '5,2' });
      }
      if (onchip.has_2cta_mma && maxSum2Cta >= xMin) {
        walls.push({ x: Math.min(xMax, maxSum2Cta), label: '2-CTA ' + Math.round(maxSum2Cta), color: 'var(--chart-c1)', dash: '6,3' });
      }
      walls.sort(function (a, b) { return a.x - b.x; });
      var prevWallPx = -999;
      for (var wi = 0; wi < walls.length; wi++) {
        var wl = walls[wi];
        var wpx = sxOf(wl.x);
        svg.push('<line x1="' + fx(wpx) + '" y1="' + lPlotY + '" x2="' + fx(wpx) + '" y2="' + (lPlotY + lPlotH) +
          '" stroke="' + wl.color + '" stroke-width="1.5" stroke-dasharray="' + wl.dash + '" />');
        var wy = (Math.abs(wpx - prevWallPx) < 92) ? (lPlotY + 26) : (lPlotY + 8);
        prevWallPx = wpx;
        var wEst = Math.max(66, estimateTextWidth(wl.label, 8.2) + 10);
        var wBx = clamp(wpx - wEst / 2, lPlotX + 2, lPlotX + lPlotW - wEst - 2);
        svg.push('<rect x="' + fx(wBx) + '" y="' + wy + '" width="' + fx(wEst) + '" height="14" rx="3" fill="var(--chart-bg)" fill-opacity="0.93" stroke="' +
          wl.color + '" stroke-opacity="0.6" stroke-width="0.9" />');
        svg.push('<text x="' + fx(wBx + wEst / 2) + '" y="' + (wy + 10) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.2" font-weight="700" fill="' + wl.color + '">' +
          escXml(wl.label) + '</text>');
      }

      // Draw SFU ramp curves for each supported precision
      for (var pi = 0; pi < precs.length; pi++) {
        var pc = precs[pi];
        if (!pc.ok) continue;
        var knee = pc.rHw / 2.0;
        var isAct = (pc.key === actPrec);
        var yStart = Math.min(100, (2.0 * xMin / pc.rHw) * 100.0);
        var dPath = 'M ' + fx(sxOf(xMin)) + ' ' + fx(syOf(yStart));
        if (knee > xMin && knee < xMax) {
          dPath += ' L ' + fx(sxOf(knee)) + ' ' + fx(syOf(100));
        }
        var yEnd = Math.min(100, (2.0 * xMax / pc.rHw) * 100.0);
        dPath += ' L ' + fx(sxOf(xMax)) + ' ' + fx(syOf(yEnd));
        svg.push('<path d="' + dPath + '" fill="none" stroke="' + pc.color + '" stroke-width="' +
          (isAct ? '2.8' : '1.7') + '" ' + (isAct ? '' : 'stroke-dasharray="5,3" stroke-opacity="0.72" ') + '/>');

        if (knee >= xMin && knee <= xMax) {
          svg.push('<circle cx="' + fx(sxOf(knee)) + '" cy="' + fx(syOf(100)) + '" r="' + (isAct ? '4.8' : '3.6') +
            '" fill="var(--chart-bg)" stroke="' + pc.color + '" stroke-width="2"' +
            ttAttrs((hw.short_name || 'GPU') + ' ' + pc.label + ' SFU 拐点', [
              ['平衡下界 (d_k+d_v)*', fmtNum(knee, 1) + ' (R_HW=' + pc.rHw + ')'],
              ['85% 工程门槛', fmtNum(knee * 0.85, 1)],
              ['峰值算力', fmtCompact(pc.peak) + ' TFLOPS'],
              ['有效 SFU 吞吐', fmtNum(pc.peak / pc.rHw, 2) + ' TExp/s']
            ]) + ' />');
        }
      }

      // Current config marker
      var curX = sxOf(curSum);
      var curY = syOf(curSfuPct);
      var curColor = curSfuPct >= 85 ? 'var(--color-pass)' : (curSfuPct >= 60 ? 'var(--color-warn)' : 'var(--color-fail)');
      svg.push('<line x1="' + fx(curX) + '" y1="' + lPlotY + '" x2="' + fx(curX) + '" y2="' + (lPlotY + lPlotH) +
        '" stroke="' + curColor + '" stroke-width="1.3" stroke-dasharray="3,3" stroke-opacity="0.75" />');
      svg.push('<g' + ttAttrs('当前配置落点 (' + actPrec + ')', [
        ['d_k + d_v', Math.round(curSum) + ' (d_k=' + safeNum(cfg.d_k, 0) + ', d_v=' + safeNum(cfg.d_v, 0) + ')'],
        ['SFU 利用率上限', fmtNum(curSfuPct, 1) + '% (' + fmtCompact(sfu.sfu_tflops_cap) + ' TF)'],
        ['(d_k+d_v)* 平衡点', fmtNum(sfu.dk_dv_star_eff_active, 1) + ' (原始 ' + fmtNum(sfu.dk_dv_star_raw_active, 1) + ')'],
        ['1-CTA Bwd SMEM', fmtNum(onchip.bwd_1cta_smem_cons_kib, 0) + ' / ' + Math.round(onchip.smem_1cta_kib) + ' KiB'],
        ['2-CTA 适配', onchip.has_2cta_mma ? (onchip.bwd_2cta_fits ? 'PASS (' + fmtNum(onchip.bwd_2cta_per_sm_smem_kib, 0) + 'K/SM)' : 'SPILL') : '无 2-CTA']
      ]) + '>');
      svg.push('<circle cx="' + fx(curX) + '" cy="' + fx(curY) + '" r="10.5" fill="' + curColor + '" fill-opacity="0.18" />');
      svg.push('<circle cx="' + fx(curX) + '" cy="' + fx(curY) + '" r="5.5" fill="' + curColor + '" stroke="var(--chart-bg)" stroke-width="2" />');
      svg.push('</g>');

      var curPillTxt = '当前 ' + Math.round(curSum) + ' (' + fmtNum(curSfuPct, 0) + '%)';
      var curPillW = Math.max(84, estimateTextWidth(curPillTxt, 8.8) + 14);
      var curPillX = clamp(curX - curPillW / 2, lPlotX + 4, lPlotX + lPlotW - curPillW - 4);
      var curPillY = (curY > lPlotY + 46) ? (curY - 26) : (curY + 14);
      svg.push('<rect x="' + fx(curPillX) + '" y="' + fx(curPillY) + '" width="' + fx(curPillW) + '" height="16" rx="8" fill="var(--chart-bg)" stroke="' +
        curColor + '" stroke-width="1.2" />');
      svg.push('<text x="' + fx(curPillX + curPillW / 2) + '" y="' + fx(curPillY + 11) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.8" font-weight="700" fill="' + curColor + '">' +
        escXml(curPillTxt) + '</text>');

      // Canonical arch markers at bottom edge
      var archMarks = [
        { s: 256, lbl: 'GQA', dy: 0 },
        { s: 448, lbl: 'MSA2', dy: 0 },
        { s: 960, lbl: 'Pow2', dy: 0 },
        { s: 1024, lbl: 'V4', dy: -11 },
        { s: 1088, lbl: 'MLA', dy: 0 }
      ];
      for (var ami = 0; ami < archMarks.length; ami++) {
        var am = archMarks[ami];
        var amx = sxOf(am.s);
        svg.push('<line x1="' + fx(amx) + '" y1="' + (lPlotY + lPlotH - 5 + am.dy) + '" x2="' + fx(amx) + '" y2="' + (lPlotY + lPlotH) +
          '" stroke="var(--chart-axis)" stroke-width="1.1" stroke-opacity="' + (am.dy < 0 ? '0.65' : '1') + '" />');
        svg.push('<text x="' + fx(amx) + '" y="' + (lPlotY + lPlotH - 8 + am.dy) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8" fill="var(--chart-muted)">' + escXml(am.lbl) + '</text>');
      }

      svg.push('<text x="' + fx(lPlotX + lPlotW / 2) + '" y="394" text-anchor="middle" font-family="var(--font-sans)" font-size="10.2" font-weight="600" fill="var(--chart-muted)">' +
        svgSub('头维度之和 d_k + d_v (左侧受 SFU 限制, 右侧受反向 SMEM/TMEM 限制)') + '</text>');
      svg.push('<text x="24" y="' + fx(lPlotY + lPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 24 ' +
        fx(lPlotY + lPlotH / 2) + ')" font-family="var(--font-sans)" font-size="10" font-weight="600" fill="var(--chart-muted)">' +
        escXml('SFU 限制下有效 TC 利用率 (%)') + '</text>');

      // =====================================================================
      // RIGHT PANEL (Dual mode): On-Chip Memory Hierarchy + FA Verdict
      // =====================================================================
      var rX = 548;
      var rW = 362;
      svg.push('<rect x="' + rX + '" y="10" width="' + rW + '" height="400" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
      svg.push('<text x="' + (rX + 14) + '" y="30" font-family="var(--font-sans)" font-size="11.6" font-weight="700" fill="var(--chart-text)">片上存储金字塔与 FA 代际包络</text>');
      var totBadge = renderPillBadge(rX + rW - 14, 16, '单 SM ' + Math.round(onchip.total_onchip_1cta_kib) + 'K', 'var(--chart-c1)', true);
      svg.push(totBadge.svg);

      var maxMemBar = Math.max(512, onchip.cta2_tmem_kib || 0, onchip.cta2_smem_kib || 0, onchip.rf_kib || 256, onchip.bwd_1cta_smem_cons_kib || 0, onchip.bwd_1cta_acc_kib || 0);
      var mBarX = rX + 94;
      var mBarW = 162;
      var hasTmem = onchip.tmem_1cta_kib > 0;

      var memRows = [
        {
          name: (hw.sram_label && hw.sram_label.indexOf('LDS') >= 0) ? 'LDS (1-CTA)' : ((hw.sram_label && hw.sram_label.indexOf('UB') >= 0) ? 'UB/L1 (SRAM)' : 'SMEM (1-CTA)'),
          cap: onchip.smem_1cta_kib,
          used: onchip.bwd_1cta_smem_cons_kib,
          color: onchip.bwd_1cta_smem_tight_kib > onchip.smem_1cta_kib ? 'var(--color-fail)' : (onchip.bwd_1cta_smem_cons_kib > onchip.smem_1cta_kib ? 'var(--color-warn)' : 'var(--color-pass)'),
          valTxt: fmtNum(onchip.bwd_1cta_smem_cons_kib, 0) + ' / ' + Math.round(onchip.smem_1cta_kib) + 'K',
          note: '反向 SMEM 保守占用 vs 单 SM 上限'
        },
        {
          name: 'TMEM (张量)',
          cap: hasTmem ? onchip.tmem_1cta_kib : 0,
          used: hasTmem ? onchip.bwd_1cta_acc_kib : 0,
          color: hasTmem ? (onchip.bwd_1cta_acc_kib <= onchip.tmem_1cta_kib ? 'var(--chart-c3)' : 'var(--color-warn)') : 'var(--chart-muted)',
          valTxt: hasTmem ? (fmtNum(onchip.bwd_1cta_acc_kib, 0) + ' / ' + Math.round(onchip.tmem_1cta_kib) + 'K') : '0K (无 TMEM)',
          note: hasTmem ? ('片上 ' + Math.round(onchip.tmem_1cta_kib) + 'K TMEM 承接累加器, 释放 RF') : '该架构无独立 TMEM, 累加器落入 RF'
        },
        {
          name: 'RF (寄存器)',
          cap: onchip.rf_kib,
          used: hasTmem ? Math.min(80, onchip.rf_kib) : onchip.bwd_1cta_acc_kib,
          color: hasTmem ? 'var(--color-pass)' : (onchip.bwd_1cta_acc_kib > onchip.rf_kib ? 'var(--color-fail)' : 'var(--chart-c2)'),
          valTxt: hasTmem ? ('<80 / ' + Math.round(onchip.rf_kib) + 'K') : (fmtNum(onchip.bwd_1cta_acc_kib, 0) + ' / ' + Math.round(onchip.rf_kib) + 'K'),
          note: hasTmem ? 'TMEM 卸载后单线程 <80 regs, 零溢出' : '单线程 <=255 regs 硬红线 (AMD 512K VGPR+AGPR)'
        },
        {
          name: onchip.has_2cta_mma ? '2-CTA SMEM' : '(64,32) Tile',
          cap: onchip.has_2cta_mma ? onchip.cta2_smem_kib : onchip.smem_1cta_kib,
          used: onchip.has_2cta_mma ? onchip.bwd_1cta_smem_tight_kib : safeNum(bwd.smem_low_tile && bwd.smem_low_tile.smem_tight_kib, 92),
          color: onchip.has_2cta_mma ? (onchip.bwd_2cta_fits ? 'var(--chart-c1)' : 'var(--color-fail)') : (safeNum(bwd.smem_low_tile && bwd.smem_low_tile.smem_tight_kib, 92) <= onchip.smem_1cta_kib ? 'var(--color-pass)' : 'var(--color-fail)'),
          valTxt: onchip.has_2cta_mma
            ? (fmtNum(onchip.bwd_2cta_per_sm_smem_kib, 0) + 'K/SM (' + Math.round(onchip.cta2_smem_kib) + 'K)')
            : (fmtNum(safeNum(bwd.smem_low_tile && bwd.smem_low_tile.smem_tight_kib, 92), 0) + ' / ' + Math.round(onchip.smem_1cta_kib) + 'K'),
          note: onchip.has_2cta_mma
            ? ('cta_group::2 双 SM 池化 ' + Math.round(onchip.cta2_smem_kib) + 'K SMEM + ' + Math.round(onchip.cta2_tmem_kib) + 'K TMEM')
            : '低端卡缩小至 (64,32) 双缓冲 SMEM 占用'
        }
      ];

      for (var mri = 0; mri < memRows.length; mri++) {
        var mr = memRows[mri];
        var my = 48 + mri * 36;
        svg.push('<g' + ttAttrs(mr.name, [
          ['占用 / 上限', mr.valTxt],
          ['微架构说明', mr.note]
        ]) + '>');
        svg.push('<text x="' + (rX + 14) + '" y="' + (my + 13) + '" font-family="var(--font-sans)" font-size="9.6" font-weight="600" fill="var(--chart-text)">' + escXml(mr.name) + '</text>');
        svg.push('<rect x="' + mBarX + '" y="' + (my + 2) + '" width="' + mBarW + '" height="14" rx="3" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');
        if (mr.cap > 0) {
          var capW = clamp((mr.cap / maxMemBar) * mBarW, 2, mBarW);
          svg.push('<rect x="' + mBarX + '" y="' + (my + 2) + '" width="' + fx(capW) + '" height="14" rx="3" fill="var(--chart-axis)" fill-opacity="0.18" />');
          var useW = clamp((mr.used / maxMemBar) * mBarW, 2, mBarW);
          svg.push('<rect x="' + mBarX + '" y="' + (my + 3) + '" width="' + fx(useW) + '" height="12" rx="2.5" fill="' + mr.color + '" fill-opacity="0.86" />');
          svg.push('<line x1="' + fx(mBarX + capW) + '" y1="' + my + '" x2="' + fx(mBarX + capW) + '" y2="' + (my + 18) + '" stroke="var(--chart-text)" stroke-width="1.3" />');
        }
        svg.push('<text x="' + (rX + rW - 12) + '" y="' + (my + 13) + '" text-anchor="end" font-family="var(--font-mono)" font-size="8.8" font-weight="700" fill="var(--chart-text)">' + escXml(mr.valTxt) + '</text>');
        svg.push('</g>');
      }

      // Divider
      svg.push('<line x1="' + (rX + 14) + '" y1="196" x2="' + (rX + rW - 14) + '" y2="196" stroke="var(--chart-grid)" stroke-width="1" />');

      // FA Kernel Capability Chips (2x2)
      svg.push('<text x="' + (rX + 14) + '" y="214" font-family="var(--font-sans)" font-size="10.8" font-weight="700" fill="var(--chart-text)">FlashAttention 代际与四重墙缓解度</text>');
      var capChips = [
        { k: 'FA 代际', v: String(fak.fa_gen || hw.fa_gen || 'FA2') },
        { k: 'MMA 指令', v: String(fak.mma_inst || 'mma.sync') },
        { k: '异步搬运', v: String(fak.async_copy || 'cp.async') },
        { k: 'Bwd c_p', v: 'c_p=' + safePos(fak.optimal_cp, 1) + ' | SFU ' + fmtNum(sfu.raw_texps, 1) + 'T' }
      ];
      var chipW = (rW - 36) / 2;
      for (var cci = 0; cci < capChips.length; cci++) {
        var cc = capChips[cci];
        var ccx = rX + 14 + (cci % 2) * (chipW + 8);
        var ccy = 223 + Math.floor(cci / 2) * 32;
        svg.push('<rect x="' + fx(ccx) + '" y="' + ccy + '" width="' + fx(chipW) + '" height="26" rx="5" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');
        svg.push('<text x="' + fx(ccx + 8) + '" y="' + (ccy + 11) + '" font-family="var(--font-sans)" font-size="8.2" fill="var(--chart-muted)">' + svgSub(cc.k) + '</text>');
        svg.push('<text x="' + fx(ccx + 8) + '" y="' + (ccy + 22) + '" font-family="var(--font-mono)" font-size="8.8" font-weight="700" fill="var(--chart-text)">' + svgSub(cc.v) + '</text>');
      }

      // 4-Wall Relief Verdict Bars (0..5)
      var tv = fak.tmem_verdict || {};
      var verdicts = [
        { name: 'RF 溢出墙', score: clamp(safeNum(tv.rf_spill_relief, 0), 0, 5), tag: hasTmem ? 'TMEM 彻底破解' : (onchip.rf_kib >= 512 ? '512K RF 缓解' : '易触发 Spill') },
        { name: 'SFU 指数墙', score: clamp(safeNum(tv.sfu_wall_relief, 1), 0, 5), tag: safeNum(tv.sfu_wall_relief, 1) >= 5 ? '2x SFU 破解' : (sfu.poly_exp2_applicable ? 'FA4 多项式缓解' : '需宽头摊薄') },
        { name: 'SMEM 操作数墙', score: clamp(safeNum(tv.smem_wall_relief, 0), 0, 5), tag: onchip.has_2cta_mma ? (onchip.smem_1cta_kib >= 300 ? (Math.round(onchip.smem_1cta_kib) + 'K+2-CTA ' + Math.round(onchip.cta2_smem_kib) + 'K') : ('需 2-CTA ' + Math.round(onchip.cta2_smem_kib) + 'K')) : (onchip.smem_1cta_kib + 'K 锁死') },
        { name: '稀疏 O_buf/Sink', score: clamp(safeNum(tv.sparse_traversal_relief, 1), 0, 5), tag: '算法协同主导' }
      ];
      for (var vi = 0; vi < verdicts.length; vi++) {
        var vd = verdicts[vi];
        var vy = 296 + vi * 20;
        var vCol = vd.score >= 4 ? 'var(--color-pass)' : (vd.score >= 2 ? 'var(--color-warn)' : 'var(--color-fail)');
        svg.push('<text x="' + (rX + 14) + '" y="' + (vy + 10) + '" font-family="var(--font-sans)" font-size="9" font-weight="600" fill="var(--chart-text)">' + escXml(vd.name) + '</text>');
        var vbX = rX + 104;
        var vbW = 110;
        svg.push('<rect x="' + vbX + '" y="' + (vy + 2) + '" width="' + vbW + '" height="9" rx="4.5" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="0.9" />');
        if (vd.score > 0) {
          svg.push('<rect x="' + vbX + '" y="' + (vy + 2) + '" width="' + fx((vd.score / 5.0) * vbW) + '" height="9" rx="4.5" fill="' + vCol + '" fill-opacity="0.86" />');
        }
        svg.push('<text x="' + (vbX + vbW + 7) + '" y="' + (vy + 10) + '" font-family="var(--font-mono)" font-size="8.6" font-weight="700" fill="' + vCol + '">' + vd.score + '/5</text>');
        svg.push('<text x="' + (rX + rW - 12) + '" y="' + (vy + 10) + '" text-anchor="end" font-family="var(--font-sans)" font-size="8.4" fill="var(--chart-muted)">' + escXml(vd.tag) + '</text>');
      }

      // Microarch footer callout
      var footMsg = hasTmem
        ? 'PTX 铁律: TMA 禁直写 TMEM; a_src=TMEM 禁转置 (c_p>=1)'
        : (fak.ab_swap_recommended
          ? ('AB Swap 可救 MMA 至 ' + fmtNum(safeNum(fak.ab_swap_mma_util, 1) * 100, 0) + '%, 但 HBM AI 增益 0%')
          : ('当前包络: ' + String(hw.sram_label || ('SMEM ' + Math.round(onchip.smem_1cta_kib) + 'K')) + ' | M=' + safePos(hw.mma_m, 128)));
      svg.push('<rect x="' + (rX + 14) + '" y="380" width="' + (rW - 28) + '" height="22" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');
      svg.push('<text x="' + (rX + 22) + '" y="394.5" font-family="var(--font-mono)" font-size="8.4" fill="var(--chart-muted)">' + svgSub(footMsg) + '</text>');
    }

    // =========================================================================
    // MODE 2: 'multi_gpu' - Cross-Hardware SFU Ramp + Bwd SMEM Cutoff Frontier
    // =========================================================================
    else if (m === 'multi_gpu') {
      var mPadL = 62;
      var mPadR = 160;
      var mPadT = 62;
      var mPadB = 52;
      var mPlotW = W - mPadL - mPadR;
      var mPlotH = H - mPadT - mPadB;
      var mxMin = 128;
      var mxMax = 1536;

      function mxOf(v) {
        return mPadL + ((clamp(safeNum(v, mxMin), mxMin, mxMax) - mxMin) / (mxMax - mxMin)) * mPlotW;
      }
      function myOf(p) {
        return mPadT + mPlotH - (clamp(safeNum(p, 0), 0, 100) / 100.0) * mPlotH;
      }

      svg.push('<text x="20" y="28" font-family="var(--font-sans)" font-size="12.2" font-weight="700" fill="var(--chart-text)">' +
        escXml('跨代 GPU / NPU 包络前沿: SFU 指数爬坡 vs 反向 SMEM/TMEM 硬截断 (实线=片上安全, 虚线=溢出区)') + '</text>');
      svg.push('<text x="20" y="45" font-family="var(--font-sans)" font-size="9.6" fill="var(--chart-muted)">' +
        escXml('纵轴为 SFU 限制下有效 Tensor Core 利用率 (%), 实心端点为该卡 Shared-KV 反向 SMEM/TMEM 上限') + '</text>');

      svg.push('<rect x="' + mPadL + '" y="' + mPadT + '" width="' + mPlotW + '" height="' + mPlotH +
        '" rx="4" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');

      var mxTicks = [128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536];
      for (var mxi = 0; mxi < mxTicks.length; mxi++) {
        var mxv = mxTicks[mxi];
        var mxp = mxOf(mxv);
        svg.push('<line x1="' + fx(mxp) + '" y1="' + mPadT + '" x2="' + fx(mxp) + '" y2="' + (mPadT + mPlotH) +
          '" stroke="var(--chart-grid)" stroke-width="0.85" stroke-dasharray="2,3" />');
        svg.push('<text x="' + fx(mxp) + '" y="' + (mPadT + mPlotH + 15) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="9" fill="var(--chart-muted)">' + mxv + '</text>');
      }
      var myTicks = [0, 20, 40, 60, 80, 100];
      for (var myi = 0; myi < myTicks.length; myi++) {
        var myv = myTicks[myi];
        var myp = myOf(myv);
        svg.push('<line x1="' + mPadL + '" y1="' + fx(myp) + '" x2="' + (mPadL + mPlotW) + '" y2="' + fx(myp) +
          '" stroke="var(--chart-grid)" stroke-width="0.85" stroke-dasharray="2,3" />');
        svg.push('<text x="' + (mPadL - 7) + '" y="' + fx(myp + 3.5) +
          '" text-anchor="end" font-family="var(--font-mono)" font-size="9.2" fill="var(--chart-muted)">' + myv + '%</text>');
      }

      // 85% threshold
      var my85 = myOf(85);
      svg.push('<line x1="' + mPadL + '" y1="' + fx(my85) + '" x2="' + (mPadL + mPlotW) + '" y2="' + fx(my85) +
        '" stroke="var(--color-pass)" stroke-width="1.2" stroke-dasharray="5,3" />');
      svg.push('<text x="' + (mPadL + 6) + '" y="' + fx(my85 - 4) +
        '" font-family="var(--font-mono)" font-size="8.6" font-weight="700" fill="var(--color-pass)">85% SFU 达标门槛</text>');

      // Canonical reference frontiers + active GPU frontier
      var actCeil = onchip.has_2cta_mma
        ? maxSum2Cta
        : (safeNum(hw.smem_kib, 228) <= 164 ? Math.max(maxSumShared1, maxSumLow64) : maxSumShared1);

      var frontiers = [
        { id: 'rubin_fp4', label: (hw.id === 'rubin_sxm' ? 'Rubin NVL8 FP4 (2-CTA)' : 'Vera Rubin FP4 (2-CTA)'), rHw: 2048, peak: (hw.id === 'rubin_sxm' ? 33750 : 35000), ceil: 1451, tileNote: '2-CTA 656K/576K (sm_107)', color: 'var(--chart-c1)', isActive: ((hw.id === 'vera_rubin_nvl72' || hw.id === 'rubin_sxm') && actPrec === 'FP4') },
        { id: 'b300_fp4', label: 'B300/GB300 FP4 (2-CTA)', rHw: (hw.id === 'gb300_nvl72' ? 1440 : 1600), peak: 15000, ceil: 1173, tileNote: '2-CTA 456K/512K', color: 'var(--chart-c3)', isActive: ((hw.id === 'b300_sxm' || hw.id === 'gb300_nvl72') && actPrec === 'FP4') },
        { id: 'b300_fp8', label: 'B300/GB300 FP8 (2x)', rHw: 480, peak: (hw.id === 'gb300_nvl72' ? 5000 : 4500), ceil: 1173, tileNote: '1-CTA 565 / 2-CTA 1173', color: 'var(--chart-c2)', isActive: ((hw.id === 'b300_sxm' || hw.id === 'gb300_nvl72') && actPrec === 'FP8') },
        { id: 'mi355x_fp4', label: 'MI355X MXFP4 (160K)', rHw: 1024, peak: 10066, ceil: 832, tileNote: '64x32 160K LDS + 512K RF', color: 'var(--chart-c5)', isActive: (hw.id === 'mi355x_oam' && actPrec === 'FP4') },
        { id: 'h800_fp8', label: 'H800/B200/GB200 FP8', rHw: 1024, peak: (hw.id === 'gb200_nvl72' ? 5000 : 1979), ceil: 565, tileNote: '1-CTA 228K SMEM', color: 'var(--chart-c4)', isActive: ((hw.id === 'h800_sxm' || hw.id === 'h100_sxm' || hw.id === 'h200_sxm' || hw.id === 'b200_sxm' || hw.id === 'gb200_nvl72') && actPrec === 'FP8') },
        { id: 'a950_fp8', label: 'Ascend 950DT FP8', rHw: 512, peak: 1000, ceil: 640, tileNote: '256K UB/L1', color: 'var(--chart-c2)', isActive: (hw.id === 'ascend_950dt' && actPrec === 'FP8') },
        { id: 'pro100k_fp8', label: 'PRO 6000/L40S 100K', rHw: 1024, peak: 1007.6, ceil: 512, tileNote: '64x32 100K SMEM', color: 'var(--chart-c6)', isActive: ((hw.id === 'rtx_pro_6000_bw' || hw.id === 'rtx_pro_5000_bw' || hw.id === 'l40s_pcie') && actPrec === 'FP8') }
      ];

      var hasActiveMatched = false;
      for (var fi = 0; fi < frontiers.length; fi++) {
        if (frontiers[fi].isActive) hasActiveMatched = true;
      }
      if (!hasActiveMatched) {
        frontiers.unshift({
          id: 'active_hw',
          label: (hw.short_name || 'GPU') + ' ' + actPrec + ' (当前)',
          rHw: safePos(meta.r_hw_fwd, 1024),
          peak: safePos(meta.peak_fwd_tflops, 500),
          ceil: clamp(actCeil, 200, mxMax),
          tileNote: String(hw.sram_label || ('SMEM ' + Math.round(onchip.smem_1cta_kib) + 'K')),
          color: 'var(--chart-c1)',
          isActive: true
        });
      }

      var rightLbls = [];
      for (var fr = 0; fr < frontiers.length; fr++) {
        var f = frontiers[fr];
        var kneeF = f.rHw / 2.0;
        var ceilC = clamp(f.ceil, mxMin, mxMax);

        function evalPct(xVal) { return Math.min(100.0, (2.0 * xVal / f.rHw) * 100.0); }

        // Solid feasible path [mxMin .. ceilC]
        var solidPts = [mxMin];
        if (kneeF > mxMin && kneeF < ceilC) solidPts.push(kneeF);
        solidPts.push(ceilC);
        var dSolid = '';
        for (var sp = 0; sp < solidPts.length; sp++) {
          dSolid += (sp === 0 ? 'M ' : ' L ') + fx(mxOf(solidPts[sp])) + ' ' + fx(myOf(evalPct(solidPts[sp])));
        }
        svg.push('<path d="' + dSolid + '" fill="none" stroke="' + f.color + '" stroke-width="' +
          (f.isActive ? '3.0' : '1.9') + '" stroke-opacity="' + (f.isActive ? '1' : '0.82') + '" />');

        // Dashed spill path [ceilC .. mxMax]
        if (ceilC < mxMax) {
          var spillPts = [ceilC];
          if (kneeF > ceilC && kneeF < mxMax) spillPts.push(kneeF);
          spillPts.push(mxMax);
          var dSpill = '';
          for (var spp = 0; spp < spillPts.length; spp++) {
            dSpill += (spp === 0 ? 'M ' : ' L ') + fx(mxOf(spillPts[spp])) + ' ' + fx(myOf(evalPct(spillPts[spp])));
          }
          svg.push('<path d="' + dSpill + '" fill="none" stroke="' + f.color + '" stroke-width="1.3" stroke-dasharray="4,4" stroke-opacity="0.42" />');
        }

        // Cutoff end-cap dot
        var ceilY = myOf(evalPct(ceilC));
        var effAtCur = evalPct(curSum);
        svg.push('<circle cx="' + fx(mxOf(ceilC)) + '" cy="' + fx(ceilY) + '" r="' + (f.isActive ? '5.2' : '4.0') +
          '" fill="' + f.color + '" stroke="var(--chart-bg)" stroke-width="1.8"' +
          ttAttrs(f.label, [
            ['SFU 平衡点 (d_k+d_v)*', fmtNum(kneeF, 1) + ' (R_HW=' + f.rHw + ')'],
            ['Bwd Shared-KV 截断上限', Math.round(f.ceil) + ' (' + f.tileNote + ')'],
            ['当前配置 SFU 利用率', fmtNum(effAtCur, 1) + '% (' + fmtCompact(f.peak * effAtCur / 100.0) + ' TF)'],
            ['当前配置片上状态', curSum <= f.ceil ? 'PASS (片上可行)' : 'SPILL (超出截断线)']
          ]) + ' />');

        rightLbls.push({
          y: myOf(evalPct(mxMax)) + (fr - 2.5) * 3,
          text: f.label,
          sub: 'ceil=' + Math.round(f.ceil),
          color: f.color,
          bold: f.isActive
        });
      }

      // De-conflict right labels
      rightLbls.sort(function (a, b) { return a.y - b.y; });
      for (var rl1 = 0; rl1 < rightLbls.length; rl1++) {
        var minY1 = rl1 === 0 ? (mPadT + 14) : (rightLbls[rl1 - 1].placedY + 28);
        rightLbls[rl1].placedY = Math.max(minY1, rightLbls[rl1].y);
      }
      for (var rl2 = rightLbls.length - 1; rl2 >= 0; rl2--) {
        var maxY2 = rl2 === rightLbls.length - 1 ? (mPadT + mPlotH - 12) : (rightLbls[rl2 + 1].placedY - 28);
        if (rightLbls[rl2].placedY > maxY2) rightLbls[rl2].placedY = maxY2;
      }
      for (var rl3 = 0; rl3 < rightLbls.length; rl3++) {
        var rlb = rightLbls[rl3];
        svg.push('<circle cx="' + (mPadL + mPlotW + 10) + '" cy="' + fx(rlb.placedY - 2) + '" r="3.5" fill="' + rlb.color + '" />');
        svg.push('<text x="' + (mPadL + mPlotW + 18) + '" y="' + fx(rlb.placedY + 1) +
          '" font-family="var(--font-sans)" font-size="' + (rlb.bold ? '9.4' : '8.8') +
          '" font-weight="' + (rlb.bold ? '700' : '500') + '" fill="' + rlb.color + '">' + escXml(rlb.text) + '</text>');
        svg.push('<text x="' + (mPadL + mPlotW + 18) + '" y="' + fx(rlb.placedY + 12) +
          '" font-family="var(--font-mono)" font-size="8.1" fill="var(--chart-muted)">' + escXml(rlb.sub) + '</text>');
      }

      // Canonical architecture vertical guides
      var mMarks = [
        { s: 256, lbl: 'GQA 256', dy: 0 },
        { s: 448, lbl: 'MSA2 448', dy: 0 },
        { s: 960, lbl: 'Pow2 960', dy: 0 },
        { s: 1024, lbl: 'V4 1024', dy: -12 },
        { s: 1088, lbl: 'MLA 1088', dy: 0 }
      ];
      for (var mmi = 0; mmi < mMarks.length; mmi++) {
        var mm = mMarks[mmi];
        var mmx = mxOf(mm.s);
        svg.push('<line x1="' + fx(mmx) + '" y1="' + mPadT + '" x2="' + fx(mmx) + '" y2="' + (mPadT + mPlotH) +
          '" stroke="var(--chart-axis)" stroke-width="1" stroke-dasharray="3,4" stroke-opacity="0.45" />');
        svg.push('<text x="' + fx(mmx) + '" y="' + (mPadT + mPlotH - 7 + mm.dy) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.2" fill="var(--chart-muted)">' + escXml(mm.lbl) + '</text>');
      }

      // Active config vertical cursor
      var mCurX = mxOf(curSum);
      var mCurY = myOf(curSfuPct);
      svg.push('<line x1="' + fx(mCurX) + '" y1="' + mPadT + '" x2="' + fx(mCurX) + '" y2="' + (mPadT + mPlotH) +
        '" stroke="var(--color-pass)" stroke-width="1.8" stroke-opacity="0.8" />');
      svg.push('<circle cx="' + fx(mCurX) + '" cy="' + fx(mCurY) + '" r="6" fill="var(--color-pass)" stroke="var(--chart-bg)" stroke-width="2" />');
      var mCurBadge = renderPillBadge(clamp(mCurX, mPadL + 46, mPadL + mPlotW - 46) + 46, mPadT + 8,
        '当前 d_k+d_v=' + Math.round(curSum), 'var(--color-pass)', true);
      svg.push(mCurBadge.svg);

      svg.push('<text x="' + fx(mPadL + mPlotW / 2) + '" y="404" text-anchor="middle" font-family="var(--font-sans)" font-size="10.4" font-weight="600" fill="var(--chart-muted)">' +
        svgSub('头维度之和 d_k + d_v (圆点右侧虚线为反向 SMEM/TMEM 溢出区)') + '</text>');
      svg.push('<text x="20" y="' + fx(mPadT + mPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 20 ' +
        fx(mPadT + mPlotH / 2) + ')" font-family="var(--font-sans)" font-size="10.2" font-weight="600" fill="var(--chart-muted)">' +
        escXml('SFU 限制下有效 TC 利用率 (%)') + '</text>');
    }

    // =========================================================================
    // MODE 3: 'polytope_2d' - Live 2D (d_k, d_v) Feasible Operating Envelope
    // =========================================================================
    else {
      var pBoxX = 10;
      var pBoxW = 538;
      var pPlotX = 64;
      var pPlotY = 62;
      var pPlotW = 466;
      var pPlotH = 296;
      var dMin = 64;
      var dMax = 640;

      function pxRaw(dk) {
        return pPlotX + ((safeNum(dk, dMin) - dMin) / (dMax - dMin)) * pPlotW;
      }
      function pyRaw(dv) {
        return pPlotY + pPlotH - ((safeNum(dv, dMin) - dMin) / (dMax - dMin)) * pPlotH;
      }
      function pxOf(dk) {
        return pxRaw(clamp(safeNum(dk, dMin), dMin, dMax));
      }
      function pyOf(dv) {
        return pyRaw(clamp(safeNum(dv, dMin), dMin, dMax));
      }
      function polyVertXY(v) {
        var xVal = Array.isArray(v) ? v[0] : (v && v.x !== undefined ? v.x : v.d_k);
        var yVal = Array.isArray(v) ? v[1] : (v && v.y !== undefined ? v.y : v.d_v);
        return [pxRaw(xVal), pyRaw(yVal)];
      }
      function polyToPoints(verts) {
        var pts = [];
        for (var i = 0; i < verts.length; i++) {
          var xy = polyVertXY(verts[i]);
          pts.push(fx(xy[0]) + ',' + fx(xy[1]));
        }
        return pts.join(' ');
      }
      function fmtPolyArea(po) {
        if (!po || po.is_empty) return '空集 (0)';
        if (po.dim === 0) return '边界点 (Area=0)';
        if (po.dim === 1) return '退化线段 (Area=0)';
        return fmtCompact(safeNum(po.area, 0));
      }
      function renderPolyShape(po, fillCol, fillOp, strokeCol, strokeW, dash, ttStr) {
        if (!po || po.is_empty || !Array.isArray(po.vertices) || po.vertices.length === 0) return;
        var verts = po.vertices;
        var dim = (po.dim !== undefined) ? po.dim : (verts.length >= 3 ? 2 : (verts.length === 2 ? 1 : 0));
        if (dim >= 2 && verts.length >= 3) {
          svg.push('<polygon points="' + polyToPoints(verts) +
            '" fill="' + fillCol + '" fill-opacity="' + fillOp + '" stroke="' + strokeCol + '" stroke-width="' + strokeW + '"' +
            (dash ? ' stroke-dasharray="' + dash + '"' : '') + ttStr + ' />');
        } else if (dim === 1 && verts.length >= 2) {
          var bestA = polyVertXY(verts[0]);
          var bestB = polyVertXY(verts[verts.length - 1]);
          var maxD2 = -1;
          for (var ia = 0; ia < verts.length; ia++) {
            var pa = polyVertXY(verts[ia]);
            for (var ib = ia + 1; ib < verts.length; ib++) {
              var pb = polyVertXY(verts[ib]);
              var d2 = (pa[0] - pb[0]) * (pa[0] - pb[0]) + (pa[1] - pb[1]) * (pa[1] - pb[1]);
              if (d2 > maxD2) {
                maxD2 = d2;
                bestA = pa;
                bestB = pb;
              }
            }
          }
          svg.push('<line x1="' + fx(bestA[0]) + '" y1="' + fx(bestA[1]) + '" x2="' + fx(bestB[0]) + '" y2="' + fx(bestB[1]) +
            '" stroke="' + strokeCol + '" stroke-width="' + fx(Math.max(2.4, strokeW + 0.8)) + '" stroke-linecap="round"' +
            (dash ? ' stroke-dasharray="' + dash + '"' : '') + ttStr + ' />');
        } else {
          var pt0 = polyVertXY(verts[0]);
          svg.push('<circle cx="' + fx(pt0[0]) + '" cy="' + fx(pt0[1]) + '" r="4.5" fill="' + strokeCol +
            '" stroke="var(--chart-bg)" stroke-width="1.4"' + ttStr + ' />');
        }
      }

      svg.push('<defs><clipPath id="env-poly2d-clip"><rect x="' + pPlotX + '" y="' + pPlotY +
        '" width="' + pPlotW + '" height="' + pPlotH + '" /></clipPath></defs>');

      // Left Panel container
      svg.push('<rect x="' + pBoxX + '" y="10" width="' + pBoxW + '" height="400" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
      svg.push('<text x="24" y="30" font-family="var(--font-sans)" font-size="11.6" font-weight="700" fill="var(--chart-text)">' +
        svgSub((hw.short_name || 'GPU') + ' (' + actPrec + ') 2D 可行设计域多胞体 (d_k, d_v)') + '</text>');

      // Inline legend
      var pLeg = [
        { lbl: 'SFU <85% 禁区', col: 'var(--color-fail)' },
        { lbl: 'Shared 1-CTA 楔', col: 'var(--color-pass)' },
        { lbl: onchip.has_2cta_mma ? '2-CTA 扩容域' : '(64,32) 生存楔', col: 'var(--chart-c1)' },
        { lbl: 'Sep-1CTA 线', col: 'var(--color-warn)' }
      ];
      var plx = 24;
      for (var pli2 = 0; pli2 < pLeg.length; pli2++) {
        svg.push('<rect x="' + fx(plx) + '" y="41" width="10" height="9" rx="2" fill="' + pLeg[pli2].col + '" fill-opacity="0.28" stroke="' + pLeg[pli2].col + '" stroke-width="1" />');
        svg.push('<text x="' + fx(plx + 14) + '" y="49" font-family="var(--font-sans)" font-size="9.2" fill="var(--chart-muted)">' + escXml(pLeg[pli2].lbl) + '</text>');
        plx += 18 + estimateTextWidth(pLeg[pli2].lbl, 9.2) + 12;
      }

      svg.push('<rect x="' + pPlotX + '" y="' + pPlotY + '" width="' + pPlotW + '" height="' + pPlotH +
        '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

      // Grid ticks
      var dTicks = [64, 128, 192, 256, 320, 384, 448, 512, 576, 640];
      for (var dti = 0; dti < dTicks.length; dti++) {
        var dv = dTicks[dti];
        var dpx = pxOf(dv);
        var dpy = pyOf(dv);
        svg.push('<line x1="' + fx(dpx) + '" y1="' + pPlotY + '" x2="' + fx(dpx) + '" y2="' + (pPlotY + pPlotH) +
          '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
        svg.push('<text x="' + fx(dpx) + '" y="' + (pPlotY + pPlotH + 14) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.8" fill="var(--chart-muted)">' + dv + '</text>');
        svg.push('<line x1="' + pPlotX + '" y1="' + fx(dpy) + '" x2="' + (pPlotX + pPlotW) + '" y2="' + fx(dpy) +
          '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
        svg.push('<text x="' + (pPlotX - 6) + '" y="' + fx(dpy + 3.2) +
          '" text-anchor="end" font-family="var(--font-mono)" font-size="8.8" fill="var(--chart-muted)">' + dv + '</text>');
      }

      // Clipped geometric polygons & half-plane boundary lines
      svg.push('<g clip-path="url(#env-poly2d-clip)">');

      // Diagonal d_v = d_k
      svg.push('<line x1="' + fx(pxOf(dMin)) + '" y1="' + fx(pyOf(dMin)) + '" x2="' + fx(pxOf(dMax)) + '" y2="' + fx(pyOf(dMax)) +
        '" stroke="var(--chart-axis)" stroke-width="1" stroke-dasharray="3,4" stroke-opacity="0.55" />');

      // SFU <85% danger polygon (d_k + d_v <= sfuSum)
      var sfuSum = safeNum(poly.sfu_min_sum, safeNum(sfu.dk_dv_85pct_active, 435.2));
      var sfuTriPts = [];
      sfuTriPts.push(fx(pxOf(dMin)) + ',' + fx(pyOf(dMin)));
      if (sfuSum - dMin >= dMin) {
        sfuTriPts.push(fx(pxOf(Math.min(dMax, sfuSum - dMin))) + ',' + fx(pyOf(dMin)));
        if (sfuSum - dMax > dMin) {
          sfuTriPts.push(fx(pxOf(dMax)) + ',' + fx(pyOf(Math.min(dMax, sfuSum - dMax))));
        }
        if (sfuSum - dMin > dMax) {
          sfuTriPts.push(fx(pxOf(Math.min(dMax, sfuSum - dMax))) + ',' + fx(pyOf(dMax)));
          sfuTriPts.push(fx(pxOf(dMin)) + ',' + fx(pyOf(dMax)));
        } else {
          sfuTriPts.push(fx(pxOf(dMin)) + ',' + fx(pyOf(Math.min(dMax, sfuSum - dMin))));
        }
        svg.push('<polygon points="' + sfuTriPts.join(' ') + '" fill="var(--color-fail)" fill-opacity="0.09" />');
      }

      // SFU 85% diagonal line: d_k + d_v = sfuSum
      var lx1 = Math.max(dMin, sfuSum - dMax);
      var ly1 = sfuSum - lx1;
      var lx2 = Math.min(dMax, sfuSum - dMin);
      var ly2 = sfuSum - lx2;
      if (lx2 > lx1) {
        svg.push('<line x1="' + fx(pxOf(lx1)) + '" y1="' + fx(pyOf(ly1)) + '" x2="' + fx(pxOf(lx2)) + '" y2="' + fx(pyOf(ly2)) +
          '" stroke="var(--color-fail)" stroke-width="1.8" stroke-dasharray="6,3" />');
      }

      // Sep-KV 1-CTA SMEM line (fixed BF16 (128,64) DB c_p=2 polytope reference matching engine.js): d_k + d_v = sepPolyRef
      var sepPolyRef = Math.max(0, (safePos(hw.smem_kib, 228) * 1024 - 32768) / 512);
      if (sepPolyRef > dMin * 2) {
        var sl1 = Math.max(dMin, sepPolyRef - dMax);
        var sy1 = sepPolyRef - sl1;
        var sl2 = Math.min(dMax, sepPolyRef - dMin);
        var sy2 = sepPolyRef - sl2;
        if (sl2 > sl1) {
          svg.push('<line x1="' + fx(pxOf(sl1)) + '" y1="' + fx(pyOf(sy1)) + '" x2="' + fx(pxOf(sl2)) + '" y2="' + fx(pyOf(sy2)) +
            '" stroke="var(--color-warn)" stroke-width="1.6" />');
        }
      }

      // 2-CTA Expanded Polygon (cyan)
      renderPolyShape(poly.shared_2cta, 'var(--chart-c1)', '0.14', 'var(--chart-c1)', 1.8, '',
        ttAttrs('Shared-KV 2-CTA 扩容多胞体', [
          ['可行域面积', fmtPolyArea(poly.shared_2cta)],
          ['池化上限', Math.round(onchip.cta2_smem_kib) + ' KiB SMEM + ' + Math.round(onchip.cta2_tmem_kib) + ' KiB TMEM']
        ]));

      // (64,32) Low-SMEM Survival Wedge (teal dashed)
      if (safeNum(hw.smem_kib, 228) <= 164) {
        renderPolyShape(poly.shared_low64, 'var(--chart-c1)', '0.16', 'var(--chart-c1)', 1.8, '4,3',
          ttAttrs('Shared-KV (64,32) 低片上生存楔', [
            ['可行域面积', fmtPolyArea(poly.shared_low64)],
            ['SMEM 上限', Math.round(onchip.smem_1cta_kib) + ' KiB (c_p=1 DB)']
          ]));
      }

      // Sep-KV 1-CTA Feasible Polygon / Degenerate Boundary (if non-empty)
      renderPolyShape(poly.sep_1cta, 'var(--color-warn)', '0.13', 'var(--color-warn)', 1.5, '',
        ttAttrs('Separate-KV 1-CTA 可行域', [
          ['可行域面积', fmtPolyArea(poly.sep_1cta)]
        ]));

      // Shared-KV 1-CTA Feasible Wedge (green)
      renderPolyShape(poly.shared_1cta, 'var(--color-pass)', '0.26', 'var(--color-pass)', 2.1, '',
        ttAttrs('Shared-KV 1-CTA 可行楔', [
          ['可行域面积', fmtPolyArea(poly.shared_1cta)],
          ['SMEM / RF 上限', Math.round(onchip.smem_1cta_kib) + 'K / ' + Math.round(onchip.acc_store_1cta_kib) + 'K']
        ]));

      // Rotary-Free Sub-Wedge (when !vo_rope && d_R > 0 shrinks Shared-KV 1-CTA)
      var sh1Rf = poly.shared_1cta_rotary_free;
      if (sh1Rf && !sh1Rf.is_empty && !cfg.vo_rope && safeNum(cfg.d_R, 0) > 0 &&
          (safeNum(sh1Rf.area, 0) < safeNum(poly.shared_1cta && poly.shared_1cta.area, 0) - 1 ||
           sh1Rf.dim !== (poly.shared_1cta && poly.shared_1cta.dim))) {
        renderPolyShape(sh1Rf, 'var(--color-pass)', '0.12', 'var(--color-pass)', 1.5, '3,2',
          ttAttrs('Shared-KV Rotary-Free 子域 (d_v <= d_k - d_R)', [
            ['子域面积', fmtPolyArea(sh1Rf)],
            ['RoPE 预留 d_R', String(Math.round(safeNum(cfg.d_R, 0)))]
          ]));
      }

      svg.push('</g>');

      // Canonical architecture landmarks on 2D plane
      var landmarks2D = [
        { dk: 128, dv: 128, lbl: 'GQA 128/128', dx: 8, dy: 4 },
        { dk: 192, dv: 128, lbl: 'MLA-Tr', dx: 8, dy: 4 },
        { dk: 256, dv: 192, lbl: 'MSA2 256/192', dx: 8, dy: 4 },
        { dk: 512, dv: 448, lbl: 'Pow2 512/448', dx: -70, dy: 12 },
        { dk: 512, dv: 512, lbl: 'V4 512/512', dx: -62, dy: -8 },
        { dk: 576, dv: 512, lbl: 'MLA-Abs', dx: -10, dy: 14 }
      ];
      for (var lmi = 0; lmi < landmarks2D.length; lmi++) {
        var lm = landmarks2D[lmi];
        var lmx = pxOf(lm.dk);
        var lmy = pyOf(lm.dv);
        svg.push('<g' + ttAttrs(lm.lbl, [
          ['头维度 (d_k, d_v)', '(' + lm.dk + ', ' + lm.dv + ')'],
          ['维度和 d_k+d_v', String(lm.dk + lm.dv)],
          ['SFU 利用率', fmtNum(Math.min(100, (2 * (lm.dk + lm.dv) / safePos(meta.r_hw_fwd, 1024)) * 100), 1) + '%']
        ]) + '>');
        svg.push('<circle cx="' + fx(lmx) + '" cy="' + fx(lmy) + '" r="3.8" fill="var(--chart-text)" fill-opacity="0.72" stroke="var(--chart-bg)" stroke-width="1.2" />');
        svg.push('<text x="' + fx(clamp(lmx + lm.dx, pPlotX + 4, pPlotX + pPlotW - 64)) + '" y="' + fx(clamp(lmy + lm.dy, pPlotY + 12, pPlotY + pPlotH - 4)) +
          '" font-family="var(--font-mono)" font-size="8.2" fill="var(--chart-muted)">' + escXml(lm.lbl) + '</text>');
        svg.push('</g>');
      }

      // Active Config Operating Point
      var cpPt = poly.current_point || {};
      var actDk = safePos(cpPt.d_k, safePos(cfg.d_k, 256));
      var actDv = safePos(cpPt.d_v, safePos(cfg.d_v, 192));
      var actInAny = Boolean(cpPt.in_1cta_feasible || cpPt.in_2cta_feasible || cpPt.in_low64_feasible);
      var actPtCol = cpPt.in_1cta_feasible ? 'var(--color-pass)' : (actInAny ? 'var(--chart-c1)' : 'var(--color-fail)');
      var apx = pxOf(actDk);
      var apy = pyOf(actDv);
      var cpPtRows = [
        ['KV 共享模式', cpPt.shared_kv ? 'Shared-KV' : 'Separate-KV'],
        ['1-CTA 可行性', cpPt.in_1cta_feasible ? 'PASS (落入 1-CTA 可行域)' : 'OUT (超出 1-CTA)'],
        ['2-CTA 可行性', onchip.has_2cta_mma ? (cpPt.in_2cta_feasible ? 'PASS (2-CTA 可行)' : 'OUT') : '无 2-CTA'],
        ['(64,32) 可行性', cpPt.in_low64_feasible ? 'PASS (适配低片上卡)' : 'OUT']
      ];
      if (cpPt.in_active_tile_feasible !== undefined) {
        cpPtRows.push(['当前 Tile 可行性', cpPt.in_active_tile_feasible ? ('PASS ((' + Math.round(safePos(cfg.Br, 128)) + ',' + Math.round(safePos(cfg.Bc, 64)) + ') ' + String(cfg.bwd_prec || 'BF16') + ')') : 'OUT (当前 Tile 超限)']);
      }
      svg.push('<g' + ttAttrs('当前配置 (' + actDk + ', ' + actDv + ')', cpPtRows) + '>');
      svg.push('<circle cx="' + fx(apx) + '" cy="' + fx(apy) + '" r="11" fill="' + actPtCol + '" fill-opacity="0.2" />');
      svg.push('<circle cx="' + fx(apx) + '" cy="' + fx(apy) + '" r="5.8" fill="' + actPtCol + '" stroke="var(--chart-bg)" stroke-width="2" />');
      svg.push('</g>');

      svg.push('<text x="' + fx(pPlotX + pPlotW / 2) + '" y="394" text-anchor="middle" font-family="var(--font-sans)" font-size="10.2" font-weight="600" fill="var(--chart-muted)">' + svgSub('Key 维度 d_k') + '</text>');
      svg.push('<text x="24" y="' + fx(pPlotY + pPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 24 ' +
        fx(pPlotY + pPlotH / 2) + ')" font-family="var(--font-sans)" font-size="10.2" font-weight="600" fill="var(--chart-muted)">' + svgSub('Value 维度 d_v') + '</text>');

      // =====================================================================
      // RIGHT PANEL (Polytope mode): Theorem 2.1 + Polytope Areas + (G, B) Bounds
      // =====================================================================
      var prX = 560;
      var prW = 350;
      svg.push('<rect x="' + prX + '" y="10" width="' + prW + '" height="400" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
      svg.push('<text x="' + (prX + 14) + '" y="30" font-family="var(--font-sans)" font-size="11.4" font-weight="700" fill="var(--chart-text)">多胞体定理裁决与 (G, B) 边界</text>');

      var isEmptySep = Boolean(poly.empty_set_sep_kv || (poly.sep_1cta && poly.sep_1cta.is_empty));
      var sepIsDegen = !isEmptySep && poly.sep_1cta && poly.sep_1cta.dim !== undefined && poly.sep_1cta.dim < 2;
      var thmCol = isEmptySep ? 'var(--color-fail)' : (sepIsDegen ? 'var(--color-warn)' : 'var(--color-pass)');
      var thmTitle = isEmptySep
        ? '定理 2.1: Separate-KV 1-CTA 可行域为空集 (Area=0)'
        : (sepIsDegen
          ? ('Separate-KV 1-CTA 临界退化 (' + fmtPolyArea(poly.sep_1cta) + ')')
          : 'Separate-KV 1-CTA 存在非空可行域');
      svg.push('<rect x="' + (prX + 14) + '" y="42" width="' + (prW - 28) + '" height="44" rx="6" fill="' + thmCol + '" fill-opacity="0.1" stroke="' + thmCol + '" stroke-opacity="0.5" stroke-width="1" />');
      svg.push('<text x="' + (prX + 22) + '" y="58" font-family="var(--font-sans)" font-size="9.8" font-weight="700" fill="' + thmCol + '">' +
        escXml(thmTitle) + '</text>');
      svg.push('<text x="' + (prX + 22) + '" y="76" font-family="var(--font-mono)" font-size="8.6" fill="var(--chart-muted)">' +
        svgSub('Sep上界 ' + Math.round(sepPolyRef) + (isEmptySep ? ' < ' : ' >= ') + 'SFU85%下界 ' + fmtNum(sfuSum, 1) + (isEmptySep ? ' -> 须切 Shared-KV' : ' (可共存)')) + '</text>');

      // Polytope Area table rows
      var sh1Col = (!poly.shared_1cta || poly.shared_1cta.is_empty)
        ? 'var(--color-fail)'
        : ((poly.shared_1cta.dim !== undefined && poly.shared_1cta.dim < 2) ? 'var(--color-warn)' : 'var(--color-pass)');
      var thirdPoly = onchip.has_2cta_mma ? poly.shared_2cta : poly.shared_low64;
      var areaRows = [
        { name: 'Sep-KV 1-CTA', col: isEmptySep ? 'var(--color-fail)' : 'var(--color-warn)', note: fmtPolyArea(poly.sep_1cta) },
        { name: 'Shared-KV 1-CTA', col: sh1Col, note: fmtPolyArea(poly.shared_1cta) },
        { name: onchip.has_2cta_mma ? 'Shared-KV 2-CTA' : 'Shared (64,32)', col: 'var(--chart-c1)', note: fmtPolyArea(thirdPoly) },
        { name: '当前点 (' + actDk + ',' + actDv + ')', col: actPtCol, note: cpPt.in_1cta_feasible ? '1-CTA 可行' : (cpPt.in_2cta_feasible ? '仅 2-CTA 可行' : (cpPt.in_low64_feasible ? '仅 (64,32) 可行' : (cpPt.in_active_tile_feasible ? '仅当前 Tile 可行' : '溢出/受限'))) }
      ];
      for (var ari = 0; ari < areaRows.length; ari++) {
        var ar = areaRows[ari];
        var ary = 100 + ari * 28;
        svg.push('<rect x="' + (prX + 14) + '" y="' + ary + '" width="' + (prW - 28) + '" height="23" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="0.9" />');
        svg.push('<text x="' + (prX + 22) + '" y="' + (ary + 15) + '" font-family="var(--font-sans)" font-size="9.4" font-weight="600" fill="var(--chart-text)">' + escXml(ar.name) + '</text>');
        svg.push('<text x="' + (prX + prW - 22) + '" y="' + (ary + 15) + '" text-anchor="end" font-family="var(--font-mono)" font-size="9.4" font-weight="700" fill="' + ar.col + '">' + escXml(ar.note) + '</text>');
      }

      svg.push('<line x1="' + (prX + 14) + '" y1="220" x2="' + (prX + prW - 14) + '" y2="220" stroke="var(--chart-grid)" stroke-width="1" />');
      svg.push('<text x="' + (prX + 14) + '" y="238" font-family="var(--font-sans)" font-size="10.6" font-weight="700" fill="var(--chart-text)">耦合 (G, B, Tile) 物理操作边界</text>');

      var recTile = opb.recommended_tile || {};
      var mmaMEnv = Math.max(16, Math.round(safePos(hw.mma_m, 128)));
      var nqEnv = Math.max(1, Math.round(safePos(cfg.N_q, 1)));
      var gMinMmaFallback = Math.max(1, Math.round(mmaMEnv / gcdInt(mmaMEnv, nqEnv)));
      var gMinMmaExact = (typeof opb.g_min_mma === 'number' && Number.isFinite(opb.g_min_mma) && opb.g_min_mma > 0 && Math.abs(opb.g_min_mma - Math.round(opb.g_min_mma)) < 1e-6)
        ? Math.round(opb.g_min_mma)
        : gMinMmaFallback;
      var gMinMmaOneTile = (typeof opb.g_min_mma_one_tile === 'number' && Number.isFinite(opb.g_min_mma_one_tile) && opb.g_min_mma_one_tile > 0)
        ? Math.ceil(opb.g_min_mma_one_tile - 1e-9)
        : Math.ceil(mmaMEnv / nqEnv);
      var gMmaSub = '当前 G=' + fmtCompact(meta.G_dec || meta.G) + ' (M=' + mmaMEnv +
        (gMinMmaOneTile !== gMinMmaExact ? (', 1-Tile G>=' + gMinMmaOneTile) : '') + ')';

      var gRidgeRaw = opb.g_min_ridge_1step;
      var gRidgeFinite = (typeof gRidgeRaw === 'number' && Number.isFinite(gRidgeRaw) && gRidgeRaw > 0);
      var gRidgeVal = gRidgeFinite ? ('G >= ' + Math.ceil(gRidgeRaw - 1e-9)) : '无有限解';
      var gRidgeSub = gRidgeFinite
        ? ('单步 N_q=1 越过 I*=' + fmtCompact(meta.ridge_fwd))
        : ('单步 N_q=1 不可达 I*=' + fmtCompact(meta.ridge_fwd) + ' (需 N_q>1)');

      var memEnv = result.memory_storage || {};
      var parActEnv = (result.inference_parallel && result.inference_parallel.active) ? result.inference_parallel.active : null;
      var actTpEnv = Math.max(1, Math.round(safePos(opb.active_tp, safePos(cfg.tp_size, 1))));
      var actCpEnv = Math.max(1, Math.round(safePos(opb.active_cp, safePos(cfg.cp_size, 1))));
      var isParBounds = (opb.bounds_scope === 'parallel_active') || (actTpEnv * actCpEnv > 1);
      var layoutTag = isParBounds
        ? (actTpEnv > 1 && actCpEnv > 1
            ? ('TP' + actTpEnv + 'xCP' + actCpEnv)
            : (actCpEnv > 1 ? ('CP' + actCpEnv) : ('TP' + actTpEnv)))
        : '单卡 1x1';

      var bMaxUsableRaw = (typeof opb.b_max_usable_active === 'number' && Number.isFinite(opb.b_max_usable_active))
        ? opb.b_max_usable_active
        : ((typeof opb.b_max_usable === 'number' && Number.isFinite(opb.b_max_usable))
            ? opb.b_max_usable
            : ((isParBounds && parActEnv && typeof parActEnv.bs_max_per_gpu === 'number' && Number.isFinite(parActEnv.bs_max_per_gpu))
                ? parActEnv.bs_max_per_gpu
                : safeNum(opb.b_max_vram, safeNum(memEnv.bs_max_usable, safeNum(memEnv.bs_max_vram, 0)))));
      var bMaxUsable = Math.max(0, Math.round(bMaxUsableRaw));

      var prefActRaw = (opb.b_max_prefetch_zero_stall_active !== undefined)
        ? opb.b_max_prefetch_zero_stall_active
        : opb.b_max_prefetch_zero_stall;
      var jointActRaw = (opb.b_max_joint_zero_stall_active !== undefined)
        ? opb.b_max_joint_zero_stall_active
        : opb.b_max_joint_zero_stall;
      var idxEnv = result.indexer || {};
      var parActLaEnv = (parActEnv && parActEnv.lookahead) ? parActEnv.lookahead : null;
      var laStateEnv = (parActLaEnv && parActLaEnv.lookahead_state)
        || (idxEnv.lookahead_active && idxEnv.lookahead_active.lookahead_state)
        || idxEnv.lookahead_state
        || '';
      var laMEnv = safeNum(cfg.lookahead_layers, 0);
      var laLEnv = safePos(meta.L_eff, safePos(cfg.L, 1));
      var isSyncLookahead = (laStateEnv === 'sync_disabled') || (laMEnv <= 0);
      var isNoLaLayers = !isSyncLookahead && ((laStateEnv === 'no_lookahead_layers') || (laMEnv > 0 && laLEnv <= laMEnv));
      var isLaNotApplicable = isSyncLookahead || isNoLaLayers;
      var laNaReasonShort = isNoLaLayers ? '无后续层' : '同步';
      var laNaReasonTt = isNoLaLayers
        ? ('N/A (无后续层, L=' + Math.round(laLEnv) + ' <= m=' + Math.round(laMEnv) + ')')
        : 'N/A (同步 m=0)';
      var hasPrefB = !isLaNotApplicable && (typeof prefActRaw === 'number' && Number.isFinite(prefActRaw));
      var hasJointB = !isLaNotApplicable && (typeof jointActRaw === 'number' && Number.isFinite(jointActRaw));
      var bPrefNum = hasPrefB ? Math.max(0, Math.round(prefActRaw)) : null;
      var bJointNum = hasJointB ? Math.max(0, Math.round(jointActRaw)) : null;

      var bMaxSingle = (typeof opb.b_max_usable_single === 'number' && Number.isFinite(opb.b_max_usable_single))
        ? Math.max(0, Math.round(opb.b_max_usable_single))
        : Math.max(0, Math.round(safeNum(memEnv.bs_max_usable, safeNum(memEnv.bs_max_vram, bMaxUsable))));
      var hasPrefSingle = !isLaNotApplicable && (typeof opb.b_max_prefetch_zero_stall_single === 'number' && Number.isFinite(opb.b_max_prefetch_zero_stall_single));
      var hasJointSingle = !isLaNotApplicable && (typeof opb.b_max_joint_zero_stall_single === 'number' && Number.isFinite(opb.b_max_joint_zero_stall_single));
      var bPrefSingle = hasPrefSingle ? Math.max(0, Math.round(opb.b_max_prefetch_zero_stall_single)) : null;
      var bJointSingle = hasJointSingle ? Math.max(0, Math.round(opb.b_max_joint_zero_stall_single)) : null;

      var tileLblStr = String(recTile.mode_label || '(128,64)');
      var bCardTitle = isParBounds ? ('当前 ' + layoutTag + ' 并发上限') : '单卡 1x1 并发上限';
      var bCardVal = '';
      var bCardSub = '';
      var bCardSub2 = '';
      var bCardCol = 'var(--chart-c1)';

      if (isParBounds) {
        if (isLaNotApplicable || (prefActRaw === null && jointActRaw === null)) {
          bCardVal = '每卡上限 ' + bMaxUsable + ' | 预取 N/A (' + laNaReasonShort + ')';
        } else if (hasJointB) {
          bCardVal = '每卡上限 ' + bMaxUsable + ' | 联合零停顿 <= ' + bJointNum;
          if (bJointNum === 0) bCardCol = 'var(--color-fail)';
          else if (bJointNum < bMaxUsable) bCardCol = 'var(--color-warn)';
        } else if (hasPrefB) {
          bCardVal = '每卡上限 ' + bMaxUsable + ' | 预取 ' + bPrefNum;
        } else {
          bCardVal = '每卡上限 ' + bMaxUsable;
        }
        bCardSub = '单卡 1x1 基线: 上限 ' + bMaxSingle +
          (hasJointSingle ? (' / 联合零停顿 <= ' + bJointSingle) : (isLaNotApplicable ? (' / ' + laNaReasonShort) : ''));
        bCardSub2 = 'Tile: ' + tileLblStr +
          (hasPrefB ? (' | 当前 ' + layoutTag + ' 预取上限 ' + bPrefNum) : (isLaNotApplicable ? (' | 预取 N/A (' + laNaReasonShort + ')') : '')) +
          (memEnv.budget_exceeds_policy ? ' | 85% 封顶' : '');
      } else {
        var bPref = '';
        if (isLaNotApplicable || (prefActRaw === null && jointActRaw === null)) {
          bPref = ' | 预取 N/A (' + laNaReasonShort + ')';
        } else if (hasPrefB) {
          bPref = ' | 预取 ' + bPrefNum;
        }
        bCardVal = 'B_max=' + bMaxUsable + bPref;
        bCardSub = 'Tile: ' + tileLblStr;
        if (hasJointB && bJointNum < bMaxUsable) {
          bCardSub = '联合零停顿 B_max <= ' + bJointNum + ' | ' + bCardSub;
          if (bJointNum === 0) bCardCol = 'var(--color-fail)';
        } else if (memEnv.budget_exceeds_policy) {
          bCardSub = '85% 显存封顶 | ' + bCardSub;
        }
      }

      var bCardTtRows = [
        ['生效并行布局', layoutTag],
        ['当前布局每卡容量上限', 'B_max = ' + bMaxUsable + (memEnv.budget_exceeds_policy ? ' (85% 策略封顶)' : '')],
        ['当前布局预取零停顿上限', hasPrefB ? ('B <= ' + bPrefNum) : (isLaNotApplicable ? laNaReasonTt : '--')],
        ['当前布局联合零停顿上限', hasJointB ? ('B_max <= ' + bJointNum) : (isLaNotApplicable ? laNaReasonTt : '--')]
      ];
      if (isParBounds) {
        bCardTtRows.push(['单卡 1x1 基线容量上限', 'B_max = ' + bMaxSingle]);
        bCardTtRows.push(['单卡 1x1 预取 / 联合零停顿', (hasPrefSingle ? String(bPrefSingle) : 'N/A') + ' / ' + (hasJointSingle ? String(bJointSingle) : 'N/A')]);
      }
      bCardTtRows.push(['推荐片上 Tile', tileLblStr]);

      var opCards = [
        { k: 'MMA 满载零填充 G', v: gMinMmaExact + ' 的整倍数', sub: gMmaSub, col: 'var(--chart-c1)' },
        { k: 'Q-Outer 遍历下界', v: 'G > ' + fmtNum(safePos(opb.g_min_qouter_bwd, 14), 1), sub: 'Fwd G*=' + fmtNum(safePos(opb.g_min_qouter_fwd, 52), 1), col: 'var(--chart-c1)' },
        { k: 'Decode 拐点需求 G', v: gRidgeVal, sub: gRidgeSub, col: gRidgeFinite ? 'var(--chart-c1)' : 'var(--color-fail)' },
        { k: bCardTitle, v: bCardVal, sub: bCardSub, sub2: bCardSub2, col: bCardCol, tt: ttAttrs('并发上限与零停顿边界 (' + layoutTag + ')', bCardTtRows) }
      ];
      for (var oci = 0; oci < opCards.length; oci++) {
        var oc = opCards[oci];
        var ocy = 248 + oci * 38;
        var hasSub2 = Boolean(oc.sub2);
        var cardH = hasSub2 ? 44 : 33;
        var valFs = estimateTextWidth(svgMath(oc.v), 9.0) > 180 ? '8.0' : '9.0';
        var subFs = estimateTextWidth(svgMath(oc.sub), 8.0) > (prW - 44) ? '7.4' : '8.0';
        if (oc.tt) svg.push('<g' + oc.tt + '>');
        svg.push('<rect x="' + (prX + 14) + '" y="' + ocy + '" width="' + (prW - 28) + '" height="' + cardH + '" rx="5" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="0.9" />');
        svg.push('<text x="' + (prX + 22) + '" y="' + (ocy + 12.5) + '" font-family="var(--font-sans)" font-size="8.5" fill="var(--chart-muted)">' + svgSub(oc.k) + '</text>');
        svg.push('<text x="' + (prX + prW - 22) + '" y="' + (ocy + 13) + '" text-anchor="end" font-family="var(--font-mono)" font-size="' + valFs + '" font-weight="700" fill="' + oc.col + '">' + svgSub(oc.v) + '</text>');
        svg.push('<text x="' + (prX + 22) + '" y="' + (ocy + (hasSub2 ? 25.5 : 26.5)) + '" font-family="var(--font-mono)" font-size="' + subFs + '" fill="var(--chart-muted)">' + svgSub(oc.sub) + '</text>');
        if (hasSub2) {
          var sub2Fs = estimateTextWidth(svgMath(oc.sub2), 7.8) > (prW - 44) ? '7.2' : '7.8';
          svg.push('<text x="' + (prX + 22) + '" y="' + (ocy + 38.0) + '" font-family="var(--font-mono)" font-size="' + sub2Fs + '" fill="var(--chart-muted)">' + svgSub(oc.sub2) + '</text>');
        }
        if (oc.tt) svg.push('</g>');
      }
    }

    svg.push('</svg>');
    container.innerHTML = svg.join('');
    bindTooltips(container, actualTooltip);
  }

  // ===========================================================================
  // 7. renderParallelScaling(container, result, parallelSweep, mode, tooltipEl)
  //    Modes: 'decode' (default) | 'prefill' | 'train_bwd' | 'pd_disagg'
  // ===========================================================================
  function renderParallelScaling(container, result, parallelSweep, mode, tooltipEl) {
    if (!container || !result) return;

    var actualMode = mode;
    var actualTooltip = tooltipEl;
    if (mode && typeof mode !== 'string') {
      actualTooltip = mode;
      actualMode = 'decode';
    }
    var m = String(actualMode || 'decode').toLowerCase();
    if (m === 'train_bwd') {
      return renderParallelScalingTrainBwd(container, result, parallelSweep, actualTooltip);
    }
    if (m === 'pd_disagg') {
      return renderParallelScalingPdDisagg(container, result, parallelSweep, actualTooltip);
    }
    if (m !== 'decode' && m !== 'prefill') m = 'decode';

    var cfg = result.cfg || {};
    var hw = result.hw || {};
    var ip = result.inference_parallel || {};
    var sweep = parallelSweep;
    if (!sweep || !Array.isArray(sweep.points) || sweep.points.length === 0) {
      if (ns.Engine && typeof ns.Engine.sweepParallelContext === 'function') {
        sweep = ns.Engine.sweepParallelContext(cfg, hw);
      } else {
        sweep = { p_ref: safePos(ip.p_ref, 8), points: [], n_breakeven_su: Infinity, n_breakeven_pcie: Infinity, n_hide_su: Infinity, n_hide_pcie: Infinity };
      }
    }

    var pRef = safePos(ip.p_ref, safePos(sweep.p_ref, 8));
    var stratMat = Array.isArray(ip.strategy_matrix) ? ip.strategy_matrix : [];
    var activeScheme = String(ip.cp_scheme || cfg.cp_scheme || 'ring_splitkv');
    var effSU = Boolean(ip.effective_has_scale_up !== undefined ? ip.effective_has_scale_up : hw.has_nvlink);

    function findRow(id) {
      if (!id) return null;
      for (var i = 0; i < stratMat.length; i++) {
        var r = stratMat[i];
        if (!r) continue;
        if (r.candidate_id === id || r.id === id || r.display_id === id) return r;
      }
      return null;
    }

    function resolveHybridRow(linkKey) {
      var recMap = ip.recommended_strategy || {};
      var rec = recMap[linkKey] || null;
      if (rec) {
        var cid = rec.candidate_id || rec.id || null;
        var rRec = findRow(cid);
        if (rRec && rRec.tp > 1 && rRec.cp > 1 && rRec[linkKey]) return rRec;
        if (rec.tp > 1 && rec.cp > 1) {
          for (var ri = 0; ri < stratMat.length; ri++) {
            var rr = stratMat[ri];
            if (rr && rr.tp === rec.tp && rr.cp === rec.cp && rr[linkKey]) return rr;
          }
        }
      }
      for (var si = 0; si < stratMat.length; si++) {
        var rs = stratMat[si];
        if (rs && rs.tp > 1 && rs.cp > 1 && rs[linkKey] && rs.link_scope === linkKey) return rs;
      }
      for (var bi = 0; bi < stratMat.length; bi++) {
        var rb = stratMat[bi];
        if (rb && rb.tp > 1 && rb.cp > 1 && rb[linkKey] && rb.link_scope === 'both') return rb;
      }
      var rDef = findRow('hybrid_tpxcp');
      if (rDef && rDef.tp > 1 && rDef.cp > 1 && rDef[linkKey]) return rDef;
      for (var fi = 0; fi < stratMat.length; fi++) {
        var rf = stratMat[fi];
        if (rf && rf.tp > 1 && rf.cp > 1 && rf[linkKey]) return rf;
      }
      return null;
    }

    var rowSingle = findRow('single_1x');
    var rowTp = findRow('tp_only');
    var rowCp = findRow(activeScheme === 'ulysses' ? 'cp_ulysses' : (activeScheme === 'magisparse' ? 'cp_magisparse' : 'cp_ring_splitkv')) || findRow('cp_ring_splitkv');
    var rowHybSu = resolveHybridRow('with_scale_up');
    var rowHybPcie = resolveHybridRow('without_scale_up');
    var hasLookaheadPath = Boolean(safeNum(cfg.lookahead_layers, 0) > 0 || cfg.ssd_offload);

    function isValidInterval(iv) {
      return Array.isArray(iv) && iv.length >= 2 &&
        typeof iv[0] === 'number' && typeof iv[1] === 'number' &&
        isFinite(iv[0]) && iv[0] > 0 && isFinite(iv[1]) && iv[1] >= iv[0];
    }

    function normalizeIntervals(intervals, legacyInterval, nSingle) {
      var out = [];
      if (Array.isArray(intervals)) {
        for (var i = 0; i < intervals.length; i++) {
          var iv = intervals[i];
          if (!Array.isArray(iv) || iv.length < 2) continue;
          if (iv[0] === null || iv[0] === undefined || iv[1] === null || iv[1] === undefined) continue;
          var lo = Number(iv[0]);
          var hi = Number(iv[1]);
          if (!isFinite(lo) || lo <= 0) continue;
          if (hi === Infinity) {
            out.push([Math.round(lo), Infinity]);
          } else if (isFinite(hi) && hi >= lo) {
            out.push([Math.round(lo), Math.round(hi)]);
          }
        }
        if (out.length > 0) return out;
        if (intervals.length === 0) return [];
      }
      if (isValidInterval(legacyInterval)) {
        return [[Math.round(legacyInterval[0]), Math.round(legacyInterval[1])]];
      }
      if (typeof nSingle === 'number' && isFinite(nSingle) && nSingle > 0) {
        return [[Math.round(nSingle), Infinity]];
      }
      return [];
    }

    function fmtExactInt(n) {
      if (typeof n !== 'number' || !isFinite(n) || n <= 0) return 'Inf';
      return Math.round(n).toLocaleString('en-US');
    }

    function fmtIntervalsCompact(ivs, fallbackSingle) {
      if (!Array.isArray(ivs) || ivs.length === 0) {
        return fmtNTokens(fallbackSingle);
      }
      if (ivs.length === 1 && !isFinite(ivs[0][1])) {
        return fmtNTokens(ivs[0][0]);
      }
      if (ivs.length > 3) {
        var firstLo = ivs[0][0];
        var lastIv = ivs[ivs.length - 1];
        if (!isFinite(lastIv[1])) {
          var firstStr = fmtNTokens(firstLo);
          var sustStr = fmtNTokens(lastIv[0]);
          if (firstStr === sustStr) {
            firstStr = fmtExactInt(firstLo);
            sustStr = fmtExactInt(lastIv[0]);
          }
          return '首次 ' + firstStr + ', 持续 ' + sustStr + ' (含 ' + (ivs.length - 1) + ' 段过渡)';
        }
        var loStr = fmtNTokens(firstLo);
        var hiStr = fmtNTokens(lastIv[1]);
        if (loStr === hiStr) {
          loStr = fmtExactInt(firstLo);
          hiStr = fmtExactInt(lastIv[1]);
        }
        return '[' + loStr + ', ' + hiStr + '] (共 ' + ivs.length + ' 段)';
      }
      var parts = [];
      for (var i = 0; i < ivs.length; i++) {
        var lo = ivs[i][0];
        var hi = ivs[i][1];
        if (isFinite(hi)) {
          parts.push(lo === hi ? ('{' + fmtNTokens(lo) + '}') : ('[' + fmtNTokens(lo) + ',' + fmtNTokens(hi) + ']'));
        } else {
          parts.push('[' + fmtNTokens(lo) + ',Inf)');
        }
      }
      return parts.join(' U ');
    }

    function fmtIntervalsExact(ivs, fallbackSingle) {
      if (!Array.isArray(ivs) || ivs.length === 0) {
        return (typeof fallbackSingle === 'number' && isFinite(fallbackSingle) && fallbackSingle > 0)
          ? (fmtNTokens(fallbackSingle) + ' (' + fmtExactInt(fallbackSingle) + ')')
          : '不可达';
      }
      if (ivs.length === 1 && !isFinite(ivs[0][1])) {
        return fmtNTokens(ivs[0][0]) + ' (' + fmtExactInt(ivs[0][0]) + ')';
      }
      function fmtOneExact(iv) {
        var lo = iv[0];
        var hi = iv[1];
        if (isFinite(hi)) {
          return lo === hi ? ('{' + fmtExactInt(lo) + '}') : ('[' + fmtExactInt(lo) + ', ' + fmtExactInt(hi) + ']');
        }
        return '[' + fmtExactInt(lo) + ', Inf)';
      }
      var parts = [];
      if (ivs.length > 12) {
        for (var iHead = 0; iHead < 6; iHead++) parts.push(fmtOneExact(ivs[iHead]));
        parts.push('... (+' + (ivs.length - 8) + ' 段) ...');
        parts.push(fmtOneExact(ivs[ivs.length - 2]));
        parts.push(fmtOneExact(ivs[ivs.length - 1]));
      } else {
        for (var i = 0; i < ivs.length; i++) {
          parts.push(fmtOneExact(ivs[i]));
        }
      }
      return parts.join(' U ');
    }

    function hasBoundedOrMultiInterval(ivs) {
      if (!Array.isArray(ivs) || ivs.length === 0) return false;
      if (ivs.length > 1) return true;
      return isFinite(ivs[0][1]);
    }

    function extractBar(ep, label, sub, isActiveBar) {
      if (!ep) {
        return {
          label: label, sub: sub, local: 0, lat: 0, bw: 0, total: 0,
          speedup: 1, effSpeedup: 1, laSpeedup: null, moeStepSpeedup: null, activePathMode: 'serial_kernel',
          commPct: 0, decCommPct: 0, preCommPct: 0,
          commOverloadPhase: 'none', pcieCommOverloadFail: false, policyFailed: false,
          storageC7Fail: false, storageC7Reasons: [], blockingConstraints: [], deploymentPass: true,
          kvGib: 0, kvDup: 1, mmaUtil: 1, rHide: 0, rHideTotal: 0,
          nBe: undefined, nBeInterval: null, nBeIntervals: null,
          nHide: undefined, nHideIntervals: null,
          link: '--', status: 'warn', isActive: isActiveBar
        };
      }
      var rStepVal = (ep.pre_ring_r_hide_step !== undefined && ep.pre_ring_r_hide_step !== null)
        ? safeNum(ep.pre_ring_r_hide_step, 0)
        : safeNum(ep.pre_ring_r_hide, 0);
      var rTotVal = safeNum(ep.pre_ring_r_hide, 0);
      var locDAll = Math.max(0, safeNum(ep.dec_local_layer_us, 0));
      var latDAll = Math.max(0, safeNum(ep.dec_comm_lat_layer_us, 0));
      var bwDAll = Math.max(0, safeNum(ep.dec_comm_bw_layer_us, 0));
      var totDAll = Math.max(locDAll + latDAll + bwDAll, 1e-6);
      var decCommPctAll = safeNum(ep.dec_comm_share_pct, ((latDAll + bwDAll) / totDAll) * 100);
      var locPAll = Math.max(0, safeNum(ep.pre_local_layer_ms, 0));
      var latPAll = Math.max(0, safeNum(ep.pre_comm_lat_ms, 0));
      var bwPAll = Math.max(0, safeNum(ep.pre_comm_bw_ms, 0));
      var totPAll = Math.max(locPAll + latPAll + bwPAll, 1e-6);
      var preCommPctAll = safeNum(ep.pre_comm_share_pct, ((latPAll + bwPAll) / totPAll) * 100);
      var ovPhaseRaw = String(ep.comm_overload_phase || 'none').toLowerCase();
      if (ovPhaseRaw !== 'none' && ovPhaseRaw !== 'decode' && ovPhaseRaw !== 'prefill' && ovPhaseRaw !== 'both') {
        ovPhaseRaw = 'none';
      }
      var pcieOvFail = Boolean(ep.pcie_comm_overload_fail);
      var polFailed = Boolean(ep.policy_failed);
      var storageC7Fail = Boolean(ep.storage_c7_fail);
      var storageC7Reasons = Array.isArray(ep.storage_c7_reasons) ? ep.storage_c7_reasons.slice() : [];
      var blockingConstraints = Array.isArray(ep.blocking_constraints) ? ep.blocking_constraints.slice() : [];
      var deploymentPass = (ep.deployment_pass !== undefined)
        ? Boolean(ep.deployment_pass)
        : (!storageC7Fail && blockingConstraints.length === 0);
      if (m === 'decode') {
        var locD = locDAll;
        var latD = latDAll;
        var bwD = bwDAll;
        var totD = totDAll;
        var serialSp = safeNum(ep.dec_net_speedup, 1);
        var laSp = (typeof ep.dec_lookahead_speedup === 'number' && isFinite(ep.dec_lookahead_speedup) && ep.dec_lookahead_speedup > 0)
          ? ep.dec_lookahead_speedup
          : null;
        var effSp = (typeof ep.dec_effective_speedup === 'number' && isFinite(ep.dec_effective_speedup) && ep.dec_effective_speedup > 0)
          ? ep.dec_effective_speedup
          : ((hasLookaheadPath && laSp !== null) ? laSp : serialSp);
        var moeSp = (typeof ep.dec_step_with_moe_speedup === 'number' && isFinite(ep.dec_step_with_moe_speedup) && ep.dec_step_with_moe_speedup > 0)
          ? ep.dec_step_with_moe_speedup
          : null;
        return {
          label: label,
          sub: sub,
          local: locD,
          lat: latD,
          bw: bwD,
          total: totD,
          speedup: serialSp,
          effSpeedup: effSp,
          laSpeedup: laSp,
          moeStepSpeedup: moeSp,
          activePathMode: String(ep.dec_active_path_mode || (hasLookaheadPath ? 'lookahead_crit' : 'serial_kernel')),
          commPct: decCommPctAll,
          decCommPct: decCommPctAll,
          preCommPct: preCommPctAll,
          commOverloadPhase: ovPhaseRaw,
          pcieCommOverloadFail: pcieOvFail,
          policyFailed: polFailed,
          storageC7Fail: storageC7Fail,
          storageC7Reasons: storageC7Reasons,
          blockingConstraints: blockingConstraints,
          deploymentPass: deploymentPass,
          kvGib: safeNum(ep.kv_per_gpu_gib, 0),
          kvDup: safeNum(ep.kv_dup_main, 1),
          mmaUtil: safeNum(ep.mma_util_loc, 1),
          rHide: rStepVal,
          rHideTotal: rTotVal,
          nBe: ep.n_breakeven,
          nBeInterval: ep.n_breakeven_interval || null,
          nBeIntervals: Array.isArray(ep.n_breakeven_intervals) ? ep.n_breakeven_intervals : null,
          nHide: ep.n_hide,
          nHideIntervals: Array.isArray(ep.n_hide_intervals) ? ep.n_hide_intervals : null,
          link: String(ep.link_label || ''),
          status: String(ep.feasible_status || 'pass'),
          isActive: Boolean(isActiveBar)
        };
      }
      var locP = locPAll;
      var latP = latPAll;
      var bwP = bwPAll;
      var totP = totPAll;
      return {
        label: label,
        sub: sub,
        local: locP,
        lat: latP,
        bw: bwP,
        total: totP,
        speedup: safeNum(ep.pre_net_speedup, 1),
        effSpeedup: safeNum(ep.pre_net_speedup, 1),
        laSpeedup: null,
        moeStepSpeedup: null,
        activePathMode: 'prefill',
        commPct: preCommPctAll,
        decCommPct: decCommPctAll,
        preCommPct: preCommPctAll,
        commOverloadPhase: ovPhaseRaw,
        pcieCommOverloadFail: pcieOvFail,
        policyFailed: polFailed,
        storageC7Fail: storageC7Fail,
        storageC7Reasons: storageC7Reasons,
        blockingConstraints: blockingConstraints,
        deploymentPass: deploymentPass,
        kvGib: safeNum(ep.kv_per_gpu_gib, 0),
        kvDup: safeNum(ep.kv_dup_main, 1),
        mmaUtil: safeNum(ep.mma_util_loc, 1),
        rHide: rStepVal,
        rHideTotal: rTotVal,
        nHide: ep.n_hide,
        nHideIntervals: Array.isArray(ep.n_hide_intervals) ? ep.n_hide_intervals : null,
        nBeInterval: ep.n_breakeven_interval || null,
        nBeIntervals: Array.isArray(ep.n_breakeven_intervals) ? ep.n_breakeven_intervals : null,
        link: String(ep.link_label || ''),
        status: String(ep.feasible_status || 'pass'),
        isActive: Boolean(isActiveBar)
      };
    }

    var cpShort = activeScheme === 'ulysses' ? 'Uly' : (activeScheme === 'magisparse' ? 'Magi' : 'CP');
    var singleEp = rowSingle ? (rowSingle.with_scale_up || rowSingle.without_scale_up) : null;

    var activeTp = safeNum(cfg.tp_size, 1);
    var activeCp = safeNum(cfg.cp_size, 1);
    function isBarMatch(row, barSU) {
      if (!row) return false;
      return (activeTp === row.tp) &&
        (activeCp === row.cp) &&
        (row.cp <= 1 || activeScheme === row.cp_scheme) &&
        (barSU === effSU);
    }

    var bars = [
      extractBar(singleEp, 'Single', '1x 基线', (activeTp === 1 && activeCp === 1)),
      extractBar(rowTp && rowTp.with_scale_up, 'TP=' + pRef, 'Scale-Up', isBarMatch(rowTp, true)),
      extractBar(rowTp && rowTp.without_scale_up, 'TP=' + pRef, 'PCIe-Only', isBarMatch(rowTp, false)),
      extractBar(rowCp && rowCp.with_scale_up, cpShort + '=' + pRef, 'Scale-Up', isBarMatch(rowCp, true)),
      extractBar(rowCp && rowCp.without_scale_up, cpShort + '=' + pRef, 'PCIe-Only', isBarMatch(rowCp, false))
    ];
    var hasHybSu = Boolean(rowHybSu && rowHybSu.tp > 1 && rowHybSu.cp > 1 && rowHybSu.with_scale_up);
    var hasHybPcie = Boolean(rowHybPcie && rowHybPcie.tp > 1 && rowHybPcie.cp > 1 && rowHybPcie.without_scale_up);
    if (hasHybSu || hasHybPcie) {
      if (hasHybSu) {
        bars.push(extractBar(
          rowHybSu.with_scale_up,
          'TP' + rowHybSu.tp + 'xCP' + rowHybSu.cp,
          'Scale-Up',
          isBarMatch(rowHybSu, true)
        ));
      }
      if (hasHybPcie) {
        bars.push(extractBar(
          rowHybPcie.without_scale_up,
          'TP' + rowHybPcie.tp + 'xCP' + rowHybPcie.cp,
          'PCIe-Only',
          isBarMatch(rowHybPcie, false)
        ));
      }
    } else if (activeTp > 1 && activeCp > 1 && ip.active) {
      bars.push(extractBar(ip.active, 'TP' + activeTp + 'xCP' + activeCp, effSU ? 'Scale-Up' : 'PCIe', true));
    }

    var anyBarShowsLa = false;
    if (m === 'decode' && hasLookaheadPath) {
      for (var lai = 1; lai < bars.length; lai++) {
        if (bars[lai].laSpeedup !== null && Math.abs(bars[lai].effSpeedup - bars[lai].speedup) > 0.015) {
          anyBarShowsLa = true;
          break;
        }
      }
    }

    var W = 920;
    var H = 420;
    var svg = [];
    svg.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
      '" role="img" aria-label="推理 TP/CP 并行延迟拆解与 Scale-Up 对比扩展图">');
    svg.push('<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="var(--chart-bg)" />');

    // =========================================================================
    // LEFT PANEL (x: 10..480): Vertical Stacked Latency Breakdown + 1x Baseline
    // =========================================================================
    var lX = 10;
    var lW = 470;
    var lPlotX = 58;
    var lPlotY = 66;
    var lPlotW = 408;
    var lPlotH = 278;
    var unitStr = (m === 'decode') ? 'us/L' : 'ms/L';

    svg.push('<rect x="' + lX + '" y="10" width="' + lW + '" height="400" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="24" y="30" font-family="var(--font-sans)" font-size="11.6" font-weight="700" fill="var(--chart-text)">' +
      svgSub((m === 'decode' ? 'Decode 单层延迟拆解' : 'Prefill 单层延迟拆解') + ' (P=' + pRef + ', ' + unitStr + ')') + '</text>');

    // Stacked bar legend
    svg.push('<rect x="24" y="41" width="10" height="9" rx="2" fill="var(--chart-c1)" />');
    svg.push('<text x="38" y="49" font-family="var(--font-sans)" font-size="9.2" fill="var(--chart-muted)">本地计算/HBM</text>');
    svg.push('<rect x="116" y="41" width="10" height="9" rx="2" fill="var(--chart-c4)" />');
    svg.push('<text x="130" y="49" font-family="var(--font-sans)" font-size="9.2" fill="var(--chart-muted)">' + svgSub('通信延迟 alpha') + '</text>');
    svg.push('<rect x="206" y="41" width="10" height="9" rx="2" fill="var(--chart-c6)" />');
    svg.push('<text x="220" y="49" font-family="var(--font-sans)" font-size="9.2" fill="var(--chart-muted)">' + svgSub('通信带宽 beta') + '</text>');
    svg.push('<line x1="296" y1="45.5" x2="312" y2="45.5" stroke="var(--color-fail)" stroke-width="1.5" stroke-dasharray="4,2" />');
    svg.push('<text x="316" y="49" font-family="var(--font-sans)" font-size="9.2" fill="var(--color-fail)">1x 基线</text>');

    svg.push('<rect x="' + lPlotX + '" y="' + lPlotY + '" width="' + lPlotW + '" height="' + lPlotH +
      '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

    var singleBase = safePos(bars[0].total, 1);
    var maxBarVal = singleBase;
    for (var bi = 0; bi < bars.length; bi++) {
      if (bars[bi].total > maxBarVal) maxBarVal = bars[bi].total;
    }
    var yBarMax = anyBarShowsLa
      ? Math.max(singleBase * 1.32, maxBarVal * 1.28)
      : Math.max(singleBase * 1.25, maxBarVal * 1.22);

    function byOf(val) {
      return lPlotY + lPlotH - (clamp(safeNum(val, 0), 0, yBarMax) / yBarMax) * lPlotH;
    }
    function bhOf(val) {
      return (clamp(safeNum(val, 0), 0, yBarMax) / yBarMax) * lPlotH;
    }

    // Horizontal Y gridlines (5 steps)
    for (var gy = 0; gy <= 4; gy++) {
      var gv = (yBarMax * gy) / 4.0;
      var gyp = byOf(gv);
      svg.push('<line x1="' + lPlotX + '" y1="' + fx(gyp) + '" x2="' + (lPlotX + lPlotW) + '" y2="' + fx(gyp) +
        '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
      svg.push('<text x="' + (lPlotX - 6) + '" y="' + fx(gyp + 3.2) +
        '" text-anchor="end" font-family="var(--font-mono)" font-size="8.8" fill="var(--chart-muted)">' + escXml(fmtCompact(gv)) + '</text>');
    }

    // Draw vertical stacked bars (5..7 bars depending on hybrid availability)
    var slotStep = lPlotW / bars.length;
    var barW = Math.min(bars.length >= 7 ? 36 : 40, slotStep - (bars.length >= 7 ? 15 : 18));
    var anyBarPhaseOverloaded = false;
    var anyBarStorageC7Fail = false;
    var anyBarBlocked = false;
    for (var bIdx = 0; bIdx < bars.length; bIdx++) {
      var b = bars[bIdx];
      var bx = lPlotX + bIdx * slotStep + (slotStep - barW) / 2.0;
      var hLoc = bhOf(b.local);
      var hLat = bhOf(b.lat);
      var hBw = bhOf(b.bw);
      var yBase = lPlotY + lPlotH;

      var isBarAnyOverloaded = (bIdx > 0) && (b.pcieCommOverloadFail || (b.commOverloadPhase && b.commOverloadPhase !== 'none'));
      var isBarPhaseOverloaded = (bIdx > 0) && (
        (m === 'prefill' && (b.commOverloadPhase === 'prefill' || b.commOverloadPhase === 'both')) ||
        (m === 'decode' && (b.commOverloadPhase === 'decode' || b.commOverloadPhase === 'both')) ||
        (b.pcieCommOverloadFail && b.commOverloadPhase === 'none' && b.commPct > 65)
      );
      if (isBarPhaseOverloaded) anyBarPhaseOverloaded = true;
      var isBarStorageC7Fail = Boolean(b.storageC7Fail);
      var isBarBlocked = isBarStorageC7Fail || (b.blockingConstraints && b.blockingConstraints.length > 0);
      if (isBarStorageC7Fail) anyBarStorageC7Fail = true;
      if (isBarBlocked) anyBarBlocked = true;

      var spColor = b.speedup >= 1.5 ? 'var(--color-pass)' : (b.speedup >= 0.99 ? 'var(--color-warn)' : 'var(--color-fail)');
      var showBarLa = (m === 'decode' && bIdx > 0 && hasLookaheadPath && b.laSpeedup !== null && Math.abs(b.effSpeedup - b.speedup) > 0.015);
      var effSpColor = b.effSpeedup >= 1.5 ? 'var(--color-pass)' : (b.effSpeedup >= 0.99 ? 'var(--color-warn)' : 'var(--color-fail)');
      var bTtRows = [
        ['互联模式', b.link || b.sub],
        ['本地计算/HBM', fmtCompact(b.local) + ' ' + unitStr],
        ['通信延迟 alpha', fmtCompact(b.lat) + ' ' + unitStr],
        ['通信带宽 beta', fmtCompact(b.bw) + ' ' + unitStr],
        ['合计 / 通信占比', fmtCompact(b.total) + ' ' + unitStr + ' (' + fmtNum(b.commPct, 1) + '%)'],
        [(m === 'decode' && hasLookaheadPath) ? '串行内核加速 vs 1x' : '净加速比 vs 1x', fmtNum(b.speedup, 2) + 'x' + (b.speedup < 0.99 ? ' (负加速墙!)' : '')]
      ];
      if (isBarAnyOverloaded) {
        var ovDiagTxt = b.commOverloadPhase === 'both'
          ? ('Decode (' + fmtNum(b.decCommPct, 1) + '%) 与 Prefill (' + fmtNum(b.preCommPct, 1) + '%) 通信均 > 65% (C7 FAIL)')
          : (b.commOverloadPhase === 'prefill'
            ? ('Prefill 通信 ' + fmtNum(b.preCommPct, 1) + '% > 65% 过载 (C7 FAIL)')
            : (b.commOverloadPhase === 'decode'
              ? ('Decode 通信 ' + fmtNum(b.decCommPct, 1) + '% > 65% 过载 (C7 FAIL)')
              : ('PCIe 通信 ' + fmtNum(b.commPct, 1) + '% > 65% 过载 (C7 FAIL)')));
        bTtRows.push(['C7 通信过载诊断', ovDiagTxt]);
      }
      if (isBarStorageC7Fail) {
        bTtRows.push(['存储 C7 约束', 'FAIL' + (b.storageC7Reasons.length > 0 ? (' (' + b.storageC7Reasons.join('; ') + ')') : ' (SSD 读放大/PCIe 回捞越界)')]);
      }
      if (b.blockingConstraints && b.blockingConstraints.length > 0) {
        bTtRows.push(['阻断约束', b.blockingConstraints.join(', ')]);
      }
      if (m === 'decode' && hasLookaheadPath && b.laSpeedup !== null) {
        bTtRows.push(['前瞻关键路径加速 (生效)', fmtNum(b.effSpeedup, 2) + 'x' + (b.effSpeedup < 0.99 ? ' (关键路径回退)' : '')]);
        if (b.moeStepSpeedup !== null) {
          bTtRows.push(['含 MoE 窗口整步加速', fmtNum(b.moeStepSpeedup, 2) + 'x']);
        }
      }
      bTtRows.push([cfg.ssd_offload ? '单卡 HBM 驻留 KV' : '单卡 KV / 复制', fmtCompact(b.kvGib) + ' GiB (' + fmtNum(b.kvDup, 1) + 'x)']);
      if (m === 'decode') {
        var barBeIvs = normalizeIntervals(b.nBeIntervals, b.nBeInterval, b.nBe);
        if (b.nBe !== undefined || barBeIvs.length > 0) {
          bTtRows.push([hasBoundedOrMultiInterval(barBeIvs) ? '盈利区间 [N_lo, N_hi]' : '盈亏平衡 N*', fmtIntervalsExact(barBeIvs, b.nBe)]);
        }
      } else if (m === 'prefill') {
        if (b.rHide > 0) {
          var rHideTtVal = fmtCompact(b.rHide) + 'x';
          if (b.rHideTotal > 0 && Math.abs(b.rHideTotal - b.rHide) > 0.01 * b.rHide) {
            rHideTtVal += ' (累计 ' + fmtCompact(b.rHideTotal) + 'x)';
          }
          bTtRows.push(['Ring 单步掩盖 R_step', rHideTtVal]);
        }
        var barHideIvs = normalizeIntervals(b.nHideIntervals, null, b.nHide);
        if (b.nHide !== undefined || barHideIvs.length > 0) {
          bTtRows.push([hasBoundedOrMultiInterval(barHideIvs) ? 'Ring 掩盖区间' : 'Ring 掩盖门槛 N_hide', fmtIntervalsExact(barHideIvs, b.nHide)]);
        }
      }

      svg.push('<g' + ttAttrs(b.label + ' (' + b.sub + ')', bTtRows) + '>');
      if (b.isActive) {
        var actBarFail = isBarAnyOverloaded || isBarBlocked;
        var actBarCol = actBarFail ? 'var(--color-fail)' : 'var(--chart-c1)';
        svg.push('<rect x="' + fx(bx - 5) + '" y="' + (lPlotY + 2) + '" width="' + fx(barW + 10) + '" height="' + (lPlotH - 2) +
          '" rx="4" fill="' + actBarCol + '" fill-opacity="0.06" stroke="' + actBarCol + '" stroke-opacity="' + (actBarFail ? '0.6' : '0.35') + '" stroke-width="' + (actBarFail ? '1.3' : '1') + '" />');
      } else if (isBarPhaseOverloaded) {
        svg.push('<rect x="' + fx(bx - 3) + '" y="' + (lPlotY + 4) + '" width="' + fx(barW + 6) + '" height="' + (lPlotH - 4) +
          '" rx="3" fill="var(--color-fail)" fill-opacity="0.04" stroke="var(--color-fail)" stroke-opacity="0.38" stroke-dasharray="3,2" stroke-width="0.9" />');
      }

      var curTop = yBase;
      if (hLoc > 0.3) {
        var drawLoc = Math.max(2, hLoc);
        curTop -= drawLoc;
        svg.push('<rect x="' + fx(bx) + '" y="' + fx(curTop) + '" width="' + fx(barW) + '" height="' + fx(drawLoc) +
          '" rx="2" fill="var(--chart-c1)" fill-opacity="0.88" />');
      }
      if (hLat > 0.3) {
        var drawLat = Math.max(1.5, hLat);
        curTop -= drawLat;
        svg.push('<rect x="' + fx(bx) + '" y="' + fx(curTop) + '" width="' + fx(barW) + '" height="' + fx(drawLat) +
          '" fill="var(--chart-c4)" fill-opacity="0.9" />');
      }
      if (hBw > 0.3) {
        var drawBw = Math.max(1.5, hBw);
        curTop -= drawBw;
        svg.push('<rect x="' + fx(bx) + '" y="' + fx(curTop) + '" width="' + fx(barW) + '" height="' + fx(drawBw) +
          '" rx="2" fill="var(--chart-c6)" fill-opacity="0.9" />');
      }

      // Top speedup & latency readout above bar
      if (showBarLa) {
        var topTextLaY = Math.max(lPlotY + 10, curTop - 25);
        svg.push('<text x="' + fx(bx + barW / 2) + '" y="' + fx(topTextLaY) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.4" font-weight="700" fill="' + spColor + '">' +
          escXml(fmtNum(b.speedup, 2) + 'x') + '</text>');
        svg.push('<text x="' + fx(bx + barW / 2) + '" y="' + fx(topTextLaY + 9.8) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="7.5" font-weight="700" fill="' + effSpColor + '">' +
          escXml('LA ' + fmtNum(b.effSpeedup, 2) + 'x') + '</text>');
        svg.push('<text x="' + fx(bx + barW / 2) + '" y="' + fx(topTextLaY + 19.2) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="7.4" fill="var(--chart-muted)">' +
          escXml(fmtCompact(b.total)) + '</text>');
      } else {
        var topTextY = Math.max(lPlotY + 12, curTop - 15);
        svg.push('<text x="' + fx(bx + barW / 2) + '" y="' + fx(topTextY) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="' + (bars.length >= 7 ? '8.5' : '8.9') + '" font-weight="700" fill="' + spColor + '">' +
          escXml(bIdx === 0 ? '1.00x' : (fmtNum(b.speedup, 2) + 'x')) + '</text>');
        svg.push('<text x="' + fx(bx + barW / 2) + '" y="' + fx(topTextY + 11) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="7.8" fill="var(--chart-muted)">' +
          escXml(fmtCompact(b.total)) + '</text>');
      }
      svg.push('</g>');

      // X-axis 2-line (or 3-line when blocked) bar labels
      var barLblFs = bars.length >= 7 ? (b.label.length >= 8 ? '7.6' : '8.2') : '8.8';
      var barSubFs = bars.length >= 7 ? '7.6' : '8.2';
      var barSubCol = (isBarPhaseOverloaded || b.pcieCommOverloadFail)
        ? 'var(--color-fail)'
        : (b.sub.indexOf('PCIe') >= 0 ? 'var(--color-warn)' : 'var(--chart-muted)');
      svg.push('<text x="' + fx(bx + barW / 2) + '" y="' + (lPlotY + lPlotH + 15) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="' + barLblFs + '" font-weight="' + (b.isActive ? '700' : '600') +
        '" fill="' + (b.isActive ? ((isBarAnyOverloaded || isBarBlocked) ? 'var(--color-fail)' : 'var(--chart-c1)') : 'var(--chart-text)') + '">' + escXml(b.label) + '</text>');
      svg.push('<text x="' + fx(bx + barW / 2) + '" y="' + (lPlotY + lPlotH + 27) +
        '" text-anchor="middle" font-family="var(--font-sans)" font-size="' + barSubFs + '" font-weight="' + (isBarPhaseOverloaded ? '700' : '400') + '" fill="' +
        barSubCol + '">' + escXml(b.sub) + '</text>');
      if (isBarBlocked) {
        var blkTag = isBarStorageC7Fail
          ? 'C7 存储 FAIL'
          : (b.blockingConstraints.length > 0 && b.blockingConstraints[0].length <= 10
            ? (b.blockingConstraints[0] + ' FAIL')
            : '硬约束 FAIL');
        svg.push('<text x="' + fx(bx + barW / 2) + '" y="' + (lPlotY + lPlotH + 38) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="6.9" font-weight="700" fill="var(--color-fail)">' +
          escXml(blkTag) + '</text>');
      }
    }

    // Horizontal 1x baseline dashed line drawn on top of bars
    var baseLineY = byOf(singleBase);
    svg.push('<line x1="' + lPlotX + '" y1="' + fx(baseLineY) + '" x2="' + (lPlotX + lPlotW) + '" y2="' + fx(baseLineY) +
      '" stroke="var(--color-fail)" stroke-width="1.5" stroke-dasharray="5,3" />');
    svg.push('<rect x="' + (lPlotX + lPlotW - 58) + '" y="' + fx(clamp(baseLineY - 15, lPlotY + 2, lPlotY + lPlotH - 16)) +
      '" width="54" height="14" rx="3" fill="var(--chart-bg)" fill-opacity="0.92" stroke="var(--color-fail)" stroke-opacity="0.55" stroke-width="0.8" />');
    svg.push('<text x="' + (lPlotX + lPlotW - 31) + '" y="' + fx(clamp(baseLineY - 5, lPlotY + 12, lPlotY + lPlotH - 6)) +
      '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.2" font-weight="700" fill="var(--color-fail)">1x 基线</text>');

    svg.push('<text x="20" y="' + fx(lPlotY + lPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 20 ' +
      fx(lPlotY + lPlotH / 2) + ')" font-family="var(--font-sans)" font-size="9.8" font-weight="600" fill="var(--chart-muted)">' +
      svgSub('单层延迟 (' + unitStr + ', 越低越快)') + '</text>');
    var leftFootCaption = (anyBarPhaseOverloaded && anyBarStorageC7Fail)
      ? '红框柱体 >65% 通信过载; C7 存储 FAIL (详见悬浮提示)'
      : (anyBarPhaseOverloaded
        ? '红框柱体触发 >65% 通信过载 (C7 FAIL); 高于 1x 虚线即负加速墙'
        : (anyBarStorageC7Fail
          ? '标注 C7 存储 FAIL 柱体受 SSD 读放大/PCIe 回捞阻断 (详见悬浮提示)'
          : (anyBarBlocked
            ? '标注硬约束 FAIL 柱体存在非并行阻断约束 (详见悬浮提示)'
            : (anyBarShowsLa
              ? '红色 1x 虚线为串行基线; LA 为前瞻/SSD 生效关键路径加速比'
              : '高于红色 1x 虚线即落入通信负加速墙 (< 1.0x)'))));
    svg.push('<text x="' + fx(lPlotX + lPlotW / 2) + '" y="398" text-anchor="middle" font-family="var(--font-sans)" font-size="8.6" fill="' +
      ((anyBarPhaseOverloaded || anyBarStorageC7Fail || anyBarBlocked) ? 'var(--color-fail)' : 'var(--chart-muted)') + '">' +
      escXml(leftFootCaption) + '</text>');

    // =========================================================================
    // RIGHT PANEL (x: 492..910): 4K -> 2M Context Scaling Curves (Log-Y)
    // =========================================================================
    var rBoxX = 492;
    var rBoxW = 418;
    var rPlotX = rBoxX + 52;
    var rPlotY = 66;
    var rPlotW = rBoxW - 68;
    var rPlotH = 278;

    var pts = Array.isArray(sweep.points) ? sweep.points : [];
    var nPts = pts.length;
    var useStepHide = (nPts > 0 && pts[0].cp_su_r_hide_step !== undefined && pts[0].cp_su_r_hide_step !== null);
    var suHideKey = useStepHide ? 'cp_su_r_hide_step' : 'cp_su_r_hide';
    var pcieHideKey = useStepHide ? 'cp_pcie_r_hide_step' : 'cp_pcie_r_hide';

    var suCpPair = (result.scale_up_compare && result.scale_up_compare.cp_pair) ? result.scale_up_compare.cp_pair : null;
    var ivSu = sweep.n_breakeven_interval_su ||
      (rowCp && rowCp.with_scale_up && rowCp.with_scale_up.n_breakeven_interval) ||
      (suCpPair && suCpPair.with_scale_up && suCpPair.with_scale_up.n_breakeven_interval) || null;
    var ivPcie = sweep.n_breakeven_interval_pcie ||
      (rowCp && rowCp.without_scale_up && rowCp.without_scale_up.n_breakeven_interval) ||
      (suCpPair && suCpPair.without_scale_up && suCpPair.without_scale_up.n_breakeven_interval) || null;
    var rawBeIvsSu = sweep.n_breakeven_intervals_su ||
      (rowCp && rowCp.with_scale_up && rowCp.with_scale_up.n_breakeven_intervals) ||
      (suCpPair && suCpPair.with_scale_up && suCpPair.with_scale_up.n_breakeven_intervals) || null;
    var rawBeIvsPcie = sweep.n_breakeven_intervals_pcie ||
      (rowCp && rowCp.without_scale_up && rowCp.without_scale_up.n_breakeven_intervals) ||
      (suCpPair && suCpPair.without_scale_up && suCpPair.without_scale_up.n_breakeven_intervals) || null;
    var rawHideIvsSu = sweep.n_hide_intervals_su ||
      (rowCp && rowCp.with_scale_up && rowCp.with_scale_up.n_hide_intervals) ||
      (suCpPair && suCpPair.with_scale_up && suCpPair.with_scale_up.n_hide_intervals) || null;
    var rawHideIvsPcie = sweep.n_hide_intervals_pcie ||
      (rowCp && rowCp.without_scale_up && rowCp.without_scale_up.n_hide_intervals) ||
      (suCpPair && suCpPair.without_scale_up && suCpPair.without_scale_up.n_hide_intervals) || null;

    var beIvsSu = normalizeIntervals(rawBeIvsSu, ivSu, sweep.n_breakeven_su);
    var beIvsPcie = normalizeIntervals(rawBeIvsPcie, ivPcie, sweep.n_breakeven_pcie);
    var hideIvsSu = normalizeIntervals(rawHideIvsSu, null, sweep.n_hide_su);
    var hideIvsPcie = normalizeIntervals(rawHideIvsPcie, null, sweep.n_hide_pcie);
    var hasMultiOrBoundedDec = (m === 'decode') && (hasBoundedOrMultiInterval(beIvsSu) || hasBoundedOrMultiInterval(beIvsPcie));
    var hasMultiOrBoundedPre = (m === 'prefill') && (hasBoundedOrMultiInterval(hideIvsSu) || hasBoundedOrMultiInterval(hideIvsPcie));

    var isUlyssesPre = (m === 'prefill' && activeScheme === 'ulysses');
    svg.push('<rect x="' + rBoxX + '" y="10" width="' + rBoxW + '" height="400" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="' + (rBoxX + 14) + '" y="30" font-family="var(--font-sans)" font-size="11.6" font-weight="700" fill="var(--chart-text)">' +
      svgSub(m === 'decode'
        ? ('4K-2M Decode 净加速与盈亏平衡 (P=' + pRef + ')')
        : (isUlyssesPre
          ? ('4K-2M Prefill 净加速 (Ulysses, P=' + pRef + ')')
          : ('4K-2M Prefill 单步掩盖 R_step 与加速 (P=' + pRef + ')'))) + '</text>');

    var rSeries = (m === 'decode')
      ? [
          { key: 'cp_su_dec_x', label: 'CP (Scale-Up)', color: 'var(--chart-c1)', dash: '' },
          { key: 'cp_pcie_dec_x', label: 'CP (PCIe)', color: 'var(--chart-c4)', dash: '5,3' },
          { key: 'tp_su_dec_x', label: 'TP (Scale-Up)', color: 'var(--chart-c2)', dash: '' },
          { key: 'tp_pcie_dec_x', label: 'TP (PCIe)', color: 'var(--chart-c6)', dash: '4,3' }
        ]
      : (isUlyssesPre
        ? [
            { key: 'cp_su_pre_x', label: 'CP Ulysses (SU)', color: 'var(--chart-c1)', dash: '' },
            { key: 'cp_pcie_pre_x', label: 'CP Ulysses (PCIe)', color: 'var(--chart-c4)', dash: '5,3' },
            { key: 'tp_su_pre_x', label: 'TP 加速 (SU)', color: 'var(--chart-c2)', dash: '' },
            { key: 'tp_pcie_pre_x', label: 'TP 加速 (PCIe)', color: 'var(--chart-c6)', dash: '4,3' }
          ]
        : [
            { key: suHideKey, label: 'CP R_step (SU)', color: 'var(--chart-c1)', dash: '' },
            { key: pcieHideKey, label: 'CP R_step (PCIe)', color: 'var(--chart-c4)', dash: '5,3' },
            { key: 'tp_su_pre_x', label: 'TP 加速 (SU)', color: 'var(--chart-c2)', dash: '' },
            { key: 'tp_pcie_pre_x', label: 'TP 加速 (PCIe)', color: 'var(--chart-c6)', dash: '4,3' }
          ]);

    var rlX = rBoxX + 14;
    for (var rsi = 0; rsi < rSeries.length; rsi++) {
      var rs = rSeries[rsi];
      svg.push('<line x1="' + fx(rlX) + '" y1="45.5" x2="' + fx(rlX + 12) + '" y2="45.5" stroke="' + rs.color +
        '" stroke-width="' + (rs.dash ? '1.9' : '2.4') + '" ' + (rs.dash ? 'stroke-dasharray="' + rs.dash + '" ' : '') + '/>');
      svg.push('<text x="' + fx(rlX + 15) + '" y="49" font-family="var(--font-sans)" font-size="8.4" fill="var(--chart-muted)">' + svgSub(rs.label) + '</text>');
      rlX += 18 + estimateTextWidth(svgMath(rs.label), 8.4) + 5;
    }

    svg.push('<rect x="' + rPlotX + '" y="' + rPlotY + '" width="' + rPlotW + '" height="' + rPlotH +
      '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

    if (nPts > 0) {
      var minVal = 0.25;
      var maxVal = Math.max(2.0, pRef * 1.15);
      for (var pi2 = 0; pi2 < nPts; pi2++) {
        for (var si2 = 0; si2 < rSeries.length; si2++) {
          var v2 = pts[pi2][rSeries[si2].key];
          if (typeof v2 === 'number' && isFinite(v2) && v2 > 0) {
            if (v2 < minVal) minVal = v2;
            if (v2 > maxVal) maxVal = v2;
          }
        }
      }
      var yLogLo = Math.max(0.03, minVal * 0.7);
      var yLogHi = Math.min(2000, maxVal * 1.45);
      if (!isFinite(yLogHi) || yLogHi <= yLogLo * 1.1) yLogHi = yLogLo * 10;
      var logLo = safeLog10(yLogLo);
      var logHi = safeLog10(yLogHi);

      var nMin = safePos(pts[0].N, 4096);
      var nMax = safePos(pts[nPts - 1].N, 2097152);
      var logNMin = safeLog10(nMin);
      var logNMax = safeLog10(Math.max(nMax, nMin * 2));

      function rxOfN(nVal) {
        var cn = clamp(safePos(nVal, nMin), nMin, nMax);
        return rPlotX + ((safeLog10(cn) - logNMin) / (logNMax - logNMin)) * rPlotW;
      }
      function ryOfV(val) {
        var cv = clamp(safePos(val, yLogLo), yLogLo, yLogHi);
        return rPlotY + rPlotH - ((safeLog10(cv) - logLo) / (logHi - logLo)) * rPlotH;
      }

      // Shade < 1.0x slowdown / unhidden region
      var yOne = ryOfV(1.0);
      if (yOne < rPlotY + rPlotH) {
        svg.push('<rect x="' + rPlotX + '" y="' + fx(yOne) + '" width="' + rPlotW + '" height="' + fx(rPlotY + rPlotH - yOne) +
          '" fill="var(--color-fail)" fill-opacity="0.06" />');
      }

      // Y gridlines (log ticks)
      var rYTicks = getLogTicks(yLogLo, yLogHi);
      for (var ryi = 0; ryi < rYTicks.length; ryi++) {
        var ryv = rYTicks[ryi];
        var ryp = ryOfV(ryv);
        svg.push('<line x1="' + rPlotX + '" y1="' + fx(ryp) + '" x2="' + (rPlotX + rPlotW) + '" y2="' + fx(ryp) +
          '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
        svg.push('<text x="' + (rPlotX - 6) + '" y="' + fx(ryp + 3.2) +
          '" text-anchor="end" font-family="var(--font-mono)" font-size="8.8" fill="var(--chart-muted)">' +
          escXml(fmtTick(ryv) + 'x') + '</text>');
      }

      // X gridlines & labels
      for (var rxi = 0; rxi < nPts; rxi++) {
        var rxp = rxOfN(pts[rxi].N);
        svg.push('<line x1="' + fx(rxp) + '" y1="' + rPlotY + '" x2="' + fx(rxp) + '" y2="' + (rPlotY + rPlotH) +
          '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
        svg.push('<text x="' + fx(rxp) + '" y="' + (rPlotY + rPlotH + 15) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.6" fill="var(--chart-muted)">' +
          escXml(pts[rxi].label) + '</text>');
      }

      // 1.0x break-even horizontal line
      svg.push('<line x1="' + rPlotX + '" y1="' + fx(yOne) + '" x2="' + (rPlotX + rPlotW) + '" y2="' + fx(yOne) +
        '" stroke="var(--color-fail)" stroke-width="1.5" stroke-dasharray="5,3" />');
      svg.push('<text x="' + (rPlotX + 5) + '" y="' + fx(yOne - 4) +
        '" font-family="var(--font-mono)" font-size="8.4" font-weight="700" fill="var(--color-fail)">' +
        escXml(m === 'decode' ? '1.0x 盈亏平衡线' : (isUlyssesPre ? '1.0x 净加速盈亏线' : '1.0x 单步掩盖/盈亏线')) + '</text>');

      // N_breakeven / multi-interval / N_hide markers for Scale-Up & PCIe
      var activeIvsSu = (m === 'decode') ? beIvsSu : (isUlyssesPre ? [] : hideIvsSu);
      var activeIvsPcie = (m === 'decode') ? beIvsPcie : (isUlyssesPre ? [] : hideIvsPcie);
      var nMarkSu = (m === 'decode') ? sweep.n_breakeven_su : sweep.n_hide_su;
      var nMarkPcie = (m === 'decode') ? sweep.n_breakeven_pcie : sweep.n_hide_pcie;
      var nTagPre = (m === 'decode') ? 'N*' : 'N_hide';
      var placedNMarks = [];

      function addIntervalOrMark(ivs, nSingle, tag, color) {
        if (!Array.isArray(ivs) || ivs.length === 0) return;
        if (ivs.length === 1 && !isFinite(ivs[0][1])) {
          var n0 = ivs[0][0];
          if (typeof n0 === 'number' && isFinite(n0) && n0 >= nMin && n0 <= nMax) {
            placedNMarks.push({
              xMid: rxOfN(n0),
              lbl: nTagPre + '(' + tag + ')=' + fmtNTokens(n0),
              color: color,
              drawLine: true
            });
          }
          return;
        }
        var firstVisMid = null;
        var lastDrawnLineX = -1e9;
        for (var ii = 0; ii < ivs.length; ii++) {
          var lo = ivs[ii][0];
          var hi = ivs[ii][1];
          if (typeof lo !== 'number' || !isFinite(lo) || lo <= 0) continue;
          var hiFinite = (typeof hi === 'number' && isFinite(hi));
          if (hiFinite && hi < lo) continue;
          var loVis = Math.max(nMin, lo);
          var hiVis = Math.min(nMax, hiFinite ? hi : nMax);
          if (!isFinite(loVis) || !isFinite(hiVis) || hiVis < loVis) continue;
          if (hiVis === loVis && (lo < nMin || lo > nMax)) continue;
          var xLo = rxOfN(loVis);
          var xHi = rxOfN(hiVis);
          if (!isFinite(xLo) || !isFinite(xHi) || xHi < xLo) continue;
          if (hiVis > loVis && xHi > xLo) {
            var spanW = Math.max(0.5, xHi - xLo);
            svg.push('<rect x="' + fx(xLo) + '" y="' + rPlotY + '" width="' + fx(spanW) + '" height="' + rPlotH +
              '" fill="' + color + '" fill-opacity="0.09" />');
          }
          if (lo >= nMin && lo <= nMax && Math.abs(xLo - lastDrawnLineX) >= 1.5) {
            svg.push('<line x1="' + fx(xLo) + '" y1="' + rPlotY + '" x2="' + fx(xLo) + '" y2="' + (rPlotY + rPlotH) +
              '" stroke="' + color + '" stroke-width="1.3" stroke-dasharray="4,2" />');
            lastDrawnLineX = xLo;
          }
          if (hiFinite && hi >= nMin && hi <= nMax && Math.abs(xHi - xLo) > 0.25 && Math.abs(xHi - lastDrawnLineX) >= 1.5) {
            svg.push('<line x1="' + fx(xHi) + '" y1="' + rPlotY + '" x2="' + fx(xHi) + '" y2="' + (rPlotY + rPlotH) +
              '" stroke="' + color + '" stroke-width="1.3" stroke-dasharray="4,2" />');
            lastDrawnLineX = xHi;
          }
          if (firstVisMid === null) firstVisMid = (xLo + xHi) / 2;
        }
        if (firstVisMid !== null) {
          placedNMarks.push({
            xMid: firstVisMid,
            lbl: (m === 'decode' ? '盈利(' : '掩盖(') + tag + ') ' + fmtIntervalsCompact(ivs, nSingle),
            color: color,
            drawLine: false
          });
        }
      }

      addIntervalOrMark(activeIvsSu, nMarkSu, 'SU', 'var(--chart-c1)');
      addIntervalOrMark(activeIvsPcie, nMarkPcie, 'PCIe', 'var(--chart-c4)');

      for (var nmi = 0; nmi < placedNMarks.length; nmi++) {
        var nm = placedNMarks[nmi];
        var nmx = nm.xMid;
        if (nm.drawLine && isFinite(nmx)) {
          svg.push('<line x1="' + fx(nmx) + '" y1="' + rPlotY + '" x2="' + fx(nmx) + '" y2="' + (rPlotY + rPlotH) +
            '" stroke="' + nm.color + '" stroke-width="1.3" stroke-dasharray="4,2" />');
        }
        var nmFs = 7.8;
        var nmEst = estimateTextWidth(svgMath(nm.lbl), nmFs) + 10;
        if (nmEst > rPlotW - 4) {
          nmFs = Math.max(6.4, Number((7.8 * (rPlotW - 14) / Math.max(1, nmEst - 10)).toFixed(1)));
          nmEst = estimateTextWidth(svgMath(nm.lbl), nmFs) + 10;
        }
        var nmW = Math.min(rPlotW - 4, Math.max(66, nmEst));
        var nmBx = clamp(nmx - nmW / 2, rPlotX + 2, rPlotX + rPlotW - nmW - 2);
        var nmBy = rPlotY + 6 + nmi * 18;
        svg.push('<rect x="' + fx(nmBx) + '" y="' + nmBy + '" width="' + fx(nmW) + '" height="14" rx="3" fill="var(--chart-bg)" fill-opacity="0.92" stroke="' +
          nm.color + '" stroke-width="0.9" />');
        svg.push('<text x="' + fx(nmBx + nmW / 2) + '" y="' + (nmBy + 10) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="' + nmFs + '" font-weight="700" fill="' + nm.color + '">' +
          svgSub(nm.lbl) + '</text>');
      }

      // Active N vertical cursor
      var curN = safePos(cfg.N, 1048576);
      if (curN >= nMin && curN <= nMax) {
        var cnx = rxOfN(curN);
        svg.push('<line x1="' + fx(cnx) + '" y1="' + rPlotY + '" x2="' + fx(cnx) + '" y2="' + (rPlotY + rPlotH) +
          '" stroke="var(--color-pass)" stroke-width="1.6" stroke-opacity="0.75" />');
      }

      // Draw 4 curves
      for (var sci = 0; sci < rSeries.length; sci++) {
        var sc = rSeries[sci];
        var dStr = '';
        var started = false;
        for (var pk = 0; pk < nPts; pk++) {
          var pv = pts[pk][sc.key];
          if (typeof pv !== 'number' || !isFinite(pv) || pv <= 0) continue;
          dStr += (!started ? 'M ' : ' L ') + fx(rxOfN(pts[pk].N)) + ' ' + fx(ryOfV(pv));
          started = true;
        }
        if (dStr) {
          svg.push('<path d="' + dStr + '" fill="none" stroke="' + sc.color + '" stroke-width="' +
            (sc.dash ? '2.0' : '2.4') + '" ' + (sc.dash ? 'stroke-dasharray="' + sc.dash + '" ' : '') + '/>');
        }
      }

      // Dots & interactive hover bands
      var bandWR = nPts > 1 ? (rPlotW / (nPts - 1)) : 36;
      for (var hi2 = 0; hi2 < nPts; hi2++) {
        var hp2 = pts[hi2];
        var hx2 = rxOfN(hp2.N);
        for (var di2 = 0; di2 < rSeries.length; di2++) {
          var dv2 = hp2[rSeries[di2].key];
          if (typeof dv2 === 'number' && isFinite(dv2) && dv2 > 0) {
            svg.push('<circle cx="' + fx(hx2) + '" cy="' + fx(ryOfV(dv2)) + '" r="3.1" fill="' + rSeries[di2].color + '" stroke="var(--chart-bg)" stroke-width="1.1" />');
          }
        }
        var suStepDisp = fmtCompact(hp2[suHideKey]) + 'x' +
          (useStepHide && typeof hp2.cp_su_r_hide === 'number' && Math.abs(hp2.cp_su_r_hide - hp2[suHideKey]) > 0.01 * Math.max(1e-6, hp2[suHideKey])
            ? (' (累计 ' + fmtCompact(hp2.cp_su_r_hide) + 'x)') : '');
        var pcieStepDisp = fmtCompact(hp2[pcieHideKey]) + 'x' +
          (useStepHide && typeof hp2.cp_pcie_r_hide === 'number' && Math.abs(hp2.cp_pcie_r_hide - hp2[pcieHideKey]) > 0.01 * Math.max(1e-6, hp2[pcieHideKey])
            ? (' (累计 ' + fmtCompact(hp2.cp_pcie_r_hide) + 'x)') : '');
        var pTtRows = (m === 'decode')
          ? [
              ['CP (Scale-Up) 加速', fmtNum(hp2.cp_su_dec_x, 2) + 'x'],
              ['CP (PCIe-Only) 加速', fmtNum(hp2.cp_pcie_dec_x, 2) + 'x'],
              ['TP (Scale-Up) 加速', fmtNum(hp2.tp_su_dec_x, 2) + 'x'],
              ['TP (PCIe-Only) 加速', fmtNum(hp2.tp_pcie_dec_x, 2) + 'x'],
              [hasMultiOrBoundedDec ? '盈利区间 SU / PCIe' : 'CP 盈亏平衡 SU / PCIe', fmtIntervalsExact(beIvsSu, sweep.n_breakeven_su) + ' / ' + fmtIntervalsExact(beIvsPcie, sweep.n_breakeven_pcie)]
            ]
          : (isUlyssesPre
            ? [
                ['CP Ulysses 加速 (SU)', fmtNum(hp2.cp_su_pre_x, 2) + 'x'],
                ['CP Ulysses 加速 (PCIe)', fmtNum(hp2.cp_pcie_pre_x, 2) + 'x'],
                ['TP Prefill 加速 SU/PCIe', fmtNum(hp2.tp_su_pre_x, 2) + 'x / ' + fmtNum(hp2.tp_pcie_pre_x, 2) + 'x'],
                ['通信重叠模式', '阻塞式 All-to-All (R_hide=0, 零计算重叠)']
              ]
            : [
                ['CP Ring 单步 R_step (SU)', suStepDisp],
                ['CP Ring 单步 R_step (PCIe)', pcieStepDisp],
                ['CP Prefill 加速 SU/PCIe', fmtNum(hp2.cp_su_pre_x, 2) + 'x / ' + fmtNum(hp2.cp_pcie_pre_x, 2) + 'x'],
                ['TP Prefill 加速 SU/PCIe', fmtNum(hp2.tp_su_pre_x, 2) + 'x / ' + fmtNum(hp2.tp_pcie_pre_x, 2) + 'x'],
                [hasMultiOrBoundedPre ? 'Ring 掩盖区间 SU/PCIe' : '单步掩盖门槛 N_hide SU/PCIe', fmtIntervalsExact(hideIvsSu, sweep.n_hide_su) + ' / ' + fmtIntervalsExact(hideIvsPcie, sweep.n_hide_pcie)]
              ]);
        svg.push('<rect x="' + fx(Math.max(rPlotX, hx2 - bandWR / 2)) + '" y="' + rPlotY +
          '" width="' + fx(Math.min(bandWR, rPlotW)) + '" height="' + rPlotH + '" fill="transparent"' +
          ttAttrs('上下文 N = ' + hp2.label + ' (P=' + pRef + ')', pTtRows) + ' />');
      }
    } else {
      svg.push('<text x="' + fx(rPlotX + rPlotW / 2) + '" y="' + fx(rPlotY + rPlotH / 2) +
        '" text-anchor="middle" font-family="var(--font-sans)" font-size="11" fill="var(--chart-muted)">等待并行扩展仿真数据...</text>');
    }

    // Bottom readout strip on Right Panel
    var botNote = (m === 'decode')
      ? (hasMultiOrBoundedDec
        ? ('盈利区间: SU ' + fmtIntervalsCompact(beIvsSu, sweep.n_breakeven_su) + ' | PCIe ' + fmtIntervalsCompact(beIvsPcie, sweep.n_breakeven_pcie))
        : ('CP 盈亏平衡 N*: Scale-Up ' + fmtNTokens(sweep.n_breakeven_su) + ' vs PCIe-Only ' + fmtNTokens(sweep.n_breakeven_pcie)))
      : (isUlyssesPre
        ? 'Ulysses 阻塞式 All-to-All (R_hide=0): 展示 CP/TP Prefill 净加速比 (x)'
        : (hasMultiOrBoundedPre
          ? ('Ring 掩盖区间: SU ' + fmtIntervalsCompact(hideIvsSu, sweep.n_hide_su) + ' | PCIe ' + fmtIntervalsCompact(hideIvsPcie, sweep.n_hide_pcie))
          : ('Ring 单步掩盖 N_hide: Scale-Up ' + fmtNTokens(sweep.n_hide_su) + ' vs PCIe-Only ' + fmtNTokens(sweep.n_hide_pcie))));
    var botNoteEst88 = estimateTextWidth(svgMath(botNote), 8.8);
    var botNoteFont = '8.8';
    if (botNoteEst88 > rBoxW - 20) {
      botNoteFont = String(Math.max(6.6, Number((8.8 * (rBoxW - 22) / Math.max(1, botNoteEst88)).toFixed(1))));
    }
    svg.push('<text x="' + fx(rPlotX + rPlotW / 2) + '" y="378" text-anchor="middle" font-family="var(--font-sans)" font-size="9.6" font-weight="600" fill="var(--chart-muted)">上下文长度 N (Log Scale)</text>');
    svg.push('<text x="' + fx(rPlotX + rPlotW / 2) + '" y="398" text-anchor="middle" font-family="var(--font-mono)" font-size="' + botNoteFont + '" font-weight="600" fill="var(--chart-text)">' + svgSub(botNote) + '</text>');
    svg.push('<text x="' + (rBoxX + 16) + '" y="' + fx(rPlotY + rPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 ' +
      (rBoxX + 16) + ' ' + fx(rPlotY + rPlotH / 2) + ')" font-family="var(--font-sans)" font-size="9.6" font-weight="600" fill="var(--chart-muted)">' +
      svgSub(m === 'decode' ? 'Decode 净加速比 (x, Log)' : (isUlyssesPre ? 'Prefill 净加速比 (x, Log)' : 'R_step / Prefill 加速 (x, Log)')) + '</text>');

    svg.push('</svg>');
    container.innerHTML = svg.join('');
    bindTooltips(container, actualTooltip);
  }

  // ---------------------------------------------------------------------------
  // Helper: Compact ms / s formatter for Training & PD Disaggregation charts
  // ---------------------------------------------------------------------------
  function fmtMsShort(val) {
    if (typeof val !== 'number' || !isFinite(val)) return '--';
    var abs = Math.abs(val);
    if (abs === 0) return '0 ms';
    if (abs < 0.01) return '<0.01ms';
    if (abs < 1) return val.toFixed(2) + 'ms';
    if (abs < 10) return val.toFixed(1) + 'ms';
    if (abs < 1000) return Math.round(val) + 'ms';
    var sec = val / 1000.0;
    if (sec < 10) return sec.toFixed(2) + 's';
    if (sec < 100) return sec.toFixed(1) + 's';
    if (sec < 10000) return Math.round(sec) + 's';
    return (sec / 1000.0).toFixed(1) + 'ks';
  }

  function fmtMsTick(val) {
    if (typeof val !== 'number' || !isFinite(val) || val <= 0) return '';
    if (val >= 1000000) return Math.round(val / 1000000) + 'ks';
    if (val >= 1000) {
      var s = val / 1000;
      return (Math.abs(s - Math.round(s)) < 1e-6 ? String(Math.round(s)) : s.toFixed(1)) + 's';
    }
    if (val >= 1) return (Math.abs(val - Math.round(val)) < 1e-6 ? String(Math.round(val)) : val.toFixed(1)) + 'ms';
    if (val >= 0.1) return val.toFixed(1) + 'ms';
    return val.toFixed(2) + 'ms';
  }

  function fmtPctTick(val) {
    if (typeof val !== 'number' || !isFinite(val) || val <= 0) return '';
    if (val >= 1000) return Math.round(val / 1000) + 'k%';
    if (val >= 1) return (Math.abs(val - Math.round(val)) < 1e-6 ? String(Math.round(val)) : val.toFixed(1)) + '%';
    if (val >= 0.1) return val.toFixed(1) + '%';
    return val.toFixed(2) + '%';
  }

  function svgRHideBwdLabel(prefix, suffix) {
    return escXml(prefix || '') + 'R<tspan dy="1.8" font-size="72%">bwd</tspan><tspan dy="-1.8">&#8203;</tspan>' + escXml(suffix || '');
  }

  // ===========================================================================
  // 7b. renderParallelScalingTrainBwd(container, result, parallelSweep, tooltipEl)
  //     Mode: 'train_bwd' - Training Fwd+Bwd Parallelism & Comm Hiding Chart
  // ===========================================================================
  function renderParallelScalingTrainBwd(container, result, parallelSweep, tooltipEl) {
    if (!container || !result) return;

    var cfg = result.cfg || {};
    var hw = result.hw || {};
    var tp = result.training_parallel || {};
    var sweep = parallelSweep;
    if (!sweep || !Array.isArray(sweep.points) || sweep.points.length === 0) {
      if (ns.Engine && typeof ns.Engine.sweepParallelContext === 'function') {
        sweep = ns.Engine.sweepParallelContext(cfg, hw);
      } else {
        sweep = { p_ref: safePos(tp.p_ref, 8), points: [] };
      }
    }

    var pRef = safePos(tp.p_ref, safePos(sweep.p_ref, 8));
    var stratMat = Array.isArray(tp.strategy_matrix) ? tp.strategy_matrix : [];

    function findTrainRow(id) {
      for (var i = 0; i < stratMat.length; i++) {
        var r = stratMat[i];
        if (r && (r.id === id || r.candidate_id === id)) return r;
      }
      return null;
    }

    var targetDefs = [
      { id: 'tp_sp', label: 'TP+SP', schemeKey: 'tp_sp' },
      { id: 'cp_ring', label: 'Ring', schemeKey: 'ring' },
      { id: 'cp_zigzag', label: 'ZigZag', schemeKey: 'zigzag_ring' },
      { id: 'cp_ulysses', label: 'Ulysses', schemeKey: 'ulysses' },
      { id: 'cp_usp', label: 'USP', schemeKey: 'usp' },
      { id: 'cp_sparse_dispatch', label: 'MagiSparse', schemeKey: 'sparse_dispatch' },
      { id: 'cp_topk_union', label: 'TopK-Union', schemeKey: 'topk_union' }
    ];

    var activeTp = safeNum(tp.eval_tp, safeNum(tp.tp_size, 1));
    var activeCp = safeNum(tp.eval_cp, safeNum(tp.cp_size, 1));
    var activeScheme = String(tp.cp_scheme || cfg.train_cp_scheme || 'zigzag_ring');

    var rows = [];
    for (var ti = 0; ti < targetDefs.length; ti++) {
      var td = targetDefs[ti];
      var found = findTrainRow(td.id);
      if (!found) continue;
      var isAct = (td.id === 'tp_sp' && activeTp > 1 && activeCp <= 1) ||
        (td.id !== 'tp_sp' && activeCp > 1 && activeTp <= 1 && activeScheme === td.schemeKey);
      rows.push({
        id: td.id,
        label: td.label,
        fullLabel: String(found.label || td.label),
        isActive: isAct,
        su: found.scale_up || null,
        rdma: found.scale_out_rdma || null
      });
    }

    var W = 920;
    var H = 420;
    var svg = [];
    svg.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
      '" role="img" aria-label="训练前反向并行延迟拆解与通信掩盖扩展图">');
    svg.push('<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="var(--chart-bg)" />');

    // =========================================================================
    // LEFT PANEL (x: 10..480): Horizontal Paired Stacked Bars (SU vs RDMA)
    // =========================================================================
    var lX = 10;
    var lW = 470;
    var lPlotX = 108;
    var lPlotY = 60;
    var lPlotW = 264;
    var lPlotH = 294;

    svg.push('<rect x="' + lX + '" y="10" width="' + lW + '" height="400" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="22" y="29" font-family="var(--font-sans)" font-size="11.2" font-weight="700" fill="var(--chart-text)">' +
      escXml('训练 Fwd+Bwd 并行拆解: Scale-Up vs RDMA (P=' + pRef + ')') + '</text>');

    // Compact legend row
    svg.push('<rect x="22" y="39" width="9" height="8" rx="1.5" fill="var(--chart-c1)" fill-opacity="0.88" />');
    svg.push('<text x="34" y="46.5" font-family="var(--font-sans)" font-size="8.6" fill="var(--chart-muted)">计算 Fwd+Bwd</text>');
    svg.push('<rect x="114" y="39" width="9" height="8" rx="1.5" fill="var(--chart-c6)" fill-opacity="0.90" />');
    svg.push('<text x="126" y="46.5" font-family="var(--font-sans)" font-size="8.6" fill="var(--chart-muted)">暴露通信</text>');
    svg.push('<circle cx="186" cy="43" r="3" fill="var(--chart-c2)" />');
    svg.push('<text x="192" y="46.5" font-family="var(--font-mono)" font-size="8.3" fill="var(--chart-muted)">SU (上条)</text>');
    svg.push('<circle cx="252" cy="43" r="3" fill="var(--chart-c4)" />');
    svg.push('<text x="258" y="46.5" font-family="var(--font-mono)" font-size="8.3" fill="var(--chart-muted)">RDMA (下条)</text>');
    svg.push('<text x="470" y="46.5" text-anchor="end" font-family="var(--font-mono)" font-size="8.0" font-weight="600" fill="var(--color-pass)">' +
      svgRHideBwdLabel('', '>=1x 掩盖') + '</text>');

    svg.push('<rect x="' + lPlotX + '" y="' + lPlotY + '" width="' + lPlotW + '" height="' + lPlotH +
      '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

    var anyTruncated = false;
    var anyInfeasible = false;

    if (rows.length > 0) {
      // Compute scale with outlier protection so normal strategies stay wide & readable
      var allTotals = [];
      for (var ri = 0; ri < rows.length; ri++) {
        var rSu = rows[ri].su;
        var rRd = rows[ri].rdma;
        if (rSu) {
          var tSu = Math.max(0, safeNum(rSu.t_comp_total_ms, 0)) + Math.max(0, safeNum(rSu.t_comm_exposed_ms, 0));
          if (tSu > 0) allTotals.push(tSu);
        }
        if (rRd) {
          var tRd = Math.max(0, safeNum(rRd.t_comp_total_ms, 0)) + Math.max(0, safeNum(rRd.t_comm_exposed_ms, 0));
          if (tRd > 0) allTotals.push(tRd);
        }
      }
      allTotals.sort(function (a, b) { return a - b; });
      var maxTot = allTotals.length > 0 ? allTotals[allTotals.length - 1] : 1;
      var medTot = allTotals.length > 0 ? allTotals[Math.floor(allTotals.length / 2)] : 1;
      var xBarMax = safePos(maxTot * 1.06, 1);
      if (medTot > 0 && maxTot > medTot * 6.0) {
        xBarMax = safePos(medTot * 5.0, 1);
      }

      function bwOf(val) {
        return (clamp(safeNum(val, 0), 0, xBarMax) / xBarMax) * lPlotW;
      }

      // Vertical X gridlines (4 steps)
      for (var gx = 0; gx <= 3; gx++) {
        var gVal = (xBarMax * gx) / 3.0;
        var gXp = lPlotX + (lPlotW * gx) / 3.0;
        if (gx > 0 && gx < 3) {
          svg.push('<line x1="' + fx(gXp) + '" y1="' + lPlotY + '" x2="' + fx(gXp) + '" y2="' + (lPlotY + lPlotH) +
            '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
        }
        var tAnchor = gx === 0 ? 'start' : (gx === 3 ? 'end' : 'middle');
        svg.push('<text x="' + fx(gXp) + '" y="' + (lPlotY + lPlotH + 13) +
          '" text-anchor="' + tAnchor + '" font-family="var(--font-mono)" font-size="8.2" fill="var(--chart-muted)">' +
          escXml(gx === 0 ? '0' : fmtMsShort(gVal)) + '</text>');
      }

      var rowStep = lPlotH / rows.length;
      var barH = Math.min(12.5, Math.max(8, (rowStep - 12) / 2.0));
      var barGap = 3;

      function renderSubBar(row, ep, isSu, yTop) {
        var fabTag = isSu ? 'SU' : 'RDMA';
        var fabName = isSu ? 'Scale-Up' : 'Scale-Out RDMA';
        var fabCol = isSu ? 'var(--chart-c2)' : 'var(--chart-c4)';
        var compMs = ep ? Math.max(0, safeNum(ep.t_comp_total_ms, 0)) : 0;
        var commMs = ep ? Math.max(0, safeNum(ep.t_comm_exposed_ms, 0)) : 0;
        var totMs = compMs + commMs;
        var ovPct = ep ? safeNum(ep.comm_overhead_pct, totMs > 0 ? (commMs / totMs) * 100 : 0) : 0;
        var rBwd = (ep && typeof ep.r_hide_bwd === 'number' && isFinite(ep.r_hide_bwd)) ? ep.r_hide_bwd : null;
        var rFwd = (ep && typeof ep.r_hide_fwd === 'number' && isFinite(ep.r_hide_fwd)) ? ep.r_hide_fwd : null;
        var sp = ep ? safeNum(ep.train_net_speedup, 1) : 1;
        var effPct = ep ? safeNum(ep.scaling_efficiency_pct, 0) : 0;
        var headFeas = ep ? (ep.head_feasible !== false) : true;
        var feasLbl = ep ? String(ep.feasible_label || '') : '';
        var isInfeas = (!headFeas) || (feasLbl.indexOf('不可行') >= 0);
        if (isInfeas) anyInfeasible = true;

        var isCapped = totMs > xBarMax * 1.001;
        if (isCapped) anyTruncated = true;

        // Tooltip rows
        var ttRows = [
          ['互联链路', ep && ep.link_label ? String(ep.link_label) : fabName],
          ['前向 + 反向计算', fmtMsShort(ep ? safeNum(ep.t_fwd_local_ms, 0) : 0) + ' + ' + fmtMsShort(ep ? safeNum(ep.t_bwd_local_ms, 0) : 0) + ' = ' + fmtMsShort(compMs)],
          ['暴露通信耗时', fmtMsShort(commMs) + ' (' + fmtNum(ovPct, 1) + '%)'],
          ['合计耗时 / 净加速', fmtMsShort(totMs) + ' (' + fmtNum(sp, 2) + 'x, 效率 ' + fmtNum(effPct, 1) + '%)'],
          ['反向掩盖比 R_bwd', (rBwd !== null && rBwd > 0) ? (fmtCompact(rBwd) + 'x' + (rBwd >= 1 ? ' (完全掩盖)' : ' (暴露)')) : 'N/A (阻塞通信)'],
          ['前向掩盖比 R_fwd', (rFwd !== null && rFwd > 0) ? (fmtCompact(rFwd) + 'x') : 'N/A']
        ];
        if (ep && typeof ep.act_mem_per_gpu_gib === 'number' && isFinite(ep.act_mem_per_gpu_gib)) {
          ttRows.push(['单卡激活显存', fmtCompact(ep.act_mem_per_gpu_gib) + ' GiB']);
        }
        if (ep && ep.causal_load_imbalance_x > 1.05) {
          ttRows.push(['因果负载不均衡', fmtNum(ep.causal_load_imbalance_x, 2) + 'x (朴素 Ring 惩罚)']);
        }
        if (ep && ep.topk_union_saturated) {
          ttRows.push(['TopK-Union 诊断', '块并集饱和 (f_eff=' + fmtNum(safeNum(ep.f_sparse_eff, 1), 2) + ')']);
        }
        ttRows.push(['可行性状态', isInfeas ? ('Infeasible: ' + (feasLbl || '头数不足')) : (feasLbl || String(ep ? ep.feasible_status : 'pass'))]);

        // Micro fabric label
        svg.push('<text x="' + (lPlotX - 5) + '" y="' + fx(yTop + barH * 0.78) +
          '" text-anchor="end" font-family="var(--font-mono)" font-size="7.3" font-weight="700" fill="' + fabCol + '">' +
          fabTag + '</text>');

        svg.push('<g' + ttAttrs(row.fullLabel + ' [' + fabName + ']', ttRows) + '>');
        // Transparent full-row hit target
        svg.push('<rect x="' + lPlotX + '" y="' + fx(yTop - 1) + '" width="' + (lPlotW + 96) + '" height="' + fx(barH + 2) + '" fill="transparent" />');

        if (isInfeas) {
          var infW = Math.max(18, Math.min(lPlotW, bwOf(totMs)));
          svg.push('<rect x="' + lPlotX + '" y="' + fx(yTop) + '" width="' + fx(infW) + '" height="' + fx(barH) +
            '" rx="2" fill="var(--color-fail)" fill-opacity="0.14" stroke="var(--color-fail)" stroke-width="1" stroke-dasharray="3,2" />');
          // Infeasible badge on right annotation column
          var bxInf = lPlotX + lPlotW + 6;
          svg.push('<rect x="' + bxInf + '" y="' + fx(yTop) + '" width="64" height="' + fx(barH) +
            '" rx="5" fill="var(--color-fail)" fill-opacity="0.15" stroke="var(--color-fail)" stroke-opacity="0.65" stroke-width="0.9" />');
          svg.push('<text x="' + fx(bxInf + 32) + '" y="' + fx(yTop + barH * 0.78) +
            '" text-anchor="middle" font-family="var(--font-mono)" font-size="7.4" font-weight="700" fill="var(--color-fail)">Infeasible</text>');
        } else {
          var wComp = bwOf(compMs);
          var remW = Math.max(0, lPlotW - wComp);
          var wComm = Math.min(remW, bwOf(commMs));
          if (compMs > 0 && wComp < 2) wComp = 2;
          if (commMs > 0 && wComm < 2 && remW >= 2) wComm = 2;

          if (wComp > 0) {
            svg.push('<rect x="' + lPlotX + '" y="' + fx(yTop) + '" width="' + fx(wComp) + '" height="' + fx(barH) +
              '" rx="2" fill="var(--chart-c1)" fill-opacity="' + (isSu ? '0.88' : '0.52') + '" />');
          }
          if (wComm > 0) {
            svg.push('<rect x="' + fx(lPlotX + wComp) + '" y="' + fx(yTop) + '" width="' + fx(wComm) + '" height="' + fx(barH) +
              '" rx="1.5" fill="var(--chart-c6)" fill-opacity="' + (isSu ? '0.92' : '0.82') + '" />');
          }
          if (isCapped) {
            svg.push('<rect x="' + (lPlotX + lPlotW - 15) + '" y="' + fx(yTop) + '" width="15" height="' + fx(barH) +
              '" rx="1.5" fill="var(--chart-bg)" fill-opacity="0.82" />');
            svg.push('<text x="' + (lPlotX + lPlotW - 7.5) + '" y="' + fx(yTop + barH * 0.80) +
              '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.0" font-weight="700" fill="var(--color-fail)">&gt;&gt;</text>');
          }

          // Right annotation: R_hide_bwd or comm_overhead_pct
          var annX = lPlotX + lPlotW + 6;
          var annY = yTop + barH * 0.78;
          if (rBwd !== null && rBwd > 0) {
            var rCol = rBwd >= 1.0 ? 'var(--color-pass)' : (rBwd >= 0.5 ? 'var(--color-warn)' : 'var(--color-fail)');
            var ovSuffix = ovPct >= 1.0 ? (' (' + fmtNum(ovPct, 0) + '%)') : '';
            svg.push('<text x="' + annX + '" y="' + fx(annY) +
              '" font-family="var(--font-mono)" font-size="7.6" font-weight="700" fill="' + rCol + '">' +
              svgRHideBwdLabel('', ' ' + fmtCompact(rBwd) + 'x' + ovSuffix) + '</text>');
          } else {
            var ovCol = ovPct >= 30 ? 'var(--color-fail)' : (ovPct >= 10 ? 'var(--color-warn)' : 'var(--color-pass)');
            svg.push('<text x="' + annX + '" y="' + fx(annY) +
              '" font-family="var(--font-mono)" font-size="7.6" font-weight="700" fill="' + ovCol + '">' +
              escXml('Comm ' + fmtNum(ovPct, 1) + '%') + '</text>');
          }
        }
        svg.push('</g>');
      }

      for (var rj = 0; rj < rows.length; rj++) {
        var rItem = rows[rj];
        var rowTop = lPlotY + rj * rowStep;
        var pairH = barH * 2 + barGap;
        var ySu = rowTop + (rowStep - pairH) / 2.0;
        var yRdma = ySu + barH + barGap;

        if (rItem.isActive) {
          svg.push('<rect x="16" y="' + fx(rowTop + 2) + '" width="458" height="' + fx(rowStep - 4) +
            '" rx="4" fill="var(--chart-c1)" fill-opacity="0.06" stroke="var(--chart-c1)" stroke-opacity="0.38" stroke-width="1" />');
        } else if (rj % 2 === 1) {
          svg.push('<rect x="' + (lPlotX + 1) + '" y="' + fx(rowTop) + '" width="' + (lPlotW - 2) + '" height="' + fx(rowStep) +
            '" fill="var(--chart-surface)" fill-opacity="0.45" />');
        }
        if (rj > 0) {
          svg.push('<line x1="18" y1="' + fx(rowTop) + '" x2="472" y2="' + fx(rowTop) +
            '" stroke="var(--chart-grid)" stroke-width="0.7" stroke-opacity="0.7" />');
        }

        // Strategy name
        svg.push('<text x="20" y="' + fx(rowTop + rowStep * 0.54) +
          '" font-family="var(--font-mono)" font-size="8.6" font-weight="' + (rItem.isActive ? '700' : '600') +
          '" fill="' + (rItem.isActive ? 'var(--chart-c1)' : 'var(--chart-text)') + '">' +
          escXml(rItem.label) + '</text>');

        renderSubBar(rItem, rItem.su, true, ySu);
        renderSubBar(rItem, rItem.rdma, false, yRdma);
      }
    } else {
      svg.push('<text x="' + fx(lPlotX + lPlotW / 2) + '" y="' + fx(lPlotY + lPlotH / 2) +
        '" text-anchor="middle" font-family="var(--font-sans)" font-size="11" fill="var(--chart-muted)">暂无训练并行矩阵数据</text>');
    }

    var lTrainFoot = anyTruncated
      ? '注: >> 标示柱体超出横轴截断上限 (悬浮查看精确 ms); 右侧标注反向掩盖比或通信占比'
      : (anyInfeasible
        ? '注: Infeasible 标示头数不足以支撑该并行度; 右侧标注反向掩盖比 R_bwd 或通信占比'
        : '上条 Scale-Up / 下条 Scale-Out RDMA; 蓝色=计算 (Fwd+Bwd), 红色=暴露通信');
    svg.push('<text x="' + fx(lX + lW / 2) + '" y="398" text-anchor="middle" font-family="var(--font-sans)" font-size="8.3" fill="var(--chart-muted)">' +
      svgSub(lTrainFoot) + '</text>');

    // =========================================================================
    // RIGHT PANEL (x: 492..910): 4K -> 2M Training Net Speedup Curves (Log-Y)
    // =========================================================================
    var rBoxX = 492;
    var rBoxW = 418;
    var rPlotX = rBoxX + 50;
    var rPlotY = 68;
    var rPlotW = rBoxW - 64;
    var rPlotH = 276;

    svg.push('<rect x="' + rBoxX + '" y="10" width="' + rBoxW + '" height="400" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="' + (rBoxX + 14) + '" y="29" font-family="var(--font-sans)" font-size="11.2" font-weight="700" fill="var(--chart-text)">' +
      escXml('4K-2M 训练净加速比扩展 (P=' + pRef + ', Fwd+Bwd)') + '</text>');

    var tSeries = [
      { key: 'train_tp_su_x', label: 'TP+SP (SU)', color: 'var(--chart-c4)', dash: '' },
      { key: 'train_zigzag_su_x', label: 'ZigZag (SU)', color: 'var(--chart-c1)', dash: '' },
      { key: 'train_usp_su_x', label: 'USP (SU)', color: 'var(--chart-c3)', dash: '' },
      { key: 'train_sparse_su_x', label: 'MagiSparse (SU)', color: 'var(--chart-c5)', dash: '' },
      { key: 'train_zigzag_rdma_x', label: 'ZigZag (RDMA)', color: 'var(--chart-c6)', dash: '5,3' }
    ];

    // 2-row compact legend
    var legRow1X = rBoxX + 14;
    for (var l1 = 0; l1 < 3; l1++) {
      var s1 = tSeries[l1];
      svg.push('<line x1="' + fx(legRow1X) + '" y1="42.5" x2="' + fx(legRow1X + 13) + '" y2="42.5" stroke="' + s1.color + '" stroke-width="2.2" />');
      svg.push('<text x="' + fx(legRow1X + 16) + '" y="45.8" font-family="var(--font-sans)" font-size="8.4" fill="var(--chart-muted)">' + escXml(s1.label) + '</text>');
      legRow1X += 20 + estimateTextWidth(s1.label, 8.4) + 12;
    }
    var legRow2X = rBoxX + 14;
    for (var l2 = 3; l2 < tSeries.length; l2++) {
      var s2 = tSeries[l2];
      svg.push('<line x1="' + fx(legRow2X) + '" y1="55.5" x2="' + fx(legRow2X + 13) + '" y2="55.5" stroke="' + s2.color + '" stroke-width="' + (s2.dash ? '1.9' : '2.2') + '" ' +
        (s2.dash ? 'stroke-dasharray="' + s2.dash + '" ' : '') + '/>');
      svg.push('<text x="' + fx(legRow2X + 16) + '" y="58.8" font-family="var(--font-sans)" font-size="8.4" fill="var(--chart-muted)">' + escXml(s2.label) + '</text>');
      legRow2X += 20 + estimateTextWidth(s2.label, 8.4) + 12;
    }
    svg.push('<line x1="' + fx(legRow2X) + '" y1="55.5" x2="' + fx(legRow2X + 13) + '" y2="55.5" stroke="var(--color-fail)" stroke-width="1.4" stroke-dasharray="4,2" />');
    svg.push('<text x="' + fx(legRow2X + 16) + '" y="58.8" font-family="var(--font-mono)" font-size="8.2" fill="var(--color-fail)">1.0x 基线</text>');

    svg.push('<rect x="' + rPlotX + '" y="' + rPlotY + '" width="' + rPlotW + '" height="' + rPlotH +
      '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

    var pts = Array.isArray(sweep.points) ? sweep.points : [];
    var nPts = pts.length;

    if (nPts > 0) {
      var minVal = 0.5;
      var maxVal = Math.max(2.0, pRef * 1.15);
      for (var pi = 0; pi < nPts; pi++) {
        for (var si = 0; si < tSeries.length; si++) {
          var v = pts[pi][tSeries[si].key];
          if (typeof v === 'number' && isFinite(v) && v > 0) {
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
          }
        }
      }
      var yLogLo = Math.max(0.1, minVal * 0.72);
      var yLogHi = Math.min(256, maxVal * 1.25);
      if (!isFinite(yLogHi) || yLogHi <= yLogLo * 1.1) yLogHi = yLogLo * 10;
      var logLo = safeLog10(yLogLo);
      var logHi = safeLog10(yLogHi);

      var nMin = safePos(pts[0].N, 4096);
      var nMax = safePos(pts[nPts - 1].N, 2097152);
      var logNMin = safeLog10(nMin);
      var logNMax = safeLog10(Math.max(nMax, nMin * 2));

      function rxOfN(nVal) {
        var cn = clamp(safePos(nVal, nMin), nMin, nMax);
        return rPlotX + ((safeLog10(cn) - logNMin) / (logNMax - logNMin)) * rPlotW;
      }
      function ryOfV(val) {
        var cv = clamp(safePos(val, yLogLo), yLogLo, yLogHi);
        return rPlotY + rPlotH - ((safeLog10(cv) - logLo) / (logHi - logLo)) * rPlotH;
      }

      // Shade < 1.0x slowdown zone
      var yOne = ryOfV(1.0);
      if (yOne < rPlotY + rPlotH) {
        svg.push('<rect x="' + rPlotX + '" y="' + fx(yOne) + '" width="' + rPlotW + '" height="' + fx(rPlotY + rPlotH - yOne) +
          '" fill="var(--color-fail)" fill-opacity="0.06" />');
      }

      // Y gridlines
      var rYTicks = getLogTicks(yLogLo, yLogHi);
      for (var ryi = 0; ryi < rYTicks.length; ryi++) {
        var ryv = rYTicks[ryi];
        var ryp = ryOfV(ryv);
        svg.push('<line x1="' + rPlotX + '" y1="' + fx(ryp) + '" x2="' + (rPlotX + rPlotW) + '" y2="' + fx(ryp) +
          '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
        svg.push('<text x="' + (rPlotX - 6) + '" y="' + fx(ryp + 3.2) +
          '" text-anchor="end" font-family="var(--font-mono)" font-size="8.6" fill="var(--chart-muted)">' +
          escXml(fmtTick(ryv) + 'x') + '</text>');
      }

      // X gridlines & labels
      for (var rxi = 0; rxi < nPts; rxi++) {
        var rxp = rxOfN(pts[rxi].N);
        svg.push('<line x1="' + fx(rxp) + '" y1="' + rPlotY + '" x2="' + fx(rxp) + '" y2="' + (rPlotY + rPlotH) +
          '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
        svg.push('<text x="' + fx(rxp) + '" y="' + (rPlotY + rPlotH + 15) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.4" fill="var(--chart-muted)">' +
          escXml(pts[rxi].label) + '</text>');
      }

      // Ideal linear P_ref ceiling
      if (pRef >= yLogLo && pRef <= yLogHi) {
        var yIdeal = ryOfV(pRef);
        svg.push('<line x1="' + rPlotX + '" y1="' + fx(yIdeal) + '" x2="' + (rPlotX + rPlotW) + '" y2="' + fx(yIdeal) +
          '" stroke="var(--color-pass)" stroke-width="1.1" stroke-dasharray="3,3" stroke-opacity="0.55" />');
        svg.push('<text x="' + (rPlotX + rPlotW - 4) + '" y="' + fx(Math.max(rPlotY + 10, yIdeal - 4)) +
          '" text-anchor="end" font-family="var(--font-mono)" font-size="7.8" font-weight="600" fill="var(--color-pass)">' +
          escXml('理想线性 ' + fmtTick(pRef) + 'x') + '</text>');
      }

      // 1.0x reference line
      svg.push('<line x1="' + rPlotX + '" y1="' + fx(yOne) + '" x2="' + (rPlotX + rPlotW) + '" y2="' + fx(yOne) +
        '" stroke="var(--color-fail)" stroke-width="1.5" stroke-dasharray="5,3" />');
      svg.push('<text x="' + (rPlotX + 5) + '" y="' + fx(yOne - 4) +
        '" font-family="var(--font-mono)" font-size="8.2" font-weight="700" fill="var(--color-fail)">1.0x 无加速基线</text>');

      // Active N vertical cursor
      var curN = safePos(cfg.N, 1048576);
      if (curN >= nMin && curN <= nMax) {
        var cnx = rxOfN(curN);
        svg.push('<line x1="' + fx(cnx) + '" y1="' + rPlotY + '" x2="' + fx(cnx) + '" y2="' + (rPlotY + rPlotH) +
          '" stroke="var(--color-pass)" stroke-width="1.6" stroke-opacity="0.72" />');
      }

      // Draw 5 curves
      for (var sci = 0; sci < tSeries.length; sci++) {
        var sc = tSeries[sci];
        var dStr = '';
        var started = false;
        for (var pk = 0; pk < nPts; pk++) {
          var pv = pts[pk][sc.key];
          if (typeof pv !== 'number' || !isFinite(pv) || pv <= 0) continue;
          dStr += (!started ? 'M ' : ' L ') + fx(rxOfN(pts[pk].N)) + ' ' + fx(ryOfV(pv));
          started = true;
        }
        if (dStr) {
          svg.push('<path d="' + dStr + '" fill="none" stroke="' + sc.color + '" stroke-width="' +
            (sc.dash ? '2.0' : '2.3') + '" ' + (sc.dash ? 'stroke-dasharray="' + sc.dash + '" ' : '') + '/>');
        }
      }

      // Dots & interactive hover bands
      var bandWR = nPts > 1 ? (rPlotW / (nPts - 1)) : 36;
      for (var hi = 0; hi < nPts; hi++) {
        var hp = pts[hi];
        var hx = rxOfN(hp.N);
        for (var di = 0; di < tSeries.length; di++) {
          var dv = hp[tSeries[di].key];
          if (typeof dv === 'number' && isFinite(dv) && dv > 0) {
            svg.push('<circle cx="' + fx(hx) + '" cy="' + fx(ryOfV(dv)) + '" r="3.0" fill="' + tSeries[di].color +
              '" stroke="var(--chart-bg)" stroke-width="1.0" />');
          }
        }
        var rHideSuVal = (typeof hp.train_r_hide_bwd_su === 'number' && isFinite(hp.train_r_hide_bwd_su))
          ? (fmtCompact(hp.train_r_hide_bwd_su) + 'x') : '--';
        var pTtRows = [
          ['TP+SP (Scale-Up)', fmtNum(hp.train_tp_su_x, 2) + 'x'],
          ['ZigZag (Scale-Up)', fmtNum(hp.train_zigzag_su_x, 2) + 'x'],
          ['USP (Scale-Up)', fmtNum(hp.train_usp_su_x, 2) + 'x'],
          ['MagiSparse (Scale-Up)', fmtNum(hp.train_sparse_su_x, 2) + 'x'],
          ['ZigZag (RDMA)', fmtNum(hp.train_zigzag_rdma_x, 2) + 'x'],
          ['ZigZag SU 反向掩盖 R_bwd', rHideSuVal]
        ];
        svg.push('<rect x="' + fx(Math.max(rPlotX, hx - bandWR / 2)) + '" y="' + rPlotY +
          '" width="' + fx(Math.min(bandWR, rPlotW)) + '" height="' + rPlotH + '" fill="transparent"' +
          ttAttrs('训练上下文 N = ' + hp.label + ' (P=' + pRef + ')', pTtRows) + ' />');
      }
    } else {
      svg.push('<text x="' + fx(rPlotX + rPlotW / 2) + '" y="' + fx(rPlotY + rPlotH / 2) +
        '" text-anchor="middle" font-family="var(--font-sans)" font-size="11" fill="var(--chart-muted)">等待训练并行扩展仿真数据...</text>');
    }

    var recSuName = (tp.recommended_strategy && tp.recommended_strategy.scale_up && tp.recommended_strategy.scale_up.label)
      ? String(tp.recommended_strategy.scale_up.label) : 'ZigZag';
    var recRdmaName = (tp.recommended_strategy && tp.recommended_strategy.scale_out && tp.recommended_strategy.scale_out.label)
      ? String(tp.recommended_strategy.scale_out.label) : 'MagiSparse';
    var domainTag = tp.crosses_scale_up_domain ? (' | 跨节点 Domain=' + safePos(tp.scale_up_domain_size, 8)) : '';
    var trainBotNote = '推荐: SU ' + recSuName + ' / RDMA ' + recRdmaName + domainTag;
    var trainBotEst = estimateTextWidth(trainBotNote, 8.5);
    var trainBotFs = trainBotEst > rBoxW - 22 ? String(Math.max(6.8, Number((8.5 * (rBoxW - 24) / Math.max(1, trainBotEst)).toFixed(1)))) : '8.5';

    svg.push('<text x="' + fx(rPlotX + rPlotW / 2) + '" y="376" text-anchor="middle" font-family="var(--font-sans)" font-size="9.4" font-weight="600" fill="var(--chart-muted)">上下文长度 N (Log Scale)</text>');
    svg.push('<text x="' + fx(rPlotX + rPlotW / 2) + '" y="398" text-anchor="middle" font-family="var(--font-mono)" font-size="' + trainBotFs + '" font-weight="600" fill="var(--chart-text)">' +
      escXml(trainBotNote) + '</text>');
    svg.push('<text x="' + (rBoxX + 16) + '" y="' + fx(rPlotY + rPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 ' +
      (rBoxX + 16) + ' ' + fx(rPlotY + rPlotH / 2) + ')" font-family="var(--font-sans)" font-size="9.4" font-weight="600" fill="var(--chart-muted)">训练净加速比 (x, Log)</text>');

    svg.push('</svg>');
    container.innerHTML = svg.join('');
    bindTooltips(container, tooltipEl);
  }

  // ===========================================================================
  // 7c. renderParallelScalingPdDisagg(container, result, parallelSweep, tooltipEl)
  //     Mode: 'pd_disagg' - PD Disaggregation KV-Transfer & TTFT Overlap Chart
  // ===========================================================================
  function renderParallelScalingPdDisagg(container, result, parallelSweep, tooltipEl) {
    if (!container || !result) return;

    var cfg = result.cfg || {};
    var hw = result.hw || {};
    var pd = result.pd_disagg || {};
    var sweep = parallelSweep;
    if (!sweep || !Array.isArray(sweep.points) || sweep.points.length === 0) {
      if (ns.Engine && typeof ns.Engine.sweepParallelContext === 'function') {
        sweep = ns.Engine.sweepParallelContext(cfg, hw);
      } else {
        sweep = { points: [] };
      }
    }

    var ssdActive = Boolean(cfg.ssd_offload);
    var ttftMs = safePos(pd.ttft_prefill_ms, 1);
    var tSuMs = safePos(pd.t_xfer_scaleup_ms, 0.01);
    var t800Ms = safePos(pd.t_xfer_rdma_800g_ms, 0.01);
    var t400Ms = safePos(pd.t_xfer_rdma_400g_ms, 0.01);
    var tActRdmaMs = safePos(pd.t_xfer_rdma_ms, 0.01);
    var tPcieMs = safePos(pd.t_xfer_pcie_ms, 0.01);
    var pipeRdmaMs = Math.max(0, safeNum(pd.t_exposed_pipeline_rdma_ms, 0));
    var pipeSuMs = Math.max(0, safeNum(pd.t_exposed_pipeline_scaleup_ms, 0));
    var tailMs = Math.max(0, safeNum(pd.mflashkv_tail_warmup_t_rdma_ms, 0));
    var tailMib = Math.max(0, safeNum(pd.mflashkv_tail_warmup_mib, 0));
    var kvGib = Math.max(0, safeNum(pd.kv_transfer_gib_per_req, 0));
    var kvBytesPerTok = safePos(pd.kv_bytes_per_tok_model, 1);
    var rdmaProto = String(pd.scale_out_proto || 'RDMA');
    var rdmaBwEff = safePos(pd.scale_out_bw_eff_gbs, 40);
    var suBwEff = safePos(pd.scale_up_bw_eff_gbs, 200);
    var pToDRatio = String(pd.recommended_p_to_d_ratio || '--');

    var W = 920;
    var H = 420;
    var svg = [];
    svg.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H +
      '" role="img" aria-label="PD 分离 KV 传输耗时与 TTFT 流水线重叠图">');
    svg.push('<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="var(--chart-bg)" />');

    // =========================================================================
    // LEFT PANEL (x: 10..480): Per-Request KV Transfer Fabrics vs Prefill TTFT
    // =========================================================================
    var lX = 10;
    var lW = 470;
    var lPlotX = 62;
    var lPlotY = 64;
    var lPlotW = 404;
    var lPlotH = 278;

    svg.push('<rect x="' + lX + '" y="10" width="' + lW + '" height="400" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="22" y="29" font-family="var(--font-sans)" font-size="11.2" font-weight="700" fill="var(--chart-text)">' +
      escXml('PD 单请求 KV 传输 vs Prefill TTFT (' + fmtCompact(kvGib) + ' GiB/req)') + '</text>');

    // Legend row
    var legX = 22;
    svg.push('<rect x="' + legX + '" y="40" width="9" height="8" rx="1.5" fill="var(--chart-c1)" />');
    svg.push('<text x="' + (legX + 12) + '" y="47.5" font-family="var(--font-sans)" font-size="8.4" fill="var(--chart-muted)">Blocking 传输</text>');
    legX += 84;
    svg.push('<rect x="' + legX + '" y="40" width="9" height="8" rx="1.5" fill="var(--chart-c6)" />');
    svg.push('<text x="' + (legX + 12) + '" y="47.5" font-family="var(--font-sans)" font-size="8.4" fill="var(--chart-muted)">流水线暴露</text>');
    legX += 72;
    if (ssdActive && tailMs > 0) {
      svg.push('<rect x="' + legX + '" y="40" width="9" height="8" rx="1.5" fill="var(--chart-c3)" />');
      svg.push('<text x="' + (legX + 12) + '" y="47.5" font-family="var(--font-sans)" font-size="8.4" fill="var(--chart-muted)">MFlashKV 尾窗</text>');
      legX += 90;
    }
    svg.push('<line x1="' + legX + '" y1="44" x2="' + (legX + 14) + '" y2="44" stroke="var(--chart-c5)" stroke-width="1.6" stroke-dasharray="4,2" />');
    svg.push('<text x="' + (legX + 18) + '" y="47.5" font-family="var(--font-sans)" font-size="8.4" fill="var(--chart-c5)">Prefill TTFT</text>');

    svg.push('<rect x="' + lPlotX + '" y="' + lPlotY + '" width="' + lPlotW + '" height="' + lPlotH +
      '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

    var pdBars = [
      {
        id: 'scale_up', label: 'Scale-Up', sub: fmtCompact(suBwEff) + ' GB/s',
        val: tSuMs, pipeVal: pipeSuMs, showPipe: true,
        color: 'var(--chart-c1)', isActive: false, isRef: false,
        ttExtra: [['层间流水线暴露', pipeSuMs > 0.01 ? fmtMsShort(pipeSuMs) : '0 ms (完全掩盖于 TTFT)']]
      },
      {
        id: 'rdma_800g', label: 'RDMA 800G', sub: '80 GB/s eff',
        val: t800Ms, pipeVal: null, showPipe: false,
        color: 'var(--chart-c2)', isActive: false, isRef: false,
        ttExtra: [['等效链路', 'IB XDR / RoCEv2 800G (80% eff)']]
      },
      {
        id: 'rdma_400g', label: 'RDMA 400G', sub: '40 GB/s eff',
        val: t400Ms, pipeVal: null, showPipe: false,
        color: 'var(--chart-c4)', isActive: false, isRef: false,
        ttExtra: [['等效链路', 'IB NDR / RoCEv2 400G (80% eff)']]
      },
      {
        id: 'active_rdma', label: 'Active RDMA', sub: rdmaProto.length > 11 ? rdmaProto.slice(0, 11) : rdmaProto,
        val: tActRdmaMs, pipeVal: pipeRdmaMs, showPipe: true,
        color: tActRdmaMs > ttftMs ? 'var(--chart-c6)' : 'var(--chart-c1)', isActive: true, isRef: false,
        ttExtra: [
          ['当前 Scale-Out 协议', rdmaProto + ' (' + fmtCompact(rdmaBwEff) + ' GB/s eff)'],
          ['层间流水线暴露', pipeRdmaMs > 0.01 ? (fmtMsShort(pipeRdmaMs) + ' (超出 TTFT 阻断)') : '0 ms (完全被 Prefill 掩盖)']
        ]
      },
      {
        id: 'pcie', label: 'PCIe', sub: '主机桥接',
        val: tPcieMs, pipeVal: null, showPipe: false,
        color: 'var(--chart-axis)', isActive: false, isRef: false,
        ttExtra: [['链路说明', '无直连 RDMA 时经 PCIe/Host 回落']]
      }
    ];
    if (ssdActive && tailMs > 0) {
      pdBars.push({
        id: 'mflashkv_tail', label: 'MFlashKV', sub: 'Tail ' + fmtCompact(tailMib) + 'MiB',
        val: tailMs, pipeVal: null, showPipe: false,
        color: 'var(--chart-c3)', isActive: false, isRef: false,
        ttExtra: [
          ['SSD 卸载尾窗热启动', fmtCompact(tailMib) + ' MiB -> ' + fmtMsShort(tailMs)],
          ['较全量 Active RDMA 加速', fmtCompact(tActRdmaMs / safePos(tailMs, 1e-6)) + 'x']
        ]
      });
    }
    pdBars.push({
      id: 'prefill_ttft', label: 'Prefill TTFT', sub: 'P:D ' + pToDRatio,
      val: ttftMs, pipeVal: null, showPipe: false,
      color: 'var(--chart-c5)', isActive: false, isRef: true,
      ttExtra: [
        ['单请求 Prefill TTFT', fmtMsShort(ttftMs)],
        ['建议 P:D 节点配比', pToDRatio]
      ]
    });

    // Compute Log-Y bounds across all positive values
    var pdMinVal = Infinity;
    var pdMaxVal = 1;
    for (var bi = 0; bi < pdBars.length; bi++) {
      var bv = pdBars[bi].val;
      if (typeof bv === 'number' && isFinite(bv) && bv > 0) {
        if (bv < pdMinVal) pdMinVal = bv;
        if (bv > pdMaxVal) pdMaxVal = bv;
      }
      var pvBar = pdBars[bi].pipeVal;
      if (typeof pvBar === 'number' && isFinite(pvBar) && pvBar > 0.01) {
        if (pvBar < pdMinVal) pdMinVal = pvBar;
        if (pvBar > pdMaxVal) pdMaxVal = pvBar;
      }
    }
    if (!isFinite(pdMinVal) || pdMinVal <= 0) pdMinVal = 0.1;
    var lLogLo = Math.max(0.05, pdMinVal * 0.32);
    var lLogHi = Math.max(lLogLo * 10, pdMaxVal * 2.6);
    var lLogMin = safeLog10(lLogLo);
    var lLogMax = safeLog10(lLogHi);

    function lyOf(val) {
      var cv = clamp(safePos(val, lLogLo), lLogLo, lLogHi);
      return lPlotY + lPlotH - ((safeLog10(cv) - lLogMin) / (lLogMax - lLogMin)) * lPlotH;
    }

    // Horizontal Log-Y gridlines
    var lYTicks = getLogTicks(lLogLo, lLogHi);
    for (var lyi = 0; lyi < lYTicks.length; lyi++) {
      var lyv = lYTicks[lyi];
      var lyp = lyOf(lyv);
      svg.push('<line x1="' + lPlotX + '" y1="' + fx(lyp) + '" x2="' + (lPlotX + lPlotW) + '" y2="' + fx(lyp) +
        '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
      svg.push('<text x="' + (lPlotX - 6) + '" y="' + fx(lyp + 3.2) +
        '" text-anchor="end" font-family="var(--font-mono)" font-size="8.4" fill="var(--chart-muted)">' +
        escXml(fmtMsTick(lyv)) + '</text>');
    }

    // Draw vertical fabric bars
    var pdSlotW = lPlotW / pdBars.length;
    var pdBarW = Math.min(36, pdSlotW - 16);
    var yBottom = lPlotY + lPlotH;

    for (var bIdx = 0; bIdx < pdBars.length; bIdx++) {
      var bar = pdBars[bIdx];
      var slotX = lPlotX + bIdx * pdSlotW;
      var cx = slotX + pdSlotW / 2.0;
      var hasPipeBar = Boolean(bar.showPipe && typeof bar.pipeVal === 'number' && isFinite(bar.pipeVal) && bar.pipeVal > 0.01);
      var pctOfTtft = (bar.val / ttftMs) * 100.0;

      var barTtRows = [
        ['阻塞传输 / 耗时', fmtMsShort(bar.val)],
        ['占 Prefill TTFT', bar.isRef ? '100.0% (基准)' : (fmtNum(pctOfTtft, 1) + '%')],
        ['单请求 KV 总量', fmtCompact(kvGib) + ' GiB (' + fmtCompact(kvBytesPerTok / 1024) + ' KiB/tok)']
      ];
      for (var exi = 0; exi < bar.ttExtra.length; exi++) {
        barTtRows.push(bar.ttExtra[exi]);
      }

      svg.push('<g' + ttAttrs(bar.label + ' (' + bar.sub + ')', barTtRows) + '>');
      if (bar.isActive) {
        var actCol = bar.val > ttftMs ? 'var(--color-fail)' : 'var(--chart-c1)';
        svg.push('<rect x="' + fx(slotX + 3) + '" y="' + (lPlotY + 2) + '" width="' + fx(pdSlotW - 6) + '" height="' + (lPlotH - 2) +
          '" rx="4" fill="' + actCol + '" fill-opacity="0.06" stroke="' + actCol + '" stroke-opacity="0.42" stroke-width="1.1" />');
      }

      if (hasPipeBar) {
        var subW = Math.max(10, (pdBarW - 2) / 2.0);
        var xMain = cx - subW - 1;
        var xPipe = cx + 1;
        var yMain = lyOf(bar.val);
        var yPipe = lyOf(bar.pipeVal);
        var hMain = Math.max(3, yBottom - yMain);
        var hPipe = Math.max(3, yBottom - yPipe);
        svg.push('<rect x="' + fx(xMain) + '" y="' + fx(yBottom - hMain) + '" width="' + fx(subW) + '" height="' + fx(hMain) +
          '" rx="2" fill="' + bar.color + '" fill-opacity="0.88" />');
        svg.push('<rect x="' + fx(xPipe) + '" y="' + fx(yBottom - hPipe) + '" width="' + fx(subW) + '" height="' + fx(hPipe) +
          '" rx="2" fill="var(--chart-c6)" fill-opacity="0.92" stroke="var(--chart-bg)" stroke-width="0.6" />');
        var topYBoth = Math.min(yBottom - hMain, yBottom - hPipe);
        svg.push('<text x="' + fx(cx) + '" y="' + fx(Math.max(lPlotY + 10, topYBoth - 14)) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="7.6" font-weight="700" fill="' + bar.color + '">' +
          escXml(fmtMsShort(bar.val)) + '</text>');
        svg.push('<text x="' + fx(cx) + '" y="' + fx(Math.max(lPlotY + 19, topYBoth - 4)) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="7.2" font-weight="700" fill="var(--chart-c6)">' +
          escXml('露' + fmtMsShort(bar.pipeVal)) + '</text>');
      } else {
        var bx = cx - pdBarW / 2.0;
        var yBar = lyOf(bar.val);
        var hBar = Math.max(3, yBottom - yBar);
        svg.push('<rect x="' + fx(bx) + '" y="' + fx(yBottom - hBar) + '" width="' + fx(pdBarW) + '" height="' + fx(hBar) +
          '" rx="2" fill="' + bar.color + '" fill-opacity="' + (bar.isRef ? '0.82' : '0.88') + '" />');
        var topValY = Math.max(lPlotY + 11, yBottom - hBar - 5);
        svg.push('<text x="' + fx(cx) + '" y="' + fx(topValY) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="7.8" font-weight="700" fill="' +
          (bar.isRef ? 'var(--chart-c5)' : 'var(--chart-text)') + '">' + escXml(fmtMsShort(bar.val)) + '</text>');
        // If Active RDMA is 100% hidden by layer pipelining, show green Pipe 0ms pill without overlapping value text
        if (bar.showPipe && bar.isActive) {
          var pillW = Math.min(pdSlotW - 8, 46);
          var pillY = (topValY >= lPlotY + 25) ? (topValY - 22) : Math.min(yBottom - 16, yBottom - hBar + 6);
          svg.push('<rect x="' + fx(cx - pillW / 2) + '" y="' + fx(pillY) + '" width="' + fx(pillW) + '" height="12" rx="6" fill="var(--chart-bg)" fill-opacity="0.92" stroke="var(--color-pass)" stroke-opacity="0.7" stroke-width="0.9" />');
          svg.push('<text x="' + fx(cx) + '" y="' + fx(pillY + 8.6) + '" text-anchor="middle" font-family="var(--font-mono)" font-size="6.9" font-weight="700" fill="var(--color-pass)">Pipe 0ms</text>');
        }
      }
      svg.push('</g>');

      // X-axis 2-line bar labels
      var lblFs = pdBars.length >= 7 ? '7.5' : '8.1';
      svg.push('<text x="' + fx(cx) + '" y="' + (lPlotY + lPlotH + 14) +
        '" text-anchor="middle" font-family="var(--font-mono)" font-size="' + lblFs + '" font-weight="' + (bar.isActive || bar.isRef ? '700' : '600') +
        '" fill="' + (bar.isActive ? 'var(--chart-c1)' : (bar.isRef ? 'var(--chart-c5)' : 'var(--chart-text)')) + '">' +
        escXml(bar.label) + '</text>');
      svg.push('<text x="' + fx(cx) + '" y="' + (lPlotY + lPlotH + 26) +
        '" text-anchor="middle" font-family="var(--font-sans)" font-size="7.4" fill="var(--chart-muted)">' +
        escXml(bar.sub) + '</text>');
    }

    // Horizontal Prefill TTFT dashed threshold line
    var yTtft = lyOf(ttftMs);
    svg.push('<line x1="' + lPlotX + '" y1="' + fx(yTtft) + '" x2="' + (lPlotX + lPlotW) + '" y2="' + fx(yTtft) +
      '" stroke="var(--chart-c5)" stroke-width="1.5" stroke-dasharray="5,3" />');
    var ttftBadgeTxt = 'TTFT ' + fmtMsShort(ttftMs);
    var ttftBadgeW = Math.max(58, estimateTextWidth(ttftBadgeTxt, 7.8) + 10);
    svg.push('<rect x="' + fx(lPlotX + 4) + '" y="' + fx(clamp(yTtft - 15, lPlotY + 2, lPlotY + lPlotH - 16)) +
      '" width="' + fx(ttftBadgeW) + '" height="13.5" rx="3" fill="var(--chart-bg)" fill-opacity="0.92" stroke="var(--chart-c5)" stroke-opacity="0.6" stroke-width="0.8" />');
    svg.push('<text x="' + fx(lPlotX + 4 + ttftBadgeW / 2) + '" y="' + fx(clamp(yTtft - 5.5, lPlotY + 11.5, lPlotY + lPlotH - 6.5)) +
      '" text-anchor="middle" font-family="var(--font-mono)" font-size="7.8" font-weight="700" fill="var(--chart-c5)">' +
      escXml(ttftBadgeTxt) + '</text>');

    svg.push('<text x="18" y="' + fx(lPlotY + lPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 18 ' +
      fx(lPlotY + lPlotH / 2) + ')" font-family="var(--font-sans)" font-size="9.4" font-weight="600" fill="var(--chart-muted)">传输 / TTFT 耗时 (Log Scale)</text>');

    var lPdFoot = 'Active RDMA: Blocking ' + fmtMsShort(tActRdmaMs) + ' | 流水线暴露 ' +
      (pipeRdmaMs > 0.01 ? fmtMsShort(pipeRdmaMs) : '0ms (全掩盖)') +
      (ssdActive && tailMs > 0 ? (' | MFlashKV ' + fmtMsShort(tailMs)) : (' | P:D ' + pToDRatio));
    var lPdFootEst = estimateTextWidth(lPdFoot, 8.3);
    var lPdFootFs = lPdFootEst > lW - 24 ? String(Math.max(6.8, Number((8.3 * (lW - 26) / Math.max(1, lPdFootEst)).toFixed(1)))) : '8.3';
    svg.push('<text x="' + fx(lX + lW / 2) + '" y="398" text-anchor="middle" font-family="var(--font-mono)" font-size="' + lPdFootFs + '" font-weight="600" fill="var(--chart-text)">' +
      escXml(lPdFoot) + '</text>');

    // =========================================================================
    // RIGHT PANEL (x: 492..910): 4K -> 2M KV-Transfer Growth & Arch Compression
    // =========================================================================
    var rBoxX = 492;
    var rBoxW = 418;
    var rPlotX = rBoxX + 50;
    var rPlotY = 68;
    var rPlotW = rBoxW - 96;
    var rPlotH = 274;

    svg.push('<rect x="' + rBoxX + '" y="10" width="' + rBoxW + '" height="400" rx="8" fill="var(--chart-surface)" stroke="var(--chart-grid)" stroke-width="1" />');
    svg.push('<text x="' + (rBoxX + 14) + '" y="29" font-family="var(--font-sans)" font-size="11.2" font-weight="700" fill="var(--chart-text)">' +
      escXml('4K-2M KV 传输增长与架构压缩优势 (' + rdmaProto + ')') + '</text>');

    // Reference KV bytes/tok calibrated to Engine presets (MHA-64, GQA-8, MLA-V3, CSA2)
    var isCompressedArch = kvBytesPerTok < 100000;
    var refArchLines = isCompressedArch
      ? [
          { label: 'MHA-64 RDMA', bpt: 1966080, color: 'var(--chart-axis)' },
          { label: 'GQA-8 RDMA', bpt: 139264, color: 'var(--chart-c3)' }
        ]
      : [
          { label: 'MLA-V3 RDMA', bpt: 35136, color: 'var(--chart-c2)' },
          { label: 'CSA2 RDMA', bpt: 892.578125, color: 'var(--chart-c5)' }
        ];

    // 2-row compact legend
    var rLeg1X = rBoxX + 14;
    svg.push('<line x1="' + fx(rLeg1X) + '" y1="42.5" x2="' + fx(rLeg1X + 13) + '" y2="42.5" stroke="var(--chart-c6)" stroke-width="2.3" />');
    svg.push('<text x="' + fx(rLeg1X + 16) + '" y="45.8" font-family="var(--font-sans)" font-size="8.3" fill="var(--chart-muted)">Active RDMA</text>');
    rLeg1X += 92;
    svg.push('<line x1="' + fx(rLeg1X) + '" y1="42.5" x2="' + fx(rLeg1X + 13) + '" y2="42.5" stroke="var(--chart-c1)" stroke-width="2.3" />');
    svg.push('<text x="' + fx(rLeg1X + 16) + '" y="45.8" font-family="var(--font-sans)" font-size="8.3" fill="var(--chart-muted)">Scale-Up</text>');
    rLeg1X += 72;
    svg.push('<line x1="' + fx(rLeg1X) + '" y1="42.5" x2="' + fx(rLeg1X + 13) + '" y2="42.5" stroke="var(--chart-c4)" stroke-width="1.8" stroke-dasharray="4,2" />');
    svg.push('<text x="' + fx(rLeg1X + 16) + '" y="45.8" font-family="var(--font-mono)" font-size="8.2" fill="var(--chart-c4)">Xfer/TTFT % (右轴)</text>');

    var rLeg2X = rBoxX + 14;
    for (var rf = 0; rf < refArchLines.length; rf++) {
      var ra = refArchLines[rf];
      svg.push('<line x1="' + fx(rLeg2X) + '" y1="55.5" x2="' + fx(rLeg2X + 13) + '" y2="55.5" stroke="' + ra.color + '" stroke-width="1.4" stroke-dasharray="2,3" />');
      svg.push('<text x="' + fx(rLeg2X + 16) + '" y="58.8" font-family="var(--font-mono)" font-size="8.0" fill="var(--chart-muted)">' + escXml(ra.label + ' 参考') + '</text>');
      rLeg2X += 18 + estimateTextWidth(ra.label + ' 参考', 8.0) + 14;
    }

    svg.push('<rect x="' + rPlotX + '" y="' + rPlotY + '" width="' + rPlotW + '" height="' + rPlotH +
      '" rx="4" fill="var(--chart-bg)" stroke="var(--chart-grid)" stroke-width="1" />');

    var pts = Array.isArray(sweep.points) ? sweep.points : [];
    var nPts = pts.length;

    if (nPts > 0) {
      var minMs = Infinity;
      var maxMs = 1;
      var minPct = Infinity;
      var maxPct = 10;
      for (var pi = 0; pi < nPts; pi++) {
        var vRdma = pts[pi].pd_xfer_rdma_ms;
        var vSu = pts[pi].pd_xfer_su_ms;
        var vPct = pts[pi].pd_xfer_pct_ttft;
        if (typeof vRdma === 'number' && isFinite(vRdma) && vRdma > 0) {
          if (vRdma < minMs) minMs = vRdma;
          if (vRdma > maxMs) maxMs = vRdma;
        }
        if (typeof vSu === 'number' && isFinite(vSu) && vSu > 0) {
          if (vSu < minMs) minMs = vSu;
          if (vSu > maxMs) maxMs = vSu;
        }
        if (typeof vPct === 'number' && isFinite(vPct) && vPct > 0) {
          if (vPct < minPct) minPct = vPct;
          if (vPct > maxPct) maxPct = vPct;
        }
        // Include reference curves in bounds so compression gap is visibly plotted
        for (var rfi = 0; rfi < refArchLines.length; rfi++) {
          var refMsVal = (refArchLines[rfi].bpt * safePos(pts[pi].N, 4096)) / (rdmaBwEff * 1e6);
          if (isFinite(refMsVal) && refMsVal > 0) {
            if (refMsVal < minMs) minMs = refMsVal;
            if (refMsVal > maxMs) maxMs = refMsVal;
          }
        }
      }
      if (!isFinite(minMs) || minMs <= 0) minMs = 0.05;
      var msLo = Math.max(0.02, minMs * 0.55);
      var msHi = Math.max(msLo * 10, maxMs * 1.8);
      var logMsLo = safeLog10(msLo);
      var logMsHi = safeLog10(msHi);

      var pctLo = Math.max(0.01, Math.min(0.1, isFinite(minPct) ? minPct * 0.5 : 0.1));
      var pctHi = Math.min(10000, Math.max(120, isFinite(maxPct) ? maxPct * 2.0 : 120));
      var logPctLo = safeLog10(pctLo);
      var logPctHi = safeLog10(pctHi);

      var nMin = safePos(pts[0].N, 4096);
      var nMax = safePos(pts[nPts - 1].N, 2097152);
      var logNMin = safeLog10(nMin);
      var logNMax = safeLog10(Math.max(nMax, nMin * 2));

      function rxOfN(nVal) {
        var cn = clamp(safePos(nVal, nMin), nMin, nMax);
        return rPlotX + ((safeLog10(cn) - logNMin) / (logNMax - logNMin)) * rPlotW;
      }
      function ryOfMs(val) {
        var cv = clamp(safePos(val, msLo), msLo, msHi);
        return rPlotY + rPlotH - ((safeLog10(cv) - logMsLo) / (logMsHi - logMsLo)) * rPlotH;
      }
      function ryOfPct(val) {
        var cv = clamp(safePos(val, pctLo), pctLo, pctHi);
        return rPlotY + rPlotH - ((safeLog10(cv) - logPctLo) / (logPctHi - logPctLo)) * rPlotH;
      }

      // Primary Left Y gridlines (ms)
      var msTicks = getLogTicks(msLo, msHi);
      for (var mti = 0; mti < msTicks.length; mti++) {
        var mtv = msTicks[mti];
        var mtp = ryOfMs(mtv);
        svg.push('<line x1="' + rPlotX + '" y1="' + fx(mtp) + '" x2="' + (rPlotX + rPlotW) + '" y2="' + fx(mtp) +
          '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
        svg.push('<text x="' + (rPlotX - 6) + '" y="' + fx(mtp + 3.2) +
          '" text-anchor="end" font-family="var(--font-mono)" font-size="8.2" fill="var(--chart-muted)">' +
          escXml(fmtMsTick(mtv)) + '</text>');
      }

      // Secondary Right Y ticks (%TTFT)
      var pctTickCands = [0.01, 0.1, 1, 10, 100, 1000];
      for (var pti = 0; pti < pctTickCands.length; pti++) {
        var ptv = pctTickCands[pti];
        if (ptv < pctLo * 0.99 || ptv > pctHi * 1.01) continue;
        var ptp = ryOfPct(ptv);
        svg.push('<line x1="' + (rPlotX + rPlotW) + '" y1="' + fx(ptp) + '" x2="' + (rPlotX + rPlotW + 4) + '" y2="' + fx(ptp) +
          '" stroke="var(--chart-c4)" stroke-width="1.0" />');
        svg.push('<text x="' + (rPlotX + rPlotW + 6) + '" y="' + fx(ptp + 3.0) +
          '" font-family="var(--font-mono)" font-size="7.8" fill="var(--chart-c4)">' +
          escXml(fmtPctTick(ptv)) + '</text>');
      }

      // X gridlines & labels
      for (var rxi = 0; rxi < nPts; rxi++) {
        var rxp = rxOfN(pts[rxi].N);
        svg.push('<line x1="' + fx(rxp) + '" y1="' + rPlotY + '" x2="' + fx(rxp) + '" y2="' + (rPlotY + rPlotH) +
          '" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2,3" />');
        svg.push('<text x="' + fx(rxp) + '" y="' + (rPlotY + rPlotH + 15) +
          '" text-anchor="middle" font-family="var(--font-mono)" font-size="8.2" fill="var(--chart-muted)">' +
          escXml(pts[rxi].label) + '</text>');
      }

      // Active N vertical cursor
      var curN = safePos(cfg.N, 1048576);
      if (curN >= nMin && curN <= nMax) {
        var cnx = rxOfN(curN);
        svg.push('<line x1="' + fx(cnx) + '" y1="' + rPlotY + '" x2="' + fx(cnx) + '" y2="' + (rPlotY + rPlotH) +
          '" stroke="var(--color-pass)" stroke-width="1.6" stroke-opacity="0.72" />');
      }

      // Reference comparison curves (MHA-64/GQA-8 or MLA-V3/CSA2)
      for (var rli = 0; rli < refArchLines.length; rli++) {
        var rLine = refArchLines[rli];
        var dRef = '';
        var lastRefY = rPlotY + 12;
        for (var pk = 0; pk < nPts; pk++) {
          var rMs = (rLine.bpt * safePos(pts[pk].N, 4096)) / (rdmaBwEff * 1e6);
          var rPx = rxOfN(pts[pk].N);
          var rPy = ryOfMs(rMs);
          dRef += (pk === 0 ? 'M ' : ' L ') + fx(rPx) + ' ' + fx(rPy);
          lastRefY = rPy;
        }
        svg.push('<path d="' + dRef + '" fill="none" stroke="' + rLine.color + '" stroke-width="1.4" stroke-dasharray="2,3" stroke-opacity="0.78" />');
        svg.push('<text x="' + (rPlotX + rPlotW - 4) + '" y="' + fx(clamp(lastRefY - 4, rPlotY + 10, rPlotY + rPlotH - 4)) +
          '" text-anchor="end" font-family="var(--font-mono)" font-size="7.4" font-weight="600" fill="' + rLine.color + '">' +
          escXml(rLine.label) + '</text>');
      }

      // Primary curves: Active RDMA (ms) & Scale-Up (ms)
      var pdCurves = [
        { key: 'pd_xfer_rdma_ms', color: 'var(--chart-c6)', width: '2.4', dash: '' },
        { key: 'pd_xfer_su_ms', color: 'var(--chart-c1)', width: '2.2', dash: '' }
      ];
      for (var pci = 0; pci < pdCurves.length; pci++) {
        var pc = pdCurves[pci];
        var dStr = '';
        var started = false;
        for (var pk2 = 0; pk2 < nPts; pk2++) {
          var pv2 = pts[pk2][pc.key];
          if (typeof pv2 !== 'number' || !isFinite(pv2) || pv2 <= 0) continue;
          dStr += (!started ? 'M ' : ' L ') + fx(rxOfN(pts[pk2].N)) + ' ' + fx(ryOfMs(pv2));
          started = true;
        }
        if (dStr) {
          svg.push('<path d="' + dStr + '" fill="none" stroke="' + pc.color + '" stroke-width="' + pc.width + '" />');
        }
      }

      // Secondary curve: pd_xfer_pct_ttft (%)
      var dPct = '';
      var pctStarted = false;
      for (var pk3 = 0; pk3 < nPts; pk3++) {
        var pv3 = pts[pk3].pd_xfer_pct_ttft;
        if (typeof pv3 !== 'number' || !isFinite(pv3) || pv3 <= 0) continue;
        dPct += (!pctStarted ? 'M ' : ' L ') + fx(rxOfN(pts[pk3].N)) + ' ' + fx(ryOfPct(pv3));
        pctStarted = true;
      }
      if (dPct) {
        svg.push('<path d="' + dPct + '" fill="none" stroke="var(--chart-c4)" stroke-width="1.8" stroke-dasharray="4,2" />');
      }

      // Dots & interactive hover bands
      var bandWR = nPts > 1 ? (rPlotW / (nPts - 1)) : 36;
      for (var hi = 0; hi < nPts; hi++) {
        var hp = pts[hi];
        var hx = rxOfN(hp.N);
        if (typeof hp.pd_xfer_rdma_ms === 'number' && isFinite(hp.pd_xfer_rdma_ms) && hp.pd_xfer_rdma_ms > 0) {
          svg.push('<circle cx="' + fx(hx) + '" cy="' + fx(ryOfMs(hp.pd_xfer_rdma_ms)) +
            '" r="3.1" fill="var(--chart-c6)" stroke="var(--chart-bg)" stroke-width="1.0" />');
        }
        if (typeof hp.pd_xfer_su_ms === 'number' && isFinite(hp.pd_xfer_su_ms) && hp.pd_xfer_su_ms > 0) {
          svg.push('<circle cx="' + fx(hx) + '" cy="' + fx(ryOfMs(hp.pd_xfer_su_ms)) +
            '" r="3.0" fill="var(--chart-c1)" stroke="var(--chart-bg)" stroke-width="1.0" />');
        }
        if (typeof hp.pd_xfer_pct_ttft === 'number' && isFinite(hp.pd_xfer_pct_ttft) && hp.pd_xfer_pct_ttft > 0) {
          svg.push('<circle cx="' + fx(hx) + '" cy="' + fx(ryOfPct(hp.pd_xfer_pct_ttft)) +
            '" r="2.6" fill="var(--chart-c4)" stroke="var(--chart-bg)" stroke-width="0.9" />');
        }
        var ref0Ms = (refArchLines[0].bpt * safePos(hp.N, 4096)) / (rdmaBwEff * 1e6);
        var ref1Ms = (refArchLines[1].bpt * safePos(hp.N, 4096)) / (rdmaBwEff * 1e6);
        var pTtRows = [
          ['Active RDMA KV 传输', fmtMsShort(hp.pd_xfer_rdma_ms)],
          ['Scale-Up KV 传输', fmtMsShort(hp.pd_xfer_su_ms)],
          ['传输占 TTFT 比例', fmtNum(safeNum(hp.pd_xfer_pct_ttft, 0), 2) + '%'],
          [refArchLines[0].label + ' 参考', fmtMsShort(ref0Ms)],
          [refArchLines[1].label + ' 参考', fmtMsShort(ref1Ms)]
        ];
        svg.push('<rect x="' + fx(Math.max(rPlotX, hx - bandWR / 2)) + '" y="' + rPlotY +
          '" width="' + fx(Math.min(bandWR, rPlotW)) + '" height="' + rPlotH + '" fill="transparent"' +
          ttAttrs('PD 传输扩展 N = ' + hp.label, pTtRows) + ' />');
      }
    } else {
      svg.push('<text x="' + fx(rPlotX + rPlotW / 2) + '" y="' + fx(rPlotY + rPlotH / 2) +
        '" text-anchor="middle" font-family="var(--font-sans)" font-size="11" fill="var(--chart-muted)">等待 PD 传输扩展仿真数据...</text>');
    }

    // Bottom compression comparison highlight
    var ratioVsMha = 1966080 / kvBytesPerTok;
    var ratioVsGqa = 139264 / kvBytesPerTok;
    var ratioVsMla = kvBytesPerTok / 35136;
    var ratioVsCsa2 = kvBytesPerTok / 892.578125;
    var pdBotNote = isCompressedArch
      ? ('压缩红利: 相对 MHA-64 快 ' + fmtCompact(ratioVsMha) + 'x | 相对 GQA-8 快 ' + fmtCompact(ratioVsGqa) + 'x')
      : ('传输瓶颈: 较 MLA-V3 放大 ' + fmtCompact(ratioVsMla) + 'x | 较 CSA2 放大 ' + fmtCompact(ratioVsCsa2) + 'x');
    var pdBotEst = estimateTextWidth(pdBotNote, 8.4);
    var pdBotFs = pdBotEst > rBoxW - 22 ? String(Math.max(6.8, Number((8.4 * (rBoxW - 24) / Math.max(1, pdBotEst)).toFixed(1)))) : '8.4';

    svg.push('<text x="' + fx(rPlotX + rPlotW / 2) + '" y="376" text-anchor="middle" font-family="var(--font-sans)" font-size="9.4" font-weight="600" fill="var(--chart-muted)">上下文长度 N (Log Scale)</text>');
    svg.push('<text x="' + fx(rBoxX + rBoxW / 2) + '" y="398" text-anchor="middle" font-family="var(--font-mono)" font-size="' + pdBotFs + '" font-weight="700" fill="' +
      (isCompressedArch ? 'var(--color-pass)' : 'var(--color-warn)') + '">' + escXml(pdBotNote) + '</text>');
    svg.push('<text x="' + (rBoxX + 16) + '" y="' + fx(rPlotY + rPlotH / 2) + '" text-anchor="middle" transform="rotate(-90 ' +
      (rBoxX + 16) + ' ' + fx(rPlotY + rPlotH / 2) + ')" font-family="var(--font-sans)" font-size="9.2" font-weight="600" fill="var(--chart-muted)">KV 传输耗时 (Log)</text>');
    svg.push('<text x="' + (rBoxX + rBoxW - 9) + '" y="' + fx(rPlotY + rPlotH / 2) + '" text-anchor="middle" transform="rotate(90 ' +
      (rBoxX + rBoxW - 9) + ' ' + fx(rPlotY + rPlotH / 2) + ')" font-family="var(--font-mono)" font-size="8.4" font-weight="600" fill="var(--chart-c4)">Xfer / TTFT (%)</text>');

    svg.push('</svg>');
    container.innerHTML = svg.join('');
    bindTooltips(container, tooltipEl);
  }

  var Charts = {
    renderRoofline: renderRoofline,
    renderWallsSmem: renderWallsSmem,
    renderTileSsd: renderTileSsd,
    renderBwdCrossover: renderBwdCrossover,
    renderScaling: renderScaling,
    renderHardwareEnvelope: renderHardwareEnvelope,
    renderParallelScaling: renderParallelScaling
  };

  ns.Charts = Charts;

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = Charts;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
