/* ============================================================================
 * UI, Charts, KaTeX & End-to-End Integration Regression Suite (Node.js VM)
 * Tests live integration of:
 *   index.html + js/latex.js + js/presets.js + js/engine.js
 *   + js/charts.js + js/app.js + vendor/katex/katex.min.js
 * Run: node tests/verify_ui.js
 * ============================================================================ */

'use strict';

var fs = require('fs');
var path = require('path');
var vm = require('vm');

var ROOT = path.resolve(__dirname, '..');

var passed = 0;
var failed = 0;
var failures = [];

function assert(cond, msg) {
  if (cond) {
    passed++;
  } else {
    failed++;
    failures.push(msg);
    console.error('  [FAIL] ' + msg);
  }
}

function assertClose(actual, expected, tol, msg) {
  var ok = typeof actual === 'number' && isFinite(actual) && Math.abs(actual - expected) <= tol;
  assert(ok, msg + ' (actual=' + actual + ', expected=' + expected + ', tol=' + tol + ')');
}

function deepEqual(a, b) {
  if (a === b) return true;
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) {
    if (a.length !== b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (!deepEqual(a[i], b[i])) return false;
    }
    return true;
  }
  var ka = Object.keys(a).sort();
  var kb = Object.keys(b).sort();
  if (ka.length !== kb.length) return false;
  for (var j = 0; j < ka.length; j++) {
    if (ka[j] !== kb[j]) return false;
    if (!deepEqual(a[ka[j]], b[kb[j]])) return false;
  }
  return true;
}

function section(title) {
  console.log('\n[' + title + ']');
}

// ============================================================================
// Lightweight Strict XML / SVG Well-Formedness Validator (Zero External Deps)
// ============================================================================
function validateSvgXml(svgStr) {
  if (typeof svgStr !== 'string' || !svgStr.trim()) {
    return { ok: false, error: 'Empty SVG string' };
  }
  var s = svgStr.trim();
  if (s.indexOf('<svg') !== 0 || s.lastIndexOf('</svg>') !== s.length - 6) {
    return { ok: false, error: 'Root element is not <svg>...</svg>' };
  }

  // Strip XML comments cleanly
  s = s.replace(/<!--[\s\S]*?-->/g, '');

  // Check for bare '&' (must be valid named or numeric XML entity)
  var badAmp = s.match(/&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)/);
  if (badAmp) {
    return { ok: false, error: 'Unescaped ampersand near: ' + s.slice(badAmp.index, badAmp.index + 32) };
  }

  // Check for leaked NaN / Infinity / undefined in SVG output
  if (/(?:^|[^A-Za-z0-9_])(NaN|Infinity|undefined)(?:$|[^A-Za-z0-9_])/.test(s)) {
    var mLeak = s.match(/(?:^|[^A-Za-z0-9_])(NaN|Infinity|undefined)(?:$|[^A-Za-z0-9_])/);
    var idx = mLeak ? mLeak.index : 0;
    return { ok: false, error: 'Numeric/undefined leak near: ' + s.slice(Math.max(0, idx - 24), idx + 48) };
  }

  // Walk tags & validate quotes, attribute syntax, and tag balancing
  var stack = [];
  var pos = 0;
  var len = s.length;
  while (pos < len) {
    var lt = s.indexOf('<', pos);
    if (lt < 0) break;
    // Check text between pos and lt has no stray '>'
    var textChunk = s.slice(pos, lt);
    if (textChunk.indexOf('>') >= 0) {
      return { ok: false, error: 'Stray > in text near: ' + textChunk.slice(0, 40) };
    }
    // Scan end of tag respecting quoted attribute values
    var q = null;
    var gt = -1;
    for (var i = lt + 1; i < len; i++) {
      var ch = s[i];
      if (q) {
        if (ch === q) q = null;
        else if (ch === '<') {
          return { ok: false, error: 'Unescaped < inside attribute value near: ' + s.slice(lt, i + 16) };
        }
      } else {
        if (ch === '"' || ch === "'") q = ch;
        else if (ch === '<') {
          return { ok: false, error: 'Unclosed tag before < near: ' + s.slice(lt, i + 16) };
        } else if (ch === '>') {
          gt = i;
          break;
        }
      }
    }
    if (gt < 0 || q !== null) {
      return { ok: false, error: 'Unterminated tag or attribute quote near: ' + s.slice(lt, lt + 48) };
    }

    var inside = s.slice(lt + 1, gt).trim();
    if (inside.indexOf('/') === 0) {
      var closeName = inside.slice(1).trim();
      if (!stack.length || stack[stack.length - 1] !== closeName) {
        return {
          ok: false,
          error: 'Mismatched closing tag </' + closeName + '> (expected </' + (stack[stack.length - 1] || 'NONE') + '>)'
        };
      }
      stack.pop();
    } else {
      var selfClose = inside.endsWith('/');
      var body = selfClose ? inside.slice(0, -1).trim() : inside;
      var nameMatch = /^([A-Za-z_][A-Za-z0-9_.:-]*)/.exec(body);
      if (!nameMatch) {
        return { ok: false, error: 'Invalid tag name in <' + inside.slice(0, 32) + '>' };
      }
      var tagName = nameMatch[1];
      var attrPart = body.slice(tagName.length).trim();
      if (attrPart) {
        var stripped = attrPart.replace(/[A-Za-z_][A-Za-z0-9_.:-]*\s*=\s*(?:"[^"]*"|'[^']*')/g, '').trim();
        if (stripped.length > 0) {
          return { ok: false, error: 'Malformed attributes on <' + tagName + '>: ' + stripped.slice(0, 48) };
        }
      }
      if (!selfClose) {
        stack.push(tagName);
      }
    }
    pos = gt + 1;
  }

  if (stack.length > 0) {
    return { ok: false, error: 'Unclosed XML tags: ' + stack.join(', ') };
  }
  return { ok: true, error: null };
}

// ============================================================================
// DOM-Stubbed Node.js VM Harness (Parsed Directly From Real index.html)
// ============================================================================
function createUiHarness() {
  var htmlSrc = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  var elements = new Map();

  function FakeClassList() {
    this.set = new Set();
  }
  FakeClassList.prototype.add = function () {
    for (var i = 0; i < arguments.length; i++) this.set.add(arguments[i]);
  };
  FakeClassList.prototype.remove = function () {
    for (var i = 0; i < arguments.length; i++) this.set.delete(arguments[i]);
  };
  FakeClassList.prototype.toggle = function (c, force) {
    if (force === undefined) {
      if (this.set.has(c)) { this.set.delete(c); return false; }
      this.set.add(c); return true;
    }
    if (force) { this.set.add(c); return true; }
    this.set.delete(c); return false;
  };
  FakeClassList.prototype.contains = function (c) {
    return this.set.has(c);
  };

  function FakeElement(tag, id, type) {
    this.tagName = String(tag || 'DIV').toUpperCase();
    this.id = id || '';
    this.type = type || '';
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this._innerHTML = '';
    this.textContent = '';
    this.title = '';
    this.className = '';
    this.clientWidth = 920;
    this.style = {};
    this.dataset = {};
    this.attrs = {};
    this.listeners = {};
    this.classList = new FakeClassList();
    this.options = [];
    this.children = [];
    this.parentNode = null;
  }
  Object.defineProperty(FakeElement.prototype, 'innerHTML', {
    get: function () { return this._innerHTML; },
    set: function (v) {
      this._innerHTML = String(v);
      this.textContent = String(v).replace(/<[^>]+>/g, '');
    }
  });
  FakeElement.prototype.setAttribute = function (k, v) {
    this.attrs[k] = String(v);
  };
  FakeElement.prototype.getAttribute = function (k) {
    return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null;
  };
  FakeElement.prototype.addEventListener = function (ev, fn) {
    if (!this.listeners[ev]) this.listeners[ev] = [];
    this.listeners[ev].push(fn);
  };
  FakeElement.prototype.dispatchEvent = function (ev) {
    if (!ev.target) ev.target = this;
    ev.currentTarget = this;
    var fns = this.listeners[ev.type] || [];
    for (var i = 0; i < fns.length; i++) fns[i](ev);
    if (this.parentNode && this.parentNode !== this && ev.bubbles !== false) {
      this.parentNode.dispatchEvent(ev);
    }
  };
  FakeElement.prototype.closest = function () { return null; };
  FakeElement.prototype.querySelector = function (sel) {
    if (!sel) return null;
    var attrM = /^\[([^\]]+)\]$/.exec(sel);
    if (attrM) {
      var a = attrM[1];
      for (var i = 0; i < this.children.length; i++) {
        if (Object.prototype.hasOwnProperty.call(this.children[i].attrs, a)) return this.children[i];
      }
      return null;
    }
    if (sel.charAt(0) === '.') {
      var cls = sel.slice(1);
      for (var j = 0; j < this.children.length; j++) {
        if (this.children[j].classList.contains(cls)) return this.children[j];
      }
      return null;
    }
    var upper = sel.toUpperCase();
    for (var k = 0; k < this.children.length; k++) {
      if (this.children[k].tagName === upper) return this.children[k];
    }
    return null;
  };
  FakeElement.prototype.querySelectorAll = function () { return []; };
  FakeElement.prototype.appendChild = function (c) {
    c.parentNode = this;
    this.children.push(c);
    return c;
  };
  FakeElement.prototype.removeChild = function (c) {
    var idx = this.children.indexOf(c);
    if (idx >= 0) this.children.splice(idx, 1);
    return c;
  };
  FakeElement.prototype.click = function () {};

  function getOrCreate(id, tag, type) {
    if (!elements.has(id)) {
      elements.set(id, new FakeElement(tag || 'div', id, type || ''));
    }
    return elements.get(id);
  }

  // Parse all elements with id attributes from real index.html
  var tagRe = /<([a-z][a-z0-9-]*)\b([^>]*)>/gi;
  var m;
  while ((m = tagRe.exec(htmlSrc)) !== null) {
    var tag = m[1].toLowerCase();
    var attrStr = m[2];
    var idM = /\bid="([^"]+)"/.exec(attrStr);
    if (!idM) continue;
    var id = idM[1];
    var typeM = /\btype="([^"]+)"/.exec(attrStr);
    var valM = /\bvalue="([^"]*)"/.exec(attrStr);
    var el = getOrCreate(id, tag, typeM ? typeM[1] : (tag === 'select' ? 'select-one' : ''));
    if (valM) el.value = valM[1];
    if (/\bchecked\b/.test(attrStr)) el.checked = true;
    if (/\bhidden\b/.test(attrStr)) el.hidden = true;
    var clsM = /\bclass="([^"]*)"/.exec(attrStr);
    if (clsM) {
      clsM[1].split(/\s+/).filter(Boolean).forEach(function (c) { el.classList.add(c); });
    }
  }

  // Parse <option> tags inside <select id="..."> elements from real index.html
  var selectRe = /<select\b[^>]*\bid="([^"]+)"[^>]*>([\s\S]*?)<\/select>/gi;
  var sm;
  while ((sm = selectRe.exec(htmlSrc)) !== null) {
    var selEl = elements.get(sm[1]);
    if (!selEl) continue;
    var optRe = /<option\b[^>]*\bvalue="([^"]*)"[^>]*>([\s\S]*?)<\/option>/gi;
    var om;
    var opts = [];
    while ((om = optRe.exec(sm[2])) !== null) {
      opts.push({ value: om[1], text: om[2].replace(/<[^>]+>/g, '').trim() });
    }
    if (opts.length > 0) selEl.options = opts;
  }

  // Wire KPI card children ([data-kpi-badge], [data-kpi-value], [data-kpi-sub])
  ['kpi-decode-ai', 'kpi-prefill-speedup', 'kpi-bwd-status', 'kpi-kv-mem', 'kpi-ssd-raf', 'kpi-constraints-pass'].forEach(function (kid) {
    var card = getOrCreate(kid, 'div');
    ['data-kpi-badge', 'data-kpi-value', 'data-kpi-sub'].forEach(function (attr) {
      var ch = new FakeElement('span');
      ch.setAttribute(attr, '');
      card.appendChild(ch);
    });
  });

  // Wire <tbody> children for ALL real tables queried via "#table-id tbody"
  ['bwd-detail-table', 'hw-envelope-table', 'parallel-strategy-table', 'train-strategy-table', 'hw-matrix-table', 'fwd-metrics-table'].forEach(function (tid) {
    var tbl = getOrCreate(tid, 'table');
    tbl.appendChild(new FakeElement('tbody'));
  });

  // Wire #param-form bubbling for inp-* and hw-* controls (matching real DOM nesting)
  var paramForm = getOrCreate('param-form', 'form');
  elements.forEach(function (el, id) {
    if ((id.indexOf('inp-') === 0 || id.indexOf('hw-') === 0) && id !== 'hw-select' && el !== paramForm) {
      el.parentNode = paramForm;
    }
  });

  var docStub = {
    readyState: 'complete',
    compatMode: 'CSS1Compat',
    documentElement: new FakeElement('html'),
    getElementById: function (id) { return elements.get(id) || null; },
    querySelector: function (sel) {
      if (!sel) return null;
      var parts = sel.trim().split(/\s+/);
      if (parts.length === 2 && parts[0].charAt(0) === '#') {
        var parent = elements.get(parts[0].slice(1));
        return parent ? parent.querySelector(parts[1]) : null;
      }
      if (sel.charAt(0) === '#') return elements.get(sel.slice(1)) || null;
      return null;
    },
    querySelectorAll: function () { return []; },
    createElement: function (tag) { return new FakeElement(tag); },
    addEventListener: function () {},
    body: new FakeElement('body')
  };

  var pendingTimers = [];
  var nextTid = 1;
  var lsMap = new Map();
  var ctx = {
    window: null,
    self: null,
    globalThis: null,
    document: docStub,
    localStorage: {
      getItem: function (k) { return lsMap.has(k) ? lsMap.get(k) : null; },
      setItem: function (k, v) { lsMap.set(k, String(v)); }
    },
    getComputedStyle: function () {
      return { getPropertyValue: function () { return '#888888'; } };
    },
    console: console,
    Math: Math, Number: Number, String: String, Boolean: Boolean, Array: Array, Object: Object,
    JSON: JSON, Date: Date, RegExp: RegExp, Error: Error, TypeError: TypeError, RangeError: RangeError,
    Map: Map, Set: Set, isFinite: isFinite, isNaN: isNaN, parseInt: parseInt, parseFloat: parseFloat,
    encodeURIComponent: encodeURIComponent, decodeURIComponent: decodeURIComponent,
    btoa: function (s) { return Buffer.from(s, 'binary').toString('base64'); },
    atob: function (s) { return Buffer.from(s, 'base64').toString('binary'); },
    setTimeout: function (fn, ms) {
      var id = nextTid++;
      pendingTimers.push({ id: id, fn: fn, ms: ms || 0 });
      return id;
    },
    clearTimeout: function (id) {
      pendingTimers = pendingTimers.filter(function (t) { return t.id !== id; });
    },
    requestAnimationFrame: function (fn) {
      var id = nextTid++;
      pendingTimers.push({ id: id, fn: fn, ms: 0 });
      return id;
    },
    location: { hash: '', href: 'file:///index.html' },
    history: {
      replaceState: function (_a, _b, h) {
        ctx.location.hash = h;
        ctx.location.href = 'file:///index.html' + h;
      }
    },
    navigator: {},
    URL: { createObjectURL: function () { return 'blob:verify'; }, revokeObjectURL: function () {} },
    Blob: function (parts) { this.parts = parts; },
    devicePixelRatio: 1
  };
  ctx.window = ctx;
  ctx.self = ctx;
  ctx.globalThis = ctx;
  vm.createContext(ctx);

  function flushTimers() {
    var guard = 0;
    while (pendingTimers.length > 0 && guard < 20) {
      var batch = pendingTimers.splice(0, pendingTimers.length);
      for (var i = 0; i < batch.length; i++) {
        if (batch[i].ms < 1000) batch[i].fn();
      }
      guard++;
    }
  }

  // Load real scripts in exact index.html order
  // Note: js/presets.js and js/engine.js are pure headless physics modules (zero DOM access);
  // loading them via native require() into ctx.AttnCodesign enables full V8 TurboFan JIT (~10x faster)
  // while DOM-coupled scripts (katex, latex, charts, app) execute directly inside the VM DOM context.
  vm.runInContext(fs.readFileSync(path.join(ROOT, 'vendor/katex/katex.min.js'), 'utf8'), ctx, { filename: 'vendor/katex/katex.min.js' });
  vm.runInContext(fs.readFileSync(path.join(ROOT, 'js/latex.js'), 'utf8'), ctx, { filename: 'js/latex.js' });
  ctx.AttnCodesign = ctx.AttnCodesign || {};
  ctx.AttnCodesign.PRESETS = require(path.join(ROOT, 'js/presets.js'));
  ctx.AttnCodesign.Engine = require(path.join(ROOT, 'js/engine.js'));
  vm.runInContext(fs.readFileSync(path.join(ROOT, 'js/charts.js'), 'utf8'), ctx, { filename: 'js/charts.js' });
  vm.runInContext(fs.readFileSync(path.join(ROOT, 'js/app.js'), 'utf8'), ctx, { filename: 'js/app.js' });
  flushTimers();

  // Populate hw-select options if not already built via appendChild
  var hwSel = elements.get('hw-select');
  if (hwSel && (!hwSel.options || hwSel.options.length === 0)) {
    hwSel.options = ctx.AttnCodesign.PRESETS.HARDWARE_PRESETS.map(function (h) {
      return { value: h.id, text: h.name };
    });
  }

  function fireInput(id, val, evType) {
    var el = elements.get(id);
    if (!el) throw new Error('Missing DOM element #' + id);
    if (el.type === 'checkbox') el.checked = Boolean(val);
    else el.value = String(val);
    el.dispatchEvent({ type: evType || 'change', target: el, bubbles: true });
    flushTimers();
  }

  function kpiSummary(kid) {
    var card = elements.get(kid);
    return {
      badge: card.querySelector('[data-kpi-badge]').textContent,
      badgeClass: card.querySelector('[data-kpi-badge]').className,
      val: card.querySelector('[data-kpi-value]').textContent,
      sub: card.querySelector('[data-kpi-sub]').textContent
    };
  }

  return {
    htmlSrc: htmlSrc,
    ctx: ctx,
    doc: docStub,
    elements: elements,
    NS: ctx.AttnCodesign,
    App: ctx.AttnCodesign.App,
    Engine: ctx.AttnCodesign.Engine,
    Charts: ctx.AttnCodesign.Charts,
    PRESETS: ctx.AttnCodesign.PRESETS,
    Latex: ctx.AttnCodesign.Latex,
    flushTimers: flushTimers,
    fireInput: fireInput,
    kpiSummary: kpiSummary,
    makeBox: function () { return new FakeElement('div'); }
  };
}

var H = createUiHarness();
var App = H.App;
var Engine = H.Engine;
var Charts = H.Charts;
var PRESETS = H.PRESETS;
var elements = H.elements;

console.log('========================================================================');
console.log('  Attention Co-Design UI, Charts & KaTeX Verification Suite');
console.log('========================================================================');

// ============================================================================
// Section 1: Sec 2.2 DOM Events, Topology Preservation & #inp-mode Restoration
// ============================================================================
section('1. Sec 2.2 DOM Events, Topology Preservation & #inp-mode Restoration');

// Verify all 7 Contract HTML IDs & #inp-lookahead options 0..4 exist in index.html
var contractIds = [
  'formula-strip-bwd-ratio', 'formula-strip-bwd-gemm',
  'formula-strip-scaling-cap', 'formula-strip-scaling-idx',
  'formula-strip-parallel-dup', 'formula-strip-parallel-hide',
  'topology-override-notice'
];
contractIds.forEach(function (cid) {
  assert(H.htmlSrc.indexOf('id="' + cid + '"') >= 0, 'Contract HTML ID present in index.html: #' + cid);
});
var laOpts = (elements.get('inp-lookahead').options || []).map(function (o) { return o.value; });
assert(deepEqual(laOpts, ['0', '1', '2', '3', '4']), '#inp-lookahead exposes options 0..4 in index.html');

// CSA2 16K -> 8K -> 16K preserves layer_topology and round-trips bit-identically
App.selectHardware('h800_sxm', true);
App.loadArchPreset('csa2', true);
H.flushTimers();
var rCsa16Init = App.getState().lastResult;
var cfgCsa16Init = Engine.normalizeConfig(rCsa16Init.cfg);
assert(Boolean(cfgCsa16Init.layer_topology && cfgCsa16Init.layer_topology.groups.length === 3), 'CSA2 loads with 3-group layer_topology');

H.fireInput('inp-hsi-pool', 8192);
var rCsa8 = App.getState().lastResult;
assert(Boolean(rCsa8.cfg.layer_topology && rCsa8.cfg.layer_topology.groups.length === 3), 'inp-hsi-pool=8192 preserves layer_topology');
assert(rCsa8.cfg.hsi_pool === 8192 && rCsa8.meta.L_global_kv === 2.5, 'CSA2 @ hsi_pool=8192 keeps L_global_kv=2.5');
assertClose(rCsa8.memory_storage.kv_gib_single, rCsa16Init.memory_storage.kv_gib_single, 1e-12, 'CSA2 KV GiB invariant across hsi_pool=8192');

H.fireInput('inp-hsi-pool', 16384);
var rCsa16Back = App.getState().lastResult;
var cfgCsa16Back = Engine.normalizeConfig(rCsa16Back.cfg);
assert(deepEqual(cfgCsa16Back, cfgCsa16Init), 'CSA2 hsi_pool 16K -> 8K -> 16K exact 74-key restoration');
assertClose(rCsa16Back.fwd_decode.t_idx_ms, rCsa16Init.fwd_decode.t_idx_ms, 1e-12, 'CSA2 16K -> 8K -> 16K decode indexer latency exact match');

// A429: hsi_pool=0 preserves layer_topology and Tab 4 does NOT fall back to 16384
H.fireInput('inp-hsi-pool', 0);
var rCsa0 = App.getState().lastResult;
assert(rCsa0.cfg.hsi_pool === 0 && Boolean(rCsa0.cfg.layer_topology), 'CSA2 hsi_pool=0 preserves layer_topology');
var idxDiag0 = elements.get('indexer-diagnostics').innerHTML;
assert(idxDiag0.indexOf('Full Scan (HSI=0)') >= 0 && idxDiag0.indexOf('Unbounded Reindex') >= 0, 'A429: Tab 4 displays Full Scan (HSI=0) / Unbounded Reindex instead of falling back to 16K');

// Non-structural toggles (inp-sparse, inp-indexer) preserve layer_topology
H.fireInput('inp-hsi-pool', 16384);
H.fireInput('inp-sparse', false);
assert(Boolean(App.getState().lastResult.cfg.layer_topology), 'inp-sparse=false preserves layer_topology');
H.fireInput('inp-sparse', true);
assert(Boolean(App.getState().lastResult.cfg.layer_topology), 'inp-sparse=true preserves layer_topology');
H.fireInput('inp-indexer', false);
assert(Boolean(App.getState().lastResult.cfg.layer_topology), 'inp-indexer=false preserves layer_topology');
H.fireInput('inp-indexer', true);
assert(Boolean(App.getState().lastResult.cfg.layer_topology), 'inp-indexer=true preserves layer_topology');

// Sync inp-k, inp-Bk, inp-local-swa-window into active layer_topology
H.fireInput('inp-k', 32);
assert(Boolean(App.getState().lastResult.cfg.layer_topology) && App.getState().lastResult.meta.topo_index_topk === 256, 'inp-k=32 preserves topology & syncs topo_index_topk=256');
H.fireInput('inp-Bk', 16);
assert(Boolean(App.getState().lastResult.cfg.layer_topology) && App.getState().lastResult.meta.topo_hsi_block_size === 16 && App.getState().lastResult.meta.topo_index_topk === 512, 'inp-Bk=16 preserves topology & syncs topo_hsi_block_size=16 / topk=512');
H.fireInput('inp-local-swa-window', 256);
assert(Boolean(App.getState().lastResult.cfg.layer_topology) && App.getState().lastResult.cfg.local_swa_window === 256, 'inp-local-swa-window=256 preserves topology & updates local SWA');

// Structural override (inp-L=60) clears topology and unhides #topology-override-notice
H.fireInput('inp-L', 60);
var noticeEl = elements.get('topology-override-notice');
assert(App.getState().lastResult.cfg.layer_topology === null, 'Structural edit inp-L=60 clears layer_topology');
assert(noticeEl.hidden === false && !noticeEl.classList.contains('hidden'), '#topology-override-notice unhidden (both attr & class) on structural exit');
assert(noticeEl.innerHTML.indexOf('L') >= 0, '#topology-override-notice names triggering control (L)');

// #inp-mode: CSA2 -> MHA -> CSA2 restores all 74 keys + layer_topology + d_model=5120
App.loadArchPreset('csa2', true);
H.flushTimers();
var csaBaseline = Engine.normalizeConfig(App.getState().lastResult.cfg);
H.fireInput('inp-mode', 'MHA');
var rMhaMode = App.getState().lastResult;
assert(rMhaMode.cfg.mode === 'MHA' && rMhaMode.cfg.layer_topology === null && rMhaMode.cfg.H_kv === rMhaMode.cfg.H_q, '#inp-mode CSA2 -> MHA clears layer_topology & sets H_kv=H_q');
H.fireInput('inp-mode', 'CSA2');
var rCsaRestored = App.getState().lastResult;
var csaRestoredNorm = Engine.normalizeConfig(rCsaRestored.cfg);
assert(Boolean(csaRestoredNorm.layer_topology && csaRestoredNorm.layer_topology.groups.length === 3), '#inp-mode CSA2 -> MHA -> CSA2 restores 3-group layer_topology');
assert(csaRestoredNorm.d_model === 5120 && csaRestoredNorm.L === 40, '#inp-mode CSA2 -> MHA -> CSA2 restores d_model=5120 & L=40');
assert(deepEqual(csaRestoredNorm, csaBaseline), '#inp-mode CSA2 -> MHA -> CSA2 exact 74-key restoration');

// ============================================================================
// Section 2: Sec 8.1 Lossless 74-Key Config & Custom HW Round-Trip
// ============================================================================
section('2. Sec 8.1 Lossless 74-Key Config (Form / JSON / Hash) & Custom HW Round-Trip');

var custom74 = Engine.normalizeConfig(Object.assign({}, PRESETS.getArchById('msa2').config, {
  out_prec: 'FP8',
  comm_prec: 'FP8',
  idx_selection_groups: 4,
  shared_prefix_k: true,
  packed_32bit_topk: false,
  lru_hit_rate: 0.9375,
  d_model: 6144,
  d_k_train: 192,
  d_v_train: 128,
  local_tokens: 32,
  H_Ik: 2,
  idx_record_extra_bytes: 8,
  vram_kv_budget_gib: 48,
  d_R: 0,
  hsi_pool: 0,
  local_swa_window: 0,
  recompute_p: false,
  sparse_enabled: true,
  indexer_enabled: true,
  lookahead_layers: 4,
  workload_mode: 'both',
  train_tp_size: 4,
  train_cp_size: 16,
  train_cp_scheme: 'usp',
  train_usp_ulysses: 4,
  train_sp_enabled: false,
  dp_attn_enabled: true,
  pd_disagg_enabled: true,
  scale_out_bw_gbs: 100
}));
var allCfgKeys = Object.keys(custom74).sort();
assert(allCfgKeys.length === 74, 'Engine.normalizeConfig exposes exactly 74 canonical keys (found ' + allCfgKeys.length + ')');

// 2a. Form round-trip (applyConfigToForm -> readConfigFromForm)
App.applyConfigToForm(custom74);
var formReadBack = Engine.normalizeConfig(App.readConfigFromForm());
var formDrift = allCfgKeys.filter(function (k) { return !deepEqual(formReadBack[k], custom74[k]); });
assert(formDrift.length === 0, 'Form applyConfigToForm -> readConfigFromForm lossless across all ' + allCfgKeys.length + ' keys (drift: ' + formDrift.join(',') + ')');

// 2b. JSON hydration round-trip + partial JSON neutral default check
var hydratedFull = App.hydrateExternalConfig(JSON.parse(JSON.stringify(custom74)));
App.applyConfigToForm(hydratedFull.cfg);
var jsonReadBack = Engine.normalizeConfig(App.readConfigFromForm());
var jsonDrift = allCfgKeys.filter(function (k) { return !deepEqual(jsonReadBack[k], custom74[k]); });
assert(jsonDrift.length === 0, 'JSON hydrateExternalConfig -> form -> read lossless across all ' + allCfgKeys.length + ' keys (drift: ' + jsonDrift.join(',') + ')');

var hydratedPartial = App.hydrateExternalConfig({ H_q: 64, H_kv: 8, d_k: 128, d_v: 128 });
assert(hydratedPartial.cfg.mode === 'GQA' && hydratedPartial.cfg.packed_32bit_topk === false && hydratedPartial.missingCount > 0, 'Partial JSON hydration resets omitted fields to neutral GQA defaults (not MSA2)');

// 2c. URL hash round-trip (74-key config + custom HW incl. scale_up_domain_size & scale_out_*)
var b200Base = PRESETS.getHardwareById('b200_sxm');
var customHw = Object.assign({}, b200Base, {
  tmem_kib: 192,
  cta2_smem_kib: 400,
  cta2_tmem_kib: 384,
  scale_up_lat_us: 4.5,
  pcie_lat_us: 15.5,
  has_tma: false,
  has_2cta_mma: false,
  sfu_texps: 12.34,
  scale_up_domain_size: 32,
  scale_out_gbs: 200,
  scale_out_lat_us: 4.25,
  scale_out_proto: 'IB Custom 1600G'
});
var hashPayload = { p: 'custom', h: 'b200_sxm', hc: 1, c: custom74, hw: customHw };
H.ctx.location.hash = '#cfg=' + App.encodeHashPayload(hashPayload);
assert(App.tryLoadFromHash() === true, 'URL hash decode & tryLoadFromHash succeeds');
var hashCfgBack = Engine.normalizeConfig(App.readConfigFromForm());
var hashDrift = allCfgKeys.filter(function (k) { return !deepEqual(hashCfgBack[k], custom74[k]); });
assert(hashDrift.length === 0, 'URL hash round-trip lossless across all ' + allCfgKeys.length + ' config keys (drift: ' + hashDrift.join(',') + ')');
var hashHwBack = App.readHwFromForm();
var nonDomHwKeys = [
  'tmem_kib', 'cta2_smem_kib', 'cta2_tmem_kib', 'scale_up_lat_us', 'pcie_lat_us',
  'has_tma', 'has_2cta_mma', 'sfu_texps',
  'scale_up_domain_size', 'scale_out_gbs', 'scale_out_lat_us', 'scale_out_proto'
];
var hwHashDrift = nonDomHwKeys.filter(function (k) { return hashHwBack[k] !== customHw[k]; });
assert(hwHashDrift.length === 0, 'URL hash custom HW preserves all non-DOM & Scale-Out/domain fields (drift: ' + hwHashDrift.join(',') + ')');

// 2d. Unedited LRU precision vs DOM edit override
assertClose(App.readConfigFromForm().lru_hit_rate, 0.9375, 1e-12, 'Unedited inp-lru-hit preserves exact 0.9375');
H.fireInput('inp-lru-hit', 85.0);
assertClose(App.readConfigFromForm().lru_hit_rate, 0.85, 1e-12, 'Editing inp-lru-hit updates lru_hit_rate to 0.85');

// 2e. Repeated custom HW apply/read + DOM edit preserves non-DOM & Scale-Out/domain fields without duplicate suffixes
App.selectHardware('b200_sxm', true);
App.applyHwToForm(customHw);
var hwPass1 = App.readHwFromForm();
App.applyHwToForm(hwPass1);
var hwPass2 = App.readHwFromForm();
var hwPassDrift = nonDomHwKeys.filter(function (k) { return hwPass1[k] !== customHw[k] || hwPass2[k] !== customHw[k]; });
assert(hwPassDrift.length === 0, 'Repeated applyHwToForm -> readHwFromForm preserves all non-DOM & Scale-Out/domain HW fields');
H.fireInput('hw-vram', 192);
H.fireInput('hw-vram', 192);
var hwEdited = App.getState().lastResult.hw;
assert((hwEdited.name.match(/\u81ea\u5b9a\u4e49/g) || []).length === 1, 'Custom HW edit appends (自定义) suffix at most once: ' + hwEdited.name);
assert((hwEdited.short_name.match(/\*/g) || []).length === 1, 'Custom HW edit appends * suffix at most once: ' + hwEdited.short_name);
assert(hwEdited.tmem_kib === 192 && hwEdited.has_tma === false && hwEdited.cta2_smem_kib === 400 && hwEdited.scale_up_domain_size === 32 && hwEdited.scale_out_gbs === 200 && hwEdited.scale_out_lat_us === 4.25 && hwEdited.scale_out_proto === 'IB Custom 1600G', 'DOM hw-vram edit retains custom non-DOM & Scale-Out/domain HW fields');

// Clear hash after test
H.ctx.location.hash = '';

// ============================================================================
// Section 3: Sec 8.2 Live UI / DOM Consistency Against Final Engine Part 2
// ============================================================================
section('3. Sec 8.2 Live UI / DOM Consistency (KPIs, Tabs 3-5 & Engine Part 2)');

// 3a. H800 budget=128 -> Top KPI shows policy-capped B_max=30 (NOT 57) with 85% cap label
App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa2', true);
H.flushTimers();
H.fireInput('inp-kv-budget', 128);
var kvKpi128 = H.kpiSummary('kpi-kv-mem');
assert(kvKpi128.badge.indexOf('30') >= 0 && kvKpi128.badge.indexOf('57') < 0, 'H800 budget=128 Top KPI displays policy-capped B_max=30, not 57 (' + kvKpi128.badge + ')');
assert(kvKpi128.sub.indexOf('68.0') >= 0 && kvKpi128.sub.indexOf('\u5c01\u9876') >= 0, 'H800 budget=128 Top KPI annotates 85% policy cap 68.0 GiB');

// 3b. v4_hca B=4 -> Top KPI aligns with C6 (WARN on per-req PFLOPs + shows both per-req & batch)
App.loadArchPreset('v4_hca', true);
H.flushTimers();
H.fireInput('inp-B', 4);
var preKpiHca = H.kpiSummary('kpi-prefill-speedup');
var c6Hca = App.getState().lastResult.constraints_check[5];
assert(c6Hca.status === 'warn' && preKpiHca.badgeClass.indexOf('status-warn') >= 0, 'v4_hca B=4 Top KPI status (WARN) aligns with C6');
assert(preKpiHca.sub.indexOf('\u5355\u8bf7\u6c42') >= 0 && preKpiHca.sub.indexOf('\u6279') >= 0, 'v4_hca B=4 Top KPI cites both per-request and batch PFLOPs');

// 3c. msa2 CP=8 lookahead parity (Sec 4.1a warn & Sec 4.1b pass) in Tab 4 & C6/C7
App.loadArchPreset('msa2', true);
H.flushTimers();
H.fireInput('inp-cp', 8);
H.fireInput('inp-N', 65536);
H.fireInput('inp-lookahead', 1);
H.fireInput('inp-moe-win', 170);
var rLaWarn = App.getState().lastResult;
var diagLaWarn = elements.get('indexer-diagnostics').innerHTML;
assert(rLaWarn.indexer.lookahead_source === 'parallel_active' && rLaWarn.indexer.lookahead_hidden === false && rLaWarn.constraints_check[5].status === 'warn' && rLaWarn.constraints_check[6].status === 'warn', 'msa2 CP8 N=65536 m=1 win=170 warns C6 & C7 under parallel_active lookahead');
assert(diagLaWarn.indexOf('TP1xCP8') >= 0 && diagLaWarn.indexOf('\u8d85\u51fa\u524d\u77bb\u7a97\u53e3') >= 0, 'Tab 4 Card 3 agrees with C6/C7 spill under [并行 TP1xCP8]');

App.loadArchPreset('msa2', true);
H.flushTimers();
H.fireInput('inp-cp', 8);
H.fireInput('inp-B', 4);
H.fireInput('inp-moe-win', 100);
var rLaPass = App.getState().lastResult;
var diagLaPass = elements.get('indexer-diagnostics').innerHTML;
assert(rLaPass.indexer.lookahead_source === 'parallel_active' && rLaPass.indexer.lookahead_hidden === true && rLaPass.constraints_check[6].status === 'pass', 'msa2 CP8 B=4 m=2 win=100 hides under parallel_active lookahead and passes C7');
assert(diagLaPass.indexOf('TP1xCP8') >= 0 && diagLaPass.indexOf('\u6210\u529f\u9690\u85cf') >= 0, 'Tab 4 Card 3 agrees with C7 pass under [并行 TP1xCP8]');

// 3d. msa2 H_q=8 -> Bwd Row 5 labels O_buf as counterfactual
var bwdTbody = H.doc.querySelector('#bwd-detail-table tbody');
App.loadArchPreset('msa2', true);
H.flushTimers();
H.fireInput('inp-Hq', 8);
var rHq8 = App.getState().lastResult;
assert(rHq8.bwd_train.o_buf_is_counterfactual === true, 'msa2 H_q=8 flags o_buf_is_counterfactual=true');
assert(bwdTbody.innerHTML.indexOf('\u53cd\u4e8b\u5b9e') >= 0 && bwdTbody.innerHTML.indexOf('Q-Outer') >= 0, 'msa2 H_q=8 Tab 3 Row 5 labels O_buf as Q-Outer counterfactual');

// 3e. d_R=0 && vo_rope=true guard in Tab 3 Row 7 & Tab 4 Card 5
App.loadArchPreset('v4_hca', true);
H.flushTimers();
H.fireInput('inp-dR', 0);
assert(bwdTbody.innerHTML.indexOf('d_R=0') >= 0 && bwdTbody.innerHTML.indexOf('\u65cb\u8f6c\u9879\u5931\u6548') >= 0, 'd_R=0 && vo_rope=true guarded in Tab 3 Row 7');
assert(elements.get('indexer-diagnostics').innerHTML.indexOf('\u65cb\u8f6c\u9879\u5931\u6548') >= 0, 'd_R=0 && vo_rope=true guarded in Tab 4 Card 5');

// 3f. mla_v3 primary unfolded training SMEM vs absorbed counterfactual row
App.loadArchPreset('mla_v3', true);
H.flushTimers();
var rMla = App.getState().lastResult;
assert(rMla.bwd_train.smem.smem_cons_kib <= 195 && rMla.bwd_train.smem_absorbed_counterfactual && rMla.bwd_train.smem_absorbed_counterfactual.smem_cons_kib >= 440, 'mla_v3 uses unfolded 192 KiB training SMEM with 448 KiB absorbed counterfactual');
assert(bwdTbody.innerHTML.indexOf('176-192') >= 0 && bwdTbody.innerHTML.indexOf('\u5438\u6536\u6001\u8bad\u7ec3\u53cd\u4e8b\u5b9e') >= 0, 'Tab 3 renders both unfolded MLA training SMEM and absorbed counterfactual row');

// 3g. ascend_950dt zero TMA Fake-Acc in Tab 3 KPI & detail table
App.selectHardware('ascend_950dt', true);
App.loadArchPreset('msa2', true);
H.flushTimers();
var r950 = App.getState().lastResult;
assert(r950.hw.has_tma === false && r950.bwd_train.needs_fake_accumulator === false, 'ascend_950dt has_tma=false disables needs_fake_accumulator');
assert(elements.get('bwd-kpi-row').innerHTML.indexOf('\u65e0 TMA') >= 0 && bwdTbody.innerHTML.indexOf('\u65e0 TMA') >= 0, 'ascend_950dt Tab 3 KPI & table gate TMA/Fake-Acc displays');
assert(bwdTbody.innerHTML.indexOf('\u5fc5\u987b\u542f\u7528') < 0, 'ascend_950dt Tab 3 does not claim Fake-Acc is mandatory');

// 3h. Tab 4 Card 4 dynamic L_global_kv & Card 6 TPxCP vs CP-only
App.selectHardware('h800_sxm', true);
App.loadArchPreset('csa2', true);
H.flushTimers();
var csa2Diag = elements.get('indexer-diagnostics').innerHTML;
assert(csa2Diag.indexOf('16\u5c42') < 0 && csa2Diag.indexOf('2.50') >= 0, 'Tab 4 Card 4 uses dynamic L_global_kv=2.50 for CSA2 (no hardcoded 16层)');
H.fireInput('inp-tp', 4);
H.fireInput('inp-cp', 2);
var parDiag = elements.get('indexer-diagnostics').innerHTML;
assert(parDiag.indexOf('TP4') >= 0 && parDiag.indexOf('CP2') >= 0, 'Tab 4 Card 6 distinguishes active TP4xCP2 per-GPU KV from CP-only reference');

// 3i. Tab 5: dec_lookahead_speedup alongside dec_net_speedup, world_size <= p_ref, and non-VRAM fail_reasons
App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa2', true);
H.flushTimers();
H.fireInput('inp-B', 8);
H.fireInput('inp-cp', 8);
var parCardSu = elements.get('parallel-card-scaleup').innerHTML;
assert(parCardSu.indexOf('0.24x') >= 0 && parCardSu.indexOf('2.36x') >= 0, 'Tab 5 displays dec_lookahead_speedup (0.24x) alongside serial dec_net_speedup (2.36x) on msa2 B=8 CP=8');

// 8-GPU device pool guard: gqa_8 H_q=48 H_kv=3 B=11 cp=8 budget=68 -> no feasible 8-GPU strategy (never 9-GPU)
App.loadArchPreset('gqa_8', true);
H.flushTimers();
H.fireInput('inp-Hq', 48);
H.fireInput('inp-Hkv', 3);
H.fireInput('inp-B', 11);
H.fireInput('inp-cp', 8);
H.fireInput('inp-kv-budget', 68);
var parBannerPoolEl = elements.get('parallel-verdict-banner');
var parBannerPool = parBannerPoolEl.innerHTML;
var recPool = App.getState().lastResult.inference_parallel.recommended_strategy.active;
assert(recPool.feasible === false && recPool.world_size === null && recPool.min_cp_needed === 9, '8-GPU pool guard enforces world_size <= p_ref (feasible=false, min_cp_needed=9)');
assert(parBannerPool.indexOf('\u65e0\u53ef\u884c\u65b9\u6848') >= 0 && (parBannerPool.indexOf('CP &gt;= 9') >= 0 || parBannerPool.indexOf('CP >= 9') >= 0 || (parBannerPool.indexOf('CP') >= 0 && parBannerPool.indexOf('9') >= 0 && parBannerPool.indexOf('\\ge') >= 0)), 'Tab 5 banner reports no feasible 8-GPU strategy and CP >= 9');

// Non-VRAM all-fail: gqa_8 N=256 B=3000 H_q=4 H_kv=1 d_k=256 d_v=256 cp=8 on L4 -> actual fail_reasons, no fake CP>=null or 显存超限
App.selectHardware('l4_pcie', true);
App.loadArchPreset('gqa_8', true);
H.flushTimers();
H.fireInput('inp-N', 256);
H.fireInput('inp-B', 3000);
H.fireInput('inp-Hq', 4);
H.fireInput('inp-Hkv', 1);
H.fireInput('inp-dk', 256);
H.fireInput('inp-dv', 256);
H.fireInput('inp-cp', 8);
var recNonVram = App.getState().lastResult.inference_parallel.recommended_strategy.active;
var parBannerNonVram = elements.get('parallel-verdict-banner').innerHTML;
assert(recNonVram.feasible === false && recNonVram.min_cp_needed === null && Array.isArray(recNonVram.fail_reasons) && recNonVram.fail_reasons.length > 0, 'Non-VRAM all-fail exposes non-empty fail_reasons and min_cp_needed=null');
assert(parBannerNonVram.indexOf('\u65e0\u53ef\u884c\u5e76\u884c\u65b9\u6848') >= 0 && parBannerNonVram.indexOf('null') < 0 && parBannerNonVram.indexOf('\u663e\u5b58\u8d85\u9650') < 0, 'Tab 5 banner displays non-VRAM fail_reasons cleanly without null or false VRAM error');

// 3j. 22-combo (11 arch x {H800, Ascend 950DT}) full DOM render sweep: zero NaN/undefined leaks
var domLeakErr = '';
['h800_sxm', 'ascend_950dt'].forEach(function (hwId) {
  App.selectHardware(hwId, true);
  PRESETS.ARCH_PRESETS.forEach(function (ap) {
    App.loadArchPreset(ap.id, true);
    H.flushTimers();
    elements.forEach(function (el, id) {
      var txt = el.textContent || '';
      if (/\bNaN\b/.test(txt) || /\bundefined\b/.test(txt)) {
        if (!domLeakErr) domLeakErr = '#' + id + ' on ' + ap.id + '@' + hwId + ': ' + txt.slice(0, 80);
      }
    });
  });
});
assert(!domLeakErr, '22-combo full UI DOM sweep has zero NaN/undefined leaks' + (domLeakErr ? (' -> ' + domLeakErr) : ''));

// ============================================================================
// Section 4: js/charts.js SVG Well-Formedness & Exact Readouts
// ============================================================================
section('4. js/charts.js SVG XML Well-Formedness & Exact Readouts');

var H800 = PRESETS.getHardwareById('h800_sxm');
var H20 = PRESETS.getHardwareById('h20_sxm');
var A950 = PRESETS.getHardwareById('ascend_950dt');
var L40S = PRESETS.getHardwareById('l40s_pcie');
var msa2Cfg = PRESETS.getArchById('msa2').config;

function renderAndCheckSvg(label, fn) {
  var box = H.makeBox();
  fn(box);
  var check = validateSvgXml(box.innerHTML);
  assert(check.ok, 'SVG XML valid & clean [' + label + ']' + (check.ok ? '' : (' -> ' + check.error)));
  return box.innerHTML;
}

// 4a. All 7 renderers across 6 representative architectures (6 x 10 = 60 SVGs)
var chartArchIds = ['msa2', 'csa2', 'mla_v3', 'dsa_v32', 'swa_hybrid', 'v4_hca'];
var svgBulkTotal = 0;
var svgBulkOk = 0;
var svgBulkErr = '';
chartArchIds.forEach(function (aid) {
  var cfg = PRESETS.getArchById(aid).config;
  var r = Engine.computeAll(cfg, H800);
  var hwMat = Engine.compareHardwareMatrix(r.cfg, PRESETS.HARDWARE_PRESETS);
  var travSwp = Engine.sweepTraversalG(r.cfg, H800);
  var ctxSwp = Engine.sweepContext(r.cfg, H800);
  var parSwp = Engine.sweepParallelContext(r.cfg, H800);
  var calls = [
    ['roofline', function (b) { Charts.renderRoofline(b, r, hwMat, null); }],
    ['walls_smem', function (b) { Charts.renderWallsSmem(b, r, null); }],
    ['tile_ssd', function (b) { Charts.renderTileSsd(b, r, null); }],
    ['bwd_xover', function (b) { Charts.renderBwdCrossover(b, r, travSwp, null); }],
    ['scaling', function (b) { Charts.renderScaling(b, ctxSwp, r, null); }],
    ['env_dual', function (b) { Charts.renderHardwareEnvelope(b, r, hwMat, 'dual', null); }],
    ['env_mgpu', function (b) { Charts.renderHardwareEnvelope(b, r, hwMat, 'multi_gpu', null); }],
    ['env_poly', function (b) { Charts.renderHardwareEnvelope(b, r, hwMat, 'polytope_2d', null); }],
    ['par_dec', function (b) { Charts.renderParallelScaling(b, r, parSwp, 'decode', null); }],
    ['par_pre', function (b) { Charts.renderParallelScaling(b, r, parSwp, 'prefill', null); }]
  ];
  calls.forEach(function (entry) {
    svgBulkTotal++;
    var box = H.makeBox();
    entry[1](box);
    var res = validateSvgXml(box.innerHTML);
    if (res.ok) svgBulkOk++;
    else if (!svgBulkErr) svgBulkErr = aid + '/' + entry[0] + ': ' + res.error;
  });
});
assert(svgBulkOk === svgBulkTotal && svgBulkTotal === 60, 'All 7 chart renderers across 6 archs valid XML & clean (' + svgBulkOk + '/' + svgBulkTotal + ')' + (svgBulkErr ? (' -> ' + svgBulkErr) : ''));

// 4b. Exact Chart Readout Assertions (Sec 8.2)
// H20 B=8 Indep-K 16/128 (12.5%) vs Shared-K 128/128 (100.0%)
var rH20Indep = Engine.computeAll(Object.assign({}, msa2Cfg, { B: 8, shared_prefix_k: false }), H20);
var svgH20Indep = renderAndCheckSvg('H20 B=8 Indep-K TileSsd', function (b) { Charts.renderTileSsd(b, rH20Indep, null); });
assert(svgH20Indep.indexOf('\u72ec\u7acbK') >= 0 && svgH20Indep.indexOf('16/128') >= 0 && svgH20Indep.indexOf('12.5%') >= 0, 'renderTileSsd H20 B=8 Indep-K shows 16/128 (12.5%) with 独立K label');

var rH20Shared = Engine.computeAll(Object.assign({}, msa2Cfg, { B: 8, shared_prefix_k: true }), H20);
var svgH20Shared = renderAndCheckSvg('H20 B=8 Shared-K TileSsd', function (b) { Charts.renderTileSsd(b, rH20Shared, null); });
assert(svgH20Shared.indexOf('128/128') >= 0 && svgH20Shared.indexOf('100.0%') >= 0 && svgH20Shared.indexOf('\u5171\u4eab') >= 0, 'renderTileSsd H20 B=8 Shared-K shows 128/128 (100.0%)');

// G=160 C3 multiple 4 hint
var rG160 = Engine.computeAll(Object.assign({}, msa2Cfg, { H_q: 160, H_kv: 1 }), H800);
var svgG160 = renderAndCheckSvg('G=160 C3 TileSsd', function (b) { Charts.renderTileSsd(b, rG160, null); });
assert(svgG160.indexOf('\u4e3a 4 \u7684\u6574\u500d\u6570') >= 0, 'renderTileSsd G=160 C3 hint reports multiple of 4');

// Ascend 950DT g_min_ridge = ceil(78.25) = 79 (not 78) & zero TMA bar in WallsSmem
var rA950 = Engine.computeAll(msa2Cfg, A950);
var hwMatA950 = Engine.compareHardwareMatrix(rA950.cfg, PRESETS.HARDWARE_PRESETS);
var svgA950Poly = renderAndCheckSvg('Ascend 950DT Polytope', function (b) { Charts.renderHardwareEnvelope(b, rA950, hwMatA950, 'polytope_2d', null); });
assert((svgA950Poly.indexOf('G \u2265 79') >= 0 || svgA950Poly.indexOf('G &gt;= 79') >= 0) && svgA950Poly.indexOf('G \u2265 78') < 0 && svgA950Poly.indexOf('G &gt;= 78') < 0, 'renderHardwareEnvelope Ascend 950DT renders ceil G >= 79 (not 78)');

var svgA950Smem = renderAndCheckSvg('Ascend 950DT WallsSmem', function (b) { Charts.renderWallsSmem(b, rA950, null); });
assert(svgA950Smem.indexOf('0 KiB (\u65e0\u786c\u4ef6 TMA \u5355\u5143)') >= 0 && svgA950Smem.indexOf('+64K TMA') < 0 && svgA950Smem.indexOf('Fake Accumulator') < 0, 'renderWallsSmem Ascend 950DT omits TMA hatched bar & Fake-Acc warning');

// H800 N=1024 k=8 q=3 -> 无有限解 (no fake 100) & g_min_mma = 128 的整倍数 (1-Tile G>=43)
var rH800Inf = Engine.computeAll(Object.assign({}, msa2Cfg, { N: 1024, k: 8, N_q: 3 }), H800);
var hwMatInf = Engine.compareHardwareMatrix(rH800Inf.cfg, PRESETS.HARDWARE_PRESETS);
var svgH800Poly = renderAndCheckSvg('H800 N=1024 k=8 q=3 Polytope', function (b) { Charts.renderHardwareEnvelope(b, rH800Inf, hwMatInf, 'polytope_2d', null); });
assert(svgH800Poly.indexOf('\u65e0\u6709\u9650\u89e3') >= 0 && svgH800Poly.indexOf('G &gt;= 100') < 0, 'renderHardwareEnvelope H800 N=1024 k=8 renders 无有限解 (never fake 100)');
assert(svgH800Poly.indexOf('128 \u7684\u6574\u500d\u6570') >= 0 && svgH800Poly.indexOf('43') >= 0, 'renderHardwareEnvelope q=3 renders 128 的整倍数 and 1-Tile G>=43');

// H800 budget=128 -> renderScaling shows explicit 85% policy cap line (68.0 GiB)
var rBud128 = Engine.computeAll(Object.assign({}, msa2Cfg, { vram_kv_budget_gib: 128 }), H800);
var swpBud128 = Engine.sweepContext(rBud128.cfg, H800);
var svgBud128 = renderAndCheckSvg('H800 budget=128 Scaling', function (b) { Charts.renderScaling(b, swpBud128, rBud128, null); });
assert(svgBud128.indexOf('85% \u7b56\u7565\u4e0a\u9650 68.0 GiB') >= 0, 'renderScaling draws explicit 85% 策略上限 68.0 GiB line when budget=128');

// msa2 H_q=8 -> renderBwdCrossover labels O_buf as counterfactual
var rBwdCf = Engine.computeAll(Object.assign({}, msa2Cfg, { H_q: 8 }), H800);
var swpTravCf = Engine.sweepTraversalG(rBwdCf.cfg, H800);
var svgBwdCf = renderAndCheckSvg('msa2 H_q=8 BwdCrossover', function (b) { Charts.renderBwdCrossover(b, rBwdCf, swpTravCf, null); });
assert(svgBwdCf.indexOf('\u53cd\u4e8b\u5b9e') >= 0, 'renderBwdCrossover labels O_buf as counterfactual when o_buf_is_counterfactual=true');

// Hybrid SWA multi-interval n_breakeven (swa_layer_ratio=0.95 B=8 CP=8 -> [[2643,19815],[59908,Inf]])
var swaHybCfg = PRESETS.getArchById('swa_hybrid').config;
var rSwaMulti = Engine.computeAll(Object.assign({}, swaHybCfg, { swa_layer_ratio: 0.95, B: 8, cp_size: 8 }), H800);
var pSwpSwaMulti = Engine.sweepParallelContext(rSwaMulti.cfg, H800);
var svgSwaMulti = renderAndCheckSvg('Hybrid SWA 0.95 Multi-Interval Parallel', function (b) { Charts.renderParallelScaling(b, rSwaMulti, pSwpSwaMulti, 'decode', null); });
assert(rSwaMulti.inference_parallel.active.n_breakeven_intervals.length === 2, 'Hybrid SWA 0.95 B=8 CP=8 produces 2 disjoint n_breakeven intervals');
assert((svgSwaMulti.indexOf('2,643') >= 0 || svgSwaMulti.indexOf('2.6K') >= 0) && (svgSwaMulti.indexOf('19,815') >= 0 || svgSwaMulti.indexOf('19.8K') >= 0) && (svgSwaMulti.indexOf('59,908') >= 0 || svgSwaMulti.indexOf('59.9K') >= 0), 'renderParallelScaling formats all Hybrid SWA multi-interval endpoints (2,643 / 19,815 / 59,908)');

// Pure SWA L40S B=32 multi-interval Prefill n_hide ([[28257,32759],[36969,Inf]]) -> binary K: 27.6K, 32.0K, 36.1K
var rPureSwaL40 = Engine.computeAll(Object.assign({}, swaHybCfg, { swa_layer_ratio: 1.0, swa_window: 4096, B: 32, cp_size: 8 }), L40S);
var pSwpL40 = Engine.sweepParallelContext(rPureSwaL40.cfg, L40S);
var svgPureSwaPre = renderAndCheckSvg('Pure SWA L40S Multi-Interval Prefill', function (b) { Charts.renderParallelScaling(b, rPureSwaL40, pSwpL40, 'prefill', null); });
assert(
  (svgPureSwaPre.indexOf('27.6K') >= 0 && svgPureSwaPre.indexOf('32.0K') >= 0 && svgPureSwaPre.indexOf('36.1K') >= 0) &&
  (svgPureSwaPre.indexOf('28,257') >= 0 && svgPureSwaPre.indexOf('32,759') >= 0 && svgPureSwaPre.indexOf('36,969') >= 0),
  'renderParallelScaling prefill renders exact binary-K (27.6K/32.0K/36.1K) & integer (28,257/32,759/36,969) Pure SWA L40S intervals'
);

// Prime pRef=5 omits hybrid_tpxcp bar cleanly
var rPrime5 = Engine.computeAll(Object.assign({}, msa2Cfg, { cp_size: 5 }), H800);
var pSwpP5 = Engine.sweepParallelContext(rPrime5.cfg, H800);
var svgPrime5 = renderAndCheckSvg('Prime pRef=5 Parallel', function (b) { Charts.renderParallelScaling(b, rPrime5, pSwpP5, 'decode', null); });
var hasHybRow5 = rPrime5.inference_parallel.strategy_matrix.some(function (row) { return row.id === 'hybrid_tpxcp'; });
assert(!hasHybRow5 && !/Hybrid|TP\d+xCP\d+/.test(svgPrime5), 'Prime pRef=5 omits hybrid_tpxcp from both strategy_matrix and renderParallelScaling SVG');

// msa2 B=8 CP=8 shows LA critical-path speedup alongside serial speedup in Parallel chart
var rLaChart = Engine.computeAll(Object.assign({}, msa2Cfg, { B: 8, cp_size: 8 }), H800);
var pSwpLaChart = Engine.sweepParallelContext(rLaChart.cfg, H800);
var svgLaChart = renderAndCheckSvg('msa2 B=8 CP=8 Parallel LA', function (b) { Charts.renderParallelScaling(b, rLaChart, pSwpLaChart, 'decode', null); });
assert(svgLaChart.indexOf('0.24x') >= 0 && svgLaChart.indexOf('2.36x') >= 0, 'renderParallelScaling displays both LA critical-path (0.24x) and serial (2.36x) Decode speedups');

// ============================================================================
// Section 5: Strict Local KaTeX Validation (index.html + Dynamic Formula Strips)
// ============================================================================
section('5. Strict Local KaTeX Validation (strict: true, throwOnError: true)');

// 5a. All 85 static data-latex spans in index.html
var latexRe = /data-latex="([^"]+)"/g;
var lm;
var staticTexTotal = 0;
var staticTexFail = 0;
var staticTexErr = '';
while ((lm = latexRe.exec(H.htmlSrc)) !== null) {
  staticTexTotal++;
  var rawTex = lm[1]
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"');
  try {
    var outHtml = H.ctx.katex.renderToString(rawTex, { displayMode: false, throwOnError: true, strict: true });
    if (!outHtml || outHtml.indexOf('katex') < 0) throw new Error('No katex output');
  } catch (err) {
    staticTexFail++;
    if (!staticTexErr) staticTexErr = rawTex + ' -> ' + err.message;
  }
}
assert(staticTexTotal >= 85 && staticTexFail === 0, 'All ' + staticTexTotal + ' static data-latex spans in index.html pass strict KaTeX (' + staticTexFail + ' failures' + (staticTexErr ? (': ' + staticTexErr) : '') + ')');

// 5b. All 6 dynamic #formula-strip-* updates across 20 representative + edge configs
var stripIds = [
  'formula-strip-bwd-ratio', 'formula-strip-bwd-gemm',
  'formula-strip-scaling-cap', 'formula-strip-scaling-idx',
  'formula-strip-parallel-dup', 'formula-strip-parallel-hide'
];
var stripConfigs = PRESETS.ARCH_PRESETS.map(function (p) { return { name: 'preset:' + p.id, cfg: p.config }; }).concat([
  { name: 'fp8_bwd_shared', cfg: Object.assign({}, msa2Cfg, { bwd_prec: 'FP8', recompute_p: false }) },
  { name: 'fp32_bwd_sep', cfg: Object.assign({}, PRESETS.getArchById('msa_v1').config, { bwd_prec: 'FP32', recompute_p: false }) },
  { name: 'dense_mha', cfg: PRESETS.getArchById('mha_baseline').config },
  { name: 'pure_swa', cfg: Object.assign({}, swaHybCfg, { swa_layer_ratio: 1.0 }) },
  { name: 'sparse_idx_off', cfg: Object.assign({}, msa2Cfg, { indexer_enabled: false, H_I: 0 }) },
  { name: 'sparse_hsi_non_topo', cfg: Object.assign({}, msa2Cfg, { hsi_pool: 16384, packed_32bit_topk: true }) },
  { name: 'sparse_no_pack32', cfg: Object.assign({}, PRESETS.getArchById('dsa_v32').config, { packed_32bit_topk: false }) },
  { name: 'csa2_hsi0', cfg: Object.assign({}, PRESETS.getArchById('csa2').config, { hsi_pool: 0 }) },
  { name: 'csa2_dense', cfg: Object.assign({}, PRESETS.getArchById('csa2').config, { sparse_enabled: false }) }
]);

var dynChecks = 0;
var dynFails = 0;
var dynErr = '';
var uniqueFormulas = new Set();
stripConfigs.forEach(function (tc) {
  var res = Engine.computeAll(tc.cfg, H800);
  App.renderFormulaStrips(res);
  stripIds.forEach(function (sid) {
    dynChecks++;
    var el = elements.get(sid);
    var tex = el ? el.getAttribute('data-latex') : '';
    try {
      if (!tex) throw new Error('Empty data-latex');
      var out = H.ctx.katex.renderToString(tex, { displayMode: false, throwOnError: true, strict: true });
      if (out.indexOf('katex') < 0 || el.innerHTML.indexOf('katex') < 0) throw new Error('DOM missing KaTeX output');
      uniqueFormulas.add(sid + '::' + tex);
    } catch (err) {
      dynFails++;
      if (!dynErr) dynErr = tc.name + '/' + sid + ': ' + tex + ' -> ' + err.message;
    }
  });
});
assert(dynFails === 0 && dynChecks === stripConfigs.length * 6, 'All ' + dynChecks + ' dynamic #formula-strip-* updates (' + uniqueFormulas.size + ' unique formulas) pass strict KaTeX' + (dynErr ? (' -> ' + dynErr) : ''));

// Verify key dynamic branch accuracy
App.renderFormulaStrips(Engine.computeAll(Object.assign({}, msa2Cfg, { bwd_prec: 'FP8', recompute_p: false }), H800));
assert(elements.get('formula-strip-bwd-ratio').getAttribute('data-latex').indexOf('9 d_k') >= 0, 'Dynamic Bwd strip updates to FP8 factor 9');
assert(elements.get('formula-strip-bwd-gemm').getAttribute('data-latex').indexOf('4\\text{-}GEMM') >= 0, 'Dynamic Bwd GEMM strip switches to 4-GEMM when recompute_p=false');

App.renderFormulaStrips(Engine.computeAll(Object.assign({}, PRESETS.getArchById('msa_v1').config, { bwd_prec: 'FP8' }), H800));
assert(elements.get('formula-strip-bwd-ratio').getAttribute('data-latex').indexOf('9(d_k + d_v)') >= 0, 'Dynamic Bwd strip updates to Sep-KV FP8 factor 9');
App.renderFormulaStrips(Engine.computeAll(Object.assign({}, PRESETS.getArchById('msa_v1').config, { bwd_prec: 'BF16' }), H800));
assert(elements.get('formula-strip-bwd-ratio').getAttribute('data-latex').indexOf('5(d_k + d_v)') >= 0, 'Dynamic Bwd strip updates to Sep-KV BF16 factor 5');

App.renderFormulaStrips(Engine.computeAll(Object.assign({}, PRESETS.getArchById('csa2').config, { hsi_pool: 0 }), H800));
assert(elements.get('formula-strip-scaling-idx').getAttribute('data-latex').indexOf('P_{\\mathrm{HSI}}') < 0, 'Dynamic Scaling strip removes min(N, P_HSI) when hsi_pool=0');

App.renderFormulaStrips(Engine.computeAll(swaHybCfg, H800));
assert(elements.get('formula-strip-parallel-hide').getAttribute('data-latex').indexOf('\\min_{j}') >= 0, 'Dynamic Parallel strip switches to multi-branch min_j(c_j/d_j) for Hybrid SWA');

// ============================================================================
// Section 6: Wave 7 (review3.md) UI, Tables, Topology & Charts Regressions
// ============================================================================
section('6. Wave 7 (review3.md) UI, Tables, Topology & Charts Regressions');

function countRows(tbodyEl) {
  if (!tbodyEl || !tbodyEl.innerHTML) return 0;
  return (tbodyEl.innerHTML.match(/<tr\b/g) || []).length;
}

function reloadViaHash(cfgObj) {
  H.ctx.location.hash = '#cfg=' + App.encodeHashPayload({ p: 'custom', h: 'h800_sxm', c: cfgObj });
  var ok = App.tryLoadFromHash();
  App.recalculate();
  H.flushTimers();
  return ok;
}

// 6a. Sec 8(4): All 5 real tables actually render non-zero <tr> rows
App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa2', true);
H.flushTimers();
var expectedHwCount = PRESETS.HARDWARE_PRESETS.filter(function (h) { return !h.is_custom; }).length;
var matRowsCnt = countRows(H.doc.querySelector('#hw-matrix-table tbody'));
var fwdRowsCnt = countRows(H.doc.querySelector('#fwd-metrics-table tbody'));
var bwdRowsCnt = countRows(H.doc.querySelector('#bwd-detail-table tbody'));
var envRowsCnt = countRows(H.doc.querySelector('#hw-envelope-table tbody'));
var parRowsCnt = countRows(H.doc.querySelector('#parallel-strategy-table tbody'));
assert(matRowsCnt === expectedHwCount, '#hw-matrix-table renders all ' + expectedHwCount + ' hardware rows (got ' + matRowsCnt + ')');
assert(fwdRowsCnt === 10, '#fwd-metrics-table renders all 10 forward metrics rows (got ' + fwdRowsCnt + ')');
assert(bwdRowsCnt >= 5 && envRowsCnt >= 8 && parRowsCnt >= 5, 'Remaining 3 tables render non-zero rows (bwd=' + bwdRowsCnt + ', env=' + envRowsCnt + ', par=' + parRowsCnt + ')');
var kpiPassSum = H.kpiSummary('kpi-constraints-pass');
assert(/\d+\s*\/\s*7/.test(kpiPassSum.val), '#kpi-constraints-pass renders X / 7 summary (' + kpiPassSum.val + ')');

// 6b. Sec 2.2(1): Persistent #topology-override-notice survives URL hash & JSON reload
App.selectHardware('h800_sxm', true);
App.loadArchPreset('csa2', true);
H.flushTimers();
assert(elements.get('topology-override-notice').hidden === true, 'Default CSA2 hides #topology-override-notice');
var csaGoodCfg = JSON.parse(JSON.stringify(App.getState().lastResult.cfg));
H.fireInput('inp-hsi-pool', 8192);
H.fireInput('inp-L', 41);
H.fireInput('inp-L', 40);
assert(elements.get('topology-override-notice').hidden === false && !elements.get('topology-override-notice').classList.contains('hidden'), 'CSA2 8K + L=41->40 unhides #topology-override-notice');
var degradedCfgCopy = JSON.parse(JSON.stringify(App.getState().lastResult.cfg));
assert(reloadViaHash(degradedCfgCopy) === true, 'Degraded CSA2 (L=40, layer_topology=null) reloads via URL hash');
var noticeAfterReload = elements.get('topology-override-notice');
var rAfterReload = App.getState().lastResult;
assert(rAfterReload.meta.L_global_dec === 20 && rAfterReload.meta.topology_degraded === true, 'Reloaded degraded CSA2 keeps L_global_dec=20 & flags meta.topology_degraded=true');
assert(noticeAfterReload.hidden === false && !noticeAfterReload.classList.contains('hidden') && noticeAfterReload.textContent.indexOf('20L') >= 0, 'Sec 2.2(1): #topology-override-notice persists after URL hash reload & reports effective 20L');

// 6c. Sec 2.2(2): Malformed layer_topology (popped decoder group & kv_sources=0) vs valid subset decode_stages:['decoder']
var poppedTopoCfg = JSON.parse(JSON.stringify(csaGoodCfg));
poppedTopoCfg.layer_topology.groups.pop();
var hydPopped = App.hydrateExternalConfig(poppedTopoCfg);
assert(hydPopped.topologyValidation && hydPopped.topologyValidation.valid === false, 'hydrateExternalConfig flags popped decoder group as invalid');
reloadViaHash(poppedTopoCfg);
var rPopped = App.getState().lastResult;
var noticePopped = elements.get('topology-override-notice');
assert(rPopped.meta.topology_validation && rPopped.meta.topology_validation.valid === false, 'computeAll reports topology_validation.valid=false on popped decoder group');
assert(noticePopped.hidden === false && noticePopped.classList.contains('status-fail') && noticePopped.textContent.indexOf('layer_topology') >= 0, 'Sec 2.2(2): popped decoder group surfaces status-fail field path in #topology-override-notice');

var zeroSrcCfg = JSON.parse(JSON.stringify(csaGoodCfg));
zeroSrcCfg.layer_topology.groups[2].kv_sources = 0;
reloadViaHash(zeroSrcCfg);
var rZeroSrc = App.getState().lastResult;
var noticeZeroSrc = elements.get('topology-override-notice');
assert(rZeroSrc.meta.topology_validation && rZeroSrc.meta.topology_validation.valid === false, 'computeAll reports topology_validation.valid=false on decoder kv_sources=0');
assert(noticeZeroSrc.hidden === false && noticeZeroSrc.classList.contains('status-fail') && noticeZeroSrc.textContent.indexOf('kv_sources') >= 0, 'Sec 2.2(2): decoder kv_sources=0 surfaces kv_sources path in #topology-override-notice');

var validSubsetCfg = JSON.parse(JSON.stringify(csaGoodCfg));
validSubsetCfg.layer_topology.decode_stages = ['decoder'];
reloadViaHash(validSubsetCfg);
var rSubset = App.getState().lastResult;
var noticeSubset = elements.get('topology-override-notice');
assert(rSubset.meta.topology_validation && rSubset.meta.topology_validation.valid === true && rSubset.meta.topology_validation.is_partial_stage_eval === true, 'Valid decode_stages=[decoder] subset passes topology_validation with is_partial_stage_eval=true');
assert(!noticeSubset.classList.contains('status-fail'), 'Valid decode_stages=[decoder] subset does not render status-fail');
H.ctx.location.hash = '';

// 6d. Sec 2.3(3): Explicit layer_topology.hsi_block_size=16 preserved across inp-k 64->32->64 & packed_32bit scopes
App.selectHardware('h800_sxm', true);
var customBlkCfg = JSON.parse(JSON.stringify(csaGoodCfg));
customBlkCfg.layer_topology.hsi_block_size = 16;
App.applyConfigToForm(customBlkCfg);
App.recalculate();
H.flushTimers();
assert(App.getState().lastResult.indexer.full_scan_bits_needed === 16, 'Explicit hsi_block_size=16 yields 16-bit full-scan block IDs before inp-k edit');
H.fireInput('inp-k', 32);
H.fireInput('inp-k', 64);
var rAfterK = App.getState().lastResult;
assert(rAfterK.cfg.layer_topology.hsi_block_size === 16 && rAfterK.meta.topo_hsi_block_size === 16 && rAfterK.indexer.full_scan_bits_needed === 16, 'Sec 2.3(3): editing inp-k 64->32->64 preserves explicit hsi_block_size=16 & 16-bit Full IDs');

var packedCsaCfg = Object.assign({}, JSON.parse(JSON.stringify(csaGoodCfg)), { k: 256, packed_32bit_topk: true });
App.applyConfigToForm(packedCsaCfg);
App.recalculate();
H.flushTimers();
var rPackedCsa = App.getState().lastResult;
assert(rPackedCsa.indexer.packed_32bit_hsi_ok === true && rPackedCsa.indexer.packed_32bit_full_ok === false && rPackedCsa.indexer.packed_32bit_ok === false, 'CSA2 k=256 packed_32bit_topk=true separates HSI OK (11-bit) vs Full FAIL (17-bit)');
var diagPackedCsa = elements.get('indexer-diagnostics').innerHTML;
assert(diagPackedCsa.indexOf('status-fail') >= 0 && diagPackedCsa.indexOf('17-bit') >= 0 && diagPackedCsa.indexOf('20-bit') >= 0, 'Tab 4 Card 1 reports Full 17-bit overflow, HSI 11-bit & global 20-bit pos scopes');

// 6e. Sec 4.2: renderHardwareEnvelope uses active TPxCP joint zero-stall & usable bounds
var rEnvCp8a = Engine.computeAll(Object.assign({}, msa2Cfg, { N: 65536, B: 1, cp_size: 8, lookahead_layers: 1, moe_window_us: 170 }), H800);
var svgEnvCp8a = renderAndCheckSvg('Envelope CP8 64K m1 W170', function (b) { Charts.renderHardwareEnvelope(b, rEnvCp8a, [], 'polytope_2d', null); });
assert(rEnvCp8a.hw_envelope.operating_bounds.b_max_usable_active === 208 && rEnvCp8a.hw_envelope.operating_bounds.b_max_joint_zero_stall_active === 0, 'Envelope CP8 64K m1 W170 exposes active usable=208, joint=0');
assert(svgEnvCp8a.indexOf('208') >= 0 && (svgEnvCp8a.indexOf('B=0') >= 0 || svgEnvCp8a.indexOf('0') >= 0), 'Sec 4.2: renderHardwareEnvelope displays active CP8 bounds (208 / 0) for 64K m1 W170');

var rEnvCp8b = Engine.computeAll(Object.assign({}, msa2Cfg, { N: 1048576, B: 4, cp_size: 8, lookahead_layers: 2, moe_window_us: 100 }), H800);
var svgEnvCp8b = renderAndCheckSvg('Envelope CP8 1M m2 W100', function (b) { Charts.renderHardwareEnvelope(b, rEnvCp8b, [], 'polytope_2d', null); });
assert(rEnvCp8b.hw_envelope.operating_bounds.b_max_usable_active === 57 && rEnvCp8b.hw_envelope.operating_bounds.b_max_joint_zero_stall_active === 11, 'Envelope CP8 1M m2 W100 exposes active usable=57, joint=11');
assert(svgEnvCp8b.indexOf('57') >= 0 && svgEnvCp8b.indexOf('11') >= 0, 'Sec 4.2: renderHardwareEnvelope displays active CP8 bounds (57 / 11) for 1M m2 W100');

// 6f. Sec 5.2(1): C1 FAIL never shows positive headroom; card & modal show both budget & 85% policy lines
App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa2', true);
H.flushTimers();
H.fireInput('inp-kv-budget', 128);
H.fireInput('inp-B', 31);
var rC1Fail = App.getState().lastResult;
var c1Fail = rC1Fail.constraints_check[0];
assert(c1Fail.status === 'fail' && c1Fail.headroom_pct < 0 && c1Fail.util_pct > 100 && Math.abs(c1Fail.limit - 68) < 1e-6, 'Sec 5.2(1): H800 B=31 U=128 C1 FAIL uses effective limit 68 GiB with negative headroom_pct & util>100%');
var cGridHtml = elements.get('constraints-grid').innerHTML;
assert(cGridHtml.indexOf('128.0') >= 0 && cGridHtml.indexOf('68.0') >= 0 && cGridHtml.indexOf('+59.46') < 0, 'C1 card shows both 128.0 budget & 68.0 85% policy lines without false +59.46 GiB positive headroom');
App.openConstraintModal('c1_vram');
var modalHtml = elements.get('modal-constraint-body').innerHTML;
assert(modalHtml.indexOf('128.0') >= 0 && modalHtml.indexOf('68.0') >= 0 && modalHtml.indexOf('85%') >= 0, 'C1 detail modal shows effective limit alongside both 128.0 budget & 68.0 85% policy lines');
App.closeConstraintModal();

// 6g. Sec 5.2(2): Zero false-green HBM Resident on C1 FAIL (renderTileSsd, sidebar card, KPI, Tab 4 Card 7)
App.selectHardware('h800_sxm', true);
App.loadArchPreset('mha_64', true);
H.flushTimers();
var rMhaFail = App.getState().lastResult;
var svgTileMha = renderAndCheckSvg('TileSsd mha_64 FAIL', function (b) { Charts.renderTileSsd(b, rMhaFail, null); });
assert(svgTileMha.indexOf('\u53ef\u5168 HBM \u9a7b\u7559') < 0 && svgTileMha.indexOf('HBM Resident') < 0, 'Sec 5.2(2): renderTileSsd does not claim mha_64 (1920 GiB FAIL) fits in HBM');
assert(elements.get('ssd-residency-card').innerHTML.indexOf('status-fail') >= 0 && H.kpiSummary('kpi-ssd-raf').badgeClass.indexOf('status-fail') >= 0, 'mha_64 FAIL marks sidebar SSD card & kpi-ssd-raf as status-fail');

App.loadArchPreset('csa2', true);
H.flushTimers();
H.fireInput('inp-B', 128);
var rCsa128Fail = App.getState().lastResult;
var svgTileCsa128 = renderAndCheckSvg('TileSsd csa2 B=128 FAIL', function (b) { Charts.renderTileSsd(b, rCsa128Fail, null); });
assert(svgTileCsa128.indexOf('HBM Resident') < 0 && svgTileCsa128.indexOf('\u5168 HBM \u9a7b\u7559\u65e0\u9700 SSD \u5378\u8f7d') < 0, 'Sec 5.2(2): renderTileSsd does not show green HBM Resident (<1KB) on csa2 B=128 (111.57 GiB FAIL)');
assert(elements.get('ssd-residency-card').innerHTML.indexOf('status-fail') >= 0 && H.kpiSummary('kpi-ssd-raf').badgeClass.indexOf('status-fail') >= 0, 'csa2 B=128 FAIL marks sidebar SSD card & kpi-ssd-raf as status-fail');

// Policy-cap FAIL under high budget (U=128, ssd_offload=false, KV=72.78 GiB > 68 GiB policy)
App.loadArchPreset('msa2', true);
H.flushTimers();
H.fireInput('inp-ssd-offload', false);
H.fireInput('inp-kv-budget', 128);
H.fireInput('inp-B', 4);
assert(elements.get('ssd-residency-card').innerHTML.indexOf('status-fail') >= 0 && H.kpiSummary('kpi-ssd-raf').badgeClass.indexOf('status-fail') >= 0, 'Policy-cap FAIL with U=128 (72.78 > 68 GiB) flags status-fail in sidebar card & kpi-ssd-raf (no false green)');
assert(elements.get('indexer-diagnostics').innerHTML.indexOf('\u4f4d\u4e8e HBM \u9884\u7b97\u5899\u5185') < 0, 'Tab 4 Card 7 never claims policy-cap FAIL fits inside HBM budget wall');

// 6h. Sec 5.2(3): Tab 6 Matrix, A/B Compare & #ssd-residency-card sync to active CP=8 layout
App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa2', true);
H.flushTimers();
H.fireInput('inp-kv-budget', 128);
H.fireInput('inp-B', 32);
// Freeze Snapshot A at single-GPU 1x1
elements.get('btn-snapshot').dispatchEvent({ type: 'click', bubbles: false });
H.fireInput('inp-cp', 8);
var matTbodyHtml = H.doc.querySelector('#hw-matrix-table tbody').innerHTML;
var h800RowMatch = matTbodyHtml.match(/<tr[^>]*data-hw-id="h800_sxm"[^>]*>[\s\S]*?<\/tr>/);
assert(Boolean(h800RowMatch) && h800RowMatch[0].indexOf('246') >= 0 && h800RowMatch[0].indexOf('8.84') >= 0, 'Sec 5.2(3): #hw-matrix-table H800 row shows active CP=8 B_max=246 & 8.84G/卡 matching C1');
var ssdCardCp8Text = elements.get('ssd-residency-card').textContent;
assert(
  ssdCardCp8Text.indexOf('8.84') >= 0 && ssdCardCp8Text.indexOf('72.78') >= 0 &&
  ssdCardCp8Text.indexOf('246') >= 0 && ssdCardCp8Text.indexOf('82.6') >= 0 &&
  ssdCardCp8Text.indexOf('DMA 2.6') >= 0 && ssdCardCp8Text.indexOf('8.58 MB/step/\u5361') >= 0 &&
  ssdCardCp8Text.indexOf('68.65') < 0 && ssdCardCp8Text.indexOf('100.8') < 0,
  'Sec 5.2(3): #ssd-residency-card displays per-GPU CP=8 HBM 8.84 / logical 72.78 GiB, Fetch 82.6 us/L (DMA 2.6) & 8.58 MB/step/卡'
);
var kpiKvCp8 = H.kpiSummary('kpi-kv-mem');
assert(kpiKvCp8.sub.indexOf('66.00G') >= 0 && kpiKvCp8.sub.indexOf('63.94G') >= 0 && kpiKvCp8.sub.indexOf('528.00G') < 0, 'Sec 5.2(3): #kpi-kv-mem uses per-GPU SSD backing 66.00G / cold 63.94G matching 8.84 GiB HBM/卡');
var kpiRafCp8 = H.kpiSummary('kpi-ssd-raf');
assert(kpiRafCp8.sub.indexOf('8.58 MB/step/\u5361') >= 0 && kpiRafCp8.sub.indexOf('82.6') >= 0 && kpiRafCp8.sub.indexOf('68.65') < 0, 'Sec 5.2(3): #kpi-ssd-raf uses active per-GPU 8.58 MB/step/卡 & Fetch 82.6 us/L');
var tab4Cp8Text = elements.get('indexer-diagnostics').textContent;
assert(tab4Cp8Text.indexOf('72.78') >= 0 && tab4Cp8Text.indexOf('8.58 MB/step/\u5361') >= 0 && tab4Cp8Text.indexOf('82.6') >= 0, 'Sec 5.2(3): Tab 4 Card 7 uses per-GPU CP=8 breakdown, logical 72.78 GiB & 82.6 us/L Fetch');
var abHtmlCp8 = elements.get('ab-compare-container').innerHTML;
assert(abHtmlCp8.indexOf('8.84') >= 0 && abHtmlCp8.indexOf('B=246') >= 0, 'Sec 5.2(3): Tab 6 A/B Compare shows active CP=8 per-GPU 8.84G/卡 & B=246');
elements.get('btn-clear-snapshot').dispatchEvent({ type: 'click', bubbles: false });

// 6h (chart): Sec 5.2(3) renderScaling explicitly labels single-GPU baseline & marks active CP=8 per-GPU KV
var rScaleCp8 = Engine.computeAll(Object.assign({}, msa2Cfg, { B: 32, cp_size: 8, vram_kv_budget_gib: 128 }), H800);
var swpScaleCp8 = Engine.sweepContext(rScaleCp8.cfg, H800);
var svgScaleCp8 = renderAndCheckSvg('Scaling CP8 B32 U128', function (b) { Charts.renderScaling(b, swpScaleCp8, rScaleCp8, null); });
assert(svgScaleCp8.indexOf('8.84') >= 0 && svgScaleCp8.indexOf('1x1') >= 0, 'Sec 5.2(3): renderScaling marks active CP=8 per-GPU 8.84 GiB alongside labeled 1x1 baseline');

// 6i. Sec 7.1: Tab 5 card formats multi-interval n_hide_intervals gap cleanly & packed_32bit two-interval chart renders valid XML
App.selectHardware('l40s_pcie', true);
App.loadArchPreset('swa_hybrid', true);
H.flushTimers();
H.fireInput('inp-swa-ratio', 1.0);
H.fireInput('inp-swa-window', 4096);
H.fireInput('inp-B', 32);
H.fireInput('inp-cp', 8);
var parCardPcieText = elements.get('parallel-card-pcie').textContent;
assert(parCardPcieText.indexOf('27.6K') >= 0 && (parCardPcieText.indexOf('32K') >= 0 || parCardPcieText.indexOf('32.0K') >= 0) && parCardPcieText.indexOf('36.1K') >= 0 && parCardPcieText.indexOf(' U ') >= 0, 'Sec 7.1: Tab 5 card formats full n_hide_intervals gap [27.6K, 32K] U [36.1K, Inf)');
var rDsaPack = Engine.computeAll(Object.assign({}, PRESETS.getArchById('dsa_v32').config, { B: 9, cp_size: 2, packed_32bit_topk: true }), H800);
var pSwpDsaPack = Engine.sweepParallelContext(rDsaPack.cfg, H800);
var svgDsaPack = renderAndCheckSvg('DSA packed_32bit Two-Interval Parallel', function (b) { Charts.renderParallelScaling(b, rDsaPack, pSwpDsaPack, 'decode', null); });
assert(svgDsaPack.indexOf('64,317') >= 0 && svgDsaPack.indexOf('65,536') >= 0 && svgDsaPack.indexOf('66,726') >= 0, 'Sec 7.1: renderParallelScaling renders packed_32bit_topk two-interval gap (64,317 / 65,536 / 66,726)');

// 6j. Sec 8(1): #inp-mode path independence (CSA2->MQA == CSA2->MHA->MQA & CSA2->MSA_v1 == CSA2->MHA->MSA_v1)
App.selectHardware('h800_sxm', true);
App.loadArchPreset('csa2', true);
H.flushTimers();
H.fireInput('inp-mode', 'MQA');
var cfgDirectMqa = Engine.normalizeConfig(App.getState().lastResult.cfg);
App.loadArchPreset('csa2', true);
H.flushTimers();
H.fireInput('inp-mode', 'MHA');
H.fireInput('inp-mode', 'MQA');
var cfgViaMhaMqa = Engine.normalizeConfig(App.getState().lastResult.cfg);
assert(deepEqual(cfgDirectMqa, cfgViaMhaMqa) && cfgDirectMqa.sparse_enabled === false && cfgDirectMqa.indexer_enabled === false, 'Sec 8(1): CSA2->MQA matches CSA2->MHA->MQA identically (sparse=false, indexer=false)');

App.loadArchPreset('csa2', true);
H.flushTimers();
H.fireInput('inp-mode', 'MSA_v1');
var cfgDirectMsa1 = Engine.normalizeConfig(App.getState().lastResult.cfg);
App.loadArchPreset('csa2', true);
H.flushTimers();
H.fireInput('inp-mode', 'MHA');
H.fireInput('inp-mode', 'MSA_v1');
var cfgViaMhaMsa1 = Engine.normalizeConfig(App.getState().lastResult.cfg);
assert(deepEqual(cfgDirectMsa1, cfgViaMhaMsa1) && cfgViaMhaMsa1.H_kv === 4, 'Sec 8(1) bonus: CSA2->MSA_v1 matches CSA2->MHA->MSA_v1 identically (H_kv=4)');

// 6k. Sec 8(2): CSA2 lookahead=1 separates serial full-backbone (92.6 us) vs decoder-only (38.8 us) vs LA increment (3.7 us)
App.selectHardware('h800_sxm', true);
App.loadArchPreset('csa2', true);
H.flushTimers();
H.fireInput('inp-lookahead', 1);
var fwdTblCsaLa1 = H.doc.querySelector('#fwd-metrics-table tbody').textContent;
var tab4CsaLa1 = elements.get('indexer-diagnostics').textContent;
assert(fwdTblCsaLa1.indexOf('92.6') >= 0 && fwdTblCsaLa1.indexOf('38.8') >= 0 && fwdTblCsaLa1.indexOf('3.7') >= 0 && fwdTblCsaLa1.indexOf('89.0') >= 0, 'Sec 8(2): #fwd-metrics-table CSA2 lookahead=1 separates serial 92.6 / dec-only 38.8 / LA 3.7 / hidden 89.0 us');
assert(fwdTblCsaLa1.indexOf('\u5168\u6808 40L 3.7') < 0 && tab4CsaLa1.indexOf('\u5168\u6808 40L 3.7') < 0, 'Sec 8(2): neither Tab 2 nor Tab 4 labels post-LA 3.7 us as full-stack 40L serial sum');
assert(tab4CsaLa1.indexOf('92.6') >= 0 && tab4CsaLa1.indexOf('38.8') >= 0 && tab4CsaLa1.indexOf('89.0') >= 0, 'Sec 8(2): Tab 4 Card 2 separates serial 92.6 us, decoder-only 38.8 us & hidden 89.0 us');

// 6l. Sec 8(3): CSA2 disables #inp-Cidx, omits C_idx in formula strip, and dense strip restricts to global_attn (40/9)
App.selectHardware('h800_sxm', true);
App.loadArchPreset('csa2', true);
H.flushTimers();
assert(elements.get('inp-Cidx').disabled === true && elements.get('hint-Cidx').hidden === false && elements.get('hint-Cidx').textContent.indexOf('\u5c42\u8868') >= 0, 'Sec 8(3): #inp-Cidx is disabled & #hint-Cidx shows layer_topology override while CSA2 topology is active');
var csaCapStrip = elements.get('formula-strip-scaling-cap').getAttribute('data-latex');
assert(csaCapStrip.indexOf('C_{\\mathrm{idx}}') < 0, 'Sec 8(3): CSA2 scaling formula strip omits overridden global C_idx');
H.fireInput('inp-sparse', false);
var csaDenseCapStrip = elements.get('formula-strip-scaling-cap').getAttribute('data-latex');
assert(csaDenseCapStrip.indexOf('\\mathrm{global}') >= 0 && Math.abs(App.getState().lastResult.fwd_prefill.asymptotic_prefill_cap - 40 / 9) < 1e-9, 'Sec 8(3): CSA2 sparse=false formula strip restricts sum to global_attn matching engine 40/9');
H.fireInput('inp-sparse', true);
H.fireInput('inp-L', 41);
assert(elements.get('inp-Cidx').disabled === false && elements.get('hint-Cidx').hidden === true, 'Sec 8(3): #inp-Cidx re-enables & #hint-Cidx hides after structural exit clears layer_topology');

// ============================================================================
// Section 7: Wave 8 (review4.md) UI, Topology, Parallel, SSD, Lookahead & A/B Regressions
// ============================================================================
section('7. Wave 8 (review4.md) UI, Topology, Parallel, SSD, Lookahead & A/B Regressions');

// 7a. Sec 2.1: groups[1]=null no-throw, cross-group incompatible compression rejection & non-deployable UI blocking
App.selectHardware('h800_sxm', true);
App.loadArchPreset('csa2', true);
H.flushTimers();
var csaW8Base = JSON.parse(JSON.stringify(App.getState().lastResult.cfg));

var nullGrpCfg = JSON.parse(JSON.stringify(csaW8Base));
nullGrpCfg.layer_topology.groups[1] = null;
nullGrpCfg.layer_topology.groups[2].kv_sources = 0;
nullGrpCfg.layer_topology.groups[2].kv_source_group = 1;
var nullGrpThrew = false;
var hydNullGrp = null;
try {
  hydNullGrp = App.hydrateExternalConfig(nullGrpCfg);
} catch (eNull) {
  nullGrpThrew = true;
}
assert(!nullGrpThrew && hydNullGrp && hydNullGrp.topologyValidation && hydNullGrp.topologyValidation.valid === false, 'Sec 2.1: groups[1]=null returns structured topologyValidation error without throwing TypeError');

var badRefCfg = JSON.parse(JSON.stringify(csaW8Base));
badRefCfg.B = 256;
badRefCfg.vram_kv_budget_gib = 68;
badRefCfg.layer_topology.groups[1].kv_sources = 1;
badRefCfg.layer_topology.groups[2].kv_sources = 0;
badRefCfg.layer_topology.groups[2].kv_source_group = 1;
reloadViaHash(badRefCfg);
var rBadRef = App.getState().lastResult;
var noticeBadRef = elements.get('topology-override-notice');
var kpiBadRef = H.kpiSummary('kpi-constraints-pass');
var tab5BadRefHtml = elements.get('parallel-verdict-banner').innerHTML;
assert(rBadRef.meta.topology_validation && rBadRef.meta.topology_validation.valid === false, 'Sec 2.1: incompatible kv_source_group (C=2 -> C=1) fails topology_validation');
assert(noticeBadRef.hidden === false && noticeBadRef.classList.contains('status-fail') && noticeBadRef.textContent.indexOf('kv_source_group') >= 0, 'Sec 2.1: #topology-override-notice surfaces groups[2].kv_source_group error');
assert(kpiBadRef.badgeClass.indexOf('status-fail') >= 0 && tab5BadRefHtml.indexOf('status-pass') < 0 && tab5BadRefHtml.indexOf('\u5c42\u8868\u6821\u9a8c\u5931\u8d25') >= 0, 'Sec 2.1: invalid layer_topology never renders deployable green PASS in KPI or Tab 5 banner');

var zeroSrcW8Cfg = JSON.parse(JSON.stringify(csaW8Base));
zeroSrcW8Cfg.layer_topology.groups[2].kv_sources = 0;
reloadViaHash(zeroSrcW8Cfg);
assert(H.kpiSummary('kpi-constraints-pass').badgeClass.indexOf('status-fail') >= 0 && elements.get('parallel-verdict-banner').innerHTML.indexOf('status-pass') < 0, 'Sec 2.1: kv_sources=0 blocks deployable green recommendation in KPI & Tab 5');
H.ctx.location.hash = '';

// 7b. Sec 2.2: Exact review4 Sec 8 UI repro (explicit hsi_block_size=16 + explicit index_topk=512 inp-k 64->32->64 round-trip)
App.selectHardware('h800_sxm', true);
App.loadArchPreset('csa2', true);
H.flushTimers();
var csaW8Norm = JSON.parse(JSON.stringify(App.getState().lastResult.cfg));
[true, false].forEach(function (explicitTopk) {
  var cTest = JSON.parse(JSON.stringify(csaW8Norm));
  cTest.layer_topology.hsi_block_size = 16;
  if (explicitTopk) cTest.layer_topology.index_topk = 512;
  reloadViaHash(cTest);
  var rInitK = App.getState().lastResult;
  assert(rInitK.meta.topo_index_topk === 512 && rInitK.meta.topo_hsi_block_size === 16, 'Sec 2.2 (explicit=' + explicitTopk + '): initial index_topk=512, hsi_block_size=16');
  H.fireInput('inp-k', 32);
  var rMidK = App.getState().lastResult;
  assert(rMidK.meta.topo_index_topk === 256 && rMidK.meta.topo_hsi_block_size === 16, 'Sec 2.2 (explicit=' + explicitTopk + '): inp-k=32 yields index_topk=256 (32*B_k=8) while preserving hsi_block_size=16');
  H.fireInput('inp-k', 64);
  var rEndK = App.getState().lastResult;
  assert(
    rEndK.meta.topo_index_topk === 512 &&
    rEndK.meta.topo_hsi_block_size === 16 &&
    Math.abs(rEndK.meta.T_active - 614.4) < 1e-6 &&
    Math.abs(rEndK.fwd_decode.flops_main_model - 3221225472) < 1,
    'Sec 2.2 (explicit=' + explicitTopk + '): inp-k 64->32->64 round-trips exactly to topk=512, T_active=614.4, flops=3,221,225,472'
  );
});
H.ctx.location.hash = '';

// 7c. Sec 2.3: indexer_enabled=false & Full-only packed_32bit_topk UI rendering
App.selectHardware('h800_sxm', true);
var csaNoIdxCfg = JSON.parse(JSON.stringify(csaW8Base));
csaNoIdxCfg.k = 2048;
csaNoIdxCfg.indexer_enabled = false;
App.applyConfigToForm(csaNoIdxCfg);
App.recalculate();
H.flushTimers();
var diagNoIdxText = elements.get('indexer-diagnostics').textContent;
assert(
  diagNoIdxText.indexOf('\u5185\u7f6e\u7d22\u5f15\u5668\u5df2\u5173\u95ed') >= 0 &&
  diagNoIdxText.indexOf('3E+1D') < 0 &&
  diagNoIdxText.indexOf('4D Reindex') < 0,
  'Sec 2.3: indexer_enabled=false switches Tab 4 Card 1 & 4 off CSA2 Full/Reindex role text'
);
assert(
  elements.get('formula-strip-scaling-idx').getAttribute('data-latex').indexOf('Indexer') >= 0,
  'Sec 2.3: #formula-strip-scaling-idx reflects Indexer OFF when indexer_enabled=false'
);

var fullOnlyCfg = JSON.parse(JSON.stringify(csaW8Base));
fullOnlyCfg.layer_topology.groups.pop();
fullOnlyCfg.layer_topology.decode_stages = ['encoder'];
fullOnlyCfg.L = 20;
fullOnlyCfg.k = 256;
fullOnlyCfg.packed_32bit_topk = true;
fullOnlyCfg.hsi_pool = 0;
App.applyConfigToForm(fullOnlyCfg);
App.recalculate();
H.flushTimers();
var rFullOnly = App.getState().lastResult;
var diagFullOnlyHtml = elements.get('indexer-diagnostics').innerHTML;
var card1FullOnly = diagFullOnlyHtml.split('2. \u7d22\u5f15\u5668')[0] || diagFullOnlyHtml;
assert(
  rFullOnly.indexer.hsi_applicable === false &&
  rFullOnly.constraints_check[5].status === 'pass' &&
  card1FullOnly.indexOf('status-fail') < 0 &&
  card1FullOnly.indexOf('\u4e0d\u9002\u7528') >= 0,
  'Sec 2.3: Full-only topology (0 Reindex, hsi_pool=0, packed_32bit=true) renders HSI N/A and PASS in Tab 4 Card 1'
);

// 7d. Sec 3.1: Per-rank peak KV display (msa_v1 48Q/3KV TP=4 -> 61.5 GiB PASS, peak rank #1)
App.selectHardware('h800_sxm', true);
var msaPerRankCfg = Object.assign({}, PRESETS.getArchById('msa_v1').config, {
  H_q: 48, H_kv: 3, H_I: 1, idx_selection_groups: 1,
  N: 1572864, tp_size: 4, vram_kv_budget_gib: 68
});
App.applyConfigToForm(msaPerRankCfg);
App.recalculate();
H.flushTimers();
var rPerRank = App.getState().lastResult;
assert(
  Math.abs(rPerRank.inference_parallel.active.kv_per_gpu_gib - 61.5) < 1e-6 &&
  rPerRank.constraints_check[0].status === 'pass',
  'Sec 3.1: msa_v1 48Q/3KV TP=4 computes peak-rank 61.5 GiB (C1 PASS)'
);
var parSuPerRankText = elements.get('parallel-card-scaleup').textContent;
assert(
  parSuPerRankText.indexOf('61.50') >= 0 && parSuPerRankText.indexOf('Rank #') >= 0,
  'Sec 3.1: Tab 5 compare card displays peak rank provenance alongside 61.50 GiB'
);

// 7e. Sec 3.3: Cross-link candidate_id alignment & non-parallel storage C7 FAIL surfacing
App.selectHardware('vera_rubin_nvl72', true);
App.loadArchPreset('mha_64', true);
H.flushTimers();
H.fireInput('inp-tp', 4);
H.fireInput('inp-cp', 8);
var rVr = App.getState().lastResult;
var recVrPcie = rVr.inference_parallel.recommended_strategy.without_scale_up;
var vrTblHtml = H.doc.querySelector('#parallel-strategy-table tbody').innerHTML;
assert(
  recVrPcie && recVrPcie.tp === 4 && recVrPcie.cp === 8 &&
  Boolean(recVrPcie.candidate_id) &&
  vrTblHtml.indexOf('data-candidate-id="' + recVrPcie.candidate_id + '"') >= 0,
  'Sec 3.3: Tab 5 strategy table matches recommended_strategy.without_scale_up by unique candidate_id (' + (recVrPcie ? recVrPcie.candidate_id : 'none') + ')'
);
var svgVrPar = renderAndCheckSvg('Parallel VR MHA64 TP4xCP8', function (b) {
  Charts.renderParallelScaling(b, rVr, Engine.sweepParallelContext(rVr.cfg, rVr.hw), 'prefill', null);
});
assert(svgVrPar.indexOf('<svg') >= 0, 'Sec 3.3: renderParallelScaling generates valid SVG for cross-link hybrid winners');

App.selectHardware('h800_sxm', true);
App.loadArchPreset('dsa_v32', true);
H.flushTimers();
H.fireInput('inp-cp', 8);
H.fireInput('inp-ssd-offload', true);
var dsaParBanner = elements.get('parallel-verdict-banner').textContent;
var dsaParBannerHtml = elements.get('parallel-verdict-banner').innerHTML;
assert(
  App.getState().lastResult.constraints_check[6].status === 'fail' &&
  dsaParBannerHtml.indexOf('status-fail') >= 0 &&
  dsaParBanner.indexOf('\u5b58\u50a8 C7 FAIL') >= 0,
  'Sec 3.3: dsa_v32 CP=8 ssd_offload=true surfaces storage C7 FAIL prominently next to parallel recommendation'
);

// 7f. Sec 4.2: Unified per-GPU TPxCP PCIe bytes & DMA latency across sidebar, KPI, Tab 4 & TileSsd chart
App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa_v1', true);
H.flushTimers();
H.fireInput('inp-tp', 4);
H.fireInput('inp-ssd-offload', true);
H.fireInput('inp-lookahead', 2);
H.fireInput('inp-moe-win', 180);
H.fireInput('inp-lru-hit', 50);
var rMsaTp4 = App.getState().lastResult;
var sidebarTp4 = elements.get('ssd-residency-card').textContent;
var kpiRafTp4 = H.kpiSummary('kpi-ssd-raf');
var tab4Tp4 = elements.get('indexer-diagnostics').textContent;
assert(
  sidebarTp4.indexOf('20.45 MB/step/\u5361') >= 0 &&
  sidebarTp4.indexOf('DMA 10.5') >= 0 &&
  sidebarTp4.indexOf('90.5') >= 0 &&
  sidebarTp4.indexOf('41.9') < 0 &&
  sidebarTp4.indexOf('121.9') < 0,
  'Sec 4.2: #ssd-residency-card unifies msa_v1 TP=4 to 20.45 MB/step/卡, DMA 10.5 us & Fetch 90.5 us/L'
);
assert(
  kpiRafTp4.sub.indexOf('20.45 MB/step/\u5361') >= 0 &&
  kpiRafTp4.sub.indexOf('90.5') >= 0 &&
  tab4Tp4.indexOf('20.45 MB/step/\u5361') >= 0 &&
  tab4Tp4.indexOf('DMA 10.5') >= 0,
  'Sec 4.2: #kpi-ssd-raf & Tab 4 Card 7 match 20.45 MB/step/卡, DMA 10.5 us & Fetch 90.5 us/L'
);
var svgTileTp4 = renderAndCheckSvg('TileSsd msa_v1 TP4 SSD', function (b) { Charts.renderTileSsd(b, rMsaTp4, null); });
assert(
  svgTileTp4.indexOf('20.45') >= 0 && svgTileTp4.indexOf('90.5') >= 0 && svgTileTp4.indexOf('81.8') < 0,
  'Sec 4.2: renderTileSsd uses unified per-GPU TP=4 PCIe 20.45 MB & Fetch 90.5 us/L (no 81.8 MB mismatch)'
);

// 7g. Sec 4.4: 3-state lookahead (no_lookahead_layers when L <= m: msa2 N=65536 L=1 m=2)
App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa2', true);
H.flushTimers();
H.fireInput('inp-N', 65536);
H.fireInput('inp-L', 1);
var rLaShort = App.getState().lastResult;
var diagLaShort = elements.get('indexer-diagnostics').innerHTML;
var card3LaShort = (diagLaShort.split('3. \u524d\u77bb')[1] || '').split('4. HSI')[0] || '';
assert(
  rLaShort.indexer.lookahead_active &&
  rLaShort.indexer.lookahead_active.lookahead_state === 'no_lookahead_layers' &&
  card3LaShort.indexOf('\u65e0\u540e\u7eed\u524d\u77bb\u5c42') >= 0 &&
  card3LaShort.indexOf('status-fail') < 0 &&
  card3LaShort.indexOf('812') < 0,
  'Sec 4.4: msa2 L=1 m=2 renders no_lookahead_layers cleanly in Tab 4 Card 3 (no false 0.5 > 812 FAIL)'
);
var svgEnvLaShort = renderAndCheckSvg('Envelope msa2 L1 m2', function (b) { Charts.renderHardwareEnvelope(b, rLaShort, [], 'polytope_2d', null); });
assert(
  svgEnvLaShort.indexOf('\u65e0\u540e\u7eed\u5c42') >= 0 && svgEnvLaShort.indexOf('(\u540c\u6b65)') < 0,
  'Sec 4.4: renderHardwareEnvelope labels L<=m as no_lookahead_layers instead of synchronous'
);

// 7h. Sec 6.3(a): Substage text for decode_stages=['decoder'] and ['encoder']
App.selectHardware('h800_sxm', true);
var csaDecStageCfg = JSON.parse(JSON.stringify(csaW8Base));
csaDecStageCfg.layer_topology.decode_stages = ['decoder'];
App.applyConfigToForm(csaDecStageCfg);
App.recalculate();
H.flushTimers();
var fwdDecStageText = H.doc.querySelector('#fwd-metrics-table tbody').textContent;
var tab4DecStageText = elements.get('indexer-diagnostics').textContent;
assert(
  fwdDecStageText.indexOf('\u4ec5 Decoder 20L') >= 0 &&
  fwdDecStageText.indexOf('1D Full') >= 0 &&
  fwdDecStageText.indexOf('40L') < 0 &&
  fwdDecStageText.indexOf('3E+1D') < 0 &&
  fwdDecStageText.indexOf('82x') < 0,
  'Sec 6.3(a): Tab 2 #fwd-metrics-table for decode_stages=[decoder] shows 20L / 1D Full without hardcoded 40L/3E+1D/82x'
);
assert(
  tab4DecStageText.indexOf('\u4ec5 Decoder 20L') >= 0 &&
  tab4DecStageText.indexOf('Encoder \u672a\u8bc4\u4f30') >= 0 &&
  tab4DecStageText.indexOf('40L') < 0 &&
  tab4DecStageText.indexOf('3E+1D') < 0 &&
  tab4DecStageText.indexOf('82x') < 0,
  'Sec 6.3(a): Tab 4 Cards 1/2/4 for decode_stages=[decoder] mark Encoder un-evaluated and remove 40L/3E+1D/82x'
);

var csaEncStageCfg = JSON.parse(JSON.stringify(csaW8Base));
csaEncStageCfg.layer_topology.decode_stages = ['encoder'];
App.applyConfigToForm(csaEncStageCfg);
App.recalculate();
H.flushTimers();
var tab4EncStageText = elements.get('indexer-diagnostics').textContent;
assert(
  tab4EncStageText.indexOf('\u4ec5 Encoder 20L') >= 0 &&
  tab4EncStageText.indexOf('Decoder \u672a\u8bc4\u4f30') >= 0,
  'Sec 6.3(a): decode_stages=[encoder] marks unexecuted Decoder as un-evaluated'
);

// 7i. Sec 6.3(b): A/B Snapshot Compare & Tab 6 Matrix show active CP=8 Decode lookahead & Prefill timing
App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa2', true);
H.flushTimers();
elements.get('btn-snapshot').dispatchEvent({ type: 'click', bubbles: false });
H.fireInput('inp-cp', 8);
var abCp8Text = elements.get('ab-compare-container').textContent;
assert(
  abCp8Text.indexOf('29.7') >= 0 &&
  abCp8Text.indexOf('729.8') >= 0 &&
  abCp8Text.indexOf('51.54 s') >= 0 &&
  abCp8Text.indexOf('6.44 s') >= 0 &&
  abCp8Text.indexOf('8.00x') >= 0,
  'Sec 6.3(b): A/B Compare reflects active CP=8 Decode lookahead (29.7 -> 729.8 us) & Prefill (51.54 -> 6.44 s, 8.00x)'
);
var matCp8Html = H.doc.querySelector('#hw-matrix-table tbody').innerHTML;
var h800Cp8Row = matCp8Html.match(/<tr[^>]*data-hw-id="h800_sxm"[^>]*>[\s\S]*?<\/tr>/);
assert(
  Boolean(h800Cp8Row) &&
  h800Cp8Row[0].indexOf('729.8') >= 0 &&
  h800Cp8Row[0].indexOf('29.7') >= 0 &&
  h800Cp8Row[0].indexOf('57') >= 0,
  'Sec 6.3(b): Tab 6 #hw-matrix-table H800 row shows active CP=8 Decode lookahead 729.8 us alongside 1x1 baseline 29.7 us'
);
elements.get('btn-clear-snapshot').dispatchEvent({ type: 'click', bubbles: false });

// ============================================================================
// Section 7.5: Multi-Phase x Multi-Precision SFU (C4) Card & Modal UI Regressions
// ============================================================================
section('7.5 C4 Multi-Phase x Multi-Precision SFU UI & Modal Regressions');

App.selectHardware('gb300_nvl72', true);
App.loadArchPreset('msa_v1', true);
H.flushTimers();
var c4GridHtmlMsa1Gb300 = elements.get('constraints-grid').innerHTML;
assert(
  c4GridHtmlMsa1Gb300.indexOf('sfu-breakdown-box') >= 0 &&
  c4GridHtmlMsa1Gb300.indexOf('BF16 \u7a84\u5934\u9677\u9631') >= 0 &&
  c4GridHtmlMsa1Gb300.indexOf('NVFP4') >= 0 &&
  c4GridHtmlMsa1Gb300.indexOf('35.3%') >= 0 &&
  c4GridHtmlMsa1Gb300.indexOf('85%') >= 0 &&
  c4GridHtmlMsa1Gb300.indexOf('\u914d\u6bd4\u8986\u76d6') >= 0,
  'C4 UI: MSA v1 @ GB300 card renders multi-precision SFU matrix, BF16 narrow-head trap badge, NVFP4 35.3% FAIL, >=85% threshold label & coverage readout'
);
App.openConstraintModal('c4_sfu_exp');
var c4ModalHtmlMsa1 = elements.get('modal-constraint-body').innerHTML;
assert(
  c4ModalHtmlMsa1.indexOf('sfu-breakdown-box') >= 0 &&
  c4ModalHtmlMsa1.indexOf('Prefill') >= 0 &&
  c4ModalHtmlMsa1.indexOf('Decode') >= 0 &&
  c4ModalHtmlMsa1.indexOf('Backward') >= 0 &&
  c4ModalHtmlMsa1.indexOf('KL \u6559\u5e08\u53cd\u5411') >= 0,
  'C4 UI: Constraint detail modal renders full Prefill/Decode/Backward/KL multi-phase SFU breakdown'
);
App.closeConstraintModal();

App.selectHardware('h800_sxm', true);
App.loadArchPreset('mla_v3', true);
H.flushTimers();
var c4GridHtmlMlaH800 = elements.get('constraints-grid').innerHTML;
var c4MlaH800Obj = App.getState().lastResult.constraints_check[3];
assert(
  c4MlaH800Obj.status === 'warn' &&
  c4GridHtmlMlaH800.indexOf('Prefill 62.5%') >= 0 &&
  c4GridHtmlMlaH800.indexOf('192/128') >= 0 &&
  c4GridHtmlMlaH800.indexOf('576/512') >= 0,
  'C4 UI: MLA V3 @ H800 card surfaces Prefill 62.5% WARN (192/128) alongside Decode 100% (576/512)'
);

App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa2', true);
H.flushTimers();

// ============================================================================
// Section 7.6: Tab 5 3-Lens Workbench, Training Parallelism, PD Disagg,
//              6 Communication Constraints, Tab 3 Bridge & 4-Mode SVG Charts
// ============================================================================
section('7.6 Tab 5 3-Lens Workbench, Training Parallelism, PD Disagg, 6 Comm Walls & 4-Mode Charts');

// 7.6a. Initial lens is 'inference', then switch 'training' -> 'pd_comm' -> 'inference'
var paneInf = elements.get('par-lens-inference');
var paneTr = elements.get('par-lens-training');
var panePd = elements.get('par-lens-pd-comm');
assert(
  App.getState().parallelLens === 'inference' &&
  !paneInf.classList.contains('hidden') &&
  paneTr.classList.contains('hidden') &&
  panePd.classList.contains('hidden'),
  'Tab 5 3-Lens: starts on inference lens with training & pd_comm panes hidden'
);

App.switchParallelLens('training');
var chartTrSvg = elements.get('chart-parallel-scaling').innerHTML;
var chartTrXml = validateSvgXml(chartTrSvg);
assert(
  App.getState().parallelLens === 'training' &&
  App.getState().parallelChartMode === 'train_bwd' &&
  paneInf.classList.contains('hidden') &&
  !paneTr.classList.contains('hidden') &&
  panePd.classList.contains('hidden') &&
  chartTrXml.ok,
  'Tab 5 3-Lens: switchParallelLens(training) reveals training pane, sets train_bwd chart mode & renders valid SVG' + (chartTrXml.ok ? '' : (' -> ' + chartTrXml.error))
);

App.switchParallelLens('pd_comm');
var chartPdSvg = elements.get('chart-parallel-scaling').innerHTML;
var chartPdXml = validateSvgXml(chartPdSvg);
assert(
  App.getState().parallelLens === 'pd_comm' &&
  App.getState().parallelChartMode === 'pd_disagg' &&
  paneInf.classList.contains('hidden') &&
  paneTr.classList.contains('hidden') &&
  !panePd.classList.contains('hidden') &&
  chartPdXml.ok,
  'Tab 5 3-Lens: switchParallelLens(pd_comm) reveals pd_comm pane, sets pd_disagg chart mode & renders valid SVG' + (chartPdXml.ok ? '' : (' -> ' + chartPdXml.error))
);

// 7.6b. #par-comm-wall-summary renders 6-wall PASS/WARN/FAIL tally & fabric badge
var wallSumText = elements.get('par-comm-wall-summary').textContent;
assert(
  wallSumText.indexOf('6 \u5927\u901a\u4fe1\u5899') >= 0 &&
  wallSumText.indexOf('PASS') >= 0 &&
  wallSumText.indexOf('WARN') >= 0 &&
  wallSumText.indexOf('FAIL') >= 0 &&
  wallSumText.indexOf('Scale-Out RDMA') >= 0,
  'Tab 5 3-Lens: #par-comm-wall-summary displays 6-wall PASS/WARN/FAIL counts & Scale-Out RDMA badge on pd_comm lens'
);

// 7.6c. #train-strategy-table real rows + #train-verdict-banner + 3 fabric cards (H800 CP=64 spill vs GB300 NVL72 intra-domain)
App.switchParallelLens('training');
H.fireInput('inp-workload-mode', 'training');
H.fireInput('inp-train-cp', 64);
H.fireInput('inp-train-cp-scheme', 'sparse_dispatch');
var trainTbody = H.doc.querySelector('#train-strategy-table tbody');
var trainRowsCnt = countRows(trainTbody);
var trainTblText = trainTbody.textContent;
var trainBannerText = elements.get('train-verdict-banner').textContent;
assert(
  trainRowsCnt >= 7 &&
  trainTblText.indexOf('ZigZag') >= 0 &&
  trainTblText.indexOf('Ulysses') >= 0 &&
  trainTblText.indexOf('USP') >= 0 &&
  trainTblText.indexOf('MagiSparse') >= 0,
  'Tab 5 Training: #train-strategy-table renders ' + trainRowsCnt + ' real rows covering ZigZag, Ulysses, USP & MagiSparse'
);
assert(
  trainBannerText.indexOf('Scale-Up \u57df\u6ea2\u51fa') >= 0 &&
  elements.get('train-card-scaleup').textContent.indexOf('Scale-Up') >= 0 &&
  elements.get('train-card-scaleout').textContent.indexOf('Scale-Out') >= 0 &&
  elements.get('train-card-pcie').textContent.indexOf('PCIe-Only') >= 0 &&
  elements.get('train-card-scaleout').textContent.indexOf('0.147') >= 0,
  'Tab 5 Training: H800 CP=64 surfaces Scale-Up domain spill in banner & populates all 3 fabric cards (MagiSparse 3-stage f_eff=0.147)'
);

// Tab 3 #bwd-parallel-bridge populated with jump trigger to Tab 5 training lens
var bwdBridgeHtml = elements.get('bwd-parallel-bridge').innerHTML;
assert(
  bwdBridgeHtml.indexOf('data-jump-par-lens="training"') >= 0 &&
  bwdBridgeHtml.indexOf('CP=64') >= 0 &&
  bwdBridgeHtml.indexOf('MagiSparse') >= 0,
  'Tab 3 Bridge: #bwd-parallel-bridge renders active training parallelism summary & data-jump-par-lens="training" button'
);

// GB300 NVL72 (domain=72) keeps CP=64 intra-domain
App.selectHardware('gb300_nvl72', true);
H.flushTimers();
var gbTrainBannerText = elements.get('train-verdict-banner').textContent;
assert(
  gbTrainBannerText.indexOf('Scale-Up \u57df\u6ea2\u51fa') < 0 &&
  gbTrainBannerText.indexOf('72') >= 0,
  'Tab 5 Training: GB300 NVL72 (domain=72) keeps CP=64 intra-domain without domain spill warning'
);

// 7.6d. #pd-disagg-panel & all 6 #comm-constraints-grid .comm-card cards with strict KaTeX
App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa2', true);
H.flushTimers();
App.switchParallelLens('pd_comm');
var pdPanelHtml = elements.get('pd-disagg-panel').innerHTML;
var pdPanelText = elements.get('pd-disagg-panel').textContent;
assert(
  pdPanelHtml.indexOf('id="btn-pd-disagg-toggle"') >= 0 &&
  pdPanelText.indexOf('18.20 GiB') >= 0 &&
  pdPanelText.indexOf('512.0 MiB') >= 0 &&
  pdPanelText.indexOf('Eq. 28') >= 0 &&
  pdPanelText.indexOf('h=50%') >= 0 &&
  pdPanelText.indexOf('h=80%') >= 0 &&
  pdPanelText.indexOf('h=90%') >= 0 &&
  pdPanelText.indexOf('DP-Attention') >= 0,
  'Tab 5 PD Lens: #pd-disagg-panel renders 18.20 GiB KV, 512.0 MiB MFlashKV tail warm-up, Eq. 28 Prefix-Cache BW law & DP-Attention summary'
);

var commGridHtml = elements.get('comm-constraints-grid').innerHTML;
var commCardMatches = commGridHtml.match(/class="comm-card(?:\s|")/g) || [];
var expectedCcDomIds = [
  'cc1_tp_kv_dup', 'cc2_ulysses_heads', 'cc3_ring_overlap',
  'cc4_decode_latency', 'cc5_scale_out_spill', 'cc6_pd_kv_transfer'
];
var allCcDomPresent = expectedCcDomIds.every(function (cid) {
  return commGridHtml.indexOf('data-comm-id="' + cid + '"') >= 0;
});
var ccDomKatexCount = (commGridHtml.match(/class="katex"/g) || []).length;
var ccDomStrictOk = true;
var ccDomStrictErr = '';
App.getState().lastResult.comm_constraints.forEach(function (cc) {
  [cc.formula_latex, cc.formula_live_latex].forEach(function (tex) {
    try {
      var out = H.ctx.katex.renderToString(tex, { displayMode: false, throwOnError: true, strict: true });
      if (out.indexOf('katex') < 0) throw new Error('missing katex');
    } catch (err) {
      ccDomStrictOk = false;
      if (!ccDomStrictErr) ccDomStrictErr = cc.id + ': ' + err.message;
    }
  });
});
assert(
  commCardMatches.length === 6 && allCcDomPresent && ccDomKatexCount >= 12 && ccDomStrictOk,
  'Tab 5 PD Lens: #comm-constraints-grid renders all 6 .comm-card cards (cc1..cc6) with ' + ccDomKatexCount + ' KaTeX math blocks (strict KaTeX OK)' + (ccDomStrictErr ? (' -> ' + ccDomStrictErr) : '')
);

// 7.6e. All 4 #chart-parallel-scaling modes (decode, prefill, train_bwd, pd_disagg) x 5 archs = 20 strict XML SVGs
var par4Modes = ['decode', 'prefill', 'train_bwd', 'pd_disagg'];
var par4Archs = ['mha_64', 'gqa_8', 'mla_v3', 'msa2', 'csa2'];
var par4Ok = 0;
var par4Total = 0;
var par4Err = '';
par4Archs.forEach(function (aid) {
  var cObj = PRESETS.getArchById(aid).config;
  var rObj = Engine.computeAll(cObj, H800);
  var swpObj = Engine.sweepParallelContext(rObj.cfg, H800);
  par4Modes.forEach(function (md) {
    par4Total++;
    var box = H.makeBox();
    Charts.renderParallelScaling(box, rObj, swpObj, md, null);
    var vRes = validateSvgXml(box.innerHTML);
    if (vRes.ok) par4Ok++;
    else if (!par4Err) par4Err = aid + '/' + md + ': ' + vRes.error;
  });
});
assert(
  par4Ok === par4Total && par4Total === 20,
  'Tab 5 Charts: All 4 #chart-parallel-scaling modes (decode/prefill/train_bwd/pd_disagg) x 5 archs produce valid XML SVGs with zero NaN/Infinity (' + par4Ok + '/' + par4Total + ')' + (par4Err ? (' -> ' + par4Err) : '')
);

// Restore default lens & preset cleanly
App.switchParallelLens('inference');
App.selectHardware('h800_sxm', true);
App.loadArchPreset('msa2', true);
H.flushTimers();

// ============================================================================
// Section 8: Zero Forbidden Full-Width Chinese Punctuation Across First-Party Files
// ============================================================================
section('8. First-Party Punctuation Lint (Zero Full-Width Chinese Punctuation)');

var FORBIDDEN_PUNCT_RE = /[\uFF0C\u3002\uFF1B\uFF1A\uFF08\uFF09\u201C\u201D\u2018\u2019]/g;
var firstPartyFiles = [
  'index.html',
  'styles.css',
  'js/presets.js',
  'js/engine.js',
  'js/latex.js',
  'js/charts.js',
  'js/app.js',
  'README.md',
  'tests/verify_engine.js',
  'tests/verify_ui.js'
];
firstPartyFiles.forEach(function (rel) {
  var fullPath = path.join(ROOT, rel);
  var text = fs.readFileSync(fullPath, 'utf8');
  var hits = text.match(FORBIDDEN_PUNCT_RE);
  assert(!hits || hits.length === 0, 'Zero forbidden full-width Chinese punctuation in ' + rel + (hits ? (' (found ' + hits.length + ')') : ''));
});

// ============================================================================
// Final Summary
// ============================================================================
console.log('\n========================================================================');
console.log('  UI / CHARTS / KATEX VERIFICATION: ' + passed + ' PASSED | ' + failed + ' FAILED');
console.log('========================================================================');

if (failed > 0) {
  console.error('\nFailures:');
  failures.forEach(function (f, idx) {
    console.error('  ' + (idx + 1) + '. ' + f);
  });
  process.exit(1);
}
process.exit(0);
