(function (root) {
  'use strict';

  var ns = (root.AttnCodesign = root.AttnCodesign || {});

  var MAX_CACHE = 1024;
  var cache = (typeof Map === 'function') ? new Map() : null;
  var fallbackCache = {};
  var fallbackKeys = [];

  function cacheGet(key) {
    if (cache) return cache.get(key);
    return Object.prototype.hasOwnProperty.call(fallbackCache, key) ? fallbackCache[key] : undefined;
  }

  function cacheSet(key, val) {
    if (cache) {
      if (cache.size >= MAX_CACHE) {
        var first = cache.keys().next();
        if (!first.done) cache.delete(first.value);
      }
      cache.set(key, val);
      return;
    }
    if (!Object.prototype.hasOwnProperty.call(fallbackCache, key)) {
      if (fallbackKeys.length >= MAX_CACHE) {
        var oldKey = fallbackKeys.shift();
        delete fallbackCache[oldKey];
      }
      fallbackKeys.push(key);
    }
    fallbackCache[key] = val;
  }

  function clearCache() {
    if (cache) {
      cache.clear();
    } else {
      fallbackCache = {};
      fallbackKeys = [];
    }
  }

  function escapeHtml(str) {
    return String(str === undefined || str === null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function isKatexAvailable() {
    return Boolean(root && root.katex && typeof root.katex.renderToString === 'function');
  }

  // =========================================================================
  // Built-In Pure-JS Recursive-Descent LaTeX -> MathML Core Fallback Renderer
  // Works 100% offline in modern Safari/Chrome/Firefox & headless JS runtimes
  // =========================================================================
  var GREEK_MAP = {
    alpha: '\u03B1',
    beta: '\u03B2',
    gamma: '\u03B3',
    delta: '\u03B4',
    epsilon: '\u03F5',
    varepsilon: '\u03B5',
    zeta: '\u03B6',
    eta: '\u03B7',
    theta: '\u03B8',
    vartheta: '\u03D1',
    iota: '\u03B9',
    kappa: '\u03BA',
    lambda: '\u03BB',
    mu: '\u03BC',
    nu: '\u03BD',
    xi: '\u03BE',
    pi: '\u03C0',
    rho: '\u03C1',
    varrho: '\u03F1',
    sigma: '\u03C3',
    tau: '\u03C4',
    upsilon: '\u03C5',
    phi: '\u03D5',
    varphi: '\u03C6',
    chi: '\u03C7',
    psi: '\u03C8',
    omega: '\u03C9',
    Gamma: '\u0393',
    Delta: '\u0394',
    Theta: '\u0398',
    Lambda: '\u039B',
    Xi: '\u039E',
    Pi: '\u03A0',
    Sigma: '\u03A3',
    Phi: '\u03A6',
    Psi: '\u03A8',
    Omega: '\u03A9'
  };

  var SYMBOL_OP_MAP = {
    le: '\u2264',
    leq: '\u2264',
    ge: '\u2265',
    geq: '\u2265',
    ne: '\u2260',
    neq: '\u2260',
    approx: '\u2248',
    sim: '\u223C',
    equiv: '\u2261',
    propto: '\u221D',
    ll: '\u226A',
    gg: '\u226B',
    lessgtr: '\u2276',
    gtrless: '\u2277',
    times: '\u00D7',
    cdot: '\u22C5',
    div: '\u00F7',
    pm: '\u00B1',
    mp: '\u2213',
    to: '\u2192',
    rightarrow: '\u2192',
    leftarrow: '\u2190',
    leftrightarrow: '\u2194',
    Rightarrow: '\u21D2',
    Longrightarrow: '\u27F9',
    Leftarrow: '\u21D0',
    Leftrightarrow: '\u21D4',
    mapsto: '\u21A6',
    in: '\u2208',
    notin: '\u2209',
    subset: '\u2282',
    subseteq: '\u2286',
    cup: '\u222A',
    cap: '\u2229',
    forall: '\u2200',
    exists: '\u2203',
    partial: '\u2202',
    nabla: '\u2207',
    sum: '\u2211',
    prod: '\u220F',
    int: '\u222B',
    cdots: '\u22EF',
    ldots: '\u2026',
    dots: '\u2026',
    mid: '|',
    vert: '|',
    Vert: '\u2016',
    langle: '\u27E8',
    rangle: '\u27E9',
    lceil: '\u2308',
    rceil: '\u2309',
    lfloor: '\u230A',
    rfloor: '\u230B',
    lbrace: '{',
    rbrace: '}',
    '{': '{',
    '}': '}',
    '%': '%',
    '_': '_',
    '&': '&',
    '#': '#',
    '$': '$'
  };

  var SYMBOL_MI_MAP = {
    infty: '\u221E',
    top: '\u22A4',
    bot: '\u22A5',
    ell: '\u2113',
    emptyset: '\u2205',
    varnothing: '\u2205'
  };

  var OPERATOR_NAME_SET = {
    min: true, max: true, log: true, ln: true, exp: true,
    sin: true, cos: true, tan: true, argmin: true, argmax: true,
    lim: true, sup: true, inf: true, det: true, dim: true,
    ceil: true, floor: true, mod: true, Pr: true
  };

  var SPACE_WIDTH_MAP = {
    ',': '0.167em',
    ':': '0.222em',
    ';': '0.278em',
    ' ': '0.25em',
    quad: '1em',
    qquad: '2em',
    enspace: '0.5em',
    thinspace: '0.167em',
    medspace: '0.222em',
    thickspace: '0.278em'
  };

  var SIZE_PREFIX_SET = {
    big: true, Big: true, bigg: true, Bigg: true,
    bigl: true, bigr: true, Bigl: true, Bigr: true,
    biggl: true, biggr: true, Biggl: true, Biggr: true,
    bigm: true, Bigm: true, biggm: true, Biggm: true
  };

  function tokenizeTex(src) {
    var tokens = [];
    var i = 0;
    var n = src.length;
    while (i < n) {
      var ch = src.charAt(i);
      if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') {
        i++;
        continue;
      }
      if (ch === '\\') {
        if (i + 1 >= n) {
          i++;
          break;
        }
        var nxt = src.charAt(i + 1);
        if (/[A-Za-z]/.test(nxt)) {
          var j = i + 1;
          while (j < n && /[A-Za-z]/.test(src.charAt(j))) j++;
          tokens.push({ type: 'cmd', val: src.slice(i + 1, j) });
          i = j;
        } else {
          tokens.push({ type: 'cmd', val: nxt });
          i += 2;
        }
        continue;
      }
      if (ch === '{' || ch === '}' || ch === '^' || ch === '_' || ch === '[' || ch === ']') {
        tokens.push({ type: 'sym', val: ch });
        i++;
        continue;
      }
      if (/[0-9]/.test(ch)) {
        var k = i;
        while (k < n && /[0-9.]/.test(src.charAt(k))) k++;
        tokens.push({ type: 'num', val: src.slice(i, k) });
        i = k;
        continue;
      }
      if (/[A-Za-z]/.test(ch)) {
        tokens.push({ type: 'ident', val: ch });
        i++;
        continue;
      }
      tokens.push({ type: 'char', val: ch });
      i++;
    }
    return tokens;
  }

  function readRawTextGroup(tokens, idx) {
    // Reads a {...} group as text content, flattening nested \text, \mathrm, and -- -> en-dash
    if (idx >= tokens.length) return { text: '', next: idx };
    if (tokens[idx].type !== 'sym' || tokens[idx].val !== '{') {
      var tok = tokens[idx];
      return { text: tok.val, next: idx + 1 };
    }
    var depth = 1;
    var i = idx + 1;
    var parts = [];
    while (i < tokens.length && depth > 0) {
      var t = tokens[i];
      if (t.type === 'sym' && t.val === '{') {
        depth++;
        i++;
        continue;
      }
      if (t.type === 'sym' && t.val === '}') {
        depth--;
        i++;
        continue;
      }
      if (t.type === 'cmd') {
        if (t.val === 'text' || t.val === 'mathrm' || t.val === 'mathbf' || t.val === 'textbf' || t.val === 'mathsf' || t.val === 'mathtt' || t.val === 'operatorname') {
          var sub = readRawTextGroup(tokens, i + 1);
          parts.push(sub.text);
          i = sub.next;
          continue;
        }
        if (GREEK_MAP[t.val]) {
          parts.push(GREEK_MAP[t.val]);
        } else if (SYMBOL_OP_MAP[t.val]) {
          parts.push(SYMBOL_OP_MAP[t.val]);
        } else if (SYMBOL_MI_MAP[t.val]) {
          parts.push(SYMBOL_MI_MAP[t.val]);
        } else if (SPACE_WIDTH_MAP[t.val]) {
          parts.push(' ');
        } else if (t.val !== '!') {
          parts.push(t.val);
        }
        i++;
        continue;
      }
      parts.push(t.val);
      i++;
    }
    var joined = parts.join('').replace(/---/g, '\u2014').replace(/--/g, '\u2013');
    return { text: joined, next: i };
  }

  function renderDelimiterToken(tok, stretchy) {
    if (!tok) return '';
    var ch = '';
    if (tok.type === 'cmd') {
      if (tok.val === '.') return '';
      ch = SYMBOL_OP_MAP[tok.val] || tok.val;
    } else {
      if (tok.val === '.') return '';
      ch = tok.val;
    }
    return '<mo' + (stretchy ? ' stretchy="true"' : '') + '>' + escapeHtml(ch) + '</mo>';
  }

  function texToMathML(tex, displayMode) {
    var src = String(tex === undefined || tex === null ? '' : tex).trim();
    if (!src) return '';
    var tokens = tokenizeTex(src);
    var pos = 0;

    function peek() {
      return pos < tokens.length ? tokens[pos] : null;
    }

    function consume() {
      return pos < tokens.length ? tokens[pos++] : null;
    }

    function parseGroupOrAtom(variant) {
      var t = peek();
      if (!t) return '<mrow></mrow>';
      if (t.type === 'sym' && t.val === '{') {
        consume();
        var inner = parseSequence('}', variant);
        if (peek() && peek().type === 'sym' && peek().val === '}') consume();
        return '<mrow>' + inner + '</mrow>';
      }
      return parseAtom(variant);
    }

    function parseAtom(variant) {
      var t = peek();
      if (!t) return '';

      if (t.type === 'sym' && t.val === '{') {
        return parseGroupOrAtom(variant);
      }

      if (t.type === 'num') {
        consume();
        return '<mn>' + escapeHtml(t.val) + '</mn>';
      }

      if (t.type === 'ident') {
        consume();
        if (variant) {
          return '<mi mathvariant="' + variant + '">' + escapeHtml(t.val) + '</mi>';
        }
        return '<mi>' + escapeHtml(t.val) + '</mi>';
      }

      if (t.type === 'sym' && (t.val === '[' || t.val === ']')) {
        consume();
        return '<mo>' + escapeHtml(t.val) + '</mo>';
      }

      if (t.type === 'char') {
        consume();
        if (t.val === '-') return '<mo>\u2212</mo>';
        if (t.val === '*') return '<mo>*</mo>';
        if (t.val === '\'') return '<mo>\u2032</mo>';
        return '<mo>' + escapeHtml(t.val) + '</mo>';
      }

      if (t.type === 'cmd') {
        consume();
        var cmd = t.val;

        if (cmd === '!') {
          return '';
        }
        if (SPACE_WIDTH_MAP[cmd]) {
          return '<mspace width="' + SPACE_WIDTH_MAP[cmd] + '"/>';
        }
        if (cmd === 'frac' || cmd === 'dfrac' || cmd === 'tfrac') {
          var num = parseGroupOrAtom(variant);
          var den = parseGroupOrAtom(variant);
          return '<mfrac>' + num + den + '</mfrac>';
        }
        if (cmd === 'sqrt') {
          var rootIdx = null;
          if (peek() && peek().type === 'sym' && peek().val === '[') {
            consume();
            rootIdx = '<mrow>' + parseSequence(']', variant) + '</mrow>';
            if (peek() && peek().type === 'sym' && peek().val === ']') consume();
          }
          var rad = parseGroupOrAtom(variant);
          return rootIdx ? ('<mroot>' + rad + rootIdx + '</mroot>') : ('<msqrt>' + rad + '</msqrt>');
        }
        if (cmd === 'left') {
          var openTok = consume();
          var body = parseSequence('\\right', variant);
          var closeTok = null;
          if (peek() && peek().type === 'cmd' && peek().val === 'right') {
            consume();
            closeTok = consume();
          }
          return '<mrow>' + renderDelimiterToken(openTok, true) + body + renderDelimiterToken(closeTok, true) + '</mrow>';
        }
        if (SIZE_PREFIX_SET[cmd]) {
          var delTok = consume();
          return renderDelimiterToken(delTok, true);
        }
        if (cmd === 'text' || cmd === 'mbox') {
          var txt = readRawTextGroup(tokens, pos);
          pos = txt.next;
          return '<mtext>' + escapeHtml(txt.text) + '</mtext>';
        }
        if (cmd === 'mathrm' || cmd === 'operatorname' || cmd === 'mathsf' || cmd === 'mathtt') {
          var rm = readRawTextGroup(tokens, pos);
          pos = rm.next;
          return '<mi mathvariant="normal">' + escapeHtml(rm.text) + '</mi>';
        }
        if (cmd === 'mathbf' || cmd === 'textbf' || cmd === 'boldsymbol') {
          var bf = readRawTextGroup(tokens, pos);
          pos = bf.next;
          return '<mi mathvariant="bold">' + escapeHtml(bf.text) + '</mi>';
        }
        if (cmd === 'mathit') {
          return parseGroupOrAtom('italic');
        }
        if (cmd === 'mathcal' || cmd === 'mathbb') {
          var cal = readRawTextGroup(tokens, pos);
          pos = cal.next;
          return '<mi mathvariant="normal">' + escapeHtml(cal.text) + '</mi>';
        }
        if (cmd === 'hat' || cmd === 'bar' || cmd === 'tilde' || cmd === 'vec' || cmd === 'overline') {
          var baseOv = parseGroupOrAtom(variant);
          var accCh = cmd === 'hat' ? '^' : (cmd === 'tilde' ? '~' : (cmd === 'vec' ? '\u2192' : '\u00AF'));
          return '<mover accent="true">' + baseOv + '<mo>' + escapeHtml(accCh) + '</mo></mover>';
        }
        if (OPERATOR_NAME_SET[cmd]) {
          return '<mi mathvariant="normal">' + escapeHtml(cmd) + '</mi>';
        }
        if (GREEK_MAP[cmd]) {
          return '<mi>' + escapeHtml(GREEK_MAP[cmd]) + '</mi>';
        }
        if (SYMBOL_MI_MAP[cmd]) {
          return '<mi>' + escapeHtml(SYMBOL_MI_MAP[cmd]) + '</mi>';
        }
        if (SYMBOL_OP_MAP[cmd]) {
          return '<mo>' + escapeHtml(SYMBOL_OP_MAP[cmd]) + '</mo>';
        }
        return '<mi mathvariant="normal">' + escapeHtml(cmd) + '</mi>';
      }

      consume();
      return '';
    }

    function parseItem(variant) {
      var base = parseAtom(variant);
      if (!base) return '';
      var sub = null;
      var sup = null;
      while (peek() && peek().type === 'sym' && (peek().val === '_' || peek().val === '^')) {
        var op = consume().val;
        var arg = parseGroupOrAtom(variant);
        if (op === '_') sub = arg;
        else sup = arg;
      }
      if (sub !== null && sup !== null) {
        return '<msubsup>' + base + sub + sup + '</msubsup>';
      }
      if (sub !== null) {
        return '<msub>' + base + sub + '</msub>';
      }
      if (sup !== null) {
        return '<msup>' + base + sup + '</msup>';
      }
      return base;
    }

    function parseSequence(stopAt, variant) {
      var parts = [];
      while (pos < tokens.length) {
        var t = peek();
        if (stopAt === '}' && t.type === 'sym' && t.val === '}') break;
        if (stopAt === ']' && t.type === 'sym' && t.val === ']') break;
        if (stopAt === '\\right' && t.type === 'cmd' && t.val === 'right') break;
        if (t.type === 'sym' && t.val === '}') {
          // Stray closing brace: consume to avoid infinite loop
          consume();
          continue;
        }
        if (t.type === 'cmd' && t.val === 'right') {
          // Stray \right without matching \left
          consume();
          if (peek()) consume();
          continue;
        }
        var item = parseItem(variant);
        if (item) parts.push(item);
      }
      return parts.join('');
    }

    var body = parseSequence(null, null);
    var disp = displayMode ? 'block' : 'inline';
    return '<math xmlns="http://www.w3.org/1998/Math/MathML" display="' + disp + '"><mrow>' + body + '</mrow></math>';
  }

  // =========================================================================
  // Core Render API (Cached KaTeX -> MathML Core Fallback)
  // =========================================================================
  function renderTex(tex, displayMode) {
    var src = String(tex === undefined || tex === null ? '' : tex).trim();
    if (!src) return '';
    var isDisplay = Boolean(displayMode);
    var useKatex = isKatexAvailable();
    var key = (isDisplay ? 'D:' : 'I:') + (useKatex ? 'K:' : 'M:') + src;
    var hit = cacheGet(key);
    if (hit !== undefined) return hit;

    var inner = '';
    if (useKatex) {
      try {
        inner = root.katex.renderToString(src, {
          displayMode: isDisplay,
          throwOnError: false,
          strict: 'ignore',
          trust: false,
          output: 'htmlAndMathml'
        });
      } catch (err) {
        inner = texToMathML(src, isDisplay);
      }
    } else {
      inner = texToMathML(src, isDisplay);
    }

    var out = '<span class="attn-math ' + (isDisplay ? 'attn-math-display' : 'attn-math-inline') + '">' + inner + '</span>';
    cacheSet(key, out);
    return out;
  }

  function renderInline(tex) {
    return renderTex(tex, false);
  }

  function renderDisplay(tex) {
    return renderTex(tex, true);
  }

  // =========================================================================
  // Explicit Delimiter Parser ($...$ and $$...$$) with Strict HTML Escaping
  // =========================================================================
  function parseAutoSegments(str) {
    var segs = [];
    var n = str.length;
    var i = 0;
    var buf = '';
    var hasMath = false;

    function flushProse() {
      if (buf) {
        segs.push({ type: 'text', val: buf });
        buf = '';
      }
    }

    while (i < n) {
      var ch = str.charAt(i);
      if (ch === '\\' && i + 1 < n && str.charAt(i + 1) === '$') {
        buf += '$';
        i += 2;
        continue;
      }
      if (ch === '$') {
        // Display math: $$...$$
        if (i + 1 < n && str.charAt(i + 1) === '$') {
          var closeDisp = str.indexOf('$$', i + 2);
          if (closeDisp > i + 2) {
            flushProse();
            segs.push({ type: 'display', val: str.slice(i + 2, closeDisp) });
            hasMath = true;
            i = closeDisp + 2;
            continue;
          }
          buf += '$$';
          i += 2;
          continue;
        }

        // Inline math: $...$ (Pandoc/KaTeX style guards against currency "$5 and $10")
        var nextCh = (i + 1 < n) ? str.charAt(i + 1) : '';
        if (nextCh && !/\s/.test(nextCh)) {
          var j = i + 1;
          var found = -1;
          while (j < n) {
            var cj = str.charAt(j);
            if (cj === '\\') {
              j += 2;
              continue;
            }
            if (cj === '$') {
              var prevCh = str.charAt(j - 1);
              var afterCh = (j + 1 < n) ? str.charAt(j + 1) : '';
              if (!/\s/.test(prevCh) && !/[0-9]/.test(afterCh)) {
                found = j;
              }
              break;
            }
            j++;
          }
          if (found > i + 1) {
            flushProse();
            segs.push({ type: 'inline', val: str.slice(i + 1, found) });
            hasMath = true;
            i = found + 1;
            continue;
          }
        }
      }
      buf += ch;
      i++;
    }
    flushProse();
    return { segs: segs, hasMath: hasMath };
  }

  function renderAuto(text) {
    var str = String(text === undefined || text === null ? '' : text);
    if (!str) return '';
    var key = 'A:' + (isKatexAvailable() ? 'K:' : 'M:') + str;
    var hit = cacheGet(key);
    if (hit !== undefined) return hit;

    if (str.indexOf('$') < 0) {
      var plain = escapeHtml(str);
      cacheSet(key, plain);
      return plain;
    }

    var parsed = parseAutoSegments(str);
    var out = [];
    for (var i = 0; i < parsed.segs.length; i++) {
      var seg = parsed.segs[i];
      if (seg.type === 'text') {
        out.push(escapeHtml(seg.val));
      } else if (seg.type === 'display') {
        out.push(renderTex(seg.val, true));
      } else {
        out.push(renderTex(seg.val, false));
      }
    }
    var html = out.join('');
    cacheSet(key, html);
    return html;
  }

  // =========================================================================
  // Conservative Domain Prose Upgrader (renderProse)
  // Single-pass scanner: protects URLs, filenames, C++ scoped names, H800*,
  // HTML-escapes all gaps, upgrades whitelisted math tokens without lookbehind.
  // =========================================================================
  var SYMBOL_TEX_MAP = {
    'H_q_loc': 'H_q^{\\mathrm{loc}}',
    'G_min_ridge': 'G_{\\min}^{\\mathrm{ridge}}',
    'N_breakeven': 'N_{\\mathrm{breakeven}}',
    'N_hide': 'N_{\\mathrm{hide}}',
    'R_hide': 'R_{\\mathrm{hide}}',
    'R_HW': 'R_{\\mathrm{HW}}',
    'M_MMA': 'M_{\\mathrm{MMA}}',
    'M_SMEM_bwd': 'M_{\\mathrm{SMEM}}^{\\mathrm{bwd}}',
    'M_KV': 'M_{\\mathrm{KV}}',
    'S_SMEM': 'S_{\\mathrm{SMEM}}',
    'S_max': 'S_{\\max}',
    'S_blk': 'S_{\\mathrm{blk}}',
    'O_buf': 'O_{\\mathrm{buf}}',
    'B_max': 'B_{\\max}',
    'T_act': 'T_{\\mathrm{act}}',
    'T_fetch': 'T_{\\mathrm{fetch}}',
    'T_NVMe': 'T_{\\mathrm{NVMe}}',
    'T_PCIe': 'T_{\\mathrm{PCIe}}',
    'T_win': 'T_{\\mathrm{win}}',
    'Q_hot': 'Q_{\\mathrm{hot}}',
    'G_dec': 'G_{\\mathrm{dec}}',
    'G_local': 'G_{\\mathrm{loc}}',
    'G_loc': 'G_{\\mathrm{loc}}',
    'I_dec': 'I_{\\mathrm{dec}}',
    'P_TC': 'P_{\\mathrm{TC}}',
    'P_MMA': 'P_{\\mathrm{MMA}}',
    'P_BW': 'P_{\\mathrm{BW}}',
    'P_SFU': 'P_{\\mathrm{SFU}}',
    'BW_HBM': 'B_{\\mathrm{HBM}}',
    'BW_eff': 'B_{\\mathrm{eff}}',
    'BW_card': 'B_{\\mathrm{card}}',
    'Bytes_HBM': '\\mathrm{Bytes}_{\\mathrm{HBM}}',
    'C_idx': 'C_{\\mathrm{idx}}',
    'C_kv': 'C_{\\mathrm{kv}}',
    'W_loc': 'W_{\\mathrm{loc}}',
    'L_eff': 'L_{\\mathrm{eff}}',
    'H_kv': 'H_{\\mathrm{kv}}',
    'H_Ik': 'H_{I,k}',
    'H_q': 'H_q',
    'H_I': 'H_I',
    'd_k': 'd_k',
    'd_v': 'd_v',
    'd_R': 'd_R',
    'd_I': 'd_I',
    'd_store': 'd_{\\mathrm{store}}',
    'B_k': 'B_k',
    'B_r': 'B_r',
    'B_c': 'B_c',
    'N_q': 'N_q',
    'N_c': 'N_c',
    'b_rec': 'b_{\\mathrm{rec}}',
    'b_kv': 'b_{\\mathrm{kv}}',
    'c_p': 'c_p',
    'rho_ch': '\\rho_{\\mathrm{ch}}',
    'eta_MMA': '\\eta_{\\mathrm{MMA}}',
    'rho_SFU': '\\rho_{\\mathrm{SFU}}',
    'alpha': '\\alpha',
    'beta': '\\beta',
    'rho': '\\rho',
    'eta': '\\eta'
  };

  // Single-pass master regex (no lookbehind for universal ES5 / Safari / jsc safety):
  //   Group 1: Protected literal tokens (URLs, filenames, scoped::ids, multi-char GPU* like H800*)
  //   Group 2: Compound math expressions
  //   Group 3: Subscripted & Greek domain symbols (word-bounded)
  //   Group 4: Standalone single-letter starred symbols I*, G*, N*
  //   Group 5/6: Microsecond unit after digit ("406 us" / "80 us/L")
  //   Group 7: Standalone Inf / relations (<=, >=, ->)
  var PROSE_RE = new RegExp(
    '(' +
      'https?:\\/\\/[^\\s<>]+' +
      '|[A-Za-z0-9_-]+\\.(?:md|js|css|json|html|woff2)\\b' +
      '|[A-Za-z_][A-Za-z0-9_]*::[A-Za-z0-9_]+' +
      '|[A-Za-z0-9]{2,}\\*' +
    ')' +
    '|(' +
      '\\(d_k\\s*\\+\\s*d_v\\)\\*' +
      '|\\(G\\s*\\/\\s*B_k\\)\\*' +
      '|2\\(d_k\\s*\\+\\s*d_v\\)' +
      '|\\bd_k\\s*\\+\\s*d_v\\b' +
      '|\\bG\\s*\\/\\s*B_k\\b' +
      '|\\bB\\s*\\*\\s*N_q\\s*\\*\\s*H_I\\b' +
      '|\\bN_q\\s*\\*\\s*G\\b' +
      '|\\bB_k\\s*\\*\\s*d_store\\s*\\*\\s*b_kv\\b' +
      '|\\bB_k\\s*\\*\\s*b_rec\\b' +
      '|\\bCP\\s*\\*\\s*BW_card\\b' +
      '|\\bO\\(N\\^2\\)' +
      '|\\bO\\(NW\\)' +
      '|\\bO\\(W\\)' +
      '|\\bO\\(N\\)' +
      '|\\bO\\(1\\)' +
      '|\\bQK\\^T\\b' +
      '|\\bN\\s*->\\s*Inf\\b' +
      '|\\b2\\^16\\b' +
      '|\\b2\\^10\\b' +
      '|\\b10\\^12\\b' +
      '|\\b10\\^9\\b' +
      '|\\b10\\^4\\b' +
      '|\\b(?:BF16|FP8)@1e3\\b' +
    ')' +
    '|\\b(' +
      'H_q_loc|G_min_ridge|N_breakeven|M_SMEM_bwd|Bytes_HBM' +
      '|N_hide|R_hide|R_HW|M_MMA|M_KV|S_SMEM|S_max|S_blk|O_buf|B_max' +
      '|T_act|T_fetch|T_NVMe|T_PCIe|T_win|Q_hot|G_dec|G_local|G_loc' +
      '|I_dec|P_TC|P_MMA|P_BW|P_SFU|BW_HBM|BW_eff|BW_card' +
      '|C_idx|C_kv|W_loc|L_eff|H_kv|H_Ik|H_q|H_I' +
      '|d_store|d_k|d_v|d_R|d_I|B_k|B_r|B_c|N_q|N_c' +
      '|b_rec|b_kv|c_p|rho_ch|eta_MMA|rho_SFU' +
      '|alpha|beta|rho|eta' +
    ')\\b' +
    '|\\b([IGN]\\*)' +
    '|(\\d)\\s+us(\\/L)?(?![A-Za-z0-9_])' +
    '|(\\bInf\\b|<=|>=|->)',
    'g'
  );

  function mapCompoundToTex(expr) {
    var compact = expr.replace(/\s+/g, '');
    if (compact === '(d_k+d_v)*') return '(d_k + d_v)^*';
    if (compact === '(G/B_k)*') return '(G / B_k)^*';
    if (compact === '2(d_k+d_v)') return '2(d_k + d_v)';
    if (compact === 'd_k+d_v') return 'd_k + d_v';
    if (compact === 'G/B_k') return 'G / B_k';
    if (compact === 'B*N_q*H_I') return 'B \\cdot N_q \\cdot H_I';
    if (compact === 'N_q*G') return 'N_q \\cdot G';
    if (compact === 'B_k*d_store*b_kv') return 'B_k \\cdot d_{\\mathrm{store}} \\cdot b_{\\mathrm{kv}}';
    if (compact === 'B_k*b_rec') return 'B_k \\cdot b_{\\mathrm{rec}}';
    if (compact === 'CP*BW_card') return '\\mathrm{CP} \\cdot B_{\\mathrm{card}}';
    if (compact === 'O(N^2)') return 'O(N^2)';
    if (compact === 'O(NW)') return 'O(NW)';
    if (compact === 'O(W)') return 'O(W)';
    if (compact === 'O(N)') return 'O(N)';
    if (compact === 'O(1)') return 'O(1)';
    if (compact === 'QK^T') return 'QK^\\top';
    if (compact === 'N->Inf') return 'N \\to \\infty';
    if (compact === '2^16') return '2^{16}';
    if (compact === '2^10') return '2^{10}';
    if (compact === '10^12') return '10^{12}';
    if (compact === '10^9') return '10^9';
    if (compact === '10^4') return '10^4';
    if (compact === 'BF16@1e3') return '\\mathrm{BF16}@10^3';
    if (compact === 'FP8@1e3') return '\\mathrm{FP8}@10^3';
    return expr;
  }

  function renderProse(text) {
    var str = String(text === undefined || text === null ? '' : text);
    if (!str) return '';
    var key = 'P:' + (isKatexAvailable() ? 'K:' : 'M:') + str;
    var hit = cacheGet(key);
    if (hit !== undefined) return hit;

    // If caller already embedded explicit $...$ or $$...$$ delimiters, delegate to renderAuto
    if (str.indexOf('$') >= 0) {
      var parsed = parseAutoSegments(str);
      if (parsed.hasMath) {
        var autoHtml = renderAuto(str);
        cacheSet(key, autoHtml);
        return autoHtml;
      }
    }

    var out = [];
    var lastIdx = 0;
    PROSE_RE.lastIndex = 0;
    var m;

    while ((m = PROSE_RE.exec(str)) !== null) {
      if (m.index > lastIdx) {
        out.push(escapeHtml(str.slice(lastIdx, m.index)));
      }
      if (m[1]) {
        // Protected literal token: keep exact plain text (escaped)
        out.push(escapeHtml(m[1]));
      } else if (m[2]) {
        out.push(renderTex(mapCompoundToTex(m[2]), false));
      } else if (m[3]) {
        out.push(renderTex(SYMBOL_TEX_MAP[m[3]] || m[3], false));
      } else if (m[4]) {
        // Single-letter starred symbol: ensure preceding char is not '_' (word boundary already excludes alnum)
        var prevChar = m.index > 0 ? str.charAt(m.index - 1) : '';
        if (prevChar === '_') {
          out.push(escapeHtml(m[4]));
        } else {
          out.push(renderTex(m[4].charAt(0) + '^*', false));
        }
      } else if (m[5]) {
        out.push(escapeHtml(m[5]) + ' ' + renderTex(m[6] ? '\\mu\\mathrm{s/L}' : '\\mu\\mathrm{s}', false));
      } else if (m[7]) {
        var rel = m[7];
        var relTex = (rel === '<=') ? '\\le' : (rel === '>=' ? '\\ge' : (rel === '->' ? '\\to' : '\\infty'));
        out.push(renderTex(relTex, false));
      }
      lastIdx = PROSE_RE.lastIndex;
    }

    if (lastIdx < str.length) {
      out.push(escapeHtml(str.slice(lastIdx)));
    }

    var html = out.join('');
    cacheSet(key, html);
    return html;
  }

  // =========================================================================
  // DOM Hydration, Async KaTeX Upgrade Hook & Plain-Text Stripper
  // =========================================================================
  function hydrateDom(rootEl) {
    var container = rootEl || (typeof document !== 'undefined' ? document : null);
    if (!container || typeof container.querySelectorAll !== 'function') return 0;

    var engineTag = isKatexAvailable() ? 'katex' : 'mathml';
    var count = 0;

    var inlineNodes = container.querySelectorAll('[data-latex]');
    for (var i = 0; i < inlineNodes.length; i++) {
      var el = inlineNodes[i];
      var tex = el.getAttribute('data-latex');
      if (!tex) continue;
      if (el.getAttribute('data-latex-rendered') === engineTag) continue;
      el.innerHTML = renderTex(tex, false);
      el.setAttribute('data-latex-rendered', engineTag);
      count++;
    }

    var dispNodes = container.querySelectorAll('[data-latex-display]');
    for (var j = 0; j < dispNodes.length; j++) {
      var del = dispNodes[j];
      var dtex = del.getAttribute('data-latex-display');
      if (!dtex) continue;
      if (del.getAttribute('data-latex-rendered') === engineTag) continue;
      del.innerHTML = renderTex(dtex, true);
      del.setAttribute('data-latex-rendered', engineTag);
      count++;
    }

    return count;
  }

  function onKatexReady() {
    clearCache();
    if (typeof document !== 'undefined') {
      hydrateDom(document);
    }
    if (ns.App && typeof ns.App.recalculate === 'function') {
      try {
        ns.App.recalculate();
      } catch (err) {
        // Ignore if app has not finished bootstrapping yet
      }
    }
  }

  function stripLatex(str) {
    var s = String(str === undefined || str === null ? '' : str);
    if (!s) return '';
    s = s
      .replace(/\\\$/g, '\u0001DOLLAR\u0001')
      .replace(/\$\$([\s\S]*?)\$\$/g, '$1')
      .replace(/\$([^$]+)\$/g, '$1');

    // Unwrap font/text commands first (handles nested braces inside \frac)
    for (var pass = 0; pass < 4; pass++) {
      var prev = s;
      s = s.replace(/\\(?:mathrm|text|mbox|mathbf|textbf|boldsymbol|mathit|mathsf|mathtt|mathcal|mathbb|operatorname)\s*\{([^{}]*)\}/g, '$1');
      if (s === prev) break;
    }

    // Unwrap single-level braces around subscripts/superscripts so nested \frac resolves cleanly
    for (var fpass = 0; fpass < 4; fpass++) {
      var fprev = s;
      s = s
        .replace(/([_^])\{([^{}]+)\}/g, '$1$2')
        .replace(/\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}/g, '($1)/($2)')
        .replace(/\\sqrt\s*\[([^\]]+)\]\s*\{([^{}]+)\}/g, 'root($1, $2)')
        .replace(/\\sqrt\s*\{([^{}]+)\}/g, 'sqrt($1)');
      if (s === fprev) break;
    }

    return s
      .replace(/\\(?:left|right|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|biggl|biggr)\s*/g, '')
      .replace(/\^\*/g, '*')
      .replace(/\\(?:le|leq)\b/g, '<=')
      .replace(/\\(?:ge|geq)\b/g, '>=')
      .replace(/\\(?:ne|neq)\b/g, '!=')
      .replace(/\\(?:to|rightarrow|Rightarrow|Longrightarrow)\b/g, '->')
      .replace(/\\times\b/g, 'x')
      .replace(/\\cdot\b/g, '*')
      .replace(/\\infty\b/g, 'Inf')
      .replace(/\\top\b/g, 'T')
      .replace(/\\alpha\b/g, 'alpha')
      .replace(/\\beta\b/g, 'beta')
      .replace(/\\eta\b/g, 'eta')
      .replace(/\\rho\b/g, 'rho')
      .replace(/\\kappa\b/g, 'kappa')
      .replace(/\\mu\b/g, 'u')
      .replace(/\\Delta\b/g, 'Delta')
      .replace(/\\varepsilon\b|\\epsilon\b/g, 'eps')
      .replace(/\\lceil\b/g, 'ceil(')
      .replace(/\\rceil\b/g, ')')
      .replace(/\\lfloor\b/g, 'floor(')
      .replace(/\\rfloor\b/g, ')')
      .replace(/\\(?:quad|qquad|enspace)\b/g, ' ')
      .replace(/\\[,;:! ]/g, '')
      .replace(/\\%/g, '%')
      .replace(/\\([A-Za-z]+)/g, '$1')
      .replace(/[{}]/g, '')
      .replace(/\s+/g, ' ')
      .replace(/\u0001DOLLAR\u0001/g, '$')
      .trim();
  }

  var Latex = {
    isKatexAvailable: isKatexAvailable,
    renderTex: renderTex,
    renderInline: renderInline,
    renderDisplay: renderDisplay,
    renderAuto: renderAuto,
    renderProse: renderProse,
    hydrateDom: hydrateDom,
    onKatexReady: onKatexReady,
    stripLatex: stripLatex
  };

  ns.Latex = Latex;

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = Latex;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
