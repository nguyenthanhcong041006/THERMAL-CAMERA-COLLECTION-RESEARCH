/* UTi120 Thermal — web client
 * Receives binary frames over WebSocket (normalised uint8 image + int16
 * temperature map), colourises them with the selected palette and draws all
 * overlays / measurements client-side.
 */
(() => {
  "use strict";

  // ------------------------------------------------------------------ utils
  const $ = (id) => document.getElementById(id);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const store = {
    load() { try { return JSON.parse(localStorage.getItem("uti120web") || "{}"); } catch { return {}; } },
    save(obj) { try { localStorage.setItem("uti120web", JSON.stringify(obj)); } catch { /* ignore */ } },
  };
  const tsName = () => {
    const d = new Date(), p = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
  };
  function download(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }
  function toast(msg, kind = "", ms = 3200) {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    $("toasts").appendChild(el);
    setTimeout(() => el.remove(), ms);
  }

  // ------------------------------------------------------------------ state
  const saved = store.load();
  const S = {
    cfg: null,
    luts: [],
    ws: null,
    status: { state: "starting", settings: {} },
    settings: {},
    frame: null,            // {meta, w, h, norm, temps}
    lastFrameAt: 0,
    dirty: true,
    palette: saved.palette ?? 5,
    view: "single",
    smooth: saved.smooth ?? true,
    unit: saved.unit ?? "C",
    theme: saved.theme ?? "dark",
    ov: Object.assign({ cross: true, minmax: true, scale: true, cursor: true }, saved.ov || {}),
    iso: Object.assign({ on: false, mode: "above", thr: 40, color: "#00ff9c" }, saved.iso || {}),
    alarm: Object.assign({ source: "global_max", highOn: false, high: 60, lowOn: false, low: 0, hyst: 0.5, sound: true }, saved.alarm || {}),
    alarmState: { high: false, low: false },
    probes: [],
    roi: null,
    drag: null,
    mouse: null,
    layouts: [],
    offs: {},
    scaleRange: null,
    orientKey: null,
    graph: { samples: [], win: saved.graphWin ?? 300, paused: false, hidden: new Set(saved.graphHidden || []) },
    rec: null,
    capturing: false,
  };
  const persist = () => store.save({
    palette: S.palette, smooth: S.smooth, unit: S.unit, theme: S.theme, ov: S.ov, iso: S.iso,
    alarm: S.alarm, graphWin: S.graph.win, graphHidden: [...S.graph.hidden],
  });
  const markDirty = () => { S.dirty = true; };

  const unitConv = (c) => (S.unit === "F" ? c * 9 / 5 + 32 : c);
  const fmt = (c, digits = 1) => (c == null || !isFinite(c) ? "—" : `${unitConv(c).toFixed(digits)}°${S.unit}`);

  // ------------------------------------------------------------- websocket
  function send(obj) {
    if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(obj));
  }
  const setSetting = (key, value) => {
    if ((key === "rotation" || key === "flip") && S.settings[key] !== value) {
      S.probes = []; S.roi = null; renderProbeList(); updateRoiCard(); // coordinates no longer valid
    }
    S.settings = Object.assign({}, S.settings, { [key]: value }); // optimistic, server echoes back
    send({ cmd: "set", key, value });
  };

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    S.ws = ws;
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") onText(JSON.parse(ev.data));
      else onFrame(ev.data);
    };
    ws.onclose = () => {
      setStatus({ state: "offline", message: "Mất kết nối tới máy chủ — đang thử lại..." });
      setTimeout(connect, 1500);
    };
  }

  function onText(msg) {
    if (msg.type === "status") setStatus(msg);
    else if (msg.type === "record") onRecord(msg);
    else if (msg.type === "error") toast(msg.message, "error");
  }

  const decoder = new TextDecoder();
  function onFrame(buf) {
    const dv = new DataView(buf);
    const n = dv.getUint32(0, true);
    const meta = JSON.parse(decoder.decode(new Uint8Array(buf, 4, n)));
    const w = meta.w, h = meta.h, px = w * h;
    const norm = new Uint8Array(buf, 4 + n, px);
    const raw = new Int16Array(buf.slice(4 + n + px, 4 + n + px + px * 2));
    const temps = new Float32Array(px);
    const inv = 1 / meta.scale;
    for (let i = 0; i < px; i++) temps[i] = raw[i] * inv;

    const key = `${w}x${h}`;
    if (S.frame && (S.frame.w !== w || S.frame.h !== h)) S.offs = {};
    if (S.orientKey !== key) updateViewerAspect(w, h);
    S.orientKey = key;
    S.frame = { meta, w, h, norm, temps };
    S.lastFrameAt = performance.now();
    S.scaleRange = estimateScale(norm, temps);
    markDirty();
    updateOverlay();
    checkAlarm();
  }

  // ------------------------------------------------------------- status
  const STATE_TEXT = {
    starting: "Đang khởi động", searching: "Đang tìm camera", initializing: "Đang khởi tạo",
    streaming: "Đang hoạt động", calibrating: "Đang hiệu chuẩn", error: "Lỗi", offline: "Mất kết nối",
  };
  function setStatus(st) {
    const prev = S.settings;
    S.status = Object.assign({}, S.status, st);
    $("statusPill").dataset.state = S.status.state;
    $("statusText").textContent = S.status.message || STATE_TEXT[S.status.state] || S.status.state;
    $("statusPill").title = S.status.message || "";
    if (st.device) {
      const d = st.device;
      $("deviceLabel").textContent = d.model ? `${d.vendor && d.vendor !== "-" ? d.vendor + " " : ""}${d.model}` : "Camera nhiệt UNI-T";
      $("kvModel").textContent = d.model || "—";
      $("kvSerial").textContent = d.serial || "—";
      $("kvFw").textContent = d.sw_version ? `SW ${d.sw_version} · HW ${d.hw_version || "?"}` : "—";
    }
    if (st.settings) {
      S.settings = st.settings;
      if (S.cfg && st.settings.palette !== undefined && st.settings.palette !== S.palette) setPalette(st.settings.palette, false);
      syncSettingsUI();
      if (prev && (prev.rotation !== st.settings.rotation || prev.flip !== st.settings.flip) && prev.rotation !== undefined) {
        S.probes = []; S.roi = null; renderProbeList(); updateRoiCard();
      }
    }
    updateOverlay();
  }

  function updateOverlay() {
    const ov = $("viewerOverlay");
    const st = S.status.state;
    const fresh = S.frame && performance.now() - S.lastFrameAt < 3000;
    const show = !fresh || st === "offline" || st === "error" || st === "searching";
    ov.classList.toggle("hidden", !show);
    ov.classList.toggle("error", st === "error" || st === "offline");
    if (!show) return;
    const titles = {
      starting: "Đang khởi động...", searching: "Đang tìm camera UTi120...", initializing: "Đang khởi tạo camera...",
      calibrating: "Đang hiệu chuẩn...", streaming: "Đang chờ khung hình...", error: "Có lỗi xảy ra", offline: "Mất kết nối tới máy chủ",
    };
    $("overlayTitle").textContent = titles[st] || "Đang chờ...";
    let sub = S.status.message || "";
    if (st === "searching") sub += " — Kiểm tra: cắm thẳng vào máy (không qua hub), thử lật đầu USB-C, driver WinUSB đã cài bằng Zadig, và đã tắt ứng dụng desktop.";
    if (st === "offline") sub = "Kiểm tra cửa sổ dòng lệnh của server còn chạy không.";
    $("overlaySub").textContent = sub;
  }
  function updateCalBadge() {
    const fresh = S.frame && performance.now() - S.lastFrameAt < 15000;
    $("calBadge").hidden = !(S.status.state === "calibrating" && fresh);
  }
  setInterval(() => { updateOverlay(); updateCalBadge(); }, 500);

  // ------------------------------------------------------------- settings UI
  function syncSettingsUI() {
    const s = S.settings, active = document.activeElement;
    const setVal = (el, v) => { if (el !== active) el.value = v; };
    setVal($("emissRange"), s.emissivity);
    $("emissOut").textContent = Number(s.emissivity).toFixed(2);
    syncPresetSelect(s.emissivity);
    setVal($("ambientInput"), s.ambient_temp);
    setVal($("brightRange"), s.brightness); $("brightOut").textContent = s.brightness;
    setVal($("contrastRange"), s.contrast); $("contrastOut").textContent = s.contrast;
    setVal($("tffRange"), s.tff_std); $("tffOut").textContent = s.tff_std;
    $("optLock").checked = !!s.lock_range;
    $("chipLock").classList.toggle("active", !!s.lock_range);
    $("optFlip").checked = !!s.flip;
    $("chipFlip").classList.toggle("active", !!s.flip);
    $("rotLabel").textContent = `${s.rotation}°`;
    $("chipRotate").classList.toggle("active", s.rotation !== 0);
    document.querySelectorAll("#rotSeg .seg-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.rot) === s.rotation));
    document.querySelectorAll(".calSel").forEach((el) => { if (el !== active && s.cal_interval !== undefined) el.value = String(s.cal_interval); });
  }

  function syncPresetSelect(e) {
    const sel = $("emissPreset");
    const cur = sel.selectedOptions[0];
    if (cur && cur.value !== "" && Math.abs(Number(cur.dataset.v) - e) < 0.001) return;
    const match = [...sel.options].find((o) => o.value !== "" && Math.abs(Number(o.dataset.v) - e) < 0.001);
    sel.value = match ? match.value : "";
  }

  function throttle(fn, ms) {
    let t = 0, pending = null, timer = null;
    return (...args) => {
      const now = Date.now();
      pending = args;
      if (now - t >= ms) { t = now; fn(...args); pending = null; }
      else if (!timer) {
        timer = setTimeout(() => { timer = null; t = Date.now(); if (pending) fn(...pending); pending = null; }, ms - (now - t));
      }
    };
  }

  function bindControls() {
    // emissivity
    const sendEmiss = throttle((v) => setSetting("emissivity", v), 60);
    $("emissRange").addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("emissOut").textContent = v.toFixed(2);
      syncPresetSelect(v);
      sendEmiss(v);
    });
    $("emissPreset").addEventListener("change", (e) => {
      const opt = e.target.selectedOptions[0];
      if (opt && opt.value !== "") setSetting("emissivity", Number(opt.dataset.v));
    });
    $("ambientInput").addEventListener("change", (e) => setSetting("ambient_temp", Number(e.target.value)));

    const bindRange = (id, out, key) => {
      const sender = throttle((v) => setSetting(key, v), 50);
      $(id).addEventListener("input", (e) => { $(out).textContent = e.target.value; sender(Number(e.target.value)); });
    };
    bindRange("brightRange", "brightOut", "brightness");
    bindRange("contrastRange", "contrastOut", "contrast");
    bindRange("tffRange", "tffOut", "tff_std");

    $("optLock").addEventListener("change", (e) => setSetting("lock_range", e.target.checked));
    $("chipLock").addEventListener("click", toggleLock);
    $("optFlip").addEventListener("change", (e) => setSetting("flip", e.target.checked));
    $("chipFlip").addEventListener("click", () => setSetting("flip", !S.settings.flip));
    $("chipRotate").addEventListener("click", rotate);
    document.querySelectorAll("#rotSeg .seg-btn").forEach((b) => b.addEventListener("click", () => setSetting("rotation", Number(b.dataset.rot))));
    $("btnResetImg").addEventListener("click", () => send({ cmd: "reset" }));

    $("optSmooth").checked = S.smooth;
    $("optSmooth").addEventListener("change", (e) => { S.smooth = e.target.checked; persist(); markDirty(); });

    // overlays
    const ovMap = { ovCross: "cross", ovMinMax: "minmax", ovScale: "scale", ovCursor: "cursor" };
    for (const [id, k] of Object.entries(ovMap)) {
      $(id).checked = S.ov[k];
      $(id).addEventListener("change", (e) => { S.ov[k] = e.target.checked; persist(); markDirty(); });
    }
    segBind("unitSeg", "unit", S.unit, (v) => { S.unit = v; persist(); markDirty(); refreshStats(true); drawGraph(); });

    // view
    document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));

    // isotherm
    $("isoOn").checked = S.iso.on;
    $("isoRange").value = S.iso.thr;
    $("isoOut").textContent = `${Number(S.iso.thr).toFixed(1)}°C`;
    $("isoColor").value = S.iso.color;
    $("isoOn").addEventListener("change", (e) => { S.iso.on = e.target.checked; persist(); markDirty(); });
    $("isoRange").addEventListener("input", (e) => { S.iso.thr = Number(e.target.value); $("isoOut").textContent = `${S.iso.thr.toFixed(1)}°C`; persist(); markDirty(); });
    $("isoColor").addEventListener("input", (e) => { S.iso.color = e.target.value; persist(); markDirty(); });
    segBind("isoModeSeg", "iso", S.iso.mode, (v) => { S.iso.mode = v; persist(); markDirty(); });

    // alarm
    const a = S.alarm;
    $("alarmHighOn").checked = a.highOn; $("alarmHigh").value = a.high;
    $("alarmLowOn").checked = a.lowOn; $("alarmLow").value = a.low;
    $("alarmHyst").value = a.hyst; $("alarmSound").checked = a.sound;
    const alarmChanged = () => {
      a.highOn = $("alarmHighOn").checked; a.high = Number($("alarmHigh").value);
      a.lowOn = $("alarmLowOn").checked; a.low = Number($("alarmLow").value);
      a.hyst = Math.max(0, Number($("alarmHyst").value) || 0); a.sound = $("alarmSound").checked;
      a.source = $("alarmSource").value;
      S.alarmState = { high: false, low: false };
      ensureAudio();
      persist(); updateAlarmBadge(); checkAlarm();
    };
    ["alarmHighOn", "alarmHigh", "alarmLowOn", "alarmLow", "alarmHyst", "alarmSound", "alarmSource"].forEach((id) => $(id).addEventListener("change", alarmChanged));

    // probes / roi
    $("btnClearProbes").addEventListener("click", () => { S.probes = []; renderProbeList(); markDirty(); });
    $("btnClearRoi").addEventListener("click", clearRoi);

    // actions
    $("btnCapture").addEventListener("click", takePhoto);
    $("btnRecord").addEventListener("click", toggleRecording);
    $("btnShutter").addEventListener("click", shutter);
    $("btnShutter2").addEventListener("click", shutter);
    $("btnNuc").addEventListener("click", () => { send({ cmd: "nuc" }); toast("Đang chạy NUC đầy đủ..."); });
    $("btnHelp").addEventListener("click", () => $("helpDialog").showModal());
    $("btnTheme").addEventListener("click", () => { S.theme = S.theme === "dark" ? "light" : "dark"; applyTheme(); persist(); drawGraph(); });

    // graph
    document.querySelectorAll("[data-win]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.win) === S.graph.win);
      b.addEventListener("click", () => {
        S.graph.win = Number(b.dataset.win);
        document.querySelectorAll("[data-win]").forEach((x) => x.classList.toggle("active", x === b));
        persist(); drawGraph();
      });
    });
    $("btnGraphPause").addEventListener("click", () => {
      S.graph.paused = !S.graph.paused;
      $("btnGraphPause").textContent = S.graph.paused ? "Tiếp tục" : "Tạm dừng";
    });
    $("btnGraphClear").addEventListener("click", () => { S.graph.samples = []; drawGraph(); });
    $("btnGraphCsv").addEventListener("click", exportCsv);
    $("graphCard").addEventListener("toggle", () => setTimeout(resizeGraph, 0));
  }

  function segBind(segId, attr, initial, onChange) {
    const btns = document.querySelectorAll(`#${segId} .seg-btn`);
    btns.forEach((b) => {
      b.classList.toggle("active", b.dataset[attr] === initial);
      b.addEventListener("click", () => {
        btns.forEach((x) => x.classList.toggle("active", x === b));
        onChange(b.dataset[attr]);
      });
    });
  }

  function applyTheme() {
    document.documentElement.dataset.theme = S.theme;
  }

  const toggleLock = () => setSetting("lock_range", !S.settings.lock_range);
  const rotate = () => setSetting("rotation", ((S.settings.rotation || 0) + 90) % 360);
  const shutter = () => { send({ cmd: "shutter" }); toast("Đang hiệu chuẩn màn trập..."); };

  function setView(v) {
    S.view = v;
    document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("active", b.dataset.view === v));
    if (S.frame) updateViewerAspect(S.frame.w, S.frame.h);
    markDirty();
  }

  function updateViewerAspect(w, h) {
    const viewer = $("viewer");
    viewer.style.aspectRatio = S.view === "mosaic" ? `${w * 3} / ${h * 2}` : `${w} / ${h}`;
  }

  // ------------------------------------------------------------- palettes
  function buildPalettes() {
    const list = $("paletteList");
    list.innerHTML = "";
    S.luts = S.cfg.palettes.map((p) => {
      const lut = new Uint8Array(768);
      p.lut.forEach((c, i) => { lut[i * 3] = c[0]; lut[i * 3 + 1] = c[1]; lut[i * 3 + 2] = c[2]; });
      return lut;
    });
    const VI = { "Iron": "Iron (sắt nung)", "Rainbow": "Cầu vồng", "White Hot": "Trắng = nóng", "Black Hot": "Đen = nóng", "Jet": "Jet", "Inferno": "Inferno" };
    S.cfg.palettes.forEach((p, i) => {
      const b = document.createElement("button");
      b.className = "palette-btn";
      b.dataset.idx = i;
      const stops = [0, 32, 64, 96, 128, 160, 192, 224, 255].map((k) => `rgb(${p.lut[k].join(",")}) ${(k / 255 * 100).toFixed(0)}%`);
      b.innerHTML = `<span class="swatch" style="background:linear-gradient(90deg,${stops.join(",")})"></span><span>${VI[p.name] || p.name}</span>`;
      b.addEventListener("click", () => setPalette(i));
      list.appendChild(b);
    });
    const p = S.settings.palette !== undefined ? S.settings.palette : S.palette;
    setPalette(clamp(p, 0, S.cfg.palettes.length - 1), false);
  }

  function setPalette(i, sync = true) {
    const n = S.cfg.palettes.length;
    S.palette = ((i % n) + n) % n;
    document.querySelectorAll(".palette-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.idx) === S.palette));
    // the palette is a server setting: photos and recordings use it too
    if (sync && S.settings.palette !== S.palette) setSetting("palette", S.palette);
    persist();
    markDirty();
  }

  // ------------------------------------------------------------- rendering
  const canvas = $("view");
  const ctx = canvas.getContext("2d");
  let dpr = window.devicePixelRatio || 1;

  function resizeCanvas() {
    dpr = window.devicePixelRatio || 1;
    const r = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; markDirty(); }
  }
  new ResizeObserver(resizeCanvas).observe($("viewer"));

  function getOff(p, w, h) {
    let o = S.offs[p];
    if (!o || o.w !== w || o.h !== h) {
      const c = document.createElement("canvas");
      c.width = w; c.height = h;
      const cx = c.getContext("2d");
      o = { canvas: c, ctx: cx, img: cx.createImageData(w, h), w, h };
      S.offs[p] = o;
    }
    return o;
  }

  function hexToRgb(hex) {
    const v = parseInt(hex.slice(1), 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }

  function colorize(p) {
    const f = S.frame;
    const o = getOff(p, f.w, f.h);
    const d = o.img.data, lut = S.luts[p], n = f.norm, t = f.temps;
    const iso = S.iso.on, above = S.iso.mode === "above", thr = S.iso.thr;
    const [ir, ig, ib] = hexToRgb(S.iso.color);
    for (let i = 0, j = 0; i < n.length; i++, j += 4) {
      if (iso && (above ? t[i] >= thr : t[i] <= thr)) {
        d[j] = ir; d[j + 1] = ig; d[j + 2] = ib;
      } else {
        const v = n[i] * 3;
        d[j] = lut[v]; d[j + 1] = lut[v + 1]; d[j + 2] = lut[v + 2];
      }
      d[j + 3] = 255;
    }
    o.ctx.putImageData(o.img, 0, 0);
    return o.canvas;
  }

  // Fit temperature vs normalised value to label the colour scale.
  function estimateScale(norm, temps) {
    let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, tmin = Infinity, tmax = -Infinity;
    for (let i = 0; i < norm.length; i++) {
      const t = temps[i];
      if (t < tmin) tmin = t;
      if (t > tmax) tmax = t;
      const x = norm[i];
      if (x < 3 || x > 252) continue;
      n++; sx += x; sy += t; sxx += x * x; sxy += x * t;
    }
    const den = n * sxx - sx * sx;
    if (n < 50 || Math.abs(den) < 1e-6) return { lo: tmin, hi: tmax };
    const a = (n * sxy - sx * sy) / den, b = (sy - a * sx) / n;
    let lo = b, hi = a * 255 + b;
    if (!isFinite(lo) || !isFinite(hi)) return { lo: tmin, hi: tmax };
    return { lo, hi };
  }

  function fitLayout(rx, ry, rw, rh, w, h) {
    const s = Math.min(rw / w, rh / h);
    return { s, ox: rx + (rw - w * s) / 2, oy: ry + (rh - h * s) / 2, w, h };
  }

  const tempAt = (x, y) => {
    const f = S.frame;
    if (!f || x < 0 || y < 0 || x >= f.w || y >= f.h) return null;
    return f.temps[y * f.w + x];
  };

  function render() {
    S.dirty = false;
    const W = canvas.width, H = canvas.height;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#07080b";
    ctx.fillRect(0, 0, W, H);
    const f = S.frame;
    if (!f || !S.luts.length) return;
    S.layouts = [];
    if (S.view === "mosaic") {
      const cols = 3, rows = 2, gap = 3 * dpr;
      const tw = (W - gap * (cols - 1)) / cols, th = (H - gap * (rows - 1)) / rows;
      S.cfg.palettes.forEach((p, i) => {
        const r = Math.floor(i / cols), c = i % cols;
        const L = fitLayout(c * (tw + gap), r * (th + gap), tw, th, f.w, f.h);
        L.palette = i;
        S.layouts.push(L);
        drawImage(colorize(i), L);
        drawCross(L, true);
        const fs = Math.round(12 * dpr);
        label(p.name + (i === S.palette ? " ✓" : ""), L.ox + 6 * dpr, L.oy + 6 * dpr, { fs, bg: i === S.palette ? "rgba(255,122,26,.9)" : "rgba(0,0,0,.6)" });
        if (S.mouse && S.mouse.tile === i) drawCursor(L);
      });
    } else {
      const L = fitLayout(0, 0, W, H, f.w, f.h);
      L.palette = S.palette;
      S.layouts.push(L);
      drawImage(colorize(S.palette), L);
      if (S.ov.scale) drawScale(L);
      if (S.roi || S.drag) drawRoi(L);
      if (S.ov.minmax) drawMinMax(L);
      if (S.ov.cross) drawCross(L, false);
      drawProbes(L);
      if (!S.capturing && S.mouse && !S.drag) drawCursor(L);
    }
  }

  function drawImage(img, L) {
    ctx.imageSmoothingEnabled = S.smooth;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, L.ox, L.oy, L.w * L.s, L.h * L.s);
  }

  const px = (L, x) => L.ox + (x + 0.5) * L.s;
  const py = (L, y) => L.oy + (y + 0.5) * L.s;

  function label(text, x, y, o = {}) {
    const fs = o.fs || Math.round(13 * dpr);
    ctx.font = `600 ${fs}px system-ui, "Segoe UI", sans-serif`;
    const padX = 6 * dpr, padY = 3.5 * dpr;
    const tw = ctx.measureText(text).width;
    let bw = tw + padX * 2, bh = fs + padY * 2;
    let bx = x, by = y;
    if (o.align === "center") bx = x - bw / 2;
    if (o.align === "right") bx = x - bw;
    if (o.valign === "bottom") by = y - bh;
    if (o.valign === "middle") by = y - bh / 2;
    const b = o.bounds;
    if (b) { bx = clamp(bx, b.x, b.x + b.w - bw); by = clamp(by, b.y, b.y + b.h - bh); }
    ctx.fillStyle = o.bg || "rgba(0,0,0,.62)";
    roundRect(bx, by, bw, bh, 5 * dpr);
    ctx.fill();
    ctx.fillStyle = o.color || "#fff";
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillText(text, bx + padX, by + bh / 2 + 0.5);
  }
  function roundRect(x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }
  const bounds = (L) => ({ x: L.ox + 2 * dpr, y: L.oy + 2 * dpr, w: L.w * L.s - 4 * dpr, h: L.h * L.s - 4 * dpr });

  function strokeTwice(drawFn, color, width) {
    ctx.lineWidth = width + 2 * dpr; ctx.strokeStyle = "rgba(0,0,0,.55)"; drawFn(); ctx.stroke();
    ctx.lineWidth = width; ctx.strokeStyle = color; drawFn(); ctx.stroke();
  }

  function drawCross(L, compact) {
    const f = S.frame;
    const cx = Math.floor(f.w / 2), cy = Math.floor(f.h / 2);
    const x = px(L, cx), y = py(L, cy);
    const r = (compact ? 7 : 12) * dpr, g = 3 * dpr;
    strokeTwice(() => {
      ctx.beginPath();
      ctx.moveTo(x - r, y); ctx.lineTo(x - g, y); ctx.moveTo(x + g, y); ctx.lineTo(x + r, y);
      ctx.moveTo(x, y - r); ctx.lineTo(x, y - g); ctx.moveTo(x, y + g); ctx.lineTo(x, y + r);
    }, "#fff", 1.6 * dpr);
    label(fmt(tempAt(cx, cy)), x + r + 4 * dpr, y, { valign: "middle", bounds: bounds(L), fs: Math.round((compact ? 11 : 13) * dpr) });
  }

  function drawMarker(L, pos, temp, color, up) {
    const x = px(L, pos[0]), y = py(L, pos[1]);
    const s = 7 * dpr;
    ctx.beginPath();
    if (up) { ctx.moveTo(x, y - s); ctx.lineTo(x + s, y + s * .8); ctx.lineTo(x - s, y + s * .8); }
    else { ctx.moveTo(x, y + s); ctx.lineTo(x + s, y - s * .8); ctx.lineTo(x - s, y - s * .8); }
    ctx.closePath();
    ctx.fillStyle = color; ctx.fill();
    ctx.lineWidth = 1.5 * dpr; ctx.strokeStyle = "#fff"; ctx.stroke();
    label(fmt(temp), x + s + 3 * dpr, y, { valign: "middle", bg: color, bounds: bounds(L) });
  }

  function drawMinMax(L) {
    const m = S.frame.meta;
    if (m.max_pos) drawMarker(L, m.max_pos, m.max, "rgba(230,40,50,.92)", true);
    if (m.min_pos) drawMarker(L, m.min_pos, m.min, "rgba(30,120,230,.92)", false);
  }

  function drawProbes(L) {
    S.probes.forEach((p, i) => {
      const x = px(L, p.x), y = py(L, p.y), r = 6 * dpr;
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255,122,26,.95)"; ctx.fill();
      ctx.lineWidth = 1.5 * dpr; ctx.strokeStyle = "#fff"; ctx.stroke();
      ctx.fillStyle = "#fff"; ctx.font = `700 ${Math.round(9 * dpr)}px system-ui, sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(String(i + 1), x, y + 0.5);
      label(fmt(tempAt(p.x, p.y)), x + r + 3 * dpr, y, { valign: "middle", bounds: bounds(L) });
    });
  }

  function roiRect() {
    const r = S.drag && S.drag.moved ? S.drag.rect : S.roi;
    return r;
  }

  function drawRoi(L) {
    const r = roiRect();
    if (!r) return;
    const x = L.ox + r.x1 * L.s, y = L.oy + r.y1 * L.s, w = (r.x2 - r.x1) * L.s, h = (r.y2 - r.y1) * L.s;
    ctx.setLineDash([6 * dpr, 4 * dpr]);
    strokeTwice(() => { ctx.beginPath(); ctx.rect(x, y, w, h); }, "#fff", 1.5 * dpr);
    ctx.setLineDash([]);
    const st = roiStats(r);
    if (st) {
      label(`TB ${fmt(st.avg)} · ▲${fmt(st.max)} · ▼${fmt(st.min)}`, x, y - 3 * dpr, { valign: "bottom", bounds: bounds(L), fs: Math.round(12 * dpr) });
    }
  }

  function drawScale(L) {
    if (!S.scaleRange) return;
    const lut = S.luts[S.palette];
    const iw = L.w * L.s, ih = L.h * L.s;
    const bw = Math.max(10 * dpr, iw * 0.022), bh = ih * 0.56;
    const x = L.ox + iw - bw - 10 * dpr, y = L.oy + (ih - bh) / 2;
    const grad = ctx.createLinearGradient(0, y + bh, 0, y);
    for (let k = 0; k <= 255; k += 15) {
      const v = k * 3;
      grad.addColorStop(k / 255, `rgb(${lut[v]},${lut[v + 1]},${lut[v + 2]})`);
    }
    ctx.fillStyle = grad;
    ctx.fillRect(x, y, bw, bh);
    ctx.lineWidth = 1 * dpr; ctx.strokeStyle = "rgba(255,255,255,.7)";
    ctx.strokeRect(x, y, bw, bh);
    const fs = Math.round(11.5 * dpr);
    label(fmt(S.scaleRange.hi), x - 4 * dpr, y, { align: "right", valign: "middle", fs });
    label(fmt((S.scaleRange.hi + S.scaleRange.lo) / 2), x - 4 * dpr, y + bh / 2, { align: "right", valign: "middle", fs, bg: "rgba(0,0,0,.4)" });
    label(fmt(S.scaleRange.lo), x - 4 * dpr, y + bh, { align: "right", valign: "middle", fs });
    if (S.settings.lock_range) label("🔒", x - 2 * dpr, y - 14 * dpr, { valign: "bottom", fs, bg: "rgba(255,122,26,.85)" });
  }

  function drawCursor(L) {
    if (!S.ov.cursor || !S.mouse) return;
    const t = tempAt(S.mouse.x, S.mouse.y);
    if (t == null) return;
    const x = px(L, S.mouse.x), y = py(L, S.mouse.y);
    ctx.beginPath(); ctx.arc(x, y, 4 * dpr, 0, Math.PI * 2);
    ctx.lineWidth = 1.5 * dpr; ctx.strokeStyle = "#fff"; ctx.stroke();
    label(fmt(t), x + 10 * dpr, y - 10 * dpr, { valign: "bottom", bounds: bounds(L), bg: "rgba(20,20,28,.85)" });
  }

  function loop() {
    if (S.dirty) render();
    requestAnimationFrame(loop);
  }

  // ------------------------------------------------------------- mouse
  function hitTest(ev) {
    const r = canvas.getBoundingClientRect();
    const cx = (ev.clientX - r.left) * dpr, cy = (ev.clientY - r.top) * dpr;
    for (const L of S.layouts) {
      const fx = (cx - L.ox) / L.s, fy = (cy - L.oy) / L.s;
      if (fx >= 0 && fy >= 0 && fx < L.w && fy < L.h) return { L, fx, fy, x: Math.floor(fx), y: Math.floor(fy), cx, cy };
    }
    return null;
  }

  function bindPointer() {
    canvas.addEventListener("pointermove", (ev) => {
      const hit = hitTest(ev);
      S.mouse = hit ? { x: hit.x, y: hit.y, tile: hit.L.palette } : null;
      if (S.drag && hit) {
        const d = S.drag;
        if (Math.hypot(hit.cx - d.cx, hit.cy - d.cy) > 6 * dpr) d.moved = true;
        if (d.moved) {
          const f = S.frame;
          const x2 = clamp(hit.fx, 0, f.w), y2 = clamp(hit.fy, 0, f.h);
          d.rect = {
            x1: Math.floor(Math.min(d.fx, x2)), y1: Math.floor(Math.min(d.fy, y2)),
            x2: Math.ceil(Math.max(d.fx, x2)), y2: Math.ceil(Math.max(d.fy, y2)),
          };
        }
      }
      markDirty();
    });
    canvas.addEventListener("pointerleave", () => { S.mouse = null; markDirty(); });
    canvas.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      const hit = hitTest(ev);
      if (!hit) return;
      if (S.view === "mosaic") { setPalette(hit.L.palette); setView("single"); return; }
      canvas.setPointerCapture(ev.pointerId);
      S.drag = { fx: hit.fx, fy: hit.fy, cx: hit.cx, cy: hit.cy, x: hit.x, y: hit.y, moved: false, rect: null };
    });
    canvas.addEventListener("pointerup", (ev) => {
      const d = S.drag;
      S.drag = null;
      if (!d) return;
      if (d.moved && d.rect && d.rect.x2 - d.rect.x1 >= 2 && d.rect.y2 - d.rect.y1 >= 2) {
        S.roi = d.rect;
        updateRoiCard();
      } else if (!d.moved) {
        addProbe(d.x, d.y);
      }
      markDirty();
    });
    canvas.addEventListener("contextmenu", (ev) => {
      ev.preventDefault();
      const hit = hitTest(ev);
      if (hit && S.probes.length) {
        let best = -1, bd = Infinity;
        S.probes.forEach((p, i) => {
          const dd = Math.hypot(px(hit.L, p.x) - hit.cx, py(hit.L, p.y) - hit.cy);
          if (dd < bd) { bd = dd; best = i; }
        });
        if (bd < 16 * dpr) { S.probes.splice(best, 1); renderProbeList(); markDirty(); return; }
      }
      clearRoi();
    });
  }

  function addProbe(x, y) {
    const max = S.cfg ? S.cfg.max_probes : 10;
    if (S.probes.length >= max) { toast(`Tối đa ${max} điểm đo. Chuột phải để xoá bớt.`); return; }
    S.probes.push({ x, y });
    renderProbeList();
  }

  function clearRoi() { S.roi = null; updateRoiCard(); markDirty(); }

  function roiStats(r) {
    const f = S.frame;
    if (!f || !r) return null;
    let min = Infinity, max = -Infinity, sum = 0, n = 0;
    for (let y = r.y1; y < r.y2; y++) {
      for (let x = r.x1; x < r.x2; x++) {
        const t = f.temps[y * f.w + x];
        if (t < min) min = t;
        if (t > max) max = t;
        sum += t; n++;
      }
    }
    if (!n) return null;
    const cx = Math.floor((r.x1 + r.x2 - 1) / 2), cy = Math.floor((r.y1 + r.y2 - 1) / 2);
    return { min, max, avg: sum / n, center: tempAt(cx, cy), delta: max - min, n };
  }

  // ------------------------------------------------------------- side panels
  function renderProbeList() {
    const ul = $("probeList");
    $("probeCount").textContent = S.probes.length;
    if (!S.probes.length) {
      ul.innerHTML = `<li class="empty">Nhấp lên ảnh để đặt tối đa ${S.cfg ? S.cfg.max_probes : 10} điểm đo.</li>`;
      return;
    }
    ul.innerHTML = "";
    S.probes.forEach((p, i) => {
      const li = document.createElement("li");
      li.innerHTML = `<span class="pid">${i + 1}</span><span class="pos">(${p.x}, ${p.y})</span><span class="ptemp" data-i="${i}">${fmt(tempAt(p.x, p.y))}</span><button title="Xoá điểm">×</button>`;
      li.querySelector("button").addEventListener("click", () => { S.probes.splice(i, 1); renderProbeList(); markDirty(); });
      ul.appendChild(li);
    });
  }

  function updateRoiCard() {
    const st = roiStats(S.roi);
    $("btnClearRoi").hidden = !S.roi;
    if (!st) { $("stRoi").textContent = "Kéo chuột trên ảnh để chọn"; return; }
    $("stRoi").innerHTML = `<div class="roi-grid"><span>Tâm <b>${fmt(st.center)}</b></span><span>TB <b>${fmt(st.avg)}</b></span><span>ΔT <b>${(unitConv(st.delta) - unitConv(0)).toFixed(1)}°${S.unit}</b></span><span>Max <b style="color:var(--hot)">${fmt(st.max)}</b></span><span>Min <b style="color:var(--cold)">${fmt(st.min)}</b></span><span class="muted">${st.n} px</span></div>`;
  }

  let lastStats = 0;
  function refreshStats(force = false) {
    const now = performance.now();
    if (!force && now - lastStats < 250) return;
    lastStats = now;
    const f = S.frame;
    if (!f) return;
    const m = f.meta;
    $("stCenter").textContent = fmt(tempAt(Math.floor(f.w / 2), Math.floor(f.h / 2)));
    $("stMax").textContent = fmt(m.max);
    $("stMin").textContent = fmt(m.min);
    $("stMouse").textContent = S.mouse ? fmt(tempAt(S.mouse.x, S.mouse.y)) : "—";
    $("fpsLabel").textContent = `${m.fps.toFixed(1)} fps`;
    $("kvFpa").textContent = `${m.fpa.toFixed(2)}°C`;
    $("kvShutter").textContent = `${m.shutter.toFixed(2)}°C`;
    $("kvLens").textContent = `${m.lens.toFixed(2)}°C`;
    $("kvRange").textContent = (m.range === "high" ? "Cao (120–400°C)" : "Thấp (−20–150°C)") + (m.calibrated ? "" : " · chưa hiệu chuẩn");
    const c = m.cal;
    if (c) {
      const parts = [];
      if (c.periodic_remaining != null) parts.push(`${Math.ceil(c.periodic_remaining)} s`);
      else parts.push("khởi động");
      parts.push(`trôi ${Math.round(c.shutter_drift_pct)}%`);
      $("kvCal").textContent = parts.join(" · ");
    }
    document.querySelectorAll("#probeList .ptemp").forEach((el) => {
      const p = S.probes[Number(el.dataset.i)];
      if (p) el.textContent = fmt(tempAt(p.x, p.y));
    });
    if (S.roi) updateRoiCard();
  }

  // ------------------------------------------------------------- alarm
  let audioCtx = null, beepTimer = null;
  function ensureAudio() {
    if (!audioCtx) {
      try { audioCtx = new (window.AudioContext || window.webkitAudioContext)(); } catch { audioCtx = null; }
    }
    if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
  }
  function beep() {
    if (!audioCtx || !S.alarm.sound) return;
    const o = audioCtx.createOscillator(), g = audioCtx.createGain();
    o.type = "square"; o.frequency.value = 1760;
    g.gain.setValueAtTime(0.0001, audioCtx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.12, audioCtx.currentTime + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + 0.18);
    o.connect(g).connect(audioCtx.destination);
    o.start(); o.stop(audioCtx.currentTime + 0.2);
  }

  function alarmValue() {
    const f = S.frame;
    if (!f) return null;
    const m = f.meta;
    const src = S.alarm.source;
    if (src === "center") return tempAt(Math.floor(f.w / 2), Math.floor(f.h / 2));
    if (src === "global_max") return m.max;
    if (src === "global_min") return m.min;
    if (src === "mouse") return S.mouse ? tempAt(S.mouse.x, S.mouse.y) : null;
    const st = roiStats(S.roi);
    if (!st) return null;
    return { roi_center: st.center, roi_avg: st.avg, roi_max: st.max, roi_min: st.min }[src] ?? null;
  }

  function updateAlarmBadge() {
    const a = S.alarm, active = S.alarmState.high || S.alarmState.low;
    const b = $("alarmBadge");
    b.className = "badge" + (active ? " alert" : (a.highOn || a.lowOn) ? "" : " off");
    b.textContent = active ? "BÁO ĐỘNG" : (a.highOn || a.lowOn) ? "bật" : "tắt";
  }

  function checkAlarm() {
    const a = S.alarm, st = S.alarmState;
    const v = (a.highOn || a.lowOn) ? alarmValue() : null;
    const prevActive = st.high || st.low;
    if (v == null) { st.high = st.low = false; }
    else {
      if (a.highOn) st.high = st.high ? v > a.high - a.hyst : v >= a.high; else st.high = false;
      if (a.lowOn) st.low = st.low ? v < a.low + a.hyst : v <= a.low; else st.low = false;
    }
    const active = st.high || st.low;
    $("viewer").classList.toggle("alarm", active);
    const banner = $("alarmBanner");
    banner.hidden = !active;
    if (active) {
      const srcName = ($("alarmSource").selectedOptions[0] || {}).textContent || "";
      banner.textContent = st.high
        ? `⚠ Nhiệt độ cao (${srcName}): ${fmt(v)} ≥ ${fmt(a.high)}`
        : `⚠ Nhiệt độ thấp (${srcName}): ${fmt(v)} ≤ ${fmt(a.low)}`;
    }
    if (active !== prevActive) {
      updateAlarmBadge();
      clearInterval(beepTimer);
      beepTimer = null;
      if (active) { beep(); beepTimer = setInterval(beep, 700); }
    }
  }

  // ------------------------------------------------------------- graph
  const gCanvas = $("graph"), gctx = gCanvas.getContext("2d");
  const SERIES = [
    { key: "max", name: "Cao nhất", color: "#ff4d4f" },
    { key: "center", name: "Tâm", color: "#ff9f43" },
    { key: "min", name: "Thấp nhất", color: "#3ea6ff" },
    { key: "roi", name: "ROI TB", color: "#34d399" },
  ];
  const MAX_SAMPLES = 2 * 3600 * 2; // 2 hours at 2 Hz
  let gHover = null;

  function buildLegend() {
    const el = $("graphLegend");
    el.innerHTML = "";
    SERIES.forEach((s) => {
      const sp = document.createElement("span");
      sp.innerHTML = `<i style="background:${s.color}"></i>${s.name}`;
      sp.classList.toggle("off", S.graph.hidden.has(s.key));
      sp.addEventListener("click", (e) => {
        e.preventDefault(); e.stopPropagation();
        if (S.graph.hidden.has(s.key)) S.graph.hidden.delete(s.key); else S.graph.hidden.add(s.key);
        sp.classList.toggle("off");
        persist(); drawGraph();
      });
      el.appendChild(sp);
    });
  }

  function sampleGraph() {
    const f = S.frame;
    if (!f || S.graph.paused || performance.now() - S.lastFrameAt > 2000) return;
    const st = roiStats(S.roi);
    S.graph.samples.push({
      t: Date.now(),
      center: tempAt(Math.floor(f.w / 2), Math.floor(f.h / 2)),
      max: f.meta.max, min: f.meta.min,
      roi: st ? st.avg : null,
    });
    if (S.graph.samples.length > MAX_SAMPLES) S.graph.samples.splice(0, S.graph.samples.length - MAX_SAMPLES);
    drawGraph();
  }

  function resizeGraph() {
    const r = gCanvas.getBoundingClientRect();
    const d = window.devicePixelRatio || 1;
    gCanvas.width = Math.max(1, Math.round(r.width * d));
    gCanvas.height = Math.max(1, Math.round(r.height * d));
    drawGraph();
  }
  new ResizeObserver(resizeGraph).observe(gCanvas);

  function drawGraph() {
    if (!$("graphCard").open) return;
    const d = window.devicePixelRatio || 1;
    const W = gCanvas.width, H = gCanvas.height;
    const css = getComputedStyle(document.documentElement);
    const muted = css.getPropertyValue("--muted").trim(), border = css.getPropertyValue("--border").trim();
    gctx.setTransform(1, 0, 0, 1, 0, 0);
    gctx.clearRect(0, 0, W, H);
    const padL = 52 * d, padR = 12 * d, padT = 10 * d, padB = 24 * d;
    const pw = W - padL - padR, ph = H - padT - padB;
    const all = S.graph.samples;
    const now = all.length ? all[all.length - 1].t : Date.now();
    const win = S.graph.win * 1000;
    const t0 = win ? now - win : (all.length ? all[0].t : now - 60000);
    const span = Math.max(1000, now - t0);
    const data = win ? all.filter((s) => s.t >= t0) : all;
    const visible = SERIES.filter((s) => !S.graph.hidden.has(s.key));

    gctx.font = `${Math.round(11 * d)}px system-ui, sans-serif`;
    gctx.fillStyle = muted;
    if (!data.length || !visible.length) {
      gctx.textAlign = "center"; gctx.textBaseline = "middle";
      gctx.fillText("Chưa có dữ liệu — biểu đồ ghi 2 mẫu/giây khi camera đang hoạt động", W / 2, H / 2);
      return;
    }
    let lo = Infinity, hi = -Infinity;
    for (const s of data) for (const se of visible) {
      const v = s[se.key];
      if (v == null) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    lo = unitConv(lo); hi = unitConv(hi);
    if (hi - lo < 1) { const m = (hi + lo) / 2; lo = m - 0.5; hi = m + 0.5; }
    const padV = (hi - lo) * 0.08; lo -= padV; hi += padV;
    const X = (t) => padL + ((t - t0) / span) * pw;
    const Y = (v) => padT + (1 - (unitConv(v) - lo) / (hi - lo)) * ph;

    // grid
    const step = niceStep((hi - lo) / 5);
    gctx.strokeStyle = border; gctx.lineWidth = 1;
    gctx.textAlign = "right"; gctx.textBaseline = "middle";
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
      const y = padT + (1 - (v - lo) / (hi - lo)) * ph;
      gctx.beginPath(); gctx.moveTo(padL, y); gctx.lineTo(W - padR, y); gctx.stroke();
      gctx.fillText(`${v.toFixed(step < 1 ? 1 : 0)}°`, padL - 6 * d, y);
    }
    gctx.textAlign = "center"; gctx.textBaseline = "top";
    const tStep = niceTimeStep(span / 6);
    for (let t = Math.ceil(t0 / tStep) * tStep; t <= now; t += tStep) {
      const x = X(t);
      const dt = new Date(t);
      gctx.fillText(`${String(dt.getHours()).padStart(2, "0")}:${String(dt.getMinutes()).padStart(2, "0")}:${String(dt.getSeconds()).padStart(2, "0")}`, x, H - padB + 6 * d);
    }

    // lines
    gctx.lineWidth = 1.8 * d; gctx.lineJoin = "round";
    for (const se of visible) {
      gctx.strokeStyle = se.color;
      gctx.beginPath();
      let pen = false;
      const stride = Math.max(1, Math.floor(data.length / (pw / d)));
      for (let i = 0; i < data.length; i += stride) {
        const v = data[i][se.key];
        if (v == null) { pen = false; continue; }
        const x = X(data[i].t), y = Y(v);
        if (pen) gctx.lineTo(x, y); else { gctx.moveTo(x, y); pen = true; }
      }
      gctx.stroke();
    }

    // hover
    const tip = $("graphTip");
    if (gHover != null && gHover >= padL) {
      const t = t0 + ((gHover - padL) / pw) * span;
      let best = data[0];
      for (const s of data) if (Math.abs(s.t - t) < Math.abs(best.t - t)) best = s;
      const x = X(best.t);
      gctx.strokeStyle = muted; gctx.lineWidth = 1; gctx.setLineDash([4, 4]);
      gctx.beginPath(); gctx.moveTo(x, padT); gctx.lineTo(x, padT + ph); gctx.stroke(); gctx.setLineDash([]);
      const dt = new Date(best.t);
      tip.innerHTML = `<b>${dt.toLocaleTimeString()}</b><br>` + visible.filter((se) => best[se.key] != null)
        .map((se) => `<span style="color:${se.color}">●</span> ${se.name}: ${fmt(best[se.key])}`).join("<br>");
      tip.hidden = false;
      const left = x / d + 12;
      tip.style.left = `${Math.min(left, gCanvas.clientWidth - tip.offsetWidth - 4)}px`;
    } else tip.hidden = true;
  }
  gCanvas.addEventListener("pointermove", (e) => { const r = gCanvas.getBoundingClientRect(); gHover = (e.clientX - r.left) * (window.devicePixelRatio || 1); drawGraph(); });
  gCanvas.addEventListener("pointerleave", () => { gHover = null; drawGraph(); });

  function niceStep(raw) {
    const p = Math.pow(10, Math.floor(Math.log10(raw || 1)));
    const n = raw / p;
    return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * p;
  }
  function niceTimeStep(ms) {
    const steps = [5e3, 10e3, 15e3, 30e3, 60e3, 120e3, 300e3, 600e3, 900e3, 1800e3, 3600e3];
    return steps.find((s) => s >= ms) || 3600e3;
  }

  function exportCsv() {
    if (!S.graph.samples.length) { toast("Chưa có dữ liệu biểu đồ để xuất"); return; }
    const rows = ["timestamp,center_c,max_c,min_c,roi_avg_c"];
    for (const s of S.graph.samples) {
      const f = (v) => (v == null ? "" : v.toFixed(2));
      rows.push([new Date(s.t).toISOString(), f(s.center), f(s.max), f(s.min), f(s.roi)].join(","));
    }
    download(new Blob([rows.join("\n")], { type: "text/csv" }), `thermal_graph_${tsName()}.csv`);
    toast("Đã xuất CSV", "ok");
  }

  // ------------------------------------------------------- storage / photos / recording
  async function api(method, url, body) {
    const opt = { method, headers: {} };
    if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    const r = await fetch(url, opt);
    let data = null;
    try { data = await r.json(); } catch { /* empty */ }
    if (!r.ok) throw new Error((data && data.detail) || `HTTP ${r.status}`);
    return data;
  }
  const fmtBytes = (b) => {
    if (b == null) return "—";
    const u = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
    return `${b.toFixed(b < 10 && i ? 1 : 0)} ${u[i]}`;
  };
  const fmtClock = (s) => {
    if (s == null) return "—";
    s = Math.max(0, Math.round(s));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
    return `${h ? h + ":" : ""}${String(m).padStart(2, "0")}:${String(x).padStart(2, "0")}`;
  };
  const fmtHuman = (s) => {
    s = Math.round(s);
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
    return [h && `${h} giờ`, m && `${m} phút`, x && `${x} giây`].filter(Boolean).join(" ") || "0 giây";
  };
  const fmtWhen = (v) => {
    if (!v) return "—";
    const d = new Date(v);
    return isNaN(d) ? v : d.toLocaleString("vi-VN", { hour12: false });
  };

  const R = { status: null, cfg: null, storage: null, saveTimer: null, wasActive: false, codecsKey: "" };
  const SCALES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16];
  const PRESETS = {
    max: { codec: "ffv1", scale: 8, smooth: true, save_raw: true },
    max12: { codec: "ffv1", scale: 12, smooth: true, save_raw: true },
    native: { codec: "ffv1", scale: 1, smooth: false, save_raw: true },
    high: { codec: "h264", scale: 16, smooth: true, save_raw: true },
    dataset: { codec: "h264", scale: 8, smooth: true, save_raw: true },
    light: { codec: "h264", scale: 4, smooth: true, save_raw: false },
  };
  // Measured with real UTi120 frames on this machine (scratch benchmark, 75 frames):
  // scale -> [bytes per output pixel per frame, render+encode ms per frame].
  // "ffv1n" = FFV1 without smoothing (nearest-neighbour upscale).
  const BENCH = {
    h264: { 1: [0.100, 0.3], 2: [0.128, 0.4], 4: [0.126, 1.4], 6: [0.123, 2.1], 8: [0.127, 2.4], 10: [0.123, 2.8], 12: [0.115, 3.3], 16: [0.127, 4.5] },
    mp4v: { 1: [0.056, 0.3], 2: [0.041, 0.5], 4: [0.042, 2.3], 6: [0.035, 4.1], 8: [0.029, 5.8], 10: [0.027, 8.4], 12: [0.024, 10.9], 16: [0.019, 23.1] },
    mjpg: { 1: [0.254, 0.3], 2: [0.139, 0.6], 4: [0.112, 2.3], 6: [0.084, 4.0], 8: [0.068, 5.7], 10: [0.059, 7.8], 12: [0.052, 9.6], 16: [0.043, 15.0] },
    ffv1: { 1: [1.579, 0.7], 2: [1.050, 2.0], 4: [0.767, 7.5], 6: [0.632, 15.1], 8: [0.564, 24.4], 10: [0.516, 36.1], 12: [0.478, 49.2], 16: [0.422, 82.9] },
    ffv1n: { 1: [1.579, 0.7], 2: [0.547, 1.6], 4: [0.269, 5.1], 6: [0.164, 9.2], 8: [0.115, 14.8], 10: [0.086, 21.5], 12: [0.069, 29.1], 16: [0.049, 48.7] },
  };
  function benchAt(c, k) {
    const t = BENCH[c.codec === "ffv1" && !c.smooth ? "ffv1n" : c.codec] || BENCH.h264;
    const keys = Object.keys(t).map(Number).sort((a, b) => a - b);
    if (t[k]) return t[k];
    // interpolate between the nearest measured scales (by scale factor)
    let lo = keys[0], hi = keys[keys.length - 1];
    for (const x of keys) { if (x <= k) lo = x; if (x >= k) { hi = x; break; } }
    const f = hi === lo ? 0 : (k - lo) / (hi - lo);
    const [b0, m0] = t[lo], [b1, m1] = t[hi];
    // encode time grows with pixel count; interpolate in pixel space
    const px = (s) => s * s;
    const fm = hi === lo ? 0 : (px(k) - px(lo)) / (px(hi) - px(lo));
    return [b0 + (b1 - b0) * f, m0 + (m1 - m0) * fm];
  }
  function bytesPerPx(c, k) {
    let [bpp] = benchAt(c, k);
    if (c.codec === "mjpg") bpp *= 0.45 + ((c.quality - 50) / 45) * 0.55; // measured at quality 95
    return bpp;
  }
  // Max sustainable fps on this machine (encoder runs on its own thread).
  const maxFps = (c, k) => Math.min(25, 1000 / benchAt(c, k)[1]);

  function fillScaleSelect(sel) {
    sel.innerHTML = SCALES.map((k) => `<option value="${k}">${120 * k}×${90 * k}${k === 1 ? " (gốc cảm biến)" : ` (×${k})`}</option>`).join("");
  }

  // Video bytes per hour for a config at a given scale (see BYTES_PER_PX).
  function videoBytesPerHour(c, k) {
    const px = 120 * k * 90 * k;
    return px * bytesPerPx(c, k) * c.fps * 3600;
  }
  const rawBytesPerHour = (c) => (c.save_raw ? 120 * 90 * 2 * c.fps * 3600 : 0);

  // Label every resolution option with its estimated GB/hour for the current codec/fps.
  function labelScaleOptions(c) {
    const sel = $("qScale");
    [...sel.options].forEach((o) => {
      const k = Number(o.value);
      const base = `${120 * k}×${90 * k}${k === 1 ? " (gốc cảm biến)" : ` (×${k})`}`;
      const mf = maxFps(c, k);
      o.textContent = c.kind === "video"
        ? `${base} — ~${fmtBytes(videoBytesPerHour(c, k) + rawBytesPerHour(c))}/giờ${mf < c.fps ? ` — máy chỉ đạt ~${Math.floor(mf)} fps` : ""}`
        : base;
    });
  }

  function getDur(id) {
    let s = 0;
    $(id).querySelectorAll("input").forEach((i) => { s += (Number(i.value) || 0) * { h: 3600, m: 60, s: 1 }[i.dataset.u]; });
    return s;
  }
  function setDur(id, sec) {
    sec = Math.max(0, Math.round(sec || 0));
    const v = { h: Math.floor(sec / 3600), m: Math.floor((sec % 3600) / 60), s: sec % 60 };
    $(id).querySelectorAll("input").forEach((i) => { i.value = v[i.dataset.u]; });
  }
  const segVal = (id, attr) => { const b = document.querySelector(`#${id} .seg-btn.active`); return b ? b.dataset[attr] : null; };
  const setSeg = (id, attr, v) => document.querySelectorAll(`#${id} .seg-btn`).forEach((b) => b.classList.toggle("active", b.dataset[attr] === v));
  const localInput = (v) => (v ? String(v).slice(0, 19) : "");

  function cfgFromForm() {
    const c = Object.assign({}, R.cfg || {});
    c.mode = segVal("modeSeg", "mode");
    c.kind = segVal("kindSeg", "kind");
    if (c.mode === "timer") c.start_at = $("tStartType").value === "at" ? $("tStartAt").value || null : null;
    else if (c.mode === "sequence") c.start_at = $("sStartType").value === "at" ? $("sStartAt").value || null : null;
    else c.start_at = null;
    c.end_type = $("tEndType").value;
    c.duration_s = getDur("tDur");
    c.end_at = $("tEndAt").value || null;
    c.on_s = getDur("sOn");
    c.off_s = getDur("sOff");
    c.cycles = Number($("sCycles").value) || 0;
    c.calibrate_before = $("sCal").checked;
    c.timelapse_interval_s = Number($("tlInterval").value) || 10;
    c.scale = Number($("qScale").value);
    c.fps = Number($("qFps").value);
    c.codec = $("qCodec").value || c.codec;
    c.quality = Number($("qQuality").value);
    c.smooth = $("qSmooth").checked;
    c.overlay = $("qOverlay").checked;
    c.save_raw = $("qRaw").checked;
    c.split_minutes = Number($("qSplit").value);
    c.frame_policy = $("qPolicy").value;
    return c;
  }

  function formFromCfg(c) {
    setSeg("modeSeg", "mode", c.mode);
    setSeg("kindSeg", "kind", c.kind);
    const st = c.start_at ? "at" : "now";
    $("tStartType").value = st; $("sStartType").value = st;
    $("tStartAt").value = localInput(c.start_at); $("sStartAt").value = localInput(c.start_at);
    $("tEndType").value = c.end_type;
    setDur("tDur", c.duration_s);
    $("tEndAt").value = localInput(c.end_at);
    setDur("sOn", c.on_s); setDur("sOff", c.off_s);
    $("sCycles").value = c.cycles; $("sCal").checked = !!c.calibrate_before;
    $("tlInterval").value = c.timelapse_interval_s;
    $("qScale").value = String(c.scale);
    $("qFps").value = String(Math.round(c.fps));
    if ([...$("qCodec").options].some((o) => o.value === c.codec)) $("qCodec").value = c.codec;
    $("qQuality").value = c.quality; $("qQualityOut").textContent = c.quality;
    $("qSmooth").checked = !!c.smooth; $("qOverlay").checked = !!c.overlay; $("qRaw").checked = !!c.save_raw;
    $("qSplit").value = String(c.split_minutes);
    $("qPolicy").value = c.frame_policy;
    syncPreset();
    updateRecVisibility();
  }

  function syncPreset() {
    const c = cfgFromForm();
    const hit = Object.entries(PRESETS).find(([, p]) => Object.entries(p).every(([k, v]) => c[k] === v));
    $("qPreset").value = hit ? hit[0] : "custom";
  }

  function updateRecVisibility() {
    const mode = segVal("modeSeg", "mode"), kind = segVal("kindSeg", "kind");
    document.querySelectorAll(".mode-pane").forEach((p) => { p.hidden = p.dataset.for !== mode; });
    $("tStartAt").hidden = $("tStartType").value !== "at";
    $("sStartAt").hidden = $("sStartType").value !== "at";
    const endAt = $("tEndType").value === "at";
    $("tEndAt").hidden = !endAt; $("tDur").hidden = endAt;
    $("tlRow").hidden = kind !== "timelapse";
    document.querySelectorAll("#recConfig .video-only").forEach((el) => { el.hidden = kind !== "video"; });
    $("qQualityRow").hidden = kind !== "video" || $("qCodec").value !== "mjpg";
    $("qRawLabel").textContent = kind === "video"
      ? "Lưu dữ liệu nhiệt độ thô từng pixel (.raw, không mất mát)"
      : "Lưu kèm TIFF nhiệt độ °C cho mỗi ảnh";
    const c = cfgFromForm();
    $("planText").textContent = planText(c);
    $("sizeHint").textContent = sizeText(c);
    labelScaleOptions(c);
  }

  function planText(c) {
    const at = (v) => (v ? fmtWhen(v) : "ngay khi bấm");
    if (c.mode === "manual") {
      return `Ghi liên tục từ lúc bấm đến khi bấm Dừng${c.kind === "video" && c.split_minutes ? `, cứ ${c.split_minutes} phút tạo một file mới` : ""}.`;
    }
    if (c.mode === "timer") {
      if (c.end_type === "at") return `Bắt đầu ${at(c.start_at)}, tự dừng lúc ${c.end_at ? fmtWhen(c.end_at) : "(chưa chọn)"}.`;
      return `Bắt đầu ${at(c.start_at)}, ghi trong ${fmtHuman(c.duration_s)} rồi tự dừng.`;
    }
    const cyc = c.cycles ? `${c.cycles} chu kỳ (tổng ~${fmtHuman(c.cycles * (c.on_s + c.off_s))})` : "lặp lại đến khi bấm Dừng";
    const pct = c.on_s + c.off_s ? Math.round((c.on_s / (c.on_s + c.off_s)) * 100) : 100;
    return `Bắt đầu ${at(c.start_at)}: quay ${fmtHuman(c.on_s)} → nghỉ ${fmtHuman(c.off_s)} → ${cyc}. Có dữ liệu ~${pct}% thời gian${c.calibrate_before ? ", hiệu chuẩn trước mỗi lượt" : ""}.`;
  }

  function sizeText(c) {
    const free = R.storage && R.storage.free_bytes;
    let perHour;
    if (c.kind === "video") {
      const video = videoBytesPerHour(c, c.scale);
      const raw = rawBytesPerHour(c);
      perHour = video + raw;
      const parts = `video ~${fmtBytes(video)}${raw ? ` + nhiệt độ thô ${fmtBytes(raw)}` : ""}`;
      const dutyHours = c.mode === "sequence" && c.on_s + c.off_s ? c.on_s / (c.on_s + c.off_s) : 1;
      const hours = free ? free / (perHour * dutyHours) : null;
      const mf = maxFps(c, c.scale);
      return `Ước tính ~${fmtBytes(perHour)} cho mỗi giờ ghi (${parts}).` +
        (hours ? ` Ổ đĩa còn ${fmtBytes(free)} → chạy được khoảng ${hours >= 48 ? Math.floor(hours / 24) + " ngày" : hours.toFixed(1) + " giờ"}.` : "") +
        (mf < c.fps ? ` ⚠ Với codec và độ phân giải này máy chỉ mã hoá được ~${Math.floor(mf)} khung/giây — sẽ bị bỏ khung. Hãy giảm FPS xuống ${Math.floor(mf)}, giảm độ phân giải, hoặc tắt làm mịn.` : "") +
        (c.fps > 24 ? " Camera thực tế ~24 fps nên sẽ có một ít khung lặp (được đánh dấu trong CSV)." : "");
    }
    const per = 120 * c.scale * 90 * c.scale * 0.9 + (c.save_raw ? 45000 : 0);
    perHour = per * (3600 / Math.max(1, c.timelapse_interval_s));
    return `Ước tính ~${fmtBytes(per)} mỗi ảnh, ~${fmtBytes(perHour)} mỗi giờ.` + (free ? ` Ổ đĩa còn ${fmtBytes(free)}.` : "");
  }

  function scheduleCfgSave() {
    updateRecVisibility();
    clearTimeout(R.saveTimer);
    R.saveTimer = setTimeout(async () => {
      R.saveTimer = null;
      if (R.status && R.status.active) return;
      try {
        R.cfg = await api("PUT", "/api/record/config", cfgFromForm());
        $("rkMsg").textContent = ""; $("rkMsg").classList.remove("error");
      } catch (e) {
        $("rkMsg").textContent = e.message; $("rkMsg").classList.add("error");
      }
    }, 500);
  }

  function fillCodecs(list) {
    const key = JSON.stringify(list);
    if (key === R.codecsKey) return;
    R.codecsKey = key;
    const sel = $("qCodec"), cur = sel.value;
    sel.innerHTML = list.map((c) => `<option value="${c.key}" ${c.ok ? "" : "disabled"}>${c.label}${c.ok ? "" : " (không khả dụng)"}</option>`).join("");
    if (cur) sel.value = cur;
  }

  const REC_STATE = { idle: "Sẵn sàng", waiting: "Chờ đến giờ bắt đầu", recording: "Đang ghi", off: "Đang nghỉ giữa chu kỳ", stopping: "Đang dừng..." };

  function onRecord(st) {
    R.status = st;
    if (st.codecs) fillCodecs(st.codecs);
    const editing = $("recConfig").contains(document.activeElement) || R.saveTimer;
    if (!R.cfg || (!editing && JSON.stringify(st.cfg) !== JSON.stringify(R.cfg))) {
      R.cfg = st.cfg;
      formFromCfg(st.cfg);
    }
    const active = st.active;
    $("recConfig").disabled = active;
    $("recBtn").classList.toggle("active", active);
    $("recBtnText").textContent = active ? (st.state === "stopping" ? "Đang dừng..." : "Dừng ghi") : "Bắt đầu ghi";
    $("btnRecord").classList.toggle("recording", active);
    $("recLabel").textContent = active ? "Dừng" : "Ghi";
    $("recState").dataset.state = st.state;
    $("recStateText").textContent = REC_STATE[st.state] || st.state;
    const stLabel = REC_STATE[st.state] || st.state;
    $("rkState").textContent = stLabel + (st.message && st.state !== "idle" && st.message !== stLabel ? ` — ${st.message}` : "");
    $("rkSession").textContent = st.session || "—";
    $("rkElapsed").textContent = active ? fmtClock(st.elapsed_s) : "—";
    $("rkCycle").textContent = active ? `${st.cycle || "—"} / đoạn ${st.segment || "—"}` : "—";
    $("rkNextLabel").textContent = { recording: "Đoạn này kết thúc sau", off: "Quay lại sau", waiting: "Bắt đầu sau" }[st.state] || "Chuyển tiếp";
    $("rkNext").textContent = active && st.next_change_in_s != null ? fmtClock(st.next_change_in_s) : "—";
    $("rkFrames").textContent = active
      ? `${st.frames.toLocaleString()} (lặp ${st.repeated_frames.toLocaleString()}${st.dropped_frames ? `, BỎ ${st.dropped_frames.toLocaleString()}` : ""})`
      : "—";
    $("rkFrames").style.color = active && st.dropped_frames ? "var(--hot)" : "";
    $("rkSize").textContent = active ? fmtBytes(st.bytes) : "—";
    if (!active && st.stop_reason) {
      $("rkMsg").textContent = `Phiên gần nhất đã dừng: ${st.stop_reason}`;
      $("rkMsg").classList.toggle("error", !!st.last_error);
    } else if (st.last_error) {
      $("rkMsg").textContent = st.last_error; $("rkMsg").classList.add("error");
    } else if (active) {
      const enc = st.encode_ms ? `Mã hoá ${st.encode_ms} ms/khung` : "";
      const q = st.queue > 25 ? ` · hàng đợi ${st.queue} khung (máy đang chậm hơn tốc độ ghi)` : "";
      $("rkMsg").textContent = [enc + q, st.session_dir].filter(Boolean).join(" — ");
      $("rkMsg").classList.toggle("error", st.queue > 250 || st.dropped_frames > 0);
    }
    // badge on the image
    const badge = $("recBadge");
    badge.hidden = !active || st.state === "stopping";
    badge.classList.toggle("off", st.state === "off");
    badge.classList.toggle("wait", st.state === "waiting");
    $("recTime").textContent = st.state === "recording" ? `REC ${fmtClock(st.segment_elapsed_s)}`
      : st.state === "off" ? `NGHỈ · còn ${fmtClock(st.next_change_in_s)}`
        : st.state === "waiting" ? `CHỜ · ${fmtClock(st.next_change_in_s)}` : "";
    if (R.wasActive && !active) {
      toast(`Đã kết thúc phiên ghi: ${st.stop_reason || ""}`, st.last_error ? "error" : "ok", 6000);
      loadStorage(); loadHistory();
    }
    R.wasActive = active;
  }

  async function toggleRecording() {
    try {
      if (R.status && R.status.active) {
        $("recBtn").disabled = true;
        await api("POST", "/api/record/stop");
        return;
      }
      clearTimeout(R.saveTimer); R.saveTimer = null;
      const st = await api("POST", "/api/record/start", cfgFromForm());
      toast(st.state === "waiting" ? "Đã hẹn giờ — đang chờ đến thời điểm bắt đầu" : "Đã bắt đầu ghi", "ok");
    } catch (e) {
      toast(`Không thể ${R.status && R.status.active ? "dừng" : "bắt đầu"} ghi: ${e.message}`, "error", 6000);
    } finally {
      $("recBtn").disabled = false;
    }
  }

  async function takePhoto() {
    try {
      const res = await api("POST", "/api/photo/capture");
      const sep = res.dir.includes("\\") ? "\\" : "/";
      const png = res.files.find((f) => f.endsWith(".png"));
      const box = $("lastPhoto");
      box.innerHTML = "";
      if (png) {
        const img = document.createElement("img");
        img.src = `/api/file?path=${encodeURIComponent(res.dir + sep + png)}`;
        img.alt = png;
        box.appendChild(img);
      }
      const info = document.createElement("div");
      info.innerHTML = `<b>${res.name}</b><br><span class="muted">${fmtWhen(res.time)}</span><br>${res.files.map((f) => `• ${f}`).join("<br>")}<br><span class="muted">${res.dir}</span>`;
      box.appendChild(info);
      toast(`Đã lưu ảnh ${res.name}`, "ok");
    } catch (e) {
      toast(`Chụp ảnh thất bại: ${e.message}`, "error");
    }
  }

  async function loadPhotoCfg() {
    try {
      const c = await api("GET", "/api/photo/config");
      $("pPng").checked = c.png; $("pTiff").checked = c.tiff; $("pCsv").checked = c.csv;
      $("pScale").value = String(c.scale); $("pSmooth").checked = c.smooth; $("pOverlay").checked = c.overlay;
    } catch { /* ignore */ }
  }
  async function savePhotoCfg() {
    try {
      await api("PUT", "/api/photo/config", {
        png: $("pPng").checked, tiff: $("pTiff").checked, csv: $("pCsv").checked,
        scale: Number($("pScale").value), smooth: $("pSmooth").checked, overlay: $("pOverlay").checked,
      });
    } catch (e) { toast(e.message, "error"); }
  }

  // ---- output folder
  async function loadStorage() {
    try {
      const s = await api("GET", "/api/storage");
      R.storage = s;
      if (document.activeElement !== $("outDir")) $("outDir").value = s.output_dir;
      const sep = s.output_dir.includes("\\") ? "\\" : "/";
      $("dirTree").textContent =
        `${s.output_dir}${s.is_default ? "   (mặc định)" : ""}\n` +
        `├── photos${sep}   ← ảnh chụp (IMG_…), ảnh định kỳ (TL_…)\n` +
        `└── videos${sep}   ← mỗi phiên ghi một thư mục REC_… (video, CSV, .raw, NOTE.txt)`;
      if (s.total_bytes) {
        const used = 1 - s.free_bytes / s.total_bytes;
        document.querySelector("#diskBar .disk-fill").style.width = `${(used * 100).toFixed(1)}%`;
        $("diskText").textContent = `Còn trống ${fmtBytes(s.free_bytes)} / ${fmtBytes(s.total_bytes)}. Phiên ghi tự dừng an toàn khi ổ đĩa còn dưới 1 GB.`;
      }
      $("rkFree").textContent = fmtBytes(s.free_bytes);
      updateRecVisibility();
    } catch (e) { toast(`Không đọc được thư mục lưu: ${e.message}`, "error"); }
  }
  async function setOutputDir(path) {
    try {
      await api("POST", "/api/storage", { path });
      await loadStorage();
      toast(path ? `Đã đổi thư mục lưu: ${R.storage.output_dir}` : "Đã dùng thư mục mặc định trong project", "ok");
      return true;
    } catch (e) { toast(e.message, "error", 6000); return false; }
  }

  const FB = { path: null, sep: "\\" };
  async function fbLoad(path) {
    try {
      const d = await api("GET", `/api/fs/list${path ? `?path=${encodeURIComponent(path)}` : ""}`);
      FB.path = d.path; FB.sep = d.sep;
      $("fbPath").value = d.path;
      $("fbDrives").innerHTML = "";
      [...d.drives, d.home].forEach((p, i) => {
        const b = document.createElement("button");
        b.className = "chip"; b.type = "button";
        b.textContent = i === d.drives.length ? "Thư mục người dùng" : p;
        b.addEventListener("click", () => fbLoad(p));
        $("fbDrives").appendChild(b);
      });
      const list = $("fbList");
      list.innerHTML = "";
      if (d.parent) {
        const up = document.createElement("button");
        up.className = "fb-item up"; up.type = "button"; up.textContent = "↑ Lên thư mục cha";
        up.addEventListener("click", () => fbLoad(d.parent));
        list.appendChild(up);
      }
      if (!d.dirs.length) list.insertAdjacentHTML("beforeend", `<div class="fb-item muted">(không có thư mục con)</div>`);
      d.dirs.forEach((name) => {
        const b = document.createElement("button");
        b.className = "fb-item"; b.type = "button";
        b.innerHTML = `<span class="ico"></span><span></span>`;
        b.lastChild.textContent = name;
        b.addEventListener("click", () => fbLoad(d.path.endsWith(d.sep) ? d.path + name : d.path + d.sep + name));
        list.appendChild(b);
      });
    } catch (e) { toast(e.message, "error"); }
  }

  // ---- history
  async function loadHistory() {
    try {
      const d = await api("GET", "/api/recent?limit=12");
      const th = $("thumbs");
      th.innerHTML = d.photos.length ? "" : `<div class="empty-note">Chưa có ảnh nào.</div>`;
      d.photos.forEach((p) => {
        const a = document.createElement("a");
        a.className = "thumb"; a.target = "_blank";
        a.href = `/api/file?path=${encodeURIComponent(p.png)}`;
        const m = p.name.match(/IMG_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/);
        a.innerHTML = `<img loading="lazy" alt=""><div></div>`;
        a.querySelector("img").src = a.href;
        a.querySelector("div").textContent = m ? `${m[3]}/${m[2]}/${m[1]} ${m[4]}:${m[5]}:${m[6]}` : p.name;
        th.appendChild(a);
      });
      const ss = $("sessions");
      ss.innerHTML = d.sessions.length ? "" : `<div class="empty-note">Chưa có phiên ghi nào.</div>`;
      const MODE = { manual: "Thủ công", timer: "Hẹn giờ", sequence: "Chu kỳ" };
      d.sessions.forEach((s) => {
        const row = document.createElement("div");
        row.className = "sess";
        row.innerHTML = `<b></b><button class="btn small">Mở</button><span class="muted"></span>`;
        row.querySelector("b").textContent = s.name;
        row.querySelector(".muted").textContent =
          `${MODE[s.mode] || ""} · ${fmtWhen(s.created)} · ${s.segments ?? "?"} đoạn · ${fmtBytes(s.bytes)}${s.ended ? "" : " · đang ghi / chưa kết thúc"}${s.stop_reason ? " · " + s.stop_reason : ""}`;
        row.querySelector("button").addEventListener("click", () => api("POST", "/api/fs/open", { path: s.path }).catch((e) => toast(e.message, "error")));
        ss.appendChild(row);
      });
    } catch (e) { toast(`Không tải được danh sách: ${e.message}`, "error"); }
  }

  function bindRecordPanel() {
    // tabs
    document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
      document.querySelectorAll(".tab-pane").forEach((p) => { p.hidden = p.dataset.pane !== t.dataset.tab; });
      if (t.dataset.tab === "history") loadHistory();
      if (t.dataset.tab === "folder") loadStorage();
    }));
    fillScaleSelect($("qScale"));
    fillScaleSelect($("pScale"));
    // calibration interval selects (camera card + record panel)
    const CAL = { 0: "Chỉ khi cảm biến trôi nhiệt", 60: "Mỗi 1 phút (mặc định)", 120: "Mỗi 2 phút", 300: "Mỗi 5 phút", 600: "Mỗi 10 phút" };
    document.querySelectorAll(".calSel").forEach((sel) => {
      sel.innerHTML = (S.cfg.cal_intervals || [60, 120, 300, 600, 0]).map((v) => `<option value="${v}">${CAL[v] || v + " s"}</option>`).join("");
      sel.addEventListener("change", () => setSetting("cal_interval", Number(sel.value)));
    });
    // record config form
    ["modeSeg", "kindSeg"].forEach((id) => document.querySelectorAll(`#${id} .seg-btn`).forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll(`#${id} .seg-btn`).forEach((x) => x.classList.toggle("active", x === b));
      scheduleCfgSave();
    })));
    $("recConfig").addEventListener("change", (e) => {
      if (e.target.id === "qPreset") {
        const p = PRESETS[e.target.value];
        if (p) {
          if (p.codec && [...$("qCodec").options].some((o) => o.value === p.codec && !o.disabled)) $("qCodec").value = p.codec;
          $("qScale").value = String(p.scale); $("qSmooth").checked = p.smooth; $("qRaw").checked = p.save_raw;
        }
      } else if (!e.target.classList.contains("calSel")) {
        syncPreset();
      }
      if (!e.target.classList.contains("calSel")) scheduleCfgSave();
    });
    $("recConfig").addEventListener("input", (e) => {
      if (e.target.id === "qQuality") $("qQualityOut").textContent = e.target.value;
      if (e.target.type === "number" || e.target.type === "range") updateRecVisibility();
    });
    $("recBtn").addEventListener("click", toggleRecording);
    $("btnOpenSession").addEventListener("click", () => {
      const target = R.status && R.status.session_dir ? { target: "session" } : { target: "videos" };
      api("POST", "/api/fs/open", target).catch((e) => toast(e.message, "error"));
    });
    // photo tab
    $("photoBtn").addEventListener("click", takePhoto);
    ["pPng", "pTiff", "pCsv", "pScale", "pSmooth", "pOverlay"].forEach((id) => $(id).addEventListener("change", savePhotoCfg));
    // folder tab
    $("btnBrowse").addEventListener("click", () => { $("folderDialog").showModal(); fbLoad(R.storage ? R.storage.output_dir : null); });
    $("btnApplyDir").addEventListener("click", () => setOutputDir($("outDir").value.trim() || null));
    $("outDir").addEventListener("keydown", (e) => { if (e.key === "Enter") setOutputDir($("outDir").value.trim() || null); });
    $("btnDefaultDir").addEventListener("click", () => setOutputDir(null));
    $("btnOpenRoot").addEventListener("click", () => api("POST", "/api/fs/open", { target: "root" }).catch((e) => toast(e.message, "error")));
    $("btnRefreshHist").addEventListener("click", loadHistory);
    // folder dialog
    $("fbGo").addEventListener("click", () => fbLoad($("fbPath").value.trim()));
    $("fbPath").addEventListener("keydown", (e) => { if (e.key === "Enter") fbLoad($("fbPath").value.trim()); });
    $("fbMkdir").addEventListener("click", async () => {
      const name = $("fbNewName").value.trim();
      if (!name) { toast("Nhập tên thư mục mới", "error"); return; }
      try {
        const r = await api("POST", "/api/fs/mkdir", { path: FB.path, name });
        $("fbNewName").value = "";
        fbLoad(r.path);
      } catch (e) { toast(e.message, "error"); }
    });
    $("fbCancel").addEventListener("click", () => $("folderDialog").close());
    $("fbChoose").addEventListener("click", async () => { if (await setOutputDir(FB.path)) $("folderDialog").close(); });
    loadPhotoCfg();
    loadStorage();
  }

  // ------------------------------------------------------------- keyboard
  function bindKeys() {
    document.addEventListener("keydown", (e) => {
      const tag = (e.target.tagName || "").toLowerCase();
      if (["input", "select", "textarea"].includes(tag) || e.ctrlKey || e.metaKey || e.altKey) return;
      if ($("helpDialog").open || $("folderDialog").open) return;
      const s = S.settings;
      switch (e.key) {
        case "p": setPalette(S.palette + 1); break;
        case "P": setPalette(S.palette - 1); break;
        case "m": case "M": setView(S.view === "mosaic" ? "single" : "mosaic"); break;
        case "l": case "L": toggleLock(); break;
        case "f": case "F": setSetting("flip", !s.flip); break;
        case "r": case "R": rotate(); break;
        case "s": case "S": shutter(); break;
        case "c": case "C": takePhoto(); break;
        case "v": case "V": toggleRecording(); break;
        case "g": case "G": $("graphCard").open = !$("graphCard").open; break;
        case "i": case "I": S.iso.on = !S.iso.on; $("isoOn").checked = S.iso.on; persist(); markDirty(); break;
        case "+": case "=": setSetting("brightness", clamp((s.brightness || 0) + 1, -20, 20)); break;
        case "-": case "_": setSetting("brightness", clamp((s.brightness || 0) - 1, -20, 20)); break;
        case "a": setSetting("contrast", clamp((s.contrast || 128) + 8, 64, 255)); break;
        case "A": setSetting("contrast", clamp((s.contrast || 128) - 8, 64, 255)); break;
        case "Escape": clearRoi(); break;
        case "Delete": S.probes = []; renderProbeList(); markDirty(); break;
        case "h": case "H": case "?": $("helpDialog").showModal(); break;
        default: return;
      }
      e.preventDefault();
    });
  }

  // ------------------------------------------------------------- boot
  async function boot() {
    applyTheme();
    bindControls();
    bindPointer();
    bindKeys();
    buildLegend();
    try {
      const r = await fetch("/api/config");
      S.cfg = await r.json();
    } catch (e) {
      toast("Không tải được cấu hình từ máy chủ", "error");
      setTimeout(boot, 2000);
      return;
    }
    buildPalettes();
    const sel = $("emissPreset");
    S.cfg.emissivity_presets.forEach((p, i) => {
      const o = document.createElement("option");
      o.value = String(i); o.dataset.v = p.value; o.textContent = `${p.name} (${p.value.toFixed(2)})`;
      sel.appendChild(o);
    });
    const VI_SRC = { center: "Tâm", global_max: "Cao nhất toàn ảnh", global_min: "Thấp nhất toàn ảnh", roi_center: "ROI — tâm", roi_avg: "ROI — trung bình", roi_max: "ROI — cao nhất", roi_min: "ROI — thấp nhất", mouse: "Con trỏ chuột" };
    const asel = $("alarmSource");
    S.cfg.alarm_sources.forEach((s) => {
      const o = document.createElement("option");
      o.value = s.key; o.textContent = VI_SRC[s.key] || s.name;
      asel.appendChild(o);
    });
    asel.value = S.alarm.source;
    updateAlarmBadge();
    renderProbeList();
    bindRecordPanel();
    connect();
    resizeCanvas();
    setInterval(sampleGraph, 500);
    setInterval(() => refreshStats(), 250);
    requestAnimationFrame(loop);
  }

  boot();
})();
