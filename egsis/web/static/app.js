(() => {
  const PALETTE = [
    { name: "Classe 1 (Fundo)", rgb: [239, 68, 68], hex: "#ef4444" },
    { name: "Classe 2 (Objeto)", rgb: [34, 197, 94], hex: "#22c55e" },
    { name: "Classe 3", rgb: [59, 130, 246], hex: "#3b82f6" },
    { name: "Classe 4", rgb: [234, 179, 8], hex: "#eab308" },
    { name: "Classe 5", rgb: [217, 70, 239], hex: "#d946ef" },
    { name: "Classe 6", rgb: [6, 182, 212], hex: "#06b6d4" },
    { name: "Classe 7", rgb: [249, 115, 22], hex: "#f97316" },
    { name: "Classe 8", rgb: [168, 85, 247], hex: "#a855f7" },
  ];

  const state = {
    width: 0,
    height: 0,
    imageBlob: null,
    imageElement: null,
    labelBuffer: null, // Uint8Array(width * height), 0 = unlabeled, 1..C = class
    undoStack: [],
    maskBuffer: null,  // Uint8Array(width * height) from backend segmentation
    maskBlob: null,
    detectedClasses: [],
    selectedExportClasses: new Set(),
    classes: [
      { id: 1, name: PALETTE[0].name, rgb: PALETTE[0].rgb, hex: PALETTE[0].hex },
      { id: 2, name: PALETTE[1].name, rgb: PALETTE[1].rgb, hex: PALETTE[1].hex },
    ],
    activeClassId: 2,
    tool: "circle", // circle | lasso | eraser
    brushRadius: 12,
    isDrawing: false,
    lastPt: null,
    lassoPoints: [],
    particleWalk: null, // { centroids, edges, max_iter, frames }
    segmentsIndexBuffer: null, // Uint16Array(width * height)
    animActive: false,
    animPlaying: false,
    animFrameFloat: 0,
    animLastFrameIdx: -1,
    animRafId: null,
    animLastTs: 0,
  };

  // DOM Elements
  const imgCanvas = document.getElementById("imgCanvas");
  const segCanvas = document.getElementById("segCanvas");
  const spCanvas = document.getElementById("spCanvas");
  const particleCanvas = document.getElementById("particleCanvas");
  const annotCanvas = document.getElementById("annotCanvas");
  const previewCanvas = document.getElementById("previewCanvas");
  const canvasStack = document.getElementById("canvasStack");
  const dropZone = document.getElementById("dropZone");

  const imgCtx = imgCanvas.getContext("2d");
  const segCtx = segCanvas.getContext("2d");
  const spCtx = spCanvas.getContext("2d");
  const particleCtx = particleCanvas.getContext("2d");
  const annotCtx = annotCanvas.getContext("2d");
  const previewCtx = previewCanvas.getContext("2d");

  const animBar = document.getElementById("animBar");
  const animPlayBtn = document.getElementById("animPlayBtn");
  const animRestartBtn = document.getElementById("animRestartBtn");
  const animScrubber = document.getElementById("animScrubber");
  const animIterVal = document.getElementById("animIterVal");
  const animMaxIterVal = document.getElementById("animMaxIterVal");
  const animSpeedEl = document.getElementById("animSpeed");
  const animLoopEl = document.getElementById("animLoop");
  const animShowGraphEl = document.getElementById("animShowGraph");
  const animStopBtn = document.getElementById("animStopBtn");

  const statusPill = document.getElementById("statusPill");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const loadingText = document.getElementById("loadingText");
  const sampleSelect = document.getElementById("sampleSelect");
  const fileInput = document.getElementById("fileInput");
  const classListEl = document.getElementById("classList");
  const exportSection = document.getElementById("exportSection");
  const exportBtn = document.getElementById("exportBtn");

  function setStatus(msg, kind = "") {
    statusPill.textContent = msg;
    statusPill.className = "status-pill" + (kind ? ` ${kind}` : "");
  }

  function setLoading(show, text = "Processando...") {
    loadingText.textContent = text;
    loadingOverlay.classList.toggle("hidden", !show);
  }

  function getClassMeta(id) {
    return state.classes.find((c) => c.id === id) || PALETTE[(id - 1) % PALETTE.length];
  }

  function renderClassList() {
    classListEl.innerHTML = "";
    for (const cls of state.classes) {
      const item = document.createElement("div");
      item.className = "class-item" + (cls.id === state.activeClassId ? " active" : "");
      item.innerHTML = `<span class="swatch" style="background:${cls.hex}"></span><span>${cls.name}</span>`;
      item.addEventListener("click", () => {
        state.activeClassId = cls.id;
        renderClassList();
      });
      classListEl.appendChild(item);
    }
  }

  function fitCanvasDisplay() {
    if (!state.width || !state.height) return;
    const stageRect = dropZone.getBoundingClientRect();
    const availW = Math.max(240, stageRect.width - 28);
    const availH = Math.max(240, stageRect.height - 28);
    const scale = Math.min(availW / state.width, availH / state.height, 1.35);
    canvasStack.style.width = `${Math.round(state.width * scale)}px`;
    canvasStack.style.height = `${Math.round(state.height * scale)}px`;
  }

  function resizeCanvases(w, h) {
    stopParticleAnimation(false);
    state.width = w;
    state.height = h;
    for (const c of [imgCanvas, segCanvas, spCanvas, particleCanvas, annotCanvas, previewCanvas]) {
      c.width = w;
      c.height = h;
    }
    fitCanvasDisplay();

    state.labelBuffer = new Uint8Array(w * h);
    state.undoStack = [];
    state.maskBuffer = null;
    state.maskBlob = null;
    state.particleWalk = null;
    state.segmentsIndexBuffer = null;
    state.detectedClasses = [];
    state.selectedExportClasses = new Set();

    segCtx.clearRect(0, 0, w, h);
    spCtx.clearRect(0, 0, w, h);
    particleCtx.clearRect(0, 0, w, h);
    annotCtx.clearRect(0, 0, w, h);
    previewCtx.clearRect(0, 0, w, h);
    animBar.classList.add("hidden");
    renderExportControls();
  }

  async function loadImageFromBlob(blob, labelName = "imagem") {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
      img.src = url;
    });
    URL.revokeObjectURL(url);

    // Limit very large uploads client-side to max 1024px to stay aligned with backend
    let w = img.naturalWidth;
    let h = img.naturalHeight;
    const maxDim = 1024;
    if (Math.max(w, h) > maxDim) {
      const s = maxDim / Math.max(w, h);
      w = Math.max(1, Math.round(w * s));
      h = Math.max(1, Math.round(h * s));
    }

    resizeCanvases(w, h);
    imgCtx.drawImage(img, 0, 0, w, h);
    state.imageElement = img;
    state.imageBlob = await new Promise((resolve) => imgCanvas.toBlob(resolve, "image/png"));
    setStatus(`Imagem carregada: ${labelName} (${w}×${h})`, "ok");
  }

  async function loadSamples() {
    const res = await fetch("/api/samples");
    const samples = await res.json();
    sampleSelect.innerHTML = "";
    for (const s of samples) {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = `${s.name} (${s.width}×${s.height})`;
      sampleSelect.appendChild(opt);
    }
    if (samples.length > 0) {
      // Prefer GrabCut flower sample if available, otherwise first builtin
      const preferred = samples.find((s) => s.id === "flower") || samples[0];
      sampleSelect.value = preferred.id;
      await selectSample(preferred.id);
    }
  }

  async function selectSample(sampleId) {
    setLoading(true, "Carregando imagem padrão...");
    try {
      const res = await fetch(`/api/samples/${encodeURIComponent(sampleId)}`);
      if (!res.ok) throw new Error("Falha ao carregar imagem padrão");
      const blob = await res.blob();
      await loadImageFromBlob(blob, sampleId);
    } catch (err) {
      setStatus(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  // Drawing helpers
  function canvasCoords(evt) {
    const rect = previewCanvas.getBoundingClientRect();
    const x = Math.floor(((evt.clientX - rect.left) / rect.width) * state.width);
    const y = Math.floor(((evt.clientY - rect.top) / rect.height) * state.height);
    return {
      x: Math.max(0, Math.min(state.width - 1, x)),
      y: Math.max(0, Math.min(state.height - 1, y)),
    };
  }

  function pushUndo() {
    if (!state.labelBuffer) return;
    state.undoStack.push(new Uint8Array(state.labelBuffer));
    if (state.undoStack.length > 25) state.undoStack.shift();
  }

  function stampCircle(cx, cy, radius, classId) {
    const w = state.width;
    const h = state.height;
    const r2 = radius * radius;
    const x0 = Math.max(0, cx - radius);
    const x1 = Math.min(w - 1, cx + radius);
    const y0 = Math.max(0, cy - radius);
    const y1 = Math.min(h - 1, cy + radius);
    for (let y = y0; y <= y1; y++) {
      const dy = y - cy;
      const row = y * w;
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx;
        if (dx * dx + dy * dy <= r2) {
          state.labelBuffer[row + x] = classId;
        }
      }
    }
  }

  function stampLine(p0, p1, radius, classId) {
    const dx = p1.x - p0.x;
    const dy = p1.y - p0.y;
    const dist = Math.hypot(dx, dy);
    const steps = Math.max(1, Math.ceil(dist / Math.max(1, radius * 0.35)));
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      stampCircle(Math.round(p0.x + dx * t), Math.round(p0.y + dy * t), radius, classId);
    }
  }

  function fillLasso(points, classId) {
    if (points.length < 3) return;
    const off = document.createElement("canvas");
    off.width = state.width;
    off.height = state.height;
    const ctx = off.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) {
      ctx.lineTo(points[i].x, points[i].y);
    }
    ctx.closePath();
    ctx.fill();
    const data = ctx.getImageData(0, 0, state.width, state.height).data;
    const buf = state.labelBuffer;
    for (let i = 0, p = 0; i < buf.length; i++, p += 4) {
      if (data[p + 3] > 127) {
        buf[i] = classId;
      }
    }
  }

  function redrawAnnotations() {
    const w = state.width;
    const h = state.height;
    if (!state.labelBuffer || w === 0) return;
    const imgData = annotCtx.createImageData(w, h);
    const d = imgData.data;
    const buf = state.labelBuffer;
    for (let i = 0, p = 0; i < buf.length; i++, p += 4) {
      const clsId = buf[i];
      if (clsId > 0) {
        const meta = getClassMeta(clsId);
        d[p] = meta.rgb[0];
        d[p + 1] = meta.rgb[1];
        d[p + 2] = meta.rgb[2];
        d[p + 3] = 215;
      }
    }
    annotCtx.putImageData(imgData, 0, 0);
  }

  function drawPreviewCursor(pt) {
    previewCtx.clearRect(0, 0, state.width, state.height);
    if (!pt) return;
    if (state.tool === "circle" || state.tool === "eraser") {
      previewCtx.save();
      previewCtx.beginPath();
      previewCtx.arc(pt.x, pt.y, state.brushRadius, 0, Math.PI * 2);
      previewCtx.strokeStyle = state.tool === "eraser" ? "#ffffff" : getClassMeta(state.activeClassId).hex;
      previewCtx.lineWidth = 2;
      previewCtx.stroke();
      previewCtx.restore();
    } else if (state.tool === "lasso" && state.lassoPoints.length > 1) {
      const pts = state.lassoPoints;
      previewCtx.save();
      previewCtx.beginPath();
      previewCtx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length; i++) previewCtx.lineTo(pts[i].x, pts[i].y);
      previewCtx.closePath();
      previewCtx.fillStyle = getClassMeta(state.activeClassId).hex + "44";
      previewCtx.strokeStyle = getClassMeta(state.activeClassId).hex;
      previewCtx.lineWidth = 2;
      previewCtx.setLineDash([5, 4]);
      previewCtx.fill();
      previewCtx.stroke();
      previewCtx.restore();
    }
  }

  function redrawSegmentation() {
    const w = state.width;
    const h = state.height;
    segCtx.clearRect(0, 0, w, h);
    if (!state.maskBuffer) return;

    const cutoutPreview = document.getElementById("toggleCutoutPreview").checked;
    if (cutoutPreview) {
      // Show transparent cutout directly on imgCanvas
      const origData = imgCtx.getImageData(0, 0, w, h);
      const out = segCtx.createImageData(w, h);
      const src = origData.data;
      const dst = out.data;
      for (let i = 0, p = 0; i < state.maskBuffer.length; i++, p += 4) {
        if (state.selectedExportClasses.has(state.maskBuffer[i])) {
          dst[p] = src[p];
          dst[p + 1] = src[p + 1];
          dst[p + 2] = src[p + 2];
          dst[p + 3] = 255;
        }
      }
      segCtx.putImageData(out, 0, 0);
      imgCanvas.style.opacity = "0";
      segCanvas.style.opacity = "1";
      return;
    }

    imgCanvas.style.opacity = "1";
    const imgData = segCtx.createImageData(w, h);
    const d = imgData.data;
    for (let i = 0, p = 0; i < state.maskBuffer.length; i++, p += 4) {
      const clsId = state.maskBuffer[i];
      if (clsId > 0) {
        const meta = getClassMeta(clsId);
        d[p] = meta.rgb[0];
        d[p + 1] = meta.rgb[1];
        d[p + 2] = meta.rgb[2];
        d[p + 3] = 255;
      }
    }
    segCtx.putImageData(imgData, 0, 0);
    updateLayerVisibility();
  }

  function updateLayerVisibility() {
    const cutoutPreview = document.getElementById("toggleCutoutPreview").checked;
    if (!cutoutPreview) {
      imgCanvas.style.opacity = "1";
      segCanvas.style.display = document.getElementById("toggleSeg").checked ? "block" : "none";
      segCanvas.style.opacity = String(Number(document.getElementById("segOpacity").value) / 100);
    } else {
      segCanvas.style.display = "block";
    }
    spCanvas.style.display = document.getElementById("toggleSp").checked ? "block" : "none";
    spCanvas.style.opacity = String(Number(document.getElementById("spOpacity").value) / 100);
    particleCanvas.style.display = document.getElementById("toggleParticles").checked ? "block" : "none";
    annotCanvas.style.display = document.getElementById("toggleAnnot").checked ? "block" : "none";
    annotCanvas.style.opacity = state.animActive ? "0.35" : "1";
  }

  async function decodeSegmentsIndexPngB64(b64) {
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
      img.src = `data:image/png;base64,${b64}`;
    });
    const off = document.createElement("canvas");
    off.width = state.width;
    off.height = state.height;
    const ctx = off.getContext("2d");
    ctx.drawImage(img, 0, 0, state.width, state.height);
    const data = ctx.getImageData(0, 0, state.width, state.height).data;
    const out = new Uint16Array(state.width * state.height);
    for (let i = 0, p = 0; i < out.length; i++, p += 4) {
      out[i] = data[p] | (data[p + 1] << 8);
    }
    return out;
  }

  function renderSuperpixelWaveForFrame(frame) {
    const w = state.width;
    const h = state.height;
    if (!state.segmentsIndexBuffer || !frame) return;
    const imgData = segCtx.createImageData(w, h);
    const d = imgData.data;
    const segIdx = state.segmentsIndexBuffer;
    const nodeClass = frame.node_class;
    const nodeEnergy = frame.node_energy;

    // Precompute RGB lookup per class id for fast inner loop
    const rgbCache = new Map();
    for (const cls of state.classes) {
      rgbCache.set(cls.id, cls.rgb);
    }

    for (let i = 0, p = 0; i < segIdx.length; i++, p += 4) {
      const nid = segIdx[i];
      const clsId = nodeClass[nid] || 0;
      const energy = nodeEnergy[nid] || 0;
      if (clsId > 0 && energy > 0) {
        let rgb = rgbCache.get(clsId);
        if (!rgb) {
          rgb = getClassMeta(clsId).rgb;
          rgbCache.set(clsId, rgb);
        }
        d[p] = rgb[0];
        d[p + 1] = rgb[1];
        d[p + 2] = rgb[2];
        d[p + 3] = Math.min(255, Math.max(45, energy));
      }
    }
    segCtx.putImageData(imgData, 0, 0);
  }

  function renderParticlesOnCanvas(frame, frac) {
    const w = state.width;
    const h = state.height;
    particleCtx.clearRect(0, 0, w, h);
    if (!state.particleWalk || !frame) return;

    const { centroids, edges } = state.particleWalk;

    // Optional faint superpixel adjacency graph
    if (animShowGraphEl.checked && edges && edges.length > 0) {
      particleCtx.save();
      particleCtx.strokeStyle = "rgba(255, 255, 255, 0.16)";
      particleCtx.lineWidth = 0.75;
      particleCtx.beginPath();
      for (let i = 0; i < edges.length; i++) {
        const a = centroids[edges[i][0]];
        const b = centroids[edges[i][1]];
        if (!a || !b) continue;
        particleCtx.moveTo(a[0], a[1]);
        particleCtx.lineTo(b[0], b[1]);
      }
      particleCtx.stroke();
      particleCtx.restore();
    }

    // Draw moving glowing particles along active LCU edge flows
    const flows = frame.flows || [];
    particleCtx.save();
    for (let i = 0; i < flows.length; i++) {
      const [src, dst, clsId, strength] = flows[i];
      const p0 = centroids[src];
      const p1 = centroids[dst];
      if (!p0 || !p1) continue;

      const meta = getClassMeta(clsId);
      const [r, g, b] = meta.rgb;
      const norm = strength / 255;
      const beads = strength > 180 ? 2 : 1;

      // Subtle directional flow line
      particleCtx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${(0.18 + norm * 0.35).toFixed(2)})`;
      particleCtx.lineWidth = 1 + norm * 1.4;
      particleCtx.beginPath();
      particleCtx.moveTo(p0[0], p0[1]);
      particleCtx.lineTo(p1[0], p1[1]);
      particleCtx.stroke();

      for (let k = 0; k < beads; k++) {
        const t = (frac + k / beads + (i * 0.17) % 1) % 1;
        const px = p0[0] + (p1[0] - p0[0]) * t;
        const py = p0[1] + (p1[1] - p0[1]) * t;
        const tailT = Math.max(0, t - 0.22);
        const tx = p0[0] + (p1[0] - p0[0]) * tailT;
        const ty = p0[1] + (p1[1] - p0[1]) * tailT;

        // Luminous comet tail
        particleCtx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${(0.45 + norm * 0.45).toFixed(2)})`;
        particleCtx.lineWidth = 1.6 + norm * 1.8;
        particleCtx.beginPath();
        particleCtx.moveTo(tx, ty);
        particleCtx.lineTo(px, py);
        particleCtx.stroke();

        // Colored outer halo with dark ring for crisp contrast over any image
        const radius = 2.8 + norm * 2.8;
        particleCtx.fillStyle = "rgba(10, 12, 18, 0.7)";
        particleCtx.beginPath();
        particleCtx.arc(px, py, radius + 1.1, 0, Math.PI * 2);
        particleCtx.fill();

        particleCtx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.96)`;
        particleCtx.beginPath();
        particleCtx.arc(px, py, radius, 0, Math.PI * 2);
        particleCtx.fill();

        // Bright white core
        particleCtx.fillStyle = "rgba(255, 255, 255, 0.95)";
        particleCtx.beginPath();
        particleCtx.arc(px, py, radius * 0.45, 0, Math.PI * 2);
        particleCtx.fill();
      }
    }

    // Highlight active superpixel centroids on frame 0 (initial seed particles)
    if (flows.length === 0) {
      const nodeClass = frame.node_class;
      const nodeEnergy = frame.node_energy;
      for (let i = 0; i < nodeClass.length; i++) {
        const clsId = nodeClass[i];
        if (clsId > 0 && nodeEnergy[i] > 0 && centroids[i]) {
          const [r, g, b] = getClassMeta(clsId).rgb;
          const [cx, cy] = centroids[i];
          particleCtx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.95)`;
          particleCtx.beginPath();
          particleCtx.arc(cx, cy, 3.6, 0, Math.PI * 2);
          particleCtx.fill();
          particleCtx.fillStyle = "#ffffff";
          particleCtx.beginPath();
          particleCtx.arc(cx, cy, 1.5, 0, Math.PI * 2);
          particleCtx.fill();
        }
      }
    }
    particleCtx.restore();
  }

  function renderAnimationAt(frameFloat, forceWaveRedraw = false) {
    if (!state.particleWalk || !state.particleWalk.frames.length) return;
    const frames = state.particleWalk.frames;
    const clamped = Math.max(0, Math.min(frames.length - 1, frameFloat));
    const idx = Math.min(frames.length - 1, Math.floor(clamped));
    const frac = clamped - idx;
    const frame = frames[idx];

    if (forceWaveRedraw || idx !== state.animLastFrameIdx) {
      renderSuperpixelWaveForFrame(frame);
      state.animLastFrameIdx = idx;
      animScrubber.value = String(idx);
      animIterVal.textContent = String(frame.iteration);
    }
    renderParticlesOnCanvas(frame, frac);
  }

  function animTick(ts) {
    if (!state.animPlaying || !state.particleWalk) return;
    if (!state.animLastTs) state.animLastTs = ts;
    const dtSec = Math.min(0.1, (ts - state.animLastTs) / 1000);
    state.animLastTs = ts;

    const speed = Number(animSpeedEl.value) || 1;
    const fps = 4.2 * speed;
    const maxIdx = state.particleWalk.frames.length - 1;
    state.animFrameFloat += dtSec * fps;

    if (state.animFrameFloat >= maxIdx) {
      if (animLoopEl.checked) {
        state.animFrameFloat = 0;
      } else {
        state.animFrameFloat = maxIdx;
        renderAnimationAt(state.animFrameFloat, true);
        pauseParticleAnimation();
        return;
      }
    }

    renderAnimationAt(state.animFrameFloat);
    state.animRafId = requestAnimationFrame(animTick);
  }

  function playParticleAnimation() {
    if (!state.particleWalk || !state.particleWalk.frames.length) return;
    if (document.getElementById("toggleCutoutPreview").checked) {
      document.getElementById("toggleCutoutPreview").checked = false;
    }
    state.animActive = true;
    state.animPlaying = true;
    state.animLastTs = 0;
    const maxIdx = state.particleWalk.frames.length - 1;
    if (state.animFrameFloat >= maxIdx) {
      state.animFrameFloat = 0;
    }
    animPlayBtn.textContent = "⏸ Pausar";
    document.getElementById("toggleSeg").checked = true;
    document.getElementById("toggleSp").checked = true;
    document.getElementById("toggleParticles").checked = true;
    updateLayerVisibility();
    renderAnimationAt(state.animFrameFloat, true);
    if (state.animRafId) cancelAnimationFrame(state.animRafId);
    state.animRafId = requestAnimationFrame(animTick);
  }

  function pauseParticleAnimation() {
    state.animPlaying = false;
    animPlayBtn.textContent = "▶ Reproduzir";
    if (state.animRafId) {
      cancelAnimationFrame(state.animRafId);
      state.animRafId = null;
    }
  }

  function stopParticleAnimation(restoreFinalMask = true) {
    pauseParticleAnimation();
    state.animActive = false;
    state.animLastFrameIdx = -1;
    particleCtx.clearRect(0, 0, state.width, state.height);
    updateLayerVisibility();
    if (restoreFinalMask && state.maskBuffer) {
      redrawSegmentation();
    }
  }

  async function drawBase64ToCanvas(b64, ctx) {
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
      img.src = `data:image/png;base64,${b64}`;
    });
    ctx.clearRect(0, 0, state.width, state.height);
    ctx.drawImage(img, 0, 0, state.width, state.height);
  }

  async function decodeGrayPngB64(b64) {
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
      img.src = `data:image/png;base64,${b64}`;
    });
    const off = document.createElement("canvas");
    off.width = state.width;
    off.height = state.height;
    const ctx = off.getContext("2d");
    ctx.drawImage(img, 0, 0, state.width, state.height);
    const data = ctx.getImageData(0, 0, state.width, state.height).data;
    const out = new Uint8Array(state.width * state.height);
    for (let i = 0, p = 0; i < out.length; i++, p += 4) {
      out[i] = data[p];
    }
    const blob = await (await fetch(`data:image/png;base64,${b64}`)).blob();
    return { buffer: out, blob };
  }

  async function encodeLabelBufferToPngBlob() {
    const off = document.createElement("canvas");
    off.width = state.width;
    off.height = state.height;
    const ctx = off.getContext("2d");
    const imgData = ctx.createImageData(state.width, state.height);
    const d = imgData.data;
    for (let i = 0, p = 0; i < state.labelBuffer.length; i++, p += 4) {
      const v = state.labelBuffer[i];
      d[p] = v;
      d[p + 1] = v;
      d[p + 2] = v;
      d[p + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    return new Promise((resolve) => off.toBlob(resolve, "image/png"));
  }

  function collectParams() {
    return {
      superpixel_method: document.getElementById("spMethod").value,
      superpixel_segments: Number(document.getElementById("spSegments").value),
      superpixel_compactness: Number(document.getElementById("spCompactness").value),
      superpixel_sigma: Number(document.getElementById("spSigma").value),
      superpixel_slic_zero: document.getElementById("spSlicZero").checked,
      superpixel_felzenszwalb_scale: Number(document.getElementById("fhScale").value),
      superpixel_felzenszwalb_min_size: Number(document.getElementById("fhMinSize").value),
      feature_extraction: document.getElementById("featureExtraction").value,
      feature_similarity: document.getElementById("featureSimilarity").value,
      feature_rbf_scale: Number(document.getElementById("rbfScale").value),
      feature_border_contrast_weight: document.getElementById("featureBorderContrast").checked,
      lcu_max_iter: Number(document.getElementById("lcuMaxIter").value),
      lcu_competition_level: Number(document.getElementById("lcuComp").value),
      lcu_weighted_degree: document.getElementById("lcuWeightedDegree").checked,
      lcu_weighted_vote: document.getElementById("lcuWeightedVote").checked,
      lcu_balanced_budget: document.getElementById("lcuBalancedBudget").checked,
      lcu_boundary_attenuation: Number(document.getElementById("lcuBoundaryAtten").value),
    };
  }

  function renderExportControls() {
    if (state.detectedClasses.length === 0) {
      exportSection.className = "export-empty";
      exportSection.textContent = "Execute a segmentação para escolher quais segmentos manter no recorte PNG.";
      exportBtn.disabled = true;
      return;
    }
    exportSection.className = "export-list";
    exportSection.innerHTML = "";
    for (const clsId of state.detectedClasses) {
      const meta = getClassMeta(clsId);
      const label = document.createElement("label");
      label.className = "export-item";
      const checked = state.selectedExportClasses.has(clsId) ? "checked" : "";
      label.innerHTML = `<input type="checkbox" value="${clsId}" ${checked} /><span class="swatch" style="background:${meta.hex}"></span><span>${meta.name}</span>`;
      label.querySelector("input").addEventListener("change", (e) => {
        if (e.target.checked) state.selectedExportClasses.add(clsId);
        else state.selectedExportClasses.delete(clsId);
        exportBtn.disabled = state.selectedExportClasses.size === 0;
        if (document.getElementById("toggleCutoutPreview").checked) {
          redrawSegmentation();
        }
      });
      exportSection.appendChild(label);
    }
    exportBtn.disabled = state.selectedExportClasses.size === 0;
  }

  async function handlePreviewSuperpixels() {
    if (!state.imageBlob) return;
    setLoading(true, "Calculando superpixels...");
    try {
      const p = collectParams();
      const form = new FormData();
      form.append("image", state.imageBlob, "image.png");
      form.append("params", JSON.stringify({
        superpixel_segments: p.superpixel_segments,
        superpixel_compactness: p.superpixel_compactness,
        superpixel_sigma: p.superpixel_sigma,
        superpixel_slic_zero: p.superpixel_slic_zero,
      }));
      const res = await fetch("/api/superpixels", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Erro ao calcular superpixels");
      await drawBase64ToCanvas(data.superpixels_png_b64, spCtx);
      document.getElementById("toggleSp").checked = true;
      updateLayerVisibility();
      setStatus(`Superpixels: ${data.n_superpixels} (${data.elapsed_ms} ms)`, "ok");
    } catch (err) {
      setStatus(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  async function handleSegment() {
    if (!state.imageBlob || !state.labelBuffer) return;
    stopParticleAnimation(false);
    setLoading(true, "Executando EGSIS & passeio das partículas...");
    try {
      const labelsBlob = await encodeLabelBufferToPngBlob();
      const params = collectParams();
      params.record_history = true;
      params.max_history_frames = 36;
      const form = new FormData();
      form.append("image", state.imageBlob, "image.png");
      form.append("labels", labelsBlob, "labels.png");
      form.append("params", JSON.stringify(params));

      const res = await fetch("/api/segment", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Erro na segmentação");

      const decoded = await decodeGrayPngB64(data.mask_png_b64);
      state.maskBuffer = decoded.buffer;
      state.maskBlob = decoded.blob;
      state.detectedClasses = data.classes;
      const nonBg = data.classes.filter((c) => c !== 1);
      state.selectedExportClasses = new Set(nonBg.length > 0 ? nonBg : data.classes);

      await drawBase64ToCanvas(data.superpixels_png_b64, spCtx);
      renderExportControls();

      if (data.particle_walk && data.particle_walk.frames.length > 0) {
        state.particleWalk = data.particle_walk;
        state.segmentsIndexBuffer = await decodeSegmentsIndexPngB64(
          data.particle_walk.segments_png_b64
        );
        state.animFrameFloat = 0;
        state.animLastFrameIdx = -1;
        animScrubber.max = String(data.particle_walk.frames.length - 1);
        animScrubber.value = "0";
        animIterVal.textContent = "0";
        animMaxIterVal.textContent = String(data.particle_walk.max_iter);
        animBar.classList.remove("hidden");
        fitCanvasDisplay();
        playParticleAnimation();
        setStatus(
          `${data.n_superpixels} superpixels · ${data.particle_walk.frames.length} quadros (${data.elapsed_ms} ms)`,
          "ok"
        );
      } else {
        redrawSegmentation();
        setStatus(`Segmentado: ${data.n_superpixels} superpixels (${data.elapsed_ms} ms)`, "ok");
      }
    } catch (err) {
      setStatus(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  async function handleExport() {
    if (!state.imageBlob || !state.maskBlob || state.selectedExportClasses.size === 0) return;
    setLoading(true, "Gerando PNG transparente...");
    try {
      const form = new FormData();
      form.append("image", state.imageBlob, "image.png");
      form.append("mask", state.maskBlob, "mask.png");
      form.append("selected_classes", JSON.stringify(Array.from(state.selectedExportClasses)));
      const res = await fetch("/api/export", { method: "POST", body: form });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Erro ao exportar PNG");
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "egsis_cutout.png";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      setStatus("PNG transparente exportado!", "ok");
    } catch (err) {
      setStatus(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  // Event bindings
  previewCanvas.addEventListener("pointerdown", (e) => {
    if (!state.labelBuffer) return;
    previewCanvas.setPointerCapture(e.pointerId);
    const pt = canvasCoords(e);
    pushUndo();
    state.isDrawing = true;
    state.lastPt = pt;
    if (state.tool === "lasso") {
      state.lassoPoints = [pt];
    } else {
      const clsId = state.tool === "eraser" ? 0 : state.activeClassId;
      stampCircle(pt.x, pt.y, state.brushRadius, clsId);
      redrawAnnotations();
    }
    drawPreviewCursor(pt);
  });

  previewCanvas.addEventListener("pointermove", (e) => {
    if (!state.labelBuffer) return;
    const pt = canvasCoords(e);
    if (state.isDrawing) {
      if (state.tool === "lasso") {
        state.lassoPoints.push(pt);
      } else {
        const clsId = state.tool === "eraser" ? 0 : state.activeClassId;
        stampLine(state.lastPt || pt, pt, state.brushRadius, clsId);
        state.lastPt = pt;
        redrawAnnotations();
      }
    }
    drawPreviewCursor(pt);
  });

  function finishStroke() {
    if (!state.isDrawing) return;
    state.isDrawing = false;
    if (state.tool === "lasso" && state.lassoPoints.length >= 3) {
      fillLasso(state.lassoPoints, state.activeClassId);
      redrawAnnotations();
    }
    state.lassoPoints = [];
    state.lastPt = null;
    previewCtx.clearRect(0, 0, state.width, state.height);
  }

  previewCanvas.addEventListener("pointerup", finishStroke);
  previewCanvas.addEventListener("pointercancel", finishStroke);
  previewCanvas.addEventListener("pointerleave", () => {
    if (!state.isDrawing) previewCtx.clearRect(0, 0, state.width, state.height);
  });

  // Tools
  document.querySelectorAll(".tool-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tool-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.tool = btn.dataset.tool;
    });
  });

  // Sliders value bindings
  const sliderPairs = [
    ["brushRadius", "brushRadiusVal", (v) => { state.brushRadius = Number(v); }],
    ["spSegments", "spSegmentsVal"],
    ["fhScale", "fhScaleVal"],
    ["fhMinSize", "fhMinSizeVal"],
    ["spCompactness", "spCompactnessVal"],
    ["spSigma", "spSigmaVal"],
    ["rbfScale", "rbfScaleVal"],
    ["lcuMaxIter", "lcuMaxIterVal"],
    ["lcuComp", "lcuCompVal"],
    ["lcuBoundaryAtten", "lcuBoundaryAttenVal"],
  ];
  for (const [id, valId, cb] of sliderPairs) {
    const el = document.getElementById(id);
    const out = document.getElementById(valId);
    el.addEventListener("input", () => {
      out.textContent = el.value;
      if (cb) cb(el.value);
    });
  }

  function updateSpMethodFields() {
    const isFh = document.getElementById("spMethod").value === "felzenszwalb";
    document.getElementById("fhParamsField").style.display = isFh ? "grid" : "none";
    document.getElementById("spSegmentsField").style.display = isFh ? "none" : "block";
  }
  document.getElementById("spMethod").addEventListener("change", updateSpMethodFields);
  updateSpMethodFields();

  document.getElementById("featureSimilarity").addEventListener("change", (e) => {
    document.getElementById("rbfScaleField").style.display =
      e.target.value === "adaptive_rbf" ? "block" : "none";
  });

  // Layer toggles
  for (const id of ["toggleSeg", "segOpacity", "toggleSp", "spOpacity", "toggleParticles", "toggleAnnot"]) {
    document.getElementById(id).addEventListener("input", updateLayerVisibility);
  }
  document.getElementById("toggleCutoutPreview").addEventListener("change", () => {
    if (document.getElementById("toggleCutoutPreview").checked && state.animActive) {
      stopParticleAnimation(true);
    } else {
      redrawSegmentation();
    }
  });

  // Particle animation controls
  animPlayBtn.addEventListener("click", () => {
    if (state.animPlaying) pauseParticleAnimation();
    else playParticleAnimation();
  });
  animRestartBtn.addEventListener("click", () => {
    if (!state.particleWalk) return;
    state.animFrameFloat = 0;
    state.animActive = true;
    renderAnimationAt(0, true);
  });
  animScrubber.addEventListener("input", () => {
    if (!state.particleWalk) return;
    pauseParticleAnimation();
    state.animActive = true;
    state.animFrameFloat = Number(animScrubber.value);
    renderAnimationAt(state.animFrameFloat, true);
  });
  animShowGraphEl.addEventListener("change", () => {
    if (state.animActive) renderAnimationAt(state.animFrameFloat, false);
  });
  animStopBtn.addEventListener("click", () => stopParticleAnimation(true));

  // Undo / Clear
  function doUndo() {
    if (state.undoStack.length === 0) return;
    state.labelBuffer = state.undoStack.pop();
    redrawAnnotations();
  }
  document.getElementById("undoBtn").addEventListener("click", doUndo);
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      doUndo();
    }
  });
  document.getElementById("clearAnnotBtn").addEventListener("click", () => {
    if (!state.labelBuffer) return;
    pushUndo();
    state.labelBuffer.fill(0);
    redrawAnnotations();
  });

  // Add class
  document.getElementById("addClassBtn").addEventListener("click", () => {
    const nextId = state.classes.length + 1;
    const pal = PALETTE[(nextId - 1) % PALETTE.length];
    state.classes.push({
      id: nextId,
      name: `Classe ${nextId}`,
      rgb: pal.rgb,
      hex: pal.hex,
    });
    state.activeClassId = nextId;
    renderClassList();
  });

  // Sample & File upload
  sampleSelect.addEventListener("change", () => selectSample(sampleSelect.value));
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files[0];
    if (file) await loadImageFromBlob(file, file.name);
    fileInput.value = "";
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", async (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) {
      await loadImageFromBlob(file, file.name);
    }
  });

  // Actions
  document.getElementById("previewSpBtn").addEventListener("click", handlePreviewSuperpixels);
  document.getElementById("segmentBtn").addEventListener("click", handleSegment);
  exportBtn.addEventListener("click", handleExport);
  window.addEventListener("resize", fitCanvasDisplay);

  // Init
  renderClassList();
  updateLayerVisibility();
  loadSamples();
})();
