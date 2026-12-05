/**
 * ApacFaceLandmarker - a drop-in replacement for MediaPipe's FaceLandmarker (Tasks Vision), powered by APAC-Face.
 * ==============================================================================================================
 * Same interface and the same result shape as MediaPipe:
 *
 *   const landmarker = await ApacFaceLandmarker.createFromOptions(vision, fileset, {
 *     modelMetaPath: "./models/apac_face_mesh.json",   // written by python -m src.export_fullmesh
 *     detectorPath: "./models/face_detector.tflite",    // MediaPipe's own face detector (Apache-2.0)
 *     runningMode: "IMAGE" | "VIDEO", numFaces: 1 });
 *   const r = await landmarker.detect(image);                 // MediaPipe: landmarker.detect(image)
 *   const r = await landmarker.detectForVideo(video, nowMs);  // MediaPipe: landmarker.detectForVideo(video, nowMs)
 *   r.faceLandmarks[i]               -> 478 {x, y, z} for face i, normalised like MediaPipe (z in image widths)
 *   r.facialTransformationMatrixes[i] -> {rows: 4, columns: 4, data: [16]} (head pose of face i)
 *   r.faceBlendshapes                -> [] (not provided)
 *   r.apacPoints98[i]                -> the 98 human-trained points of face i, in pixels (extra)
 *
 * Several faces: up to numFaces (default 1, as in MediaPipe), largest face first. In VIDEO mode each
 * face is tracked from its previous points and keeps its index between frames; the detector runs again every
 * redetectEvery frames (and on every frame while no face is tracked).
 *
 * Speed: the network runs on the GPU through WebGPU when the browser has it (needs ONNX Runtime Web's WebGPU
 * build, ort.webgpu.min.js), otherwise on the CPU (WASM) with the smaller 8-bit model when the export provides
 * one (meta.model_file_int8). Force a choice with options.backend = "webgpu" | "wasm". `landmarker.backend`
 * says which one is in use.
 *
 * The one difference: detect / detectForVideo return a Promise (ONNX Runtime Web runs asynchronously), so the
 * call sites add `await`. The mesh uses MediaPipe's topology, so FaceLandmarker.FACE_LANDMARKS_* constants and
 * every landmark index stay valid.
 *
 * What is ours and what is not:
 *   - all 478 points, depth and iris come from the APAC-Face network (ONNX); MediaPipe's landmark model is not run;
 *   - the network's 98-point head is trained on human labels; its 478-point mesh head was distilled from
 *     MediaPipe's output (no hand-labelled 478-point data exists) and corrected towards the 98 human-trained
 *     points on the points the two share;
 *   - the face is located by MediaPipe's small face detector (BlazeFace), then tracked from frame to frame;
 *   - head pose is computed from the mesh (fitted against MediaPipe's matrices on training faces).
 * Requires ONNX Runtime Web (global `ort`) and the MediaPipe Tasks Vision module (for the face detector only).
 */

const APAC_ORT_VERSION = "1.20.1";

/** Eigen-decomposition of a small symmetric matrix (Jacobi rotations). Returns {values, vectors (columns)}. */
function jacobiEigen(a) {
  const n = a.length;
  const m = a.map((r) => r.slice());
  const v = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += m[i][j] * m[i][j];
    if (off < 1e-18) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(m[p][q]) < 1e-15) continue;
        const theta = (m[q][q] - m[p][p]) / (2 * m[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const mkp = m[k][p], mkq = m[k][q];
          m[k][p] = c * mkp - s * mkq; m[k][q] = s * mkp + c * mkq;
        }
        for (let k = 0; k < n; k++) {
          const mpk = m[p][k], mqk = m[q][k];
          m[p][k] = c * mpk - s * mqk; m[q][k] = s * mpk + c * mqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  return { values: m.map((r, i) => r[i]), vectors: v };
}

/** Rotation R (3x3, rows) best aligning src to dst points (Horn's quaternion method, same as Umeyama's R). */
function alignRotation(src, dst) {
  const n = src.length;
  const ms = [0, 0, 0], md = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { ms[k] += src[i][k] / n; md[k] += dst[i][k] / n; }
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) S[a][b] += (src[i][a] - ms[a]) * (dst[i][b] - md[b]);
  }
  const [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = S;
  const N = [
    [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
    [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
    [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
    [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz]
  ];
  const { values, vectors } = jacobiEigen(N);
  const k = values.indexOf(Math.max(...values));
  const [w, x, y, z] = [0, 1, 2, 3].map((i) => vectors[i][k]);
  return [
    [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z]
  ];
}

const matMul = (a, b) => a.map((r) => b[0].map((_, j) => r.reduce((s, v, k) => s + v * b[k][j], 0)));

export class ApacFaceLandmarker {
  static async createFromOptions(vision, fileset, options = {}) {
    const lm = new ApacFaceLandmarker();
    await lm._init(vision, fileset, options);
    return lm;
  }

  async _init(vision, fileset, options) {
    if (typeof ort === "undefined") throw new Error("ONNX Runtime Web (global ort) is required");
    const metaUrl = options.modelMetaPath || "./models/apac_face_mesh.json";
    this.meta = await (await fetch(metaUrl, { cache: "no-cache" })).json();
    const base = metaUrl.slice(0, metaUrl.lastIndexOf("/") + 1);
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${APAC_ORT_VERSION}/dist/`;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    this.session = null;
    const wantGpu = options.backend ? options.backend === "webgpu" : !!(self.navigator && navigator.gpu);
    if (wantGpu) {
      try {
        if (!(await navigator.gpu.requestAdapter())) throw new Error("no WebGPU adapter");
        this.session = await ort.InferenceSession.create(base + this.meta.model_file,
          { executionProviders: ["webgpu"], graphOptimizationLevel: "all" });
        this.backend = "webgpu";
      } catch (e) {
        if (options.backend === "webgpu") throw e;            // asked for explicitly: do not hide the failure
      }
    }
    if (!this.session) {
      const file = options.useInt8 === false ? this.meta.model_file : (this.meta.model_file_int8 || this.meta.model_file);
      this.session = await ort.InferenceSession.create(base + file,
        { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      this.backend = file === this.meta.model_file ? "wasm" : "wasm-int8";
    }
    this.runningMode = options.runningMode || "IMAGE";
    this.numFaces = Math.max(1, options.numFaces || 1);
    this.detector = null;
    for (const delegate of ["GPU", "CPU"]) {
      try {
        this.detector = await vision.FaceDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: options.detectorPath || base + "face_detector.tflite", delegate },
          runningMode: "IMAGE", minDetectionConfidence: options.minFaceDetectionConfidence ?? 0.5
        });
        break;
      } catch (e) { /* try the next delegate */ }
    }
    if (!this.detector) throw new Error("Face detector could not be created");
    const S = this.meta.input_size;
    this.canvas = document.createElement("canvas");
    this.canvas.width = this.canvas.height = S;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    this.redetectEvery = options.redetectEvery || this.meta.redetect_every || 15;
    this.tracks = [];
    this.framesSinceDetect = 0;
  }

  async setOptions(options = {}) {
    if (options.runningMode) { this.runningMode = options.runningMode; this.tracks = []; }
    if (options.numFaces) { this.numFaces = Math.max(1, options.numFaces); this.tracks = []; }
  }

  close() {
    if (this.detector) this.detector.close();
    this.session = null;
  }

  async detect(image) {
    this.tracks = [];
    return this._run(image, false);
  }

  async detectForVideo(video, timestampMs) {
    return this._run(video, true, timestampMs);
  }

  _size(el) {
    return [el.videoWidth || el.naturalWidth || el.width, el.videoHeight || el.naturalHeight || el.height];
  }

  /** Crop boxes of the detected faces, largest first (the photo's subject; also the face kept when
   *  numFaces is 1), at most numFaces. */
  _detectBoxes(input) {
    const res = this.detector.detect(input);
    const area = (d) => d.boundingBox.width * d.boundingBox.height;
    const dets = (res.detections || []).slice().sort((a, b) => area(b) - area(a));
    const c = this.meta.face_box_calibration;
    return dets.slice(0, this.numFaces).map(({ boundingBox: b }) => {
      const size = Math.max(b.width, b.height);
      return { cx: b.originX + b.width / 2 + c.dx * size, cy: b.originY + b.height / 2 + c.dy * size,
               side: c.side_ratio * size };
    });
  }

  /** Video: keep each tracked face's index; new detections take the nearest track (by box centre). */
  _matchTracks(boxes) {
    const used = new Set(), out = [];
    for (const tr of this.tracks) {
      const tb = this._boxFrom(tr.pts);
      let best = -1, bestD = Infinity;
      boxes.forEach((b, i) => {
        const d = Math.hypot(b.cx - tb.cx, b.cy - tb.cy);
        if (!used.has(i) && d < 0.5 * Math.max(b.side, tb.side) && d < bestD) { best = i; bestD = d; }
      });
      if (best >= 0) { used.add(best); out.push(boxes[best]); }
    }
    boxes.forEach((b, i) => { if (!used.has(i)) out.push(b); });
    return out.slice(0, this.numFaces);
  }

  /** Video: drop a tracked face that has drifted onto another one (boxes mostly overlapping). */
  _dedupe(boxes) {
    const keep = [];
    for (const b of boxes) {
      const clash = keep.some((k) => Math.hypot(b.cx - k.cx, b.cy - k.cy) < 0.3 * Math.min(b.side, k.side));
      if (!clash) keep.push(b);
    }
    return keep;
  }

  _boxFrom(pts) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const [x, y] of pts) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, side: Math.max(x1 - x0, y1 - y0) * this.meta.box_scale };
  }

  async _predict(input, box) {
    const S = this.meta.input_size, s = S / box.side;
    const tx = (S - 1) / 2 - s * box.cx, ty = (S - 1) / 2 - s * box.cy;
    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, S, S);
    ctx.setTransform(s, 0, 0, s, tx + 0.5 - 0.5 * s, ty + 0.5 - 0.5 * s);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "low";
    ctx.drawImage(input, 0, 0);
    const rgba = ctx.getImageData(0, 0, S, S).data, n = S * S;
    const [m0, m1, m2] = this.meta.mean, [d0, d1, d2] = this.meta.std;
    const chw = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      chw[i] = (rgba[4 * i] / 255 - m0) / d0;
      chw[n + i] = (rgba[4 * i + 1] / 255 - m1) / d1;
      chw[2 * n + i] = (rgba[4 * i + 2] / 255 - m2) / d2;
    }
    const out = await this.session.run({ [this.meta.input_name]: new ort.Tensor("float32", chw, [1, 3, S, S]) });
    const p98 = out[this.meta.output_points].data, mesh = out[this.meta.output_mesh].data;
    const pts = [], verts = [];
    for (let k = 0; k < this.meta.num_landmarks; k++) pts.push([(p98[2 * k] * S - tx) / s, (p98[2 * k + 1] * S - ty) / s]);
    for (let k = 0; k < this.meta.mesh_points; k++) {
      verts.push([(mesh[3 * k] * S - tx) / s, (mesh[3 * k + 1] * S - ty) / s, mesh[3 * k + 2] * S / s]);
    }
    return { pts, verts };
  }

  /** Same as correct_mesh in src/full_swap.py: the 68 mesh points shared with the 98-point layout move to the
   *  human-trained head's positions (in MediaPipe's labelling convention); the rest follow a smooth field. */
  _correct(verts, pts) {
    const c = this.meta.correction;
    const p68 = c.anchors_98.map((i) => pts[i]);
    const a = p68[36], b = p68[45];                       // outer eye corners of the 68-point layout
    const vx = b[0] - a[0], vy = b[1] - a[1], scale = Math.hypot(vx, vy);
    const cs = vx / scale, sn = vy / scale;
    const target = p68.map(([x, y], k) => {
      const [ox, oy] = c.offset_68[k];
      return [x - (cs * ox - sn * oy) * scale, y - (sn * ox + cs * oy) * scale];
    });
    const anchors = c.anchors_mesh;
    const disp = anchors.map((m, k) => [target[k][0] - verts[m][0], target[k][1] - verts[m][1]]);
    const iod = Math.hypot(verts[33][0] - verts[263][0], verts[33][1] - verts[263][1]);
    const s2 = (c.sigma * iod) ** 2;
    const out = verts.map((v) => {
      let wx = 0, wy = 0, ws = 0;
      for (let k = 0; k < anchors.length; k++) {
        const q = verts[anchors[k]];
        const wgt = Math.exp(-0.5 * ((v[0] - q[0]) ** 2 + (v[1] - q[1]) ** 2) / s2);
        wx += wgt * disp[k][0]; wy += wgt * disp[k][1]; ws += wgt;
      }
      return [v[0] + wx / Math.max(ws, 1e-9), v[1] + wy / Math.max(ws, 1e-9), v[2]];
    });
    anchors.forEach((m, k) => { out[m][0] = target[k][0]; out[m][1] = target[k][1]; });
    return out;
  }

  _pose(verts, w, h) {
    const p = this.meta.pose;
    const r = alignRotation(p.reference, verts);
    const rot = matMul(matMul(matMul(p.axes, r), p.axes), p.c);
    let cx = 0, cy = 0;
    for (const v of verts) { cx += v[0]; cy += v[1]; }
    cx /= verts.length; cy /= verts.length;
    let ss = 0;
    for (const v of verts) ss += (v[0] - cx) ** 2 + (v[1] - cy) ** 2;
    const size = Math.sqrt(ss / verts.length);
    const f = [cx / w - 0.5, cy / h - 0.5, w / Math.max(size, 1e-6) / 100, 1];
    const t = [0, 1, 2].map((j) => f.reduce((s, v, i) => s + v * p.translation[i][j], 0));
    const m = [[...rot[0], t[0]], [...rot[1], t[1]], [...rot[2], t[2]], [0, 0, 0, 1]];
    // Same element order as MediaPipe's matrix data (meta.pose.layout, checked against MediaPipe in the browser)
    const data = p.layout === "column-major" ? [0, 1, 2, 3].flatMap((j) => m.map((row) => row[j])) : m.flat();
    return { rows: 4, columns: 4, data };
  }

  async _run(input, isVideo) {
    const [w, h] = this._size(input);
    let boxes;
    if (isVideo && this.tracks.length && this.framesSinceDetect < this.redetectEvery) {
      boxes = this._dedupe(this.tracks.map((tr) => this._boxFrom(tr.pts)));
      this.framesSinceDetect += 1;
    } else {
      boxes = this._detectBoxes(input);
      if (isVideo) { boxes = this._matchTracks(boxes); this.framesSinceDetect = 1; }
    }
    const result = { faceLandmarks: [], faceBlendshapes: [], facialTransformationMatrixes: [], apacPoints98: [] };
    const tracks = [];
    for (const box of boxes) {
      let { pts, verts } = await this._predict(input, box);
      if (!isVideo && this.meta.image_refine_passes) {         // photos: re-crop around the prediction
        for (let i = 0; i < this.meta.image_refine_passes; i++) ({ pts, verts } = await this._predict(input, this._boxFrom(pts)));
      }
      tracks.push({ pts });
      verts = this._correct(verts, pts);
      result.faceLandmarks.push(verts.map(([x, y, z]) => ({ x: (x + 0.5) / w, y: (y + 0.5) / h, z: z / w })));
      result.facialTransformationMatrixes.push(this._pose(verts, w, h));
      result.apacPoints98.push(pts);
    }
    this.tracks = isVideo ? tracks : [];
    return result;
  }
}

if (typeof window !== "undefined") window.ApacFaceLandmarker = ApacFaceLandmarker;
