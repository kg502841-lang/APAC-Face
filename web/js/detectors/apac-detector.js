/**
 * Faceify AI Facial Landmark Analysis - APAC-Face Detector (the full-swap model)
 * ==============================================================================
 * The web app runs the same model and code as the MediaPipe drop-in (js/apac-face-landmarker.js,
 * models/apac_face_mesh.onnx, experiment fullmesh_fast): one network that outputs
 *   - 98 landmarks trained on human labels (WFLW layout), shown as points and scored against ground truth;
 *   - a 478-point 3D face mesh in MediaPipe's layout (+ head pose), drawn with "Show Mesh Connections".
 * APAC-Face finds the face itself (BlazeFace face detector, then frame-to-frame tracking on video), so it no
 * longer needs MediaPipe's landmarks. It runs on the GPU through WebGPU when available, otherwise on the CPU.
 * Nothing leaves the device.
 */

const WFLW_REGIONS = [
  ["Jawline", 0, 33], ["Right Eyebrow", 33, 42], ["Left Eyebrow", 42, 51], ["Nose", 51, 60],
  ["Right Eye", 60, 68], ["Left Eye", 68, 76], ["Mouth", 76, 96], ["Pupils", 96, 98]
];

/**
 * One Euro filter (Casiez et al., CHI 2012), identical to OneEuroFilter in src/live.py: the cutoff
 * rises with speed, so still faces are smoothed strongly (no jitter) and moving faces lightly (little
 * lag). Speed is measured in face sizes per second, so settings do not depend on face size.
 */
class OneEuroFilter {
  constructor({ min_cutoff = 0.3, beta = 20.0, d_cutoff = 1.0, filter = "one_euro" } = {}) {
    this.minCutoff = min_cutoff;
    this.beta = beta;
    this.dCutoff = d_cutoff;
    this.enabled = filter === "one_euro";
    this.reset();
  }

  reset() {
    this.x = null;
    this.dx = null;
    this.t = null;
  }

  static alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  apply(pts, t, scale) {
    if (!this.enabled) return pts;
    if (!this.x || this.t === null || t <= this.t) {
      this.x = pts.map(p => ({ x: p.x, y: p.y }));
      this.dx = pts.map(() => ({ x: 0, y: 0 }));
      this.t = t;
      return pts;
    }
    const dt = t - this.t;
    const aD = OneEuroFilter.alpha(this.dCutoff, dt);
    this.x = pts.map((p, i) => {
      const prev = this.x[i];
      const d = this.dx[i];
      d.x = aD * (p.x - prev.x) / dt + (1 - aD) * d.x;
      d.y = aD * (p.y - prev.y) / dt + (1 - aD) * d.y;
      const speed = Math.hypot(d.x, d.y) / Math.max(scale, 1e-6);
      const a = OneEuroFilter.alpha(this.minCutoff + this.beta * speed, dt);
      return { x: a * p.x + (1 - a) * prev.x, y: a * p.y + (1 - a) * prev.y };
    });
    this.t = t;
    return this.x;
  }
}

class APACDetector extends LandmarkDetector {
  constructor(options = {}) {
    super("APAC-Face (full-swap model)", options);
    this.pointCount = 98;
    this.meshPointCount = 478;
    this.isConnected = false;
    this.isSimulation = false;
    this.landmarker = null;
    this.backend = null;
    this.connections = [];        // 98-point contours (WFLW layout)
    this.meshConnections = [];    // 478-point mesh triangles (MediaPipe's topology)
    this.lastFrameLandmarks = null;
    this.loadError = null;
    this.filter = new OneEuroFilter();
    this.meshFilter = new OneEuroFilter();
  }

  async initialize() {
    try {
      if (typeof ort === "undefined") throw new Error("ONNX Runtime Web failed to load from the CDN");
      const { ApacFaceLandmarker } = await import(new URL("./js/apac-face-landmarker.js", document.baseURI).href);
      const { vision, fileset } = await loadMediaPipeVision();
      this.landmarker = await ApacFaceLandmarker.createFromOptions(vision, fileset, {
        modelMetaPath: "./models/apac_face_mesh.json", runningMode: "IMAGE", numFaces: 1
      });
      this.backend = this.landmarker.backend;
      this.meshConnections = vision.FaceLandmarker.FACE_LANDMARKS_TESSELATION.map(c => [c.start, c.end]);
      try {   // contour lines of the 98-point layout (layout only, not a model)
        const layout = await (await fetch("./models/model_meta.json")).json();
        this.connections = APACDetector.contours(layout.topology || {});
      } catch (e) { this.connections = []; }
      this.isReady = this.isConnected = true;
      console.log(`[APACDetector] Full-swap model loaded (${this.landmarker.meta.model_file}, ${this.backend}).`);
    } catch (err) {
      this.loadError = `APAC-Face model failed to load: ${err.message || err}`;
      console.error("[APACDetector]", err);
    }
    return this.isReady;
  }

  static contours(topology) {
    const conns = [];
    for (const { points, closed } of Object.values(topology)) {
      for (let i = 0; i < points.length - 1; i++) conns.push([points[i], points[i + 1]]);
      if (closed) conns.push([points[points.length - 1], points[0]]);
    }
    return conns;
  }

  /** APAC-Face locates faces itself now: it never needs MediaPipe's landmarks. */
  needsSeed() {
    return false;
  }

  resetTracking() {
    if (this.landmarker) this.landmarker.tracks = [];
    this.lastFrameLandmarks = null;
    this.filter.reset();
    this.meshFilter.reset();
  }

  /**
   * @param {HTMLImageElement|HTMLVideoElement|HTMLCanvasElement} inputElement
   * Returns the 98 points as `landmarks` and the 478-point mesh as `mesh` (pixel-centre coordinates).
   */
  async detect(inputElement) {
    const startTime = performance.now();
    const base = { modelName: this.name, connections: this.connections, isSimulation: false };
    if (!this.landmarker) {
      return { ...base, success: false, faceDetected: false, landmarks: [], mesh: [], pointCount: 0,
               executionTimeMs: 0, stability: "Unavailable", error: this.loadError || "Model not loaded" };
    }
    const w = inputElement.videoWidth || inputElement.naturalWidth || inputElement.width;
    const h = inputElement.videoHeight || inputElement.naturalHeight || inputElement.height;
    const isVideo = inputElement instanceof HTMLVideoElement;
    const wasTracking = isVideo && this.landmarker.tracks.length > 0;
    if (!isVideo) this.resetTracking();

    const r = isVideo ? await this.landmarker.detectForVideo(inputElement, performance.now())
                      : await this.landmarker.detect(inputElement);
    if (!r.apacPoints98.length) {
      this.resetTracking();
      return { ...base, success: true, faceDetected: false, landmarks: [], mesh: [], pointCount: 0,
               executionTimeMs: Math.round(performance.now() - startTime), stability: "No Face", trackState: "searching" };
    }

    let pts = r.apacPoints98[0].map(([x, y]) => ({ x, y }));
    // MediaPipe-style normalised mesh -> pixel-centre convention (same as the MediaPipe detector)
    const m3 = r.faceLandmarks[0];
    let mesh = m3.map(p => ({ x: p.x * w - 0.5, y: p.y * h - 0.5 }));
    if (isVideo) {   // display smoothing only; the tracker follows the raw prediction
      if (!wasTracking) { this.filter.reset(); this.meshFilter.reset(); }
      const box = this.landmarker._boxFrom(r.apacPoints98[0]);
      const t = performance.now() / 1000;
      pts = this.filter.apply(pts, t, box.side);
      mesh = this.meshFilter.apply(mesh, t, box.side);
    }

    const landmarks = pts.map((p, i) => ({
      id: i, x: +p.x.toFixed(2), y: +p.y.toFixed(2),
      normalized_x: +(p.x / w).toFixed(4), normalized_y: +(p.y / h).toFixed(4),
      region: APACDetector.regionName(i)
    }));
    const meshPts = mesh.map((p, i) => ({ id: i, x: +p.x.toFixed(2), y: +p.y.toFixed(2), z: +(m3[i].z || 0).toFixed(4) }));
    return {
      ...base, success: true, faceDetected: true, landmarks, mesh: meshPts, pointCount: landmarks.length,
      meshPointCount: meshPts.length, pose: r.facialTransformationMatrixes[0], backend: this.backend,
      executionTimeMs: Math.round(performance.now() - startTime),
      stability: isVideo ? this._calculateStability(landmarks) : "Single frame",
      trackState: wasTracking ? "tracking" : "detected",
      statusNotice: `APAC-Face full-swap model active (98 points + 478-point 3D mesh, ${this.backend})`
    };
  }

  /** Frame-to-frame displacement on stable points (eye corners, nose tip, mouth corners). Not accuracy. */
  _calculateStability(current) {
    if (!this.lastFrameLandmarks) {
      this.lastFrameLandmarks = current;
      return "Acquiring Face";
    }
    const idx = [16, 54, 60, 72, 76, 82, 96, 97];
    let total = 0;
    for (const i of idx) {
      total += Math.hypot(current[i].normalized_x - this.lastFrameLandmarks[i].normalized_x,
                          current[i].normalized_y - this.lastFrameLandmarks[i].normalized_y);
    }
    this.lastFrameLandmarks = current;
    const avg = total / idx.length;
    if (avg < 0.003) return "Optimal (Stable)";
    if (avg < 0.008) return "Good";
    if (avg < 0.02) return "Tracking Motion";
    return "High Motion";
  }

  static regionName(i) {
    for (const [name, a, b] of WFLW_REGIONS) if (i >= a && i < b) return name;
    return "Face";
  }

  getConnections() {
    return this.connections;
  }

  getMeshConnections() {
    return this.meshConnections;
  }

  getModelInfo() {
    const where = this.backend === "webgpu" ? "WebGPU" : "CPU";
    return {
      name: this.name,
      isReady: this.isReady,
      isConnected: this.isConnected,
      isSimulation: false,
      pointCount: 98,
      meshPointCount: 478,
      statusMessage: this.isReady
        ? `Operational (trained APAC-Face full-swap model: 98 points + 478-point 3D mesh, ${where})`
        : (this.loadError || "Loading"),
      architecture: "MobileNetV2 heatmap head (98 human-labelled points) + 478-point 3D mesh head, fullmesh_fast"
    };
  }
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { APACDetector };
} else {
  window.APACDetector = APACDetector;
}
