import argparse
import http.server
import json
import mimetypes
import socketserver
import urllib.parse
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>VideoArtGS Remote 3D Viewer</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: system-ui, -apple-system, sans-serif; display: flex; height: 100vh; background: #14161a; color: #e6e8eb; overflow: hidden; }
    #sidebar { width: 320px; background: #1d2026; border-right: 1px solid #2e333d; padding: 16px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto; }
    h1 { font-size: 16px; font-weight: 600; color: #fff; }
    label { font-size: 12px; color: #9aa4b2; display: block; margin-bottom: 4px; }
    select, button { width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid #353b47; background: #262a33; color: #fff; font-size: 13px; cursor: pointer; }
    button:hover { background: #313744; }
    .row { display: flex; gap: 8px; }
    .row button { flex: 1; }
    .section { border-top: 1px solid #2e333d; padding-top: 12px; display: flex; flex-direction: column; gap: 8px; }
    .joint-item { background: #252932; padding: 8px 10px; border-radius: 6px; }
    .joint-header { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; }
    input[type="range"] { width: 100%; accent-color: #4f8cff; }
    #status { font-size: 12px; color: #8be9fd; word-break: break-word; line-height: 1.4; }
    #viewport { flex: 1; position: relative; }
    canvas { display: block; width: 100%; height: 100%; }
  </style>
  <script type="importmap">
  {
    "imports": {
      "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
      "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/",
      "three/examples/jsm/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/",
      "urdf-loader": "https://cdn.jsdelivr.net/npm/urdf-loader@0.12.1/src/URDFLoader.js"
    }
  }
  </script>
</head>
<body>
  <div id="sidebar">
    <h1>VideoArtGS 3D Viewer</h1>
    <div>
      <label>Base Directory</label>
      <select id="subsetSelect"></select>
    </div>
    <div>
      <label>Scene</label>
      <select id="sceneSelect"></select>
    </div>
    <div>
      <label>Asset (URDF / PLY / GLB)</label>
      <select id="assetSelect"></select>
    </div>
    <div class="row">
      <button id="fitBtn">Fit View</button>
      <button id="wireBtn">Wireframe</button>
      <button id="retryBtn">Retry Load</button>
    </div>
    <div class="section">
      <label>Joint Controls (URDF)</label>
      <div id="jointsContainer"><span style="font-size:12px;color:#6c7583;">Select a .urdf file to control joints</span></div>
    </div>
    <div class="section">
      <div id="status">Ready</div>
    </div>
  </div>
  <div id="viewport"></div>

  <script type="module">
    const viewport = document.getElementById('viewport');
    const subsetSelect = document.getElementById('subsetSelect');
    const sceneSelect = document.getElementById('sceneSelect');
    const assetSelect = document.getElementById('assetSelect');
    const jointsContainer = document.getElementById('jointsContainer');
    const statusEl = document.getElementById('status');
    function setStatus(msg) { statusEl.textContent = msg; }

    let THREE, OrbitControls, PLYLoader, GLTFLoader, URDFLoader;
    try {
      setStatus('Loading 3D engine...');
      THREE = await import('three');
      ({ OrbitControls } = await import('three/addons/controls/OrbitControls.js'));
      ({ PLYLoader } = await import('three/addons/loaders/PLYLoader.js'));
      ({ GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js'));
      ({ default: URDFLoader } = await import('urdf-loader'));
    } catch (e) {
      setStatus('Failed to load 3D libraries: ' + e.message);
      throw e;
    }

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1a1d24);

    const camera = new THREE.PerspectiveCamera(45, viewport.clientWidth / viewport.clientHeight, 0.01, 100);
    camera.position.set(1.8, 1.4, 1.8);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(viewport.clientWidth, viewport.clientHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    viewport.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    scene.add(new THREE.AmbientLight(0xffffff, 0.9));
    const dir1 = new THREE.DirectionalLight(0xffffff, 1.2);
    dir1.position.set(3, 5, 4);
    scene.add(dir1);
    const dir2 = new THREE.DirectionalLight(0xffffff, 0.6);
    dir2.position.set(-3, -2, -4);
    scene.add(dir2);
    scene.add(new THREE.GridHelper(4, 20, 0x3b4252, 0x2a2f3a));
    scene.add(new THREE.AxesHelper(0.5));

    const rootGroup = new THREE.Group();
    scene.add(rootGroup);

    const plyLoader = new PLYLoader();
    const gltfLoader = new GLTFLoader();
    let wireframe = false;
    let catalog = {};
    let currentAbort = null;

    function clearRoot() {
      while (rootGroup.children.length > 0) rootGroup.remove(rootGroup.children[0]);
      jointsContainer.innerHTML = '<span style="font-size:12px;color:#6c7583;">Select a .urdf file to control joints</span>';
    }

    function fitCamera() {
      const box = new THREE.Box3().setFromObject(rootGroup);
      if (box.isEmpty()) return;
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3()).length();
      controls.target.copy(center);
      const dist = Math.max(size * 1.3, 0.5);
      camera.position.copy(center).add(new THREE.Vector3(dist, dist * 0.7, dist));
      controls.update();
    }

    function makePlyObject(geometry) {
      geometry.computeVertexNormals();
      const hasColors = geometry.hasAttribute('color');
      if (geometry.index !== null || geometry.attributes.normal) {
        const mat = new THREE.MeshStandardMaterial({
          vertexColors: hasColors,
          color: hasColors ? 0xffffff : 0x8ab4f8,
          roughness: 0.6,
          metalness: 0.1,
          side: THREE.DoubleSide,
          wireframe
        });
        return new THREE.Mesh(geometry, mat);
      }
      return new THREE.Points(geometry, new THREE.PointsMaterial({ size: 0.01, vertexColors: hasColors }));
    }

    async function fetchBuffer(url, signal) {
      for (let attempt = 0; ; attempt++) {
        try {
          const res = await fetch(url, { signal, cache: 'no-store' });
          if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
          return await res.arrayBuffer();
        } catch (err) {
          if (signal.aborted || attempt >= 2) throw err;
          await new Promise(resolve => setTimeout(resolve, 700));
        }
      }
    }

    function parseGlbAsync(buf, basePath) {
      return new Promise((resolve, reject) => {
        gltfLoader.parse(buf, basePath, (gltf) => {
          gltf.scene.traverse((c) => { if (c.isMesh && c.material) c.material.wireframe = wireframe; });
          resolve(gltf.scene);
        }, reject);
      });
    }

    async function loadSingleAsset(url) {
      if (currentAbort) currentAbort.abort();
      const abort = new AbortController();
      currentAbort = abort;
      clearRoot();
      setStatus('Downloading ' + url.split('/').pop() + ' ...');

      try {
        if (url.endsWith('.ply')) {
          const buf = await fetchBuffer(url, abort.signal);
          if (abort.signal.aborted) return;
          const geo = plyLoader.parse(buf);
          rootGroup.add(makePlyObject(geo));
          fitCamera();
          setStatus(`Loaded PLY (${(buf.byteLength / 1048576).toFixed(1)} MB, ${geo.attributes.position?.count || 0} vertices)`);
        } else if (url.endsWith('.glb') || url.endsWith('.gltf')) {
          const buf = await fetchBuffer(url, abort.signal);
          if (abort.signal.aborted) return;
          const basePath = url.slice(0, url.lastIndexOf('/') + 1);
          const obj = await parseGlbAsync(buf, basePath);
          if (abort.signal.aborted) return;
          rootGroup.add(obj);
          fitCamera();
          setStatus(`Loaded GLB: ${url.split('/').pop()} (${(buf.byteLength / 1048576).toFixed(1)} MB)`);
        } else if (url.endsWith('.urdf')) {
          const urdfRes = await fetch(url, { signal: abort.signal, cache: 'no-store' });
          if (!urdfRes.ok) throw new Error(`HTTP ${urdfRes.status} for ${url}`);
          const urdfText = await urdfRes.text();
          if (abort.signal.aborted) return;

          const basePath = url.slice(0, url.lastIndexOf('/') + 1);
          const loader = new URDFLoader();
          loader.workingPath = basePath;
          const meshPromises = [];

          loader.loadMeshCb = (path, mgr, onComplete) => {
            const p = (async () => {
              try {
                const buf = await fetchBuffer(path, abort.signal);
                if (abort.signal.aborted) return;
                if (path.endsWith('.ply')) {
                  onComplete(makePlyObject(plyLoader.parse(buf)));
                } else if (path.endsWith('.glb') || path.endsWith('.gltf')) {
                  const obj = await parseGlbAsync(buf, path.slice(0, path.lastIndexOf('/') + 1));
                  if (!abort.signal.aborted) onComplete(obj);
                } else {
                  throw new Error('Unsupported mesh format: ' + path);
                }
              } catch (err) {
                if (err.name !== 'AbortError') console.error('Mesh load error:', path, err);
                onComplete(null, err);
                throw new Error('Mesh load failed: ' + path + ': ' + err.message);
              }
            })();
            meshPromises.push(p);
          };

          const robot = loader.parse(urdfText);
          if (!url.endsWith('_glb.urdf')) robot.rotation.x = -Math.PI / 2;
          rootGroup.add(robot);

          const joints = Object.entries(robot.joints).filter(([, j]) => j.jointType !== 'fixed');
          jointsContainer.innerHTML = '';
          if (joints.length === 0) {
            jointsContainer.innerHTML = '<span style="font-size:12px;color:#6c7583;">No movable joints</span>';
          }
          for (const [name, joint] of joints) {
            const lower = joint.limit?.lower ?? -3.14;
            const upper = joint.limit?.upper ?? 3.14;
            const div = document.createElement('div');
            div.className = 'joint-item';
            div.innerHTML = `
              <div class="joint-header"><span>${name} (${joint.jointType})</span><span class="val">0.00</span></div>
              <input type="range" min="${lower}" max="${upper}" step="0.01" value="0" />
            `;
            const slider = div.querySelector('input');
            const valEl = div.querySelector('.val');
            slider.addEventListener('input', () => {
              const v = parseFloat(slider.value);
              joint.setJointValue(v);
              valEl.textContent = v.toFixed(2);
            });
            jointsContainer.appendChild(div);
          }

          setStatus(`Parsed URDF (${joints.length} movable joints), downloading ${meshPromises.length} meshes...`);
          await Promise.all(meshPromises);
          if (!abort.signal.aborted) {
            fitCamera();
            setStatus(`Loaded URDF: ${joints.length} movable joints, ${meshPromises.length} meshes`);
          }
        }
      } catch (err) {
        if (!abort.signal.aborted) {
          setStatus(`Load failed (${url}): ${err}. Check port forwarding, then click Retry Load.`);
        }
      }
    }

    function populateAssets() {
      const subset = subsetSelect.value;
      const sc = sceneSelect.value;
      const files = (catalog[subset] && catalog[subset][sc]) || [];
      assetSelect.innerHTML = '';
      for (const f of files) {
        const opt = document.createElement('option');
        opt.value = f.url;
        opt.textContent = f.label;
        assetSelect.appendChild(opt);
      }
      if (files.length > 0) loadSingleAsset(assetSelect.value);
    }

    function populateScenes() {
      const subset = subsetSelect.value;
      const scenes = Object.keys(catalog[subset] || {}).sort();
      sceneSelect.innerHTML = '';
      for (const s of scenes) {
        const opt = document.createElement('option');
        opt.value = s;
        opt.textContent = s;
        sceneSelect.appendChild(opt);
      }
      populateAssets();
    }

    async function init() {
      const res = await fetch('/api/scenes', { cache: 'no-store' });
      catalog = await res.json();
      const subsets = Object.keys(catalog).sort();
      for (const sub of subsets) {
        const opt = document.createElement('option');
        opt.value = sub;
        opt.textContent = sub;
        subsetSelect.appendChild(opt);
      }
      populateScenes();
    }

    subsetSelect.addEventListener('change', populateScenes);
    sceneSelect.addEventListener('change', populateAssets);
    assetSelect.addEventListener('change', () => loadSingleAsset(assetSelect.value));
    document.getElementById('retryBtn').addEventListener('click', () => loadSingleAsset(assetSelect.value));
    document.getElementById('fitBtn').addEventListener('click', fitCamera);
    document.getElementById('wireBtn').addEventListener('click', () => {
      wireframe = !wireframe;
      rootGroup.traverse((c) => { if (c.isMesh && c.material) c.material.wireframe = wireframe; });
    });

    window.addEventListener('resize', () => {
      camera.aspect = viewport.clientWidth / viewport.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(viewport.clientWidth, viewport.clientHeight);
    });

    function animate() {
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }
    animate();
    init().catch(err => setStatus('Failed to load scene list: ' + err.message));
  </script>
</body>
</html>
"""


def scan_urdf_outputs(base_dir: Path):
    base_dir = base_dir.resolve()
    catalog = {}
    if not base_dir.exists():
        return catalog
    for subset_dir in sorted(p for p in base_dir.iterdir() if p.is_dir()):
        subset_name = subset_dir.name
        catalog[subset_name] = {}
        for scene_dir in sorted(p for p in subset_dir.iterdir() if p.is_dir()):
            files = []
            # Put *_glb.urdf first so initial load uses lightweight GLB meshes instead of huge PLYs
            urdf_files = sorted(
                scene_dir.glob("*.urdf"),
                key=lambda p: (0 if p.name.endswith("_glb.urdf") else 1, p.name),
            )
            for f in urdf_files:
                rel = "/" + f.resolve().relative_to(ROOT_DIR).as_posix()
                files.append({"label": f.name, "url": rel})
            mesh_dir = scene_dir / "meshes"
            if mesh_dir.is_dir():
                for f in sorted(mesh_dir.iterdir(), key=lambda p: (0 if p.suffix.lower() == ".glb" else 1, p.name)):
                    if f.suffix.lower() in {".ply", ".glb"}:
                        rel = "/" + f.resolve().relative_to(ROOT_DIR).as_posix()
                        files.append({"label": f"meshes/{f.name}", "url": rel})
            if files:
                catalog[subset_name][scene_dir.name] = files
    return catalog


class ViewerHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
        ".ply": "application/octet-stream",
        ".urdf": "application/xml",
    }

    def __init__(self, *args, urdf_root=None, **kwargs):
        self.urdf_root = urdf_root
        super().__init__(*args, directory=str(ROOT_DIR), **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/scenes":
            data = json.dumps(scan_urdf_outputs(self.urdf_root)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            try:
                super().do_GET()
            except (BrokenPipeError, ConnectionResetError):
                pass

    def log_message(self, format, *args):
        pass


class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Remote SSH 3D Viewer for VideoArtGS")
    parser.add_argument("--port", type=int, default=8080, help="HTTP server port")
    parser.add_argument("--urdf_dir", type=str, default="outputs/urdf", help="Base URDF output directory")
    args = parser.parse_args()

    urdf_root = (ROOT_DIR / args.urdf_dir).resolve()
    handler = lambda *a, **kw: ViewerHandler(*a, urdf_root=urdf_root, **kw)
    with ReusableTCPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"VideoArtGS 3D Web Viewer running at http://127.0.0.1:{args.port}")
        print(f"Scanning URDFs from: {urdf_root}")
        print(f"In VSCode Remote SSH, forward this port and open http://localhost:{args.port} in your local browser.")
        httpd.serve_forever()
