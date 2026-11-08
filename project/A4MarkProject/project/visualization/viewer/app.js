(function () {
  "use strict";

  const statusElement = document.getElementById("status");
  const viewport = document.getElementById("viewport");
  const input = document.getElementById("model-input");
  const modeButtons = Array.from(document.querySelectorAll("[data-mode]"));
  const resetButton = document.getElementById("reset-view");
  const landmarkToggle = document.getElementById("toggle-landmarks");
  const measurementToggle = document.getElementById("toggle-measurements");
  const infoElements = {
    fileName: document.getElementById("info-file"),
    format: document.getElementById("info-format"),
    vertices: document.getElementById("info-vertices"),
    faces: document.getElementById("info-faces"),
    x: document.getElementById("info-x"),
    y: document.getElementById("info-y"),
    z: document.getElementById("info-z"),
  };

  function setStatus(message, state) {
    statusElement.textContent = message;
    statusElement.dataset.state = state;
  }

  if (!window.THREE || !THREE.GLTFLoader || !THREE.OrbitControls) {
    setStatus("Viewer 运行时未加载，请确认 vendor 资源完整。", "error");
    return;
  }

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a141c);

  const camera = new THREE.PerspectiveCamera(38, 1, 0.001, 10000);
  camera.up.set(0, 0, 1);

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  } catch (error) {
    setStatus(`WebGL 初始化失败：${error.message}`, "error");
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.shadowMap.enabled = false;
  renderer.domElement.tabIndex = 0;
  viewport.prepend(renderer.domElement);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.screenSpacePanning = true;

  scene.add(new THREE.HemisphereLight(0xe9f8ff, 0x24313a, 1.25));
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.8);
  keyLight.position.set(4, -5, 7);
  scene.add(keyLight);
  const fillLight = new THREE.DirectionalLight(0x87cbd8, 0.65);
  fillLight.position.set(-5, 3, 2);
  scene.add(fillLight);

  const grid = new THREE.GridHelper(2, 20, 0x31505c, 0x1e333d);
  grid.rotation.x = Math.PI / 2;
  grid.material.transparent = true;
  grid.material.opacity = 0.55;
  scene.add(grid);

  const contentRoot = new THREE.Group();
  const modelRoot = new THREE.Group();
  const landmarkLayer = new THREE.Group();
  const measurementLayer = new THREE.Group();
  landmarkLayer.name = "landmarks";
  measurementLayer.name = "measurements";
  contentRoot.add(modelRoot, landmarkLayer, measurementLayer);
  scene.add(contentRoot);

  const loader = new THREE.GLTFLoader();
  let currentModel = null;
  let currentMode = "surface";

  function resizeRenderer() {
    const width = Math.max(viewport.clientWidth, 1);
    const height = Math.max(viewport.clientHeight, 1);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }

  function disposeMaterial(material) {
    for (const value of Object.values(material)) {
      if (value && value.isTexture) {
        value.dispose();
      }
    }
    material.dispose();
  }

  function disposeObject(object) {
    object.traverse((child) => {
      if (child.geometry) {
        child.geometry.dispose();
      }
      if (child.material) {
        const materials = Array.isArray(child.material) ? child.material : [child.material];
        materials.forEach(disposeMaterial);
      }
    });
  }

  function rememberBaseMaterial(material) {
    material.userData.viewerBase = {
      opacity: material.opacity,
      transparent: material.transparent,
      wireframe: Boolean(material.wireframe),
      side: material.side,
      depthWrite: material.depthWrite,
    };
  }

  function prepareMaterials(object) {
    object.traverse((child) => {
      if (!child.isMesh) {
        return;
      }
      if (!child.geometry.getAttribute("normal")) {
        child.geometry.computeVertexNormals();
      }
      if (!child.material) {
        child.material = new THREE.MeshStandardMaterial({ color: 0x5c9ed1, roughness: 0.72 });
      } else if (Array.isArray(child.material)) {
        child.material = child.material.map((material) => material.clone());
      } else {
        child.material = child.material.clone();
      }
      const materials = Array.isArray(child.material) ? child.material : [child.material];
      materials.forEach((material) => {
        if (child.geometry.getAttribute("color")) {
          material.vertexColors = true;
        }
        if ("roughness" in material && material.roughness === 1) {
          material.roughness = 0.72;
        }
        rememberBaseMaterial(material);
      });
    });
  }

  function formatDimension(value) {
    if (!Number.isFinite(value)) {
      return "—";
    }
    return Number(value.toPrecision(7)).toString();
  }

  function collectModelInfo(object, displayName) {
    let vertices = 0;
    let faces = 0;
    object.traverse((child) => {
      if (!child.isMesh || !child.geometry) {
        return;
      }
      const position = child.geometry.getAttribute("position");
      if (!position) {
        return;
      }
      vertices += position.count;
      faces += child.geometry.index
        ? child.geometry.index.count / 3
        : position.count / 3;
    });
    const size = new THREE.Box3().setFromObject(object).getSize(new THREE.Vector3());
    const extension = displayName.includes(".") ? displayName.split(".").pop().toUpperCase() : "GLB";
    return { displayName, format: extension, vertices, faces, size };
  }

  function renderModelInfo(info) {
    infoElements.fileName.textContent = info.displayName;
    infoElements.format.textContent = info.format;
    infoElements.vertices.textContent = Math.round(info.vertices).toLocaleString();
    infoElements.faces.textContent = Math.round(info.faces).toLocaleString();
    infoElements.x.textContent = formatDimension(info.size.x);
    infoElements.y.textContent = formatDimension(info.size.y);
    infoElements.z.textContent = formatDimension(info.size.z);
  }

  function fitCamera(object) {
    const box = new THREE.Box3().setFromObject(object);
    if (box.isEmpty()) {
      return;
    }
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const maximum = Math.max(size.x, size.y, size.z, 0.001);
    const verticalHalfFov = THREE.MathUtils.degToRad(camera.fov * 0.5);
    const horizontalHalfFov = Math.atan(Math.tan(verticalHalfFov) * camera.aspect);
    const limitingHalfFov = Math.min(verticalHalfFov, horizontalHalfFov);
    const radius = Math.max(size.length() * 0.5, 0.001);
    const distance = (radius * 1.25) / Math.tan(limitingHalfFov);
    const direction = new THREE.Vector3(1.25, -1.55, 0.9).normalize();

    camera.position.copy(center).addScaledVector(direction, distance);
    camera.near = Math.max(distance / 1000, 0.0001);
    camera.far = Math.max(distance * 100, 100);
    camera.updateProjectionMatrix();
    controls.target.copy(center);
    controls.minDistance = maximum * 0.05;
    controls.maxDistance = maximum * 40;
    controls.update();

    grid.scale.setScalar(Math.max(maximum, 0.001));
    grid.position.set(center.x, center.y, box.min.z - maximum * 0.01);
  }

  function setDisplayMode(mode) {
    if (!new Set(["surface", "wireframe", "transparent"]).has(mode)) {
      throw new Error(`Unknown display mode: ${mode}`);
    }
    currentMode = mode;
    if (currentModel) {
      currentModel.traverse((child) => {
        if (!child.isMesh || !child.material) {
          return;
        }
        const materials = Array.isArray(child.material) ? child.material : [child.material];
        materials.forEach((material) => {
          const base = material.userData.viewerBase;
          material.wireframe = mode === "wireframe";
          material.transparent = mode === "transparent" ? true : base.transparent;
          material.opacity = mode === "transparent" ? 0.42 : base.opacity;
          material.side = mode === "transparent" ? THREE.DoubleSide : base.side;
          material.depthWrite = mode === "transparent" ? false : base.depthWrite;
          material.needsUpdate = true;
        });
      });
    }
    modeButtons.forEach((button) => {
      const active = button.dataset.mode === mode;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    });
  }

  function replaceModel(loadedScene, displayName) {
    if (currentModel) {
      modelRoot.remove(currentModel);
      disposeObject(currentModel);
    }
    clearLayer(landmarkLayer);
    clearLayer(measurementLayer);
    prepareMaterials(loadedScene);
    const info = collectModelInfo(loadedScene, displayName);
    const box = new THREE.Box3().setFromObject(loadedScene);
    const center = box.getCenter(new THREE.Vector3());
    contentRoot.position.copy(center).multiplyScalar(-1);
    modelRoot.add(loadedScene);
    currentModel = loadedScene;
    renderModelInfo(info);
    setDisplayMode(currentMode);
    fitCamera(currentModel);
    setStatus(`已加载 ${displayName}`, "loaded");
  }

  function parseArrayBuffer(arrayBuffer, displayName) {
    return new Promise((resolve, reject) => {
      loader.parse(arrayBuffer, "", resolve, reject);
    }).then((gltf) => replaceModel(gltf.scene, displayName));
  }

  function loadModel(source, displayName) {
    setStatus(`正在加载 ${displayName}…`, "loading");
    if (source instanceof ArrayBuffer) {
      return parseArrayBuffer(source, displayName).catch((error) => {
        setStatus(`GLB 解析失败：${error.message || error}`, "error");
        throw error;
      });
    }
    return new Promise((resolve, reject) => {
      loader.load(
        source,
        (gltf) => {
          replaceModel(gltf.scene, displayName);
          resolve();
        },
        undefined,
        (error) => {
          setStatus(`GLB 加载失败：${error.message || error}`, "error");
          reject(error);
        }
      );
    });
  }

  function clearLayer(layer) {
    while (layer.children.length) {
      const child = layer.children.pop();
      disposeObject(child);
    }
  }

  function setLandmarks(items) {
    clearLayer(landmarkLayer);
    items.forEach((item) => {
      const radius = Number(item.radius) || 0.003;
      const geometry = new THREE.SphereGeometry(radius, 18, 12);
      const material = new THREE.MeshStandardMaterial({ color: item.color || 0xff765f });
      const marker = new THREE.Mesh(geometry, material);
      marker.position.fromArray(item.position);
      marker.userData = { ...item };
      landmarkLayer.add(marker);
    });
  }

  function setMeasurements(items) {
    clearLayer(measurementLayer);
    items.forEach((item) => {
      const geometry = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3().fromArray(item.start),
        new THREE.Vector3().fromArray(item.end),
      ]);
      const material = new THREE.LineBasicMaterial({ color: item.color || 0xffd76a });
      const line = new THREE.Line(geometry, material);
      line.userData = { ...item };
      measurementLayer.add(line);
    });
  }

  function setLayerVisibility(name, visible) {
    const layers = { landmarks: landmarkLayer, measurements: measurementLayer };
    if (!layers[name]) {
      throw new Error(`Unknown extension layer: ${name}`);
    }
    layers[name].visible = Boolean(visible);
    if (name === "landmarks") {
      landmarkToggle.checked = layers[name].visible;
    } else {
      measurementToggle.checked = layers[name].visible;
    }
  }

  async function loadConfig(token) {
    const defaults = {
      show_landmarks: false,
      show_measurements: false,
      show_wireframe: false,
    };
    if (window.location.protocol === "file:") {
      return defaults;
    }
    try {
      const query = token ? `?token=${encodeURIComponent(token)}` : "";
      const response = await fetch(`/viewer-config.json${query}`, { cache: "no-store" });
      if (!response.ok) {
        return defaults;
      }
      return { ...defaults, ...(await response.json()) };
    } catch (_error) {
      return defaults;
    }
  }

  modeButtons.forEach((button) => {
    button.addEventListener("click", () => setDisplayMode(button.dataset.mode));
  });
  resetButton.addEventListener("click", () => {
    if (currentModel) {
      fitCamera(currentModel);
    }
  });
  landmarkToggle.addEventListener("change", () => {
    setLayerVisibility("landmarks", landmarkToggle.checked);
  });
  measurementToggle.addEventListener("change", () => {
    setLayerVisibility("measurements", measurementToggle.checked);
  });
  input.addEventListener("change", async () => {
    const file = input.files && input.files[0];
    if (!file) {
      return;
    }
    if (!file.name.toLowerCase().endsWith(".glb")) {
      setStatus("请选择 .glb 文件。", "error");
      return;
    }
    try {
      await loadModel(await file.arrayBuffer(), file.name);
    } catch (_error) {
      return;
    }
  });

  new ResizeObserver(resizeRenderer).observe(viewport);
  resizeRenderer();
  (function animate() {
    window.requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  })();

  window.Universal3DViewer = {
    loadModel,
    setDisplayMode,
    setLandmarks,
    setMeasurements,
    setLayerVisibility,
  };

  const params = new URLSearchParams(window.location.search);
  loadConfig(params.get("configToken")).then((config) => {
    setLayerVisibility("landmarks", config.show_landmarks);
    setLayerVisibility("measurements", config.show_measurements);
    if (config.show_wireframe) {
      setDisplayMode("wireframe");
    }
    const modelUrl = params.get("model");
    if (modelUrl) {
      const displayName = params.get("name") || modelUrl.split("/").pop() || "model.glb";
      loadModel(modelUrl, displayName).catch(() => undefined);
    }
  });
})();
