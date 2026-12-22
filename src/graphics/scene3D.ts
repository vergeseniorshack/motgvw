// free signals: https://194-242-56-10.sslip.io/m/gh
// scene3D.ts
// -----------------------------------------------------------------------------
// Escena Three.js: camara orbital, luces, ejes etiquetados y la malla topologica
// del plano de Laplace deformada por los shaders GLSL (laplace.vert/.frag).

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

import vertexShader from "../shaders/laplace.vert?raw";
import fragmentShader from "../shaders/laplace.frag?raw";
import { QuaternionCloud, type CloudSource } from "./quaternionCloud.ts";

export interface SceneUniformState {
  alpha: number;       // orden FrFT a
  sigma: number;       // atenuacion
  f0Norm: number;      // fundamental normalizada [0,1]
  numHarmonics: number;
  colorMode: number;   // 0 fase, 1 amplitud
  amp: number;
}

export class Scene3D {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;

  private mesh: THREE.Mesh;
  private material: THREE.ShaderMaterial;
  private clock = new THREE.Clock();
  private container: HTMLElement;

  private cloud: QuaternionCloud;
  private cloudAutoRotate = false;
  private cloudTheta = 0;
  private frameCallback: ((dt: number) => void) | null = null;

  constructor(container: HTMLElement) {
    this.container = container;

    // --- Renderer ---------------------------------------------------------
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.setClearColor(0x05060a, 1);
    container.appendChild(this.renderer.domElement);

    // --- Escena y camara --------------------------------------------------
    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0x05060a, 0.06);

    this.camera = new THREE.PerspectiveCamera(
      55,
      container.clientWidth / container.clientHeight,
      0.1,
      100
    );
    this.camera.position.set(2.6, 2.4, 3.4);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0.3, 0);

    // --- Luces ------------------------------------------------------------
    this.scene.add(new THREE.AmbientLight(0x404060, 1.2));
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(4, 6, 3);
    this.scene.add(key);
    const rim = new THREE.PointLight(0x3366ff, 0.8, 20);
    rim.position.set(-3, 2, -3);
    this.scene.add(rim);

    // --- Malla topologica (superficie de Laplace) -------------------------
    const geometry = new THREE.PlaneGeometry(4, 4, 220, 220);
    geometry.rotateX(-Math.PI / 2); // plano horizontal, altura en Y

    this.material = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      wireframe: false,
      side: THREE.DoubleSide,
      uniforms: {
        uAlpha: { value: 0.0 },
        uSigma: { value: 0.4 },
        uF0Norm: { value: 0.09 },
        uNumHarmonics: { value: 6 },
        uAmp: { value: 1.0 },
        uTime: { value: 0.0 },
        uColorMode: { value: 0 },
      },
    });

    this.mesh = new THREE.Mesh(geometry, this.material);
    this.scene.add(this.mesh);

    // --- Nube 4D de cuaterniones (oculta por defecto) ---------------------
    this.cloud = new QuaternionCloud();
    this.scene.add(this.cloud.object);

    // --- Ejes etiquetados -------------------------------------------------
    this.addAxes();

    // --- Resize -----------------------------------------------------------
    window.addEventListener("resize", this.onResize);
  }

  /** Ejes X: sigma, Y: |X(s)|, Z: frecuencia (con marcadores de color). */
  private addAxes(): void {
    const axes = new THREE.AxesHelper(2.4);
    // AxesHelper: X rojo, Y verde, Z azul.
    this.scene.add(axes);

    const grid = new THREE.GridHelper(4, 16, 0x223355, 0x11203a);
    (grid.material as THREE.Material).opacity = 0.35;
    (grid.material as THREE.Material).transparent = true;
    grid.position.y = -0.01;
    this.scene.add(grid);
  }

  update(u: SceneUniformState): void {
    const un = this.material.uniforms;
    un.uAlpha.value = u.alpha;
    un.uSigma.value = u.sigma;
    un.uF0Norm.value = u.f0Norm;
    un.uNumHarmonics.value = u.numHarmonics;
    un.uColorMode.value = u.colorMode;
    un.uAmp.value = u.amp;
  }

  setWireframe(on: boolean): void {
    this.material.wireframe = on;
  }

  setAlpha(a: number): void {
    this.material.uniforms.uAlpha.value = a;
  }
  setSigma(s: number): void {
    this.material.uniforms.uSigma.value = s;
  }
  setF0Norm(f: number): void {
    this.material.uniforms.uF0Norm.value = f;
  }
  setHarmonics(n: number): void {
    this.material.uniforms.uNumHarmonics.value = Math.round(n);
  }
  setColorMode(m: number): void {
    this.material.uniforms.uColorMode.value = m;
  }

  // --- Nube 4D ------------------------------------------------------------
  setCloudVisible(on: boolean): void {
    this.cloud.setVisible(on);
  }
  setCloudSources(sources: CloudSource[], sigma: number, alpha: number): void {
    this.cloud.setSources(sources, sigma, alpha);
  }
  getCloudWeights(): Float64Array {
    return this.cloud.getWeights();
  }
  triggerCloudNote(s: number): void {
    this.cloud.trigger(s);
  }
  setCloudGlow(on: boolean): void {
    this.cloud.setGlowEnabled(on);
  }
  setCloudPresence(p: Float64Array): void {
    this.cloud.setPresenceTarget(p);
  }
  resetCloudPresence(): void {
    this.cloud.resetPresence();
  }
  setFrameCallback(cb: ((dt: number) => void) | null): void {
    this.frameCallback = cb;
  }
  setCloudTheta(theta: number): void {
    this.cloudTheta = theta;
    this.cloud.setTheta(theta);
  }
  setCloudAutoRotate(on: boolean): void {
    this.cloudAutoRotate = on;
  }
  setSurfaceVisible(on: boolean): void {
    this.mesh.visible = on;
  }

  private onResize = (): void => {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  };

  start(): void {
    let last = this.clock.getElapsedTime();
    const loop = () => {
      requestAnimationFrame(loop);
      const t = this.clock.getElapsedTime();
      const dt = t - last;
      last = t;
      this.material.uniforms.uTime.value = t;
      if (this.cloudAutoRotate && this.cloud.isVisible()) {
        this.cloudTheta += 0.01;
        this.cloud.setTheta(this.cloudTheta);
      }
      if (this.frameCallback) this.frameCallback(dt);
      this.cloud.updateFrame(dt);
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    };
    loop();
  }
}
