// Motion · 11 · Управление фильмом.
//
// Файл работает двумя способами: как обычный <script> (index.html открывается прямо с диска,
// file://, без сервера) и как ES-модуль (node --test, сборщик). Поэтому в нём нет export:
// API публикуется как globalThis.MotionPlayer. Внешних зависимостей нет. GSAP, ScrollTrigger
// и Three.js приходят только аргументами mount(root, { gsap, ScrollTrigger, THREE }).
(() => {
  "use strict";

  const deepFreeze = (value) => {
    if (value && typeof value === "object") {
      Object.values(value).forEach(deepFreeze);
      Object.freeze(value);
    }
    return value;
  };

  // Копия spec/shot.json: со страницы, открытой как file://, JSON прочитать нельзя.
  // test.mjs сверяет эти числа со spec/shot.json, а формулы — с core/contract.py.
  const SHOT = deepFreeze({
    version: 1,
    fps: 60,
    frames: 288,
    previewStep: 2,
    seed: 1729,
    edges: [-4.8, -2.4, 0, 2.4, 4.8],
    states: ["shell", "drawing", "finish", "home"],
    postWidth: 0.085,
    camera: { sensor: 36, lens: 32, y: -1.86, z: 1.43 },
  });

  const STATE_LABELS = deepFreeze({ shell: "бетон", drawing: "чертёж", finish: "отделка", home: "обжитой" });
  const DEFAULT_SRC = "../../build/preview.mp4";
  const SMOOTH_TAU = 0.15;     // с: постоянная следящего фильтра, плавная остановка прокрутки
  const SCRUB_SECONDS = 0.5;   // с: числовой scrub ScrollTrigger, сопоставим с SMOOTH_TAU
  const IDLE_BEFORE_SNOW = 0.6; // с без ввода до появления снега на паузе
  const EPS = 1e-6;

  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const finite = (v, fallback = 0) => (Number.isFinite(v) ? v : fallback);
  const pad2 = (n) => String(n).padStart(2, "0");

  // ---------------------------------------------------------------- шкала времени
  // Кадры 1…frames, t = (frame − 1) / fps. Привязка всегда в исходных 60 fps.

  const durationOf = (shot = SHOT) => shot.frames / shot.fps;

  /** Исходный кадр, видимый в момент t: обратное к контракту t = (frame − 1) / fps. */
  function frameAt(t, shot = SHOT) {
    if (!Number.isFinite(t)) return 1;
    return clamp(Math.floor(t * shot.fps + EPS) + 1, 1, shot.frames);
  }

  /** Время кадра по контракту. */
  function timeOf(frame, shot = SHOT) {
    return (clamp(Math.round(finite(frame, 1)), 1, shot.frames) - 1) / shot.fps;
  }

  /** Середина интервала кадра: это время держим, когда пользователь выбирает кадр. */
  const frameMid = (frame, shot = SHOT) => timeOf(frame, shot) + 0.5 / shot.fps;
  const clampTime = (t, shot = SHOT) => clamp(finite(t), 0, durationOf(shot));
  const progressOf = (t, shot = SHOT) => clampTime(t, shot) / durationOf(shot);
  const timeAtProgress = (p, shot = SHOT) => clamp(finite(p), 0, 1) * durationOf(shot);

  /** Сетка видео: шаг 2 оставляет нечётные кадры 1, 3, … 287 (превью 30 fps). */
  function gridIndex(frame, step = SHOT.previewStep, shot = SHOT) {
    return Math.floor((clamp(Math.round(finite(frame, 1)), 1, shot.frames) - 1) / step);
  }
  const gridFrame = (frame, step = SHOT.previewStep, shot = SHOT) => 1 + step * gridIndex(frame, step, shot);
  const gridCount = (step = SHOT.previewStep, shot = SHOT) => Math.ceil(shot.frames / step);

  /** Время носителя для позиции k сетки — середина её интервала [k, k + 1) · step / fps.
   *  Середина не зависит от округления меток времени в контейнере. */
  const seekTime = (k, step = SHOT.previewStep, shot = SHOT) => ((k + 0.5) * step) / shot.fps;

  /** Таймкод SS:FF в исходных кадрах. */
  function timecode(t, shot = SHOT) {
    const n = frameAt(t, shot) - 1;
    return `${pad2(Math.floor(n / shot.fps))}:${pad2(n % shot.fps)}`;
  }

  /** Деления шкалы ползунка (min 1, max frames): at — доля хода бегунка 0…1. */
  function scaleTicks(shot = SHOT) {
    const span = shot.frames - 1;
    const ticks = [];
    for (let s = 0; s * shot.fps < shot.frames; s += 1) {
      const frame = 1 + s * shot.fps;
      ticks.push({ frame, time: s, at: (frame - 1) / span, label: `${s} с`, major: true });
    }
    ticks.push({ frame: shot.frames, time: timeOf(shot.frames, shot), at: 1, label: `${shot.frames}`, major: false });
    return ticks;
  }

  // ---------------------------------------------------------------- зеркало core/contract.py

  /** x, y, z и горизонтальный сдвиг объектива, как contract.pose(frame). */
  function pose(frame, shot = SHOT) {
    const c = shot.camera;
    const t = clamp((frame - 1) / (shot.frames - 1), 0, 1);
    const u = t - (0.72 * Math.sin(2 * Math.PI * t)) / (2 * Math.PI);
    const x = 7.96 * (u - 0.5);
    return [x, c.y + 0.12 * Math.sin(Math.PI * t) ** 2, c.z + 0.042 * Math.sin(Math.PI * t), -0.047 * x];
  }

  /** Нормированная позиция оси стойки на сенсоре, как contract.screen_x(frame, edge). */
  function screenX(frame, edge, shot = SHOT) {
    const [x, y, , shift] = pose(frame, shot);
    const c = shot.camera;
    return 0.5 - shift + ((edge - x) * c.lens) / (-y * c.sensor);
  }

  /** Видимые состояния и их доли кадра, как contract.spans(frame). */
  function spans(frame, shot = SHOT) {
    const inner = shot.edges.slice(1, -1).map((e) => clamp(screenX(frame, e, shot), 0, 1));
    const cuts = [0, ...inner, 1];
    const out = [];
    shot.states.forEach((state, i) => {
      if (cuts[i + 1] > cuts[i]) out.push({ state, from: cuts[i], to: cuts[i + 1] });
    });
    return out;
  }

  /** Видимая ширина стойки как доля ширины кадра. */
  function postWidthAt(frame, shot = SHOT) {
    const c = shot.camera;
    return (shot.postWidth * c.lens) / (-pose(frame, shot)[1] * c.sensor);
  }

  /** Полосы шкалы: первый и последний кадр, где состояние видно, и его одиночный отрезок. */
  function stageBands(shot = SHOT) {
    const bands = new Map(shot.states.map((s) => [s, { state: s, first: 0, last: 0, soloFirst: 0, soloLast: 0 }]));
    for (let f = 1; f <= shot.frames; f += 1) {
      const visible = spans(f, shot);
      for (const { state } of visible) {
        const b = bands.get(state);
        if (!b.first) b.first = f;
        b.last = f;
        if (visible.length === 1) {
          if (!b.soloFirst) b.soloFirst = f;
          b.soloLast = f;
        }
      }
    }
    return [...bands.values()];
  }

  // ---------------------------------------------------------------- прокрутка

  /** Доля пройденного трека; перепрокрутка за краями зажимается. */
  function scrollProgress(scrollY, trackTop, trackHeight, viewport) {
    const range = trackHeight - viewport;
    if (!(range > 0)) return 0;
    return clamp((finite(scrollY) - trackTop) / range, 0, 1);
  }

  const scrollYFor = (progress, trackTop, trackHeight, viewport) =>
    trackTop + clamp(finite(progress), 0, 1) * Math.max(0, trackHeight - viewport);

  // ---------------------------------------------------------------- плавная остановка

  /** Следящий фильтр первого порядка. Не зависит от частоты кадров и никогда не проскакивает
   *  цель, поэтому прокрутка мягко останавливается и разворачивается без отскока за край. */
  function createFollower({ tau = SMOOTH_TAU, epsilon = 0.25 / SHOT.fps, min = 0, max = durationOf() } = {}) {
    let value = min;
    let target = min;
    let direction = 0;
    return {
      get value() { return value; },
      get target() { return target; },
      get direction() { return direction; },
      get settled() { return value === target; },
      get tau() { return tau; },
      setTau(next) { tau = Math.max(0, finite(next)); },
      /** Мгновенно переставить и значение, и цель. */
      jump(v) { value = target = clamp(finite(v), min, max); },
      /** Переставить значение, сохранив цель (после остановки воспроизведения). */
      place(v) { value = clamp(finite(v), min, max); },
      setTarget(v) {
        target = clamp(finite(v), min, max);
        const sign = Math.sign(target - value);
        if (sign) direction = sign;
      },
      /** Шаг на dt секунд. Возвращает true, если значение изменилось. */
      step(dt) {
        if (value === target) return false;
        const k = tau > 0 ? 1 - Math.exp(-Math.max(0, finite(dt)) / tau) : 1;
        let next = value + (target - value) * k;
        if (Math.abs(target - next) < epsilon) next = target;
        const moved = next !== value;
        value = next;
        return moved;
      },
    };
  }

  // ---------------------------------------------------------------- seek без дублей

  /** Не больше одного seek в работе и одного ожидающего (побеждает последний).
   *  Запрос позиции сетки, которая уже показана, ищется или ждёт, ничего не отправляет. */
  function createSeekScheduler(media, { step = SHOT.previewStep, shot = SHOT } = {}) {
    let shown = -1;
    let inFlight = -1;
    let pending = -1;
    let last = gridCount(step, shot) - 1;
    let issued = 0;
    let skipped = 0;
    const history = [];

    const issue = (k) => {
      inFlight = k;
      issued += 1;
      history.push(k);
      if (history.length > 64) history.shift();
      media.currentTime = seekTime(k, step, shot);
    };
    const onSeeked = () => {
      if (inFlight < 0) return; // seek не от планировщика, например после воспроизведения
      shown = inFlight;
      inFlight = -1;
      const next = pending;
      pending = -1;
      if (next >= 0 && next !== shown) issue(next);
    };
    media.addEventListener("seeked", onSeeked);

    return {
      /** "issued" | "queued" | "skipped" */
      request(time) {
        const k = Math.min(gridIndex(frameAt(time, shot), step, shot), last);
        if (inFlight >= 0) {
          if (k === inFlight) {
            if (pending >= 0) pending = -1; // вернулись к искомому кадру: ожидающий больше не нужен
            skipped += 1;
            return "skipped";
          }
          if (k === pending) { skipped += 1; return "skipped"; }
          pending = k;
          return "queued";
        }
        if (k === shown) { skipped += 1; return "skipped"; }
        issue(k);
        return "issued";
      },
      /** Ограничить сетку длительностью носителя: за концом короткого видео одна позиция. */
      setDuration(seconds) {
        const count = Math.ceil(finite(seconds, durationOf(shot)) * (shot.fps / step) - EPS);
        last = clamp(count, 1, gridCount(step, shot)) - 1;
      },
      /** Сбросить состояние, например после воспроизведения; known — показанная позиция. */
      reset(known = -1) { shown = known; inFlight = -1; pending = -1; },
      get busy() { return inFlight >= 0; },
      get stats() { return { issued, skipped, shown, inFlight, pending, last, history: history.slice() }; },
      destroy() { media.removeEventListener("seeked", onSeeked); },
    };
  }

  // ---------------------------------------------------------------- тест времени

  /** Часы режима теста: идут от performance.now() только между start и stop. */
  function createTestClock(now = () => globalThis.performance.now()) {
    let origin = 0;
    let from = 0;
    let running = false;
    return {
      get running() { return running; },
      time() { return running ? from + (now() - origin) / 1000 : from; },
      start(t) { from = finite(t); origin = now(); running = true; },
      stop() { from = this.time(); running = false; return from; },
      set(t) { from = finite(t); origin = now(); },
    };
  }

  /** Синхросигнал теста: 1 кГц на каждой целой секунде (кадры 1, 61, 121, 181, 241).
   *  AudioContext создаётся только по нажатию, огибающая без щелчков, уровень около −18 dBFS. */
  function createBeeper(win) {
    let ctx = null;
    let voices = [];
    const AudioCtx = win && (win.AudioContext || win.webkitAudioContext);
    return {
      get available() { return Boolean(AudioCtx); },
      async unlock() {
        if (!AudioCtx) return false;
        if (!ctx) ctx = new AudioCtx({ latencyHint: "interactive" });
        if (ctx.state === "suspended") await ctx.resume();
        return ctx.state === "running";
      },
      /** Запланировать сигналы с текущего времени фильма from до конца. */
      schedule(from, shot = SHOT) {
        this.cancel();
        if (!ctx || ctx.state !== "running") return 0;
        const base = ctx.currentTime + 0.01;
        const end = durationOf(shot);
        for (let s = Math.ceil(from - EPS); s < end; s += 1) {
          const at = base + (s - from);
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.frequency.value = 1000;
          gain.gain.setValueAtTime(0, at);
          gain.gain.linearRampToValueAtTime(0.125, at + 0.003);
          gain.gain.setValueAtTime(0.125, at + 1 / shot.fps);
          gain.gain.exponentialRampToValueAtTime(0.0001, at + 0.06);
          osc.connect(gain).connect(ctx.destination);
          osc.start(at);
          osc.stop(at + 0.07);
          voices.push({ osc, gain });
        }
        return voices.length;
      },
      cancel() {
        if (!ctx) return;
        const now = ctx.currentTime;
        for (const { osc, gain } of voices) {
          gain.gain.cancelScheduledValues(now);
          gain.gain.setTargetAtTime(0, now, 0.004);
          try { osc.stop(now + 0.03); } catch { /* уже остановлен */ }
        }
        voices = [];
      },
      async close() { this.cancel(); if (ctx) await ctx.close(); ctx = null; },
    };
  }

  // ---------------------------------------------------------------- GSAP ScrollTrigger

  /** Подключаемый режим: прогресс фильма ведёт ScrollTrigger со scrub.
   *  Одна прокси-анимация на весь трек, без pin (кадр держит CSS sticky).
   *  Возвращает null без gsap или ScrollTrigger — тогда остаётся обычная прокрутка. */
  function attachScrollTrigger({ gsap, ScrollTrigger, trigger, duration = durationOf(), reducedMotion = false,
    onTime = () => {}, id = "motion-11-player" } = {}) {
    if (!gsap || !ScrollTrigger || typeof gsap.to !== "function" || !trigger) return null;
    gsap.registerPlugin(ScrollTrigger);
    const proxy = { time: 0 };
    let held = false;
    let direction = 1;
    const tween = gsap.to(proxy, {
      time: duration,
      ease: "none",
      scrollTrigger: {
        id,
        trigger,
        start: "top top",
        end: "bottom bottom",
        scrub: reducedMotion ? true : SCRUB_SECONDS,
        onUpdate: (self) => { if (self && self.direction) direction = self.direction; },
      },
      onUpdate: () => { if (!held) onTime(proxy.time, direction); },
    });
    const st = tween.scrollTrigger || (ScrollTrigger.getById && ScrollTrigger.getById(id)) || null;
    return {
      get scrollTrigger() { return st; },
      get time() { return proxy.time; },
      get direction() { return direction; },
      get held() { return held; },
      /** Пока фильм воспроизводится, scrub не управляет временем. */
      hold(on) { held = Boolean(on); },
      /** После программной прокрутки довести scrub до новой позиции без догоняющего хода. */
      settle() {
        if (typeof ScrollTrigger.update === "function") ScrollTrigger.update();
        const catchUp = st && typeof st.getTween === "function" ? st.getTween() : null;
        if (catchUp) catchUp.progress(1);
        if (st && Number.isFinite(st.progress)) tween.progress(st.progress);
        held = false;
        return proxy.time;
      },
      destroy() {
        if (st) st.kill();
        tween.kill();
      },
    };
  }

  // ---------------------------------------------------------------- снег на паузе (Three.js)

  // ShaderMaterial: three.js сам объявляет position и uv и добавляет версию GLSL.
  // Координаты по shader-art-coding: p = (2·fragCoord − res) / res.y, пиксель = 2 / res.y.
  // Хеш на целых id ячеек без синуса; края smoothstep растут; без dFdx/fwidth.
  const SNOW_SHADER = deepFreeze({
    vertex: /* glsl */ `
void main() {
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`,
    fragment: /* glsl */ `
uniform float uTime;
uniform float uDrift;
uniform float uOpacity;
uniform float uSeed;
uniform vec2 uResolution;
uniform vec3 uColor;

// Hash without Sine, Dave Hoskins (MIT): целые id ячеек на входе, [0, 1) на выходе.
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

// Один слой параллакса: не больше одной снежинки на ячейку, и вместе с покачиванием
// она остаётся внутри ячейки, поэтому хватает одного обращения на слой.
float snowLayer(vec2 p, float cells, float fall, float radius, float density, float layer) {
  vec2 q = p * cells;
  q.y += uTime * fall;
  q.x += uDrift * fall * 0.6;
  vec2 cell = floor(q);
  vec2 local = q - cell;
  vec2 id = mod(cell, 4096.0) + vec2(layer * 157.0, uSeed);
  float present = step(hash12(id), density);
  vec2 place = hash22(id + 11.0);
  vec2 look = hash22(id + 23.0);
  float sway = 0.12;
  float swing = sway * sin(uTime * (0.6 + 0.5 * look.x) + 6.2831853 * look.y);
  vec2 centre = vec2(
    0.5 + (place.x - 0.5) * (1.0 - 2.0 * (radius + sway)) + swing,
    0.5 + (place.y - 0.5) * (1.0 - 2.0 * radius)
  );
  float pixel = 2.0 * cells / max(uResolution.y, 1.0);
  float r = radius * (0.6 + 0.4 * look.x);
  float soft = max(pixel, r * 0.35);
  float disc = 1.0 - smoothstep(r - soft, r + soft, length(local - centre));
  return present * disc * (0.55 + 0.45 * look.y);
}

void main() {
  vec2 p = (2.0 * gl_FragCoord.xy - uResolution) / max(uResolution.y, 1.0);
  float a = 0.40 * snowLayer(p, 22.0, 3.6, 0.10, 0.38, 1.0);
  a += 0.62 * snowLayer(p, 12.0, 2.6, 0.11, 0.30, 2.0);
  a += 0.80 * snowLayer(p, 7.0, 1.9, 0.12, 0.22, 3.0);
  gl_FragColor = vec4(uColor, clamp(a, 0.0, 1.0) * uOpacity);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`,
  });

  const SNOW = deepFreeze({
    color: 0xf2f6ff,
    maxPixelRatio: 1.5, // threejs-performance: прозрачный слой во весь кадр, ограничиваем заливку
    fadeIn: 0.8,
    fadeOut: 0.25,
    timeWrap: 1800,
    uniforms: ["uTime", "uDrift", "uOpacity", "uSeed", "uResolution", "uColor"],
  });

  /** Лёгкий слой снегопада: один прозрачный квад, один вызов отрисовки, без теней и света.
   *  Цикл анимации работает только на паузе и сам останавливается после затухания.
   *  null без THREE, без WebGL или при prefers-reduced-motion. */
  function createSnowLayer({ THREE, canvas, reducedMotion = false, seed = SHOT.seed, pixelRatio = 1,
    maxPixelRatio = SNOW.maxPixelRatio } = {}) {
    if (!THREE || !canvas || reducedMotion || typeof THREE.WebGLRenderer !== "function") return null;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas, alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false,
        powerPreference: "low-power",
      });
    } catch {
      return null;
    }
    const ratio = Math.min(Math.max(finite(pixelRatio, 1), 0.5), maxPixelRatio);
    renderer.setPixelRatio(ratio);
    renderer.setClearColor(0x000000, 0);
    const uniforms = {
      uTime: { value: 0 },
      uDrift: { value: 0 },
      uOpacity: { value: 0 },
      uSeed: { value: seed % 1000 },
      uResolution: { value: new THREE.Vector2(1, 1) },
      uColor: { value: new THREE.Color(SNOW.color) },
    };
    const material = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: SNOW_SHADER.vertex,
      fragmentShader: SNOW_SHADER.fragment,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });
    const geometry = new THREE.PlaneGeometry(2, 2);
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.matrixAutoUpdate = false;
    const scene = new THREE.Scene();
    scene.add(mesh);
    const camera = new THREE.Camera();
    let wanted = false;
    let running = false;
    let last = -1;
    let wind = 0;
    let windTarget = 0;
    let frames = 0;

    const stop = () => {
      running = false;
      renderer.setAnimationLoop(null);
    };
    const frame = (now) => {
      const dt = last < 0 ? 0 : clamp((now - last) / 1000, 0, 0.1);
      last = now;
      uniforms.uTime.value = (uniforms.uTime.value + dt) % SNOW.timeWrap;
      wind += (windTarget - wind) * (1 - Math.exp(-dt / 0.8));
      uniforms.uDrift.value = (uniforms.uDrift.value + wind * dt) % SNOW.timeWrap;
      const rate = dt / (wanted ? SNOW.fadeIn : SNOW.fadeOut);
      uniforms.uOpacity.value = clamp(uniforms.uOpacity.value + (wanted ? rate : -rate), 0, 1);
      renderer.render(scene, camera);
      frames += 1;
      if (!wanted && uniforms.uOpacity.value === 0) stop();
    };
    const start = () => {
      if (running) return;
      running = true;
      last = -1;
      renderer.setAnimationLoop(frame);
    };

    return {
      renderer,
      material,
      uniforms,
      get active() { return wanted; },
      get running() { return running; },
      get frames() { return frames; },
      setActive(on) {
        wanted = Boolean(on);
        if (wanted || uniforms.uOpacity.value > 0) start();
      },
      setWind(direction) { windTarget = clamp(finite(direction), -1, 1); },
      resize(width, height) {
        const w = Math.max(1, Math.round(finite(width, 1)));
        const h = Math.max(1, Math.round(finite(height, 1)));
        renderer.setSize(w, h, false);
        uniforms.uResolution.value.set(Math.max(1, Math.floor(w * ratio)), Math.max(1, Math.floor(h * ratio)));
        if (!running && uniforms.uOpacity.value > 0) renderer.render(scene, camera);
      },
      destroy() {
        stop();
        scene.remove(mesh);
        geometry.dispose();
        material.dispose();
        renderer.dispose();
      },
    };
  }

  // ---------------------------------------------------------------- карточка теста времени

  const CARD = deepFreeze({
    colors: { shell: "#575b60", drawing: "#17212c", finish: "#6f5136", home: "#86593a" },
    ink: "#f2e6d0",
    post: "#1b1d20",
  });

  const fmtSeconds = (t, digits = 3) => `${t.toFixed(digits).replace(".", ",")} с`;

  /** Узор панели привязан к её левой стойке, поэтому движется вместе с камерой. */
  function paintPattern(g, state, x0, w, h, unit) {
    g.lineWidth = Math.max(1, unit * 0.02);
    if (state === "shell") {
      g.strokeStyle = "rgba(255,255,255,0.10)";
      for (let y = h / 6; y < h; y += h / 6) { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); }
      g.fillStyle = "rgba(0,0,0,0.22)";
      for (let x = x0 + unit; x < w; x += unit * 2) {
        if (x < -unit) continue;
        for (let y = h / 12; y < h; y += h / 6) { g.beginPath(); g.arc(x, y, unit * 0.06, 0, Math.PI * 2); g.fill(); }
      }
    } else if (state === "drawing") {
      for (let i = 0, x = x0; x < w; i += 1, x += unit / 2) {
        if (x < -unit) continue;
        g.strokeStyle = i % 4 === 0 ? "rgba(242,230,208,0.34)" : "rgba(242,230,208,0.12)";
        g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke();
      }
      for (let j = 0, y = h; y > 0; j += 1, y -= unit / 2) {
        g.strokeStyle = j % 4 === 0 ? "rgba(242,230,208,0.34)" : "rgba(242,230,208,0.12)";
        g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke();
      }
    } else {
      if (state === "home") {
        const glow = g.createRadialGradient(w / 2, h, 0, w / 2, h, h * 0.9);
        glow.addColorStop(0, "rgba(255,190,120,0.35)");
        glow.addColorStop(1, "rgba(255,190,120,0)");
        g.fillStyle = glow;
        g.fillRect(0, 0, w, h);
      }
      for (let i = 0, x = x0; x < w; i += 1, x += unit / 3) {
        if (x < -unit) continue;
        g.strokeStyle = `rgba(0,0,0,${0.05 + 0.05 * ((i * 7) % 5) / 4})`;
        g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke();
      }
    }
  }

  /** Рисует кадр теста времени. Тест повторяет сетку превью: видны кадры сетки step. */
  function drawTestCard(g, w, h, t, { step = SHOT.previewStep, reducedMotion = false, direction = 0, shot = SHOT } = {}) {
    const frame = gridFrame(frameAt(t, shot), step, shot);
    const visible = spans(frame, shot);
    const unit = Math.min(w / 16, h / 9);
    const mono = (px, weight = 500) => `${weight} ${Math.round(px)}px ui-monospace, "SF Mono", Menlo, Consolas, monospace`;
    const sans = (px, weight = 600) => `${weight} ${Math.round(px)}px system-ui, -apple-system, "Segoe UI", sans-serif`;
    g.save();
    g.clearRect(0, 0, w, h);
    g.textAlign = "center";
    g.textBaseline = "middle";
    for (const s of visible) {
      const x0 = s.from * w;
      const x1 = s.to * w;
      const left = screenX(frame, shot.edges[shot.states.indexOf(s.state)], shot) * w;
      g.fillStyle = CARD.colors[s.state];
      g.fillRect(x0, 0, x1 - x0, h);
      g.save();
      g.beginPath();
      g.rect(x0, 0, x1 - x0, h);
      g.clip();
      paintPattern(g, s.state, left, w, h, unit);
      g.restore();
      if (x1 - x0 > w * 0.12) {
        g.fillStyle = CARD.ink;
        g.font = sans(unit * 0.42);
        g.fillText(s.state, (x0 + x1) / 2, h * 0.11);
        g.font = sans(unit * 0.28, 400);
        g.fillText(STATE_LABELS[s.state], (x0 + x1) / 2, h * 0.11 + unit * 0.45);
      }
    }
    const pw = postWidthAt(frame, shot) * w;
    for (const edge of shot.edges) {
      const x = screenX(frame, edge, shot) * w;
      if (x + pw / 2 < 0 || x - pw / 2 > w) continue;
      g.fillStyle = CARD.post;
      g.fillRect(x - pw / 2, 0, pw, h);
      g.fillStyle = "rgba(255,255,255,0.14)";
      g.fillRect(x - pw / 2, 0, Math.max(1, pw * 0.14), h);
    }
    const cx = w / 2;
    const cy = h * 0.52;
    const r = Math.min(w, h) * 0.22;
    const inSecond = (frame - 1) % shot.fps;
    g.fillStyle = "rgba(8,10,12,0.74)";
    g.beginPath(); g.arc(cx, cy, r, 0, Math.PI * 2); g.fill();
    g.strokeStyle = "rgba(242,230,208,0.22)";
    g.lineWidth = r * 0.06;
    g.beginPath(); g.arc(cx, cy, r * 0.9, 0, Math.PI * 2); g.stroke();
    g.strokeStyle = CARD.ink;
    g.beginPath();
    g.arc(cx, cy, r * 0.9, -Math.PI / 2, -Math.PI / 2 + (Math.PI * 2 * (inSecond + step)) / shot.fps);
    g.stroke();
    const sync = inSecond < step;
    if (sync && !reducedMotion) {
      g.strokeStyle = "#ffffff";
      g.lineWidth = r * 0.12;
      g.beginPath(); g.arc(cx, cy, r * 0.9, 0, Math.PI * 2); g.stroke();
    }
    g.fillStyle = CARD.ink;
    g.font = mono(r * 0.4, 600);
    g.fillText(timecode(timeOf(frame, shot), shot), cx, cy - r * 0.08);
    g.font = mono(r * 0.13);
    g.fillText(`кадр ${frame} / ${shot.frames}`, cx, cy + r * 0.3);
    g.fillText(`превью ${gridIndex(frame, step, shot) + 1} / ${gridCount(step, shot)}`, cx, cy + r * 0.5);
    g.font = sans(Math.max(unit * 0.26, r * 0.1), 500);
    g.fillText(`тест времени · ${fmtSeconds(durationOf(shot), 1)}${sync ? " · синхро" : ""}`, cx, cy - r - unit * 0.32);
    g.textAlign = "left";
    g.font = mono(unit * 0.3);
    const arrow = direction > 0 ? "▶ " : direction < 0 ? "◀ " : "";
    g.fillText(arrow + visible.map((s) => s.state).join(" │ "), unit * 0.4, h - unit * 0.45);
    g.textAlign = "right";
    g.fillText(`t = ${fmtSeconds(timeOf(frame, shot))}`, w - unit * 0.4, h - unit * 0.45);
    g.restore();
    return { frame, sync, states: visible.map((s) => s.state) };
  }

  // ---------------------------------------------------------------- плеер

  const ROLES = ["track", "stage", "frame", "video", "testcard", "snow", "hud", "play", "slider", "ruler",
    "readout", "file", "source", "engine"];
  const GSAP_FOLLOW_TAU = 0.05; // поверх scrub: гасит только разрыв после воспроизведения

  /** Подключить плеер к разметке index.html. options: { gsap, ScrollTrigger, THREE, src,
   *  videoStep, reducedMotion, modulesError }. Без модулей работает базовый режим. */
  function mount(root, options = {}) {
    if (!root || !root.ownerDocument) throw new TypeError("MotionPlayer.mount: нужен корневой элемент");
    if (root.__motionPlayer) return root.__motionPlayer;
    const doc = root.ownerDocument;
    const win = doc.defaultView;
    const shot = SHOT;
    const D = durationOf(shot);
    const step = clamp(Math.round(finite(options.videoStep, shot.previewStep)), 1, shot.frames);
    const el = {};
    for (const role of ROLES) {
      el[role] = root.querySelector(`[data-role="${role}"]`);
      if (!el[role]) throw new Error(`MotionPlayer.mount: нет элемента data-role="${role}"`);
    }
    const g = el.testcard.getContext("2d");
    const motionQuery = typeof win.matchMedia === "function" ? win.matchMedia("(prefers-reduced-motion: reduce)") : null;
    const forcedMotion = typeof options.reducedMotion === "boolean";
    let reduced = forcedMotion ? options.reducedMotion : Boolean(motionQuery && motionQuery.matches);
    const follower = createFollower({ tau: SMOOTH_TAU, max: D });
    const clock = createTestClock(() => win.performance.now());
    const beeper = createBeeper(win);
    const offs = [];
    const on = (target, type, fn, opts) => {
      target.addEventListener(type, fn, opts);
      offs.push(() => target.removeEventListener(type, fn, opts));
    };
    const state = {
      mode: "loading",
      playing: false,
      stopping: false,
      inputDuringStop: false,
      intent: 0,
      frame: 0,
      direction: "",
      dirty: true,
      lastInput: -Infinity,
      syncY: NaN,
      metrics: { top: 0, height: 0, viewport: 1 },
      raf: 0,
      lastTick: 0,
      scheduler: null,
      objectUrl: null,
      label: "",
      loadIsFile: false,
      fade: 0,
      snowOn: false,
      destroyed: false,
      sourceText: "",
    };
    let adapter = null;
    let snow = null;

    // --- разметка и подписи
    el.slider.min = "1";
    el.slider.max = String(shot.frames);
    el.slider.step = String(step);
    const buildRuler = () => {
      el.ruler.replaceChildren();
      stageBands(shot).forEach((band, row) => {
        const node = doc.createElement("span");
        node.className = `band band-${band.state}`;
        node.style.setProperty("--row", row);
        node.style.setProperty("--from", (band.first - 1) / (shot.frames - 1));
        node.style.setProperty("--to", (band.last - 1) / (shot.frames - 1));
        node.title = `${band.state}: кадры ${band.first}–${band.last}`;
        el.ruler.append(node);
      });
      for (const tick of scaleTicks(shot)) {
        const node = doc.createElement("span");
        node.className = tick.major ? "tick major" : "tick";
        node.style.setProperty("--at", tick.at);
        node.textContent = tick.major ? tick.label : "";
        el.ruler.append(node);
      }
    };
    const setSource = (text) => {
      state.sourceText = text;
      el.source.textContent = text;
    };
    const describeEngines = () => {
      const scroll = adapter
        ? `прогресс: GSAP ScrollTrigger, scrub ${reduced ? "без задержки" : fmtSeconds(SCRUB_SECONDS, 1)}`
        : `прогресс: обычная прокрутка${reduced ? " без сглаживания" : `, сглаживание ${fmtSeconds(SMOOTH_TAU, 2)}`}`;
      let flakes;
      if (snow) flakes = "снег на паузе: Three.js";
      else if (reduced) flakes = "снег выключен: уменьшение движения";
      else if (options.THREE) flakes = "снег недоступен: нет WebGL";
      else flakes = "снег: Three.js не передан";
      const extra = options.modulesError ? ` · модули не подключены: ${options.modulesError}` : "";
      el.engine.textContent = `${scroll} · ${flakes}${extra}`;
      root.dataset.engine = adapter ? "gsap" : "native";
      root.dataset.snow = snow ? "three" : "off";
      root.dataset.reducedMotion = String(reduced);
    };

    // --- измерения (только чтение раскладки)
    const measure = () => {
      const rect = el.track.getBoundingClientRect();
      state.metrics = { top: rect.top + win.scrollY, height: rect.height, viewport: win.innerHeight };
    };
    const scrollIntent = () => {
      const m = state.metrics;
      return timeAtProgress(scrollProgress(win.scrollY, m.top, m.height, m.viewport));
    };
    const canScroll = () => state.metrics.height - state.metrics.viewport > 1;
    const scrollToTime = (t) => {
      if (!canScroll()) return false;
      const m = state.metrics;
      const y = scrollYFor(progressOf(t), m.top, m.height, m.viewport);
      state.syncY = y;
      if (Math.abs(win.scrollY - y) >= 1) win.scrollTo(win.scrollX, y);
      return true;
    };
    const resizeCanvases = () => {
      const rect = el.frame.getBoundingClientRect();
      const ratio = Math.min(win.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(rect.width * ratio));
      const h = Math.max(1, Math.round(rect.height * ratio));
      if (el.testcard.width !== w || el.testcard.height !== h) {
        el.testcard.width = w;
        el.testcard.height = h;
        state.dirty = true;
      }
      if (snow) snow.resize(rect.width, rect.height);
    };

    // --- цикл
    const wake = () => {
      if (!state.raf && !state.destroyed) state.raf = win.requestAnimationFrame(tick);
    };
    const markInput = () => {
      state.lastInput = win.performance.now();
      if (snow && state.snowOn) {
        state.snowOn = false;
        snow.setActive(false);
      }
    };
    const mediaTime = () => (state.mode === "video" ? el.video.currentTime : clock.time());
    const endTime = () => {
      const media = state.mode === "video" ? el.video.duration : D;
      const last = Number.isFinite(media) ? Math.min(media, D) : D;
      return Math.min(frameMid(shot.frames), Math.max(0, last - 0.5 / shot.fps));
    };

    function render(t) {
      const frame = frameAt(t);
      const dir = follower.direction > 0 ? "forward" : follower.direction < 0 ? "backward" : "none";
      if (dir !== state.direction) {
        state.direction = dir;
        root.dataset.direction = dir;
        if (snow) snow.setWind(follower.direction);
        if (state.mode === "test") state.dirty = true;
      }
      if (frame !== state.frame || state.dirty) {
        state.frame = frame;
        const names = spans(frame).map((s) => s.state);
        const target = frameAt(state.intent);
        if (String(el.slider.value) !== String(target)) el.slider.value = String(target);
        el.slider.style.setProperty("--fill", (target - 1) / (shot.frames - 1));
        el.slider.setAttribute("aria-valuetext",
          `кадр ${frame} из ${shot.frames}, ${fmtSeconds(timeOf(frame), 2)}, ${names.join(" и ")}`);
        el.readout.textContent = `${timecode(t)} · ${String(frame).padStart(3, " ")}/${shot.frames}`;
        el.hud.textContent = `${names.join(" │ ")} · превью ${gridIndex(frame, step) + 1}/${gridCount(step)}`;
        if (state.mode === "test") {
          drawTestCard(g, el.testcard.width, el.testcard.height, t, { step, reducedMotion: reduced, direction: follower.direction });
        }
        state.dirty = false;
      }
    }

    function tick(now) {
      state.raf = 0;
      const dt = state.lastTick ? clamp((now - state.lastTick) / 1000, 0, 0.1) : 1 / 60;
      state.lastTick = now;
      let t;
      if (state.playing || state.stopping) {
        t = clampTime(mediaTime());
        if (state.mode === "test" && state.playing && t >= D - 0.5 / shot.fps) {
          state.playing = false;
          beeper.cancel();
          clock.stop();
          finishStop(endTime());
          t = follower.value;
        } else if (state.playing) {
          state.intent = t;
          scrollToTime(t);
        }
      } else {
        follower.step(dt);
        t = follower.value;
        if (state.mode === "video" && state.scheduler) state.scheduler.request(t);
      }
      render(t);
      const settled = !state.playing && !state.stopping && follower.settled;
      const idleFor = (now - state.lastInput) / 1000;
      const wantSnow = Boolean(snow) && settled && state.mode !== "loading" && !doc.hidden && idleFor >= IDLE_BEFORE_SNOW;
      if (wantSnow !== state.snowOn && snow) {
        state.snowOn = wantSnow;
        snow.setActive(wantSnow);
      }
      const waitingForSnow = Boolean(snow) && settled && !wantSnow && !doc.hidden && state.mode !== "loading";
      if (!settled || waitingForSnow) wake();
      else state.lastTick = 0;
    }

    // --- воспроизведение со звуком только по нажатию
    function rampVolume(media, to, seconds) {
      const from = finite(media.volume, 1);
      return new Promise((resolve) => {
        let done = false;
        const start = win.performance.now();
        const finish = () => {
          if (done) return;
          done = true;
          try { media.volume = to; } catch { /* громкость только для чтения (iOS) */ }
          resolve();
        };
        const stepVolume = (now) => {
          if (done) return;
          const k = clamp((now - start) / (seconds * 1000), 0, 1);
          try { media.volume = from + (to - from) * k; } catch { /* iOS */ }
          if (k < 1) win.requestAnimationFrame(stepVolume);
          else finish();
        };
        win.setTimeout(finish, seconds * 1000 + 60); // вкладка в фоне: rAF может не прийти
        win.requestAnimationFrame(stepVolume);
      });
    }

    function play() {
      if (state.playing || state.destroyed || state.mode === "loading") return false;
      let from = state.stopping ? clampTime(mediaTime()) : follower.value;
      if (frameAt(from) >= shot.frames || from >= endTime()) from = 0;
      state.fade += 1;
      state.playing = true;
      state.stopping = false;
      follower.jump(from);
      state.intent = from;
      markInput();
      if (adapter) adapter.hold(true);
      root.dataset.playing = "true";
      el.play.textContent = "Пауза";
      if (state.mode === "video") {
        const v = el.video;
        if (state.scheduler) state.scheduler.reset();
        if (Math.abs(v.currentTime - from) > (0.5 * step) / shot.fps) v.currentTime = from;
        v.muted = false;
        try { v.volume = 0; } catch { /* iOS */ }
        const started = v.play(); // вызов внутри жеста пользователя: звук разрешён
        rampVolume(v, 1, 0.08);
        if (started && typeof started.catch === "function") {
          started.catch((error) => {
            if (!state.playing) return;
            state.playing = false;
            finishStop(v.currentTime);
            setSource(`${state.sourceText} · воспроизведение не началось: ${error && error.name ? error.name : "ошибка"}`);
          });
        }
      } else {
        clock.start(from);
        const fade = state.fade;
        beeper.unlock().then((ok) => {
          if (ok && state.playing && fade === state.fade) beeper.schedule(clock.time());
        }).catch(() => { /* без звука тест всё равно идёт */ });
      }
      wake();
      return true;
    }

    function finishStop(t) {
      state.stopping = false;
      state.playing = false;
      const time = clampTime(t);
      root.dataset.playing = "false";
      el.play.textContent = "Смотреть со звуком";
      if (state.inputDuringStop) {
        follower.place(time);
      } else {
        follower.jump(time);
        state.intent = time;
        scrollToTime(time);
      }
      state.inputDuringStop = false;
      if (state.scheduler) state.scheduler.reset(gridIndex(frameAt(time), step));
      if (adapter) {
        follower.place(time);
        follower.setTarget(adapter.settle());
      }
      state.dirty = true;
      wake();
    }

    /** byInput: пауза вызвана прокруткой или выбором кадра, их позицию не перезаписываем. */
    function pause({ byInput = false } = {}) {
      if (!state.playing) return false;
      state.playing = false;
      state.stopping = true;
      state.inputDuringStop = Boolean(byInput);
      const fade = ++state.fade;
      if (state.mode === "video") {
        const v = el.video;
        rampVolume(v, 0, 0.12).then(() => { // мягкое затухание звука вместо щелчка
          if (fade !== state.fade) return;
          v.pause();
          try { v.volume = 1; } catch { /* iOS */ }
          finishStop(v.currentTime);
        });
      } else {
        beeper.cancel();
        finishStop(clock.stop());
      }
      wake();
      return true;
    }

    const togglePlay = () => (state.playing ? pause() : play());

    /** Перейти к моменту t: прокрутка остаётся единственным источником позиции. */
    function goTo(t) {
      const time = clampTime(t);
      if (state.playing) pause({ byInput: true });
      if (state.stopping) state.inputDuringStop = true;
      markInput();
      state.intent = time;
      const scrolled = scrollToTime(time);
      if (!adapter || !scrolled) follower.setTarget(time);
      state.dirty = true;
      wake();
    }
    const goToFrame = (frame) => goTo(frameMid(clamp(Math.round(frame), 1, shot.frames)));

    // --- ввод: прокрутка, ползунок, клавиатура, мышь и сенсор
    on(win, "scroll", () => {
      const y = win.scrollY;
      if (state.playing && Math.abs(y - state.syncY) <= 3) return; // своя синхронизация
      if (state.playing) pause({ byInput: true });
      if (state.stopping) state.inputDuringStop = true;
      markInput();
      state.intent = scrollIntent();
      if (!adapter) follower.setTarget(state.intent);
      wake();
    }, { passive: true });

    on(el.slider, "input", () => goToFrame(Number(el.slider.value)));
    on(el.play, "click", () => togglePlay());
    on(el.frame, "click", () => togglePlay());
    on(doc, "keydown", (event) => {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
      const target = event.target;
      const tag = target && target.tagName;
      const field = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (target && target.isContentEditable);
      const slider = target === el.slider;
      const control = field || tag === "BUTTON" || tag === "A" || tag === "LABEL";
      if ((event.code === "Space" || event.code === "KeyK") && (!control || slider)) {
        event.preventDefault();
        togglePlay();
        return;
      }
      const back = event.key === "ArrowLeft" || event.code === "Comma";
      const forth = event.key === "ArrowRight" || event.code === "Period";
      if ((back || forth) && !field) {
        event.preventDefault();
        const base = gridFrame(frameAt(state.intent), step);
        goToFrame(base + (forth ? 1 : -1) * (event.shiftKey ? shot.fps : step));
      }
    });

    on(el.file, "change", () => {
      const file = el.file.files && el.file.files[0];
      if (!file) return;
      if (state.playing) { state.fade += 1; el.video.pause(); finishStop(mediaTime()); }
      if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = URL.createObjectURL(file);
      load(state.objectUrl, file.name, true);
      el.file.value = "";
    });

    // --- источники
    function load(src, label, isFile) {
      state.mode = "loading";
      root.dataset.mode = "loading";
      state.label = label;
      state.loadIsFile = isFile;
      if (state.scheduler) { state.scheduler.destroy(); state.scheduler = null; }
      setSource(`Загрузка: ${label}…`);
      el.video.muted = true;
      el.video.src = src;
      el.video.load();
    }
    function enterTestMode(reason) {
      if (state.scheduler) { state.scheduler.destroy(); state.scheduler = null; }
      state.mode = "test";
      root.dataset.mode = "test";
      el.video.removeAttribute("src");
      el.video.load();
      if (state.objectUrl) { URL.revokeObjectURL(state.objectUrl); state.objectUrl = null; }
      setSource(`${reason}. Тест времени: ${fmtSeconds(D, 1)}, ${shot.frames} кадров, сетка превью ${shot.fps / step} к/с.`);
      state.dirty = true;
      wake();
    }
    on(el.video, "loadedmetadata", () => {
      if (!el.video.getAttribute("src")) return;
      const d = el.video.duration;
      state.mode = "video";
      root.dataset.mode = "video";
      state.scheduler = createSeekScheduler(el.video, { step, shot });
      if (Number.isFinite(d)) state.scheduler.setDuration(d);
      state.scheduler.request(follower.value);
      const mismatch = Number.isFinite(d) && Math.abs(d - D) > 1.5 / shot.fps ? ` · ожидалось ${fmtSeconds(D, 1)}` : "";
      setSource(`Видео: ${state.label} · ${Number.isFinite(d) ? fmtSeconds(d, 2) : "длительность неизвестна"} · сетка ${shot.fps / step} к/с${mismatch}`);
      state.dirty = true;
      wake();
    });
    on(el.video, "error", () => {
      if (!el.video.getAttribute("src")) return;
      const name = state.label;
      enterTestMode(state.loadIsFile ? `Файл ${name} не воспроизводится` : `Видео ${name} не найдено`);
    });
    on(el.video, "ended", () => {
      if (!state.playing && !state.stopping) return;
      state.fade += 1;
      finishStop(endTime());
    });

    // --- уменьшение движения, видимость, размеры
    function applyMotion() {
      if (adapter) adapter.destroy();
      adapter = attachScrollTrigger({
        gsap: options.gsap, ScrollTrigger: options.ScrollTrigger, trigger: el.track, duration: D,
        reducedMotion: reduced,
        onTime: (time) => {
          if (state.playing || state.stopping) return;
          markInput();
          follower.setTarget(time);
          wake();
        },
      });
      follower.setTau(reduced ? 0 : adapter ? GSAP_FOLLOW_TAU : SMOOTH_TAU);
      if (adapter && !state.playing && !state.stopping) follower.setTarget(adapter.settle());
      if (adapter && (state.playing || state.stopping)) adapter.hold(true);
      if (snow && reduced) { snow.destroy(); snow = null; state.snowOn = false; }
      if (!snow && !reduced && options.THREE) {
        snow = createSnowLayer({ THREE: options.THREE, canvas: el.snow, reducedMotion: reduced, pixelRatio: win.devicePixelRatio || 1 });
        state.snowOn = false;
        if (snow) resizeCanvases();
      }
      describeEngines();
      state.dirty = true;
      wake();
    }
    if (motionQuery && !forcedMotion) {
      const onMotion = () => { reduced = motionQuery.matches; applyMotion(); };
      if (typeof motionQuery.addEventListener === "function") on(motionQuery, "change", onMotion);
    }
    on(doc, "visibilitychange", () => {
      if (doc.hidden && snow && state.snowOn) { state.snowOn = false; snow.setActive(false); }
      if (!doc.hidden) wake();
    });
    const relayout = () => {
      measure();
      const intent = scrollIntent();
      resizeCanvases();
      if (!state.playing && !state.stopping) {
        state.intent = intent;
        if (!adapter) follower.setTarget(intent);
      }
      state.dirty = true;
      wake();
    };
    let observer = null;
    if (typeof win.ResizeObserver === "function") {
      observer = new win.ResizeObserver(relayout);
      observer.observe(el.track);
      observer.observe(el.frame);
    }
    on(win, "resize", relayout);

    // --- старт
    buildRuler();
    measure();
    applyMotion();
    resizeCanvases();
    state.intent = scrollIntent();
    follower.jump(state.intent);
    root.dataset.playing = "false";
    root.dataset.ready = "true";
    load(options.src || DEFAULT_SRC, options.src || DEFAULT_SRC, false);

    const api = {
      play,
      pause,
      toggle: togglePlay,
      goTo,
      goToFrame,
      get snapshot() {
        return {
          mode: state.mode,
          playing: state.playing,
          stopping: state.stopping,
          frame: state.frame,
          intentFrame: frameAt(state.intent),
          time: follower.value,
          target: follower.target,
          direction: state.direction,
          engine: adapter ? "gsap" : "native",
          snow: snow ? { active: snow.active, running: snow.running, frames: snow.frames } : null,
          reducedMotion: reduced,
          seeks: state.scheduler ? state.scheduler.stats : null,
          step,
        };
      },
      destroy() {
        state.destroyed = true;
        if (state.raf) win.cancelAnimationFrame(state.raf);
        offs.splice(0).forEach((off) => off());
        if (observer) observer.disconnect();
        if (adapter) adapter.destroy();
        if (snow) snow.destroy();
        if (state.scheduler) state.scheduler.destroy();
        beeper.close().catch(() => { /* контекст уже закрыт */ });
        el.video.pause();
        el.video.removeAttribute("src");
        el.video.load();
        if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
        delete root.dataset.ready;
        delete root.__motionPlayer;
      },
    };
    root.__motionPlayer = api;
    return api;
  }

  // ---------------------------------------------------------------- подключение модулей

  /** Адрес модуля для ?modules=: только тот же источник, без CDN и без file://. */
  function resolveLocalModuleUrl(spec, base) {
    const page = new URL(base);
    if (page.origin === "null" || !/^https?:$/.test(page.protocol)) {
      throw new Error("модули подключаются только со страницы локального сервера");
    }
    const url = new URL(String(spec), page);
    if (url.origin !== page.origin) throw new Error("разрешены только модули с того же сервера");
    return url.href;
  }

  /** Модуль должен экспортировать gsap, ScrollTrigger и/или THREE (именованно или в default). */
  async function loadLocalModules(spec, base, importer = (href) => import(href)) {
    const ns = await importer(resolveLocalModuleUrl(spec, base));
    const pickOne = (name) => ns[name] || (ns.default && ns.default[name]) || undefined;
    return { gsap: pickOne("gsap"), ScrollTrigger: pickOne("ScrollTrigger"), THREE: pickOne("THREE") };
  }

  async function autoMount(root) {
    const win = root.ownerDocument.defaultView;
    const spec = new URL(win.location.href).searchParams.get("modules");
    let modules = {};
    if (spec) {
      try {
        modules = await loadLocalModules(spec, win.location.href);
      } catch (error) {
        modules = { modulesError: error && error.message ? error.message : String(error) };
      }
    }
    return mount(root, modules);
  }

  const api = Object.freeze({
    SHOT,
    STATE_LABELS,
    DEFAULT_SRC,
    SMOOTH_TAU,
    SCRUB_SECONDS,
    SNOW,
    SNOW_SHADER,
    clamp,
    durationOf,
    frameAt,
    timeOf,
    frameMid,
    clampTime,
    progressOf,
    timeAtProgress,
    gridIndex,
    gridFrame,
    gridCount,
    seekTime,
    timecode,
    scaleTicks,
    pose,
    screenX,
    spans,
    postWidthAt,
    stageBands,
    scrollProgress,
    scrollYFor,
    createFollower,
    createSeekScheduler,
    createTestClock,
    createBeeper,
    attachScrollTrigger,
    createSnowLayer,
    drawTestCard,
    resolveLocalModuleUrl,
    loadLocalModules,
    mount,
    autoMount,
  });
  globalThis.MotionPlayer = api;

  if (typeof document !== "undefined" && document.querySelectorAll) {
    const boot = () => {
      document.querySelectorAll('[data-motion-player="auto"]').forEach((root) => {
        autoMount(root).catch((error) => {
          root.dataset.error = "true";
          const note = root.querySelector('[data-role="source"]');
          if (note) note.textContent = `Плеер не запустился: ${error && error.message ? error.message : error}`;
        });
      });
    };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot, { once: true });
    else boot();
  }
})();
