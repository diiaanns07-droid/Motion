// Motion · 11 · проверки плеера: node --test units/11-player/test.mjs
// Без внешних пакетов. Проверка в Chromium включается отдельно: MOTION_BROWSER=1.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync, statSync, createReadStream, mkdtempSync, rmSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";
import http from "node:http";
import os from "node:os";
import path from "node:path";

await import("./player.mjs");
const P = globalThis.MotionPlayer;
const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../..");
const SPEC = JSON.parse(readFileSync(path.join(ROOT, "spec/shot.json"), "utf8"));
const FPS = SPEC.fps;
const FRAMES = SPEC.frames;
const STEP = SPEC.preview_step;
const D = FRAMES / FPS;

/** Детерминированный генератор для нерегулярных шагов времени. */
function prng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Носитель для очереди seek: seeked приходит, когда тест вызывает settle(). */
class FakeMedia extends EventTarget {
  constructor() {
    super();
    this.time = 0;
    this.seeks = [];
    this.waiting = 0;
  }
  get currentTime() { return this.time; }
  set currentTime(value) {
    this.time = value;
    this.seeks.push(value);
    this.waiting += 1;
  }
  settle() {
    if (!this.waiting) return false;
    this.waiting -= 1;
    this.dispatchEvent(new Event("seeked"));
    return true;
  }
}

// ---------------------------------------------------------------- контракт

test("контракт: константы плеера совпадают со spec/shot.json", () => {
  const S = P.SHOT;
  assert.equal(S.version, SPEC.version);
  assert.equal(S.fps, SPEC.fps);
  assert.equal(S.frames, SPEC.frames);
  assert.equal(S.previewStep, SPEC.preview_step);
  assert.equal(S.seed, SPEC.seed);
  assert.deepEqual([...S.edges], SPEC.panes.edges);
  assert.deepEqual([...S.states], SPEC.panes.states);
  assert.equal(S.postWidth, SPEC.panes.post_width);
  assert.deepEqual({ ...S.camera }, SPEC.camera);
  assert.equal(P.durationOf(), 4.8);
  assert.equal(P.DEFAULT_SRC, "../../build/preview.mp4");
});

test("контракт: pose, screen_x и spans совпадают с core/contract.py", (t) => {
  const code = [
    "import json, sys",
    "sys.path.insert(0, sys.argv[1])",
    "from contract import SPEC, pose, screen_x, spans",
    "out = [[list(pose(f)), [screen_x(f, e) for e in SPEC['panes']['edges']],",
    "        {k: list(v) for k, v in spans(f).items()}] for f in range(1, SPEC['frames'] + 1)]",
    "print(json.dumps(out))",
  ].join("\n");
  let run = null;
  for (const exe of ["python3", "python"]) {
    run = spawnSync(exe, ["-c", code, path.join(ROOT, "core")], {
      encoding: "utf8", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
    });
    if (!run.error) break;
  }
  if (!run || run.error || run.status !== 0) {
    t.skip(`Python недоступен: ${run && (run.error ? run.error.message : run.stderr)}`);
    return;
  }
  const ref = JSON.parse(run.stdout);
  assert.equal(ref.length, FRAMES);
  let worst = 0;
  ref.forEach(([pose, sx, spans], i) => {
    const f = i + 1;
    P.pose(f).forEach((v, k) => { worst = Math.max(worst, Math.abs(v - pose[k])); });
    SPEC.panes.edges.forEach((e, k) => { worst = Math.max(worst, Math.abs(P.screenX(f, e) - sx[k])); });
    const mine = P.spans(f);
    assert.deepEqual(mine.map((s) => s.state), Object.keys(spans), `кадр ${f}`);
    mine.forEach((s) => {
      worst = Math.max(worst, Math.abs(s.from - spans[s.state][0]), Math.abs(s.to - spans[s.state][1]));
    });
  });
  assert.ok(worst < 1e-12, `расхождение ${worst}`);
});

test("контракт: этапы на шкале и стойки за краями кадра, как в tools/check.py", () => {
  const solo = new Set();
  for (let f = 1; f <= FRAMES; f += 1) {
    const s = P.spans(f);
    assert.ok(s.length === 1 || s.length === 2, `кадр ${f}: ${s.length}`);
    assert.ok(Math.abs(s.reduce((a, x) => a + x.to - x.from, 0) - 1) < 1e-9);
    if (s.length === 1) solo.add(s[0].state);
    assert.ok(P.screenX(f, -4.8) < 0 && P.screenX(f, 4.8) > 1);
    const w = P.postWidthAt(f);
    assert.ok(w > 0.04 && w < 0.045, `ширина стойки ${w}`);
  }
  assert.deepEqual([...solo].sort(), [...SPEC.panes.states].sort());
  const bands = Object.fromEntries(P.stageBands().map((b) => [b.state, [b.first, b.last, b.soloFirst, b.soloLast]]));
  assert.deepEqual(bands, {
    shell: [1, 110, 1, 20],
    drawing: [21, 167, 111, 121],
    finish: [122, 268, 168, 178],
    home: [179, 288, 269, 288],
  });
});

// ---------------------------------------------------------------- шкала

test("шкала: кадры 1…288 и время t = (frame − 1) / 60, всего 4,8 с", () => {
  for (let f = 1; f <= FRAMES; f += 1) {
    const t = P.timeOf(f);
    assert.equal(t, (f - 1) / FPS);
    assert.equal(P.frameAt(t), f, `начало кадра ${f}`);
    assert.equal(P.frameAt(P.frameMid(f)), f, `середина кадра ${f}`);
    assert.equal(P.frameAt(f / FPS - 1e-4), f, `конец кадра ${f}`);
  }
  assert.equal(P.frameAt(D), FRAMES);
  assert.equal(P.timecode(0), "00:00");
  assert.equal(P.timecode(P.timeOf(61)), "01:00");
  assert.equal(P.timecode(P.timeOf(145)), "02:24");
  assert.equal(P.timecode(P.timeOf(FRAMES)), "04:47");
  assert.equal(P.timecode(D), "04:47");
});

test("шкала: превью берёт нечётные кадры, 144 позиции, seek в середину интервала", () => {
  assert.equal(P.gridCount(STEP), FRAMES / STEP);
  for (let f = 1; f <= FRAMES; f += 1) {
    const shown = P.gridFrame(f, STEP);
    assert.equal(shown % 2, 1, `кадр ${f} → ${shown}`);
    assert.ok(shown <= f && f - shown < STEP);
  }
  for (let k = 0; k < P.gridCount(STEP); k += 1) {
    const at = P.seekTime(k, STEP);
    assert.equal(Math.floor(at * (FPS / STEP)), k, `позиция ${k}`);
    assert.ok(at > k / (FPS / STEP) && at < (k + 1) / (FPS / STEP));
    assert.ok(at < D);
  }
  // Полноскоростное видео: каждая позиция сетки — исходный кадр.
  assert.equal(P.gridCount(1), FRAMES);
  assert.equal(P.gridFrame(2, 1), 2);
});

test("шкала: деления секунд и конца совпадают с ходом ползунка 1…288", () => {
  const ticks = P.scaleTicks();
  assert.deepEqual(ticks.map((t) => t.frame), [1, 61, 121, 181, 241, 288]);
  assert.deepEqual(ticks.map((t) => t.label), ["0 с", "1 с", "2 с", "3 с", "4 с", "288"]);
  ticks.forEach((t) => assert.equal(t.at, (t.frame - 1) / (FRAMES - 1)));
  for (let i = 1; i < ticks.length; i += 1) assert.ok(ticks[i].at > ticks[i - 1].at);
  assert.equal(ticks[0].at, 0);
  assert.equal(ticks.at(-1).at, 1);
});

// ---------------------------------------------------------------- границы

test("границы: время, прогресс и кадр зажаты в [0; 4,8] и [1; 288]", () => {
  assert.equal(P.timeAtProgress(-1), 0);
  assert.equal(P.timeAtProgress(2), D);
  assert.equal(P.timeAtProgress(Number.NaN), 0);
  assert.equal(P.progressOf(-3), 0);
  assert.equal(P.progressOf(99), 1);
  assert.equal(P.clampTime(Number.POSITIVE_INFINITY), 0);
  assert.equal(P.frameAt(-5), 1);
  assert.equal(P.frameAt(99), FRAMES);
  assert.equal(P.frameAt(Number.NaN), 1);
  assert.equal(P.timeOf(0), 0);
  assert.equal(P.timeOf(10_000), (FRAMES - 1) / FPS);
  assert.equal(P.gridIndex(10_000, STEP), FRAMES / STEP - 1);
});

test("границы: перепрокрутка за краями трека не выводит за фильм", () => {
  const top = 120;
  const height = 5200;
  const view = 900;
  assert.equal(P.scrollProgress(-60, top, height, view), 0); // отскок iOS сверху
  assert.equal(P.scrollProgress(top + height, top, height, view), 1); // и снизу
  assert.equal(P.scrollProgress(500, top, view, view), 0); // трек не прокручивается
  for (let i = 0; i <= 1000; i += 1) {
    const p = i / 1000;
    const y = P.scrollYFor(p, top, height, view);
    assert.ok(Math.abs(P.scrollProgress(y, top, height, view) - p) < 1e-12);
  }
  assert.equal(P.scrollYFor(1.5, top, height, view), top + height - view);
});

test("границы: фильтр не проскакивает цель и края при любом шаге кадра", () => {
  const rnd = prng(SPEC.seed);
  const f = P.createFollower({ tau: P.SMOOTH_TAU, max: D });
  f.setTarget(99);
  assert.equal(f.target, D);
  f.setTarget(-3);
  assert.equal(f.target, 0);
  for (let round = 0; round < 200; round += 1) {
    const target = rnd() * 6 - 0.6;
    f.setTarget(target);
    const goal = f.target;
    let prev = f.value;
    for (let i = 0; i < 40; i += 1) {
      f.step(rnd() * 0.12);
      const v = f.value;
      assert.ok(v >= 0 && v <= D, `вне фильма: ${v}`);
      assert.ok((prev <= goal && v <= goal && v >= prev) || (prev >= goal && v >= goal && v <= prev), "проскок");
      prev = v;
    }
  }
  f.setTarget(2);
  f.step(10); // вкладка была скрыта
  assert.equal(f.value, 2);
  assert.ok(f.settled);
  const instant = P.createFollower({ tau: 0 }); // prefers-reduced-motion
  instant.setTarget(3.3);
  instant.step(0);
  assert.equal(instant.value, 3.3);
});

test("плавная остановка: замедление до точной цели за конечное время", () => {
  const f = P.createFollower({ tau: P.SMOOTH_TAU });
  f.setTarget(4);
  const speeds = [];
  let steps = 0;
  let prev = 0;
  while (!f.settled && steps < 600) {
    f.step(1 / 60);
    speeds.push(f.value - prev);
    prev = f.value;
    steps += 1;
  }
  assert.ok(f.settled && f.value === 4, `не остановился: ${f.value}`);
  assert.ok(steps > 20 && steps < 120, `шагов до остановки: ${steps}`);
  for (let i = 2; i < speeds.length - 1; i += 1) assert.ok(speeds[i] <= speeds[i - 1] + 1e-12, `разгон на шаге ${i}`);
});

// ---------------------------------------------------------------- смена направления

test("смена направления: фильтр разворачивается сразу и без отскока", () => {
  const f = P.createFollower({ tau: P.SMOOTH_TAU });
  f.setTarget(4);
  for (let i = 0; i < 12; i += 1) f.step(1 / 60);
  assert.equal(f.direction, 1);
  const turn = f.value;
  assert.ok(turn > 1 && turn < 4);
  f.setTarget(1);
  assert.equal(f.direction, -1);
  let prev = turn;
  while (!f.settled) {
    f.step(1 / 60);
    assert.ok(f.value < prev && f.value >= 1, `${prev} → ${f.value}`);
    prev = f.value;
  }
  assert.equal(f.value, 1);
  f.setTarget(1); // та же цель не меняет направление
  assert.equal(f.direction, -1);
});

test("смена направления: seek без дублей, побеждает последняя цель", () => {
  const media = new FakeMedia();
  const seek = P.createSeekScheduler(media, { step: STEP });
  const at = (frame) => P.frameMid(frame);
  assert.equal(seek.request(at(1)), "issued");
  for (let f = 3; f <= 41; f += 2) assert.equal(seek.request(at(f)), "queued"); // вперёд, пока ищется 1
  assert.ok(media.settle()); // показан 1 → сразу ищем последнюю цель
  for (let f = 39; f >= 11; f -= 2) seek.request(at(f)); // разворот назад, пока ищется 41
  assert.ok(media.settle());
  assert.ok(media.settle());
  assert.equal(media.settle(), false);
  const k = (frame) => P.gridIndex(frame, STEP);
  assert.deepEqual(seek.stats.history, [k(1), k(41), k(11)]);
  assert.equal(seek.stats.shown, k(11));
  for (let i = 0; i < 10; i += 1) assert.equal(seek.request(at(11)), "skipped");
  assert.equal(seek.request(at(12)), "skipped"); // кадр 12 в превью — тот же 11
  assert.equal(media.seeks.length, 3);
  // Возврат к кадру, который уже ищется, отменяет ожидающий seek.
  assert.equal(seek.request(at(21)), "issued");
  assert.equal(seek.request(at(25)), "queued");
  assert.equal(seek.request(at(21)), "skipped");
  media.settle();
  assert.equal(media.settle(), false);
  assert.equal(seek.stats.shown, k(21));
  // Каждое время seek внутри своего интервала превью, соседние запросы различны.
  media.seeks.forEach((s, i) => {
    assert.equal(Math.floor(s * (FPS / STEP)), seek.stats.history[i]);
    if (i) assert.notEqual(s, media.seeks[i - 1]);
  });
  seek.destroy();
});

test("смена направления: прокрутка туда и обратно с ответами носителя", () => {
  const media = new FakeMedia();
  const seek = P.createSeekScheduler(media, { step: STEP });
  const follower = P.createFollower({ tau: P.SMOOTH_TAU });
  const path = [];
  for (let i = 0; i <= 90; i += 1) path.push(D * (i / 90)); // вперёд
  for (let i = 90; i >= 30; i -= 1) path.push(D * (i / 90)); // назад
  const distinct = new Set();
  let frames = 0;
  for (const target of path) {
    follower.setTarget(target);
    follower.step(1 / 60);
    distinct.add(P.gridIndex(P.frameAt(follower.value), STEP));
    seek.request(follower.value);
    if (frames % 2 === 0) media.settle(); // носитель отвечает через кадр
    frames += 1;
  }
  while (!follower.settled) {
    follower.step(1 / 60);
    seek.request(follower.value);
    media.settle();
  }
  while (media.settle()) { /* добрать ожидающий */ }
  const history = seek.stats.history;
  assert.ok(seek.stats.issued <= distinct.size, `${seek.stats.issued} seek на ${distinct.size} кадров`);
  for (let i = 1; i < history.length; i += 1) assert.notEqual(history[i], history[i - 1]);
  assert.equal(seek.stats.shown, P.gridIndex(P.frameAt(follower.value), STEP));
  const turn = history.indexOf(Math.max(...history));
  assert.ok(turn > 0 && turn < history.length - 1, "разворот виден в истории");
  for (let i = 1; i <= turn; i += 1) assert.ok(history[i] > history[i - 1], "вперёд монотонно");
  for (let i = turn + 1; i < history.length; i += 1) assert.ok(history[i] < history[i - 1], "назад монотонно");
  seek.destroy();
});

test("границы: короткое видео — за его концом ровно один seek", () => {
  const media = new FakeMedia();
  const seek = P.createSeekScheduler(media, { step: STEP });
  seek.setDuration(3.0);
  assert.equal(seek.stats.last, 89);
  for (let f = 181; f <= FRAMES; f += 2) {
    seek.request(P.frameMid(f));
    media.settle();
  }
  assert.deepEqual(seek.stats.history, [89]);
  assert.ok(media.seeks[0] < 3.0);
});

// ---------------------------------------------------------------- GSAP ScrollTrigger на заглушках

function stubGsap() {
  const log = { plugins: [], tweens: [], updates: 0 };
  const catchUp = { completed: null, progress(v) { this.completed = v; return this; } };
  const ScrollTrigger = {
    update() { log.updates += 1; },
    getById: () => null,
  };
  const gsap = {
    registerPlugin(...plugins) { log.plugins.push(...plugins); },
    to(target, vars) {
      const st = {
        vars: vars.scrollTrigger, progress: 0, killed: false,
        kill() { this.killed = true; },
        getTween: () => catchUp,
      };
      const tween = {
        target, vars, scrollTrigger: st, killed: false,
        kill() { this.killed = true; },
        progress(p) { target.time = p * vars.time; if (vars.onUpdate) vars.onUpdate(); return this; },
      };
      log.tweens.push(tween);
      return tween;
    },
  };
  return { gsap, ScrollTrigger, catchUp, log };
}

test("GSAP: без модулей адаптер не создаётся — остаётся обычная прокрутка", () => {
  const { gsap, ScrollTrigger } = stubGsap();
  assert.equal(P.attachScrollTrigger({}), null);
  assert.equal(P.attachScrollTrigger({ gsap, trigger: {} }), null);
  assert.equal(P.attachScrollTrigger({ ScrollTrigger, trigger: {} }), null);
  assert.equal(P.attachScrollTrigger({ gsap, ScrollTrigger }), null); // нет трека
});

test("GSAP: ScrollTrigger ведёт прогресс через scrub, без pin, с разворотом и очисткой", () => {
  const { gsap, ScrollTrigger, catchUp, log } = stubGsap();
  const track = { id: "track" };
  const seen = [];
  const a = P.attachScrollTrigger({ gsap, ScrollTrigger, trigger: track, onTime: (t, d) => seen.push([t, d]) });
  assert.ok(a);
  assert.deepEqual(log.plugins, [ScrollTrigger]);
  const [tween] = log.tweens;
  assert.equal(tween.vars.time, D);
  assert.equal(tween.vars.ease, "none");
  const st = tween.vars.scrollTrigger;
  assert.equal(st.trigger, track);
  assert.equal(st.start, "top top");
  assert.equal(st.end, "bottom bottom");
  assert.equal(st.scrub, P.SCRUB_SECONDS);
  assert.equal(st.id, "motion-11-player");
  assert.equal(st.pin, undefined);
  tween.progress(0.5);
  st.onUpdate({ direction: -1 });
  tween.progress(0.25);
  assert.deepEqual(seen, [[D * 0.5, 1], [D * 0.25, -1]]);
  a.hold(true); // воспроизведение: прокрутка синхронизируется, но время не ведёт
  tween.progress(0.9);
  assert.equal(seen.length, 2);
  tween.scrollTrigger.progress = 0.75;
  const settled = a.settle();
  assert.equal(log.updates, 1);
  assert.equal(catchUp.completed, 1);
  assert.equal(settled, D * 0.75);
  assert.equal(a.held, false);
  a.destroy();
  assert.ok(tween.killed && tween.scrollTrigger.killed);
});

test("GSAP: при уменьшении движения scrub без задержки", () => {
  const { gsap, ScrollTrigger, log } = stubGsap();
  P.attachScrollTrigger({ gsap, ScrollTrigger, trigger: {}, reducedMotion: true });
  assert.equal(log.tweens[0].vars.scrollTrigger.scrub, true);
});

// ---------------------------------------------------------------- Three.js на заглушках

function stubThree({ broken = false } = {}) {
  const log = { renderers: [], materials: [], disposed: [] };
  class WebGLRenderer {
    constructor(opts) {
      if (broken) throw new Error("WebGL недоступен");
      Object.assign(this, { opts, loop: null, renders: 0 });
      log.renderers.push(this);
    }
    setPixelRatio(r) { this.ratio = r; }
    setClearColor(color, alpha) { this.clear = [color, alpha]; }
    setSize(w, h, style) { this.size = [w, h, style]; }
    setAnimationLoop(fn) { this.loop = fn; }
    render() { this.renders += 1; }
    dispose() { log.disposed.push("renderer"); }
  }
  class Scene { constructor() { this.children = []; } add(o) { this.children.push(o); } remove(o) { this.children = this.children.filter((c) => c !== o); } }
  class Camera {}
  class PlaneGeometry { constructor(w, h) { this.size = [w, h]; } dispose() { log.disposed.push("geometry"); } }
  class ShaderMaterial { constructor(p) { Object.assign(this, p); log.materials.push(this); } dispose() { log.disposed.push("material"); } }
  class Mesh { constructor(geometry, material) { Object.assign(this, { geometry, material }); } }
  class Vector2 { constructor(x, y) { this.set(x, y); } set(x, y) { this.x = x; this.y = y; return this; } }
  class Color { constructor(hex) { this.hex = hex; } }
  return { THREE: { WebGLRenderer, Scene, Camera, PlaneGeometry, ShaderMaterial, Mesh, Vector2, Color }, log };
}

test("Three.js: снег не создаётся без модуля, без WebGL и при уменьшении движения", () => {
  assert.equal(P.createSnowLayer({ canvas: {} }), null);
  assert.equal(P.createSnowLayer({ THREE: stubThree().THREE, canvas: {}, reducedMotion: true }), null);
  assert.equal(P.createSnowLayer({ THREE: stubThree({ broken: true }).THREE, canvas: {} }), null);
});

test("Three.js: один прозрачный квад, ограничение плотности пикселей, цикл только на паузе", () => {
  const { THREE, log } = stubThree();
  const canvas = {};
  const snow = P.createSnowLayer({ THREE, canvas, pixelRatio: 3 });
  const [renderer] = log.renderers;
  assert.equal(renderer.opts.canvas, canvas);
  assert.equal(renderer.opts.alpha, true);
  assert.equal(renderer.opts.antialias, false);
  assert.equal(renderer.opts.powerPreference, "low-power");
  assert.equal(renderer.ratio, 1.5);
  assert.deepEqual(renderer.clear, [0, 0]);
  const [material] = log.materials;
  assert.equal(material.transparent, true);
  assert.equal(material.depthWrite, false);
  assert.equal(material.depthTest, false);
  assert.equal(material.glslVersion, undefined); // нужны include с gl_FragColor
  assert.deepEqual(Object.keys(material.uniforms).sort(), [...P.SNOW.uniforms].sort());
  assert.ok(material.uniforms.uColor.value instanceof THREE.Color);
  assert.equal(material.uniforms.uSeed.value, SPEC.seed % 1000);
  snow.resize(800, 450);
  assert.deepEqual(renderer.size, [800, 450, false]);
  assert.deepEqual([material.uniforms.uResolution.value.x, material.uniforms.uResolution.value.y], [1200, 675]);
  assert.equal(renderer.loop, null, "без паузы цикл не запущен");

  snow.setActive(true);
  assert.equal(typeof renderer.loop, "function");
  let now = 1000;
  const run = (n) => { for (let i = 0; i < n && renderer.loop; i += 1) { renderer.loop(now); now += 1000 / 60; } };
  snow.setWind(-1);
  run(60);
  const u = material.uniforms;
  assert.equal(u.uOpacity.value, 1, "проявился за 0,8 с");
  assert.ok(Math.abs(u.uTime.value - 59 / 60) < 1e-9);
  assert.ok(u.uDrift.value < 0, "ветер по направлению прокрутки");
  snow.setActive(false);
  run(30);
  assert.equal(u.uOpacity.value, 0);
  assert.equal(renderer.loop, null, "после затухания цикл остановлен");
  const renders = renderer.renders;
  run(10);
  assert.equal(renderer.renders, renders);
  snow.destroy();
  assert.deepEqual(log.disposed.sort(), ["geometry", "material", "renderer"]);
});

// ---------------------------------------------------------------- GLSL и автономность

const glslCode = (src) => src.replace(/\/\/.*$/gm, "").replace(/#include <\w+>/g, "");

test("GLSL: правила shader-art-coding и threejs-shaders", () => {
  const { vertex, fragment } = P.SNOW_SHADER;
  const lines = fragment.trim().split("\n").map((l) => l.trim());
  assert.deepEqual(lines.slice(-3), ["#include <tonemapping_fragment>", "#include <colorspace_fragment>", "}"]);
  for (const src of [vertex, fragment]) {
    const code = glslCode(src);
    assert.doesNotMatch(src, /#version|precision\s|texture2D|gl_FragData/);
    assert.doesNotMatch(code, /\b(dFdx|dFdy|fwidth)\b/, "без производных");
    assert.doesNotMatch(code, /fract\s*\(\s*sin/, "без синус-хеша");
    const ints = code.match(/(?<![\w.])\d+(?![\w.])/g);
    assert.equal(ints, null, `целые литералы: ${ints}`);
  }
  for (const name of ["hash12", "hash22"]) {
    const body = fragment.slice(fragment.indexOf(`${name}(vec2 p)`), fragment.indexOf("}", fragment.indexOf(`${name}(vec2 p)`)));
    assert.doesNotMatch(body, /\bsin\s*\(/, `${name} без sin`);
  }
  const uniforms = [...fragment.matchAll(/uniform\s+\w+\s+(\w+)/g)].map((m) => m[1]);
  assert.deepEqual(uniforms.sort(), [...P.SNOW.uniforms].sort());
  for (const reserved of ["position", "normal", "uv", "modelViewMatrix", "cameraPosition"]) {
    assert.ok(!uniforms.includes(reserved));
  }
  assert.match(fragment, /1\.0 - smoothstep\(r - soft, r \+ soft,/, "спад через 1.0 - smoothstep с растущими краями");
});

test("автономность: нет внешних адресов, CDN и автозвука", () => {
  for (const name of ["index.html", "player.mjs", "style.css"]) {
    const text = readFileSync(path.join(HERE, name), "utf8");
    assert.doesNotMatch(text, /https?:\/\/|\/\/cdn/i, `${name}: внешний адрес`);
    assert.doesNotMatch(text, /\bautoplay\b/i, `${name}: автозапуск`);
    if (!name.endsWith(".mjs")) assert.doesNotMatch(text, /@import|url\(/i, `${name}: внешний ресурс CSS`);
  }
  const html = readFileSync(path.join(HERE, "index.html"), "utf8");
  assert.match(html, /Content-Security-Policy" content="default-src 'self' file:;/);
  assert.match(html, /<video[^>]*\bmuted\b/);
  assert.match(html, /<script src="player\.mjs" defer><\/script>/);
  const files = ["README.md", "NOTES.md", "index.html", "player.mjs", "style.css", "test.mjs"];
  assert.ok(files.slice(2).every((f) => existsSync(path.join(HERE, f))));
});

test("модули: только тот же сервер, без CDN и file://", async () => {
  const page = "http://127.0.0.1:8000/units/11-player/index.html";
  assert.equal(P.resolveLocalModuleUrl("../../build/vendor.mjs", page), "http://127.0.0.1:8000/build/vendor.mjs");
  for (const bad of ["https://cdn.example.com/gsap.mjs", "//cdn.example.com/three.mjs", "data:text/javascript,1",
    "http://127.0.0.1:9000/x.mjs"]) {
    assert.throws(() => P.resolveLocalModuleUrl(bad, page), /сервер/, bad);
  }
  assert.throws(() => P.resolveLocalModuleUrl("./x.mjs", "file:///project/units/11-player/index.html"), /локального сервера/);
  const gsap = { to() {} };
  const ScrollTrigger = {};
  const THREE = { WebGLRenderer() {} };
  const named = await P.loadLocalModules("./v.mjs", page, async (href) => {
    assert.equal(href, "http://127.0.0.1:8000/units/11-player/v.mjs");
    return { gsap, ScrollTrigger, THREE };
  });
  assert.deepEqual(named, { gsap, ScrollTrigger, THREE });
  const viaDefault = await P.loadLocalModules("./v.mjs", page, async () => ({ default: { gsap } }));
  assert.deepEqual(viaDefault, { gsap, ScrollTrigger: undefined, THREE: undefined });
});

// ---------------------------------------------------------------- Chromium (MOTION_BROWSER=1)
// Локальный сервер на 127.0.0.1 отдаёт только файлы репозитория. Синтетическое видео
// создаётся ffmpeg во временной папке ОС и удаляется после проверки; в build/ ничего не пишется.

const BROWSER = process.env.MOTION_BROWSER === "1";
const BROWSER_SKIP = BROWSER ? false : "включается MOTION_BROWSER=1 (нужны Playwright и Chromium)";
const VIEWPORTS = [{ name: "узкое", width: 390, height: 844 }, { name: "широкое", width: 1600, height: 900 }];
const TYPES = { ".html": "text/html; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8", ".json": "application/json", ".mp4": "video/mp4" };

function serve(root, routes) {
  const server = http.createServer((req, res) => {
    const { pathname } = new URL(req.url, "http://127.0.0.1");
    if (pathname === "/__stubs__/modules.mjs") {
      res.writeHead(200, { "content-type": TYPES[".mjs"] });
      res.end(STUB_MODULES);
      return;
    }
    const file = routes.has(pathname) ? routes.get(pathname) : path.join(root, decodeURIComponent(pathname));
    let size = -1;
    try { if (file && (routes.has(pathname) || file.startsWith(root + path.sep))) size = statSync(file).isFile() ? statSync(file).size : -1; } catch { size = -1; }
    if (size < 0) { res.writeHead(404); res.end(); return; }
    const head = { "content-type": TYPES[path.extname(file)] || "application/octet-stream", "accept-ranges": "bytes" };
    const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || "");
    let start = 0;
    let end = size - 1;
    if (range) {
      start = range[1] ? Number(range[1]) : Math.max(0, size - Number(range[2]));
      end = range[1] && range[2] ? Math.min(Number(range[2]), size - 1) : size - 1;
      res.writeHead(206, { ...head, "content-range": `bytes ${start}-${end}/${size}`, "content-length": end - start + 1 });
    } else {
      res.writeHead(200, { ...head, "content-length": size });
    }
    createReadStream(file, { start, end }).pipe(res);
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
}

// Заглушки GSAP, ScrollTrigger и Three.js для страницы: отдаются тестовым сервером по адресу
// /__stubs__/modules.mjs, которого нет в репозитории. Реальные библиотеки здесь не нужны.
const STUB_MODULES = `
export const calls = [];
window.__stubCalls = calls;
const triggers = [];
export const ScrollTrigger = {
  update() { calls.push(["update"]); triggers.forEach((t) => t.read()); },
  getById: (id) => triggers.find((t) => t.vars.id === id) || null,
};
function createTrigger(vars, animation) {
  const t = {
    vars, progress: 0, direction: 1, killed: false,
    read() {
      const el = vars.trigger;
      const top = el.getBoundingClientRect().top + scrollY;
      const p = Math.min(1, Math.max(0, (scrollY - top) / (el.offsetHeight - innerHeight)));
      if (p !== t.progress) t.direction = p > t.progress ? 1 : -1;
      t.progress = p;
    },
    getTween: () => null,
    kill() { t.killed = true; removeEventListener("scroll", onScroll); calls.push(["kill"]); },
  };
  const onScroll = () => { t.read(); if (vars.onUpdate) vars.onUpdate(t); animation.progress(t.progress); };
  addEventListener("scroll", onScroll, { passive: true });
  triggers.push(t);
  return t;
}
export const gsap = {
  registerPlugin: (...p) => calls.push(["registerPlugin", p.length]),
  to(target, vars) {
    calls.push(["to", vars.ease, vars.scrollTrigger.scrub, vars.scrollTrigger.start, vars.scrollTrigger.end]);
    const tween = { kill() { calls.push(["tween.kill"]); }, progress(p) { target.time = p * vars.time; if (vars.onUpdate) vars.onUpdate(); return tween; } };
    tween.scrollTrigger = createTrigger(vars.scrollTrigger, tween);
    return tween;
  },
};
class WebGLRenderer {
  constructor(opts) { this.opts = opts; this.loop = null; this.frames = 0; window.__renderer = this; }
  setPixelRatio(r) { this.ratio = r; }
  setClearColor() {}
  setSize(w, h) { this.size = [w, h]; }
  setAnimationLoop(fn) {
    this.loop = fn;
    const tick = (now) => { if (this.loop !== fn || !fn) return; fn(now); requestAnimationFrame(tick); };
    if (fn) requestAnimationFrame(tick);
  }
  render() { this.frames += 1; }
  dispose() { this.disposed = true; }
}
class Scene { add() {} remove() {} }
class Camera {}
class PlaneGeometry { dispose() {} }
class ShaderMaterial { constructor(p) { Object.assign(this, p); window.__material = this; } dispose() {} }
class Mesh {}
class Vector2 { constructor(x, y) { this.set(x, y); } set(x, y) { this.x = x; this.y = y; return this; } }
class Color { constructor(hex) { this.hex = hex; } }
export const THREE = { WebGLRenderer, Scene, Camera, PlaneGeometry, ShaderMaterial, Mesh, Vector2, Color };
`;

function makeVideo(dir) {
  const out = path.join(dir, "preview.mp4");
  const run = spawnSync("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
    "-t", "4.8", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "15", "-c:a", "aac", "-shortest",
    "-movflags", "+faststart", out], { encoding: "utf8" });
  return run.status === 0 ? out : null;
}

const player = (page, expr) => page.evaluate(`document.querySelector(".player").__motionPlayer.${expr}`);
const snap = (page) => player(page, "snapshot");
const settled = (page, timeout = 6000) => page.waitForFunction(() => {
  const s = document.querySelector(".player").__motionPlayer?.snapshot;
  return s && s.mode !== "loading" && !s.playing && !s.stopping && s.time === s.target && (!s.seeks || s.seeks.inFlight < 0);
}, null, { timeout });
/** Прокрутить к середине кадра (границы кадров зависят от округления прокрутки до пикселя)
 *  и дождаться, пока плеер примет позицию и остановится. */
async function scrollToFrame(page, frame) {
  await page.evaluate((p) => {
    const track = document.querySelector('[data-role="track"]');
    const top = track.getBoundingClientRect().top + window.scrollY;
    window.scrollTo(0, top + p * (track.offsetHeight - window.innerHeight));
  }, P.frameMid(frame) / D);
  await page.waitForFunction((f) => document.querySelector(".player").__motionPlayer.snapshot.intentFrame === f, frame);
  await settled(page);
}

async function openPage(browser, url, viewport, options = {}) {
  const context = await browser.newContext({ viewport, ...options });
  const page = await context.newPage();
  const problems = [];
  page.on("pageerror", (e) => problems.push(`pageerror: ${e.message}`));
  page.on("console", (m) => {
    if (m.type() === "error" && !/status of 404/.test(m.text())) problems.push(`console: ${m.text()}`);
  });
  await page.addInitScript(() => {
    window.__csp = [];
    window.__seeking = [];
    document.addEventListener("securitypolicyviolation", (e) => window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`));
    document.addEventListener("seeking", (e) => window.__seeking.push(e.target.currentTime), true);
  });
  await page.goto(url);
  await page.waitForFunction(() => document.querySelector(".player")?.dataset.ready === "true");
  return { context, page, problems };
}

async function layout(page) {
  return page.evaluate(() => {
    const box = (sel) => {
      const r = document.querySelector(sel).getBoundingClientRect();
      return { left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height };
    };
    return {
      overflow: document.documentElement.scrollWidth - window.innerWidth,
      vw: window.innerWidth, vh: window.innerHeight,
      frame: box(".frame"), play: box(".play"), slider: box(".slider"), readout: box(".readout"), file: box(".file span"),
    };
  });
}

const inside = (b, l) => b.left >= -0.5 && b.top >= -0.5 && b.right <= l.vw + 0.5 && b.bottom <= l.vh + 0.5 && b.width > 0;

test("браузер: тест времени, прокрутка в обе стороны, клавиатура и звук по нажатию", { skip: BROWSER_SKIP, timeout: 120_000 }, async (t) => {
  let playwright;
  try { playwright = createRequire(import.meta.url)("playwright"); } catch (e) { t.skip(`Playwright недоступен: ${e.message}`); return; }
  const routes = new Map([["/build/preview.mp4", null]]);
  const server = await serve(ROOT, routes);
  const base = `http://127.0.0.1:${server.address().port}/units/11-player/index.html`;
  const browser = await playwright.chromium.launch();
  try {
    for (const vp of VIEWPORTS) {
      await t.test(`${vp.name} окно ${vp.width}×${vp.height}`, async () => {
        const { context, page, problems } = await openPage(browser, base, vp);
        await page.waitForFunction(() => document.querySelector(".player").dataset.mode === "test");
        const l = await layout(page);
        assert.ok(l.overflow <= 0, `горизонтальное переполнение ${l.overflow}px`);
        for (const key of ["frame", "play", "slider", "readout", "file"]) assert.ok(inside(l[key], l), `${key} вне окна`);
        assert.ok(Math.abs(l.frame.width / l.frame.height - 16 / 9) < 0.01, "кадр 16:9");
        assert.ok(l.play.height >= 44 && l.slider.height >= 44, "цели касания не меньше 44px");
        t.diagnostic(`${vp.name}: кадр ${Math.round(l.frame.width)}×${Math.round(l.frame.height)}, переполнение ${l.overflow}px`);

        await scrollToFrame(page, 145);
        let s = await snap(page);
        assert.equal(s.frame, 145);
        assert.equal(s.direction, "forward");
        await scrollToFrame(page, 73);
        s = await snap(page);
        assert.equal(s.frame, 73);
        assert.equal(s.direction, "backward");

        await page.locator("body").focus();
        await page.keyboard.press("ArrowRight");
        assert.equal((await snap(page)).intentFrame, 75);
        await page.keyboard.press("Shift+ArrowRight");
        assert.equal((await snap(page)).intentFrame, 135);
        await page.keyboard.press("ArrowLeft");
        await settled(page);
        s = await snap(page);
        assert.equal(s.intentFrame, 133);
        assert.equal(s.frame, 133);
        await page.locator(".slider").focus();
        await page.keyboard.press("End");
        await settled(page);
        assert.equal((await snap(page)).frame, 287);
        await page.keyboard.press("Home");
        await settled(page);
        assert.equal((await snap(page)).frame, 1);

        await page.locator(".play").click();
        await page.waitForTimeout(1000);
        s = await snap(page);
        assert.ok(s.playing, "воспроизведение идёт");
        assert.ok(s.frame >= 41 && s.frame <= 101, `за 1 с пройдено до кадра ${s.frame}`);
        assert.equal(await page.locator(".play").textContent(), "Пауза");
        assert.equal(await page.evaluate(() => document.querySelector(".player").dataset.playing), "true");
        await page.locator(".play").click();
        await settled(page);
        s = await snap(page);
        assert.ok(!s.playing && Math.abs(s.intentFrame - s.frame) <= 2, "прокрутка стоит на кадре паузы");
        await page.locator(".play").click();
        await page.waitForTimeout(300);
        await page.mouse.move(vp.width / 2, vp.height / 3);
        await page.mouse.wheel(0, 240);
        await page.waitForFunction(() => !document.querySelector(".player").__motionPlayer.snapshot.playing);
        await settled(page);
        await player(page, "goToFrame(271)");
        await settled(page);
        await page.locator(".play").click();
        await page.waitForFunction(() => !document.querySelector(".player").__motionPlayer.snapshot.playing, null, { timeout: 3000 });
        await settled(page);
        assert.equal((await snap(page)).frame, FRAMES, "остановка на последнем кадре");
        assert.deepEqual(await page.evaluate(() => window.__csp), []);
        assert.deepEqual(problems, []);
        await context.close();
      });
    }

    await t.test("сенсор: свайпы прокручивают в обе стороны, касание кадра — пуск и пауза", async () => {
      const { context, page, problems } = await openPage(browser, base, VIEWPORTS[0], { hasTouch: true, isMobile: true });
      await page.waitForFunction(() => document.querySelector(".player").dataset.mode === "test");
      const cdp = await context.newCDPSession(page);
      const drag = async (x, from, to) => {
        await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x, y: from }] });
        for (let i = 1; i <= 12; i += 1) {
          await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x, y: from + ((to - from) * i) / 12 }] });
          await page.waitForTimeout(16);
        }
        await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
      };
      await drag(195, 700, 200); // палец вверх — страница вниз — фильм вперёд
      await settled(page);
      const forward = await snap(page);
      assert.ok(forward.frame > 20 && forward.direction === "forward" && !forward.playing, JSON.stringify(forward));
      await drag(195, 300, 550);
      await settled(page);
      const back = await snap(page);
      assert.ok(back.frame < forward.frame && back.direction === "backward" && !back.playing, JSON.stringify(back));
      const box = await page.locator(".frame").boundingBox();
      await page.touchscreen.tap(box.x + box.width / 2, box.y + box.height / 2);
      await page.waitForFunction(() => document.querySelector(".player").__motionPlayer.snapshot.playing);
      await page.waitForTimeout(250);
      await page.touchscreen.tap(box.x + box.width / 2, box.y + box.height / 2);
      await settled(page);
      t.diagnostic(`сенсор: свайп вверх → кадр ${forward.frame}, свайп вниз → кадр ${back.frame}, после касаний кадр ${(await snap(page)).frame}`);
      assert.deepEqual(problems, []);
      await context.close();
    });

    await t.test("уменьшение движения: без сглаживания и без снега", async () => {
      const { context, page, problems } = await openPage(browser, base, VIEWPORTS[1], { reducedMotion: "reduce" });
      await page.waitForFunction(() => document.querySelector(".player").dataset.mode === "test");
      await scrollToFrame(page, 145);
      const s = await snap(page);
      assert.equal(s.reducedMotion, true);
      assert.equal(s.time, s.target);
      assert.match(await page.locator('[data-role="engine"]').textContent(), /без сглаживания/);
      assert.deepEqual(problems, []);
      await context.close();
    });

    const dir = mkdtempSync(path.join(os.tmpdir(), "motion-11-"));
    try {
      const video = spawnSync("ffmpeg", ["-version"]).status === 0 ? makeVideo(dir) : null;
      await t.test("видео: seek без дублей при прокрутке туда и обратно, звук по нажатию", { skip: !video && "ffmpeg недоступен" }, async () => {
        routes.set("/build/preview.mp4", video);
        const { context, page, problems } = await openPage(browser, base, VIEWPORTS[1]);
        await page.waitForFunction(() => document.querySelector(".player").dataset.mode === "video");
        await settled(page);
        await page.mouse.move(800, 300);
        for (let i = 0; i < 70; i += 1) { await page.mouse.wheel(0, 45); await page.waitForTimeout(16); }
        for (let i = 0; i < 35; i += 1) { await page.mouse.wheel(0, -45); await page.waitForTimeout(16); }
        await settled(page);
        let s = await snap(page);
        const seeking = await page.evaluate(() => window.__seeking.slice());
        const history = s.seeks.history;
        assert.equal(seeking.length, s.seeks.issued, "все seek идут через очередь");
        for (let i = 1; i < history.length; i += 1) assert.notEqual(history[i], history[i - 1], "соседние seek различны");
        // Один разворот: строго вперёд до вершины и строго назад после неё, без повторных позиций.
        const turn = history.indexOf(Math.max(...history));
        assert.ok(turn > 0 && turn < history.length - 1, "был разворот назад");
        for (let i = 1; i <= turn; i += 1) assert.ok(history[i] > history[i - 1], `вперёд: ${history[i - 1]} → ${history[i]}`);
        for (let i = turn + 1; i < history.length; i += 1) assert.ok(history[i] < history[i - 1], `назад: ${history[i - 1]} → ${history[i]}`);
        assert.ok(s.seeks.issued <= 2 * (FRAMES / STEP), `${s.seeks.issued} seek`);
        t.diagnostic(`видео: seek ${s.seeks.issued}, пропущено запросов ${s.seeks.skipped}, событий seeking ${seeking.length}, вершина ${history[turn]}, конец ${history.at(-1)}`);
        assert.equal(history.at(-1), P.gridIndex(s.frame, STEP));
        const shownAt = await page.evaluate(() => document.querySelector("video").currentTime);
        assert.equal(Math.floor(shownAt * (FPS / STEP)), P.gridIndex(s.frame, STEP));

        await page.locator(".play").click();
        await page.waitForTimeout(700);
        const playing = await page.evaluate(() => { const v = document.querySelector("video"); return { paused: v.paused, muted: v.muted, t: v.currentTime }; });
        assert.equal(playing.paused, false);
        assert.equal(playing.muted, false, "звук включён по нажатию");
        assert.ok(playing.t > shownAt + 0.3, "время идёт");
        await page.locator(".play").click();
        await settled(page);
        const paused = await page.evaluate(() => { const v = document.querySelector("video"); return { paused: v.paused, volume: v.volume }; });
        assert.deepEqual(paused, { paused: true, volume: 1 });
        s = await snap(page);
        assert.ok(Math.abs(s.intentFrame - s.frame) <= 2);
        assert.deepEqual(await page.evaluate(() => window.__csp), []);
        assert.deepEqual(problems, []);
        await context.close();
        routes.set("/build/preview.mp4", null);
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }

    await t.test("file://: страница работает без сервера", async () => {
      const url = pathToFileURL(path.join(HERE, "index.html")).href;
      const { context, page, problems } = await openPage(browser, url, VIEWPORTS[1]);
      await page.waitForFunction(() => ["test", "video"].includes(document.querySelector(".player").dataset.mode));
      await scrollToFrame(page, 217);
      assert.equal((await snap(page)).frame, 217);
      assert.deepEqual(await page.evaluate(() => window.__csp), []);
      assert.deepEqual(problems.filter((p) => !/ERR_FILE_NOT_FOUND/.test(p)), []);
      await context.close();
    });

    await t.test("плагины на заглушках через ?modules=: GSAP ведёт время, снег только на паузе", async () => {
      const { context, page, problems } = await openPage(browser, `${base}?modules=/__stubs__/modules.mjs`, VIEWPORTS[1]);
      await page.waitForFunction(() => document.querySelector(".player").dataset.mode === "test");
      assert.equal(await page.evaluate(() => document.querySelector(".player").dataset.engine), "gsap");
      assert.equal(await page.evaluate(() => document.querySelector(".player").dataset.snow), "three");
      assert.match(await page.locator('[data-role="engine"]').textContent(), /GSAP ScrollTrigger.*снег на паузе: Three\.js/);
      const calls = await page.evaluate(() => window.__stubCalls.slice());
      assert.deepEqual(calls.slice(0, 2), [["registerPlugin", 1], ["to", "none", P.SCRUB_SECONDS, "top top", "bottom bottom"]]);
      await scrollToFrame(page, 145);
      await scrollToFrame(page, 101);
      let s = await snap(page);
      assert.equal(s.engine, "gsap");
      assert.equal(s.frame, 101);
      assert.equal(s.direction, "backward");
      await page.waitForFunction(() => document.querySelector(".player").__motionPlayer.snapshot.snow?.running);
      s = await snap(page);
      assert.ok(s.snow.active, "снег на паузе");
      const material = await page.evaluate(() => ({ transparent: window.__material.transparent, ratio: window.__renderer.ratio,
        opacity: window.__material.uniforms.uOpacity.value }));
      assert.equal(material.transparent, true);
      assert.ok(material.ratio <= 1.5);
      await page.locator(".play").click();
      s = await snap(page);
      assert.ok(s.playing && !s.snow.active, "при воспроизведении снег гаснет");
      await page.waitForTimeout(400);
      await page.locator(".play").click();
      await settled(page);
      s = await snap(page);
      assert.ok(Math.abs(s.intentFrame - s.frame) <= 2, `после паузы прокрутка и время совпадают: ${s.intentFrame} / ${s.frame}`);
      assert.ok((await page.evaluate(() => window.__stubCalls.filter((c) => c[0] === "update").length)) >= 1, "settle вызвал ScrollTrigger.update");
      await player(page, "destroy()");
      assert.deepEqual((await page.evaluate(() => window.__stubCalls.slice(-2))).map((c) => c[0]), ["kill", "tween.kill"]);
      assert.equal(await page.evaluate(() => window.__renderer.disposed), true);
      assert.deepEqual(await page.evaluate(() => window.__csp), []);
      assert.deepEqual(problems, []);
      await context.close();

      const cdn = await openPage(browser, `${base}?modules=https://cdn.example.com/gsap.mjs`, VIEWPORTS[1]);
      assert.equal(await cdn.page.evaluate(() => document.querySelector(".player").dataset.engine), "native");
      assert.match(await cdn.page.locator('[data-role="engine"]').textContent(), /модули не подключены: разрешены только модули с того же сервера/);
      await cdn.context.close();
    });

    await t.test("GLSL снега компилируется в WebGL2 с префиксом ShaderMaterial", async () => {
      const context = await browser.newContext();
      const page = await context.newPage();
      const result = await page.evaluate(compileSnow, { ...P.SNOW_SHADER });
      await context.close();
      assert.ok(result.ok, JSON.stringify(result));
      assert.ok(result.coverage > 0.003 && result.coverage < 0.2, `покрытие ${result.coverage}`);
      assert.ok(result.changed > 0.001, "кадр меняется во времени");
      assert.ok(result.fall >= 1 && result.fall <= 12, `смещение вниз ${result.fall}px за 0,1 с`);
      assert.equal(result.glError, 0);
      t.diagnostic(`GLSL: покрытие ${(result.coverage * 100).toFixed(2)}%, изменилось ${(result.changed * 100).toFixed(2)}%, сдвиг вниз ${result.fall}px за 0,1 с`);
    });
  } finally {
    await browser.close();
    server.close();
  }
});

/** Исполняется в странице: GLSL ES 3.00 с тем же окружением, что даёт ShaderMaterial без glslVersion. */
function compileSnow({ vertex, fragment }) {
  const W = 640;
  const H = 360;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const gl = canvas.getContext("webgl2", { premultipliedAlpha: false, preserveDrawingBuffer: true });
  if (!gl) return { ok: false, error: "нет WebGL2" };
  const common = ["#version 300 es", "precision highp float;", "precision highp int;"];
  const vPrefix = [...common, "#define attribute in", "#define varying out", "#define texture2D texture",
    "uniform mat4 modelMatrix;", "uniform mat4 modelViewMatrix;", "uniform mat4 projectionMatrix;",
    "uniform mat4 viewMatrix;", "uniform mat3 normalMatrix;", "uniform vec3 cameraPosition;", "uniform bool isOrthographic;",
    "in vec3 position;", "in vec3 normal;", "in vec2 uv;", ""].join("\n");
  const fPrefix = [...common, "#define varying in", "layout(location = 0) out highp vec4 pc_fragColor;",
    "#define gl_FragColor pc_fragColor", "#define texture2D texture", "uniform mat4 viewMatrix;",
    "uniform vec3 cameraPosition;", "uniform bool isOrthographic;",
    "vec4 sRGBTransferOETF( in vec4 value ) { return vec4( mix( pow( value.rgb, vec3( 0.41666 ) ) * 1.055 - vec3( 0.055 ), value.rgb * 12.92, vec3( lessThanEqual( value.rgb, vec3( 0.0031308 ) ) ) ), value.a ); }",
    "vec4 linearToOutputTexel( vec4 value ) { return sRGBTransferOETF( value ); }", ""].join("\n");
  const frag = fragment
    .replace("#include <tonemapping_fragment>", "#if defined( TONE_MAPPING )\n#endif")
    .replace("#include <colorspace_fragment>", "gl_FragColor = linearToOutputTexel( gl_FragColor );");
  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    return { sh, ok: gl.getShaderParameter(sh, gl.COMPILE_STATUS), log: gl.getShaderInfoLog(sh) };
  };
  const vs = compile(gl.VERTEX_SHADER, vPrefix + vertex);
  const fs = compile(gl.FRAGMENT_SHADER, fPrefix + frag);
  if (!vs.ok || !fs.ok) return { ok: false, vertexLog: vs.log, fragmentLog: fs.log };
  const prog = gl.createProgram();
  gl.attachShader(prog, vs.sh);
  gl.attachShader(prog, fs.sh);
  gl.bindAttribLocation(prog, 0, "position");
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return { ok: false, linkLog: gl.getProgramInfoLog(prog) };
  gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 0, 1, -1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1, 1, 0]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const set = (name, fn, ...v) => { const loc = gl.getUniformLocation(prog, name); if (loc) gl[fn](loc, ...v); };
  const draw = (time) => {
    set("uTime", "uniform1f", time);
    set("uDrift", "uniform1f", 0.3);
    set("uOpacity", "uniform1f", 1);
    set("uSeed", "uniform1f", 729);
    set("uResolution", "uniform2f", W, H);
    set("uColor", "uniform3f", 0.888, 0.922, 1);
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    const px = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return px;
  };
  const a = draw(3.7);
  const b = draw(3.8);
  let covered = 0;
  let changed = 0;
  const rowsA = new Float64Array(H);
  const rowsB = new Float64Array(H);
  for (let i = 3, n = 0; i < a.length; i += 4, n += 1) {
    if (a[i] > 8) covered += 1;
    if (a[i] !== b[i]) changed += 1;
    rowsA[Math.floor(n / W)] += a[i];
    rowsB[Math.floor(n / W)] += b[i];
  }
  // b(y) ≈ a(y + d): при падении вниз в координатах GL d > 0.
  let fall = 0;
  let best = -Infinity;
  for (let d = -12; d <= 12; d += 1) {
    let score = 0;
    for (let y = 12; y < H - 12; y += 1) score += rowsA[y + d] * rowsB[y];
    if (score > best) { best = score; fall = d; }
  }
  return { ok: true, coverage: covered / (W * H), changed: changed / (W * H), fall, glError: gl.getError() };
}
