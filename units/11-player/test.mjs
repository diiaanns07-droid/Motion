// Motion · 11 · проверки плеера: node --test units/11-player/test.mjs
// Без внешних пакетов. Проверка в Chromium включается отдельно: MOTION_BROWSER=1.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync, existsSync, statSync, createReadStream, mkdtempSync, rmSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";
import http from "node:http";
import os from "node:os";
import zlib from "node:zlib";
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
    forceContextLoss() { log.disposed.push("context"); }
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
  assert.deepEqual(log.disposed.sort(), ["context", "geometry", "material", "renderer"], "GPU освобождён");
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
  assert.doesNotMatch(html, /\sstyle="|<style[\s>]/, "стили только из style.css: CSP style-src 'self'");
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


// ================================================================ раунд 2: модульные проверки

const CONT = SPEC.continuity || null; // старая база без continuity: работает резерв SHOT

function python(code, args = []) {
  for (const exe of ["python3", "python"]) {
    const run = spawnSync(exe, ["-c", code, ...args], { encoding: "utf8", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } });
    if (!run.error) return run;
  }
  return null;
}

test("раунд 2 · контракт: шар и точки интереса совпадают со spec.continuity", (t) => {
  if (!CONT) { t.skip("в spec нет continuity: старая база, работает резерв SHOT.hero и POINTS"); return; }
  assert.deepEqual([...P.SHOT.hero.center], CONT.hero.center);
  assert.equal(P.SHOT.hero.radius, CONT.hero.radius);
  const isl = CONT.island;
  assert.deepEqual([...P.POINTS.island], [(isl.x[0] + isl.x[1]) / 2, (isl.y[0] + isl.y[1]) / 2, isl.top_z]);
  assert.equal(P.POINTS.seam[0], CONT.stone_x[1]);
  assert.equal(P.POINTS.seam[1], SPEC.room.y[1]);
  assert.deepEqual([...P.POINTS.veneer], CONT.veneer_target);
});

test("раунд 2 · контракт: project и шар совпадают с core/contract.py.project", (t) => {
  const run = python([
    "import json, sys",
    "sys.path.insert(0, sys.argv[1])",
    "import contract",
    "if not hasattr(contract, 'project'):",
    "    print('null'); sys.exit(0)",
    "c = contract.SPEC['continuity']",
    "car = (c['street']['car_x_frame1'], c['street']['lane_y'], c['street']['road_z'])",
    "out = [[f, list(contract.project(f, c['hero']['center'])), list(contract.project(f, car, mirror=True))] for f in range(1, 289)]",
    "print(json.dumps(out))",
  ].join("\n"), [path.join(ROOT, "core")]);
  if (!run) { t.skip("Python недоступен"); return; }
  assert.equal(run.status, 0, run.stderr);
  const ref = JSON.parse(run.stdout);
  if (ref === null) { t.skip("в core/contract.py нет project: старая база"); return; }
  const car = [SPEC.continuity.street.car_x_frame1, SPEC.continuity.street.lane_y, SPEC.continuity.street.road_z];
  let worst = 0;
  for (const [f, hero, mirrored] of ref) {
    P.project(f, P.SHOT.hero.center).slice(0, 2).forEach((v, i) => { worst = Math.max(worst, Math.abs(v - hero[i])); });
    P.project(f, car, { mirror: true }).slice(0, 2).forEach((v, i) => { worst = Math.max(worst, Math.abs(v - mirrored[i])); });
  }
  assert.ok(worst < 1e-12, `расхождение ${worst}`);
  assert.throws(() => P.project(1, [0, -3, 1]), /позади камеры/);
  assert.throws(() => P.project(1, [-2.2, 3.65, 0.92], { mirror: true }), /позади камеры/, "как contract.project");
});

test("раунд 2 · главы: смена ровно при пересечении центра стойкой 81,25 / 144,5 / 207,75", () => {
  const [a, b, c] = P.CROSSINGS;
  assert.ok(Math.abs(a - 81.25) < 0.01 && Math.abs(b - 144.5) < 1e-9 && Math.abs(c - 207.75) < 0.01, P.CROSSINGS.join(" "));
  P.CROSSINGS.forEach((x, i) => assert.ok(Math.abs(P.screenX(x, SPEC.panes.edges[i + 1]) - 0.5) < 1e-9));
  assert.deepEqual([1, 81, 82, 144, 145, 207, 208, 288].map((f) => P.chapterAt(f)), [0, 0, 1, 1, 2, 2, 3, 3]);
  assert.deepEqual(P.CHAPTERS.map((ch) => ch.name), ["Бетон", "Чертёж", "Материал", "Дом"]);
  assert.deepEqual(P.CHAPTERS.map((ch) => ch.state), SPEC.panes.states);
  assert.deepEqual(P.chapterFill(P.CROSSINGS[1]), [1, 1, 0, 0]);
  assert.deepEqual(P.chapterFill(1), [0, 0, 0, 0]);
  assert.deepEqual(P.chapterFill(FRAMES), [1, 1, 1, 1]);
  assert.deepEqual(P.chapterBounds().slice(0, 4).map((x) => P.firstGridFrameFrom(x, 1)), [1, 82, 145, 208]);
  assert.deepEqual(P.chapterBounds().slice(0, 4).map((x) => P.firstGridFrameFrom(x, 2)), [1, 83, 145, 209]);
  const bounds = P.chapterBounds();
  const lengths = bounds.slice(1).map((x, i) => x - bounds[i]);
  const css = readFileSync(path.join(HERE, "style.css"), "utf8");
  assert.ok(Math.abs(lengths[0] - 80.25) < 0.01 && Math.abs(lengths[1] - 63.25) < 0.01 && Math.abs(lengths[3] - lengths[0]) < 1e-9);
  assert.match(css, /flex: 80\.25 1 0/);
  assert.match(css, /flex: 63\.25 1 0/);
});

test("раунд 2 · кадрирование: точка интереса плавная, стойка в центре на смене главы, в конце x≈57%", () => {
  assert.equal(P.focusAt(1), 0.5);
  for (const x of P.CROSSINGS) assert.ok(Math.abs(P.focusAt(x) - 0.5) < 1e-12);
  const end = P.focusAt(FRAMES);
  assert.ok(Math.abs(end - P.project(FRAMES, P.SHOT.hero.center)[0]) < 1e-12);
  assert.equal(Math.round(end * 100), 57);
  assert.ok(Math.abs(P.focusAt(250) - P.project(250, P.SHOT.hero.center)[0]) < 1e-12);
  let prev = P.focusAt(1);
  let fastest = 0;
  for (let f = 1; f <= FRAMES; f += 0.25) {
    const v = P.focusAt(f);
    fastest = Math.max(fastest, Math.abs(v - prev) * 4);
    prev = v;
  }
  assert.ok(fastest < 0.012, `скорость кадрирования ${fastest.toFixed(4)} ширины кадра на кадр`);
  P.FOCUS_KEYS.slice(1).forEach(([x1, y1], i) => {
    const [x0, y0] = P.FOCUS_KEYS[i];
    for (let k = 1; k < 20; k += 1) {
      const v = P.focusAt(x0 + ((x1 - x0) * k) / 20);
      assert.ok(v >= Math.min(y0, y1) - 1e-9 && v <= Math.max(y0, y1) + 1e-9, `выброс между опорами ${x0}…${x1}`);
    }
  });
});

test("раунд 2 · фильм на всю высоту: cover по точке интереса и режим всей сцены", () => {
  const phone = P.fitFrame(390, 844, { focus: P.focusAt(FRAMES) });
  assert.equal(phone.height, 844);
  assert.ok(Math.abs(phone.width - (844 * 16) / 9) < 1e-9);
  const ball = P.heroRect(FRAMES, phone);
  assert.ok(Math.abs(ball.x - 195) < 0.5 && ball.r > 20 && ball.r < 35, JSON.stringify(ball));
  const tablet = P.fitFrame(768, 1024, { focus: P.focusAt(FRAMES) });
  assert.ok(Math.abs(P.heroRect(FRAMES, tablet).x - 384) < 0.5);
  const whole = P.fitFrame(390, 844, { mode: "contain", focus: 0.9 });
  assert.deepEqual([whole.width, whole.height, whole.positionX], [390, (390 * 9) / 16, 0.5]);
  assert.ok(Math.abs(whole.top - (844 - (390 * 9) / 16) / 2) < 1e-9);
  const desk = P.fitFrame(1440, 900, { focus: 0.5655 });
  assert.deepEqual([desk.width, desk.height, desk.positionX, desk.left], [1600, 900, 1, -160]);
  const exact = P.fitFrame(1600, 900, { focus: 0.1 });
  assert.deepEqual([exact.positionX, exact.left], [0.5, 0]);
  const centred = P.fitFrame(1440, 900, { focus: 0.5 });
  const edge = P.postEdgeX(P.CROSSINGS[0], -2.4, centred);
  assert.ok(Math.abs(edge + (P.postWidthAt(P.CROSSINGS[0]) * centred.width) / 2 - 720) < 1e-6, "ось стойки в центре окна");
});

test("раунд 2 · частота файла задаётся явно: 60 → шаг 1 и кадры 1…288, 30 → шаг 2 и 1…287", () => {
  assert.equal(P.stepForFps(60), 1);
  assert.equal(P.stepForFps("30"), 2);
  assert.throws(() => P.stepForFps(24), /поддерживаются 60 и 30/);
  assert.deepEqual([P.lastGridFrame(1), P.lastGridFrame(2)], [288, 287]);
  assert.deepEqual([P.gridFrame(288, 1), P.gridFrame(288, 2)], [288, 287]);
  assert.equal(P.seekTime(P.gridIndex(288, 1), 1), 287.5 / 60);
  const root = (fps, src) => ({ dataset: { ...(fps ? { fps } : {}), ...(src ? { src } : {}) } });
  assert.deepEqual(P.readConfig(root("60", "../../build/preview.mp4"), "http://127.0.0.1/units/11-player/").config,
    { debug: false, snow: false, src: "../../build/preview.mp4", fps: 60 });
  assert.equal(P.readConfig(root("60"), "http://127.0.0.1/?fps=30").config.fps, 30);
  const bad = P.readConfig(root("60"), "http://127.0.0.1/?fps=24").config;
  assert.equal(bad.fps, 60);
  assert.match(bad.configError, /fps=24 не поддерживается/);
  assert.deepEqual(P.readConfig(root(), "http://127.0.0.1/?debug=1&snow=1").config, { debug: true, snow: true });
  assert.equal(P.readConfig(root(), "http://127.0.0.1/?snow=1").config.snow, false, "внешний снег только в диагностике");
});

const ranges = (...pairs) => ({ length: pairs.length, start: (i) => pairs[i][0], end: (i) => pairs[i][1] });

test("раунд 2 · перемотка: пустой seekable и [0, 0] без Range не считаются перемоткой", () => {
  const media = (duration, seekable) => ({ duration, seekable });
  assert.equal(P.seekableSpan(media(4.8, ranges())), 0);
  assert.equal(P.canSeek(media(4.8, ranges())), false);
  assert.equal(P.canSeek(media(4.8, ranges([0, 0]))), false);
  assert.equal(P.canSeek(media(4.8, ranges([0, 2]))), false);
  assert.equal(P.canSeek(media(4.8, ranges([0, 4.79]))), true);
  assert.equal(P.canSeek(media(4.8, ranges([0, 4.8]))), true);
  assert.equal(P.canSeek(media(Number.NaN, ranges([0, 4.8]))), false);
  assert.equal(P.canSeek({}), false);
});

class StuckMedia extends FakeMedia {
  get currentTime() { return 0; } // сервер без Range: seek возвращается в начало
  set currentTime(value) { this.seeks.push(value); this.waiting += 1; }
}

test("раунд 2 · перемотка: счётчик seek растёт, а время нет — индикатор остаётся на показанном кадре", () => {
  const media = new StuckMedia();
  const failures = [];
  const seek = P.createSeekScheduler(media, { step: 1, onFailure: (f) => failures.push(f) });
  seek.request(P.frameMid(145));
  seek.request(P.frameMid(160));
  media.settle();
  assert.equal(media.seeks.length, 1, "ожидающий после промаха не отправляется");
  seek.request(P.frameMid(146));
  media.settle();
  assert.equal(failures.length, 2);
  assert.deepEqual([failures[1].streak, failures[1].landed], [2, 0]);
  assert.equal(seek.stats.shown, 0, "показан кадр 1, а не запрошенный");
  seek.disable();
  assert.equal(seek.request(P.frameMid(200)), "disabled");
  assert.equal(media.seeks.length, 2);
  const ok = new FakeMedia();
  const fine = P.createSeekScheduler(ok, { step: 1, onFailure: () => assert.fail("ложный промах") });
  for (let f = 1; f <= 60; f += 1) {
    fine.request(P.frameMid(f));
    if (f % 3 === 0) ok.settle();
  }
  while (ok.settle()) { /* добрать */ }
  assert.equal(fine.stats.failures, 0);
  assert.equal(fine.stats.maxInFlight, 1);
});

class FakeVideo extends FakeMedia {
  constructor({ rvfc = true } = {}) {
    super();
    this.callbacks = new Map();
    this.nextId = 1;
    if (!rvfc) this.requestVideoFrameCallback = undefined;
  }
  requestVideoFrameCallback(fn) { const id = this.nextId++; this.callbacks.set(id, fn); return id; }
  cancelVideoFrameCallback(id) { this.callbacks.delete(id); }
  present(mediaTime, presentedFrames) {
    const list = [...this.callbacks.values()];
    this.callbacks.clear();
    list.forEach((fn) => fn(0, { mediaTime, presentedFrames }));
  }
}

test("раунд 2 · показанный кадр: requestVideoFrameCallback и проверенный запасной путь", () => {
  const v = new FakeVideo();
  const seen = [];
  const clock = P.createFrameClock(v, (time, n, source) => seen.push([P.frameAt(time), n, source]));
  assert.equal(clock.mode, "requestVideoFrameCallback");
  clock.start();
  v.present(144 / 60, 7);
  v.present(287 / 60 - 1e-7, 8); // PTS с округлением контейнера
  assert.deepEqual(seen, [[145, 7, "rvfc"], [288, 8, "rvfc"]]);
  clock.poll();
  assert.equal(seen.length, 2, "при rVFC опрос не нужен");
  clock.stop();
  assert.equal(v.callbacks.size, 0, "stop отменяет ожидание кадра");
  v.present(0, 9);
  assert.equal(seen.length, 2);
  const f = new FakeVideo({ rvfc: false });
  const fallback = [];
  const c2 = P.createFrameClock(f, (time, n, source) => fallback.push([P.frameAt(time), source]));
  assert.equal(c2.mode, "seeked + currentTime");
  c2.start();
  f.currentTime = P.frameMid(73);
  f.settle();
  c2.poll();
  assert.deepEqual(fallback, [[73, "seeked"], [73, "poll"]]);
  c2.destroy();
  f.currentTime = P.frameMid(9);
  f.settle();
  assert.equal(fallback.length, 2, "destroy снимает обработчик");
});

test("раунд 2 · один контроллер: непрерывная прокрутка без задержки, скачок плавно и быстрее", (t) => {
  const f = P.createFollower();
  f.jump(1);
  for (let i = 1; i <= 30; i += 1) {
    assert.equal(f.follow(1 + i / 60), "direct");
    assert.equal(f.value, f.target);
  }
  assert.equal(f.direction, 1);
  assert.equal(f.follow(3.5), "glide");
  assert.ok(f.value < f.target);
  const steps = (follower) => {
    follower.jump(0);
    follower.setTarget(4);
    let n = 0;
    let prev = 0;
    while (!follower.settled && n < 1000) {
      follower.step(1 / 60);
      assert.ok(follower.value >= prev && follower.value <= 4, "без проскока");
      prev = follower.value;
      n += 1;
    }
    return n;
  };
  const before = steps(P.createFollower({ tau: 0.15, minSpeed: 0 }));
  const after = steps(P.createFollower());
  t.diagnostic(`установление скачка на 4 с: раунд 1 ${before} кадров (${(before / 60).toFixed(2)} с), раунд 2 ${after} кадров (${(after / 60).toFixed(2)} с)`);
  assert.ok(after < before * 0.75, `${after} против ${before}`);
});

test("раунд 2 · возврат к первому кадру: разгон и торможение, жест прерывает возврат", () => {
  const f = P.createFollower();
  f.jump(P.frameMid(288));
  f.ease(0, 1.4);
  assert.equal(f.direction, -1);
  const frames = [];
  let n = 0;
  while (!f.settled && n < 400) { f.step(1 / 60); frames.push(P.frameAt(f.value)); n += 1; }
  assert.equal(f.value, 0);
  assert.ok(n >= 83 && n <= 86, `${n} кадров экрана`);
  const steps = frames.slice(1).map((x, i) => frames[i] - x);
  assert.ok(steps.every((d) => d >= 0), "только назад");
  assert.ok(Math.max(...steps) <= 11, `наибольший шаг ${Math.max(...steps)} кадров`);
  assert.ok(steps[0] <= 1 && steps.at(-1) <= 1, "плавный старт и остановка");
  f.ease(4, 1.4);
  f.step(0.2);
  assert.ok(f.easing);
  const user = f.value + 0.01;
  f.follow(user);
  assert.equal(f.easing, false, "жест забирает управление");
  assert.equal(f.target, user);
});

function recorder() {
  const calls = [];
  const ctx = new Proxy({}, {
    get(target, prop) {
      if (prop in target) return target[prop];
      return (...args) => {
        calls.push([prop, ...args]);
        return prop === "createRadialGradient" ? { addColorStop() {} } : undefined;
      };
    },
    set(target, prop, value) { target[prop] = value; return true; },
  });
  return { ctx, calls };
}

test("раунд 2 · заглушка фильма: шар и стойки там же, где их ждёт интерфейс", () => {
  const { ctx, calls } = recorder();
  const fit = P.fitFrame(390, 844, { focus: P.focusAt(FRAMES) });
  const out = P.drawTestCard(ctx, 390, 844, P.frameMid(FRAMES), { step: 1, fit });
  const hero = P.heroRect(FRAMES, fit);
  assert.equal(out.frame, FRAMES);
  assert.deepEqual(out.states, ["home"]);
  assert.ok(Math.abs(out.hero[0] - hero.x) < 1e-9 && Math.abs(out.hero[2] - hero.r) < 1e-9);
  assert.ok(calls.some(([m, x, , r]) => m === "arc" && Math.abs(x - hero.x) < 1e-9 && Math.abs(r - hero.r) < 1e-9), "шар нарисован");
  const posts = calls.filter(([m, x, , w]) => m === "fillRect" && Math.abs(w - P.postWidthAt(81) * fit.width) < 1e-9);
  assert.equal(posts.length, 0, "на кадре 288 стойки 81-го кадра не рисуются");
});

test("раунд 2 · первый экран: один заголовок, подпись и одна команда; диагностика скрыта", () => {
  const html = readFileSync(path.join(HERE, "index.html"), "utf8");
  assert.equal((html.match(/<h1>/g) || []).length, 1);
  assert.match(html, /<h1>Четыре окна<\/h1>/);
  assert.match(html, /<p>Одна комната меняется со временем<\/p>/);
  assert.match(html, /data-role="play"[^>]*>Смотреть со звуком</);
  assert.match(html, /data-motion-player="auto" data-fps="(60|30)" data-src="\.\.\/\.\.\/build\/preview\.mp4"/);
  assert.match(html, /class="panel" data-role="panel"[^>]*hidden>/);
  for (const [i, name] of ["Бетон", "Чертёж", "Материал", "Дом"].entries()) assert.match(html, new RegExp(`Глава ${i + 1}: ${name}`));
  const css = readFileSync(path.join(HERE, "style.css"), "utf8");
  assert.match(css, /height: 100dvh/);
  assert.match(css, /env\(safe-area-inset-bottom/);
  assert.match(css, /prefers-reduced-motion: reduce/);
  assert.match(css, /\.player:not\(\[data-debug="true"\]\) \.diag/);
});

// ================================================================ Chromium (MOTION_BROWSER=1)
// Локальный сервер на 127.0.0.1 отдаёт только файлы репозитория. Фильм-заглушку (стойки и шар по
// контракту, номер кадра — двоичная метка в углу) рисует этот файл и кодирует ffmpeg во временную
// папку ОС; после проверки она удаляется, в build/ ничего не пишется. Снимки экрана не сохраняются.

const BROWSER = process.env.MOTION_BROWSER === "1";
const BROWSER_SKIP = BROWSER ? false : "включается MOTION_BROWSER=1 (нужны Playwright, Chromium и ffmpeg)";
const SIZES = [{ width: 390, height: 844 }, { width: 768, height: 1024 }, { width: 1440, height: 900 }];
const TYPES = { ".html": "text/html; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8", ".json": "application/json", ".mp4": "video/mp4" };

/** Минимальный декодер PNG (8 бит, RGB/RGBA) для снимков экрана Chromium. */
function decodePng(buf) {
  let pos = 8;
  let width = 0;
  let height = 0;
  let bpp = 0;
  const idat = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString("ascii", pos + 4, pos + 8);
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      if (data[8] !== 8 || ![2, 6].includes(data[9]) || data[12]) throw new Error("PNG: только 8 бит RGB/RGBA без чересстрочности");
      bpp = data[9] === 6 ? 4 : 3;
    } else if (type === "IDAT") idat.push(data);
    else if (type === "IEND") break;
    pos += 12 + len;
  }
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const stride = width * bpp;
  const out = Buffer.alloc(width * height * 4);
  let prev = Buffer.alloc(stride);
  for (let y = 0; y < height; y += 1) {
    const filter = raw[y * (stride + 1)];
    const line = Buffer.from(raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)));
    for (let i = 0; i < stride; i += 1) {
      const a = i >= bpp ? line[i - bpp] : 0;
      const b = prev[i];
      const c = i >= bpp ? prev[i - bpp] : 0;
      let v = line[i];
      if (filter === 1) v += a;
      else if (filter === 2) v += b;
      else if (filter === 3) v += (a + b) >> 1;
      else if (filter === 4) {
        const pp = a + b - c;
        const pa = Math.abs(pp - a);
        const pb = Math.abs(pp - b);
        const pc = Math.abs(pp - c);
        v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      line[i] = v & 255;
    }
    for (let x = 0; x < width; x += 1) {
      line.copy(out, (y * width + x) * 4, x * bpp, x * bpp + 3);
      out[(y * width + x) * 4 + 3] = bpp === 4 ? line[x * bpp + 3] : 255;
    }
    prev = line;
  }
  return { width, height, data: out };
}

function serve(root, routes, options = { range: true }) {
  const server = http.createServer((req, res) => {
    const { pathname } = new URL(req.url, "http://127.0.0.1");
    if (pathname === "/__stubs__/modules.mjs") {
      res.writeHead(200, { "content-type": TYPES[".mjs"] });
      res.end(STUB_MODULES);
      return;
    }
    const file = routes.has(pathname) ? routes.get(pathname) : path.join(root, decodeURIComponent(pathname));
    let size = -1;
    try {
      if (file && (routes.has(pathname) || file.startsWith(root + path.sep))) size = statSync(file).isFile() ? statSync(file).size : -1;
    } catch { size = -1; }
    if (size < 0) { res.writeHead(404); res.end(); return; }
    const head = { "content-type": TYPES[path.extname(file)] || "application/octet-stream" };
    const range = options.range && /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || "");
    if (options.range) head["accept-ranges"] = "bytes";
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
window.__renderers = [];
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
  constructor(opts) { this.opts = opts; this.loop = null; this.frames = 0; window.__renderers.push(this); }
  setPixelRatio(r) { this.ratio = r; }
  setClearColor() {}
  setSize(w, h) { this.size = [w, h]; }
  setAnimationLoop(fn) {
    this.loop = fn;
    const tick = (now) => { if (this.loop !== fn || !fn) return; fn(now); requestAnimationFrame(tick); };
    if (fn) requestAnimationFrame(tick);
  }
  render() { this.frames += 1; }
  forceContextLoss() { this.lost = true; }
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

/** Кадр фильма-заглушки 640×360: этапы по spans, стойки, золотой шар, номер кадра в 9 битах. */
function paintFrame(f) {
  const W = 640;
  const H = 360;
  const buf = Buffer.alloc(W * H * 3);
  const colors = { shell: [112, 112, 112], drawing: [48, 64, 96], finish: [128, 96, 64], home: [160, 112, 64] };
  const fill = (x0, y0, x1, y1, c) => {
    const xa = Math.max(0, Math.round(x0));
    const xb = Math.min(W, Math.round(x1));
    for (let y = Math.max(0, Math.round(y0)); y < Math.min(H, Math.round(y1)); y += 1) {
      for (let x = xa; x < xb; x += 1) buf.set(c, (y * W + x) * 3);
    }
  };
  for (const s of P.spans(f)) fill(s.from * W, 0, s.to * W, H, colors[s.state]);
  const pw = P.postWidthAt(f) * W;
  for (const e of SPEC.panes.edges) { const x = P.screenX(f, e) * W; fill(x - pw / 2, 0, x + pw / 2, H, [16, 16, 16]); }
  const [u, v, scale] = P.project(f, P.SHOT.hero.center);
  const r = P.SHOT.hero.radius * scale * W;
  for (let y = Math.floor(v * H - r); y <= v * H + r; y += 1) {
    for (let x = Math.floor(u * W - r); x <= u * W + r; x += 1) {
      if (x >= 0 && y >= 0 && x < W && y < H && (x - u * W) ** 2 + (y - v * H) ** 2 <= r * r) buf.set([214, 170, 72], (y * W + x) * 3);
    }
  }
  for (let b = 0; b < 9; b += 1) fill(8 + b * 18, 8, 24 + b * 18, 24, (f >> (8 - b)) & 1 ? [255, 255, 255] : [0, 0, 0]);
  return buf;
}

function makeFilm(dir, fps) {
  const out = path.join(dir, `film${fps}.mp4`);
  const run = spawnSync("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
    "-s", "640x360", "-r", String(fps), "-i", "pipe:0", "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000",
    "-t", "4.8", "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-g", "8", "-bf", "0", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-shortest", "-movflags", "+faststart", out], {
    input: Buffer.concat(Array.from({ length: 288 / (60 / fps) }, (_, i) => paintFrame(1 + i * (60 / fps)))),
    maxBuffer: 1 << 30,
  });
  return run.status === 0 ? out : null;
}

/** Исполняется в странице до плеера: метки CSP, параллельные seek, ввод и независимый журнал кадров. */
function pageProbe() {
  window.__csp = [];
  document.addEventListener("securitypolicyviolation", (e) => window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`));
  window.__seek = { active: 0, max: 0, starts: 0 };
  document.addEventListener("seeking", () => { const s = window.__seek; s.active += 1; s.starts += 1; s.max = Math.max(s.max, s.active); }, true);
  document.addEventListener("seeked", () => { window.__seek.active = Math.max(0, window.__seek.active - 1); }, true);
  window.__input = 0;
  for (const type of ["wheel", "keydown", "pointerdown", "touchstart"]) {
    addEventListener(type, (e) => { window.__input = e.timeStamp; }, { capture: true, passive: true });
  }
  window.__presented = [];
  window.__decodeFrame = (video) => {
    const c = document.createElement("canvas");
    c.width = 640;
    c.height = 360;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(video, 0, 0, 640, 360);
    let n = 0;
    for (let b = 0; b < 9; b += 1) n = (n << 1) | (g.getImageData(16 + b * 18, 16, 1, 1).data[0] > 128 ? 1 : 0);
    return n;
  };
  addEventListener("DOMContentLoaded", () => {
    const v = document.querySelector("video");
    if (!v || typeof v.requestVideoFrameCallback !== "function") return;
    const log = (now, meta) => {
      window.__presented.push([now, meta.mediaTime]);
      if (window.__presented.length > 4000) window.__presented.shift();
      v.requestVideoFrameCallback(log);
    };
    v.requestVideoFrameCallback(log);
  });
}

const snap = (page) => page.evaluate(() => document.querySelector(".player").__motionPlayer.snapshot);
const ready = (page, mode = "video") => page.waitForFunction((m) => {
  const s = document.querySelector(".player").__motionPlayer?.snapshot;
  return s && s.mode === m && (m !== "video" || s.seekable === true);
}, mode, { timeout: 15000 });
/** Нажать клавишу прокрутки и дождаться, пока плеер примет новую позицию и остановится. */
async function pressAndSettle(page, key, intentFrame) {
  await page.locator("body").press(key);
  await page.waitForFunction((f) => document.querySelector(".player").__motionPlayer.snapshot.intentFrame === f, intentFrame);
  await settled(page);
}
const settled = (page, timeout = 8000) => page.waitForFunction(() => {
  const s = document.querySelector(".player").__motionPlayer?.snapshot;
  return s && s.mode !== "loading" && !s.playing && !s.stopping && s.time === s.target
    && (!s.seeks || (s.seeks.inFlight < 0 && s.seeks.pending < 0)) && (s.mode !== "video" || s.frame === s.targetFrame);
}, null, { timeout });

/** Прокрутить к середине кадра и дождаться показа именно этого кадра. */
async function scrollToFrame(page, frame) {
  await page.evaluate((p) => {
    const track = document.querySelector('[data-role="track"]');
    const top = track.getBoundingClientRect().top + window.scrollY;
    window.scrollTo(0, top + p * (track.offsetHeight - window.innerHeight));
  }, P.frameMid(frame) / D);
  await page.waitForFunction((f) => document.querySelector(".player").__motionPlayer.snapshot.intentFrame === f, frame);
  await settled(page);
}

async function openPage(browser, url, viewport, contextOptions = {}, init = null) {
  const context = await browser.newContext({ viewport, ...contextOptions });
  const page = await context.newPage();
  const problems = [];
  page.on("pageerror", (e) => problems.push(`pageerror: ${e.message}`));
  page.on("console", (m) => {
    if (m.type() === "error" && !/status of 404|ERR_FILE_NOT_FOUND|net::ERR_FAILED/.test(m.text())) problems.push(`console: ${m.text()}`);
  });
  await page.addInitScript(pageProbe);
  if (init) await page.addInitScript(init);
  await page.goto(url);
  await page.waitForFunction(() => document.querySelector(".player")?.dataset.ready === "true");
  return { context, page, problems };
}

/** Видимые элементы интерфейса (с учётом среза надписи) и интерактивные элементы. */
function uiLayout() {
  const out = [];
  const nodes = document.querySelectorAll(".mark, .intro, .watch, .hint, .restart, .framing, .chapter, .path button, .panel");
  for (const el of nodes) {
    const cs = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    if (cs.display === "none" || cs.visibility === "hidden" || Number(cs.opacity) < 0.02 || el.closest("[hidden]")) continue;
    let right = r.right;
    if (el.classList.contains("intro")) right -= parseFloat(cs.getPropertyValue("--wipe")) || 0;
    if (right - r.left < 0.5 || r.height <= 0) continue;
    out.push({ name: el.classList[0] || el.tagName.toLowerCase(), tag: el.tagName, left: r.left, top: r.top, right, bottom: r.bottom });
  }
  return out;
}

const overlaps = (a, b, pad = 2) => a.left < b.right + pad && a.right > b.left - pad && a.top < b.bottom + pad && a.bottom > b.top - pad;

async function shotRegion(page, clip) {
  const png = decodePng(await page.screenshot({ clip }));
  return png;
}

test("браузер · раунд 2: фильм, типографика, главы, перемотка и звук по нажатию", { skip: BROWSER_SKIP, timeout: 600_000 }, async (t) => {
  let playwright;
  try { playwright = createRequire(import.meta.url)("playwright"); } catch (e) { t.skip(`Playwright недоступен: ${e.message}`); return; }
  if (spawnSync("ffmpeg", ["-version"]).status !== 0) { t.skip("ffmpeg недоступен"); return; }
  const dir = mkdtempSync(path.join(os.tmpdir(), "motion-11-"));
  const film60 = makeFilm(dir, 60);
  const film30 = makeFilm(dir, 30);
  assert.ok(film60 && film30, "фильм-заглушка не закодирован");
  const routes = new Map([["/build/preview.mp4", film60]]);
  const ranged = await serve(ROOT, routes, { range: true });
  const plain = await serve(ROOT, routes, { range: false });
  const at = (server, query = "") => `http://127.0.0.1:${server.address().port}/units/11-player/index.html${query}`;
  const browser = await playwright.chromium.launch();
  try {
    for (const vp of SIZES) {
      await t.test(`${vp.width}×${vp.height}: фильм на всю высоту, одна команда, срез надписи стойкой, главы, шар открыт`, async () => {
        routes.set("/build/preview.mp4", film60);
        const { context, page, problems } = await openPage(browser, at(ranged), vp);
        await ready(page);
        await settled(page);
        const first = await page.evaluate(() => {
          const v = document.querySelector("video").getBoundingClientRect();
          const s = document.querySelector(".player").__motionPlayer.snapshot;
          const interactive = [...document.querySelectorAll("button, input, select, a[href]")].filter((el) => {
            const cs = getComputedStyle(el);
            const r = el.getBoundingClientRect();
            return !el.closest("[hidden]") && cs.display !== "none" && cs.visibility !== "hidden" && r.width > 0 && r.height > 0;
          }).map((el) => el.classList[0] || el.closest("li") && "path" || el.tagName.toLowerCase());
          return { video: [v.width, v.height], fit: s.fit, interactive, h1: parseFloat(getComputedStyle(document.querySelector("h1")).fontSize),
            engine: s.engine, controller: s.controller, tau: s.tau, snow: document.querySelector(".player").dataset.snow };
        });
        assert.deepEqual(first.video, [vp.width, vp.height], "видео во всё окно");
        assert.equal(first.fit.height, vp.height, "фильм на всю высоту");
        assert.deepEqual(first.interactive.sort(), ["path", "path", "path", "path", "watch"], `видимые элементы управления: ${first.interactive}`);
        assert.ok(first.h1 >= 44, `заголовок ${first.h1}px`);
        assert.deepEqual([first.engine, first.controller, first.tau, first.snow], ["native", "follower", P.SMOOTH_TAU, "off"]);
        t.diagnostic(`${vp.width}×${vp.height}: элемент видео ${first.video.join("×")}, изображение ${Math.round(first.fit.width)}×${Math.round(first.fit.height)} (cover), видно ${Math.round((100 * Math.min(vp.width, first.fit.width)) / first.fit.width)}% ширины кадра`);

        await scrollToFrame(page, 81);
        const row = Math.round(vp.height * 0.3);
        const line = await shotRegion(page, { x: 0, y: row, width: vp.width, height: 1 });
        let postLeft = -1;
        for (let x = 0; x < line.width; x += 1) {
          const [r, g, b] = line.data.subarray(x * 4, x * 4 + 3);
          if (r < 40 && g < 40 && b < 40) { postLeft = x; break; }
        }
        const intro = await page.evaluate(() => {
          const el = document.querySelector(".intro");
          return el.getBoundingClientRect().right - (parseFloat(getComputedStyle(el).getPropertyValue("--wipe")) || 0);
        });
        assert.ok(postLeft > 0 && Math.abs(intro - postLeft) <= 2, `край надписи ${intro.toFixed(1)}, кромка стойки в кадре ${postLeft}`);
        t.diagnostic(`${vp.width}×${vp.height}: кадр 81 — край надписи ${intro.toFixed(1)}px, кромка стойки ${postLeft}px`);

        for (const [frame, label] of [[81, "01 Бетон"], [82, "02 Чертёж"], [144, "02 Чертёж"], [145, "03 Материал"], [207, "03 Материал"], [208, "04 Дом"]]) {
          await scrollToFrame(page, frame);
          assert.equal(await page.locator('[data-role="chapter"]').textContent(), label, `кадр ${frame}`);
          assert.equal(await page.evaluate(() => window.__decodeFrame(document.querySelector("video"))), frame, "показан этот кадр");
        }
        for (const frame of [250, 270, 288]) {
          await scrollToFrame(page, frame);
          const ball = await page.evaluate((f) => window.MotionPlayer.heroRect(f, document.querySelector(".player").__motionPlayer.snapshot.fit), frame);
          const ui = await page.evaluate(uiLayout);
          for (const el of ui) assert.ok(!overlaps(el, ball), `кадр ${frame}: ${el.name} перекрывает шар`);
          const clip = { x: Math.max(0, Math.floor(ball.left)), y: Math.max(0, Math.floor(ball.top)), width: Math.ceil(ball.r * 2), height: Math.ceil(ball.r * 2) };
          clip.width = Math.min(clip.width, vp.width - clip.x);
          const img = await shotRegion(page, clip);
          let gold = 0;
          for (let i = 0; i < img.data.length; i += 4) if (img.data[i] > 180 && img.data[i + 1] > 140 && img.data[i + 1] < 200 && img.data[i + 2] < 120) gold += 1;
          const share = gold / (Math.PI * ball.r * ball.r);
          assert.ok(share > 0.8, `кадр ${frame}: видно ${Math.round(share * 100)}% шара`);
          if (frame === 288 && vp.width < vp.height) assert.ok(Math.abs(ball.x - vp.width / 2) < 1.5, `портрет: шар в центре (${ball.x.toFixed(1)})`);
          if (frame === 288) t.diagnostic(`${vp.width}×${vp.height}: кадр 288 — шар в (${ball.x.toFixed(0)}, ${ball.y.toFixed(0)}), r ${ball.r.toFixed(1)}px, виден на ${Math.round(share * 100)}%, object-position ${(await snap(page)).objectPositionX.toFixed(3)}`);
        }
        assert.equal(await page.locator(".restart").isVisible(), true, "в конце виден возврат к первому кадру");
        await page.keyboard.press("KeyF");
        let s = await snap(page);
        assert.equal(s.fit.mode, "contain");
        assert.ok(s.fit.width <= vp.width + 0.5 && s.fit.height <= vp.height + 0.5 && (Math.abs(s.fit.width - vp.width) < 0.5 || Math.abs(s.fit.height - vp.height) < 0.5), "вся сцена в окне");
        assert.equal(await page.evaluate(() => getComputedStyle(document.querySelector("video")).objectFit), "contain");
        await page.keyboard.press("KeyF");
        s = await snap(page);
        assert.equal(s.fit.mode, "cover");
        assert.deepEqual(await page.evaluate(() => window.__csp), []);
        assert.deepEqual(problems, []);
        await context.close();
      });
    }

    await t.test("60 и 30 к/с заданы явно: Home и End дают 1…288 и 1…287, фактический mediaTime", async () => {
      for (const [film, query, last] of [[film60, "?debug=1", 288], [film30, "?debug=1&fps=30", 287]]) {
        routes.set("/build/preview.mp4", film);
        const { context, page, problems } = await openPage(browser, at(ranged, query), SIZES[2]);
        await ready(page);
        const slider = await page.evaluate(() => { const el = document.querySelector(".slider"); return [el.max, el.step]; });
        assert.deepEqual(slider, [String(last), last === 288 ? "1" : "2"]);
        await pressAndSettle(page, "End", 288);
        let s = await snap(page);
        assert.deepEqual([s.frame, await page.evaluate(() => window.__decodeFrame(document.querySelector("video")))], [last, last]);
        assert.ok(Math.abs(s.presentedPts - (last - 1) / 60) < 1e-3, `mediaTime ${s.presentedPts}`);
        t.diagnostic(`${s.fps} к/с: End → кадр ${s.frame}, mediaTime ${s.presentedPts.toFixed(4)} с, HUD: ${(await page.locator(".hud").textContent()).slice(0, 60)}…`);
        await pressAndSettle(page, "Home", 1);
        s = await snap(page);
        assert.deepEqual([s.frame, s.presentedPts], [1, 0]);
        assert.match(await page.locator(".hud").textContent(), /mediaTime 0\.0000/);
        assert.equal(await page.locator(".panel").isVisible(), true, "диагностика по ?debug=1");
        assert.deepEqual(problems, []);
        await context.close();
      }
    });

    await t.test("быстрая смена направления: один seek в работе, свежая цель, задержка установления", async () => {
      routes.set("/build/preview.mp4", film60);
      const { context, page, problems } = await openPage(browser, at(ranged), SIZES[2]);
      await ready(page);
      await settled(page);
      await page.mouse.move(720, 300);
      for (let round = 0; round < 6; round += 1) {
        for (let i = 0; i < 4; i += 1) { await page.mouse.wheel(0, 90); await page.waitForTimeout(12); }
        for (let i = 0; i < 3; i += 1) { await page.mouse.wheel(0, -90); await page.waitForTimeout(12); }
      }
      await settled(page);
      const s = await snap(page);
      const seek = await page.evaluate(() => window.__seek);
      const history = s.seeks.history;
      for (let i = 1; i < history.length; i += 1) assert.notEqual(history[i], history[i - 1], "повтор seek");
      assert.equal(seek.max, 1, "параллельных seek больше одного");
      assert.equal(s.seeks.maxInFlight, 1);
      assert.equal(seek.starts, s.seeks.issued, "все seek идут через очередь");
      assert.equal(await page.evaluate(() => window.__decodeFrame(document.querySelector("video"))), s.targetFrame);
      const lag = await page.evaluate((target) => {
        const hit = window.__presented.find(([now, pts]) => now > window.__input && Math.round(pts * 60) + 1 === target);
        return hit ? hit[0] - window.__input : null;
      }, s.targetFrame);
      t.diagnostic(`смена направления ×6: seek ${s.seeks.issued}, пропущено ${s.seeks.skipped}, параллельно не больше ${seek.max}, установление ${Math.round(s.settleMs)} мс (по rVFC ${lag === null ? "—" : Math.round(lag)} мс), кадр ${s.frame}`);
      const latencies = [];
      const measure = async (label, act) => {
        const before = (await snap(page)).intentFrame;
        await page.evaluate(() => { window.__presented.length = 0; });
        await act();
        await page.waitForFunction((f) => document.querySelector(".player").__motionPlayer.snapshot.intentFrame !== f, before);
        await settled(page);
        const after = await snap(page);
        const seen = await page.evaluate((target) => {
          const hit = window.__presented.find(([now, pts]) => now > window.__input && Math.round(pts * 60) + 1 === target);
          return hit ? hit[0] - window.__input : null;
        }, after.targetFrame);
        latencies.push(`${label} ${Math.round(after.settleMs)} мс (rVFC ${seen === null ? "—" : Math.round(seen)} мс)`);
      };
      await measure("→ 1 кадр", () => page.locator("body").press("ArrowRight"));
      await measure("Shift+→ 60 кадров", () => page.locator("body").press("Shift+ArrowRight"));
      await measure("← 1 кадр", () => page.locator("body").press("ArrowLeft"));
      await measure("Shift+← 60 кадров", () => page.locator("body").press("Shift+ArrowLeft"));
      await measure("колесо 100px", () => page.mouse.wheel(0, 100));
      await measure("колесо −100px", () => page.mouse.wheel(0, -100));
      t.diagnostic(`установление: ${latencies.join(", ")}`);
      assert.deepEqual(problems, []);
      await context.close();
    });

    await t.test("пауза, возврат после проигрывания и жест во время воспроизведения без скачка", async () => {
      routes.set("/build/preview.mp4", film60);
      const { context, page, problems } = await openPage(browser, at(ranged), SIZES[0]);
      await ready(page);
      await scrollToFrame(page, 250);
      await page.locator(".watch").click();
      assert.equal(await page.evaluate(() => document.querySelector("video").muted), false, "звук по нажатию");
      await page.waitForFunction(() => !document.querySelector(".player").__motionPlayer.snapshot.playing, null, { timeout: 5000 });
      await settled(page);
      let s = await snap(page);
      assert.equal(s.frame, 288);
      assert.equal(await page.locator(".restart").isVisible(), true);
      await page.evaluate(() => { window.__presented.length = 0; });
      await page.locator(".restart").click();
      await settled(page);
      s = await snap(page);
      assert.equal(s.frame, 1);
      const rewind = await page.evaluate(() => window.__presented.map(([, pts]) => Math.round(pts * 60) + 1));
      for (let i = 1; i < rewind.length; i += 1) assert.ok(rewind[i] <= rewind[i - 1], "возврат монотонный");
      const biggest = Math.max(...rewind.slice(1).map((f, i) => rewind[i] - f));
      assert.ok(rewind.length > 40 && biggest <= 16, `возврат ${rewind.length} кадров, наибольший шаг ${biggest}`);
      t.diagnostic(`возврат 288 → 1: ${rewind.length} показанных кадров, наибольший шаг ${biggest}, ${Math.round(s.settleMs)} мс`);
      assert.equal(await page.evaluate(() => getComputedStyle(document.querySelector(".intro")).getPropertyValue("--wipe").trim()), "0.0px");
      await page.locator(".watch").click();
      await page.waitForTimeout(700);
      const before = await page.evaluate(() => Math.round(document.querySelector("video").currentTime * 60) + 1);
      await page.evaluate(() => { window.__presented.length = 0; });
      await page.mouse.move(195, 300);
      await page.mouse.wheel(0, 120);
      await page.waitForFunction(() => !document.querySelector(".player").__motionPlayer.snapshot.playing);
      await settled(page);
      s = await snap(page);
      const seq = await page.evaluate(() => window.__presented.map(([, pts]) => Math.round(pts * 60) + 1));
      for (let i = 1; i < seq.length; i += 1) assert.ok(seq[i] >= seq[i - 1], `после жеста без отката: ${seq.join(",")}`);
      assert.ok(s.frame >= before && s.frame - before <= 40, `жест: было ${before}, стало ${s.frame}`);
      assert.equal(await page.evaluate(() => document.querySelector("video").paused), true);
      t.diagnostic(`жест во время воспроизведения: кадр ${before} → ${s.frame}, кадры после жеста только вперёд (${seq.length})`);
      assert.deepEqual(problems, []);
      await context.close();
    });

    await t.test("сенсор: свайпы ведут фильм в обе стороны, касание кадра — пуск и пауза", async () => {
      routes.set("/build/preview.mp4", film60);
      const { context, page, problems } = await openPage(browser, at(ranged), SIZES[0], { hasTouch: true, isMobile: true });
      await ready(page);
      const cdp = await context.newCDPSession(page);
      const drag = async (from, to) => {
        await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: 300, y: from }] });
        for (let i = 1; i <= 12; i += 1) {
          await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x: 300, y: from + ((to - from) * i) / 12 }] });
          await page.waitForTimeout(16);
        }
        await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
      };
      await drag(700, 200);
      await settled(page);
      const forward = await snap(page);
      assert.ok(forward.frame > 20 && forward.direction === "forward" && !forward.playing, JSON.stringify([forward.frame, forward.direction]));
      await drag(300, 550);
      await settled(page);
      const back = await snap(page);
      assert.ok(back.frame < forward.frame && back.direction === "backward" && !back.playing, JSON.stringify([back.frame, back.direction]));
      await page.touchscreen.tap(300, 380);
      await page.waitForFunction(() => document.querySelector(".player").__motionPlayer.snapshot.playing);
      assert.equal(await page.evaluate(() => document.querySelector("video").muted), false, "звук по касанию");
      await page.waitForTimeout(300);
      await page.touchscreen.tap(300, 380);
      await settled(page);
      assert.equal((await snap(page)).playing, false);
      t.diagnostic(`сенсор: свайп вверх → кадр ${forward.frame}, свайп вниз → кадр ${back.frame}, касание кадра — пуск и пауза`);
      assert.deepEqual(problems, []);
      await context.close();
    });

    await t.test("сервер без Range: фильм загружается целиком; без fetch — честное сообщение, индикатор стоит", async () => {
      routes.set("/build/preview.mp4", film60);
      const { context, problems } = await openPage(browser, at(plain), SIZES[2]);
      let page = context.pages()[0];
      await ready(page);
      let s = await snap(page);
      assert.equal(s.source, "blob");
      await scrollToFrame(page, 145);
      assert.equal(await page.evaluate(() => window.__decodeFrame(document.querySelector("video"))), 145);
      assert.deepEqual(problems, []);
      await context.close();
      const ctx = await browser.newContext({ viewport: SIZES[2] });
      page = await ctx.newPage();
      await page.addInitScript(pageProbe);
      await page.route("**/build/preview.mp4", (route) => (route.request().resourceType() === "fetch" ? route.abort() : route.continue()));
      await page.goto(at(plain));
      await page.waitForFunction(() => document.querySelector(".player").__motionPlayer?.snapshot.seekable === false, null, { timeout: 15000 });
      await page.evaluate(() => { const tr = document.querySelector('[data-role="track"]'); scrollTo(0, 0.5 * (tr.offsetHeight - innerHeight)); });
      await page.waitForTimeout(800);
      s = await snap(page);
      assert.deepEqual([s.frame, s.seeks.issued, s.seekable], [1, 0, false], "индикатор не уходит от показанного кадра");
      assert.equal(await page.evaluate(() => window.__decodeFrame(document.querySelector("video"))), 1);
      assert.equal(await page.locator(".panel").isVisible(), true);
      assert.match(await page.locator('[data-role="source"]').textContent(), /Перемотка недоступна: seekable 0,00 с из 4,80 с/);
      assert.equal(await page.locator(".pick").isVisible(), true, "можно выбрать файл");
      t.diagnostic(`без Range: blob — перемотка есть; без fetch — «${(await page.locator('[data-role="source"]').textContent()).slice(0, 70)}…»`);
      await ctx.close();
    });

    await t.test("без requestVideoFrameCallback: проверенный запасной путь seeked + currentTime", async () => {
      routes.set("/build/preview.mp4", film60);
      const { context, page, problems } = await openPage(browser, at(ranged), SIZES[2], {},
        () => { delete HTMLVideoElement.prototype.requestVideoFrameCallback; });
      await ready(page);
      assert.equal((await snap(page)).frameClock, "seeked + currentTime");
      for (const frame of [145, 82, 208]) {
        await scrollToFrame(page, frame);
        assert.equal(await page.evaluate(() => window.__decodeFrame(document.querySelector("video"))), frame);
      }
      await page.locator(".watch").click();
      await page.waitForTimeout(500);
      const s = await snap(page);
      assert.ok(s.playing && s.frame > 208 && s.presentedSource === "poll", JSON.stringify([s.frame, s.presentedSource]));
      assert.deepEqual(problems, []);
      await context.close();
    });

    await t.test("нет файла: доступная замена — выбор частоты и локальный blob", async () => {
      routes.set("/build/preview.mp4", null);
      const { context, page, problems } = await openPage(browser, at(ranged), SIZES[0]);
      await ready(page, "test");
      assert.equal(await page.locator(".panel").isVisible(), true);
      assert.equal(await page.locator(".testcard").isVisible(), true);
      await scrollToFrame(page, 145);
      assert.equal((await snap(page)).chapterName, "Материал");
      await page.locator('input[name="motion-fps"][value="30"]').check();
      await page.locator('[data-role="file"]').setInputFiles(film30);
      await ready(page);
      let s = await snap(page);
      assert.deepEqual([s.source, s.step, s.maxFrame], ["file", 2, 287]);
      assert.equal(await page.locator(".panel").isVisible(), false, "после замены — снова чистый экран");
      await pressAndSettle(page, "End", 288);
      s = await snap(page);
      assert.deepEqual([s.frame, await page.evaluate(() => window.__decodeFrame(document.querySelector("video")))], [287, 287]);
      assert.deepEqual(problems, []);
      await context.close();
    });

    await t.test("модули на заглушках через ?modules=: scrub — единственный контроллер, снег только в диагностике", async () => {
      routes.set("/build/preview.mp4", film60);
      let { context, page, problems } = await openPage(browser, at(ranged, "?modules=/__stubs__/modules.mjs"), SIZES[2]);
      await ready(page);
      let s = await snap(page);
      assert.deepEqual([s.engine, s.controller, s.tau, s.snow], ["gsap", "gsap-scrub", 0, null], "снег выключен для готового ролика");
      await scrollToFrame(page, 145);
      assert.equal(await page.evaluate(() => window.__decodeFrame(document.querySelector("video"))), 145);
      await context.close();
      ({ context, page, problems } = await openPage(browser, at(ranged, "?modules=/__stubs__/modules.mjs&debug=1&snow=1"), SIZES[2]));
      await ready(page);
      await page.waitForFunction(() => document.querySelector(".player").__motionPlayer.snapshot.snow?.running);
      const hide = (hidden) => page.evaluate((h) => {
        Object.defineProperty(document, "hidden", { configurable: true, get: () => h });
        Object.defineProperty(document, "visibilityState", { configurable: true, get: () => (h ? "hidden" : "visible") });
        document.dispatchEvent(new Event("visibilitychange"));
      }, hidden);
      await hide(true);
      s = await snap(page);
      const first = await page.evaluate(() => ({ lost: window.__renderers[0].lost, disposed: window.__renderers[0].disposed }));
      assert.deepEqual([s.snow, s.frameClockActive, s.looping, first.lost, first.disposed], [null, false, false, true, true], "скрытая вкладка: GPU и обработчики кадра освобождены");
      await hide(false);
      await page.waitForFunction(() => document.querySelector(".player").__motionPlayer.snapshot.snow?.running);
      assert.equal(await page.evaluate(() => window.__renderers.length), 2, "после возврата — новый холст и контекст");
      await page.locator(".watch").click();
      s = await snap(page);
      assert.equal(s.snow.active, false, "при воспроизведении снег гаснет");
      await page.locator(".watch").click();
      await settled(page);
      await page.evaluate(() => document.querySelector(".player").__motionPlayer.destroy());
      const calls = await page.evaluate(() => window.__stubCalls.map((c) => c[0]));
      assert.deepEqual(calls.slice(-2), ["kill", "tween.kill"]);
      assert.equal(await page.evaluate(() => window.__renderers[1].disposed && window.__renderers[1].lost), true);
      assert.equal(await page.evaluate(() => document.querySelector(".player").__motionPlayer), undefined);
      assert.deepEqual(problems, []);
      await context.close();
    });

    await t.test("скрытие вкладки и destroy без модулей: пауза, обработчики сняты", async () => {
      routes.set("/build/preview.mp4", film60);
      const { context, page, problems } = await openPage(browser, at(ranged), SIZES[1]);
      await ready(page);
      await page.locator(".watch").click();
      await page.waitForTimeout(300);
      await page.evaluate(() => {
        Object.defineProperty(document, "hidden", { configurable: true, get: () => true });
        document.dispatchEvent(new Event("visibilitychange"));
      });
      await page.waitForFunction(() => document.querySelector("video").paused);
      const s = await snap(page);
      assert.deepEqual([s.playing, s.frameClockActive, s.hidden], [false, false, true]);
      await page.evaluate(() => {
        Object.defineProperty(document, "hidden", { configurable: true, get: () => false });
        document.dispatchEvent(new Event("visibilitychange"));
        document.querySelector(".player").__motionPlayer.destroy();
      });
      const after = await page.evaluate(() => ({ src: document.querySelector("video").getAttribute("src"), ready: document.querySelector(".player").dataset.ready }));
      assert.deepEqual(after, { src: null, ready: undefined });
      await page.mouse.wheel(0, 400);
      await page.waitForTimeout(200);
      assert.deepEqual(problems, []);
      await context.close();
    });

    await t.test("уменьшение движения: без сглаживания, без анимации жеста и без снега", async () => {
      routes.set("/build/preview.mp4", film60);
      const { context, page, problems } = await openPage(browser, at(ranged, "?modules=/__stubs__/modules.mjs&debug=1&snow=1"), SIZES[0], { reducedMotion: "reduce" });
      await ready(page);
      const s = await snap(page);
      assert.deepEqual([s.reducedMotion, s.tau, s.snow], [true, 0, null]);
      assert.equal(await page.evaluate(() => getComputedStyle(document.querySelector(".hint"), "::after").animationName), "none");
      await scrollToFrame(page, 145);
      assert.equal((await snap(page)).frame, 145);
      assert.deepEqual(problems, []);
      await context.close();
    });

    await t.test("file://: страница открывается без сервера", async () => {
      const { context, page, problems } = await openPage(browser, pathToFileURL(path.join(HERE, "index.html")).href, SIZES[2]);
      await page.waitForFunction(() => ["test", "video"].includes(document.querySelector(".player").dataset.mode));
      await scrollToFrame(page, 217);
      assert.equal((await snap(page)).frame, 217);
      assert.deepEqual(await page.evaluate(() => window.__csp), []);
      assert.deepEqual(problems, []);
      await context.close();
    });

    await t.test("GLSL диагностического снега компилируется в WebGL2 с префиксом ShaderMaterial", async () => {
      const context = await browser.newContext();
      const page = await context.newPage();
      const result = await page.evaluate(compileSnow, { ...P.SNOW_SHADER });
      await context.close();
      assert.ok(result.ok, JSON.stringify(result));
      assert.ok(result.coverage > 0.003 && result.coverage < 0.2, `покрытие ${result.coverage}`);
      assert.ok(result.fall >= 1 && result.fall <= 12, `смещение вниз ${result.fall}px за 0,1 с`);
      assert.equal(result.glError, 0);
    });
  } finally {
    await browser.close();
    ranged.close();
    plain.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------- до и после (MOTION_BEFORE=<коммит>)
// Те же замеры для кода модуля из указанного коммита (git show во временную папку) и для текущего.

const BEFORE = process.env.MOTION_BEFORE || "";
const TECHNICAL = [".hud", ".slider", ".ruler", ".readout", ".file", ".pick", "[data-role=source]", "[data-role=engine]", ".keys"];

async function measureVersion(browser, ranged, plain, at) {
  const result = {};
  const open = async (server, viewport) => {
    const context = await browser.newContext({ viewport });
    const page = await context.newPage();
    await page.addInitScript(pageProbe);
    await page.goto(at(server));
    await page.waitForFunction(() => document.querySelector(".player")?.dataset.mode === "video", null, { timeout: 15000 });
    await page.waitForTimeout(600);
    return { context, page };
  };
  let { context, page } = await open(ranged, { width: 390, height: 844 });
  result.phone = await page.evaluate(() => {
    const v = document.querySelector("video");
    const r = v.getBoundingClientRect();
    const k = getComputedStyle(v).objectFit === "cover" ? Math.max(r.width / v.videoWidth, r.height / v.videoHeight) : Math.min(r.width / v.videoWidth, r.height / v.videoHeight);
    return `${Math.round(v.videoWidth * k)}×${Math.round(v.videoHeight * k)} (${Math.round((100 * v.videoHeight * k) / innerHeight)}% высоты)`;
  });
  await context.close();
  ({ context, page } = await open(ranged, { width: 1440, height: 900 }));
  result.technical = await page.evaluate((selectors) => selectors.filter((sel) => [...document.querySelectorAll(sel)].some((el) => {
    const cs = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    return !el.closest("[hidden]") && cs.display !== "none" && cs.visibility !== "hidden" && r.width > 0 && r.height > 0;
  })).length, TECHNICAL);
  await page.mouse.move(720, 300);
  const gesture = async (act) => {
    await page.evaluate(() => { window.__presented.length = 0; });
    await act();
    await page.waitForTimeout(1500);
    return page.evaluate(() => {
      const final = window.__decodeFrame(document.querySelector("video"));
      const hit = window.__presented.find(([now, pts]) => now > window.__input && Math.round(pts * 60) + 1 === final);
      return hit ? Math.round(hit[0] - window.__input) : null;
    });
  };
  result.wheel = await gesture(() => page.mouse.wheel(0, 100));
  result.jump = await gesture(() => page.keyboard.press("Shift+ArrowRight"));
  result.reversal = await gesture(async () => {
    for (let k = 0; k < 6; k += 1) {
      for (let i = 0; i < 4; i += 1) { await page.mouse.wheel(0, 90); await page.waitForTimeout(12); }
      for (let i = 0; i < 3; i += 1) { await page.mouse.wheel(0, -90); await page.waitForTimeout(12); }
    }
  });
  result.parallel = await page.evaluate(() => window.__seek.max);
  await page.keyboard.press("End");
  await page.waitForTimeout(1800);
  result.end = await page.evaluate(() => `${document.querySelector(".player").__motionPlayer.snapshot.frame}/${window.__decodeFrame(document.querySelector("video"))}`);
  result.scale = await page.evaluate(() => {
    const el = document.querySelector(".slider");
    if (!el) return "нет";
    const max = Number(el.max);
    const step = Number(el.step);
    const last = Number(el.min) + step * Math.floor((max - Number(el.min)) / step);
    return `max ${max}, шаг ${step}, последний кадр ${last}${el.closest("[hidden]") ? " (только в ?debug=1)" : ""}`;
  });
  await context.close();
  const context2 = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page2 = await context2.newPage();
  await page2.addInitScript(pageProbe);
  await page2.route("**/build/preview.mp4", (route) => (route.request().resourceType() === "fetch" ? route.abort() : route.continue()));
  await page2.goto(at(plain));
  await page2.waitForFunction(() => document.querySelector(".player")?.dataset.mode === "video", null, { timeout: 15000 });
  await page2.waitForTimeout(600);
  await page2.evaluate(() => { const tr = document.querySelector('[data-role="track"]'); scrollTo(0, 0.5 * (tr.offsetHeight - innerHeight)); });
  await page2.waitForTimeout(1500);
  result.noRange = await page2.evaluate(() => `индикатор ${document.querySelector(".player").__motionPlayer.snapshot.frame}, на экране ${window.__decodeFrame(document.querySelector("video"))}, currentTime ${document.querySelector("video").currentTime.toFixed(2)}`);
  await context2.close();
  return result;
}

test("браузер · до и после: те же замеры для MOTION_BEFORE и текущего кода", { skip: !(BROWSER && BEFORE) && "включается MOTION_BROWSER=1 MOTION_BEFORE=<коммит>", timeout: 300_000 }, async (t) => {
  let playwright;
  try { playwright = createRequire(import.meta.url)("playwright"); } catch (e) { t.skip(`Playwright недоступен: ${e.message}`); return; }
  const dir = mkdtempSync(path.join(os.tmpdir(), "motion-11-before-"));
  const old = path.join(dir, "site");
  const unit = path.join(old, "units", "11-player");
  spawnSync("mkdir", ["-p", unit]);
  for (const name of ["index.html", "player.mjs", "style.css"]) {
    const run = spawnSync("git", ["-C", ROOT, "show", `${BEFORE}:units/11-player/${name}`], { maxBuffer: 1 << 26 });
    assert.equal(run.status, 0, `git show ${BEFORE}:units/11-player/${name}: ${run.stderr}`);
    writeFileSync(path.join(unit, name), run.stdout);
  }
  const film60 = makeFilm(dir, 60);
  assert.ok(film60, "ffmpeg недоступен");
  const routes = new Map([["/build/preview.mp4", film60]]);
  const browser = await playwright.chromium.launch();
  try {
    for (const [label, root] of [[`до (${BEFORE})`, old], ["после (рабочая копия)", ROOT]]) {
      const ranged = await serve(root, routes, { range: true });
      const plain = await serve(root, routes, { range: false });
      const at = (server) => `http://127.0.0.1:${server.address().port}/units/11-player/index.html`;
      const r = await measureVersion(browser, ranged, plain, at);
      ranged.close();
      plain.close();
      t.diagnostic(`${label}: 390×844 изображение ${r.phone}; 1440×900 служебных элементов ${r.technical}; шкала ${r.scale}; файл 60 к/с End → индикатор/экран ${r.end}; `
        + `без Range и fetch: ${r.noRange}; установление по rVFC: колесо ${r.wheel} мс, Shift+→ ${r.jump} мс, смена направления ×6 ${r.reversal} мс; параллельных seek ${r.parallel}`);
    }
  } finally {
    await browser.close();
    rmSync(dir, { recursive: true, force: true });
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
