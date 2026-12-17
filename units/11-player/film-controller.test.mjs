// Motion · 11 · проверки контроллера показа: node --test units/11-player/film-controller.test.mjs
// Без внешних пакетов и без сети. Медиатракт имитирован: seek, seeked, показ кадра и
// requestVideoFrameCallback происходят только по команде теста, поэтому порядок событий,
// включая поздний seeked и зависшее декодирование, воспроизводим.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { createFilmController, videoSurface, viewSurface, defaultRoute } from "./film-controller.mjs";
import { filmAt, FILM } from "./city-view.mjs";

await import("./player.mjs");
const P = globalThis.MotionPlayer;
const HERE = path.dirname(fileURLToPath(import.meta.url));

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

/** Видео с управляемым декодером. currentTime запускает seek; finishSeek завершает его
 *  (seeking = false, затем seeked); paint показывает декодированный кадр и вызывает
 *  requestVideoFrameCallback; lateSeeked — событие прерванного seek, пришедшее поздно. */
class FakeVideo extends EventTarget {
  constructor({ fps = 60, rvfc = true, jitter = 0 } = {}) {
    super();
    this.fps = fps;
    this.jitter = jitter;
    this.time = 0;
    this.seeking = false;
    this.paused = true;
    this.readyState = 4;
    this.decoded = null;
    this.shown = 0;
    this.presented = 0;
    this.callbacks = new Map();
    this.handle = 0;
    this.log = [];
    this.aborted = 0;
    this.listeners = 0;
    if (!rvfc) {
      this.requestVideoFrameCallback = undefined;
      this.cancelVideoFrameCallback = undefined;
    }
  }
  get currentTime() { return this.time; }
  set currentTime(v) {
    if (this.seeking) this.aborted += 1;
    this.time = v;
    this.seeking = true;
    this.log.push(v);
  }
  addEventListener(type, fn, o) { this.listeners += 1; super.addEventListener(type, fn, o); }
  removeEventListener(type, fn, o) { this.listeners -= 1; super.removeEventListener(type, fn, o); }
  /** paintFirst: кадр уходит композитору раньше события seeked — так ведёт себя Chrome. */
  finishSeek({ paintFirst = false } = {}) {
    if (!this.seeking) return false;
    this.seeking = false;
    this.decoded = Math.floor(this.time * this.fps + 1e-6);
    if (paintFirst) this.paint();
    this.dispatchEvent(new Event("seeked"));
    return true;
  }
  lateSeeked() { this.dispatchEvent(new Event("seeked")); }
  paint() {
    if (this.decoded === null) return false;
    this.shown = this.decoded;
    this.decoded = null;
    this.presented += 1;
    const list = [...this.callbacks.values()];
    this.callbacks.clear();
    for (const cb of list) cb(0, { mediaTime: this.shown / this.fps + this.jitter, presentedFrames: this.presented });
    return true;
  }
  requestVideoFrameCallback(cb) { this.handle += 1; this.callbacks.set(this.handle, cb); return this.handle; }
  cancelVideoFrameCallback(h) { this.callbacks.delete(h); }
}

function manualTimers() {
  let now = 0;
  let id = 0;
  const tasks = new Map();
  return {
    setTimeout(fn, ms) { id += 1; tasks.set(id, { at: now + ms, fn }); return id; },
    clearTimeout(h) { tasks.delete(h); },
    advance(ms) {
      const end = now + ms;
      for (;;) {
        let next = null;
        for (const [h, t] of tasks) if (t.at <= end && (!next || t.at < next[1].at)) next = [h, t];
        if (!next) break;
        tasks.delete(next[0]);
        now = next[1].at;
        next[1].fn();
      }
      now = end;
    },
    get pending() { return tasks.size; },
  };
}

/** Городской ракурс без GPU: seek рисует синхронно, контекст можно потерять и вернуть. */
function fakeView() {
  const subs = new Set();
  let lost = false;
  const view = {
    renders: [],
    shownFrame: null,
    seek(t) {
      if (lost) return { ok: false, reason: "context-lost", rendered: false };
      const f = filmAt(t);
      if (f.kind !== "view") return { ok: true, visible: false, rendered: false, frame: f.frame };
      view.renders.push(f.frame);
      view.shownFrame = f.frame;
      return { ok: true, visible: true, rendered: true, frame: f.frame, t: f.t };
    },
    subscribe(fn) { subs.add(fn); return () => subs.delete(fn); },
    lose() { lost = true; view.shownFrame = null; for (const fn of [...subs]) fn({ type: "lost" }); },
    restore() { lost = false; for (const fn of [...subs]) fn({ type: "restored" }); },
    get subscribers() { return subs.size; },
  };
  return view;
}

/** Экран: стоп-кадр или поверхность с тем кадром, который на ней реально показан. */
function screenOf(view, media) {
  if (view.still) return { still: view.still };
  if (!view.surface) return { empty: true };
  if (view.surface === "city") return { surface: "city", frame: media.city.shownFrame };
  const v = media[view.surface];
  return { surface: view.surface, sourceFrame: v.shown + 1 };
}

/** Нарушение: стоп-кадра нет, а поверхность показывает не тот кадр, о котором объявлено. */
function wrongFrame(view, media) {
  const s = screenOf(view, media);
  if (s.still || s.empty) return false;
  const f = filmAt(view.t);
  if (s.surface === "city") return s.frame !== f.frame;
  return s.sourceFrame !== f.sourceFrame;
}

function rig({ rvfc = true, fps = 60, jitter = 0, stillOnCross = true } = {}) {
  const film = new FakeVideo({ fps, rvfc, jitter });
  const room = new FakeVideo({ fps, rvfc, jitter });
  const city = fakeView();
  const timers = manualTimers();
  const views = [];
  const media = { film, room, city };
  let violations = 0;
  const ctl = createFilmController({
    surfaces: { film: videoSurface(film, { fps }), room: videoSurface(room, { fps }), city: viewSurface(city) },
    onView: (v) => {
      views.push(v);
      if (wrongFrame(v, media)) violations += 1;
    },
    timers,
    stillOnCross,
  });
  const check = () => {
    if (wrongFrame(ctl.view, media)) violations += 1;
  };
  return { ctl, film, room, city, timers, views, media, check, get violations() { return violations; } };
}

/** «До»: прямой подход без правила последнего требования. Каждая команда сразу двигает
 *  носитель, стоп-кадр снимается по первому seeked. Нужен только для сравнения в тесте. */
function naiveController({ film, room, city }) {
  let view = { surface: null, still: null, t: null };
  let issued = 0;
  let completed = 0;
  let maxOpen = 0;
  const media = { film, room };
  for (const [id, v] of Object.entries(media)) {
    v.addEventListener("seeked", () => {
      completed += 1;
      view = { ...view, surface: id, still: null };
    });
  }
  return {
    request(t, { direct = false } = {}) {
      const r = defaultRoute(t);
      if (direct && r.still && r.localFrame === 1) view = { ...view, still: r.still };
      view = { ...view, t: r.t };
      if (r.surface === "city") {
        city.seek(r.t);
        view = { ...view, surface: "city", still: null };
        return;
      }
      media[r.surface].currentTime = (r.sourceFrame - 0.5) / 60;
      issued += 1;
      maxOpen = Math.max(maxOpen, issued - completed);
    },
    get view() { return view; },
    get open() { return issued - completed; },
    get maxOpen() { return maxOpen; },
  };
}

const mid = (frame) => (frame - 0.5) / 60;

// ================================================================ воспроизводимый дефект

test("дефект: поздний seeked — старый планировщик принимает кадр до декодера, videoSurface ждёт показ", () => {
  // До: createSeekScheduler из player.mjs (тот же сценарий, что ниже).
  const v0 = new FakeVideo();
  const old = P.createSeekScheduler(v0, { step: 1, shot: P.filmShot(432) });
  old.request(mid(300));
  v0.finishSeek();
  v0.paint();
  old.request(mid(100));
  old.request(mid(200)); // ждёт
  v0.finishSeek(); // seeked для 100 → планировщик сразу шлёт 200
  v0.paint(); // на экране кадр 100
  v0.lateSeeked(); // запоздавшее событие, пока идёт seek к 200
  const before = { believed: old.stats.shown + 1, onScreen: v0.shown + 1, seeking: v0.seeking };
  assert.deepEqual(before, { believed: 200, onScreen: 100, seeking: true }, "дефект «до» воспроизводится");

  // После: та же последовательность через videoSurface.
  const v1 = new FakeVideo();
  const reports = [];
  const s = videoSurface(v1);
  s.attach((e) => reports.push(e), { timers: manualTimers(), stallMs: 1000, retries: 2 });
  s.present({ token: 1, sourceFrame: 300 });
  v1.finishSeek();
  v1.paint();
  s.present({ token: 2, sourceFrame: 100 });
  s.present({ token: 3, sourceFrame: 200 });
  v1.finishSeek();
  v1.paint();
  v1.lateSeeked();
  assert.deepEqual(reports.map((e) => [e.type, e.token]), [["presented", 1]], "поздний seeked не подтверждает 200");
  assert.equal(v1.shown + 1, 100);
  assert.equal(s.stats.stale, 2, "отброшены поздний seeked и показ прежнего кадра 100");
  v1.finishSeek();
  v1.paint();
  assert.deepEqual(reports.map((e) => [e.type, e.token, e.mediaFrame + 1]), [["presented", 1, 300], ["presented", 3, 200]]);
  assert.equal(s.stats.maxInFlight, 1);
});

test("дефект на экране: прямой переход на 14 — стоп-кадр держится до показа 289, а не до первого seeked", async () => {
  const run = (useNaive) => {
    let ctl;
    let m;
    if (useNaive) {
      m = { film: new FakeVideo(), room: new FakeVideo(), city: fakeView() };
      ctl = naiveController(m);
    } else {
      const R = rig();
      ctl = R.ctl;
      m = R.media;
    }
    let exposures = 0;
    const look = () => {
      if (wrongFrame(ctl.view, m)) exposures += 1;
    };
    const F = m.film;
    ctl.request(4 + 199 / 60); // главная часть, кадр 200
    F.finishSeek(); F.paint(); look();
    ctl.request(14, { direct: true }); look(); // выбор главы
    ctl.request(6); look(); // зритель передумал
    ctl.request(14, { direct: true }); look(); // и вернулся
    F.finishSeek(); look();
    F.paint(); look();
    F.lateSeeked(); look();
    F.finishSeek(); look();
    F.paint(); look();
    F.finishSeek(); look();
    F.paint(); look();
    return { exposures, view: ctl.view, shown: F.shown + 1 };
  };
  const before = run(true);
  const after = run(false);
  assert.ok(before.exposures > 0, `до: неверный кадр без стоп-кадра ${before.exposures} раз`);
  assert.equal(after.exposures, 0);
  assert.equal(after.view.still, null);
  assert.equal(after.view.surface, "film");
  assert.equal(after.shown, 289);
});

// ================================================================ правило последнего требования

test("последнее требование: 100 разнонаправленных команд со случайным медиатрактом", async (t) => {
  const runOurs = () => {
    const R = rig({ jitter: 0.2 / 60 });
    const rnd = prng(1729);
    const promises = [];
    const targets = [];
    let maxMediaInFlight = 0;
    for (let i = 0; i < 100; i += 1) {
      const k = rnd();
      let t;
      let direct = false;
      if (k < 0.12) { t = 14; direct = true; } else if (k < 0.24) { t = 16.4; direct = true; } else if (k < 0.3) { t = 0; } else t = rnd() * 22;
      targets.push(filmAt(t));
      promises.push(R.ctl.request(t, { direct }));
      R.check();
      const steps = Math.floor(rnd() * 4);
      for (let s = 0; s < steps; s += 1) {
        const e = rnd();
        const v = e < 0.5 ? R.film : R.room;
        const a = (e * 2) % 1;
        if (a < 0.45) v.finishSeek(); else if (a < 0.85) v.paint(); else v.lateSeeked();
        R.check();
        maxMediaInFlight = Math.max(maxMediaInFlight, R.ctl.stats.surfaces.film.inFlight, R.ctl.stats.surfaces.room.inFlight);
      }
    }
    for (let k = 0; k < 12; k += 1) {
      for (const v of [R.film, R.room]) { v.finishSeek(); R.check(); v.paint(); R.check(); }
    }
    return { R, promises, targets, maxMediaInFlight };
  };
  const { R, promises, targets, maxMediaInFlight } = runOurs();
  const results = await Promise.all(promises);
  const last = targets[targets.length - 1];
  const ok = results.filter((r) => r.ok);
  const reasons = results.reduce((m, r) => ({ ...m, [r.ok ? "ok" : r.reason]: (m[r.ok ? "ok" : r.reason] || 0) + 1 }), {});
  assert.equal(results.length, 100, "каждое требование закрыто ровно один раз");
  assert.equal(results[99].ok, true, "последнее требование выполнено");
  assert.equal(R.ctl.view.frame, last.frame);
  assert.equal(R.ctl.view.still, null);
  assert.equal(R.violations, 0, "ни разу не показан чужой кадр без стоп-кадра");
  assert.equal(R.ctl.stats.maxOpen, 1, "незакрытых требований не больше одного");
  assert.equal(maxMediaInFlight <= 1, true);
  assert.equal(R.ctl.stats.surfaces.film.maxInFlight <= 1 && R.ctl.stats.surfaces.room.maxInFlight <= 1, true);
  assert.equal(R.film.aborted + R.room.aborted, 0, "seek не прерывали друг друга");
  // Дрейф времени: подтверждённый момент равен запрошенному, кадр на экране — кадру момента.
  const drift = Math.max(...ok.map((r) => Math.abs(r.t - filmAt(r.t).t)));
  assert.equal(drift, 0);
  const shownLast = last.kind === "view" ? R.city.shownFrame : R[last.source].shown + 1;
  assert.equal(shownLast, last.kind === "view" ? last.frame : last.sourceFrame);
  assert.equal(R.timers.pending, 0, "после установления нет живых таймеров");

  // До: те же команды и тот же генератор событий без правила последнего требования.
  const film = new FakeVideo({ jitter: 0.2 / 60 });
  const room = new FakeVideo({ jitter: 0.2 / 60 });
  const city = fakeView();
  const naive = naiveController({ film, room, city });
  const rnd = prng(1729);
  let exposures = 0;
  const look = () => { if (wrongFrame(naive.view, { film, room, city })) exposures += 1; };
  for (let i = 0; i < 100; i += 1) {
    const k = rnd();
    let t;
    let direct = false;
    if (k < 0.12) { t = 14; direct = true; } else if (k < 0.24) { t = 16.4; direct = true; } else if (k < 0.3) { t = 0; } else t = rnd() * 22;
    naive.request(t, { direct });
    look();
    const steps = Math.floor(rnd() * 4);
    for (let s = 0; s < steps; s += 1) {
      const e = rnd();
      const v = e < 0.5 ? film : room;
      const a = (e * 2) % 1;
      if (a < 0.45) v.finishSeek(); else if (a < 0.85) v.paint(); else v.lateSeeked();
      look();
    }
  }
  t.diagnostic(`до/после: неверных показов ${exposures}/${R.violations}; незакрытых seek в пике ${naive.maxOpen}/${R.ctl.stats.surfaces.film.maxInFlight}; прерванных seek ${film.aborted + room.aborted}/0; итоги ${JSON.stringify(reasons)}; seek ${R.ctl.stats.surfaces.film.seeks + R.ctl.stats.surfaces.room.seeks} на 100 команд`);
  assert.ok(exposures > 0 && naive.maxOpen > 1, "у прямого подхода дефект воспроизводится");
});

test("последнее требование: смена цели во время seek — один seek в работе, потом сразу последняя цель", () => {
  const R = rig();
  R.ctl.request(4.5);
  R.ctl.request(5.5);
  R.ctl.request(7.25);
  assert.equal(R.film.log.length, 1, "второй и третий — только цель, не seek");
  R.film.finishSeek();
  assert.equal(R.film.log.length, 2);
  assert.equal(Math.floor(R.film.log[1] * 60), filmAt(7.25).sourceFrame - 1);
  R.film.paint(); // показан кадр 4,5 с — это не подтверждение
  assert.equal(R.ctl.view.surface, null);
  R.film.finishSeek();
  R.film.paint();
  assert.equal(R.ctl.view.frame, filmAt(7.25).frame);
  assert.equal(R.ctl.stats.superseded, 2);
});

test("зависшее декодирование: два повтора, затем stalled; стоп-кадр остаётся, новое требование проходит", async () => {
  const R = rig();
  R.ctl.request(5); R.film.finishSeek(); R.film.paint();
  const p = R.ctl.request(14, { direct: true });
  assert.equal(R.ctl.view.still, "14");
  R.timers.advance(1500); // seeked не пришёл
  R.timers.advance(1500);
  assert.equal(R.film.log.length, 4, "исходный seek и два повтора");
  R.timers.advance(1500);
  const r = await p;
  assert.deepEqual([r.ok, r.reason], [false, "stalled"]);
  assert.equal(R.ctl.view.still, "14", "без подтверждения стоп-кадр не снимается");
  assert.equal(R.timers.pending, 0);
  // Декодер ожил: поздний кадр ещё может подтвердить последнюю цель.
  R.film.finishSeek();
  R.film.paint();
  assert.equal(R.ctl.view.still, null);
  assert.equal(R.film.shown + 1, 289);
  // Новое требование после зависания работает как обычно.
  const q = R.ctl.request(6.5);
  R.film.finishSeek(); R.film.paint();
  assert.equal((await q).ok, true);
  assert.equal(R.violations, 0);
});

test("зависание показа: seeked пришёл, кадр не показан — повтор seek со сдвигом внутри кадра", () => {
  const R = rig();
  R.ctl.request(14, { direct: true });
  R.film.finishSeek(); // декодер ответил, но кадр не дошёл до экрана
  R.timers.advance(1500);
  assert.equal(R.film.log.length, 2);
  const [a, b] = R.film.log;
  assert.equal(Math.floor(a * 60), Math.floor(b * 60), "повтор внутри того же кадра");
  assert.notEqual(a, b);
  R.film.finishSeek();
  R.film.paint();
  assert.equal(R.ctl.view.still, null);
});

test("прямой переход на 16,4: ракурс рисуется синхронно, стоп-кадр снимается в том же шаге", async () => {
  const R = rig();
  const p = R.ctl.request(16.4, { direct: true });
  const r = await p;
  assert.equal(r.ok, true);
  const stills = R.views.map((v) => v.still);
  assert.deepEqual(stills, ["16.4", null], "стоп-кадр показан до отрисовки и снят после неё");
  assert.equal(R.city.renders.at(-1), filmAt(16.4).frame);
  assert.equal(R.ctl.view.surface, "city");
});

test("потеря WebGL: стоп-кадр закрывает ракурс, требования ждут, после восстановления — последнее", async () => {
  const R = rig();
  await R.ctl.request(18);
  assert.equal(R.ctl.view.surface, "city");
  R.city.lose();
  assert.equal(R.ctl.view.still, "16.4", "пустой холст не показывается");
  const a = R.ctl.request(19);
  const b = R.ctl.request(20.5);
  assert.equal((await a).reason, "superseded");
  assert.equal(R.city.renders.at(-1), filmAt(18).frame, "во время потери не рисуем");
  R.city.restore();
  const rb = await b;
  assert.equal(rb.ok, true);
  assert.equal(R.ctl.view.still, null);
  assert.equal(R.city.shownFrame, filmAt(20.5).frame);
  // Потеря без активного требования: после восстановления тот же кадр перерисован и подтверждён.
  R.city.lose();
  assert.ok(R.ctl.view.still);
  R.city.restore();
  assert.equal(R.ctl.view.still, null);
  assert.equal(R.city.shownFrame, filmAt(20.5).frame);
  assert.equal(R.ctl.state.lost.length, 0);
});

test("повторный вход: request из onView и из обработчика события — без рекурсии, побеждает последнее", async () => {
  const film = new FakeVideo();
  const room = new FakeVideo();
  const city = fakeView();
  let depth = 0;
  let maxDepth = 0;
  let nested = 0;
  let ctl = null;
  ctl = createFilmController({
    surfaces: { film: videoSurface(film), room: videoSurface(room), city: viewSurface(city) },
    timers: manualTimers(),
    onView: (v) => {
      depth += 1;
      maxDepth = Math.max(maxDepth, depth);
      if (nested < 500 && v.surface === "city") {
        nested += 1;
        ctl.request(1 + (nested % 3) * 0.5); // каждый показ ракурса тут же просит новый момент
      }
      depth -= 1;
    },
  });
  const first = ctl.request(0.25);
  assert.equal(maxDepth, 1, "onView не вызывается изнутри самого себя");
  assert.equal(nested, 500);
  assert.equal((await first).ok, true);
  assert.equal(ctl.view.frame, filmAt(1 + (500 % 3) * 0.5).frame);
  assert.ok(ctl.stats.maxQueue <= 3, `очередь ${ctl.stats.maxQueue}`);
  assert.equal(ctl.stats.maxOpen, 1);
});

test("отмена: поздние события отменённого перехода отброшены, экран возвращается к подтверждённому кадру", async () => {
  const R = rig();
  await (async () => { const p = R.ctl.request(6); R.film.finishSeek(); R.film.paint(); return p; })();
  const jump = R.ctl.request(14, { direct: true });
  assert.equal(R.ctl.view.still, "14");
  const back = R.ctl.cancel();
  assert.deepEqual(await jump, { ok: false, reason: "cancelled", t: 14 });
  R.film.finishSeek(); // seek к 289 закончился — уже никому не нужен
  R.film.paint();
  R.film.finishSeek(); // возврат к кадру 6 с
  R.film.paint();
  const rb = await back;
  assert.equal(rb.ok, true);
  assert.equal(R.ctl.view.still, null);
  assert.equal(R.ctl.view.frame, filmAt(6).frame);
  assert.equal(R.film.shown + 1, filmAt(6).sourceFrame);
  assert.equal(R.violations, 0);
  assert.equal(R.timers.pending, 0);
});

test("повтор dispose: второй вызов ничего не делает, обещания закрыты, слушатели сняты", async () => {
  const R = rig();
  const p = R.ctl.request(14, { direct: true });
  assert.equal(R.film.listeners > 0, true);
  assert.equal(R.ctl.dispose(), true);
  assert.equal(R.ctl.dispose(), false);
  assert.deepEqual(await p, { ok: false, reason: "disposed", t: 14 });
  assert.equal(R.film.listeners, 0);
  assert.equal(R.room.listeners, 0);
  assert.equal(R.city.subscribers, 0);
  assert.equal(R.timers.pending, 0);
  R.film.finishSeek(); R.film.paint(); // поздние события после dispose не трогают состояние
  assert.equal((await R.ctl.request(5)).reason, "disposed");
});

test("переход при воспроизведении через 14: стоп-кадр, пока видео фильма не показало кадр", () => {
  const R = rig();
  R.ctl.request(13.95); R.room.finishSeek(); R.room.paint();
  assert.equal(R.ctl.view.surface, "room");
  R.ctl.request(14 + 1 / 60); // второй кадр крупного плана: идём по фильму, не прыжком
  assert.equal(R.ctl.view.still, "14");
  R.film.finishSeek(); R.film.paint();
  assert.equal(R.ctl.view.still, null);
  assert.equal(R.ctl.view.surface, "film");
  assert.equal(R.violations, 0);
  // Без перехода между поверхностями стоп-кадр не нужен.
  R.ctl.request(14 + 3 / 60);
  assert.equal(R.ctl.view.still, null);
});

test("сетка 30 fps: нечётные кадры источника, середина интервала, подтверждение по mediaTime", () => {
  const R = rig({ fps: 30 });
  R.ctl.request(14, { direct: true });
  assert.equal(R.film.log[0], (144 + 0.5) / 30, "кадр 289 → кадр 144 файла 30 fps");
  R.film.finishSeek(); R.film.paint();
  assert.equal(R.ctl.view.still, null);
  R.ctl.request(14 + 1 / 60); // кадр 290 на сетке 30 fps — тот же кадр файла
  assert.equal(R.film.log.length, 1, "тот же кадр файла: нового seek нет");
});

test("без requestVideoFrameCallback: подтверждение по seeked при seeking = false и readyState ≥ 2", () => {
  const R = rig({ rvfc: false });
  R.ctl.request(14, { direct: true });
  R.film.lateSeeked();
  assert.equal(R.ctl.view.still, "14");
  R.film.finishSeek();
  assert.equal(R.ctl.view.still, null);
});

test("без внешних входов: нет поверхностей — честный отказ без исключений", async () => {
  const ctl = createFilmController();
  assert.deepEqual(await ctl.request(2), { ok: false, reason: "no-surface", t: 2 });
  assert.deepEqual(await ctl.request(14, { direct: true }), { ok: false, reason: "no-surface", t: 14 });
  assert.equal(ctl.view.still, "14", "стоп-кадр остаётся: подтверждать нечем");
  assert.equal(ctl.dispose(), true);
});

test("шкала: склейки 14 и 16,4 — целые кадры, монтаж двух мест без промежуточного пролёта", () => {
  assert.deepEqual(FILM.segments.map((s) => [s.id, s.first, s.last]), [
    ["city", 1, 240], ["main", 241, 528], ["room", 529, 840], ["closeup", 841, 984], ["street", 985, 1320],
  ]);
  const before = defaultRoute(16.4 - 1 / 60);
  const after = defaultRoute(16.4);
  assert.deepEqual([before.surface, before.sourceFrame], ["film", 432]);
  assert.deepEqual([after.surface, after.segment, after.localFrame], ["city", "street", 1]);
  assert.equal(defaultRoute(14).sourceFrame, 289);
  assert.equal(defaultRoute(14 - 1 / 60).surface, "room");
  for (let f = 1; f <= FILM.frames; f += 1) {
    const r = defaultRoute((f - 1) / 60);
    assert.equal(r.frame, f);
  }
});

test("модуль контроллера автономен: нет сети, DOM и циклов requestAnimationFrame", () => {
  const src = readFileSync(path.join(HERE, "film-controller.mjs"), "utf8").replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
  for (const bad of ["fetch(", "XMLHttpRequest", "document.", "window.", "requestAnimationFrame", "import(", "localStorage", "WebSocket"]) {
    assert.equal(src.includes(bad), false, bad);
  }
});

test("Chrome: кадр показан раньше seeked — подтверждение без зависания и без лишних таймеров", async () => {
  const R = rig();
  const p = R.ctl.request(14, { direct: true });
  R.film.finishSeek({ paintFirst: true });
  assert.equal(R.ctl.view.still, null, "обратный вызов кадра взведён с момента seek: показ не пропущен");
  const r = await p;
  assert.equal(r.ok, true);
  assert.equal(R.film.shown + 1, 289);
  assert.equal(R.timers.pending, 0);
  // Серия переходов в том же порядке событий.
  for (const t of [5, 15.5, 6.25, 14]) {
    const q = R.ctl.request(t, { direct: t === 14 });
    R.film.finishSeek({ paintFirst: true });
    assert.equal(R.ctl.view.frame, filmAt(t).frame, `t=${t}`);
    assert.equal((await q).ok, true, `t=${t}`);
  }
  assert.equal(R.violations, 0);
});

test("чужой seek между требованиями: кадр не подтверждается по устаревшему знанию о показанном", () => {
  const R = rig();
  R.ctl.request(6);
  R.film.finishSeek();
  R.film.paint();
  const known = R.film.shown;
  // Видео сдвинул кто-то другой (например, прежний плеер на том же элементе), адаптер этого не видел.
  R.film.currentTime = 7.5;
  R.film.finishSeek();
  R.film.paint();
  assert.notEqual(R.film.shown, known);
  R.ctl.request(14, { direct: true });
  R.ctl.request(6); // назад к кадру, который адаптер считал показанным
  R.film.finishSeek(); // seek к 289 закончился, сразу уходит seek к 6 с
  R.film.finishSeek(); // seeked для 6 с пришёл раньше показа
  assert.equal(R.violations, 0, "до показа кадр 6 с не объявлен");
  assert.equal(R.ctl.view.still, "14", "до показа экран закрыт стоп-кадром");
  R.film.paint();
  assert.equal(R.ctl.view.frame, filmAt(6).frame);
  assert.equal(R.film.shown + 1, filmAt(6).sourceFrame);
  assert.equal(R.violations, 0);
});
