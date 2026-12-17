// Motion · 11 · Контроллер показа: «последнее требование выигрывает».
//
// Отдельный от плеера и от разметки модуль. Он решает, какую поверхность показывать — видео
// фильма, видео комнаты или городской ракурс, — и когда снимать стоп-кадр. Элементы страницы он
// не создаёт и не трогает: интегратор получает состояние в onView и переключает свои элементы.
//
// Правила:
//   - каждое требование получает номер, события старых номеров отбрасываются;
//   - в работе не больше одного seek на видео, в очереди только последняя цель;
//   - поздний seeked (пока идёт новый seek) не подтверждает кадр;
//   - стоп-кадр на 14 и 16,4 при прямом переходе показывается сразу и снимается только после
//     подтверждённой отрисовки нужного кадра (requestVideoFrameCallback или синхронный рендер);
//   - зависшее декодирование повторяется ограниченное число раз, затем требование помечается
//     stalled, а стоп-кадр остаётся;
//   - потеря WebGL закрывает ракурс стоп-кадром до восстановления и перерисовки;
//   - повторный вход (request из onView или из обработчика события) ставится в очередь без рекурсии;
//   - отмена возвращает экран к последнему подтверждённому кадру.
//
// Пример:
//   import { createFilmController, videoSurface, viewSurface } from "./film-controller.mjs";
//   const ctl = createFilmController({
//     surfaces: { film: videoSurface(filmVideo), room: videoSurface(roomVideo), city: viewSurface(cityView) },
//     onView: ({ surface, still }) => { /* показать свой элемент surface и свой стоп-кадр still */ },
//   });
//   ctl.request(14, { direct: true });  // выбор главы: стоп-кадр «14» сразу, затем видео

import { filmAt } from "./city-view.mjs";

const finite = (v, fallback = 0) => (Number.isFinite(v) ? v : fallback);

/** Маршрут момента t: какая поверхность и какой кадр её источника. */
export function defaultRoute(t) {
  const f = filmAt(t);
  return {
    t: f.t,
    frame: f.frame,
    segment: f.segment,
    surface: f.kind === "view" ? "city" : f.source,
    sourceFrame: f.sourceFrame,
    localFrame: f.localFrame,
    still: f.still,
  };
}

function defaultTimers() {
  return {
    setTimeout: (fn, ms) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id) => globalThis.clearTimeout(id),
  };
}

// ---------------------------------------------------------------- видео

/** Видео как поверхность. Кадры источника нумеруются в исходных 60 fps; для файла 30 fps
 *  доступны нечётные кадры. Seek идёт в середину интервала кадра. Подтверждение — только
 *  показанный кадр: mediaTime из requestVideoFrameCallback, без него — seeked при seeking = false
 *  и readyState ≥ 2. */
export function videoSurface(video, { fps = 60, useVideoFrameCallback = true } = {}) {
  const rate = fps === 30 ? 30 : 60;
  const rvfc = useVideoFrameCallback && video && typeof video.requestVideoFrameCallback === "function";
  const mediaIndex = (frame) => (rate === 60 ? frame - 1 : Math.floor((frame - 1) / 2));
  const seekTime = (k) => (k + 0.5) / rate;
  const indexAtTime = (t) => Math.floor(finite(t, -1) * rate + 1e-6);
  const indexAtPts = (t) => Math.round(finite(t, -1) * rate);
  const stats = { seeks: 0, inFlight: 0, maxInFlight: 0, coalesced: 0, stale: 0, stalls: 0, retries: 0, confirmed: 0, attached: false };

  let report = null;
  let env = null;
  let target = null; // { token, k, attempts }
  let flight = null; // { k }
  let shown = -1; // показанный кадр, подтверждённый этим адаптером
  let handle = 0;
  let watch = null;

  const clearWatch = () => {
    if (watch !== null && env) env.timers.clearTimeout(watch);
    watch = null;
  };
  const armWatch = () => {
    clearWatch();
    if (env) watch = env.timers.setTimeout(onStall, env.stallMs);
  };
  const cancelFrame = () => {
    if (handle && typeof video.cancelVideoFrameCallback === "function") video.cancelVideoFrameCallback(handle);
    handle = 0;
  };

  function confirm(k, via) {
    clearWatch();
    shown = k;
    const t = target;
    if (!t || t.k !== k) return;
    stats.confirmed += 1;
    if (report) report({ type: "presented", token: t.token, mediaFrame: k, via });
  }

  function issue() {
    cancelFrame();
    const t = target;
    flight = { k: t.k };
    shown = -1; // декодер покажет новый кадр, которого мы можем не увидеть: прежнее знание сбрасывается
    stats.seeks += 1;
    stats.inFlight = 1;
    stats.maxInFlight = Math.max(stats.maxInFlight, 1);
    // Повтор слегка сдвигает время внутри того же кадра, чтобы декодер начал заново.
    const nudge = t.attempts ? ((t.attempts % 2 ? 1 : -1) * 0.25) / rate : 0;
    video.currentTime = seekTime(t.k) + nudge;
    armWatch();
  }

  function awaitPaint(landed) {
    if (landed === shown) {
      confirm(landed, "same-frame"); // кадр уже на экране: нового кадра не будет
      return;
    }
    if (rvfc) {
      handle = video.requestVideoFrameCallback(onFrame);
      armWatch();
      return;
    }
    if (video.readyState >= 2) confirm(landed, "seeked");
    else armWatch();
  }

  function onFrame(now, meta) {
    handle = 0;
    const k = indexAtPts(meta && Number.isFinite(meta.mediaTime) ? meta.mediaTime : video.currentTime);
    if (!target) {
      shown = k;
      return;
    }
    if (k === target.k) {
      confirm(k, "rvfc");
      return;
    }
    // Кадр, показанный до нашего seek: подтверждением он не считается.
    shown = k;
    stats.stale += 1;
    if (flight || video.seeking) return;
    if (indexAtTime(video.currentTime) === target.k) {
      handle = video.requestVideoFrameCallback(onFrame);
      armWatch();
    } else {
      issue();
    }
  }

  function onSeeked() {
    if (!flight || video.seeking) {
      // Чужой или поздний seeked: пока идёт более новый seek, кадр не подтверждается.
      stats.stale += 1;
      return;
    }
    const landed = indexAtTime(video.currentTime);
    flight = null;
    stats.inFlight = 0;
    clearWatch();
    if (!target) return;
    if (landed !== target.k) {
      issue(); // за время seek цель сменилась: побеждает последняя
      return;
    }
    awaitPaint(landed);
  }

  function onStall() {
    watch = null;
    if (!target || !env) return;
    stats.stalls += 1;
    if (target.attempts < env.retries) {
      // Ни seeked, ни нужного кадра: тот же кадр запрашивается заново, счёт ведётся на цель.
      target.attempts += 1;
      stats.retries += 1;
      flight = null;
      stats.inFlight = 0;
      issue();
      return;
    }
    if (report) report({ type: "stalled", token: target.token });
  }

  const onPlay = () => {
    shown = -1; // при воспроизведении показанный кадр меняется без нас
  };
  const onError = () => {
    if (target && report) report({ type: "failed", token: target.token, reason: "media-error" });
  };

  return {
    kind: "video",
    stats,
    attach(fn, environment) {
      report = fn;
      env = environment;
      video.addEventListener("seeked", onSeeked);
      video.addEventListener("play", onPlay);
      video.addEventListener("error", onError);
      stats.attached = true;
    },
    present(req) {
      const k = mediaIndex(Math.max(1, Math.round(finite(req.sourceFrame, 1))));
      target = { token: req.token, k, attempts: 0 };
      if (flight) {
        stats.coalesced += 1; // seek в работе: по seeked возьмём последнюю цель
        return;
      }
      cancelFrame();
      clearWatch();
      if (!video.paused) shown = -1;
      if (!video.seeking && shown === k && indexAtTime(video.currentTime) === k) {
        confirm(k, "shown");
        return;
      }
      issue();
    },
    cancel(token) {
      if (target && target.token === token) {
        target = null;
        cancelFrame();
        if (!flight) clearWatch();
      }
    },
    detach() {
      cancelFrame();
      clearWatch();
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("play", onPlay);
      video.removeEventListener("error", onError);
      report = null;
      target = null;
      flight = null;
      stats.inFlight = 0;
      stats.attached = false;
    },
  };
}

// ---------------------------------------------------------------- городской ракурс

/** Городской ракурс (createCityView) как поверхность: seek рисует синхронно, поэтому кадр
 *  подтверждается сразу после отрисовки; потерю и восстановление WebGL сообщает subscribe. */
export function viewSurface(view) {
  const stats = { renders: 0, failures: 0, lost: 0, restored: 0 };
  let report = null;
  let unsubscribe = null;
  return {
    kind: "view",
    stats,
    attach(fn) {
      report = fn;
      if (view && typeof view.subscribe === "function") {
        unsubscribe = view.subscribe((e) => {
          if (!report) return;
          if (e.type === "lost") {
            stats.lost += 1;
            report({ type: "lost" });
          } else if (e.type === "restored") {
            stats.restored += 1;
            report({ type: "restored" });
          }
        });
      }
    },
    present(req) {
      const r = view.seek(req.t);
      if (r && r.ok && r.rendered) {
        stats.renders += 1;
        if (report) report({ type: "presented", token: req.token, frame: r.frame });
        return;
      }
      stats.failures += 1;
      if (report) report({ type: r && r.reason === "context-lost" ? "lost" : "failed", token: req.token, reason: r ? r.reason : "no-view" });
    },
    cancel() {},
    detach() {
      if (unsubscribe) unsubscribe();
      unsubscribe = null;
      report = null;
    },
  };
}

// ---------------------------------------------------------------- контроллер

/** Контроллер навигации по фильму. request(t, { direct }) возвращает обещание, которое
 *  выполняется один раз: { ok: true } после подтверждённого кадра, иначе { ok: false, reason }
 *  со значением superseded, cancelled, stalled, failed, no-surface или disposed. */
export function createFilmController(options = {}) {
  const {
    surfaces = {},
    route = defaultRoute,
    onView = null,
    stillOnCross = true,
    crossFrames = 6,
    timers = defaultTimers(),
    stallMs = 1500,
    retries = 2,
  } = options;

  let disposed = false;
  let latest = 0; // номер последнего требования
  let current = null; // последнее начатое требование
  let confirmed = null; // последний подтверждённый кадр
  let view = { surface: null, still: null, reason: null, t: null, frame: null, segment: null };
  const lost = new Set();
  const queue = [];
  let pumping = false;
  const stats = {
    requests: 0, superseded: 0, cancelled: 0, confirmed: 0, stale: 0, stalled: 0, failed: 0,
    open: 0, maxOpen: 0, views: 0, stillShown: 0, stillHidden: 0, queued: 0, maxQueue: 0,
  };

  // Очередь без рекурсии: событие или требование внутри обработчика ждёт конца текущего шага.
  function pump(job) {
    queue.push(job);
    stats.queued += 1;
    stats.maxQueue = Math.max(stats.maxQueue, queue.length);
    if (pumping) return;
    pumping = true;
    try {
      while (queue.length) queue.shift()();
    } finally {
      pumping = false;
    }
  }

  function setView(next) {
    const same = Object.keys(next).every((k) => next[k] === view[k]);
    if (same) return;
    if (next.still && !view.still) stats.stillShown += 1;
    if (!next.still && view.still) stats.stillHidden += 1;
    view = next;
    stats.views += 1;
    if (typeof onView === "function") {
      try {
        onView({ ...view });
      } catch {
        // ошибка интегратора не ломает очередь
      }
    }
  }

  function settle(req, result) {
    if (req.settled) return;
    req.settled = true;
    stats.open -= 1;
    req.resolve(result);
  }

  function present(req) {
    const r = req.route;
    const surface = surfaces[r.surface];
    if (!surface) {
      settle(req, { ok: false, reason: "no-surface", t: req.t });
      return;
    }
    if (lost.has(r.surface)) {
      // Ракурс без контекста: стоп-кадр закрывает пустой холст, рисуем после восстановления.
      if (view.surface === r.surface || view.still) {
        setView({ ...view, still: view.still || r.still || `lost:${r.segment}`, reason: view.still ? view.reason : "lost" });
      }
      return;
    }
    surface.present({ token: req.token, t: r.t, frame: r.frame, sourceFrame: r.sourceFrame, segment: r.segment });
  }

  function begin(req) {
    if (disposed) {
      settle(req, { ok: false, reason: "disposed", t: req.t });
      return;
    }
    if (req.token !== latest) {
      // Пока требование ждало в очереди, пришло более новое: в носители оно не уходит.
      if (!req.settled) {
        stats.superseded += 1;
        settle(req, { ok: false, reason: "superseded", t: req.t });
      }
      return;
    }
    if (current && !current.confirmed) {
      if (!current.settled) {
        stats.superseded += 1;
        settle(current, { ok: false, reason: "superseded", t: current.t });
      }
      const prev = surfaces[current.route.surface];
      if (prev && current.route.surface !== req.route.surface && typeof prev.cancel === "function") prev.cancel(current.token);
    }
    current = req;
    const r = req.route;
    const atCut = r.still && r.localFrame === 1;
    const crossing = stillOnCross && r.still && view.surface !== null && view.surface !== r.surface && r.localFrame <= crossFrames;
    if ((req.direct && atCut) || crossing) {
      // Резкий стоп-кадр: сразу, без перехода, в том же синхронном шаге.
      setView({ ...view, still: r.still, reason: req.direct ? "cut" : "cross", t: r.t, frame: r.frame, segment: r.segment });
      if (req.settled) return; // onView успел запросить новый момент: этот в носитель не уходит
    }
    present(req);
  }

  function confirm(req) {
    req.confirmed = true;
    stats.confirmed += 1;
    const r = req.route;
    confirmed = { t: r.t, frame: r.frame, surface: r.surface, segment: r.segment };
    // Сначала требование закрывается, потом onView: новый request из onView уже не застанет
    // два открытых требования.
    settle(req, { ok: true, t: r.t, frame: r.frame, surface: r.surface, segment: r.segment });
    setView({ surface: r.surface, still: null, reason: null, t: r.t, frame: r.frame, segment: r.segment });
  }

  function handle(id, e) {
    if (disposed) return;
    const fresh = current && e.token === current.token && current.route.surface === id && !current.confirmed;
    switch (e.type) {
      case "presented":
        if (!fresh) {
          stats.stale += 1;
          return;
        }
        confirm(current);
        return;
      case "stalled":
      case "failed":
        if (!fresh) {
          stats.stale += 1;
          return;
        }
        if (e.type === "stalled") stats.stalled += 1;
        else stats.failed += 1;
        current.stalled = true; // цель остаётся: поздний кадр ещё может её подтвердить
        settle(current, { ok: false, reason: e.type, detail: e.reason || null, t: current.t });
        return;
      case "lost":
        lost.add(id);
        if (view.surface === id || (current && current.route.surface === id && !current.confirmed)) {
          const seg = view.surface === id ? view.segment : current.route.segment;
          const still = view.still || (current && current.route.surface === id && current.route.still) || `lost:${seg}`;
          setView({ ...view, still, reason: view.still ? view.reason : "lost" });
        }
        return;
      case "restored": {
        lost.delete(id);
        if (current && current.route.surface === id && !current.confirmed) {
          present(current);
        } else if (view.surface === id && confirmed && confirmed.surface === id) {
          // Холст восстановлен: тот же кадр перерисовывается, стоп-кадр снимается после рендера.
          latest += 1;
          const req = makeRequest(confirmed.t, false, latest, true);
          begin(req);
        }
        return;
      }
      default:
        stats.stale += 1;
    }
  }

  for (const [id, surface] of Object.entries(surfaces)) {
    if (surface && typeof surface.attach === "function") {
      surface.attach((e) => pump(() => handle(id, e)), { timers, stallMs, retries });
    }
  }

  function makeRequest(t, direct, token, internal = false) {
    let resolve;
    const promise = new Promise((res) => {
      resolve = res;
    });
    stats.open += 1;
    stats.maxOpen = Math.max(stats.maxOpen, stats.open);
    return { token, t, route: route(t), direct: Boolean(direct), resolve, promise, settled: false, confirmed: false, internal };
  }

  return {
    request(t, { direct = false } = {}) {
      if (disposed) return Promise.resolve({ ok: false, reason: "disposed", t: finite(Number(t), 0) });
      stats.requests += 1;
      latest += 1;
      // Предыдущее требование, ещё ждущее в очереди, закрывается сразу: незакрытым остаётся одно.
      for (const job of queue) if (job.req && !job.req.settled) {
        stats.superseded += 1;
        settle(job.req, { ok: false, reason: "superseded", t: job.req.t });
      }
      if (current && !current.confirmed && !current.settled) {
        stats.superseded += 1;
        settle(current, { ok: false, reason: "superseded", t: current.t });
      }
      const req = makeRequest(finite(Number(t), 0), direct, latest);
      const job = () => begin(req);
      job.req = req;
      pump(job);
      return req.promise;
    },
    /** Отмена текущего перехода: поздние события отбрасываются, экран возвращается к
     *  последнему подтверждённому кадру (стоп-кадр снимается после его отрисовки). */
    cancel() {
      if (disposed) return Promise.resolve({ ok: false, reason: "disposed" });
      let done;
      const back = new Promise((res) => {
        done = res;
      });
      pump(() => {
        if (disposed || !current || current.confirmed) {
          done({ ok: true, reason: "idle" });
          return;
        }
        const req = current;
        stats.cancelled += 1;
        if (!req.settled) settle(req, { ok: false, reason: "cancelled", t: req.t });
        const surface = surfaces[req.route.surface];
        if (surface && typeof surface.cancel === "function") surface.cancel(req.token);
        latest += 1;
        current = null;
        if (view.still && confirmed) {
          const revert = makeRequest(confirmed.t, false, latest, true);
          revert.promise.then(done);
          begin(revert);
        } else {
          if (view.still) setView({ ...view, reason: "cancelled" });
          done({ ok: true, reason: "cancelled" });
        }
      });
      return back;
    },
    /** Перерисовать подтверждённый кадр (например, после смены размера холста). */
    refresh() {
      if (disposed || !confirmed) return Promise.resolve({ ok: false, reason: disposed ? "disposed" : "idle" });
      if (current && !current.confirmed) return current.promise;
      latest += 1;
      const req = makeRequest(confirmed.t, false, latest, true);
      pump(() => begin(req));
      return req.promise;
    },
    dispose() {
      if (disposed) return false;
      disposed = true;
      queue.length = 0;
      if (current && !current.settled) settle(current, { ok: false, reason: "disposed", t: current.t });
      for (const surface of Object.values(surfaces)) {
        if (surface && typeof surface.detach === "function") surface.detach();
      }
      return true;
    },
    get view() {
      return { ...view };
    },
    get state() {
      return {
        disposed,
        target: current ? { t: current.t, frame: current.route.frame, surface: current.route.surface, confirmed: current.confirmed, stalled: Boolean(current.stalled) } : null,
        confirmed: confirmed && { ...confirmed },
        lost: Array.from(lost),
      };
    },
    get stats() {
      const media = {};
      for (const [id, s] of Object.entries(surfaces)) if (s && s.stats) media[id] = { ...s.stats };
      return { ...stats, surfaces: media };
    },
  };
}
