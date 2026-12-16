// Motion · 11 · Управление фильмом. Раунд 2: сайт как один непрерывный план.
//
// Файл работает двумя способами: как обычный <script> (index.html открывается прямо с диска,
// file://, без сервера) и как ES-модуль (node --test). Поэтому в нём нет export: API
// публикуется как globalThis.MotionPlayer. Внешних зависимостей нет. GSAP, ScrollTrigger и
// Three.js приходят только аргументами mount(root, { gsap, ScrollTrigger, THREE }).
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
  // hero — spec.continuity.hero; в старой схеме без continuity работает этот резерв.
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
    hero: { center: [3.4, 2.38, 1.34], radius: 0.085 },
  });

  // Точки интереса из режиссёрского плана (spec.continuity: остров, шов камня, шпон).
  const POINTS = deepFreeze({
    island: [-2.2, 3.65, 0.92],
    seam: [-0.72, 5.6, 1.0],
    veneer: [1.5, 5.6, 1.0],
  });

  const CHAPTERS = deepFreeze([
    { state: "shell", name: "Бетон" },
    { state: "drawing", name: "Чертёж" },
    { state: "finish", name: "Материал" },
    { state: "home", name: "Дом" },
  ]);
  const STATE_LABELS = deepFreeze(Object.fromEntries(CHAPTERS.map((c) => [c.state, c.name])));
  const DEFAULT_SRC = "../../build/preview.mp4";
  const SMOOTH_TAU = 0.12;      // с: единственный контроллер цели без GSAP (плавная остановка)
  const SCRUB_SECONDS = 0.5;    // с: единственный контроллер цели с GSAP (числовой scrub)
  const IDLE_BEFORE_SNOW = 0.6; // с без ввода до появления диагностического снега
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
  /** Непрерывная позиция в исходных кадрах: кадр f занимает [f, f + 1). */
  const positionAt = (t, shot = SHOT) => 1 + clampTime(t, shot) * shot.fps;

  /** Сетка видео: шаг 2 оставляет нечётные кадры 1, 3, … 287 (30 fps), шаг 1 — все 288. */
  function gridIndex(frame, step = SHOT.previewStep, shot = SHOT) {
    return Math.floor((clamp(Math.round(finite(frame, 1)), 1, shot.frames) - 1) / step);
  }
  const gridFrame = (frame, step = SHOT.previewStep, shot = SHOT) => 1 + step * gridIndex(frame, step, shot);
  const gridCount = (step = SHOT.previewStep, shot = SHOT) => Math.ceil(shot.frames / step);
  /** Последний доступный кадр: 288 при 60 fps, 287 при 30 fps. */
  const lastGridFrame = (step = SHOT.previewStep, shot = SHOT) => 1 + step * (gridCount(step, shot) - 1);

  /** Шаг сетки по частоте файла. По длине 4,8 с частоту не определить, её передают явно. */
  function stepForFps(fps, shot = SHOT) {
    const n = Number(fps);
    if (n === shot.fps) return 1;
    if (n === shot.fps / shot.previewStep) return shot.previewStep;
    throw new RangeError(`частота ${fps}: поддерживаются ${shot.fps} и ${shot.fps / shot.previewStep} к/с`);
  }
  const fpsForStep = (step, shot = SHOT) => shot.fps / step;

  /** Время носителя для позиции k сетки — середина её интервала [k, k + 1) · step / fps.
   *  Середина не зависит от округления меток времени в контейнере. */
  const seekTime = (k, step = SHOT.previewStep, shot = SHOT) => ((k + 0.5) * step) / shot.fps;

  /** Метка показанного кадра (PTS из requestVideoFrameCallback) → середина этого кадра. */
  const ptsToTime = (pts, shot = SHOT) => (clamp(Math.round(finite(pts) * shot.fps), 0, shot.frames - 1) + 0.5) / shot.fps;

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

  /** x, y, z и горизонтальный сдвиг объектива, как contract.pose(frame). Кадр может быть дробным. */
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

  /** Координаты кадра от левого верхнего угла, как contract.project; третье значение —
   *  масштаб (доля ширины кадра на метр на глубине точки). mirror — отражение в плоскости y=0. */
  function project(frame, point, { mirror = false, aspect = 16 / 9, shot = SHOT } = {}) {
    const [x, y, z, shift] = pose(frame, shot);
    const [px, py, pz] = point;
    const depth = (mirror ? -py : py) - y;
    if (!(depth > 0)) throw new RangeError("точка позади камеры");
    const scale = shot.camera.lens / (depth * shot.camera.sensor);
    return [0.5 - shift + (px - x) * scale, 0.5 - (pz - z) * scale * aspect, scale];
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

  // ---------------------------------------------------------------- главы и кадрирование

  /** Дробные кадры, где ось внутренней стойки проходит середину кадра (81,25 / 144,5 / 207,75). */
  function crossings(shot = SHOT) {
    return shot.edges.slice(1, -1).map((edge) => {
      let lo = 1;
      let hi = shot.frames;
      for (let i = 0; i < 64; i += 1) {
        const mid = (lo + hi) / 2;
        if (screenX(mid, edge, shot) > 0.5) lo = mid;
        else hi = mid;
      }
      return (lo + hi) / 2;
    });
  }
  const CROSSINGS = Object.freeze(crossings());

  /** Глава по дробной позиции: меняется ровно при пересечении центра стойкой. */
  function chapterAt(position, cuts = CROSSINGS) {
    let i = 0;
    while (i < cuts.length && position >= cuts[i]) i += 1;
    return i;
  }

  /** Границы глав в кадрах и заполнение четырёх отрезков пути (0…1). */
  const chapterBounds = (cuts = CROSSINGS, shot = SHOT) => [1, ...cuts, shot.frames];
  function chapterFill(position, cuts = CROSSINGS, shot = SHOT) {
    const b = chapterBounds(cuts, shot);
    return CHAPTERS.map((_, i) => clamp((position - b[i]) / (b[i + 1] - b[i]), 0, 1));
  }

  /** Монотонная кубическая интерполяция (Fritsch–Carlson): без выбросов между опорами. */
  function monotoneCubic(xs, ys) {
    const n = xs.length;
    const d = [];
    const m = new Array(n).fill(0);
    for (let i = 0; i < n - 1; i += 1) d.push((ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]));
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for (let i = 1; i < n - 1; i += 1) m[i] = d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2;
    for (let i = 0; i < n - 1; i += 1) {
      if (d[i] === 0) { m[i] = 0; m[i + 1] = 0; continue; }
      const a = m[i] / d[i];
      const b = m[i + 1] / d[i];
      const s = a * a + b * b;
      if (s > 9) { const k = 3 / Math.sqrt(s); m[i] = k * a * d[i]; m[i + 1] = k * b * d[i]; }
    }
    return (x) => {
      if (!(x > xs[0])) return ys[0];
      if (x >= xs[n - 1]) return ys[n - 1];
      let i = 0;
      while (x > xs[i + 1]) i += 1;
      const h = xs[i + 1] - xs[i];
      const t = (x - xs[i]) / h;
      const t2 = t * t;
      const t3 = t2 * t;
      return (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h * m[i]
        + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h * m[i + 1];
    };
  }

  /** Опоры кадрирования: стойка в центре в моменты смены главы, между ними — точки плана:
   *  силуэт острова (115), шов камня рядом со шпоном (173), золотой шар (250, 279, 288). */
  function focusKeys(shot = SHOT, cuts = CROSSINGS) {
    const u = (f, p) => project(f, p, { shot })[0];
    const hero = shot.hero.center;
    return [
      [1, 0.5],
      [cuts[0], 0.5],
      [115, u(115, POINTS.island)],
      [cuts[1], 0.5],
      [173, 0.6 * u(173, POINTS.seam) + 0.4 * u(173, POINTS.veneer)],
      [cuts[2], 0.5],
      [250, u(250, hero)],
      [279, u(279, hero)],
      [shot.frames, u(shot.frames, hero)],
    ];
  }
  const FOCUS_KEYS = Object.freeze(focusKeys().map((k) => Object.freeze(k)));
  const focusCurve = monotoneCubic(FOCUS_KEYS.map((k) => k[0]), FOCUS_KEYS.map((k) => k[1]));
  /** Горизонтальная точка интереса (доля ширины кадра), которую кадрирование держит в центре. */
  const focusAt = (position) => clamp(focusCurve(finite(position, 1)), 0, 1);

  /** Положение кадра в окне. cover — фильм на всю высоту с object-position к точке интереса,
   *  contain — вся сцена целиком. left/top/width/height в пикселях окна. */
  function fitFrame(width, height, { mode = "cover", focus = 0.5, aspect = 16 / 9 } = {}) {
    const w = Math.max(1, finite(width, 1));
    const h = Math.max(1, finite(height, 1));
    const fh = mode === "contain" ? Math.min(w / aspect, h) : Math.max(w / aspect, h);
    const fw = fh * aspect;
    let positionX = 0.5;
    if (mode !== "contain" && fw - w > 0.5) positionX = clamp((focus * fw - w / 2) / (fw - w), 0, 1);
    return { mode, width: fw, height: fh, left: (w - fw) * positionX, top: (h - fh) / 2, positionX, focus, viewport: [w, h] };
  }
  const toViewport = (fit, u, v) => [fit.left + u * fit.width, fit.top + v * fit.height];

  /** Прямоугольник золотого шара в окне (для проверки, что интерфейс его не закрывает). */
  function heroRect(position, fit, shot = SHOT) {
    const [u, v, s] = project(position, shot.hero.center, { shot });
    const [x, y] = toViewport(fit, u, v);
    const r = shot.hero.radius * s * fit.width;
    return { x, y, r, left: x - r, right: x + r, top: y - r, bottom: y + r };
  }

  /** Левая кромка стойки edge в окне: за неё уходит начальная надпись. */
  function postEdgeX(position, edge, fit, shot = SHOT) {
    return fit.left + (screenX(position, edge, shot) - postWidthAt(position, shot) / 2) * fit.width;
  }

  // ---------------------------------------------------------------- прокрутка и перемотка

  /** Доля пройденного трека; перепрокрутка за краями зажимается. */
  function scrollProgress(scrollY, trackTop, trackHeight, viewport) {
    const range = trackHeight - viewport;
    if (!(range > 0)) return 0;
    return clamp((finite(scrollY) - trackTop) / range, 0, 1);
  }

  const scrollYFor = (progress, trackTop, trackHeight, viewport) =>
    trackTop + clamp(finite(progress), 0, 1) * Math.max(0, trackHeight - viewport);

  /** Длина диапазона перемотки, с. Пустой seekable или [0, 0] без Range дают 0. */
  function seekableSpan(media) {
    const r = media && media.seekable;
    if (!r || !r.length) return 0;
    try {
      return Math.max(0, r.end(r.length - 1) - r.start(0));
    } catch {
      return 0;
    }
  }

  /** Перемотка возможна, если seekable покрывает ролик без последнего кадра. */
  function canSeek(media, shot = SHOT) {
    const d = finite(media && media.duration, 0);
    return d > 0 && seekableSpan(media) >= Math.min(d, durationOf(shot)) - 1 / shot.fps;
  }

  // ---------------------------------------------------------------- один контроллер цели

  /** Следящий фильтр первого порядка — единственный контроллер цели без GSAP. Не зависит
   *  от частоты кадров и не проскакивает цель, поэтому прокрутка мягко останавливается и
   *  разворачивается без отскока. minSpeed (с/с) срезает медленный хвост экспоненты: подход
   *  к цели не медленнее воспроизведения (1 с фильма за 1 с), остановка как у паузы.
   *  follow() пропускает непрерывную прокрутку без задержки (её уже сглаживает браузер),
   *  а скачок больше passThrough ведёт плавно. С GSAP постоянная 0: цель ведёт scrub. */
  function createFollower({ tau = SMOOTH_TAU, epsilon = 0.25 / SHOT.fps, min = 0, max = durationOf(), minSpeed = 1,
    passThrough = 3 / SHOT.fps } = {}) {
    let value = min;
    let target = min;
    let direction = 0;
    let tween = null;
    return {
      get value() { return value; },
      get target() { return target; },
      get direction() { return direction; },
      get settled() { return value === target; },
      get tau() { return tau; },
      get easing() { return Boolean(tween); },
      setTau(next) { tau = Math.max(0, finite(next)); },
      /** Мгновенно переставить и значение, и цель. */
      jump(v) { tween = null; value = target = clamp(finite(v), min, max); },
      /** Переставить значение, сохранив цель (после остановки воспроизведения). */
      place(v) { tween = null; value = clamp(finite(v), min, max); },
      /** Плавный проход к цели за duration секунд (разгон и торможение): возврат к первому кадру. */
      ease(v, duration) {
        target = clamp(finite(v), min, max);
        const sign = Math.sign(target - value);
        if (sign) direction = sign;
        tween = duration > 0 && value !== target ? { from: value, t: 0, duration } : null;
        if (!tween) value = target;
      },
      setTarget(v) {
        tween = null;
        target = clamp(finite(v), min, max);
        const sign = Math.sign(target - value);
        if (sign) direction = sign;
      },
      /** Ввод прокрутки: "direct" — без задержки, "glide" — через фильтр. */
      follow(v) {
        tween = null;
        const next = clamp(finite(v), min, max);
        if (Math.abs(target - value) <= passThrough && Math.abs(next - target) <= passThrough) {
          const sign = Math.sign(next - value);
          if (sign) direction = sign;
          value = target = next;
          return "direct";
        }
        this.setTarget(next);
        return "glide";
      },
      /** Шаг на dt секунд. Возвращает true, если значение изменилось. */
      step(dt) {
        if (value === target) return false;
        if (tween) {
          tween.t += Math.max(0, finite(dt));
          const k = clamp(tween.t / tween.duration, 0, 1);
          const e = k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;
          value = k >= 1 ? target : tween.from + (target - tween.from) * e;
          if (k >= 1) tween = null;
          return true;
        }
        const gap = target - value;
        const span = Math.max(0, finite(dt));
        const k = tau > 0 ? 1 - Math.exp(-span / tau) : 1;
        let move = gap * k;
        const floor = tau > 0 ? minSpeed * span : 0;
        if (Math.abs(move) < floor) move = Math.sign(gap) * Math.min(floor, Math.abs(gap));
        let next = value + move;
        if (Math.abs(target - next) < epsilon) next = target;
        const moved = next !== value;
        value = next;
        return moved;
      },
    };
  }

  // ---------------------------------------------------------------- seek без дублей

  /** Не больше одного seek в работе и одного ожидающего (побеждает последний). Запрос
   *  позиции сетки, которая уже показана, ищется или ждёт, ничего не отправляет. Каждый
   *  ответ сверяется с запросом: если время не изменилось (сервер без Range), вызывается
   *  onFailure — индикатор не должен уходить от реально показанного кадра. */
  function createSeekScheduler(media, { step = SHOT.previewStep, shot = SHOT, onFailure = null,
    tolerance = (0.5 * step) / shot.fps } = {}) {
    let shown = -1;
    let inFlight = -1;
    let pending = -1;
    let last = gridCount(step, shot) - 1;
    let issued = 0;
    let skipped = 0;
    let failures = 0;
    let streak = 0;
    let maxInFlight = 0;
    let requested = Number.NaN;
    let disabled = false;
    const history = [];

    const issue = (k) => {
      inFlight = k;
      issued += 1;
      maxInFlight = Math.max(maxInFlight, 1);
      history.push(k);
      if (history.length > 64) history.shift();
      requested = seekTime(k, step, shot);
      media.currentTime = requested;
    };
    const onSeeked = () => {
      if (inFlight < 0) return; // seek не от планировщика, например перед воспроизведением
      const landed = finite(media.currentTime, -1);
      const k = inFlight;
      inFlight = -1;
      if (Math.abs(landed - requested) > tolerance) {
        failures += 1;
        streak += 1;
        shown = landed >= 0 ? gridIndex(frameAt(landed, shot), step, shot) : -1;
        pending = -1;
        if (onFailure) onFailure({ requested, landed, streak, failures });
        return;
      }
      streak = 0;
      shown = k;
      const next = pending;
      pending = -1;
      if (next >= 0 && next !== shown && !disabled) issue(next);
    };
    media.addEventListener("seeked", onSeeked);

    return {
      /** "issued" | "queued" | "skipped" | "disabled" */
      request(time) {
        if (disabled) return "disabled";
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
      /** Принять фактически показанную позицию (по rVFC), когда seek не в работе. */
      observe(k) { if (inFlight < 0) shown = k; },
      /** Остановить перемотку, когда она недоступна: запросы больше не уходят в носитель. */
      disable() { disabled = true; pending = -1; },
      get busy() { return inFlight >= 0; },
      get disabled() { return disabled; },
      get stats() {
        return { issued, skipped, shown, inFlight, pending, last, failures, streak, maxInFlight, history: history.slice() };
      },
      destroy() { media.removeEventListener("seeked", onSeeked); },
    };
  }

  // ---------------------------------------------------------------- показанный кадр

  /** Время реально показанного кадра. requestVideoFrameCallback даёт mediaTime (PTS) и счётчик
   *  presentedFrames; проверенный запасной путь — событие seeked и опрос currentTime в кадре
   *  во время воспроизведения. onFrame(time, count, source) получает середину кадра. */
  function createFrameClock(video, onFrame, { useVideoFrameCallback = true, shot = SHOT } = {}) {
    const rvfc = useVideoFrameCallback && typeof video.requestVideoFrameCallback === "function";
    let handle = 0;
    let active = false;
    let count = 0;
    const arm = () => {
      if (active && rvfc && !handle) handle = video.requestVideoFrameCallback(onVideoFrame);
    };
    function onVideoFrame(now, meta) {
      handle = 0;
      count = finite(meta && meta.presentedFrames, count + 1);
      onFrame(ptsToTime(finite(meta && meta.mediaTime, video.currentTime), shot), count, "rvfc");
      arm();
    }
    const onSeeked = () => {
      if (rvfc || !active) return;
      count += 1;
      onFrame(finite(video.currentTime), count, "seeked");
    };
    video.addEventListener("seeked", onSeeked);
    return {
      get mode() { return rvfc ? "requestVideoFrameCallback" : "seeked + currentTime"; },
      get count() { return count; },
      get active() { return active; },
      start() { active = true; arm(); },
      stop() {
        active = false;
        if (handle && typeof video.cancelVideoFrameCallback === "function") video.cancelVideoFrameCallback(handle);
        handle = 0;
      },
      /** Запасной путь при воспроизведении: время берётся у самого видео в кадре отрисовки. */
      poll() {
        if (!rvfc && active) onFrame(finite(video.currentTime), count, "poll");
      },
      destroy() {
        this.stop();
        video.removeEventListener("seeked", onSeeked);
      },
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

  /** Подключаемый режим: прогресс фильма ведёт ScrollTrigger со scrub — это единственный
   *  контроллер цели, собственный фильтр в этом режиме выключен. Одна прокси-анимация на
   *  весь трек, без pin (кадр держит CSS sticky). null без gsap или ScrollTrigger. */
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
  // ---------------------------------------------------------------- снег (Three.js, только диагностика)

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
   *  В готовом ролике осадки уже есть, поэтому слой создаётся только по явному запросу
   *  диагностики. Цикл работает на паузе и останавливается после затухания; destroy
   *  освобождает буферы, программу и сам WebGL-контекст. null без THREE, WebGL или при
   *  prefers-reduced-motion. */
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
        if (typeof renderer.forceContextLoss === "function") renderer.forceContextLoss();
        renderer.dispose();
      },
    };
  }

  // ---------------------------------------------------------------- заглушка фильма (тест времени)

  const CARD = deepFreeze({
    colors: { shell: "#40454b", drawing: "#192028", finish: "#3a332c", home: "#45382b" },
    ink: "#eae3d7",
    post: "#0c0e11",
    gold: "#b39257",
    letterbox: "#121519",
  });

  const fmtSeconds = (t, digits = 3) => `${t.toFixed(digits).replace(".", ",")} с`;

  /** Узор панели привязан к её левой стойке, поэтому движется вместе с камерой. */
  function paintPattern(g, state, anchor, r, unit) {
    const right = r.left + r.width;
    const bottom = r.top + r.height;
    const line = (x0, y0, x1, y1) => { g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); };
    g.lineWidth = Math.max(1, unit * 0.018);
    if (state === "shell") {
      g.strokeStyle = "rgba(234,227,215,0.09)";
      for (let y = r.top + r.height / 6; y < bottom; y += r.height / 6) line(r.left, y, right, y);
      g.fillStyle = "rgba(0,0,0,0.24)";
      for (let x = anchor + unit; x < right; x += unit * 2) {
        if (x < r.left - unit) continue;
        for (let y = r.top + r.height / 12; y < bottom; y += r.height / 6) {
          g.beginPath(); g.arc(x, y, unit * 0.05, 0, Math.PI * 2); g.fill();
        }
      }
    } else if (state === "drawing") {
      for (let i = 0, x = anchor; x < right; i += 1, x += unit / 2) {
        if (x < r.left - unit) continue;
        g.strokeStyle = i % 4 === 0 ? "rgba(234,227,215,0.26)" : "rgba(234,227,215,0.08)";
        line(x, r.top, x, bottom);
      }
      for (let j = 0, y = bottom; y > r.top; j += 1, y -= unit / 2) {
        g.strokeStyle = j % 4 === 0 ? "rgba(234,227,215,0.26)" : "rgba(234,227,215,0.08)";
        line(r.left, y, right, y);
      }
    } else {
      if (state === "home") {
        const glow = g.createRadialGradient(r.left + r.width * 0.62, bottom, 0, r.left + r.width * 0.62, bottom, r.height * 0.9);
        glow.addColorStop(0, "rgba(255,196,128,0.22)");
        glow.addColorStop(1, "rgba(255,196,128,0)");
        g.fillStyle = glow;
        g.fillRect(r.left, r.top, r.width, r.height);
      }
      for (let i = 0, x = anchor; x < right; i += 1, x += unit / 3) {
        if (x < r.left - unit) continue;
        g.strokeStyle = `rgba(0,0,0,${0.05 + (0.05 * ((i * 7) % 5)) / 4})`;
        line(x, r.top, x, bottom);
      }
    }
  }

  /** Рисует заглушку фильма для режима замены файла: этапы по spans, стойки с тонким
   *  просветом, золотой шар по continuity.hero. fit — положение кадра в холсте, как у видео
   *  (cover или contain); без fit кадр 16:9 занимает весь холст. Видны кадры сетки step. */
  function drawTestCard(g, w, h, t, { step = SHOT.previewStep, reducedMotion = false, direction = 0, fit = null, shot = SHOT } = {}) {
    const frame = gridFrame(frameAt(t, shot), step, shot);
    const r = fit ? { left: fit.left, top: fit.top, width: fit.width, height: fit.height } : { left: 0, top: 0, width: w, height: h };
    const visible = spans(frame, shot);
    const unit = r.width / 16;
    g.save();
    g.fillStyle = CARD.letterbox;
    g.fillRect(0, 0, w, h);
    g.beginPath();
    g.rect(r.left, r.top, r.width, r.height);
    g.clip();
    for (const s of visible) {
      const x0 = r.left + s.from * r.width;
      const x1 = r.left + s.to * r.width;
      g.fillStyle = CARD.colors[s.state];
      g.fillRect(x0, r.top, x1 - x0, r.height);
      g.save();
      g.beginPath();
      g.rect(x0, r.top, x1 - x0, r.height);
      g.clip();
      paintPattern(g, s.state, r.left + screenX(frame, shot.edges[shot.states.indexOf(s.state)], shot) * r.width, r, unit);
      g.restore();
    }
    const [u, v, scale] = project(frame, shot.hero.center, { shot });
    const hero = [r.left + u * r.width, r.top + v * r.height, shot.hero.radius * scale * r.width];
    if (hero[0] + hero[2] > r.left && hero[0] - hero[2] < r.left + r.width) {
      const ball = g.createRadialGradient(hero[0] - hero[2] * 0.35, hero[1] - hero[2] * 0.4, hero[2] * 0.1, hero[0], hero[1], hero[2]);
      ball.addColorStop(0, "#f3dfae");
      ball.addColorStop(0.45, CARD.gold);
      ball.addColorStop(1, "#4d3a1c");
      g.fillStyle = ball;
      g.beginPath();
      g.arc(hero[0], hero[1], hero[2], 0, Math.PI * 2);
      g.fill();
    }
    const pw = postWidthAt(frame, shot) * r.width;
    for (const edge of shot.edges) {
      const x = r.left + screenX(frame, edge, shot) * r.width;
      if (x + pw / 2 < r.left || x - pw / 2 > r.left + r.width) continue;
      g.fillStyle = CARD.post;
      g.fillRect(x - pw / 2, r.top, pw, r.height);
      g.fillStyle = "rgba(234,227,215,0.35)"; // тонкий светлый просвет на ребре профиля
      g.fillRect(x - pw / 2, r.top, Math.max(1, pw * 0.06), r.height);
    }
    g.restore();
    // Синхрометка теста времени на каждой целой секунде (кадры 1, 61, 121, 181, 241) — в центре кадра,
    // как вспышка классического теста синхронности; сведения о кадре показывают статус и HUD.
    const sync = (frame - 1) % shot.fps < step;
    if (sync && !reducedMotion) {
      const ring = Math.max(10, Math.min(w, h) * 0.035);
      g.save();
      g.strokeStyle = CARD.gold;
      g.lineWidth = Math.max(2, ring * 0.18);
      g.beginPath();
      g.arc(w / 2, h / 2, ring, 0, Math.PI * 2);
      g.stroke();
      g.restore();
    }
    const arrow = direction > 0 ? "▶" : direction < 0 ? "◀" : "";
    const label = `${arrow ? `${arrow} ` : ""}тест времени · ${timecode(timeOf(frame, shot), shot)} · кадр ${frame}/${shot.frames}`;
    return { frame, sync, label, states: visible.map((s) => s.state), hero };
  }

  // ---------------------------------------------------------------- плеер

  const REQUIRED_ROLES = ["track", "frame", "video"];
  const OPTIONAL_ROLES = ["stage", "testcard", "snow", "hud", "play", "slider", "ruler", "readout", "file", "source",
    "engine", "intro", "path", "chapter", "hint", "restart", "framing", "panel", "fps", "snow-toggle"];

  /** Шаг сетки из настроек: fps (60 или 30) важнее videoStep первого раунда. */
  function resolveStep(options, shot = SHOT) {
    if (options.fps !== undefined && options.fps !== null && options.fps !== "") return stepForFps(options.fps, shot);
    if (options.videoStep !== undefined) return clamp(Math.round(finite(Number(options.videoStep), shot.previewStep)), 1, shot.frames);
    return shot.previewStep;
  }

  /** Первый кадр сетки не раньше дробной позиции x (начало главы). */
  const firstGridFrameFrom = (x, step, shot = SHOT) => clamp(1 + step * Math.ceil((x - 1) / step - EPS), 1, lastGridFrame(step, shot));

  /** Подключить плеер к разметке index.html. options: { fps (60|30) или videoStep (1|2), src,
   *  debug, snow, reducedMotion, gsap, ScrollTrigger, THREE, modulesError }. Без модулей —
   *  обычная прокрутка; снег только при snow: true. */
  function mount(root, options = {}) {
    if (!root || !root.ownerDocument) throw new TypeError("MotionPlayer.mount: нужен корневой элемент");
    if (root.__motionPlayer) return root.__motionPlayer;
    const doc = root.ownerDocument;
    const win = doc.defaultView;
    const shot = SHOT;
    const D = durationOf(shot);
    let step = resolveStep(options, shot);
    const debug = Boolean(options.debug);
    const el = {};
    for (const role of [...REQUIRED_ROLES, ...OPTIONAL_ROLES]) el[role] = root.querySelector(`[data-role="${role}"]`);
    for (const role of REQUIRED_ROLES) {
      if (!el[role]) throw new Error(`MotionPlayer.mount: нет элемента data-role="${role}"`);
    }
    const stageEl = el.stage || el.frame;
    const motionQuery = typeof win.matchMedia === "function" ? win.matchMedia("(prefers-reduced-motion: reduce)") : null;
    const forcedMotion = typeof options.reducedMotion === "boolean";
    let reduced = forcedMotion ? options.reducedMotion : Boolean(motionQuery && motionQuery.matches);
    const follower = createFollower({ tau: SMOOTH_TAU, max: D });
    const clock = createTestClock(() => win.performance.now());
    const beeper = createBeeper(win);
    const offs = [];
    const on = (target, type, fn, opts) => {
      if (!target) return;
      target.addEventListener(type, fn, opts);
      offs.push(() => target.removeEventListener(type, fn, opts));
    };
    const state = {
      mode: "loading",
      playing: false,
      stopping: false,
      inputDuringStop: false,
      intent: 0,
      presented: frameMid(1),
      presentedPts: 0,
      presentedCount: 0,
      presentedSource: "",
      frame: 0,
      chapter: -1,
      fit: null,
      fitMode: "cover",
      objectPosition: "",
      direction: "",
      dirty: true,
      lastInput: -Infinity,
      inputAt: 0,
      settling: false,
      settleMs: null,
      syncY: Number.NaN,
      metrics: { top: 0, height: 0, viewport: 1, stageW: 1, stageH: 1 },
      intro: null,
      raf: 0,
      lastTick: 0,
      scheduler: null,
      objectUrl: null,
      label: "",
      loadKind: "url",
      fade: 0,
      snowOn: false,
      snowWanted: Boolean(options.snow),
      snowSuspended: false,
      destroyed: false,
      hidden: Boolean(doc.hidden),
      seekable: null,
      blobTried: false,
      blobLoading: false,
      gridRepeats: 0,
      playDeltas: [],
      fileFps: 0,
      sourceText: "",
      adoptUntil: 0,
      rewinding: false,
      meter: { frames: 0, since: 0, value: 0 },
      aspect: 16 / 9,
    };
    let adapter = null;
    let snow = null;

    root.dataset.debug = String(debug);
    root.dataset.fit = state.fitMode;
    root.dataset.fps = String(fpsForStep(step));

    // --- подписи, шкала диагностики, выбор частоты
    const setSource = (text) => {
      state.sourceText = text;
      if (el.source) el.source.textContent = text;
    };
    const configureSlider = () => {
      if (!el.slider) return;
      el.slider.min = "1";
      el.slider.max = String(lastGridFrame(step));
      el.slider.step = String(step);
    };
    const buildRuler = () => {
      if (!el.ruler) return;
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
    const syncFpsInputs = () => {
      if (!el.fps) return;
      for (const input of el.fps.querySelectorAll("input[type=radio]")) input.checked = Number(input.value) === fpsForStep(step);
    };
    const describeEngines = () => {
      const scroll = adapter
        ? `цель ведёт GSAP ScrollTrigger, scrub ${reduced ? "без задержки" : fmtSeconds(SCRUB_SECONDS, 1)}`
        : `цель ведёт прокрутка${reduced ? " без сглаживания" : `, сглаживание ${fmtSeconds(SMOOTH_TAU, 2)}`}`;
      let flakes = "снег выключен (в фильме он уже есть)";
      if (snow) flakes = "диагностический снег Three.js";
      else if (state.snowWanted && reduced) flakes = "снег выключен: уменьшение движения";
      else if (state.snowWanted && !options.THREE) flakes = "снег: Three.js не передан";
      else if (state.snowWanted && !state.hidden) flakes = "снег недоступен: нет WebGL";
      const extra = (options.modulesError ? ` · модули не подключены: ${options.modulesError}` : "")
        + (options.configError ? ` · ${options.configError}` : "");
      if (el.engine) el.engine.textContent = `${scroll} · ${flakes}${extra}`;
      root.dataset.engine = adapter ? "gsap" : "native";
      root.dataset.snow = snow ? "three" : "off";
      root.dataset.reducedMotion = String(reduced);
    };
    const syncPanel = () => {
      const open = debug || state.mode === "test" || state.seekable === false;
      root.dataset.panel = open ? "open" : "closed";
      if (el.panel) el.panel.hidden = !open;
    };

    // --- измерения: только чтение раскладки, по изменению размеров
    const measure = () => {
      const track = el.track.getBoundingClientRect();
      const stage = stageEl.getBoundingClientRect();
      state.metrics = { top: track.top + win.scrollY, height: track.height, viewport: win.innerHeight,
        stageW: stage.width, stageH: stage.height };
      if (el.intro) {
        const r = el.intro.getBoundingClientRect();
        state.intro = { left: r.left - stage.left, right: r.right - stage.left, width: r.width };
      }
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
    const canvasRatio = () => Math.min(win.devicePixelRatio || 1, 2);
    const resizeCanvases = () => {
      const ratio = canvasRatio();
      const w = Math.max(1, Math.round(state.metrics.stageW * ratio));
      const h = Math.max(1, Math.round(state.metrics.stageH * ratio));
      if (el.testcard && (el.testcard.width !== w || el.testcard.height !== h)) {
        el.testcard.width = w;
        el.testcard.height = h;
        state.dirty = true;
      }
      if (snow) snow.resize(state.metrics.stageW, state.metrics.stageH);
    };

    // --- снег: только по запросу диагностики, GPU освобождается при скрытии
    const ensureSnow = () => {
      const want = state.snowWanted && !reduced && Boolean(options.THREE) && !state.hidden && !state.destroyed;
      if (want && !snow && el.snow) {
        if (el.snow.dataset.used === "true") {
          const fresh = el.snow.cloneNode(false); // потерянный контекст не восстанавливаем: новый холст
          el.snow.replaceWith(fresh);
          el.snow = fresh;
        }
        snow = createSnowLayer({ THREE: options.THREE, canvas: el.snow, reducedMotion: reduced, pixelRatio: win.devicePixelRatio || 1 });
        if (snow) {
          el.snow.dataset.used = "true";
          snow.resize(state.metrics.stageW, state.metrics.stageH);
        }
        state.snowOn = false;
      } else if (!want && snow) {
        snow.destroy();
        snow = null;
        state.snowOn = false;
      }
      if (el["snow-toggle"]) {
        el["snow-toggle"].hidden = !options.THREE;
        el["snow-toggle"].setAttribute("aria-pressed", String(state.snowWanted));
      }
      describeEngines();
    };

    // --- цикл
    const wake = () => {
      if (!state.raf && !state.destroyed && !state.hidden) state.raf = win.requestAnimationFrame(tick);
    };
    const markInput = () => {
      const now = win.performance.now();
      state.lastInput = now;
      state.inputAt = now;
      state.settling = true;
      state.adoptUntil = 0;
      if (snow && state.snowOn) {
        state.snowOn = false;
        snow.setActive(false);
      }
    };
    const mediaTime = () => (state.mode === "video" ? el.video.currentTime : clock.time());
    /** Позиция остановки — реально показанный кадр. После паузы currentTime может отличаться
     *  от последнего показанного кадра на 1–2 кадра в любую сторону (проверено по пикселям). */
    const stopTime = () => (state.mode === "video" && state.presentedCount > 0 ? state.presented : mediaTime());
    const endTime = () => {
      const media = state.mode === "video" ? el.video.duration : D;
      const last = Number.isFinite(media) ? Math.min(media, D) : D;
      return Math.min(frameMid(lastGridFrame(step)), Math.max(0, last - 0.5 / shot.fps));
    };
    const targetFrame = () => Math.min(gridFrame(frameAt(follower.target), step), lastGridFrame(step));
    /** Цель прокрутки — середина кадра сетки: на экране всё равно целый кадр, а фильтр входит в него
     *  на полкадра раньше, чем при цели у границы кадра. */
    const snapToGrid = (t) => frameMid(Math.min(gridFrame(frameAt(t), step), lastGridFrame(step)));

    /** Один прогресс — время показанного кадра — двигает кадрирование, надпись, главы и путь. */
    function render() {
      const t = state.presented;
      const frame = frameAt(t);
      if (frame !== state.frame || state.dirty) {
        state.frame = frame;
        const m = state.metrics;
        const fit = fitFrame(m.stageW, m.stageH, { mode: state.fitMode, focus: focusAt(frame), aspect: state.aspect });
        state.fit = fit;
        const position = `${(fit.positionX * 100).toFixed(2)}% 50%`;
        if (position !== state.objectPosition) {
          state.objectPosition = position;
          el.video.style.objectPosition = position;
        }
        if (el.intro && state.intro) {
          const edge = postEdgeX(frame, shot.edges[1], fit);
          const wipe = clamp(state.intro.right - edge, 0, state.intro.width);
          el.intro.style.setProperty("--wipe", `${wipe.toFixed(1)}px`);
          el.intro.dataset.hidden = String(wipe >= state.intro.width - 0.5);
        }
        const chapter = chapterAt(frame);
        if (chapter !== state.chapter) {
          state.chapter = chapter;
          root.dataset.chapter = CHAPTERS[chapter].state;
          if (el.chapter) el.chapter.textContent = `${pad2(chapter + 1)} ${CHAPTERS[chapter].name}`;
          if (el.path) {
            el.path.querySelectorAll("[data-chapter]").forEach((node, i) => {
              if (i === chapter) node.setAttribute("aria-current", "step");
              else node.removeAttribute("aria-current");
            });
          }
        }
        if (el.path) {
          const fills = chapterFill(frame);
          el.path.querySelectorAll("[data-chapter]").forEach((node, i) => node.style.setProperty("--fill", fills[i].toFixed(4)));
        }
        const atEnd = frame >= lastGridFrame(step);
        root.dataset.end = String(atEnd);
        root.dataset.start = String(frame <= 1 + 4 * step);
        if (el.restart) el.restart.hidden = !atEnd;
        root.style.setProperty("--hint", clamp(1 - (frame - 1) / 14, 0, 1).toFixed(3));
        if (el.slider) {
          const value = String(Math.min(gridFrame(frameAt(state.intent), step), lastGridFrame(step)));
          if (String(el.slider.value) !== value) el.slider.value = value;
          el.slider.style.setProperty("--fill", (Number(value) - 1) / (shot.frames - 1));
          el.slider.setAttribute("aria-valuetext", `кадр ${frame} из ${shot.frames}, ${CHAPTERS[chapter].name}`);
        }
        if (el.readout) el.readout.textContent = `${timecode(t)} · ${String(frame).padStart(3, " ")}/${shot.frames}`;
        if (state.mode === "test" && el.testcard) {
          const ratio = canvasRatio();
          const cardFit = { left: fit.left * ratio, top: fit.top * ratio, width: fit.width * ratio, height: fit.height * ratio };
          drawTestCard(el.testcard.getContext("2d"), el.testcard.width, el.testcard.height, t,
            { step, reducedMotion: reduced, direction: follower.direction, fit: cardFit });
        }
        state.dirty = false;
      }
      const dir = follower.direction > 0 ? "forward" : follower.direction < 0 ? "backward" : "none";
      if (dir !== state.direction) {
        state.direction = dir;
        root.dataset.direction = dir;
        if (snow) snow.setWind(follower.direction);
      }
    }

    function writeHud(now) {
      if (!debug || !el.hud) return;
      const m = state.meter;
      m.frames += 1;
      if (now - m.since >= 500) {
        m.value = Math.round((m.frames * 1000) / (now - m.since || 1));
        m.frames = 0;
        m.since = now;
      }
      const s = state.scheduler ? state.scheduler.stats : null;
      const seek = s ? `seek: в работе ${s.inFlight >= 0 ? 1 : 0}, ждёт ${s.pending >= 0 ? 1 : 0}, всего ${s.issued}, промахов ${s.failures}` : "seek: —";
      const warn = state.fileFps && state.fileFps !== fpsForStep(step) ? ` · файл ведёт себя как ${state.fileFps} к/с` : "";
      el.hud.textContent = `кадр ${state.frame}/${shot.frames} · цель ${targetFrame()} · mediaTime ${state.presentedPts.toFixed(4)} · `
        + `показано ${state.presentedCount} (${state.presentedSource || "—"}) · ${seek} · установление `
        + `${state.settleMs === null ? "—" : `${Math.round(state.settleMs)} мс`} · ${m.value} к/с отрисовки · файл ${fpsForStep(step)} к/с, шаг ${step}${warn}`;
    }

    /** Задержка установления — от последнего ввода до показа итогового кадра (фильтр уже внутри него). */
    function checkSettle(now) {
      if (!state.settling || state.playing || state.stopping || state.rewinding) return;
      const final = targetFrame();
      if (Math.min(gridFrame(frameAt(follower.value), step), lastGridFrame(step)) !== final) return;
      if (state.mode === "video") {
        const s = state.scheduler;
        if (!s || s.busy || s.disabled || frameAt(state.presented) !== final) return;
      }
      state.settling = false;
      state.settleMs = now - state.inputAt;
    }

    /** Новый кадр на экране (requestVideoFrameCallback, seeked или опрос при воспроизведении). */
    function onPresented(time, count, source) {
      if (state.mode !== "video") return;
      const pts = source === "rvfc" ? (time - 0.5 / shot.fps) : time;
      if (state.playing && source === "rvfc" && state.presentedPts !== pts) {
        const delta = pts - state.presentedPts;
        if (delta > 0.5 / shot.fps && delta < 3 / shot.fps) {
          state.playDeltas.push(delta);
          if (state.playDeltas.length > 24) state.playDeltas.shift();
          if (state.playDeltas.length >= 8) state.fileFps = Math.round(1 / Math.min(...state.playDeltas) / 30) * 30;
        }
      }
      state.presented = time;
      state.presentedPts = pts;
      state.presentedCount = count;
      state.presentedSource = source;
      const s = state.scheduler;
      if (s && !state.playing && !state.stopping && !s.busy) {
        const k = gridIndex(frameAt(time), step);
        if (k !== s.stats.shown) {
          s.observe(k); // на экране другой кадр: очередь сверяется с ним, а не с ожиданием
          if (win.performance.now() < state.adoptUntil) {
            follower.jump(time); // запоздалый кадр сразу после паузы кнопкой: остаёмся на нём
            state.intent = time;
            scrollToTime(time);
            if (adapter) adapter.settle();
          }
          wake();
        }
      }
      render();
      checkSettle(win.performance.now());
    }
    const frameClock = createFrameClock(el.video, onPresented, { useVideoFrameCallback: options.useVideoFrameCallback !== false });

    function tick(now) {
      state.raf = 0;
      const dt = state.lastTick ? clamp((now - state.lastTick) / 1000, 0, 0.1) : 1 / 60;
      state.lastTick = now;
      if (state.playing || state.stopping) {
        const t = clampTime(mediaTime());
        if (state.mode === "video") {
          frameClock.poll();
        } else {
          state.presented = frameMid(gridFrame(frameAt(t), step));
        }
        if (state.mode === "test" && state.playing && t >= D - 0.5 / shot.fps) {
          state.playing = false;
          beeper.cancel();
          clock.stop();
          finishStop(endTime());
        } else if (state.playing) {
          state.intent = t;
          follower.jump(t); // фильтр знает позицию воспроизведения: жест отсчитывается от неё
          scrollToTime(t);
        }
      } else {
        follower.step(dt);
        if (state.rewinding) {
          state.intent = follower.value;
          scrollToTime(follower.value); // прокрутка идёт вместе с возвратом, свои события пропускаются
          if (!follower.easing) {
            state.rewinding = false;
            if (adapter) follower.setTarget(adapter.settle());
          }
        }
        if (state.mode === "video") {
          if (state.scheduler && state.seekable !== false) state.scheduler.request(follower.value);
        } else if (state.mode === "test") {
          state.presented = frameMid(Math.min(gridFrame(frameAt(follower.value), step), lastGridFrame(step)));
        }
      }
      if (state.mode !== "video" || state.dirty) render();
      checkSettle(now);
      writeHud(now);
      const settled = !state.playing && !state.stopping && follower.settled;
      const idleFor = (now - state.lastInput) / 1000;
      const wantSnow = Boolean(snow) && settled && state.mode !== "loading" && idleFor >= IDLE_BEFORE_SNOW;
      if (snow && wantSnow !== state.snowOn) {
        state.snowOn = wantSnow;
        snow.setActive(wantSnow);
      }
      const waitingForSnow = Boolean(snow) && settled && !wantSnow && state.mode !== "loading";
      if (!settled || waitingForSnow || debug || state.settling || state.rewinding) wake();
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

    function setPlayingUi(playing) {
      root.dataset.playing = String(playing);
      if (el.play) el.play.textContent = playing ? "Пауза" : "Смотреть со звуком";
    }

    function play() {
      if (state.playing || state.destroyed || state.mode === "loading") return false;
      let from = state.stopping ? clampTime(mediaTime()) : follower.value;
      if (state.mode === "video" && state.seekable === false) from = clampTime(el.video.currentTime);
      if (frameAt(from) >= lastGridFrame(step) || from >= endTime()) from = 0;
      state.fade += 1;
      state.playing = true;
      state.stopping = false;
      state.playDeltas = [];
      follower.jump(from);
      state.intent = from;
      markInput();
      state.settling = false;
      if (adapter) adapter.hold(true);
      setPlayingUi(true);
      if (state.mode === "video") {
        const v = el.video;
        if (state.scheduler) state.scheduler.reset();
        if (state.seekable !== false && Math.abs(v.currentTime - from) > (0.5 * step) / shot.fps) v.currentTime = from;
        v.muted = false;
        try { v.volume = 0; } catch { /* iOS */ }
        const started = v.play(); // вызов внутри жеста пользователя: звук разрешён
        rampVolume(v, 1, 0.08);
        if (started && typeof started.catch === "function") {
          started.catch((error) => {
            if (!state.playing) return;
            state.playing = false;
            finishStop(stopTime());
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
      setPlayingUi(false);
      if (state.inputDuringStop) {
        follower.place(time);
        // Жест вперёд, а затухание звука унесло кадр дальше цели: остаёмся, без отката назад.
        const ahead = Math.sign(follower.target - time);
        if (ahead && ahead !== follower.direction) {
          follower.jump(time);
          state.intent = time;
          scrollToTime(time);
        }
      } else {
        follower.jump(time);
        state.intent = time;
        scrollToTime(time);
      }
      state.adoptUntil = state.inputDuringStop ? 0 : win.performance.now() + 250;
      state.inputDuringStop = false;
      if (state.scheduler) state.scheduler.reset(gridIndex(frameAt(time), step));
      if (adapter) {
        follower.place(time);
        follower.setTarget(adapter.settle());
      }
      if (state.mode === "test") state.presented = frameMid(Math.min(gridFrame(frameAt(time), step), lastGridFrame(step)));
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
          finishStop(stopTime());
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
    const goToFrame = (frame) => goTo(frameMid(clamp(Math.round(frame), 1, lastGridFrame(step))));

    /** Возврат к первому кадру: фильм проходит назад с разгоном и торможением (1,4 с на весь
     *  путь), прокрутка следует за ним. При уменьшении движения — сразу. */
    function rewind() {
      if (state.playing) pause({ byInput: true });
      if (reduced) { goTo(0); return; }
      markInput();
      state.intent = 0;
      state.rewinding = true;
      if (adapter) adapter.hold(true);
      follower.ease(0, 0.5 + 0.9 * progressOf(follower.value));
      wake();
    }

    function setFit(mode) {
      state.fitMode = mode === "contain" ? "contain" : "cover";
      root.dataset.fit = state.fitMode;
      if (el.framing) el.framing.setAttribute("aria-pressed", String(state.fitMode === "contain"));
      state.dirty = true;
      render();
    }

    // --- источники: адрес по умолчанию, локальный файл (blob) и загрузка целиком без Range
    const makeScheduler = () => {
      if (state.scheduler) state.scheduler.destroy();
      state.scheduler = createSeekScheduler(el.video, { step, shot, onFailure: onSeekFailure });
      const d = el.video.duration;
      if (Number.isFinite(d)) state.scheduler.setDuration(d);
    };
    const revokeObjectUrl = () => {
      if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = null;
    };
    function load(src, label, kind) {
      state.mode = "loading";
      root.dataset.mode = "loading";
      state.label = label;
      state.loadKind = kind;
      state.seekable = null;
      root.dataset.seekable = "";
      if (state.scheduler) { state.scheduler.destroy(); state.scheduler = null; }
      setSource(`Загрузка: ${label}`);
      el.video.muted = true;
      el.video.src = src;
      el.video.load();
      syncPanel();
    }
    function enterReplace(reason) {
      if (state.scheduler) { state.scheduler.destroy(); state.scheduler = null; }
      state.mode = "test";
      root.dataset.mode = "test";
      state.presented = frameMid(Math.min(gridFrame(frameAt(follower.value), step), lastGridFrame(step)));
      el.video.removeAttribute("src");
      el.video.load();
      revokeObjectUrl();
      setSource(`${reason}. Выберите файл фильма или смотрите тест времени: ${fmtSeconds(D, 1)}, ${shot.frames} кадров.`);
      syncPanel();
      state.dirty = true;
      wake();
    }
    async function fetchWhole(url, progress) {
      const response = await win.fetch(url, { cache: "force-cache" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const total = Number(response.headers.get("content-length")) || 0;
      const type = response.headers.get("content-type") || "video/mp4";
      if (!response.body || typeof response.body.getReader !== "function") return response.blob();
      const reader = response.body.getReader();
      const chunks = [];
      let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        got += value.byteLength;
        progress(got, total);
      }
      return new Blob(chunks, { type });
    }
    const mb = (n) => (n / 1048576).toFixed(1).replace(".", ",");
    /** Перемотка не работает (пустой seekable или seek не сдвинул время). Без Range фильм
     *  загружается целиком в память (blob) — тогда перемотка доступна; иначе честное сообщение. */
    async function handleUnseekable(reason) {
      if (state.seekable === false || state.blobLoading || state.destroyed) return;
      if (state.scheduler) state.scheduler.disable();
      const url = el.video.currentSrc || el.video.src || "";
      if (/^https?:/i.test(url) && !state.blobTried && typeof win.fetch === "function") {
        state.blobTried = true;
        state.blobLoading = true;
        const label = state.label;
        setSource(`${reason}: сервер не отдаёт частичные ответы (Range). Загружаю фильм целиком, чтобы работала перемотка.`);
        try {
          const blob = await fetchWhole(url, (got, total) => {
            setSource(`Перемотка без Range: загружено ${mb(got)}${total ? ` из ${mb(total)}` : ""} МБ`);
          });
          state.blobLoading = false;
          if (state.destroyed) return;
          revokeObjectUrl();
          state.objectUrl = URL.createObjectURL(blob);
          load(state.objectUrl, `${label} (целиком в памяти)`, "blob");
          return;
        } catch (error) {
          state.blobLoading = false;
          reason = `${reason}; загрузить целиком не удалось (${error && error.message ? error.message : error})`;
        }
      }
      state.seekable = false;
      root.dataset.seekable = "false";
      setSource(`Перемотка недоступна: ${reason}. Фильм можно смотреть с начала; для прокрутки выберите файл.`);
      syncPanel();
      state.dirty = true;
      render();
    }
    function onSeekFailure(info) {
      if (info.streak >= 2) {
        handleUnseekable(`seek к ${fmtSeconds(info.requested, 3)} вернул ${fmtSeconds(Math.max(0, info.landed), 3)}`);
      }
    }

    on(el.video, "loadedmetadata", () => {
      if (!el.video.getAttribute("src")) return;
      const v = el.video;
      state.aspect = v.videoWidth > 0 && v.videoHeight > 0 ? v.videoWidth / v.videoHeight : 16 / 9;
      state.mode = "video";
      root.dataset.mode = "video";
      makeScheduler();
      const d = v.duration;
      const mismatch = Number.isFinite(d) && Math.abs(d - D) > 1.5 / shot.fps ? ` · ожидалось ${fmtSeconds(D, 1)}` : "";
      setSource(`Фильм: ${state.label} · ${Number.isFinite(d) ? fmtSeconds(d, 2) : "длительность неизвестна"} · `
        + `${fpsForStep(step)} к/с, кадры 1…${lastGridFrame(step)} · ${frameClock.mode}${mismatch}`);
      syncPanel();
      state.dirty = true;
      render();
      if (!canSeek(v)) {
        const span = seekableSpan(v);
        handleUnseekable(v.seekable && v.seekable.length ? `seekable ${fmtSeconds(span, 2)} из ${fmtSeconds(finite(d), 2)}` : "seekable пуст");
      } else {
        state.seekable = true;
        root.dataset.seekable = "true";
        state.scheduler.request(follower.value);
      }
      wake();
    });
    on(el.video, "error", () => {
      if (!el.video.getAttribute("src")) return;
      enterReplace(state.loadKind === "url" ? `Фильм не найден: ${state.label}` : `Файл ${state.label} не воспроизводится`);
    });
    on(el.video, "ended", () => {
      if (!state.playing && !state.stopping) return;
      state.fade += 1;
      finishStop(endTime());
    });

    // --- ввод: прокрутка, клавиатура, мышь и сенсор
    on(win, "scroll", () => {
      const y = win.scrollY;
      if ((state.playing || state.rewinding) && Math.abs(y - state.syncY) <= 3) return; // своя синхронизация
      if (state.rewinding) {
        state.rewinding = false; // жест во время возврата забирает управление
        if (adapter) adapter.settle();
      }
      if (state.playing) pause({ byInput: true });
      if (state.stopping) state.inputDuringStop = true;
      markInput();
      state.intent = scrollIntent();
      if (!adapter) follower.follow(snapToGrid(state.intent));
      wake();
    }, { passive: true });

    on(el.slider, "input", () => goToFrame(Number(el.slider.value)));
    on(el.play, "click", () => togglePlay());
    on(el.frame, "click", () => togglePlay());
    on(el.restart, "click", () => {
      rewind();
      if (el.play) el.play.focus({ preventScroll: true });
    });
    on(el.framing, "click", () => setFit(state.fitMode === "cover" ? "contain" : "cover"));
    on(el["snow-toggle"], "click", () => {
      state.snowWanted = !state.snowWanted;
      ensureSnow();
      wake();
    });
    if (el.path) {
      el.path.querySelectorAll("[data-chapter]").forEach((node, i) => {
        on(node, "click", () => goToFrame(firstGridFrameFrom(chapterBounds()[i], step)));
      });
    }
    on(el.fps, "change", (event) => {
      const value = event.target && event.target.value;
      if (value) setStep(stepForFps(value));
    });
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
      if (event.code === "KeyF" && !field) {
        event.preventDefault();
        setFit(state.fitMode === "cover" ? "contain" : "cover");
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
      if (state.playing) { state.fade += 1; el.video.pause(); finishStop(stopTime()); }
      revokeObjectUrl();
      state.objectUrl = URL.createObjectURL(file);
      state.blobTried = true;
      load(state.objectUrl, file.name, "file");
      el.file.value = "";
    });

    function setStep(next) {
      if (next === step) return;
      step = next;
      root.dataset.fps = String(fpsForStep(step));
      configureSlider();
      syncFpsInputs();
      if (state.scheduler) {
        makeScheduler();
        if (state.seekable === false) state.scheduler.disable();
        else state.scheduler.request(follower.value);
      }
      if (state.mode === "video" && state.sourceText.startsWith("Фильм:")) {
        setSource(state.sourceText.replace(/\d+ к\/с, кадры 1…\d+/, `${fpsForStep(step)} к/с, кадры 1…${lastGridFrame(step)}`));
      }
      state.dirty = true;
      wake();
    }

    // --- уменьшение движения, видимость, размеры
    function applyMotion() {
      if (adapter) adapter.destroy();
      adapter = attachScrollTrigger({
        gsap: options.gsap, ScrollTrigger: options.ScrollTrigger, trigger: el.track, duration: D,
        reducedMotion: reduced,
        onTime: (time) => {
          if (state.playing || state.stopping || state.rewinding) return;
          markInput();
          follower.setTarget(snapToGrid(time));
          wake();
        },
      });
      follower.setTau(reduced || adapter ? 0 : SMOOTH_TAU); // один контроллер цели
      if (adapter && !state.playing && !state.stopping) follower.setTarget(adapter.settle());
      if (adapter && (state.playing || state.stopping)) adapter.hold(true);
      ensureSnow();
      state.dirty = true;
      wake();
    }
    if (motionQuery && !forcedMotion) {
      const onMotion = () => { reduced = motionQuery.matches; applyMotion(); };
      if (typeof motionQuery.addEventListener === "function") on(motionQuery, "change", onMotion);
    }
    on(doc, "visibilitychange", () => {
      if (doc.hidden) {
        state.hidden = true;
        if (state.playing) pause();
        frameClock.stop();
        if (state.raf) { win.cancelAnimationFrame(state.raf); state.raf = 0; }
        state.lastTick = 0;
        if (snow) {
          snow.destroy(); // GPU: буферы, программа и контекст
          snow = null;
          state.snowOn = false;
          state.snowSuspended = true;
        }
        describeEngines();
      } else {
        state.hidden = false;
        frameClock.start();
        if (state.snowSuspended) { state.snowSuspended = false; ensureSnow(); }
        state.dirty = true;
        wake();
      }
    });
    const relayout = () => {
      measure();
      const intent = scrollIntent();
      resizeCanvases();
      if (!state.playing && !state.stopping) {
        state.intent = intent;
        if (!adapter) follower.setTarget(snapToGrid(intent));
      }
      state.dirty = true;
      wake();
    };
    let observer = null;
    if (typeof win.ResizeObserver === "function") {
      observer = new win.ResizeObserver(relayout);
      observer.observe(el.track);
      observer.observe(stageEl);
      if (el.intro) observer.observe(el.intro);
    }
    on(win, "resize", relayout);

    // --- старт
    configureSlider();
    syncFpsInputs();
    buildRuler();
    measure();
    applyMotion();
    resizeCanvases();
    state.intent = scrollIntent();
    follower.jump(state.intent);
    if (!state.hidden) frameClock.start();
    setPlayingUi(false);
    root.dataset.ready = "true";
    syncPanel();
    load(options.src || DEFAULT_SRC, options.src || DEFAULT_SRC, "url");

    const api = {
      play,
      pause,
      toggle: togglePlay,
      goTo,
      goToFrame,
      setFit,
      setFps(fps) { setStep(stepForFps(fps)); },
      get snapshot() {
        const fit = state.fit;
        return {
          mode: state.mode,
          playing: state.playing,
          stopping: state.stopping,
          frame: state.frame,
          presentedTime: state.presented,
          presentedPts: state.presentedPts,
          presentedFrames: state.presentedCount,
          presentedSource: state.presentedSource,
          frameClock: frameClock.mode,
          targetFrame: targetFrame(),
          intentFrame: frameAt(state.intent),
          time: follower.value,
          target: follower.target,
          direction: state.direction,
          chapter: state.chapter,
          chapterName: state.chapter >= 0 ? CHAPTERS[state.chapter].name : "",
          focus: fit ? fit.focus : 0.5,
          objectPositionX: fit ? fit.positionX : 0.5,
          fit: fit ? { mode: fit.mode, left: fit.left, top: fit.top, width: fit.width, height: fit.height } : null,
          engine: adapter ? "gsap" : "native",
          controller: adapter ? "gsap-scrub" : "follower",
          tau: follower.tau,
          hidden: state.hidden,
          frameClockActive: frameClock.active,
          looping: Boolean(state.raf),
          snow: snow ? { active: snow.active, running: snow.running, frames: snow.frames } : null,
          reducedMotion: reduced,
          seeks: state.scheduler ? state.scheduler.stats : null,
          seekable: state.seekable,
          source: state.loadKind,
          settleMs: state.settleMs,
          step,
          fps: fpsForStep(step),
          maxFrame: lastGridFrame(step),
          fileFps: state.fileFps,
          debug,
        };
      },
      destroy() {
        state.destroyed = true;
        if (state.raf) win.cancelAnimationFrame(state.raf);
        state.raf = 0;
        offs.splice(0).forEach((off) => off());
        frameClock.destroy();
        if (observer) observer.disconnect();
        if (adapter) adapter.destroy();
        adapter = null;
        if (snow) snow.destroy();
        snow = null;
        if (state.scheduler) state.scheduler.destroy();
        state.scheduler = null;
        beeper.close().catch(() => { /* контекст уже закрыт */ });
        el.video.pause();
        el.video.removeAttribute("src");
        el.video.load();
        revokeObjectUrl();
        delete root.dataset.ready;
        delete root.__motionPlayer;
      },
    };
    root.__motionPlayer = api;
    return api;
  }

  // ---------------------------------------------------------------- автозапуск и модули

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

  /** Настройки автозапуска. Частота файла передаётся явно: data-fps на корне или ?fps=60|30
   *  (по длине 4,8 с её не определить). ?debug=1 открывает диагностику, ?snow=1 вместе с ней
   *  включает внешний снег, ?modules= подключает локальные GSAP и Three.js. */
  function readConfig(root, href) {
    const params = new URL(href).searchParams;
    const config = { debug: params.get("debug") === "1" };
    config.snow = config.debug && params.get("snow") === "1";
    if (root.dataset.src) config.src = root.dataset.src;
    const asked = params.get("fps");
    for (const candidate of [asked, root.dataset.fps]) {
      if (!candidate) continue;
      try {
        stepForFps(candidate);
        config.fps = Number(candidate);
        break;
      } catch (error) {
        config.configError = `fps=${candidate} не поддерживается, используется ${root.dataset.fps || SHOT.fps / SHOT.previewStep}`;
      }
    }
    return { config, modules: params.get("modules") };
  }

  async function autoMount(root) {
    const win = root.ownerDocument.defaultView;
    const { config, modules: spec } = readConfig(root, win.location.href);
    let modules = {};
    if (spec) {
      try {
        modules = await loadLocalModules(spec, win.location.href);
      } catch (error) {
        modules = { modulesError: error && error.message ? error.message : String(error) };
      }
    }
    return mount(root, { ...config, ...modules });
  }

  const api = Object.freeze({
    SHOT,
    POINTS,
    CHAPTERS,
    CROSSINGS,
    FOCUS_KEYS,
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
    positionAt,
    gridIndex,
    gridFrame,
    gridCount,
    lastGridFrame,
    stepForFps,
    fpsForStep,
    seekTime,
    ptsToTime,
    timecode,
    scaleTicks,
    pose,
    screenX,
    spans,
    project,
    postWidthAt,
    stageBands,
    crossings,
    chapterAt,
    chapterBounds,
    chapterFill,
    firstGridFrameFrom,
    monotoneCubic,
    focusKeys,
    focusAt,
    fitFrame,
    toViewport,
    heroRect,
    postEdgeX,
    scrollProgress,
    scrollYFor,
    seekableSpan,
    canSeek,
    createFollower,
    createSeekScheduler,
    createFrameClock,
    createTestClock,
    createBeeper,
    attachScrollTrigger,
    createSnowLayer,
    drawTestCard,
    resolveLocalModuleUrl,
    loadLocalModules,
    readConfig,
    mount,
    autoMount,
  });
  globalThis.MotionPlayer = api;

  if (typeof document !== "undefined" && document.querySelectorAll) {
    const boot = () => {
      document.querySelectorAll('[data-motion-player="auto"]').forEach((root) => {
        autoMount(root).catch((error) => {
          root.dataset.error = "true";
          root.dataset.panel = "open";
          const panel = root.querySelector('[data-role="panel"]');
          if (panel) panel.hidden = false;
          const note = root.querySelector('[data-role="source"]');
          if (note) note.textContent = `Плеер не запустился: ${error && error.message ? error.message : error}`;
        });
      });
    };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot, { once: true });
    else boot();
  }
})();
