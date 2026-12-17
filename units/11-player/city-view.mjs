// Motion · 11 · Городской ракурс: фотография на проекционной сетке с реальной глубиной.
//
// Автономный ES-модуль без зависимостей. Он не обращается к сети и не читает DOM за пределами
// переданного canvas. THREE, фотографии и геометрия приходят параметрами:
//   - без THREE работает 2D-запас: физический zoom без параллакса;
//   - без геометрии — zoom без бокового движения;
//   - без фотографии seek отвечает { ok: false } и ничего не рисует.
//
// Город — локальная система: x на восток, y на север, z вверх, метры. С осями комнаты не смешивается.
// Поза камеры: [east, north, azimuthDeg, focalPx, horizonPx, rollSlope]. Кадр позы шириной 1280 px,
// главная точка u = 640, глаз на высоте 1,67 м. Для угла a в радианах F = [sin a, −cos a],
// R = [−cos a, −sin a]. Для смещения XY от камеры:
//   d = XY·F,  u = 640 + f·(XY·R)/d,  v = horizon + (1,67 − z)·f/d + roll·(u − 640).
//
// Пример:
//   import { createCityView } from "./city-view.mjs";
//   const view = createCityView({ canvas, THREE, images: [photoA, photoB], geometry: district });
//   view.resize(innerWidth, innerHeight, devicePixelRatio);
//   view.seek(2.5);    // 0…4 с — первый городской ракурс, 16,4…22 с — уличный финал
//   view.dispose();

export const EYE_HEIGHT = 1.67;
export const FRAME_WIDTH = 1280;
const U0 = FRAME_WIDTH / 2;
const FPS = 60;
const EPS_T = 1e-6;
const NEAR = 0.5; // м: ближе этого грани отсекаются ещё в 3D, до проекции
const GL_NEAR = 0.1;
const GL_FAR = 1e5;

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const finite = (v, fallback = 0) => (Number.isFinite(v) ? v : fallback);
const smoother = (x) => {
  const t = clamp(x, 0, 1);
  return t * t * t * (t * (t * 6 - 15) + 10);
};
const deepFreeze = (value) => {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    Object.values(value).forEach(deepFreeze);
    Object.freeze(value);
  }
  return value;
};

// ---------------------------------------------------------------- шкала 22 с

const SEGMENTS = [
  { id: "city", kind: "view", start: 0, end: 4, shot: "city" },
  { id: "main", kind: "video", start: 4, end: 8.8, source: "film", sourceFirst: 1 },
  { id: "room", kind: "video", start: 8.8, end: 14, source: "room", sourceFirst: 1 },
  { id: "closeup", kind: "video", start: 14, end: 16.4, source: "film", sourceFirst: 289, still: "14" },
  { id: "street", kind: "view", start: 16.4, end: 22, shot: "street", still: "16.4" },
].map((s) => ({ ...s, first: Math.round(s.start * FPS) + 1, last: Math.round(s.end * FPS) }));

/** Монтажный лист фильма 22 с в исходных 60 fps. Каждая граница — целый кадр, переходы — склейки. */
export const FILM = deepFreeze({
  fps: FPS,
  duration: 22,
  frames: Math.round(22 * FPS),
  segments: SEGMENTS,
  cuts: [4, 8.8, 14, 16.4],
  stills: { 14: "closeup", 16.4: "street" },
});

/** Положение момента t в фильме. Кадр f = ⌊t·60⌋ + 1, то есть t = (f − 1)/60. Сегмент
 *  определяется по целому номеру кадра, поэтому 8,8 с не расползается в плавающей точке. */
export function filmAt(t) {
  const time = clamp(finite(Number(t), 0), 0, FILM.duration);
  const frame = clamp(Math.floor(time * FPS + EPS_T) + 1, 1, FILM.frames);
  let index = 0;
  while (frame > SEGMENTS[index].last) index += 1;
  const s = SEGMENTS[index];
  const localFrame = frame - s.first + 1;
  const frames = s.last - s.first + 1;
  const sourceFrame = s.source ? s.sourceFirst + localFrame - 1 : null;
  return {
    t: time,
    frame,
    index,
    segment: s.id,
    kind: s.kind,
    start: s.start,
    end: s.end,
    local: Math.max(0, time - s.start),
    localFrame,
    frames,
    progress: frames > 1 ? (localFrame - 1) / (frames - 1) : 0,
    cut: index > 0 && localFrame === 1,
    shot: s.shot || null,
    still: s.still || null,
    source: s.source || null,
    sourceFrame,
    sourceTime: sourceFrame === null ? null : (sourceFrame - 1) / FPS,
  };
}

// ---------------------------------------------------------------- проекция

function basisOf(pose) {
  if (!pose || typeof pose.length !== "number" || pose.length < 5) return null;
  const east = Number(pose[0]);
  const north = Number(pose[1]);
  const azimuth = Number(pose[2]);
  const focal = Number(pose[3]);
  const horizon = Number(pose[4]);
  const roll = pose.length > 5 && pose[5] !== null && pose[5] !== undefined ? Number(pose[5]) : 0;
  if (![east, north, azimuth, focal, horizon, roll].every(Number.isFinite) || !(focal > 0)) return null;
  const a = (azimuth * Math.PI) / 180;
  const s = Math.sin(a);
  const c = Math.cos(a);
  return { east, north, azimuth, focal, horizon, roll, fx: s, fy: -c, rx: -c, ry: -s };
}

/** Проекция в кадр позы относительно камеры: [u, v, d] или null за камерой. */
function projectRel(x, y, z, b, focal = b.focal, ox = 0, oy = 0) {
  const X = x - ox;
  const Y = y - oy;
  if (!Number.isFinite(X) || !Number.isFinite(Y) || !Number.isFinite(z)) return null;
  const d = X * b.fx + Y * b.fy;
  if (!(d > 1e-9 * Math.hypot(X, Y))) return null; // за камерой или в её плоскости
  const u = U0 + (focal * (X * b.rx + Y * b.ry)) / d;
  return [u, b.horizon + ((EYE_HEIGHT - z) * focal) / d + b.roll * (u - U0), d];
}

/** Точка города [x, y, z] → [u, v, d] в кадре позы. Точки за камерой (d ≤ 0) отсекаются: null. */
export function projectPoint(point, pose) {
  const b = basisOf(pose);
  if (!b || !point || typeof point.length !== "number" || point.length < 2) return null;
  const z = point.length > 2 && point[2] !== null && point[2] !== undefined ? Number(point[2]) : 0;
  return projectRel(Number(point[0]) - b.east, Number(point[1]) - b.north, z, b);
}

/** Пиксель кадра позы на глубине d → точка относительно камеры [x, y, z]. Обратна projectRel. */
function unprojectRel(u, v, d, b) {
  const side = ((u - U0) * d) / b.focal;
  const z = EYE_HEIGHT - ((v - b.horizon - b.roll * (u - U0)) * d) / b.focal;
  return [b.fx * d + b.rx * side, b.fy * d + b.ry * side, z];
}

// ---------------------------------------------------------------- глубина стен

const PX_TOL = 1e-7;

/** Замкнутая последовательность без явного повтора первой точки в конце. */
function openRing(ring) {
  if (!ring || typeof ring.length !== "number") return [];
  const pts = Array.from(ring).filter((p) => p && typeof p.length === "number");
  if (pts.length > 2) {
    const a = pts[0];
    const z = pts[pts.length - 1];
    if (a.length === z.length && Array.from(a).every((v, i) => Math.abs(v - z[i]) <= 1e-9 * Math.max(1, Math.abs(v)))) pts.pop();
  }
  return pts;
}

function wallCorners(wall) {
  return openRing(wall)
    .map((p) => ({ u: Number(p[0]), roof: Number(p[1]), base: Number(p[2]), d: Number(p[3]) }))
    .filter((c) => Number.isFinite(c.u) && Number.isFinite(c.roof) && Number.isFinite(c.base) && c.d > 0 && Number.isFinite(c.d));
}

function isWallList(wall) {
  const first = wall && wall[0];
  return Boolean(first && typeof first.length === "number" && first[0] && typeof first[0].length === "number");
}

/** Глубина стены в пикселе (u, v). Стена — замкнутая последовательность [u, roofV, baseV, d];
 *  замыкание может быть неявным. Внутри ребра линейно в u интерполируются линии крыши и
 *  основания и обратная глубина 1/d: для плоской грани 1/d аффинна в экранных координатах.
 *  Из всех граней, накрывающих пиксель, возвращается ближайшая. Края включены: пиксель на
 *  ребре или на силуэте принадлежит грани, а не фону. Нет грани — null.
 *  Можно передать и список стен: тогда ближайшая среди всех. */
export function facadeDepth(wall, u, v) {
  if (!wall || !Number.isFinite(u) || !Number.isFinite(v)) return null;
  if (isWallList(wall)) {
    let best = null;
    for (const w of wall) {
      const d = facadeDepth(w, u, v);
      if (d !== null && (best === null || d < best)) best = d;
    }
    return best;
  }
  const c = wallCorners(wall);
  const n = c.length;
  if (n < 2) return null;
  const tol = PX_TOL * Math.max(1, Math.abs(u), Math.abs(v));
  let best = Infinity;
  const edges = n === 2 ? 1 : n;
  for (let i = 0; i < edges; i += 1) {
    const a = c[i];
    const b = c[(i + 1) % n];
    const span = b.u - a.u;
    let s;
    if (Math.abs(span) <= tol) {
      // Грань видна ребром: на этом столбце видна ближайшая из двух вертикалей.
      if (Math.abs(u - a.u) > tol) continue;
      for (const k of [a, b]) {
        const lo = Math.min(k.roof, k.base);
        const hi = Math.max(k.roof, k.base);
        if (v >= lo - tol && v <= hi + tol) best = Math.min(best, k.d);
      }
      continue;
    }
    s = (u - a.u) / span;
    const sTol = tol / Math.abs(span);
    if (s < -sTol || s > 1 + sTol) continue;
    s = clamp(s, 0, 1);
    const roof = a.roof + (b.roof - a.roof) * s;
    const base = a.base + (b.base - a.base) * s;
    if (v < Math.min(roof, base) - tol || v > Math.max(roof, base) + tol) continue;
    const w = (1 - s) / a.d + s / b.d;
    if (w > 0) best = Math.min(best, 1 / w);
  }
  return Number.isFinite(best) ? best : null;
}

// ---------------------------------------------------------------- сцена ракурса

/** Высота, при которой стена без данных о высоте уходит за верх кадра: крыша не выдумывается. */
function heightToFrameTop(pts, b) {
  let top = 0;
  for (const [x, y] of pts) {
    const d = x * b.fx + y * b.fy;
    if (!(d > NEAR)) continue;
    const u = U0 + (b.focal * (x * b.rx + y * b.ry)) / d;
    top = Math.max(top, EYE_HEIGHT + ((b.horizon + b.roll * (u - U0)) * d) / b.focal);
  }
  return top > 0 ? top * 1.1 + 1 : 0;
}

function pushFace(faces, a, b, za, zb, id, uncertain) {
  faces.push({
    id,
    uncertain,
    ax: a[0], ay: a[1], bx: b[0], by: b[1],
    a0: Math.min(za[0], za[1]), a1: Math.max(za[0], za[1]),
    b0: Math.min(zb[0], zb[1]), b1: Math.max(zb[0], zb[1]),
  });
}

function wallsForCamera(walls, index) {
  if (!walls) return [];
  const list = Array.isArray(walls) ? walls[index] : walls[index] ?? walls[String(index)];
  return Array.isArray(list) ? list : [];
}

/** Грани ракурса в координатах относительно камеры: из structures (метры, высота или null)
 *  и из стен, заданных прямо в кадре позы (geometry.walls[индекс камеры]). */
function sceneFaces(geometry, b, cameraIndex) {
  const faces = [];
  const structures = geometry && Array.isArray(geometry.structures) ? geometry.structures : [];
  for (const rec of structures) {
    if (!Array.isArray(rec) || rec.length < 2) continue;
    const id = String(rec[0]);
    const pts = openRing(rec[1])
      .map((p) => [Number(p[0]) - b.east, Number(p[1]) - b.north])
      .filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
    if (pts.length < 2) continue;
    let top = rec[2] === null || rec[2] === undefined ? NaN : Number(rec[2]);
    let uncertain = false;
    if (!(top > 0)) {
      top = heightToFrameTop(pts, b);
      uncertain = true;
    }
    if (!(top > 0)) continue;
    const edges = pts.length > 2 ? pts.length : 1;
    for (let i = 0; i < edges; i += 1) pushFace(faces, pts[i], pts[(i + 1) % pts.length], [0, top], [0, top], id, uncertain);
  }
  wallsForCamera(geometry && geometry.walls, cameraIndex).forEach((wall, k) => {
    const c = wallCorners(wall).map((p) => {
      const base = unprojectRel(p.u, p.base, p.d, b);
      const roof = unprojectRel(p.u, p.roof, p.d, b);
      return { xy: [base[0], base[1]], z: [base[2], roof[2]] };
    });
    const edges = c.length > 2 ? c.length : c.length - 1;
    for (let i = 0; i < edges; i += 1) {
      const p = c[i];
      const q = c[(i + 1) % c.length];
      pushFace(faces, p.xy, q.xy, p.z, q.z, `wall-${k}`, false);
    }
  });
  return faces;
}

/** Луч из (ox, oy) с наклонами a = (u − 640)/f и t = (v − horizon − roll·(u − 640))/f: точка на
 *  глубине d — O + d·(F + a·R), высота 1,67 − d·t. Ближайшее пересечение со стенами, землёй z = 0
 *  и дальним планом. Возвращает { d, hit }: hit — индекс грани, −1 земля, −2 дальний план. */
function castRay(scene, a, t, ox = 0, oy = 0) {
  const b = scene.basis;
  let best = scene.far;
  let hit = -2;
  if (t > 0) {
    const ground = EYE_HEIGHT / t;
    if (ground < best) {
      best = ground;
      hit = -1;
    }
  }
  const dx = b.fx + a * b.rx;
  const dy = b.fy + a * b.ry;
  const faces = scene.faces;
  for (let i = 0; i < faces.length; i += 1) {
    const f = faces[i];
    const ex = f.bx - f.ax;
    const ey = f.by - f.ay;
    const den = dx * ey - dy * ex;
    if (Math.abs(den) < 1e-12) continue;
    const wx = f.ax - ox;
    const wy = f.ay - oy;
    const d = (wx * ey - wy * ex) / den;
    if (!(d > NEAR) || d >= best) continue;
    const s = (wx * dy - wy * dx) / den;
    if (s < -1e-9 || s > 1 + 1e-9) continue;
    const z = EYE_HEIGHT - d * t;
    const lo = f.a0 + (f.b0 - f.a0) * s;
    const hi = f.a1 + (f.b1 - f.a1) * s;
    if (z < lo - 1e-9 || z > hi + 1e-9) continue;
    best = d;
    hit = i;
  }
  return { d: best, hit };
}

/** Глубина сцены ракурса в пикселе (u, v) кадра позы: стены, земля или дальний план. */
export function sceneDepth(shot, u, v) {
  const b = shot.basis;
  return castRay(shot.scene, (u - U0) / b.focal, (v - b.horizon - b.roll * (u - U0)) / b.focal).d;
}

// ---------------------------------------------------------------- проекционная сетка

/** Сетка: дальний план, земля и грани. Каждая вершина — настоящая точка относительно камеры.
 *  Сетка решает видимость и даёт глубину; uv вершин (проекция исходной позой) нужны только
 *  проверкам, шейдер считает точку фото по пикселю (sourceAt). */
function buildMesh(scene, b, refW, refH) {
  const positions = [];
  const uvs = [];
  const indices = [];
  const triangles = []; // для проверки: грань треугольника, −1 земля, −2 дальний план
  const vertex = (p, u, v) => {
    positions.push(p[0], p[1], p[2]);
    uvs.push(u / refW, v / refH);
    return positions.length / 3 - 1;
  };
  const quad = (i0, i1, i2, i3, tag) => {
    indices.push(i0, i1, i2, i0, i2, i3);
    triangles.push(tag, tag);
  };
  const mx = 0.08 * refW;
  const my = 0.08 * refH;

  // 1. Дальний план: небо и город за пределами данных, вертикальная плоскость d = far.
  const NX = 16;
  const NY = 9;
  const farGrid = [];
  for (let j = 0; j <= NY; j += 1) {
    const v = -my + ((refH + 2 * my) * j) / NY;
    for (let i = 0; i <= NX; i += 1) {
      const u = -mx + ((refW + 2 * mx) * i) / NX;
      farGrid.push(vertex(unprojectRel(u, v, scene.far, b), u, v));
    }
  }
  for (let j = 0; j < NY; j += 1) {
    for (let i = 0; i < NX; i += 1) {
      const k = j * (NX + 1) + i;
      quad(farGrid[k], farGrid[k + 1], farGrid[k + NX + 2], farGrid[k + NX + 1], -2);
    }
  }

  // 2. Земля z = 0: столбцы по u, ряды по глубине с геометрическим шагом.
  let near = Infinity;
  for (let i = 0; i <= NX; i += 1) {
    const u = -mx + ((refW + 2 * mx) * i) / NX;
    const lift = refH + my - b.horizon - b.roll * (u - U0);
    if (lift > 0) near = Math.min(near, (EYE_HEIGHT * b.focal) / lift);
  }
  const groundFar = scene.far * 0.98;
  if (Number.isFinite(near) && near < groundFar) {
    const NG = 24;
    const grid = [];
    for (let j = 0; j <= NG; j += 1) {
      const d = near * (groundFar / near) ** (j / NG);
      for (let i = 0; i <= NX; i += 1) {
        const u = -mx + ((refW + 2 * mx) * i) / NX;
        const side = ((u - U0) * d) / b.focal;
        const p = [b.fx * d + b.rx * side, b.fy * d + b.ry * side, 0];
        const q = projectRel(p[0], p[1], 0, b);
        grid.push(vertex(p, q[0], q[1]));
      }
    }
    for (let j = 0; j < NG; j += 1) {
      for (let i = 0; i < NX; i += 1) {
        const k = j * (NX + 1) + i;
        quad(grid[k], grid[k + 1], grid[k + NX + 2], grid[k + NX + 1], -1);
      }
    }
  }

  // 3. Грани зданий: вертикальные четырёхугольники, отсечённые плоскостью d = NEAR.
  scene.faces.forEach((f, index) => {
    let A = [f.ax, f.ay, f.a0, f.a1];
    let B = [f.bx, f.by, f.b0, f.b1];
    const dA = A[0] * b.fx + A[1] * b.fy;
    const dB = B[0] * b.fx + B[1] * b.fy;
    if (dA <= NEAR && dB <= NEAR) return;
    if (dA < NEAR || dB < NEAR) {
      const s = (NEAR - dA) / (dB - dA);
      const C = A.map((x, k) => x + (B[k] - x) * s);
      if (dA < NEAR) A = C;
      else B = C;
    }
    const at = (P, z) => {
      const q = projectRel(P[0], P[1], z, b);
      return vertex([P[0], P[1], z], q[0], q[1]);
    };
    quad(at(A, A[2]), at(B, B[2]), at(B, B[3]), at(A, A[3]), index);
  });

  const count = positions.length / 3;
  return {
    positions: new Float32Array(positions),
    uvs: new Float32Array(uvs),
    indices: count < 65536 ? new Uint16Array(indices) : new Uint32Array(indices),
    triangles: new Int32Array(triangles),
    vertices: count,
  };
}

// ---------------------------------------------------------------- открывающиеся края

/** Скорость раскрытия краёв, px кадра позы на метр бокового смещения камеры.
 *  Камера сдвигается на tx вдоль R: точка на глубине d уходит на −f·tx/d. Ближний край
 *  обгоняет фон и открывает полосу f·|tx|·(1/d_близ − 1/d_фон), которой нет на фотографии.
 *  right — края, открывающиеся при tx > 0 (ближнее слева от разрыва), left — при tx < 0.
 *  Наклонная линия крыши с наклоном m открывает |m|/√(1+m²) от того же сдвига.
 *  ground — разность сдвигов нижней кромки земли и горизонта: так бы «поехали» стоящие на земле
 *  предметы, которых нет в данных (люди, машины, деревья). */
function edgeRates(shot) {
  const { basis: b, scene, refW, refH } = shot;
  const f = b.focal;
  const depth = (u, v) => sceneDepth(shot, u, v);
  const delta = 0.5;
  const rates = { right: 0, left: 0, ground: 0 };
  const corners = [];
  scene.faces.forEach((face) => {
    for (const [x, y, lo, hi] of [[face.ax, face.ay, face.a0, face.a1], [face.bx, face.by, face.b0, face.b1]]) {
      const top = projectRel(x, y, hi, b);
      const bottom = projectRel(x, y, lo, b);
      if (top && bottom && top[2] > NEAR) corners.push({ u: top[0], vTop: top[1], vBottom: bottom[1], d: top[2] });
    }
  });
  for (const c of corners) {
    if (c.u < -1 || c.u > refW + 1) continue;
    const v0 = clamp(Math.min(c.vTop, c.vBottom), 0, refH);
    const v1 = clamp(Math.max(c.vTop, c.vBottom), 0, refH);
    if (v1 - v0 < 0.5) continue;
    for (let k = 0; k < 24; k += 1) {
      const v = v0 + ((v1 - v0) * (k + 0.5)) / 24;
      const dl = depth(c.u - delta, v);
      const dr = depth(c.u + delta, v);
      if (dl < dr) rates.right = Math.max(rates.right, f * (1 / dl - 1 / dr));
      else if (dr < dl) rates.left = Math.max(rates.left, f * (1 / dr - 1 / dl));
    }
  }
  scene.faces.forEach((face) => {
    const A = projectRel(face.ax, face.ay, face.a1, b);
    const B = projectRel(face.bx, face.by, face.b1, b);
    if (!A || !B || Math.abs(B[0] - A[0]) < 1) return;
    const m = (B[1] - A[1]) / (B[0] - A[0]);
    const k = Math.abs(m) / Math.sqrt(1 + m * m);
    for (const s of [0, 0.25, 0.5, 0.75, 1]) {
      const u = A[0] + (B[0] - A[0]) * s;
      const v = A[1] + (B[1] - A[1]) * s;
      if (u < 0 || u > refW || v < 0 || v > refH) continue;
      const own = 1 / ((1 - s) / A[2] + s / B[2]);
      if (Math.abs(depth(u, v + delta) - own) > 1e-6 * own + 1e-6) continue; // крыша закрыта
      const behind = depth(u, v - delta);
      if (!(behind > own)) continue;
      const rate = f * (1 / own - 1 / behind) * k;
      if (m > 0) rates.right = Math.max(rates.right, rate);
      else rates.left = Math.max(rates.left, rate);
    }
  });
  for (let i = 0; i <= 32; i += 1) {
    const u = (refW * i) / 32;
    const lift = refH - b.horizon - b.roll * (u - U0);
    if (lift > 0) rates.ground = Math.max(rates.ground, f * (lift / (EYE_HEIGHT * f) - 1 / scene.far));
  }
  return rates;
}

/** Ракурс: камера, фотография, сцена, сетка и скорости раскрытия краёв. Чистые данные. */
export function cityShot({ geometry = null, image = null, camera = 0, name = "city", far = 2000 } = {}) {
  const cameras = geometry && Array.isArray(geometry.cameras) ? geometry.cameras : [];
  const pose = cameras[camera];
  const imgW = image ? Number(image.width) : 0;
  const imgH = image ? Number(image.height) : 0;
  const refW = FRAME_WIDTH;
  const refH = imgW > 0 && imgH > 0 ? (imgH * FRAME_WIDTH) / imgW : 720;
  let basis = basisOf(pose);
  const depthKnown = Boolean(basis);
  // Без позы: главная точка в центре кадра, фокус как у 50 мм на 36 мм — только для zoom.
  if (!basis) basis = basisOf([0, 0, 180, refW * (50 / 36), refH / 2, 0]);
  const faces = depthKnown ? sceneFaces(geometry, basis, camera) : [];
  let deepest = 0;
  for (const f of faces) {
    for (const [x, y] of [[f.ax, f.ay], [f.bx, f.by]]) deepest = Math.max(deepest, x * basis.fx + y * basis.fy);
  }
  const scene = { basis, faces, far: Math.max(finite(far, 2000), deepest * 1.5, 50) };
  const shot = {
    name,
    camera,
    pose: depthKnown ? Array.from(pose).map(Number) : null,
    depthKnown,
    basis,
    image,
    imageWidth: imgW,
    imageHeight: imgH,
    refW,
    refH,
    scene,
  };
  shot.mesh = buildMesh(scene, basis, refW, refH);
  shot.rates = depthKnown ? edgeRates(shot) : { right: Infinity, left: Infinity, ground: Infinity };
  return shot;
}

// ---------------------------------------------------------------- движение ракурса

const DEFAULT_ZOOM = { city: [1, 1.06], street: [1.08, 1] };

/** Окно кадра в координатах сенсора (кадр позы после zoom) для экрана width × height. */
function frameWindow(shot, width, height, fit, focus) {
  const { refW, refH } = shot;
  const s = fit === "contain" ? Math.min(width / refW, height / refH) : Math.max(width / refW, height / refH);
  const Wv = width / s;
  const Hv = height / s;
  const fx = clamp(finite(focus && focus[0], 0.5), 0, 1);
  const fy = clamp(finite(focus && focus[1], 0.5), 0, 1);
  if (fit === "contain") return { Wv, Hv, L: (refW - Wv) / 2, T: (refH - Hv) / 2 };
  return { Wv, Hv, L: clamp(fx * refW - Wv / 2, 0, refW - Wv), T: clamp(fy * refH - Hv / 2, 0, refH - Hv) };
}

/** Границы окна внутри фотографии, увеличенной в z раз вокруг главной точки. */
function windowRange(shot, z, Wv, Hv) {
  const { refW, refH } = shot;
  const h = shot.basis.horizon;
  const uLo = U0 - U0 * z;
  const uHi = U0 + (refW - U0) * z - Wv;
  const vLo = h - h * z;
  const vHi = h + (refH - h) * z - Hv;
  return { uLo, uHi: Math.max(uLo, uHi), vLo, vHi: Math.max(vLo, vHi) };
}

/** Наибольшее выступание нужного места фотографии за её края на границе окна, px кадра позы.
 *  Луч через пиксель окна идёт из сдвинутой камеры до ближайшей поверхности, точка
 *  проецируется исходной позой. ≤ 0 — край кадра не открывается. */
function overshoot(shot, z, tx, rect) {
  const { basis: b, scene, refW, refH } = shot;
  const ox = b.rx * tx;
  const oy = b.ry * tx;
  let worst = -Infinity;
  const N = 24;
  const probe = (us, vs) => {
    const um = U0 + (us - U0) / z;
    const vm = b.horizon + (vs - b.horizon) / z;
    const a = (um - U0) / b.focal;
    const t = (vm - b.horizon - b.roll * (um - U0)) / b.focal;
    const { d } = castRay(scene, a, t, ox, oy);
    const x = ox + d * (b.fx + a * b.rx);
    const y = oy + d * (b.fy + a * b.ry);
    const p = projectRel(x, y, EYE_HEIGHT - d * t, b);
    if (!p) return Infinity;
    return Math.max(-p[0], p[0] - refW, -p[1], p[1] - refH);
  };
  for (let i = 0; i <= N; i += 1) {
    const s = i / N;
    const u = rect.L + rect.Wv * s;
    const v = rect.T + rect.Hv * s;
    worst = Math.max(worst, probe(u, rect.T), probe(u, rect.T + rect.Hv), probe(rect.L, v), probe(rect.L + rect.Wv, v));
  }
  return worst;
}

/** План движения ракурса для экрана: zoom (логарифмически, с разгоном и торможением), окно и
 *  допустимое боковое смещение. Чистая функция размеров и параметров: одинаковый экран даёт
 *  одинаковый план, поэтому повтор кадра и обратная прокрутка воспроизводимы. */
export function planShot(shot, {
  width = FRAME_WIDTH,
  height = 720,
  fit = "cover",
  focus = null,
  zoom = null,
  match = null,
  reducedMotion = false,
  parallax = true,
  gapPx = 1,
  shearPx = 3,
  drift = "auto",
  safety = 0.9,
  maxZoom = 1.6,
} = {}) {
  const base = frameWindow(shot, width, height, fit, focus);
  const range = (zoom && zoom.length === 2 ? zoom : DEFAULT_ZOOM[shot.name] || [1, 1]).map((z) => clamp(finite(Number(z), 1), 1, maxZoom));
  let [zA, zB] = range;
  let place = null;
  let matchError = null;
  if (match && !reducedMotion) {
    // Рифма формы: точка фотографии встаёт туда, где на предыдущем кадре был орнамент.
    let point = match.point;
    if (!point && match.at) {
      const q = projectRel(match.at[0] - shot.basis.east, match.at[1] - shot.basis.north, finite(match.at[2], 0), shot.basis);
      point = q && [q[0], q[1]];
    }
    const radius = finite(Number(match.radius), 0);
    if (point && radius > 0) {
      const screen = match.screen || [0.5, 0.5];
      const screenRadius = finite(Number(match.screenRadius), 0);
      if (screenRadius > 0) zA = clamp((screenRadius * base.Hv) / radius, 1, maxZoom);
      const h = shot.basis.horizon;
      const su = U0 + zA * (point[0] - U0);
      const sv = h + zA * (point[1] - h);
      const r = windowRange(shot, zA, base.Wv, base.Hv);
      const L = su - finite(screen[0], 0.5) * base.Wv;
      const T = sv - finite(screen[1], 0.5) * base.Hv;
      const Lc = clamp(L, r.uLo, r.uHi);
      const Tc = clamp(T, r.vLo, r.vHi);
      matchError = Math.hypot(L - Lc, T - Tc);
      place = {
        u: r.uHi > r.uLo ? (Lc - r.uLo) / (r.uHi - r.uLo) : 0.5,
        v: r.vHi > r.vLo ? (Tc - r.vLo) / (r.vHi - r.vLo) : 0.5,
      };
    }
  }
  if (reducedMotion) zA = zB = 1;
  const r1 = windowRange(shot, 1, base.Wv, base.Hv);
  const home = {
    u: r1.uHi > r1.uLo ? (base.L - r1.uLo) / (r1.uHi - r1.uLo) : 0.5,
    v: r1.vHi > r1.vLo ? (base.T - r1.vLo) / (r1.vHi - r1.vLo) : 0.5,
  };
  const plan = {
    width, height, fit, zA, zB, Wv: base.Wv, Hv: base.Hv, L0: base.L, T0: base.T,
    from: place, home, matchError, amplitude: 0, mMax: Math.max(1 - 1 / zA, 1 - 1 / zB),
    limits: null, reducedMotion: Boolean(reducedMotion),
  };
  if (reducedMotion || !parallax || !shot.depthKnown || !(plan.mMax > 0)) return plan;

  // Боковое смещение растёт вместе с запасом zoom: tx(p) = A·m(p)/m_max, m = 1 − 1/z.
  // На экране зазор увеличен zoom: z·tx ∝ z − 1, наибольший при наибольшем z.
  const rates = shot.rates;
  const zMax = Math.max(plan.zA, plan.zB);
  const gapRight = rates.right > 0 ? gapPx / (rates.right * zMax) : Infinity;
  const gapLeft = rates.left > 0 ? gapPx / (rates.left * zMax) : Infinity;
  const shear = rates.ground > 0 ? shearPx / (rates.ground * zMax) : Infinity;
  const samples = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1, 0];
  const feasible = (A) => samples.every((p) => {
    const st = stateOf(shot, plan, p, A);
    const rect = fit === "contain" ? { L: 0, T: 0, Wv: shot.refW, Hv: shot.refH } : st;
    return overshoot(shot, st.z, st.tx, rect) <= 1e-3;
  });
  const reach = (sign, cap) => {
    let lo = 0;
    let hi = Math.min(cap, 5);
    if (!(hi > 0)) return 0;
    if (feasible(sign * hi)) return hi;
    for (let i = 0; i < 40; i += 1) {
      const mid = (lo + hi) / 2;
      if (feasible(sign * mid)) lo = mid;
      else hi = mid;
    }
    return lo;
  };
  const right = reach(1, Math.min(gapRight, shear));
  const left = reach(-1, Math.min(gapLeft, shear));
  let sign = drift === 1 || drift === -1 ? drift : right >= left ? 1 : -1;
  if (drift === 0) sign = 0;
  plan.limits = { right, left, gapRight, gapLeft, shear, rates };
  plan.amplitude = sign * (sign > 0 ? right : left) * clamp(finite(safety, 0.9), 0, 1);
  return plan;
}

function stateOf(shot, plan, progress, amplitude = plan.amplitude) {
  const p = clamp(finite(progress, 0), 0, 1);
  const e = smoother(p);
  const z = Math.exp(Math.log(plan.zA) + (Math.log(plan.zB) - Math.log(plan.zA)) * e);
  const tx = plan.mMax > 0 ? (amplitude * (1 - 1 / z)) / plan.mMax : 0;
  let L = plan.L0;
  let T = plan.T0;
  if (plan.from && plan.fit !== "contain") {
    // Сдвиг кадрирования интерполируется внутри допустимого диапазона: окно всегда в кадре.
    const r = windowRange(shot, z, plan.Wv, plan.Hv);
    const pu = plan.from.u + (plan.home.u - plan.from.u) * e;
    const pv = plan.from.v + (plan.home.v - plan.from.v) * e;
    L = r.uLo + (r.uHi - r.uLo) * pu;
    T = r.vLo + (r.vHi - r.vLo) * pv;
  }
  return { progress: p, z, tx, L, T, Wv: plan.Wv, Hv: plan.Hv, width: plan.width, height: plan.height };
}

/** Состояние камеры ракурса в момент progress ∈ [0, 1]. pose — настоящая поза виртуальной камеры
 *  (сдвиг вдоль R, фокус f·z); window — видимое окно сенсора [L, T, Wv, Hv] в px кадра позы. */
export function shotState(shot, plan, progress) {
  const st = stateOf(shot, plan, progress);
  const b = shot.basis;
  st.pose = [b.east + b.rx * st.tx, b.north + b.ry * st.tx, b.azimuth, b.focal * st.z, b.horizon, b.roll];
  st.window = [st.L, st.T, st.Wv, st.Hv];
  st.scale = st.width / st.Wv;
  return st;
}

/** Точка города → пиксель холста [x, y, d] в состоянии ракурса (то же, что делает шейдер). */
export function projectView(point, state) {
  const q = projectPoint(point, state.pose);
  if (!q) return null;
  return [(q[0] - state.L) * state.scale, (q[1] - state.T) * state.scale, q[2]];
}

/** Униформы шейдеров: общая формула для GPU и проверок на процессоре. */
export function viewUniforms(shot, st) {
  const b = shot.basis;
  return {
    origin: [b.rx * st.tx, b.ry * st.tx],
    forward: [b.fx, b.fy],
    right: [b.rx, b.ry],
    focal: b.focal * st.z,
    horizon: b.horizon,
    roll: b.roll,
    window: [st.L, st.T, st.Wv, st.Hv],
    depth: [(GL_FAR + GL_NEAR) / (GL_FAR - GL_NEAR), (-2 * GL_FAR * GL_NEAR) / (GL_FAR - GL_NEAR)],
    canvas: [st.width, st.height],
    frame: [shot.refW, shot.refH],
    zoom: st.z,
    shift: b.focal * st.tx,
  };
}

/** Точка фотографии для пикселя холста (x, y от верхнего левого угла, центр пикселя) и обратной
 *  глубины видимой поверхности inv = 1/d — зеркало фрагментного шейдера. Камера сдвинута вдоль R
 *  на tx и увеличена в z раз вокруг главной точки, поэтому
 *  u₀ = 640 + (u′ − 640)/z + f·tx/d,  v₀ = horizon + (v′ − horizon)/z + roll·f·tx/d. */
export function sourceAt(x, y, inv, g) {
  const u = g.window[0] + (x * g.window[2]) / g.canvas[0];
  const v = g.window[1] + (y * g.window[3]) / g.canvas[1];
  const parallax = g.shift * inv;
  return [U0 + (u - U0) / g.zoom + parallax, g.horizon + (v - g.horizon) / g.zoom + g.roll * parallax];
}

/** Клип-координаты вершины (положение относительно камеры) — зеркало вершинного шейдера. */
export function clipOf(x, y, z, uniforms) {
  const g = uniforms;
  const rx = x - g.origin[0];
  const ry = y - g.origin[1];
  const d = rx * g.forward[0] + ry * g.forward[1];
  const side = rx * g.right[0] + ry * g.right[1];
  const lift = EYE_HEIGHT - z + g.roll * side;
  const [L, T, Wv, Hv] = g.window;
  return [
    ((2 * (U0 - L)) / Wv - 1) * d + (2 * g.focal * side) / Wv,
    (1 - (2 * (g.horizon - T)) / Hv) * d - (2 * g.focal * lift) / Hv,
    g.depth[0] * d + g.depth[1],
    d,
  ];
}

export const VERTEX_SHADER = /* glsl */ `
uniform vec2 uOrigin;
uniform vec2 uForward;
uniform vec2 uRight;
uniform float uFocal;
uniform float uHorizon;
uniform float uRoll;
uniform float uEye;
uniform float uCenter;
uniform vec4 uWindow;
uniform vec2 uDepth;
void main() {
  vec2 rel = position.xy - uOrigin;
  float d = dot(rel, uForward);
  float side = dot(rel, uRight);
  float lift = (uEye - position.z) + uRoll * side;
  float x = (2.0 * (uCenter - uWindow.x) / uWindow.z - 1.0) * d + 2.0 * uFocal * side / uWindow.z;
  float y = (1.0 - 2.0 * (uHorizon - uWindow.y) / uWindow.w) * d - 2.0 * uFocal * lift / uWindow.w;
  gl_Position = vec4(x, y, uDepth.x * d + uDepth.y, d);
}
`;

// Точка фотографии считается из положения пикселя, а не интерполируется: сетка решает, какая
// поверхность видна, и даёт её обратную глубину gl_FragCoord.w = 1/d. Для сдвига вдоль R и zoom
// вокруг главной точки формула точна для любой точки любой грани, поэтому текстура не «плывёт»,
// а в нулевой позе каждый пиксель попадает ровно в центр своего текселя — бит в бит на любом GPU.
// Фотография уже отображаемая: без декодирования, тонмаппинга и перекодирования.
export const FRAGMENT_SHADER = /* glsl */ `
uniform sampler2D uMap;
uniform vec4 uWindow;
uniform vec2 uCanvas;
uniform vec2 uFrame;
uniform float uZoom;
uniform float uShift;
uniform float uHorizon;
uniform float uRoll;
uniform float uCenter;
void main() {
  float u = uWindow.x + gl_FragCoord.x * uWindow.z / uCanvas.x;
  float v = uWindow.y + (uCanvas.y - gl_FragCoord.y) * uWindow.w / uCanvas.y;
  float parallax = uShift * gl_FragCoord.w;
  vec2 src = vec2(uCenter + (u - uCenter) / uZoom + parallax, uHorizon + (v - uHorizon) / uZoom + uRoll * parallax);
  gl_FragColor = vec4(texture2D(uMap, src / uFrame).rgb, 1.0);
}
`;

// ---------------------------------------------------------------- отрисовка

const isRaw = (img) => Boolean(img && img.data && img.width > 0 && img.height > 0 && typeof img.getContext !== "function"
  && !(typeof globalThis.ImageData === "function" && img instanceof globalThis.ImageData));

function createGL(THREE, canvas, { antialias, clearColor, preserveDrawingBuffer }) {
  const renderer = new THREE.WebGLRenderer({
    canvas, antialias, alpha: false, depth: true, stencil: false, premultipliedAlpha: false,
    preserveDrawingBuffer: Boolean(preserveDrawingBuffer), powerPreference: "default",
  });
  renderer.setPixelRatio(1);
  renderer.autoClear = true;
  renderer.setClearColor(clearColor, 1);
  if ("outputColorSpace" in renderer) renderer.outputColorSpace = THREE.LinearSRGBColorSpace || "srgb-linear";
  if ("toneMapping" in renderer) renderer.toneMapping = THREE.NoToneMapping;
  const scene = new THREE.Scene();
  const camera = new THREE.Camera();
  const objects = new Map();
  let maxAniso = 1;
  try {
    maxAniso = Math.min(4, finite(renderer.capabilities.getMaxAnisotropy(), 1));
  } catch {
    maxAniso = 1;
  }

  function texture(image) {
    let tex;
    if (isRaw(image)) {
      const src = image.data;
      const data = src instanceof Uint8Array ? src : new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
      tex = new THREE.DataTexture(data, image.width, image.height, THREE.RGBAFormat, THREE.UnsignedByteType);
    } else {
      tex = new THREE.Texture(image);
    }
    tex.flipY = false;
    tex.premultiplyAlpha = false;
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.anisotropy = maxAniso;
    if ("colorSpace" in tex) tex.colorSpace = THREE.NoColorSpace !== undefined ? THREE.NoColorSpace : "";
    tex.needsUpdate = true;
    return tex;
  }

  function add(shot) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(shot.mesh.positions, 3));
    geometry.setIndex(new THREE.BufferAttribute(shot.mesh.indices, 1));
    const map = texture(shot.image);
    const material = new THREE.ShaderMaterial({
      uniforms: {
        uOrigin: { value: [0, 0] },
        uForward: { value: [shot.basis.fx, shot.basis.fy] },
        uRight: { value: [shot.basis.rx, shot.basis.ry] },
        uFocal: { value: shot.basis.focal },
        uHorizon: { value: shot.basis.horizon },
        uRoll: { value: shot.basis.roll },
        uEye: { value: EYE_HEIGHT },
        uCenter: { value: U0 },
        uWindow: { value: [0, 0, shot.refW, shot.refH] },
        uDepth: { value: [1, 0] },
        uCanvas: { value: [shot.refW, shot.refH] },
        uFrame: { value: [shot.refW, shot.refH] },
        uZoom: { value: 1 },
        uShift: { value: 0 },
        uMap: { value: map },
      },
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      depthTest: true,
      depthWrite: true,
      side: THREE.DoubleSide,
    });
    material.toneMapped = false;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.matrixAutoUpdate = false;
    mesh.visible = false;
    scene.add(mesh);
    objects.set(shot.name, { mesh, geometry, material, map });
  }

  return {
    mode: "webgl",
    add,
    prewarm() {
      for (const o of objects.values()) o.mesh.visible = true;
      try {
        if (typeof renderer.compile === "function") renderer.compile(scene, camera);
        if (typeof renderer.initTexture === "function") for (const o of objects.values()) renderer.initTexture(o.map);
      } catch {
        // прогрев необязателен: при ошибке шейдер соберётся при первой отрисовке
      }
      for (const o of objects.values()) o.mesh.visible = false;
    },
    setSize(w, h) {
      renderer.setSize(w, h, false);
    },
    draw(shot, st, scissor) {
      const o = objects.get(shot.name);
      if (!o) return false;
      for (const other of objects.values()) other.mesh.visible = other === o;
      const g = viewUniforms(shot, st);
      const u = o.material.uniforms;
      u.uOrigin.value = g.origin;
      u.uFocal.value = g.focal;
      u.uWindow.value = g.window;
      u.uDepth.value = g.depth;
      u.uCanvas.value = g.canvas;
      u.uZoom.value = g.zoom;
      u.uShift.value = g.shift;
      if (!scissor) {
        renderer.setScissorTest(false);
        renderer.render(scene, camera);
        return true;
      }
      // Поля вне фотографии: очистка всего холста, затем кадр только внутри её прямоугольника.
      renderer.setScissorTest(false);
      renderer.clear(true, true, false);
      renderer.setScissor(scissor[0], scissor[1], scissor[2], scissor[3]);
      renderer.setScissorTest(true);
      renderer.autoClear = false;
      try {
        renderer.render(scene, camera);
      } finally {
        renderer.autoClear = true;
        renderer.setScissorTest(false);
      }
      return true;
    },
    restored() {
      for (const o of objects.values()) o.map.needsUpdate = true;
    },
    dispose() {
      for (const o of objects.values()) {
        scene.remove(o.mesh);
        o.geometry.dispose();
        o.material.dispose();
        o.map.dispose();
      }
      objects.clear();
      renderer.dispose();
    },
  };
}

function create2D(canvas, { clearColor }) {
  const ctx = canvas.getContext("2d", { alpha: false });
  if (!ctx) return null;
  const sources = new Map();
  const css = `#${(clearColor >>> 0).toString(16).padStart(6, "0").slice(-6)}`;
  return {
    mode: "2d",
    add(shot) {
      let src = shot.image;
      if (isRaw(src)) {
        src = null;
        const Off = globalThis.OffscreenCanvas;
        const Data = globalThis.ImageData;
        if (typeof Off === "function" && typeof Data === "function") {
          const off = new Off(shot.image.width, shot.image.height);
          const c = off.getContext("2d");
          const bytes = shot.image.data;
          c.putImageData(new Data(new Uint8ClampedArray(bytes.buffer, bytes.byteOffset, bytes.byteLength), shot.image.width, shot.image.height), 0, 0);
          src = off;
        }
      }
      if (src) sources.set(shot.name, src);
    },
    prewarm() {},
    setSize(w, h) {
      canvas.width = w;
      canvas.height = h;
    },
    draw(shot, st, scissor) {
      const src = sources.get(shot.name);
      if (!src) return false;
      const k = st.scale;
      const r = shot.refW / shot.imageWidth;
      const a = st.z * r * k;
      const h = shot.basis.horizon;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalAlpha = 1;
      ctx.fillStyle = css;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.save();
      if (scissor) {
        ctx.beginPath();
        ctx.rect(scissor[0], canvas.height - scissor[1] - scissor[3], scissor[2], scissor[3]);
        ctx.clip();
      }
      // Физический zoom: равномерный масштаб вокруг главной точки (640, horizon), без параллакса.
      ctx.setTransform(a, 0, 0, a, (U0 * (1 - st.z) - st.L) * k, (h * (1 - st.z) - st.T) * k);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(src, 0, 0);
      ctx.restore();
      return true;
    },
    restored() {},
    dispose() {
      sources.clear();
    },
  };
}

/** Городской ракурс на холсте. Возвращает resize(w, h, dpr), seek(t), dispose().
 *  seek(t) принимает время фильма 0…22 с, рисует ровно один раз и синхронно, без циклов
 *  requestAnimationFrame; вне городских сегментов отвечает { visible: false } и не рисует.
 *  Дополнительно: subscribe(fn) — события потери и восстановления WebGL; info — состояние. */
export function createCityView(options = {}) {
  const {
    canvas = null,
    THREE = null,
    images = [],
    geometry = null,
    shots: shotMap = { city: 0, street: 1 },
    reducedMotion = false,
    fit = "cover",
    focus = null,
    zoom = null,
    match = null,
    parallax = true,
    gapPx = 1,
    shearPx = 3,
    drift = "auto",
    maxPixelRatio = 2,
    antialias = true,
    clearColor = 0x000000,
    far = 2000,
    preserveDrawingBuffer = false,
    onEvent = null,
  } = options;

  const listeners = new Set();
  if (typeof onEvent === "function") listeners.add(onEvent);
  const emit = (event) => {
    for (const fn of Array.from(listeners)) {
      try {
        fn(event);
      } catch {
        // ошибка подписчика не ломает отрисовку
      }
    }
  };

  const shots = {};
  for (const name of ["city", "street"]) {
    const camera = Number(shotMap && shotMap[name]);
    if (!Number.isInteger(camera) || camera < 0) continue;
    const image = images ? images[camera] : null;
    if (!image || !(image.width > 0) || !(image.height > 0)) continue;
    shots[name] = cityShot({ geometry, image, camera, name, far });
  }

  let renderer = null;
  if (canvas) {
    if (THREE && typeof THREE.WebGLRenderer === "function") {
      try {
        renderer = createGL(THREE, canvas, { antialias, clearColor, preserveDrawingBuffer });
      } catch {
        renderer = null; // без WebGL — 2D-запас
      }
    }
    if (!renderer && typeof canvas.getContext === "function") renderer = create2D(canvas, { clearColor });
  }
  if (renderer) {
    for (const shot of Object.values(shots)) renderer.add(shot);
    renderer.prewarm();
  }

  let size = null;
  let plans = {};
  let lastT = null;
  let lost = false;
  let disposed = false;
  let renders = 0;

  // План — чистая функция размера экрана: тот же размер даёт тот же кадр. Кэш снимает пересчёт
  // при частых resize и при возврате к прежнему размеру.
  const cache = new Map();
  const planFor = (shot, w, h) => {
    const key = `${shot.name}:${w}x${h}`;
    if (cache.has(key)) return cache.get(key);
    const plan = planShot(shot, {
      width: w, height: h, fit, focus: focus && (focus[shot.name] || (typeof focus[0] === "number" ? focus : null)),
      zoom: zoom && zoom[shot.name], match: match && match[shot.name], reducedMotion,
      parallax: parallax && renderer !== null && renderer.mode === "webgl", gapPx, shearPx, drift,
    });
    if (cache.size >= 16) cache.delete(cache.keys().next().value);
    cache.set(key, plan);
    return plan;
  };

  const onLost = (event) => {
    if (event && typeof event.preventDefault === "function") event.preventDefault();
    if (disposed || lost) return;
    lost = true;
    emit({ type: "lost", t: lastT });
  };
  const onRestored = () => {
    if (disposed || !lost) return;
    lost = false;
    renderer.restored();
    const result = lastT === null ? null : seek(lastT);
    emit({ type: "restored", t: lastT, result });
  };
  if (canvas && renderer && renderer.mode === "webgl" && typeof canvas.addEventListener === "function") {
    canvas.addEventListener("webglcontextlost", onLost, false);
    canvas.addEventListener("webglcontextrestored", onRestored, false);
  }

  function resize(w, h, dpr = 1) {
    if (disposed) return { ok: false, reason: "disposed" };
    const ratio = clamp(finite(Number(dpr), 1), 0.25, Math.max(0.25, finite(maxPixelRatio, 2)));
    const width = Math.max(1, Math.round(finite(Number(w), 1) * ratio));
    const height = Math.max(1, Math.round(finite(Number(h), 1) * ratio));
    size = { width, height, ratio };
    if (renderer) renderer.setSize(width, height);
    plans = {};
    for (const [name, shot] of Object.entries(shots)) plans[name] = planFor(shot, width, height);
    // Холст очищен сменой размера: тот же момент рисуется сразу, без пустого кадра.
    if (lastT !== null) return seek(lastT);
    return { ok: true, rendered: false, width, height };
  }

  function seek(t) {
    if (disposed) return { ok: false, reason: "disposed" };
    const f = filmAt(t);
    lastT = f.t;
    const base = { t: f.t, frame: f.frame, segment: f.segment, progress: f.progress };
    if (f.kind !== "view") return { ok: true, visible: false, rendered: false, ...base };
    const shot = shots[f.shot];
    if (!shot) return { ok: false, reason: "no-image", visible: true, rendered: false, ...base };
    if (!renderer) return { ok: false, reason: "no-renderer", visible: true, rendered: false, ...base };
    if (!size) return { ok: false, reason: "no-size", visible: true, rendered: false, ...base };
    if (lost) return { ok: false, reason: "context-lost", visible: true, rendered: false, ...base };
    const plan = plans[f.shot];
    const st = shotState(shot, plan, f.progress);
    let scissor = null;
    if (fit === "contain") {
      const x0 = Math.round((0 - st.L) * st.scale);
      const y0 = Math.round((0 - st.T) * st.scale);
      const x1 = Math.round((shot.refW - st.L) * st.scale);
      const y1 = Math.round((shot.refH - st.T) * st.scale);
      scissor = [x0, size.height - y1, x1 - x0, y1 - y0];
    }
    let drawn = false;
    try {
      drawn = renderer.draw(shot, st, scissor);
    } catch (error) {
      return { ok: false, reason: "render-error", error: String(error && error.message || error), visible: true, rendered: false, ...base };
    }
    if (!drawn) return { ok: false, reason: "no-image", visible: true, rendered: false, ...base };
    renders += 1;
    return {
      ok: true, visible: true, rendered: true, ...base,
      shot: f.shot, camera: shot.camera, zoom: st.z, lateral: st.tx, pose: st.pose, window: st.window, scale: st.scale,
    };
  }

  function dispose() {
    if (disposed) return false;
    disposed = true;
    if (canvas && typeof canvas.removeEventListener === "function") {
      canvas.removeEventListener("webglcontextlost", onLost, false);
      canvas.removeEventListener("webglcontextrestored", onRestored, false);
    }
    if (renderer) renderer.dispose();
    renderer = null;
    listeners.clear();
    return true;
  }

  return {
    resize,
    seek,
    dispose,
    subscribe(fn) {
      if (typeof fn !== "function" || disposed) return () => {};
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    get info() {
      return {
        mode: renderer ? renderer.mode : "none",
        disposed,
        lost,
        renders,
        size: size && { ...size },
        t: lastT,
        shots: Object.fromEntries(Object.entries(shots).map(([name, s]) => [name, {
          camera: s.camera,
          depth: s.depthKnown,
          faces: s.scene.faces.length,
          vertices: s.mesh.vertices,
          amplitude: plans[name] ? plans[name].amplitude : 0,
          zoom: plans[name] ? [plans[name].zA, plans[name].zB] : null,
          matchError: plans[name] ? plans[name].matchError : null,
        }])),
      };
    },
  };
}
