// Motion · 11 · проверки городского ракурса: node --test units/11-player/city-view.test.mjs
// Без внешних пакетов и без сети. Входной пример — процедурная фотография двух придуманных корпусов
// вокруг произвольного нуля. Её рисует независимый трассировщик лучей в этом файле; программная
// растеризация проекционной сетки повторяет то, что делает GPU (перспективно-корректная интерполяция,
// тест глубины, билинейная выборка), и сравнивается с этой фотографией.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import {
  EYE_HEIGHT, FILM, filmAt, projectPoint, facadeDepth, sceneDepth, cityShot, planShot, shotState,
  projectView, viewUniforms, clipOf, createCityView, VERTEX_SHADER, FRAGMENT_SHADER,
} from "./city-view.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));

// ---------------------------------------------------------------- синтетический район

/** Два придуманных корпуса и две камеры. Метры, x на восток, y на север. Корпус A ближе и
 *  закрывает левую часть повёрнутого корпуса B. */
export const DISTRICT = {
  structures: [
    ["A", [[-14, 38], [-2, 38], [-2, 50], [-14, 50]], 10, "near", "estimate"],
    ["B", [[-8, 58], [12, 54], [16, 70], [-4, 74]], 16, "far", "measured"],
  ],
  roads: [["r1", "street", [[-40, 30], [60, 30]]]],
  cameras: [[0, 0, 180, 900, 340, 0.004], [30, 10, 200, 1100, 380, -0.003]],
};

const FAR = 2000;

/** Независимый трассировщик: экструдированные многоугольники, земля z = 0, небо. */
function trace(district, pose, u, v, ox = 0, oy = 0) {
  const [east, north, az, f, h, roll] = pose;
  const a = (az * Math.PI) / 180;
  const F = [Math.sin(a), -Math.cos(a)];
  const R = [-Math.cos(a), -Math.sin(a)];
  const s = (u - 640) / f;
  const t = (v - h - roll * (u - 640)) / f;
  const D = [F[0] + s * R[0], F[1] + s * R[1]];
  const O = [east + ox, north + oy];
  let best = { d: FAR, kind: "sky" };
  if (t > 0 && EYE_HEIGHT / t < best.d) best = { d: EYE_HEIGHT / t, kind: "ground" };
  for (const [id, ring, height] of district.structures) {
    for (let i = 0; i < ring.length; i += 1) {
      const A = ring[i];
      const B = ring[(i + 1) % ring.length];
      const E = [B[0] - A[0], B[1] - A[1]];
      const den = D[0] * E[1] - D[1] * E[0];
      if (Math.abs(den) < 1e-12) continue;
      const W = [A[0] - O[0], A[1] - O[1]];
      const d = (W[0] * E[1] - W[1] * E[0]) / den;
      const k = (W[0] * D[1] - W[1] * D[0]) / den;
      if (d <= 0.5 || d >= best.d || k < 0 || k > 1) continue;
      const z = EYE_HEIGHT - d * t;
      if (z < 0 || z > height) continue;
      best = { d, kind: "wall", id, along: k * Math.hypot(E[0], E[1]), z, face: i };
    }
  }
  const x = O[0] + best.d * D[0];
  const y = O[1] + best.d * D[1];
  return { ...best, point: [x, y, EYE_HEIGHT - best.d * t] };
}

/** Цвет поверхности: окна корпусов (3 × 3,2 м), шахматка земли 2 м, небо по высоте. */
function shade(hit, v) {
  if (hit.kind === "wall") {
    const base = hit.id === "A" ? [176, 120, 92] : [96, 128, 168];
    const wx = ((hit.along % 3) + 3) % 3;
    const wz = ((hit.z % 3.2) + 3.2) % 3.2;
    const pane = wx > 0.7 && wx < 2.3 && wz > 0.9 && wz < 2.6;
    const tone = pane ? 0.55 : 1;
    const shadeFace = 0.82 + 0.06 * (hit.face % 3);
    return base.map((c) => Math.round(c * tone * shadeFace));
  }
  if (hit.kind === "ground") {
    const [x, y] = hit.point;
    const odd = (Math.floor(x / 2) + Math.floor(y / 2)) & 1;
    return odd ? [118, 116, 110] : [84, 86, 90];
  }
  const g = Math.round(clamp01(v / 720) * 60);
  return [150 + g, 170 + g, 205 + Math.round(g / 2)];
}
const clamp01 = (x) => Math.min(1, Math.max(0, x));

/** Процедурная «фотография» ракурса: RGBA, ширина в px фото, кадр позы 1280 px. */
export function photo(district, camera, width = 320, height = 180) {
  const pose = district.cameras[camera];
  const k = 1280 / width;
  const data = new Uint8Array(width * height * 4);
  for (let j = 0; j < height; j += 1) {
    for (let i = 0; i < width; i += 1) {
      const u = (i + 0.5) * k;
      const v = (j + 0.5) * k;
      const c = shade(trace(district, pose, u, v), v);
      const o = (j * width + i) * 4;
      data[o] = c[0];
      data[o + 1] = c[1];
      data[o + 2] = c[2];
      data[o + 3] = 255;
    }
  }
  return { width, height, data };
}

// ---------------------------------------------------------------- программная растеризация

/** Растеризация сетки так, как это делает GPU: клип-координаты из clipOf (зеркало вершинного
 *  шейдера), центры пикселей, перспективно-корректная интерполяция varying vTex = (uv·d₀, d₀) и
 *  деление во фрагменте, ближайшая глубина, билинейная выборка с центрами текселей. Пустые
 *  пиксели помечаются — это «фон на краю». affine = true воспроизводит прежнюю ошибку: uv
 *  интерполируются как есть, без деления. */
export function rasterize(mesh, uniforms, width, height, image, { affine = false } = {}) {
  const n = mesh.positions.length / 3;
  const sx = new Float64Array(n);
  const sy = new Float64Array(n);
  const sw = new Float64Array(n);
  const tq = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    const x = mesh.positions[3 * i];
    const y = mesh.positions[3 * i + 1];
    const c = clipOf(x, y, mesh.positions[3 * i + 2], uniforms);
    sw[i] = c[3];
    sx[i] = ((c[0] / c[3] + 1) / 2) * width;
    sy[i] = ((1 - c[1] / c[3]) / 2) * height;
    tq[i] = affine ? 1 : x * uniforms.forward[0] + y * uniforms.forward[1];
  }
  const depth = new Float64Array(width * height).fill(Infinity);
  const U = new Float64Array(width * height);
  const V = new Float64Array(width * height);
  const tri = new Int32Array(width * height).fill(-1);
  const I = mesh.indices;
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t];
    const b = I[t + 1];
    const c = I[t + 2];
    const area = (sx[b] - sx[a]) * (sy[c] - sy[a]) - (sy[b] - sy[a]) * (sx[c] - sx[a]);
    if (Math.abs(area) < 1e-12) continue;
    const x0 = Math.max(0, Math.floor(Math.min(sx[a], sx[b], sx[c])));
    const x1 = Math.min(width - 1, Math.ceil(Math.max(sx[a], sx[b], sx[c])));
    const y0 = Math.max(0, Math.floor(Math.min(sy[a], sy[b], sy[c])));
    const y1 = Math.min(height - 1, Math.ceil(Math.max(sy[a], sy[b], sy[c])));
    for (let y = y0; y <= y1; y += 1) {
      const py = y + 0.5;
      for (let x = x0; x <= x1; x += 1) {
        const px = x + 0.5;
        const w0 = ((sx[c] - sx[b]) * (py - sy[b]) - (sy[c] - sy[b]) * (px - sx[b])) / area;
        const w1 = ((sx[a] - sx[c]) * (py - sy[c]) - (sy[a] - sy[c]) * (px - sx[c])) / area;
        const w2 = 1 - w0 - w1;
        if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
        const iw = w0 / sw[a] + w1 / sw[b] + w2 / sw[c];
        const d = 1 / iw;
        const p = y * width + x;
        if (d >= depth[p]) continue;
        depth[p] = d;
        const ka = w0 / sw[a];
        const kb = w1 / sw[b];
        const kc = w2 / sw[c];
        const q = ka * tq[a] + kb * tq[b] + kc * tq[c];
        U[p] = (ka * mesh.uvs[2 * a] * tq[a] + kb * mesh.uvs[2 * b] * tq[b] + kc * mesh.uvs[2 * c] * tq[c]) / q;
        V[p] = (ka * mesh.uvs[2 * a + 1] * tq[a] + kb * mesh.uvs[2 * b + 1] * tq[b] + kc * mesh.uvs[2 * c + 1] * tq[c]) / q;
        tri[p] = t / 3;
      }
    }
  }
  const color = image ? new Uint8ClampedArray(width * height * 4) : null;
  let empty = 0;
  for (let p = 0; p < width * height; p += 1) {
    if (tri[p] < 0) {
      empty += 1;
      continue;
    }
    if (color) {
      const c = bilinear(image, U[p], V[p]);
      color.set(c, p * 4);
    }
  }
  return { color, depth, U, V, tri, empty };
}

function bilinear(img, u, v) {
  const x = u * img.width - 0.5;
  const y = v * img.height - 0.5;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const at = (i, j) => {
    const ii = Math.min(img.width - 1, Math.max(0, i));
    const jj = Math.min(img.height - 1, Math.max(0, j));
    return (jj * img.width + ii) * 4;
  };
  const out = [0, 0, 0, 255];
  for (let ch = 0; ch < 3; ch += 1) {
    const top = img.data[at(x0, y0) + ch] * (1 - fx) + img.data[at(x0 + 1, y0) + ch] * fx;
    const bottom = img.data[at(x0, y0 + 1) + ch] * (1 - fx) + img.data[at(x0 + 1, y0 + 1) + ch] * fx;
    out[ch] = top * (1 - fy) + bottom * fy;
  }
  return out;
}

const PHOTO_CITY = photo(DISTRICT, 0);
const PHOTO_STREET = photo(DISTRICT, 1);
const SHOT_CITY = cityShot({ geometry: DISTRICT, image: PHOTO_CITY, camera: 0, name: "city" });
const SHOT_STREET = cityShot({ geometry: DISTRICT, image: PHOTO_STREET, camera: 1, name: "street" });

// ================================================================ проекция

test("projectPoint: формулы задания, F и R по азимуту, отсечение за камерой", () => {
  const pose = [10, -5, 180, 900, 340, 0.004];
  // a = 180°: F = [0, 1] (север), R = [1, 0] (восток).
  const ahead = projectPoint([10, 15, EYE_HEIGHT], pose);
  assert.ok(Math.abs(ahead[0] - 640) < 1e-9 && Math.abs(ahead[1] - 340) < 1e-9 && Math.abs(ahead[2] - 20) < 1e-12);
  const east = projectPoint([12, 15, 0], pose);
  const u = 640 + (900 * 2) / 20;
  assert.ok(Math.abs(east[0] - u) < 1e-9);
  assert.ok(Math.abs(east[1] - (340 + (EYE_HEIGHT * 900) / 20 + 0.004 * (u - 640))) < 1e-9);
  // Общий азимут: сверка с прямой записью формул.
  for (const az of [0, 37, 90, 200, 271.5]) {
    const a = (az * Math.PI) / 180;
    const F = [Math.sin(a), -Math.cos(a)];
    const R = [-Math.cos(a), -Math.sin(a)];
    const XY = [F[0] * 30 + R[0] * 4, F[1] * 30 + R[1] * 4];
    const q = projectPoint([XY[0] + 1, XY[1] + 2, 5], [1, 2, az, 1000, 300, -0.01]);
    const uu = 640 + (1000 * 4) / 30;
    assert.ok(Math.abs(q[0] - uu) < 1e-9 && Math.abs(q[2] - 30) < 1e-9, `az ${az}`);
    assert.ok(Math.abs(q[1] - (300 + ((EYE_HEIGHT - 5) * 1000) / 30 - 0.01 * (uu - 640))) < 1e-9);
  }
  assert.equal(projectPoint([10, -6, 0], pose), null, "за камерой");
  assert.equal(projectPoint([30, -5, 0], pose), null, "в плоскости камеры d = 0");
  assert.equal(projectPoint([10, 15], pose)[1] > 340, true, "без z точка на земле");
  assert.equal(projectPoint([NaN, 1, 1], pose), null);
  assert.equal(projectPoint([1, 1, 1], [0, 0, 0, -5, 300]), null, "фокус должен быть положительным");
});

// ================================================================ глубина стены

/** Стена корпуса в кадре позы: [u, roofV, baseV, d] по углам. */
function wallOf(district, index, camera) {
  const [, ring, height] = district.structures[index];
  const pose = district.cameras[camera];
  return ring.map(([x, y]) => {
    const top = projectPoint([x, y, height], pose);
    const bottom = projectPoint([x, y, 0], pose);
    return [top[0], top[1], bottom[1], top[2]];
  });
}

test("facadeDepth: внутри ребра 1/d, а не d — глубина совпадает с пересечением луча и грани", () => {
  const wall = wallOf(DISTRICT, 1, 0); // повёрнутый корпус: глубина вдоль граней меняется
  const pose = DISTRICT.cameras[0];
  let worst = 0;
  let worstLinear = 0;
  for (let i = 0; i < wall.length; i += 1) {
    const a = wall[i];
    const b = wall[(i + 1) % wall.length];
    for (const s of [0.1, 0.25, 0.5, 0.75, 0.9]) {
      const u = a[0] + (b[0] - a[0]) * s;
      const v = (a[2] + b[2]) / 2 - 5;
      const d = facadeDepth(wall, u, v);
      const truth = trace(DISTRICT, pose, u, v);
      if (truth.kind !== "wall" || truth.id !== "B") continue; // пиксель закрыт корпусом A
      worst = Math.max(worst, Math.abs(d - truth.d));
      const linear = a[3] + (b[3] - a[3]) * s;
      worstLinear = Math.max(worstLinear, Math.abs(linear - truth.d));
    }
  }
  assert.ok(worst < 1e-9, `1/d: ${worst}`);
  assert.ok(worstLinear > 0.05, `линейная d ошиблась бы на ${worstLinear.toFixed(3)} м`);
});

test("facadeDepth: ближайшая видимая грань в пересечениях, края без фона, неявное замыкание", () => {
  const wall = wallOf(DISTRICT, 1, 0);
  const pose = DISTRICT.cameras[0];
  const closed = [...wall, wall[0]];
  let checked = 0;
  for (let u = 500; u <= 860; u += 7.3) {
    for (let v = 140; v <= 380; v += 11.1) {
      const d = facadeDepth(wall, u, v);
      assert.equal(facadeDepth(closed, u, v), d, "явное и неявное замыкание");
      // Своя глубина корпуса B: трассировка без корпуса A.
      const own = trace({ ...DISTRICT, structures: [DISTRICT.structures[1]] }, pose, u, v);
      if (own.kind === "wall") {
        assert.ok(d !== null && Math.abs(d - own.d) < 1e-9, `(${u}, ${v}) ${d} ≠ ${own.d}`);
        checked += 1;
      } else {
        assert.ok(d === null || own.kind !== "wall");
      }
    }
  }
  assert.ok(checked > 100);
  // Углы силуэта и линии крыши и основания принадлежат грани: фона на краю нет.
  for (const [u, roof, base, d] of wall) {
    assert.equal(facadeDepth(wall, u, roof) !== null, true);
    assert.equal(facadeDepth(wall, u, base) !== null, true);
    assert.ok(facadeDepth(wall, u, (roof + base) / 2) <= d + 1e-9);
  }
  const left = Math.min(...wall.map((c) => c[0]));
  const right = Math.max(...wall.map((c) => c[0]));
  assert.equal(facadeDepth(wall, left - 1e-3, 300), null);
  assert.equal(facadeDepth(wall, right + 1e-3, 300), null);
  // Список стен: ближайшая среди корпусов — там, где A закрывает B, побеждает A.
  const both = [wallOf(DISTRICT, 0, 0), wall];
  const truth = trace(DISTRICT, pose, 560, 300);
  assert.equal(truth.id, "A");
  assert.ok(Math.abs(facadeDepth(both, 560, 300) - truth.d) < 1e-9);
  assert.equal(facadeDepth([], 1, 1), null);
  assert.equal(facadeDepth(wall, NaN, 1), null);
});

// ================================================================ шкала

test("filmAt: 22 с в 60 fps, сегменты по целым кадрам, источники 1…288 и 289…432", () => {
  assert.equal(FILM.frames, 1320);
  const at = (t) => filmAt(t);
  assert.deepEqual([at(0).frame, at(0).segment, at(0).progress], [1, "city", 0]);
  assert.deepEqual([at(4 - 1 / 60).frame, at(4 - 1 / 60).segment, at(4 - 1 / 60).progress], [240, "city", 1]);
  assert.deepEqual([at(4).segment, at(4).sourceFrame, at(4).cut], ["main", 1, true]);
  assert.deepEqual([at(8.8).frame, at(8.8).segment], [529, "room"]);
  assert.deepEqual([at(8.8 - 1 / 60).sourceFrame], [288]);
  assert.deepEqual([at(14).segment, at(14).sourceFrame, at(14).still], ["closeup", 289, "14"]);
  assert.deepEqual([at(16.4 - 1 / 60).sourceFrame, at(16.4).segment, at(16.4).still], [432, "street", "16.4"]);
  assert.deepEqual([at(22).frame, at(22).progress, at(99).frame, at(-3).frame, at(NaN).frame], [1320, 1, 1320, 1, 1]);
  for (let f = 1; f <= 1320; f += 1) {
    const r = at((f - 1) / 60);
    assert.equal(r.frame, f);
    if (r.sourceTime !== null) assert.equal(r.sourceTime, (r.sourceFrame - 1) / 60);
  }
});

// ================================================================ проекционная сетка

test("сетка: при нулевой позе каждая вершина проецируется в свою текстурную координату", () => {
  for (const shot of [SHOT_CITY, SHOT_STREET]) {
    const plan = planShot(shot, { width: 1280, height: shot.refH, reducedMotion: true });
    const st = shotState(shot, plan, 0);
    const g = viewUniforms(shot, st);
    let worst = 0;
    const m = shot.mesh;
    for (let i = 0; i < m.vertices; i += 1) {
      const c = clipOf(m.positions[3 * i], m.positions[3 * i + 1], m.positions[3 * i + 2], g);
      const x = ((c[0] / c[3] + 1) / 2) * shot.refW;
      const y = ((1 - c[1] / c[3]) / 2) * shot.refH;
      worst = Math.max(worst, Math.abs(x - m.uvs[2 * i] * shot.refW), Math.abs(y - m.uvs[2 * i + 1] * shot.refH));
    }
    assert.ok(worst < 2e-3, `${shot.name}: ${worst} px`);
  }
});

test("сетка: нулевая поза возвращает исходные пиксели бит в бит; аффинные uv давали «резиновые» грани", (t) => {
  for (const [shot, img] of [[SHOT_CITY, PHOTO_CITY], [SHOT_STREET, PHOTO_STREET]]) {
    const plan = planShot(shot, { width: img.width, height: img.height, reducedMotion: true });
    const g = viewUniforms(shot, shotState(shot, plan, 0));
    const maxDiff = (r) => {
      let diff = 0;
      let count = 0;
      for (let i = 0; i < img.data.length; i += 1) {
        if (i % 4 === 3) continue;
        const e = Math.abs(r.color[i] - img.data[i]);
        if (e > 0 && i % 4 === 0) count += 1;
        diff = Math.max(diff, e);
      }
      return [diff, count];
    };
    const r = rasterize(shot.mesh, g, img.width, img.height, img);
    assert.equal(r.empty, 0, "без пустых пикселей");
    const [after] = maxDiff(r);
    // «До»: uv вершин интерполировались перспективно-корректно, но без деления на d₀.
    const [before, wrong] = maxDiff(rasterize(shot.mesh, g, img.width, img.height, img, { affine: true }));
    t.diagnostic(`${shot.name}: отклонение от фото до/после ${before}/${after} уровней, неверных пикселей до ${wrong}`);
    assert.equal(after, 0, `${shot.name}: максимум ${after}`);
    assert.ok(before > 10, "прежний способ ошибается внутри наклонных граней");
  }
});

test("сетка: грани настоящие — вершины корпусов лежат на земле и на высоте крыши", () => {
  const m = SHOT_CITY.mesh;
  const faceTris = Array.from(m.triangles).filter((x) => x >= 0).length;
  assert.equal(faceTris, 2 * SHOT_CITY.scene.faces.length, "каждая грань — два треугольника");
  const heights = new Set();
  for (let t = 0; t < m.triangles.length; t += 1) {
    if (m.triangles[t] < 0) continue;
    for (let k = 0; k < 3; k += 1) heights.add(Math.round(m.positions[3 * m.indices[3 * t + k] + 2] * 1000) / 1000);
  }
  assert.deepEqual([...heights].sort((a, b) => a - b), [0, 10, 16]);
});

test("модуль ракурса автономен: нет сети, DOM и циклов requestAnimationFrame", () => {
  const src = readFileSync(path.join(HERE, "city-view.mjs"), "utf8").replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
  for (const bad of ["fetch(", "XMLHttpRequest", "document.", "window.", "requestAnimationFrame", "setAnimationLoop", "import(", "localStorage", "WebSocket", "http:", "https:"]) {
    assert.equal(src.includes(bad), false, bad);
  }
  assert.ok(FRAGMENT_SHADER.includes("texture2D(uMap, vTex.xy / vTex.z).rgb, 1.0)"), "проективная выборка без перекраски");
  assert.ok(VERTEX_SHADER.includes("vTex = vec3(uv * base, base)"), "uv·d₀ и d₀");
  assert.ok(VERTEX_SHADER.includes("gl_Position = vec4(x, y, uDepth.x * d + uDepth.y, d)"), "w = d");
});
