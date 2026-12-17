// Motion · 11 · проверки городского ракурса: node --test units/11-player/city-view.test.mjs
// Без внешних пакетов и без сети. Входной пример — процедурная фотография двух придуманных корпусов
// вокруг произвольного нуля. Её рисует независимый трассировщик лучей в этом файле; программная
// растеризация проекционной сетки повторяет то, что делает GPU (перспективно-корректная интерполяция,
// тест глубины, билинейная выборка), и сравнивается с этой фотографией.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import {
  EYE_HEIGHT, FILM, filmAt, projectPoint, facadeDepth, sceneDepth, cityShot, planShot, shotState,
  projectView, viewUniforms, sourceAt, clipOf, createCityView, VERTEX_SHADER, FRAGMENT_SHADER,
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
 *  шейдера), центры пикселей, ближайшая глубина, gl_FragCoord.w = 1/d линейно по экрану, точка фото
 *  из sourceAt (зеркало фрагментного шейдера), билинейная выборка с центрами текселей. Пустые
 *  пиксели помечаются — это «фон на краю». Для сравнения «до»: affine = true — uv вершин
 *  перспективно-корректно без деления на d₀ (первая версия), projective = true — (uv·d₀, d₀)
 *  с делением (вторая версия; на GPU её точность упирается в интерполяцию varying). */
export function rasterize(mesh, uniforms, width, height, image, { affine = false, projective = false } = {}) {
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
        if (affine || projective) {
          const ka = w0 / sw[a];
          const kb = w1 / sw[b];
          const kc = w2 / sw[c];
          const q = ka * tq[a] + kb * tq[b] + kc * tq[c];
          U[p] = (ka * mesh.uvs[2 * a] * tq[a] + kb * mesh.uvs[2 * b] * tq[b] + kc * mesh.uvs[2 * c] * tq[c]) / q;
          V[p] = (ka * mesh.uvs[2 * a + 1] * tq[a] + kb * mesh.uvs[2 * b + 1] * tq[b] + kc * mesh.uvs[2 * c + 1] * tq[c]) / q;
        } else {
          const src = sourceAt(px, py, iw, uniforms);
          U[p] = src[0] / uniforms.frame[0];
          V[p] = src[1] / uniforms.frame[1];
        }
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
  assert.ok(FRAGMENT_SHADER.includes("gl_FragColor = vec4(texture2D(uMap, src / uFrame).rgb, 1.0);"), "выборка без перекраски");
  assert.ok(FRAGMENT_SHADER.includes("float parallax = uShift * gl_FragCoord.w;"), "параллакс через 1/d видимой поверхности");
  assert.ok(VERTEX_SHADER.includes("gl_Position = vec4(x, y, uDepth.x * d + uDepth.y, d)"), "w = d");
  for (const name of ["position", "normal", "uv", "modelViewMatrix", "cameraPosition"]) {
    assert.ok(!new RegExp(`uniform\\s+\\w+\\s+${name}\\s*;`).test(VERTEX_SHADER + FRAGMENT_SHADER), `зарезервированное имя ${name}`);
  }
});

// ================================================================ движение ракурса

const VIEWPORTS = [[390, 844], [768, 1024], [1366, 768], [1920, 1080]];
const MATCH = { point: [520, 300], radius: 18, screen: [0.5, 0.5], screenRadius: 0.04 };
const planFor = (shot, w, h, extra = {}) => planShot(shot, { width: w, height: h, match: shot.name === "street" ? MATCH : null, ...extra });

/** Сверка кадра сетки с идеальной перепроекцией: луч из виртуальной камеры до независимой
 *  сцены, точка проецируется исходной позой. Возвращает пустые пиксели, ошибку uv, выход за
 *  края фотографии и самые длинные полосы «призраков» (точка закрыта на фотографии). */
function compareWithIdeal(shot, st, W, H) {
  const g = viewUniforms(shot, st);
  const r = rasterize(shot.mesh, g, W, H, null);
  const scale = W / st.Wv;
  const base = DISTRICT.cameras[shot.camera];
  let uvError = 0;
  let outside = 0;
  let ghosts = 0;
  let longest = 0;
  for (let y = 0; y < H; y += 1) {
    let run = 0;
    for (let x = 0; x < W; x += 1) {
      const p = y * W + x;
      const hit = trace(DISTRICT, st.pose, st.L + (x + 0.5) / scale, st.T + (y + 0.5) / scale);
      const q = projectPoint(hit.point, base);
      if (q[0] < 0 || q[0] > shot.refW || q[1] < 0 || q[1] > shot.refH) outside += 1;
      const seen = trace(DISTRICT, base, q[0], q[1]);
      if (seen.d < q[2] * (1 - 1e-7)) {
        ghosts += 1;
        run += 1;
        longest = Math.max(longest, run);
        continue;
      }
      run = 0;
      if (r.tri[p] < 0) continue;
      uvError = Math.max(uvError, Math.abs(q[0] / shot.refW - r.U[p]) * shot.refW, Math.abs(q[1] / shot.refH - r.V[p]) * shot.refH);
    }
  }
  return { empty: r.empty, uvError, outside, ghosts, longest, scale };
}

test("движение: кадр сетки равен идеальной перепроекции, фона на краях нет (4 экрана × 2 ракурса × 5 моментов)", (t) => {
  const rows = [];
  for (const shot of [SHOT_CITY, SHOT_STREET]) {
    for (const [w, h] of VIEWPORTS) {
      // План строится для того же холста, что растрируется: окно и пиксели квадратные.
      const W = Math.round(w / 4);
      const H = Math.round(h / 4);
      const plan = planFor(shot, W, H);
      for (const p of [0, 0.25, 0.5, 0.75, 1]) {
        const st = shotState(shot, plan, p);
        const c = compareWithIdeal(shot, st, W, H);
        assert.equal(c.empty, 0, `${shot.name} ${w}×${h} p=${p}: пустые пиксели`);
        assert.equal(c.outside, 0, `${shot.name} ${w}×${h} p=${p}: выход за края фото`);
        assert.ok(c.uvError < 0.02, `${shot.name} ${w}×${h} p=${p}: uv ${c.uvError}`);
        assert.ok(c.longest <= Math.ceil(1 * c.scale) + 1, `${shot.name} ${w}×${h} p=${p}: полоса ${c.longest} px`);
        rows.push([shot.name, `${w}×${h}`, p, st.z.toFixed(3), (st.tx * 100).toFixed(2), c.uvError.toExponential(1), c.ghosts, c.longest]);
      }
    }
  }
  const worst = rows.reduce((m, r) => Math.max(m, Number(r[5])), 0);
  t.diagnostic(`кадров ${rows.length}; пустых пикселей 0; выхода за фото 0; наибольшая ошибка uv ${worst.toExponential(1)} px кадра позы`);
});

/** Ширина открывшейся полосы у силуэтов в px экрана позы: сканирование строк около углов
 *  корпусов с шагом 0,02 px, без растра. */
function openingWidth(shot, st, district = DISTRICT) {
  const base = district.cameras[shot.camera];
  let widest = 0;
  for (const [, ring, height] of district.structures) {
    for (const [x, y] of ring) {
      for (const z of [0.25, 0.5, 0.75].map((k) => height * k)) {
        const c = projectPoint([x, y, z], st.pose);
        if (!c || c[0] < st.L || c[0] > st.L + st.Wv || c[1] < st.T || c[1] > st.T + st.Hv) continue;
        let run = 0;
        for (let u = c[0] - 6; u <= c[0] + 6; u += 0.02) {
          const hit = trace(district, st.pose, u, c[1]);
          const q = projectPoint(hit.point, base);
          const seen = trace(district, base, q[0], q[1]);
          if (seen.d < q[2] * (1 - 1e-7)) {
            run += 0.02;
            widest = Math.max(widest, run);
          } else run = 0;
        }
      }
    }
  }
  return widest;
}

test("открывающиеся края: при пределе полоса ≤ gapPx, при утроенном сдвиге — шире; знак сдвига учтён", (t) => {
  const out = [];
  for (const shot of [SHOT_CITY, SHOT_STREET]) {
    const plan = planFor(shot, 1280, 720, { shearPx: Infinity, gapPx: 1 });
    const p = shot.name === "city" ? 1 : 0;
    const st = shotState(shot, plan, p);
    const width = openingWidth(shot, st);
    const wide = { ...plan, amplitude: plan.amplitude * 3 };
    const width3 = openingWidth(shot, shotState(shot, wide, p));
    out.push(`${shot.name}: сдвиг ${(plan.amplitude * 100).toFixed(1)} см, z ${st.z.toFixed(2)}, полоса ${width.toFixed(2)} px; ×3 → ${width3.toFixed(2)} px`);
    assert.ok(width <= 1 + 0.05, `${shot.name}: ${width}`);
    assert.ok(width3 > 1.5, `${shot.name}: без предела край открылся бы на ${width3}`);
    // Предел асимметричен: открывающиеся края справа и слева разные.
    assert.notEqual(plan.limits.right.toFixed(6), plan.limits.left.toFixed(6));
  }
  t.diagnostic(out.join("; "));
});

test("открывающиеся края: стандартный предел учитывает предметы на земле, сдвиг — сантиметры", () => {
  for (const shot of [SHOT_CITY, SHOT_STREET]) {
    const plan = planFor(shot, 1920, 1080);
    const zMax = Math.max(plan.zA, plan.zB);
    const groundShift = Math.abs(plan.amplitude) * shot.rates.ground * zMax;
    assert.ok(groundShift <= 3 + 1e-9, `${shot.name}: земля у кромки сдвинется на ${groundShift}`);
    assert.ok(Math.abs(plan.amplitude) > 0.002 && Math.abs(plan.amplitude) < 0.05, `${shot.name}: ${plan.amplitude}`);
  }
});

// ---------------------------------------------------------------- углы до и после

function unproject(shot, u, v, d) {
  const b = shot.basis;
  const side = ((u - 640) * d) / b.focal;
  return [b.fx * d + b.rx * side, b.fy * d + b.ry * side, EYE_HEIGHT - ((v - b.horizon - b.roll * (u - 640)) * d) / b.focal];
}

/** «Резиновая» сетка: регулярная решётка по фото, глубина в узле — глубина сцены в этом пикселе.
 *  Треугольники на силуэтах тянутся между зданием и фоном. Так обычно делают по карте глубины. */
function rubberMesh(shot, nx = 64, ny = 36) {
  const positions = [];
  const uvs = [];
  const indices = [];
  for (let j = 0; j <= ny; j += 1) {
    for (let i = 0; i <= nx; i += 1) {
      const u = (shot.refW * i) / nx;
      const v = (shot.refH * j) / ny;
      positions.push(...unproject(shot, u, v, sceneDepth(shot, u, v)));
      uvs.push(u / shot.refW, v / shot.refH);
    }
  }
  for (let j = 0; j < ny; j += 1) {
    for (let i = 0; i < nx; i += 1) {
      const k = j * (nx + 1) + i;
      indices.push(k, k + 1, k + nx + 2, k, k + nx + 2, k + nx + 1);
    }
  }
  return { positions: new Float64Array(positions), uvs: new Float64Array(uvs), indices };
}

/** Где на экране окажется точка фото (u, v) после переноса сеткой: луч исходной позы через
 *  точку пересекает плоскость треугольника, чей uv-след её содержит (проективное
 *  текстурирование), ближайшая к новой камере точка проецируется её позой. */
function mapThrough(mesh, shot, st, u, v) {
  const b = shot.basis;
  const a = (u - 640) / b.focal;
  const tt = (v - b.horizon - b.roll * (u - 640)) / b.focal;
  const D = [b.fx + a * b.rx, b.fy + a * b.ry, -tt];
  const O = [0, 0, EYE_HEIGHT];
  const tu = u / shot.refW;
  const tv = v / shot.refH;
  let best = null;
  const P = mesh.positions;
  const I = mesh.indices;
  for (let k = 0; k < I.length; k += 3) {
    const [i0, i1, i2] = [I[k], I[k + 1], I[k + 2]];
    const ax = mesh.uvs[2 * i0], ay = mesh.uvs[2 * i0 + 1];
    const bx = mesh.uvs[2 * i1], by = mesh.uvs[2 * i1 + 1];
    const cx = mesh.uvs[2 * i2], cy = mesh.uvs[2 * i2 + 1];
    const area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (Math.abs(area) < 1e-18) continue;
    const w1 = ((tu - ax) * (cy - ay) - (tv - ay) * (cx - ax)) / area;
    const w2 = ((bx - ax) * (tv - ay) - (by - ay) * (tu - ax)) / area;
    if (w1 < -1e-9 || w2 < -1e-9 || w1 + w2 > 1 + 1e-9) continue;
    const A = [P[3 * i0], P[3 * i0 + 1], P[3 * i0 + 2]];
    const B = [P[3 * i1], P[3 * i1 + 1], P[3 * i1 + 2]];
    const C = [P[3 * i2], P[3 * i2 + 1], P[3 * i2 + 2]];
    const e1 = B.map((x, n) => x - A[n]);
    const e2 = C.map((x, n) => x - A[n]);
    const nrm = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const den = nrm[0] * D[0] + nrm[1] * D[1] + nrm[2] * D[2];
    if (Math.abs(den) < 1e-15) continue;
    const s = (nrm[0] * (A[0] - O[0]) + nrm[1] * (A[1] - O[1]) + nrm[2] * (A[2] - O[2])) / den;
    if (!(s > 0)) continue;
    const X = [O[0] + s * D[0], O[1] + s * D[1], O[2] + s * D[2]];
    const world = [X[0] + b.east, X[1] + b.north, X[2]];
    const q = projectPoint(world, st.pose);
    if (q && (!best || q[2] < best[2])) best = q;
  }
  return best;
}

/** Прямые сцены, видимые на фото: вертикальные углы корпусов, линии крыш и ряды окон. */
function sceneLines(shot) {
  const base = DISTRICT.cameras[shot.camera];
  const lines = [];
  for (const [id, ring, height] of DISTRICT.structures) {
    for (let i = 0; i < ring.length; i += 1) {
      const [x0, y0] = ring[i];
      const [x1, y1] = ring[(i + 1) % ring.length];
      // Вертикали у обоих концов грани, на 1 % внутри неё: точка ровно на силуэте делится между
      // гранью и фоном и для проверки угла не годится.
      for (const e of [0.01, 0.99]) {
        const x = x0 + (x1 - x0) * e;
        const y = y0 + (y1 - y0) * e;
        lines.push({ id, kind: "угол", pts: [0.08, 0.2, 0.35, 0.5, 0.65, 0.8, 0.92].map((k) => [x, y, height * k]) });
      }
      for (const z of [height - 0.05, 3.2 * 1.5, 3.2 * 2.5]) {
        if (z >= height) continue;
        lines.push({ id, kind: z > height - 0.1 ? "крыша" : "окна", pts: [0.06, 0.2, 0.35, 0.5, 0.65, 0.8, 0.94].map((k) => [x0 + (x1 - x0) * k, y0 + (y1 - y0) * k, z]) });
      }
    }
  }
  // Оставляем точки, которые на фото видны (не закрыты) и в кадре.
  return lines.map((l) => ({ ...l, pts: l.pts.filter((P) => {
    const q = projectPoint(P, base);
    if (!q || q[0] < 4 || q[0] > shot.refW - 4 || q[1] < 4 || q[1] > shot.refH - 4) return false;
    const seen = trace(DISTRICT, base, q[0], q[1]);
    return seen.kind === "wall" && Math.abs(seen.d - q[2]) < 1e-6 * q[2];
  }) })).filter((l) => l.pts.length >= 3);
}

const angleOf = (pts) => {
  const a = pts[0];
  const b = pts[pts.length - 1];
  return (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI;
};
/** Наибольшее отклонение точек от прямой через крайние точки, px. */
const bend = (pts) => {
  const a = pts[0];
  const b = pts[pts.length - 1];
  const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  return Math.max(...pts.map((p) => Math.abs((b[0] - a[0]) * (a[1] - p[1]) - (a[0] - p[0]) * (b[1] - a[1])) / L));
};
const angleDiff = (x, y) => Math.abs(((x - y + 540) % 360) - 180);

function angleReport(shot, st, meshes) {
  const base = DISTRICT.cameras[shot.camera];
  const result = Object.fromEntries(Object.keys(meshes).map((k) => [k, { angle: 0, bend: 0, lines: 0 }]));
  for (const line of sceneLines(shot)) {
    const truth = line.pts.map((P) => projectPoint(P, st.pose));
    const ta = angleOf(truth);
    for (const [name, map] of Object.entries(meshes)) {
      const pts = line.pts.map((P) => {
        const q = projectPoint(P, base);
        return map(q[0], q[1]);
      });
      if (pts.some((p) => !p)) continue;
      const r = result[name];
      r.angle = Math.max(r.angle, angleDiff(angleOf(pts), ta));
      r.bend = Math.max(r.bend, bend(pts) * st.scale);
      r.lines += 1;
    }
  }
  return result;
}

test("углы: прямые фасадов после движения — сетка точна, «резиновая» сетка и плоский сдвиг ошибаются", (t) => {
  const lines = [];
  for (const shot of [SHOT_CITY, SHOT_STREET]) {
    const plan = planFor(shot, 1920, 1080);
    const rubber = rubberMesh(shot);
    for (const [label, amp] of [["план", plan.amplitude], ["пролёт 0,5 м", 0.5 * Math.sign(plan.amplitude || 1)]]) {
      const st = shotState(shot, { ...plan, amplitude: amp }, shot.name === "city" ? 1 : 0);
      // Плоский сдвиг: фото целиком смещено на параллакс средней глубины и увеличено вокруг центра кадра.
      const dMid = 50;
      const flat = (u, v) => {
        const shift = (-shot.basis.focal * st.tx) / dMid;
        return [st.L + st.Wv / 2 + st.z * (u + shift - (st.L + st.Wv / 2) / st.z) - 0, st.T + st.Hv / 2 + st.z * (v - (st.T + st.Hv / 2) / st.z), 1];
      };
      const r = angleReport(shot, st, {
        "сетка": (u, v) => mapThrough(shot.mesh, shot, st, u, v),
        "резиновая": (u, v) => mapThrough(rubber, shot, st, u, v),
        "плоский": flat,
      });
      lines.push(`${shot.name} ${label}: угол после ${r["сетка"].angle.toExponential(1)}°, резиновая ${r["резиновая"].angle.toFixed(3)}°, плоский ${r["плоский"].angle.toFixed(3)}°; изгиб после ${r["сетка"].bend.toExponential(1)} px, резиновая ${r["резиновая"].bend.toFixed(2)} px (${r["сетка"].lines} прямых)`);
      assert.ok(r["сетка"].lines >= 10);
      assert.ok(r["сетка"].angle < 1e-6, `${shot.name} ${label}: ${r["сетка"].angle}`);
      assert.ok(r["сетка"].bend < 1e-4);
      if (label !== "план") {
        assert.ok(r["резиновая"].angle > 0.1 && r["резиновая"].bend > 1, `резиновая сетка гнёт фасад: ${r["резиновая"].angle}° / ${r["резиновая"].bend} px`);
        assert.ok(r["плоский"].angle > 0.01, `плоский сдвиг не меняет перспективу: ${r["плоский"].angle}`);
      }
    }
  }
  for (const line of lines) t.diagnostic(line);
});

// ---------------------------------------------------------------- zoom и время

test("zoom: физический — равномерный масштаб вокруг главной точки, логарифмически, с покоем на краях", () => {
  const shot = SHOT_CITY;
  const plan = planFor(shot, 1920, 1080, { parallax: false });
  const b = shot.basis;
  const base = DISTRICT.cameras[0];
  const pts = [[-14, 38, 5], [12, 54, 12], [3, 20, 0], [-30, 90, 1.67]];
  let prev = null;
  for (let f = 0; f <= 239; f += 1) {
    const p = f / 239;
    const st = shotState(shot, plan, p);
    assert.equal(st.tx, 0);
    assert.deepEqual([st.L, st.T, st.Wv, st.Hv], [plan.L0, plan.T0, plan.Wv, plan.Hv], "окно сенсора неподвижно: без сдвига объектива");
    for (const P of pts) {
      const q0 = projectPoint(P, base);
      const q = projectPoint(P, st.pose);
      assert.ok(Math.abs(q[0] - 640 - st.z * (q0[0] - 640)) < 1e-9, "x вокруг u = 640");
      assert.ok(Math.abs(q[1] - b.horizon - st.z * (q0[1] - b.horizon)) < 1e-9, "y вокруг горизонта: та же доля");
    }
    if (prev !== null) assert.ok(st.z >= prev - 1e-15, "zoom монотонен");
    prev = st.z;
  }
  const lnz = (p) => Math.log(shotState(shot, plan, p).z);
  const h = 1e-4;
  assert.ok(Math.abs(lnz(h) - lnz(0)) < 1e-9 && Math.abs(lnz(1) - lnz(1 - h)) < 1e-9, "покой в начале и в конце");
  assert.ok(Math.abs(lnz(0.5) - (Math.log(plan.zA) + Math.log(plan.zB)) / 2) < 1e-12, "середина — среднее геометрическое");
});

test("время: повтор кадра и обратный ход дают тот же кадр; соседние кадры без рывков", (t) => {
  const report = [];
  for (const shot of [SHOT_CITY, SHOT_STREET]) {
    const seg = FILM.segments.find((s) => s.shot === shot.name);
    const plan = planFor(shot, 1920, 1080);
    const corner = [12, 54, 8];
    const series = (order) => order.map((f) => {
      const st = shotState(shot, plan, filmAt((f - 1) / 60).progress);
      return projectView(corner, st);
    });
    const frames = [];
    for (let f = seg.first; f <= seg.last; f += 1) frames.push(f);
    const fwd = series(frames);
    const back = series([...frames].reverse()).reverse();
    assert.deepEqual(back, fwd, "обратный ход воспроизводит кадры точно");
    const repeat = series(frames.map((f) => f));
    assert.deepEqual(repeat, fwd);
    let maxStep = 0;
    let maxJerk = 0;
    for (let i = 1; i < fwd.length; i += 1) {
      const step = Math.hypot(fwd[i][0] - fwd[i - 1][0], fwd[i][1] - fwd[i - 1][1]);
      maxStep = Math.max(maxStep, step);
      if (i > 1) {
        const prev = Math.hypot(fwd[i - 1][0] - fwd[i - 2][0], fwd[i - 1][1] - fwd[i - 2][1]);
        maxJerk = Math.max(maxJerk, Math.abs(step - prev));
      }
    }
    const first = Math.hypot(fwd[1][0] - fwd[0][0], fwd[1][1] - fwd[0][1]);
    const last = Math.hypot(fwd.at(-1)[0] - fwd.at(-2)[0], fwd.at(-1)[1] - fwd.at(-2)[1]);
    report.push(`${shot.name}: шаг ≤ ${maxStep.toFixed(3)} px/кадр, изменение шага ≤ ${maxJerk.toFixed(4)} px, на краях ${first.toFixed(4)}/${last.toFixed(4)}`);
    assert.ok(maxJerk < 0.05, `${shot.name}: рывок ${maxJerk}`);
    assert.ok(first < 0.01 && last < 0.01, "движение начинается и заканчивается из покоя");
    // Между кадрами внутри одного кадра 60 fps время квантуется: промежуточный seek не дрожит.
    const a = shotState(shot, plan, filmAt(seg.start + 10 / 60).progress);
    const bb = shotState(shot, plan, filmAt(seg.start + 10.9 / 60).progress);
    assert.deepEqual(a.pose, bb.pose);
  }
  t.diagnostic(report.join("; "));
});

test("уличный финал: начало — рифма формы в заданной точке экрана, конец — исходное фото", () => {
  for (const [w, h] of VIEWPORTS) {
    const plan = planFor(SHOT_STREET, w, h);
    const st0 = shotState(SHOT_STREET, plan, 0);
    const q = projectPoint(unprojectWorld(SHOT_STREET, MATCH.point[0], MATCH.point[1], 40), st0.pose);
    const x = (q[0] - st0.L) / st0.Wv;
    const y = (q[1] - st0.T) / st0.Hv;
    if (plan.matchError < 1e-9) {
      assert.ok(Math.abs(x - 0.5) < 2e-3 && Math.abs(y - 0.5) < 2e-3, `${w}×${h}: (${x}, ${y})`);
    }
    const rEnd = st0.z * MATCH.radius / st0.Hv;
    assert.ok(Math.abs(rEnd - MATCH.screenRadius) < 1e-9 || st0.z === 1.6, `${w}×${h}: радиус ${rEnd}`);
    const st1 = shotState(SHOT_STREET, plan, 1);
    assert.equal(st1.z, 1);
    assert.equal(st1.tx, 0);
    assert.deepEqual([st1.L, st1.T], [plan.L0, plan.T0]);
  }
});

function unprojectWorld(shot, u, v, d) {
  const p = unproject(shot, u, v, d);
  return [p[0] + shot.basis.east, p[1] + shot.basis.north, p[2]];
}

// ================================================================ createCityView на заглушках

/** Заглушка THREE: записывает униформы каждой отрисовки, считает освобождение ресурсов. */
function stubThree() {
  const log = { renders: [], disposed: { renderer: 0, geometry: 0, material: 0, texture: 0 }, compiled: 0, initTexture: 0, sizes: [], scissor: [], textures: [] };
  class WebGLRenderer {
    constructor({ canvas }) {
      this.canvas = canvas;
      this.capabilities = { getMaxAnisotropy: () => 16 };
      this.autoClear = true;
      this.outputColorSpace = "srgb";
      this.toneMapping = 4;
      log.renderer = this;
    }
    setPixelRatio(r) { this.pixelRatio = r; }
    setSize(w, h, style) { this.canvas.width = w; this.canvas.height = h; log.sizes.push([w, h, style]); }
    setClearColor() {}
    setScissorTest(v) { this.scissorTest = v; }
    setScissor(...a) { log.scissor.push(a); }
    clear() {}
    render(scene) {
      const visible = scene.children.filter((o) => o.visible);
      log.renders.push(visible.map((o) => Object.fromEntries(Object.entries(o.material.uniforms)
        .filter(([k]) => k !== "uMap").map(([k, v]) => [k, Array.isArray(v.value) ? [...v.value] : v.value]))));
    }
    compile() { log.compiled += 1; }
    initTexture() { log.initTexture += 1; }
    dispose() { log.disposed.renderer += 1; }
  }
  class Scene {
    constructor() { this.children = []; }
    add(o) { this.children.push(o); }
    remove(o) { this.children = this.children.filter((c) => c !== o); }
  }
  class BufferGeometry {
    constructor() { this.attributes = {}; }
    setAttribute(n, a) { this.attributes[n] = a; }
    setIndex(i) { this.index = i; }
    dispose() { log.disposed.geometry += 1; }
  }
  class Texture {
    constructor(image) { this.image = image; this.version = 0; log.textures.push(this); }
    set needsUpdate(v) { if (v) this.version += 1; }
    dispose() { log.disposed.texture += 1; }
  }
  return {
    WebGLRenderer, Scene, BufferGeometry, Texture,
    Camera: class {},
    BufferAttribute: class { constructor(array, size) { this.array = array; this.itemSize = size; } },
    ShaderMaterial: class { constructor(p) { Object.assign(this, p); } dispose() { log.disposed.material += 1; } },
    Mesh: class { constructor(g, m) { this.geometry = g; this.material = m; this.visible = true; } },
    DataTexture: class extends Texture { constructor(data, w, h) { super({ data, width: w, height: h }); } },
    RGBAFormat: 1023, UnsignedByteType: 1009, LinearMipmapLinearFilter: 1008, LinearFilter: 1006,
    ClampToEdgeWrapping: 1001, DoubleSide: 2, NoToneMapping: 0, LinearSRGBColorSpace: "srgb-linear", NoColorSpace: "",
    log,
  };
}

function stubCanvas({ context2d = null } = {}) {
  const canvas = new EventTarget();
  canvas.width = 300;
  canvas.height = 150;
  canvas.listeners = 0;
  const add = canvas.addEventListener.bind(canvas);
  const remove = canvas.removeEventListener.bind(canvas);
  canvas.addEventListener = (...a) => { canvas.listeners += 1; add(...a); };
  canvas.removeEventListener = (...a) => { canvas.listeners -= 1; remove(...a); };
  canvas.getContext = (kind) => (kind === "2d" ? context2d : null);
  return canvas;
}

function noFrameLoops(fn) {
  const saved = [globalThis.requestAnimationFrame, globalThis.setInterval];
  let calls = 0;
  globalThis.requestAnimationFrame = () => { calls += 1; throw new Error("requestAnimationFrame внутри seek"); };
  try {
    fn();
  } finally {
    [globalThis.requestAnimationFrame] = saved;
  }
  return calls;
}

const IMAGES = [PHOTO_CITY, PHOTO_STREET];

test("createCityView: seek рисует один раз и синхронно, без requestAnimationFrame; вне города не рисует", () => {
  const THREE = stubThree();
  const canvas = stubCanvas();
  const view = createCityView({ canvas, THREE, images: IMAGES, geometry: DISTRICT });
  assert.equal(view.info.mode, "webgl");
  assert.equal(THREE.log.compiled, 1, "шейдер прогрет заранее: без рывка на 16,4");
  assert.equal(THREE.log.initTexture, 2, "обе фотографии загружены заранее");
  view.resize(1920, 1080, 1);
  const results = [];
  const loops = noFrameLoops(() => {
    for (const t of [0, 1.5, 3.99, 4, 10, 14, 16.4, 19, 22]) results.push(view.seek(t));
  });
  assert.equal(loops, 0);
  assert.deepEqual(results.map((r) => [r.segment, r.rendered]), [
    ["city", true], ["city", true], ["city", true], ["main", false], ["room", false], ["closeup", false],
    ["street", true], ["street", true], ["street", true],
  ]);
  assert.equal(THREE.log.renders.length, 6, "ровно одна отрисовка на seek в городе");
  assert.ok(THREE.log.renders.every((r) => r.length === 1), "видна сетка одного ракурса");
  assert.deepEqual(results[0].pose.map((x) => +x.toFixed(9)), DISTRICT.cameras[0], "кадр 1 — нулевая поза");
  assert.deepEqual(results.at(-1).pose.map((x) => +x.toFixed(9)), DISTRICT.cameras[1], "последний кадр — исходное фото финала");
  assert.equal(THREE.log.renders[3][0].uFocal > DISTRICT.cameras[1][3], true, "16,4: увеличенный кадр рифмы");
  assert.equal(Object.keys(THREE.log.renders[0][0]).some((k) => ["position", "normal", "uv", "modelViewMatrix", "cameraPosition"].includes(k)), false);
});

test("createCityView: ресайз на паузе — тот же кадр сразу, время без дрейфа, возврат размера даёт тот же кадр", () => {
  const THREE = stubThree();
  const view = createCityView({ canvas: stubCanvas(), THREE, images: IMAGES, geometry: DISTRICT, match: { street: MATCH } });
  view.resize(1366, 768, 1);
  const paused = view.seek(18.25);
  const before = THREE.log.renders.length;
  const snapshot = JSON.stringify(THREE.log.renders.at(-1));
  const sizes = [[390, 844, 3], [768, 1024, 2], [1920, 1080, 1], [1366, 768, 1]];
  let drift = 0;
  for (let k = 0; k < 252; k += 1) {
    const [w, h, dpr] = sizes[k % sizes.length];
    const r = view.resize(w, h, dpr);
    assert.equal(r.rendered, true, "перерисовано в том же вызове: пустого холста нет");
    assert.equal(r.frame, paused.frame);
    drift = Math.max(drift, Math.abs(r.t - paused.t));
  }
  assert.equal(drift, 0);
  assert.equal(THREE.log.renders.length, before + 252);
  assert.equal(JSON.stringify(THREE.log.renders.at(-1)), snapshot, "тот же размер — бит в бит те же униформы");
  assert.deepEqual(THREE.log.sizes.at(-4), [780, 1688, false], "dpr ограничен двумя, стиль холста не трогаем");
  assert.equal(view.info.t, paused.t);
});

test("createCityView: повтор dispose — ресурсы освобождены один раз, слушатели сняты, вызовы после — честный отказ", () => {
  const THREE = stubThree();
  const canvas = stubCanvas();
  const view = createCityView({ canvas, THREE, images: IMAGES, geometry: DISTRICT });
  view.resize(800, 450, 1);
  view.seek(2);
  assert.equal(canvas.listeners, 2);
  assert.equal(view.dispose(), true);
  assert.equal(view.dispose(), false);
  assert.deepEqual(THREE.log.disposed, { renderer: 1, geometry: 2, material: 2, texture: 2 });
  assert.equal(canvas.listeners, 0);
  assert.deepEqual(view.seek(3), { ok: false, reason: "disposed" });
  assert.deepEqual(view.resize(10, 10, 1), { ok: false, reason: "disposed" });
  assert.equal(typeof view.subscribe(() => {}), "function");
  assert.equal(view.info.disposed, true);
});

test("createCityView: потеря WebGL — отказ без отрисовки, восстановление перерисовывает последний момент", () => {
  const THREE = stubThree();
  const canvas = stubCanvas();
  const events = [];
  const view = createCityView({ canvas, THREE, images: IMAGES, geometry: DISTRICT });
  view.subscribe((e) => events.push(e.type));
  view.resize(1280, 720, 1);
  view.seek(17);
  const lost = new Event("webglcontextlost", { cancelable: true });
  canvas.dispatchEvent(lost);
  assert.equal(lost.defaultPrevented, true, "без preventDefault контекст не вернётся");
  const n = THREE.log.renders.length;
  assert.deepEqual([view.seek(18).ok, view.seek(18).reason], [false, "context-lost"]);
  assert.equal(THREE.log.renders.length, n);
  const versions = THREE.log.textures.map((x) => x.version);
  canvas.dispatchEvent(new Event("webglcontextrestored"));
  assert.equal(THREE.log.renders.length, n + 1, "перерисован последний запрошенный момент");
  assert.deepEqual(THREE.log.textures.map((x) => x.version), versions.map((v) => v + 1), "фотографии загружаются заново");
  assert.deepEqual(events, ["lost", "restored"]);
  assert.equal(view.seek(18).ok, true);
});

test("createCityView: reduced motion — все кадры в нулевой позе и бит в бит равны фото", () => {
  const THREE = stubThree();
  const view = createCityView({ canvas: stubCanvas(), THREE, images: IMAGES, geometry: DISTRICT, reducedMotion: true, match: { street: MATCH } });
  view.resize(PHOTO_CITY.width, PHOTO_CITY.height, 1);
  for (const t of [0, 1, 2.5, 3.99, 16.4, 18, 21.99]) {
    const r = view.seek(t);
    const cam = DISTRICT.cameras[r.camera];
    assert.deepEqual([r.zoom, r.lateral], [1, 0]);
    assert.deepEqual(r.pose.map((x) => +x.toFixed(12)), cam);
    const shot = r.camera === 0 ? SHOT_CITY : SHOT_STREET;
    const img = IMAGES[r.camera];
    const st = shotState(shot, planShot(shot, { width: img.width, height: img.height, reducedMotion: true }), 0);
    const g = THREE.log.renders.at(-1)[0];
    assert.deepEqual(g.uWindow, st.window);
    const raster = rasterize(shot.mesh, viewUniforms(shot, st), img.width, img.height, img);
    let diff = 0;
    for (let i = 0; i < img.data.length; i += 4) for (let c = 0; c < 3; c += 1) diff = Math.max(diff, Math.abs(raster.color[i + c] - img.data[i + c]));
    assert.equal(diff, 0, `t=${t}`);
  }
});

test("createCityView: без THREE — 2D-запас, физический zoom вокруг главной точки без бокового сдвига", () => {
  const calls = [];
  const ctx = {
    setTransform: (...a) => calls.push(["setTransform", ...a]),
    fillRect: () => {}, save: () => {}, restore: () => {}, beginPath: () => {}, rect: () => {}, clip: () => {},
    drawImage: (img, x, y) => calls.push(["drawImage", img.width, x, y]),
  };
  const fake = (w, h) => ({ width: w, height: h, getContext() {} });
  const view = createCityView({ canvas: stubCanvas({ context2d: ctx }), images: [fake(2560, 1440), fake(2560, 1440)], geometry: DISTRICT });
  assert.equal(view.info.mode, "2d");
  view.resize(1280, 720, 1);
  const r = view.seek(4 - 1 / 60);
  assert.equal(r.rendered, true);
  assert.equal(r.lateral, 0, "без глубины на GPU параллакса нет");
  const m = calls.filter((c) => c[0] === "setTransform").at(-1);
  const [, a, b, c, d, e, f] = m;
  assert.equal(b, 0);
  assert.equal(c, 0);
  assert.ok(Math.abs(a - d) < 1e-12, "масштаб одинаков по осям");
  assert.ok(Math.abs(a - r.zoom * 0.5) < 1e-12, "фото 2560 px в кадре 1280 px");
  // Главная точка (640, horizon) кадра позы остаётся на месте при любом zoom.
  const h = DISTRICT.cameras[0][4];
  assert.ok(Math.abs(a * 1280 + e - 640) < 1e-9 && Math.abs(d * 2 * h + f - h) < 1e-9);
  assert.equal(calls.at(-1)[0], "drawImage");
});

test("createCityView: без входов — безопасно, без исключений", () => {
  const nothing = createCityView();
  assert.deepEqual(nothing.resize(100, 100, 1), { ok: true, rendered: false, width: 100, height: 100 });
  const r = nothing.seek(2);
  assert.deepEqual([r.ok, r.reason], [false, "no-image"]);
  assert.equal(nothing.info.mode, "none");
  assert.equal(nothing.dispose(), true);
  // Есть фото, нет геометрии: zoom работает, бокового движения нет.
  const THREE = stubThree();
  const flat = createCityView({ canvas: stubCanvas(), THREE, images: IMAGES });
  flat.resize(640, 360, 1);
  const f = flat.seek(3.5);
  assert.equal(f.rendered, true);
  assert.equal(f.lateral, 0);
  assert.equal(flat.info.shots.city.depth, false);
  // Нет фото финала: город рисуется, финал честно отказывает.
  const half = createCityView({ canvas: stubCanvas(), THREE: stubThree(), images: [PHOTO_CITY], geometry: DISTRICT });
  half.resize(640, 360, 1);
  assert.equal(half.seek(1).rendered, true);
  assert.deepEqual([half.seek(18).ok, half.seek(18).reason], [false, "no-image"]);
  // Битые данные района не ломают ракурс.
  const broken = createCityView({ canvas: stubCanvas(), THREE: stubThree(), images: IMAGES, geometry: { structures: [null, ["x"], ["y", [[0, 0]], 5], ["z", [[1, 1], [NaN, 2], [3, 3]], null]], cameras: [[0, 0, "a"], DISTRICT.cameras[1]] } });
  broken.resize(320, 180, 1);
  assert.equal(broken.seek(1).rendered, true);
  assert.equal(broken.seek(17).rendered, true);
});

test("createCityView: контроллер и ракурс вместе — потеря WebGL на финале закрыта стоп-кадром 16,4", async () => {
  const { createFilmController, viewSurface } = await import("./film-controller.mjs");
  const THREE = stubThree();
  const canvas = stubCanvas();
  const view = createCityView({ canvas, THREE, images: IMAGES, geometry: DISTRICT });
  view.resize(1280, 720, 1);
  const shown = [];
  const ctl = createFilmController({ surfaces: { city: viewSurface(view) }, onView: (v) => shown.push(v.still) });
  assert.equal((await ctl.request(16.4, { direct: true })).ok, true);
  assert.deepEqual(shown, ["16.4", null]);
  canvas.dispatchEvent(new Event("webglcontextlost", { cancelable: true }));
  assert.equal(ctl.view.still, "16.4");
  const pending = ctl.request(20);
  canvas.dispatchEvent(new Event("webglcontextrestored"));
  const r = await pending;
  assert.equal(r.ok, true);
  assert.equal(ctl.view.still, null);
  assert.equal(view.info.t, 20);
  ctl.dispose();
  view.dispose();
});

// ================================================================ Chromium (MOTION_BROWSER=1)
// Настоящий Three.js не входит в репозиторий и не скачивается тестом: путь к локальной копии
// three.module.js (рядом three.core.js) передаётся через MOTION_THREE. Сеть страницы закрыта:
// любой запрос не к 127.0.0.1 прерывается и считается.

const BROWSER = process.env.MOTION_BROWSER === "1";
const THREE_PATH = process.env.MOTION_THREE || "";
const BROWSER_SKIP = !BROWSER ? "включается MOTION_BROWSER=1 MOTION_THREE=<путь к three.module.js>"
  : !THREE_PATH || !existsSync(THREE_PATH) ? "нет локальной копии Three.js: MOTION_THREE=<путь к three.module.js>" : false;

/** Кадр тестового видео 160×90: номер кадра источника 9 битами в блоках 16×16. */
function markerFrame(n) {
  const W = 160;
  const H = 90;
  const buf = Buffer.alloc(W * H * 3, 40);
  for (let b = 0; b < 9; b += 1) {
    const on = (n >> (8 - b)) & 1;
    for (let y = 8; y < 24; y += 1) for (let x = 0; x < 16; x += 1) buf.fill(on ? 255 : 0, ((y * W) + 4 + b * 17 + x) * 3, ((y * W) + 4 + b * 17 + x) * 3 + 3);
  }
  return buf;
}

function makeMarkerVideo(dir, name, frames) {
  const out = path.join(dir, name);
  const run = spawnSync("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
    "-s", "160x90", "-r", "60", "-i", "pipe:0", "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-g", "8", "-bf", "0",
    "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], {
    input: Buffer.concat(Array.from({ length: frames }, (_, i) => markerFrame(i + 1))),
    maxBuffer: 1 << 28,
  });
  return run.status === 0 ? out : null;
}

const PAGE = `<!doctype html><html><head><meta charset="utf-8">
<style>html,body{margin:0;height:100%;background:#202020;overflow:hidden}canvas,video{position:fixed;inset:0;width:100vw;height:100vh}</style>
</head><body><canvas id="city"></canvas><video id="film" muted playsinline preload="auto" src="/film.mp4"></video>
<video id="room" muted playsinline preload="auto" src="/room.mp4"></video>
<script type="module">
import * as THREE from "/three/three.module.js";
import { createCityView, filmAt } from "/unit/city-view.mjs";
import { createFilmController, videoSurface, viewSurface } from "/unit/film-controller.mjs";
const errors = [];
addEventListener("error", (e) => errors.push(String(e.message)));
const within = (promise, ms, label) => Promise.race([promise, new Promise((_, no) => setTimeout(() => no(new Error("нет события: " + label)), ms))]);
const tick = (ms = 0) => new Promise((res) => setTimeout(res, ms));
const photos = await Promise.all([0, 1].map(async (i) => new Uint8Array(await (await fetch("/photo/" + i)).arrayBuffer())));
const geometry = await (await fetch("/district.json")).json();
let canvas = document.getElementById("city");
let view = null;
let last = null;
const asImage = (bytes, source) => {
  const img = { width: 1280, height: 720, data: bytes };
  if (source !== "canvas") return img;
  const c = document.createElement("canvas");
  c.width = 1280; c.height = 720;
  c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(bytes.buffer), 1280, 720), 0, 0);
  return c;
};
window.harness = {
  errors,
  three: THREE.REVISION,
  setup(opts = {}) {
    if (view) view.dispose();
    const fresh = document.createElement("canvas");
    fresh.id = "city";
    canvas.replaceWith(fresh);
    canvas = fresh;
    view = createCityView({ canvas, THREE, geometry, images: photos.map((b) => asImage(b, opts.source)), clearColor: 0xff00ff,
      antialias: opts.antialias !== false, reducedMotion: Boolean(opts.reducedMotion), match: opts.match || null });
    const r = view.resize(innerWidth, innerHeight, devicePixelRatio);
    return { mode: view.info.mode, width: canvas.width, height: canvas.height, r };
  },
  frame(t, compare = false) {
    const t0 = performance.now();
    const r = view.seek(t);
    const t1 = performance.now();
    const gl = canvas.getContext("webgl2");
    const w = canvas.width, h = canvas.height;
    const px = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    const t2 = performance.now();
    let magenta = 0, diff = 0, wrong = 0;
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const o = ((h - 1 - y) * w + x) * 4;
        if (px[o] === 255 && px[o + 1] === 0 && px[o + 2] === 255) magenta += 1;
        if (compare) {
          const q = (y * 1280 + x) * 4, cam = r.camera || 0;
          let e = 0;
          for (let c = 0; c < 3; c += 1) e = Math.max(e, Math.abs(px[o + c] - photos[cam][q + c]));
          diff = Math.max(diff, e);
          if (e) wrong += 1;
        }
      }
    }
    last = { px, w, h };
    return { ok: r.ok, rendered: r.rendered, reason: r.reason || null, camera: r.camera, zoom: r.zoom, lateral: r.lateral, magenta, diff, wrong, seekMs: t1 - t0, syncMs: t2 - t0 };
  },
  pixels() {
    const { px, w, h } = last;
    const rows = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y += 1) rows.set(px.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4);
    let s = "";
    for (let i = 0; i < rows.length; i += 32768) s += String.fromCharCode.apply(null, rows.subarray(i, i + 32768));
    return { w, h, b64: btoa(s) };
  },
  async loseRestore(t) {
    const gl = canvas.getContext("webgl2");
    const ext = gl.getExtension("WEBGL_lose_context");
    const events = [];
    view.subscribe((e) => events.push(e.type));
    view.seek(t);
    const lostSeen = new Promise((res) => canvas.addEventListener("webglcontextlost", res, { once: true }));
    ext.loseContext();
    await within(lostSeen, 5000, "webglcontextlost");
    const during = view.seek(t);
    // restoreContext разрешён только после завершения рассылки события потери.
    await tick(50);
    const restored = new Promise((res) => canvas.addEventListener("webglcontextrestored", () => setTimeout(res, 0), { once: true }));
    ext.restoreContext();
    await within(restored, 5000, "webglcontextrestored");
    const after = this.frame(t, true);
    return { events, during: [during.ok, during.reason], after };
  },
  async controller(seed) {
    const film = document.getElementById("film"), room = document.getElementById("room");
    for (const v of [film, room]) if (v.readyState < 2) await within(new Promise((res) => v.addEventListener("loadeddata", res, { once: true })), 20000, "loadeddata");
    const probe = document.createElement("canvas");
    probe.width = 160; probe.height = 90;
    const pc = probe.getContext("2d", { willReadFrequently: true });
    const decode = (v) => {
      pc.drawImage(v, 0, 0, 160, 90);
      const d = pc.getImageData(0, 0, 160, 90).data;
      let n = 0;
      for (let b = 0; b < 9; b += 1) n = n * 2 + (d[(16 * 160 + 4 + b * 17 + 8) * 4] > 128 ? 1 : 0);
      return n;
    };
    let active = 0, maxActive = 0;
    document.addEventListener("seeking", () => { active += 1; maxActive = Math.max(maxActive, active); }, true);
    document.addEventListener("seeked", () => { active = Math.max(0, active - 1); }, true);
    const shows = [];
    const trail = [];
    let bad = 0;
    let stillSince = null;
    const stillTimes = [];
    const ctl = createFilmController({
      surfaces: { film: videoSurface(film), room: videoSurface(room), city: viewSurface(view) },
      onView: (v) => {
        trail.push(v.still);
        film.style.visibility = v.surface === "film" && !v.still ? "visible" : "hidden";
        room.style.visibility = v.surface === "room" && !v.still ? "visible" : "hidden";
        canvas.style.visibility = v.surface === "city" && !v.still ? "visible" : "hidden";
        if (v.still && stillSince === null) stillSince = performance.now();
        if (!v.still && stillSince !== null) { stillTimes.push(performance.now() - stillSince); stillSince = null; }
        if (!v.still && (v.surface === "film" || v.surface === "room")) {
          const got = decode(v.surface === "film" ? film : room);
          const want = filmAt(v.t).sourceFrame;
          if (got !== want) bad += 1;
          shows.push([Number(v.t.toFixed(4)), v.surface, got, want]);
        }
      },
    });
    let s = seed >>> 0;
    const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    const promises = [];
    const targets = [];
    for (let i = 0; i < 40; i += 1) {
      const k = rnd();
      const t = k < 0.15 ? 14 : k < 0.25 ? 16.4 : k < 0.3 ? 8.8 : rnd() * 22;
      targets.push(t);
      promises.push(ctl.request(t, { direct: t === 14 || t === 16.4 }));
      if (rnd() < 0.5) await new Promise((res) => setTimeout(res, rnd() * 40));
    }
    const results = await Promise.all(promises);
    // Прямые переходы из другого места фильма: стоп-кадр сразу, снят только на нужном кадре.
    const direct = [];
    for (const [from, t] of [[6, 14], [10.5, 16.4], [5, 14], [7.75, 14]]) {
      await ctl.request(from);
      trail.length = 0;
      const t0 = performance.now();
      const r = await ctl.request(t, { direct: true });
      const frame = ctl.view.surface === "film" ? decode(film) : null;
      direct.push({ from, t, ok: r.ok, ms: performance.now() - t0, stills: trail.slice(), frame });
    }
    const final = ctl.view;
    const stats = ctl.stats;
    ctl.dispose();
    return { bad, shows: shows.length, sample: shows.slice(-5), maxActive, last: results.at(-1), lastTarget: targets.at(-1), final, direct,
      reasons: results.reduce((m, r) => ({ ...m, [r.ok ? "ok" : r.reason]: (m[r.ok ? "ok" : r.reason] || 0) + 1 }), {}),
      maxOpen: stats.maxOpen, inflight: [stats.surfaces.film.maxInFlight, stats.surfaces.room.maxInFlight], stale: stats.surfaces.film.stale + stats.surfaces.room.stale,
      stillMs: stillTimes.length ? [Math.min(...stillTimes), Math.max(...stillTimes)] : null };
  },
};
window.ready = true;
</script></body></html>`;

test("браузер: реальный Three.js в Chromium без сети — 4 экрана, бит в бит, без фона, GPU = процессор, потеря контекста", { skip: BROWSER_SKIP, timeout: 900_000 }, async (t) => {
  let playwright;
  try {
    playwright = createRequire(import.meta.url)("playwright");
  } catch (e) {
    t.skip(`Playwright недоступен: ${e.message}`);
    return;
  }
  const tmp = mkdtempSync(path.join(os.tmpdir(), "motion11-"));
  const film = makeMarkerVideo(tmp, "film.mp4", 432);
  const room = makeMarkerVideo(tmp, "room.mp4", 312);
  const photos = [photo(DISTRICT, 0, 1280, 720), photo(DISTRICT, 1, 1280, 720)];
  const threeDir = path.dirname(THREE_PATH);
  const files = {
    "/page.html": ["text/html", Buffer.from(PAGE)],
    "/district.json": ["application/json", Buffer.from(JSON.stringify(DISTRICT))],
    "/photo/0": ["application/octet-stream", Buffer.from(photos[0].data)],
    "/photo/1": ["application/octet-stream", Buffer.from(photos[1].data)],
    "/unit/city-view.mjs": ["text/javascript", readFileSync(path.join(HERE, "city-view.mjs"))],
    "/unit/film-controller.mjs": ["text/javascript", readFileSync(path.join(HERE, "film-controller.mjs"))],
    "/three/three.module.js": ["text/javascript", readFileSync(THREE_PATH)],
    "/three/three.core.js": ["text/javascript", readFileSync(path.join(threeDir, "three.core.js"))],
  };
  if (film) files["/film.mp4"] = ["video/mp4", readFileSync(film)];
  if (room) files["/room.mp4"] = ["video/mp4", readFileSync(room)];
  const server = http.createServer((req, res) => {
    const file = files[new URL(req.url, "http://x").pathname];
    if (!file) { res.writeHead(404); res.end(); return; }
    const [type, body] = file;
    const range = /bytes=(\d+)-(\d*)/.exec(req.headers.range || "");
    if (range) {
      const a = Number(range[1]);
      const b = range[2] ? Number(range[2]) : body.length - 1;
      res.writeHead(206, { "Content-Type": type, "Content-Range": `bytes ${a}-${b}/${body.length}`, "Accept-Ranges": "bytes", "Content-Length": b - a + 1 });
      res.end(body.subarray(a, b + 1));
      return;
    }
    res.writeHead(200, { "Content-Type": type, "Content-Length": body.length, "Accept-Ranges": "bytes" });
    res.end(body);
  });
  await new Promise((res) => server.listen(0, "127.0.0.1", res));
  const base = `http://127.0.0.1:${server.address().port}`;
  const browser = await playwright.chromium.launch();
  const lines = [];
  let blocked = 0;
  const trace = (m) => { if (process.env.MOTION_TRACE) process.stderr.write(`[браузер] ${m}\n`); };
  try {
    const open = async (viewport, deviceScaleFactor = 1) => {
      const context = await browser.newContext({ viewport, deviceScaleFactor });
      await context.route("**/*", (route) => {
        if (new URL(route.request().url()).hostname === "127.0.0.1") route.continue();
        else { blocked += 1; route.abort(); }
      });
      const page = await context.newPage();
      const consoleErrors = [];
      page.on("console", (m) => { if (m.type() === "error" || m.type() === "warning") consoleErrors.push(m.text()); });
      page.on("pageerror", (e) => consoleErrors.push(String(e)));
      await page.goto(`${base}/page.html`);
      await page.waitForFunction(() => window.ready === true, null, { timeout: 60_000 });
      return { context, page, consoleErrors };
    };

    // 1. Нулевая поза в размере фото: бит в бит, для DataTexture и для холста как источника.
    trace("нулевая поза");
    {
      const { context, page, consoleErrors } = await open({ width: 1280, height: 720 });
      const rev = await page.evaluate(() => window.harness.three);
      for (const source of ["raw", "canvas"]) {
        for (const antialias of [true, false]) {
          const s = await page.evaluate((o) => window.harness.setup(o), { source, antialias });
          assert.equal(s.mode, "webgl");
          for (const tt of [0, 22]) {
            const r = await page.evaluate((x) => window.harness.frame(x, true), tt);
            assert.equal(r.rendered, true);
            assert.deepEqual([r.diff, r.wrong, r.magenta], [0, 0, 0], `${source} aa=${antialias} t=${tt}`);
          }
        }
      }
      // Потеря контекста: отказ во время потери, после восстановления — снова бит в бит.
      trace("потеря контекста");
      await page.evaluate(() => window.harness.setup({}));
      const lr = await page.evaluate(() => window.harness.loseRestore(0));
      assert.deepEqual(lr.events, ["lost", "restored"]);
      assert.deepEqual(lr.during, [false, "context-lost"]);
      assert.deepEqual([lr.after.diff, lr.after.magenta], [0, 0]);
      assert.deepEqual(consoleErrors.filter((m) => !/GPU stall|ReadPixels|WebGL: CONTEXT_LOST_WEBGL/.test(m)), []);
      lines.push(`Three.js r${rev}: нулевая поза 1280×720 бит в бит (DataTexture и canvas, с MSAA и без); потеря и восстановление контекста — снова бит в бит`);
      await context.close();
    }

    // 2. Четыре экрана: нет цвета очистки ни на одном кадре, кадр GPU равен растеризации на процессоре.
    for (const [w, h] of VIEWPORTS) {
      trace(`экран ${w}×${h}`);
      const { context, page, consoleErrors } = await open({ width: w, height: h });
      const s = await page.evaluate((o) => window.harness.setup(o), { antialias: false, match: { street: MATCH } });
      const times = [];
      let magenta = 0;
      for (let f = 1; f <= 1320; f += 12) {
        const r = await page.evaluate((x) => window.harness.frame(x), (f - 1) / 60);
        magenta += r.magenta;
        if (r.rendered) times.push(r.syncMs);
      }
      assert.equal(magenta, 0, `${w}×${h}: виден фон`);
      const compare = [];
      for (const tt of [4 - 1 / 60, 16.4]) {
        const r = await page.evaluate((x) => window.harness.frame(x), tt);
        const { b64 } = await page.evaluate(() => window.harness.pixels());
        const gpu = Buffer.from(b64, "base64");
        const shot = r.camera === 0 ? SHOT_CITY : SHOT_STREET;
        const plan = planShot(shot, { width: s.width, height: s.height, match: shot.name === "street" ? MATCH : null });
        const st = shotState(shot, plan, filmAt(tt).progress);
        const cpu = rasterize(shot.mesh, viewUniforms(shot, st), s.width, s.height, photos[r.camera]);
        let over2 = 0;
        let worst = 0;
        let sum = 0;
        for (let i = 0; i < gpu.length; i += 4) {
          let e = 0;
          for (let c = 0; c < 3; c += 1) e = Math.max(e, Math.abs(gpu[i + c] - cpu.color[i + c]));
          worst = Math.max(worst, e);
          sum += e;
          if (e > 2) over2 += 1;
        }
        const share = over2 / (gpu.length / 4);
        compare.push(`${shot.name} ${(100 * share).toFixed(3)}% > 2 уровней, среднее ${(sum / (gpu.length / 4)).toFixed(3)}, максимум ${worst}`);
        assert.ok(share < 0.005, `${w}×${h} ${shot.name}: доля расхождений ${share}`);
      }
      times.sort((a, b) => a - b);
      lines.push(`${w}×${h} (холст ${s.width}×${s.height}): фон 0 px на ${Math.ceil(1320 / 12)} кадрах; seek+readPixels медиана ${times[times.length >> 1].toFixed(1)} мс, максимум ${times.at(-1).toFixed(1)} мс; GPU и процессор: ${compare.join("; ")}`);
      assert.deepEqual(consoleErrors, []);
      await context.close();
    }

    // 3. Плотность пикселей 2: холст 780×1688, тот же отказ от фона.
    {
      const { context, page } = await open({ width: 390, height: 844 }, 3);
      const s = await page.evaluate((o) => window.harness.setup(o), {});
      assert.deepEqual([s.width, s.height], [780, 1688], "dpr ограничен двумя");
      for (const tt of [0, 3.99, 16.4, 21.99]) assert.equal((await page.evaluate((x) => window.harness.frame(x), tt)).magenta, 0);
      lines.push("390×844 при dpr 3: холст 780×1688 (предел 2), фона нет");
      await context.close();
    }

    // 4. Контроллер на настоящих <video>: стоп-кадр снимается только при нужном кадре на экране.
    if (film && room) {
      trace("контроллер на <video>");
      const { context, page } = await open({ width: 768, height: 1024 });
      await page.evaluate(() => window.harness.setup({}));
      const c = await page.evaluate((seed) => window.harness.controller(seed), 1729);
      trace(`контроллер: ${JSON.stringify(c)}`);
      assert.equal(c.bad, 0, `неверный кадр без стоп-кадра: ${JSON.stringify(c.sample)}`);
      assert.ok(c.shows > 5);
      assert.ok(c.maxActive <= 2, `seek в работе: ${c.maxActive}`);
      assert.deepEqual(c.inflight, [1, 1]);
      assert.equal(c.maxOpen, 1);
      assert.equal(c.final.still, null);
      assert.ok(c.direct.every((d) => d.ok));
      assert.deepEqual(c.direct.map((d) => [d.t, d.stills, d.frame]), [[14, ["14", null], 289], [16.4, ["16.4", null], null], [14, ["14", null], 289], [14, ["14", null], 289]],
        "стоп-кадр показан сразу и снят один раз — когда на экране нужный кадр");
      lines.push(`контроллер, 40 команд и 4 прямых перехода: неверных показов ${c.bad} из ${c.shows}; seek в работе на видео ≤ 1 (по событиям документа на два видео ${c.maxActive}); незакрытых ${c.maxOpen}; устаревших событий отброшено ${c.stale}; итоги ${JSON.stringify(c.reasons)}; прямые переходы ${c.direct.map((d) => `${d.from}→${d.t} за ${d.ms.toFixed(0)} мс`).join(", ")}; стоп-кадр держался ${c.stillMs ? c.stillMs.map((x) => x.toFixed(0)).join("…") : "—"} мс`);
      await context.close();
    } else {
      lines.push("контроллер на <video> не проверен: ffmpeg недоступен");
    }
    assert.equal(blocked, 0, "страница не обращалась наружу");
    lines.push(`внешних запросов: ${blocked}`);
  } finally {
    await browser.close();
    server.close();
    rmSync(tmp, { recursive: true, force: true });
  }
  for (const line of lines) t.diagnostic(line);
});
