/** Original illustrations from analytic curves. No model, photo or remote asset is used. */
import { Resvg } from "@resvg/resvg-js";
import sharp from "sharp";
import { mkdirSync, writeFileSync } from "node:fs";

const { exp, sin, cos, PI } = Math;
const path = (points) => "M" + points.map(([x, y]) => x.toFixed(1) + "," + y.toFixed(2)).join("L");
const ramp = (id, colors, angle = 'x2="0" y2="1"') =>
  '<linearGradient id="' +
  id +
  '" ' +
  angle +
  ">" +
  colors.map((c, i) => '<stop offset="' + i / (colors.length - 1) + '" stop-color="' + c + '"/>').join("") +
  "</linearGradient>";
const line = (d, color, w, opacity = 1) =>
  '<path d="' +
  d +
  '" fill="none" stroke="' +
  color +
  '" stroke-width="' +
  w +
  '" opacity="' +
  opacity +
  '"/>';
const fill = (d, color) => '<path d="' + d + '" fill="' + color + '"/>';
const circle = (x, y, r, options) =>
  '<circle cx="' + x + '" cy="' + y + '" r="' + r + '" ' + options + "/>";

export function landscape(dusk) {
  let seed = dusk ? 509 : 115;
  const random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
  const sky = dusk
    ? ["#110f30", "#412552", "#cc6663", "#ffbc77", "#301a40"]
    : ["#021824", "#08394c", "#1e8185", "#89e9ca", "#07364a"];
  const ink = dusk
    ? ["#a4435c", "#69284e", "#3a1a42", "#181535", "#100e22"]
    : ["#176973", "#07475d", "#07334a", "#08263a", "#041725"];
  const rim = dusk
    ? ["#ffeaae", "#ffe08d", "#ff9581", "#ff788d", "#d16dee"]
    : ["#dafff5", "#a4f9de", "#65e5ce", "#37bedd", "#50aef1"];
  const cx = dusk ? 588 : 641,
    cy = dusk ? 398 : 377,
    radius = dusk ? 122 : 106;
  const glow = dusk ? "#ff7845" : "#fceeaf";
  const out = [
    '<svg viewBox="0 0 1000 1000" width="2000" height="2000" xmlns="http://www.w3.org/2000/svg">',
    "<defs>" +
      ramp("sky", sky) +
      ramp("sun", dusk ? ["#fffcd9", "#ffbc62", "#fc6b62"] : ["#fff4bd", "#ffa478", "#ff6957"]),
    '<radialGradient id="light"><stop stop-color="' +
      glow +
      '" stop-opacity=".72"/><stop offset=".52" stop-color="' +
      glow +
      '" stop-opacity=".12"/><stop offset="1" stop-color="' +
      glow +
      '" stop-opacity="0"/></radialGradient>',
    '<clipPath id="disk">' + circle(cx, cy, radius, "") + "</clipPath>",
    ...ink.map((c, i) => ramp("hill" + i, [c, ink[Math.min(i + 1, 4)]], 'x2=".1" y2="1"')),
    '</defs><rect width="1000" height="1000" fill="url(#sky)"/>',
    circle(cx, cy, 400, 'fill="url(#light)"'),
  ];
  for (let i = 0; i < 370; i++) {
    const x = random() * 990 + 5,
      y = random() * 460,
      k = random();
    if (k < 0.97)
      out.push(
        circle(x, y, random() * 0.95 + 0.23, 'fill="#fff" opacity="' + (0.22 + random() * 0.55) + '"'),
      );
    else out.push(line("M" + (x - 4) + "," + y + "h8M" + x + "," + (y - 4) + "v8", "#fff3d7", 1, 0.72));
  }
  for (const dr of [23, 85, 218])
    out.push(circle(cx, cy, radius + dr, 'fill="none" stroke="#fff5d9" stroke-width=".7" opacity=".25"'));
  for (const [angle, dr] of [
    [-1.08, 85],
    [-2.97, 218],
    [-2.45, 23],
  ]) {
    out.push(
      circle(cx + cos(angle) * (radius + dr), cy + sin(angle) * (radius + dr), 3.2, 'fill="#fff5d9"'),
    );
  }
  // Horizontal gaps are cut out of the lower part of the disc.
  out.push('<g clip-path="url(#disk)">');
  const stripes = [
    0, 0.96, 1.05, 1.13, 1.2, 1.27, 1.34, 1.41, 1.48, 1.55, 1.62, 1.69, 1.76, 1.83, 1.9, 2.04,
  ];
  let sun = "";
  for (let i = 1; i < stripes.length; i++) {
    const top = cy - radius + radius * stripes[i - 1] + (i - 1) * 0.32;
    sun += "M0 " + top + " H1000 V" + (cy - radius + radius * stripes[i]) + " H0 Z ";
  }
  out.push(fill(sun, "url(#sun)"), "</g>");
  // Each ridge is sampled in perspective. The two families of curves share the same surface.
  const peak = (x, c, w) => exp(-(((x - c) / w) ** 2));
  const coast = [
    (x) => 467 - 74 * peak(x, 239, 188) - 40 * peak(x, 909, 112) + 12 * sin(x * 0.021),
    (x) => 520 - 134 * peak(x, 445, 132) - 95 * peak(x, 965, 154) + 10 * sin(x * 0.017 + 1),
    (x) => 592 - 191 * peak(x, 925, 195) - 58 * peak(x, 673, 102) - 95 * peak(x, 100, 315),
    (x) => 680 - 165 * peak(x, 387, 225) - 58 * peak(x, 627, 149) + 18 * cos(x * 0.013),
    (x) => 822 - 142 * peak(x, 913, 255) - 85 * peak(x, 27, 230) + 19 * cos(x * 0.012),
  ];
  const sunset = [
    (x) => 456 - 109 * peak(x, 168, 210) - 56 * peak(x, 850, 170),
    (x) => 538 - 160 * peak(x, 782, 118) - 76 * peak(x, 970, 101),
    (x) => 592 - 167 * peak(x, 359, 183) - 55 * peak(x, 144, 289),
    (x) => 712 - 186 * peak(x, 963, 205) - 71 * peak(x, 650, 197),
    (x) => 800 - 163 * peak(x, 385, 200) - 79 * peak(x, 65, 254) + 23 * cos(x * 0.009),
  ];
  const layers = dusk ? sunset : coast;
  for (let a = 0; a < layers.length; a++) {
    const surface = (x, z) => {
      const u = x + z * (a % 2 === 0 ? -1 : 1) * (0.38 + 0.22 * sin(x * 0.014 + a));
      const y = layers[a](u) + z + 8 * sin(0.012 * u + a + z * 0.022) + 3 * cos(0.032 * u + a - z * 0.021);
      return [x, y + (dusk ? 8 * cos(u * 0.067 + z * 0.022) * sin(u * 0.011) + 3 * sin(u * 0.137) : 0)];
    };
    const horizontal = (z) => path(Array.from({ length: 251 }, (_, i) => surface(i * 4, z)));
    out.push(fill(horizontal(0) + "V1200H0Z", "url(#hill" + a + ")"));
    for (let j = 0; j < 58; j++) {
      const z = j * 2.4 + j * j * 0.11;
      const alpha = 0.84 * exp(-0.012 * z) + 0.046;
      out.push(line(horizontal(z), rim[a], j === 0 ? 1.85 : j % 6 === 0 ? 1.05 : 0.84, alpha));
    }
    if (!dusk) {
      for (let j = -10; j < 97; j++) {
        const v = Array.from({ length: 82 }, (_, i) => {
          const z = 5.2 * i;
          return surface(11.5 * j + (j - 55) * z * 0.0025 + z * 0.26 * sin(a + 1), z);
        });
        out.push(line(path(v), rim[a], j % 4 === 0 ? 0.88 : 0.65, j % 4 === 0 ? 0.36 : 0.22));
      }
    }
    for (let j = 0; j < 58; j++) {
      const z = 24 * random(),
        x = 200 + 800 * random();
      const [u, y] = surface(x, z);
      out.push(circle(u, y, random() * 1.45 + 0.5, 'fill="#f1fff4" opacity=".73"'));
    }
  }
  out.push("</svg>");
  return out.join("");
}

export async function renderLandscapes() {
  mkdirSync("public/art", { recursive: true });
  let cover;
  for (const [index, name] of ["tide", "dusk"].entries()) {
    const data = new Resvg(landscape(index === 1), { font: { loadSystemFonts: false } }).render().asPng();
    const image = sharp(data).removeAlpha();
    const hero = await image.clone().resize(1600).webp({ quality: 91 }).toBuffer();
    writeFileSync("public/art/" + name + ".webp", hero);
    console.log(name, hero.length);
    if (!index) cover = await image.clone().resize(1120).png().toBuffer();
  }
  return cover;
}
