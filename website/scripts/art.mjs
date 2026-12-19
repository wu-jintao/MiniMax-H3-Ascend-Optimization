/** Render the project header and link preview from typography and the real 4K Ascend A3 Coral Reef output. */
import { readFileSync as read, writeFileSync as write } from "node:fs";
import sharp from "sharp";
import satori from "satori";
import { Resvg } from "@resvg/resvg-js";

const font = (family, weight) => ({
  name: family,
  weight,
  data: read(`node_modules/@fontsource/${family}/files/${family}-latin-${weight}-normal.woff`),
});
const fonts = [font("space-grotesk", 700), font("space-grotesk", 500), font("ibm-plex-mono", 500)];
const el = (type, style, children, other = {}) => ({ type, props: { style, children, ...other } });
const box = (style, children) => el("div", { display: "flex", position: "absolute", ...style }, children);
const rect = (left, top, width, height, backgroundColor) =>
  box({ left, top, width, height, backgroundColor });
const night = "#061d2c",
  mint = "#75f7d5",
  frost = "#f0fbfc";
const pixels = [
  [0, 0],
  [0, 1],
  [0, 2],
  [1, 1],
  [2, 0],
  [2, 1],
  [2, 2],
  [3, -1],
];
const mono = (x, y, text, size = 20, color = mint) =>
  box(
    {
      left: x,
      top: y,
      fontSize: size,
      letterSpacing: 1.5,
      fontFamily: "ibm-plex-mono",
      fontWeight: 500,
      color,
    },
    text,
  );
const heading = (x, y, text, size, color) =>
  box(
    {
      left: x,
      top: y,
      fontSize: size,
      lineHeight: 1.07,
      letterSpacing: -size * 0.041,
      fontWeight: 700,
      color,
    },
    text,
  );

// Real 4096x4096 MiniMax-H3-Image Ascend A3 output (zh4k-002 Coral Reef, SHA e177393f)
const realPhoto = await sharp("public/gallery/zh4k-002-reef-1600.webp")
  .resize(900, 900, { fit: "cover" })
  .jpeg({ quality: 92 })
  .toBuffer();

function banner(width, height, kind) {
  const isProfile = kind === "profile",
    share = kind === "share";
  const imageSize = isProfile ? 520 : share ? 680 : 780;
  const pad = share ? 67 : 76;
  const logoY = isProfile ? 54 : 65;
  const textSize = isProfile ? 74 : share ? 103 : 114;
  const content = [
    el(
      "img",
      {
        position: "absolute",
        top: (height - imageSize) * 0.45,
        right: 0,
        width: imageSize,
        height: imageSize,
      },
      undefined,
      { src: "data:image/jpeg;base64," + realPhoto.toString("base64") },
    ),
    box({
      right: 0,
      top: 0,
      height,
      width: imageSize + 2,
      backgroundImage: `linear-gradient(90deg, ${night} 0%, rgba(6,29,44,.78) 26%, rgba(6,29,44,.12) 72%, rgba(6,29,44,0) 100%)`,
    }),
    ...pixels.map(([x, y]) => rect(pad + 14 * x, logoY + 14 * y, 11, 11, x === 3 ? "#ff9368" : mint)),
    mono(
      pad + 81,
      logoY + 4,
      isProfile ? "WU-JINTAO  +  THEBEARCODING" : "4K IMAGE INFERENCE   /   ATLAS 800I A3",
      isProfile ? 19 : 22,
    ),
    heading(
      pad - 5,
      isProfile ? 117 : share ? 171 : 149,
      isProfile ? "MiniMax-H3 on Ascend" : "MiniMax-H3",
      textSize,
      frost,
    ),
    isProfile
      ? mono(pad, 229, "vLLM-OMNI   +   ASCEND C   +   5 UPSTREAM PRS", 20, "#acc7d4")
      : heading(pad - 4, share ? 278 : 263, "on Ascend A3", textSize, mint),
  ];
  if (!isProfile) {
    content.push(rect(pad, height - 122, share ? 610 : 720, 1, "#456270"));
    content.push(
      mono(pad, height - 88, "4096 × 4096   /   6 STEPS   /   2 DIES   /   5 PRS", share ? 19 : 21, "#e4f1f6"),
    );
  }
  const edge = 32,
    side = isProfile ? 96 : share ? 137 : 158;
  const left = width - side - edge - 22,
    top = height - side - edge - 12;
  for (const [x, y] of [
    [left, top],
    [left + side, top],
    [left, top + side],
    [left + side, top + side],
  ]) {
    content.push(rect(x - 8, y, 18, 2, frost), rect(x, y - 8, 2, 18, frost));
  }
  const tile = side / 3;
  for (let i = 1; i < 3; i++) {
    content.push(
      rect(left + tile * i, top, 1, side, "rgba(245,253,255,.52)"),
      rect(left, top + tile * i, side, 1, "rgba(245,253,255,.52)"),
    );
  }
  content.push(
    box({
      left: left + tile,
      top: top + tile,
      width: tile,
      height: tile,
      border: `2px solid ${mint}`,
      backgroundColor: "rgba(117,247,213,.15)",
    }),
  );
  return el(
    "div",
    {
      position: "relative",
      display: "flex",
      overflow: "hidden",
      width,
      height,
      backgroundColor: night,
      fontFamily: "space-grotesk",
    },
    content,
  );
}

for (const [name, w, h] of [
  ["header", 1472, 540],
  ["share", 1280, 640],
  ["profile", 1344, 322],
]) {
  const svg = await satori(banner(w, h, name), { width: w, height: h, fonts });
  const raw = new Resvg(svg, { font: { loadSystemFonts: false } }).render().asPng();
  const bytes = await sharp(raw)
    .png({ compressionLevel: 9, palette: true, quality: 92 })
    .toBuffer();
  if (name === "share" && bytes.length >= 1000000) throw new Error("Preview is over GitHub’s file limit");
  write(`public/${name}.png`, bytes);
  console.log(name, w, h, bytes.length);
}
