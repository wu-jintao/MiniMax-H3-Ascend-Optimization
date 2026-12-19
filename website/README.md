# Build the interactive report

[English](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/) · [简体中文](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/zh/)

The site is static. [Astro](https://astro.build/) renders both languages from the same measurement files. The operation picker reads the paired medians. The interactive grid shows the coordinates, overlap and rank of any of the 441 tiles in a 4K decode.

## Local preview

Use Node.js 22.23.4 or newer with npm. From the project root, verify the benchmark inputs first.

```bash
python3 tools/verify.py
cd website
npm ci --ignore-scripts
npm run build
npm run preview
```

Open the address printed by Astro under `/MiniMax-H3-Ascend-Optimization/`. The Chinese route is `/MiniMax-H3-Ascend-Optimization/zh/`. To serve a fork, adjust `site` and `base` in [astro.config.mjs](astro.config.mjs) and the project links in [src/lib.ts](src/lib.ts).

## Artwork

[landscapes.mjs](scripts/landscapes.mjs) defines two procedural landscapes, using a seeded sequence for the star field and analytic curves for the ridges. It reads no photographs or model output. [art.mjs](scripts/art.mjs) uses [Satori](https://github.com/vercel/satori), resvg and the local fonts to typeset the three banners.

```bash
npm run art
npm run build
```

| File | Destination |
|---|---|
| `public/header.png` | Repository README |
| `public/profile.png` | GitHub profile |
| `public/share.png` | Social preview, 1280 × 640 |
| `public/art/*.webp` | Hero backgrounds and tile diagrams |

The generated banners are checked in so readers can view the repository without building the site. The separate Pages branch only needs the contents of `dist/` including `.nojekyll`. It serves no model, backend, tracking pixel or third-party analytics. [GitHub Pages publishing sources](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
