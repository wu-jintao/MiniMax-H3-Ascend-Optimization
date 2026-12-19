import { defineConfig } from "astro/config";
export default defineConfig({
  site: "https://wu-jintao.github.io",
  base: "/MiniMax-H3-Ascend-Optimization",
  trailingSlash: "always",
  output: "static",
  build: { inlineStylesheets: "always" },
});
