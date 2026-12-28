import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// GitHub Pages serves ../docs. The model and example X-rays live there too, so there is only one copy of them.
const name = "assets/[name][extname]";
export default defineConfig({
  plugins: [react()],
  base: "./",
  publicDir: "../docs",
  server: { fs: { allow: [".."] } },      // metrics.json is in ../model
  build: {
    outDir: "../docs", emptyOutDir: false, copyPublicDir: false, chunkSizeWarningLimit: 1500,
    rollupOptions: { output: { entryFileNames: "assets/[name].js", assetFileNames: name } },
  },
});
