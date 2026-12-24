import react from "@vitejs/plugin-react-swc"
import { defineConfig, type Plugin } from "vite"

/** One classic script, so the page also opens straight from disk. */
const classicScript: Plugin = {
  name: "classic-script",
  enforce: "post",
  transformIndexHtml: (html) =>
    html.replace(/<script type="module" crossorigin/g, "<script defer").replace(/<link rel="stylesheet" crossorigin/g, '<link rel="stylesheet"'),
}

export default defineConfig({
  base: "./",
  plugins: [react(), classicScript],
  build: {
    cssCodeSplit: false,
    chunkSizeWarningLimit: 1500,
    rollupOptions: { output: { format: "iife", entryFileNames: "designer.js", assetFileNames: "designer[extname]" } },
  },
})
