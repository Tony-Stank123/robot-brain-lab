import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { notices } from "./notices";

// The built page ships inside the Python package, so running the app does not need Node.
export default defineConfig({
  plugins: [react(), notices()],
  build: {
    outDir: process.env.ROBOTLAB_WEB_OUT ?? "../src/robotlab/web_dist",
    emptyOutDir: true,
    rolldownOptions: {
      // Short names: Git and Windows both struggle with paths over 260 characters.
      output: {
        entryFileNames: "assets/[hash].js",
        chunkFileNames: "assets/[hash].js",
        assetFileNames: "assets/[hash][extname]",
      },
    },
  },
});
