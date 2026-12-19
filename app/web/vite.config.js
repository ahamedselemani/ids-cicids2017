import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Les appels /api et /figures sont redirigés vers l'API Python (port 8000)
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://localhost:8000",
      "/figures": "http://localhost:8000",
    },
  },
});
