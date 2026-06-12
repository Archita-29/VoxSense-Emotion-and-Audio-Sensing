import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Proxy API calls in dev so you don't need CORS locally
    proxy: {
      "/predict": "http://localhost:8000",
    },
  },
});
