import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Only this file runs in Node; this avoids a dependency on all of Node's types.
declare const process: { env: Record<string, string | undefined> };

export default defineConfig({
  plugins: [react()],
  // In development the API is reached through the same origin, as it is behind nginx.
  server: { port: 8501, proxy: { "/v1": process.env.ANSWERS_API_URL ?? "http://127.0.0.1:8000" } },
});
