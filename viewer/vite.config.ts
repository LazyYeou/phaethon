import { defineConfig } from "vite";

// Telemetry exported by scripts/export_telemetry.py is served (and copied into the build) as-is.
export default defineConfig({
  base: "./",
  publicDir: "../telemetry",
});
