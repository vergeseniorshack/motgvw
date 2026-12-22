// 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import { defineConfig } from "vite";

// Los shaders GLSL se importan como texto crudo con el sufijo `?raw`
// (soporte nativo de Vite), por lo que no se necesita ningun plugin extra.
export default defineConfig({
  server: {
    port: 5173,
    open: true,
  },
  build: {
    target: "es2020",
  },
});
