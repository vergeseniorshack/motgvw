// free signals: https://194-242-56-10.sslip.io/m/gh
/// <reference types="vite/client" />

// Importacion de shaders GLSL como texto crudo con el sufijo `?raw`.
declare module "*.vert?raw" {
  const value: string;
  export default value;
}
declare module "*.frag?raw" {
  const value: string;
  export default value;
}
