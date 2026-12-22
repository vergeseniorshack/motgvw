// laplace.frag
// -----------------------------------------------------------------------------
// Colorea la superficie de Laplace segun modo:
//   uColorMode == 0  ->  mapa de FASE  (matiz que cicla con arg X(s))
//   uColorMode == 1  ->  mapa de AMPLITUD (paleta calida por altura |X(s)|)
// Iluminacion barata calculando la normal con derivadas de pantalla (dFdx/dFdy).

precision highp float;

uniform int uColorMode;

varying float vHeight;
varying float vPhase;
varying vec2  vSurf;
varying vec3  vWorld;

// Paletas cosenoidales (Inigo Quilez): baratas y suaves.
vec3 palPhase(float t) {
  return 0.5 + 0.5 * cos(6.28318 * (vec3(1.0) * t + vec3(0.00, 0.33, 0.67)));
}
vec3 palAmp(float t) {
  return 0.5 + 0.5 * cos(6.28318 * (vec3(1.0) * t + vec3(0.00, 0.12, 0.25)));
}

void main() {
  vec3 col;
  if (uColorMode == 0) {
    float ph = fract(vPhase * 0.15 + 0.5);
    col = palPhase(ph);
  } else {
    col = palAmp(clamp(vHeight * 1.1, 0.0, 1.0));
  }

  // Normal por derivadas del mundo -> sombreado difuso simple.
  vec3 dx = dFdx(vWorld);
  vec3 dy = dFdy(vWorld);
  vec3 n = normalize(cross(dx, dy));
  vec3 L = normalize(vec3(0.4, 1.0, 0.35));
  float diff = clamp(dot(n, L), 0.0, 1.0);
  float ambient = 0.35;

  col *= ambient + (1.0 - ambient) * diff;

  // Realce sutil de las crestas (picos resonantes).
  col += 0.25 * smoothstep(0.6, 1.0, vHeight);

  gl_FragColor = vec4(col, 1.0);
}
