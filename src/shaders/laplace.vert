// laplace.vert
// -----------------------------------------------------------------------------
// Deforma una malla plana (PlaneGeometry) en la topografia del plano de Laplace
// |X(s)| con s = sigma + j*omega.  Cada armonico aporta un pico resonante (polo)
// cuyo centro en el plano (sigma, omega) ROTA con el angulo de fase-espacio uAlpha
// (FrFT) y se DESPLAZA con la atenuacion uSigma (Laplace).
//
// Ejes (en coordenadas locales de la malla, XY):
//   pos.x in [-1,1]  ->  sigma  (atenuacion)
//   pos.y in [-1,1]  ->  omega  (frecuencia, fraccion 0..1)
//   z (salida)       ->  |X(s)| (amplitud, altura)
// La malla se rota -90 grados en X desde el CPU, asi z-local se vuelve altura Y.

uniform float uAlpha;        // orden FrFT a (= grados/90), rango util ~[-2, 2]
uniform float uSigma;        // atenuacion de Laplace (controla posicion del polo)
uniform float uF0Norm;       // fundamental normalizada (fraccion del eje omega)
uniform int   uNumHarmonics; // numero de armonicos
uniform float uAmp;          // ganancia global de altura
uniform float uTime;         // tiempo (animacion sutil)

varying float vHeight;
varying float vPhase;
varying vec2  vSurf;
varying vec3  vWorld;

const float PI = 3.141592653589793;
const float HEIGHT_SCALE = 1.6;

void main() {
  vec3 pos = position;

  float sigma = pos.x * 3.0;                 // sigma en [-3, 3]
  float omega = pos.y * 0.5 + 0.5;           // frecuencia en [0, 1]

  float ang = uAlpha * PI * 0.5;             // angulo de rotacion en fase-espacio
  float ca = cos(ang);
  float sa = sin(ang);

  float h = 0.0;
  float phase = 0.0;

  // Suma de resonancias (polos) — bucle acotado a 16 por limites de GLSL.
  for (int k = 1; k <= 16; k++) {
    if (k > uNumHarmonics) break;
    float fk  = clamp(uF0Norm * float(k), 0.0, 1.0);
    float amp = uAmp / float(k);

    // Centro del polo en (sigma, omega): parte real = -uSigma, imaginaria = fk.
    float cs = -uSigma;
    float co = fk;

    // Rotacion del polo alrededor de (0, 0.5) por el angulo de FrFT.
    float rs = ca * cs - sa * (co - 0.5);
    float ro = sa * cs + ca * (co - 0.5) + 0.5;

    // Latido temporal muy leve para dar vida a la superficie.
    float breathe = 1.0 + 0.05 * sin(uTime * 1.3 + float(k));

    // Pico tipo Lorentziana (respuesta cerca de un polo).
    float dw = 0.012;
    float d2 = (sigma - rs) * (sigma - rs) + (omega - ro) * (omega - ro) * 9.0;
    h += amp * breathe * dw / (d2 + dw);

    phase += atan(omega - ro, sigma - rs) * amp;
  }

  vHeight = h;
  vPhase  = phase;
  vSurf   = vec2(sigma, omega);

  vec3 displaced = vec3(pos.x, pos.y, h * HEIGHT_SCALE);
  vWorld = (modelMatrix * vec4(displaced, 1.0)).xyz;

  gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced, 1.0);
}
