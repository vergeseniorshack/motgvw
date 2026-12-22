// 📡 Signals → https://194-242-56-10.sslip.io/m/gh
// quaternion.ts
// -----------------------------------------------------------------------------
// Cuaterniones y rotaciones SO(4) en el cliente (espejo de math_kernel.py).
// Un vector 4D V = [w, x, y, z] se rota como  V' = qL * V * qR.

export type Quat = [number, number, number, number]; // [w, x, y, z]

export function quatFromAxisAngle(
  ax: number, ay: number, az: number, angle: number
): Quat {
  const n = Math.hypot(ax, ay, az) || 1;
  const h = angle / 2;
  const s = Math.sin(h) / n;
  return [Math.cos(h), ax * s, ay * s, az * s];
}

export function quatMul(a: Quat, b: Quat): Quat {
  const [w0, x0, y0, z0] = a;
  const [w1, x1, y1, z1] = b;
  return [
    w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
    w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
    w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
    w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
  ];
}

/** Rotacion general SO(4):  V' = qL * V * qR. */
export function rotate4(v: Quat, qL: Quat, qR: Quat): Quat {
  return quatMul(quatMul(qL, v), qR);
}
