// eigen.ts
// -----------------------------------------------------------------------------
// Autovalores/autovectores de una matriz real simetrica KxK por el metodo de
// Jacobi ciclico. Se usa para evolucionar el estado cuantico ψ(t)=V e^{-iwt} V^T ψ0
// del motor de composicion en vivo (K pequeño, K~8..16).

export interface EigenResult {
  values: Float64Array;    // autovalores (K)
  vectors: Float64Array[]; // vectors[i] = i-esimo autovector columna (K)
}

export function jacobiEigenSymmetric(Ain: number[][], maxSweeps = 60): EigenResult {
  const n = Ain.length;
  const A = Ain.map((row) => row.slice());
  // V = identidad
  const V: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
  );

  const offDiag = (): number => {
    let s = 0;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) s += A[p][q] * A[p][q];
    return s;
  };

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    if (offDiag() < 1e-18) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-15) continue;
        const app = A[p][p];
        const aqq = A[q][q];
        const apq = A[p][q];
        const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
        const c = Math.cos(phi);
        const s = Math.sin(phi);
        // Rotacion de Givens en el plano (p,q).
        for (let k = 0; k < n; k++) {
          const akp = A[k][p];
          const akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k];
          const aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p];
          const vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }

  const values = new Float64Array(n);
  for (let i = 0; i < n; i++) values[i] = A[i][i];
  const vectors: Float64Array[] = [];
  for (let j = 0; j < n; j++) {
    const col = new Float64Array(n);
    for (let i = 0; i < n; i++) col[i] = V[i][j];
    vectors.push(col);
  }
  return { values, vectors };
}
