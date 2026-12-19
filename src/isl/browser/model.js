// Forward pass for the exported 86-feature Keras ensemble. Matrices are row-major.
function unpack(encoded) {
  return new Float32Array(Uint8Array.from(atob(encoded), c => c.charCodeAt(0)).buffer);
}

function affine(x, weights, bias) {
  const out = new Float64Array(bias);
  for (let i = 0, k = 0; i < x.length; i++) {
    for (let j = 0; j < out.length; j++) out[j] += x[i] * weights[k++];
  }
  return out;
}

const sigmoid = x => 1 / (1 + Math.exp(-x));
const relu = x => Math.max(0, x);

function gru(rows, [kernel, recurrent, bias]) {
  const n = bias.length / 6;
  let h = new Float64Array(n);
  for (const row of rows) {
    const a = affine(row, kernel, bias.subarray(0, 3*n));
    const b = affine(h, recurrent, bias.subarray(3*n));
    for (let i = 0; i < n; i++) {
      const z = sigmoid(a[i] + b[i]);
      const r = sigmoid(a[n+i] + b[n+i]);
      h[i] = z*h[i] + (1-z)*Math.tanh(a[2*n+i] + r*b[2*n+i]);
    }
  }
  return h;
}

function lstm(rows, [kernel, recurrent, bias]) {
  const n = bias.length / 4;
  const h = new Float64Array(n), cell = new Float64Array(n);
  for (const row of rows) {
    const a = affine(h, recurrent, affine(row, kernel, bias));
    for (let i = 0; i < n; i++) {
      cell[i] = sigmoid(a[n+i])*cell[i] + sigmoid(a[i])*Math.tanh(a[2*n+i]);
      h[i] = sigmoid(a[3*n+i])*Math.tanh(cell[i]);
    }
  }
  return h;
}

function vote(rows, net) {
  let state;
  if (net.pool) {
    const cols = rows[0].map((_, i) => rows.map(r => r[i]));
    const avg = cols.map(c => c.reduce((a,b) => a+b, 0) / c.length);
    state = affine(avg.concat(cols.map(c => Math.max(...c))), ...net.pool).map(relu);
  } else if (net.gru) {
    state = gru(rows, net.gru);
  } else {
    const conv = rows.slice(2).map((_, i) =>
      affine(rows.slice(i, i+3).flat(), ...net.conv).map(relu));
    state = [...lstm(conv, net.forward), ...lstm(conv.reverse(), net.backward)];
  }
  const logits = affine(state, ...net.output);
  const max = Math.max(...logits);
  const exp = logits.map(x => Math.exp(x - max));
  const sum = exp.reduce((a,b) => a+b);
  return exp.map(x => x/sum);
}

function classifier(model) {
  const mean = unpack(model.mean), std = unpack(model.std);
  const nets = model.votes.map(net => Object.fromEntries(
    Object.entries(net).map(([key, values]) => [key, values.map(unpack)])));
  return rows => {
    const scaled = rows.map(row => row.map((v,i) =>
      Math.max(-5, Math.min(5, (v - mean[i])/std[i]))));
    const scores = Array(Object.keys(model.labels).length).fill(0);
    for (const net of nets) {
      vote(scaled, net).forEach((v,i) => scores[i] += v/nets.length);
    }
    return scores;
  };
}
