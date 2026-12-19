// Match the unmirrored hand slots, wrist anchors and 24 samples in features.py.
const dist = (a, b) => Math.hypot(...a.map((x,i) => x-b[i]));
const xy = p => [p.x, p.y];
function observation(t, detected, poses) {
  const pose = poses[0];
  const wrists = [pose?.[15], pose?.[16]];
  const hands = [null, null];
  detected.landmarks.forEach((landmarks, j) => {
    let slot = Number(detected.handedness[j][0].categoryName === 'Left');
    if (wrists.every(w => w?.visibility > 0.45)) {
      const [a,b] = wrists.map(w => dist(xy(w), xy(landmarks[0])));
      if (Math.abs(a-b) > 0.035) slot = Number(b < a);
    }
    if (hands[slot]) slot = 1-slot;
    hands[slot] = landmarks.map(p => [p.x, p.y, p.z]);
  });
  const shoulders = pose && [pose[11],pose[12]].map(p => [...xy(p), p.visibility]);
  const anchor = shoulderFrame(shoulders);
  const seen = hands.some(h => h && (!anchor || h[0][1] < anchor.y + 1.55*anchor.width));
  const raised = anchor && !hands.some(Boolean) &&
    wrists.some(w => w.visibility > 0.4 && w.y < anchor.y + 1.25*anchor.width);
  return {t,hands,shoulders,seen,raised};
}

function shoulderFrame(s) {
  if (!s || Math.min(s[0][2],s[1][2]) < 0.4) return null;
  const [a,b] = s;
  const width = Math.hypot(a[0]-b[0], a[1]-b[1]);
  return width > 0.03 ? {width,x:(a[0]+b[0])/2,y:(a[1]+b[1])/2} : null;
}

function describe(h, anchor) {
  if (!h) return null;
  const centered = h.map(p => p.map((v,i) => v-h[0][i]));
  const scale = Math.max(...centered.map(p => Math.hypot(...p)));
  if (scale <= 1e-5) return null;
  const shape = centered.map(p => p.map(v => v/scale));
  const wrist = anchor ? [(h[0][0]-anchor.x)/anchor.width,(h[0][1]-anchor.y)/anchor.width] : [0,0];
  return {shape,wrist};
}

function sample(a,b,t) {
  const gap = b.t-a.t, u = (t-a.t)/gap;
  const mix = (x,y) => x.map((p,i) => p.map((v,j) => (1-u)*v + u*y[i][j]));
  function blend(x,y) {
    if (gap > 0.21 && u > 0.001 && u < 0.999) return null;
    if (u < 0.00001) return x;
    if (u > 0.99999) return y;
    return x && y ? mix(x,y) : null;
  }
  const frame = shoulderFrame(blend(a.shoulders, b.shoulders));
  const swap = gap <= 0.15 && [a,b].every(f => f.hands.filter(Boolean).length === 1)
    && Boolean(a.hands[0]) !== Boolean(b.hands[0]);
  const slots = swap ? (u < 0.5 ? a : b).hands : a.hands.map((h,i) => blend(h,b.hands[i]));
  const hands = slots.map(h => describe(h,frame)).filter(Boolean);
  if (!hands.length) return Array(86).fill(0);
  const {shape,wrist} = hands.reduce((x,y) => x.wrist[1] <= y.wrist[1] ? x : y);
  const tips = [4,8,12,16,20].map(i => shape[i]);
  const palm = [2,5,9,13,17].map(i => shape[i]);
  const separation = wrist.map((_,i) => Math.abs(hands[0].wrist[i] - hands.at(-1).wrist[i]));
  return [...shape.flat(), ...tips.map(p => Math.hypot(...p)),
    ...tips.slice(1).map((p,i) => dist(p,tips[i])), ...tips.map((p,i) => dist(p,palm[i])),
    ...tips.slice(1).map(p => dist(p,tips[0])), ...wrist, hands.length, ...separation];
}

function features(frames) {
  let j = 1;
  const start = frames[0].t, duration = frames.at(-1).t - start;
  return Array.from({length:24}, (_,k) => {
    const t = start + duration*k/23;
    while (j < frames.length-1 && frames[j].t < t) j++;
    return sample(frames[j-1], frames[j], t);
  });
}
