// Apply the same confidence and agreement checks as the local interactive stream.
function recognise(frames, score, model) {
  if (frames.length < 4) return null;
  const [threshold, margin] = model.gate;
  const windows = [frames];
  for (const fraction of [0.1, 0.2]) {
    const n = Math.floor(fraction*frames.length);
    if (n && frames.length-2*n >= 5) windows.push(frames.slice(n,-n));
  }
  const rows = windows.map(features);
  const quality = rows.map(r => r.filter(x => x[83] > 0).length/24);
  const scores = rows.map(score);
  const leader = scores[0].indexOf(Math.max(...scores[0]));
  const passes = (p, minimum) => p[leader] >= minimum &&
    p[leader]-Math.max(...p.filter((_,i) => i !== leader)) >= margin;
  const word = Object.keys(model.labels)[leader];
  if (quality[0] < 0.42) return null;
  if (passes(scores[0],threshold)) return word;
  if (scores.length !== 3 || Math.min(...quality) < 0.42 || !passes(scores[0],0.5)) return null;
  const mean = scores[0].map((_,i) => scores.reduce((sum,s) => sum+s[i],0)/3);
  return scores.slice(1).every(p => passes(p,threshold)) && passes(mean,threshold) ? word : null;
}

function signStream(model, update) {
  const score = classifier(model);
  let frames = [], count = 0, last = -Infinity, wrist = -Infinity, rearm = false;
  return f => {
    const {t,seen} = f;
    if (frames.length && t-frames.at(-1).t > 0.35) {
      frames = [];
      count = 0;
      update("Ready","Keep your hands in view.");
    }
    if (rearm) {
      if (seen) last = t;
      if (t-last < 0.35) return;
      rearm = false;
    }
    if (!frames.length && !seen) return;
    frames.push(f);
    if (seen) {
      last = t;
      count++;
      wrist = -Infinity;
    } else if (f.raised) wrist = t;
    const duration = last-frames[0].t;
    const complete = count >= 4 && duration >= 0.24;
    if (count >= 2) update(complete ? "Reading sign" : "Tracking", "Finish the sign, then lower your hands.");
    if (t-last < (t-wrist <= 0.16 ? 0.55 : 0.25) && t-frames[0].t < 3) return;
    rearm = count >= 2 && t-last < 0.35;
    if (count >= 2) {
      const key = complete ? recognise(frames.filter(x => x.t <= last),score,model) : null;
      if (key) update("Recognised","Lower your hands before the next sign.",key);
      else update("No clear match","Lower your hands, then try the sign again.");
    }
    frames = [];
    count = 0;
  };
}
