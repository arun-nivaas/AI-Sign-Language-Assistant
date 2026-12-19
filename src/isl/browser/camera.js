const library = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304';
const models = 'https://storage.googleapis.com/mediapipe-models';

async function trackers() {
  const {FilesetResolver, HandLandmarker, PoseLandmarker} = await import(library+'/vision_bundle.mjs');
  const files = await FilesetResolver.forVisionTasks(library+'/wasm');
  const hands = await HandLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetPath:models+'/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'},
    numHands:2, minHandDetectionConfidence:0.4, minHandPresenceConfidence:0.4
  });
  try {
    const pose = await PoseLandmarker.createFromOptions(files, {
      baseOptions: {modelAssetPath:models+'/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'}
    });
    return {hands,pose,edges:HandLandmarker.HAND_CONNECTIONS};
  } catch (err) {
    hands.close();
    throw err;
  }
}

// Community Cloud renders the creator link in its same-origin host page.
function hideCreatorLink() {
  if (location.hostname !== 'ai-sign-language-assistant.streamlit.app') return;
  try {
    const host = window.parent.document;
    const style = host.createElement('style');
    style.textContent = 'a[href="https://share.streamlit.io/user/arun-nivaas"] { display: none !important; }';
    host.head.appendChild(style);
    return style;
  } catch {
    // An isolated embed may restrict the host document. Keep the camera usable.
    return undefined;
  }
}

export default function({parentElement:root,data}) {
  const creatorStyle = hideCreatorLink();
  const get = id => root.querySelector('#'+id);
  const video = get('video'), overlay = get('outline'), button = get('enable');
  const frame = document.createElement('canvas');
  const ctx = frame.getContext('2d'), pen = overlay.getContext('2d');
  const audio = new Audio();
  let session = 0, stream, timer, tools, loading, active = false, disposed = false;

  function update(state, hint, key) {
    get('state').textContent = state;
    get('hint').textContent = hint;
    get('word').textContent = key ? data.model.labels[key] : '';
    if (key && get('voice').checked) {
      audio.src = data.clips[key];
      audio.play().catch(err => {
        if (err.name === 'NotAllowedError') get('hint').textContent = 'Allow sound in your browser for voice output.';
      });
    }
  }

  function stop(message='') {
    active = false;
    session++;
    clearTimeout(timer);
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
    video.srcObject = null;
    audio.pause();
    pen.clearRect(0,0,overlay.width,overlay.height);
    get('panel').classList.remove('running');
    frame.width = overlay.width = 0;
    get('message').textContent = message;
    button.textContent = 'Enable camera';
    update('Ready','Start with your hands down, then make one sign.');
  }

  function processFrame(step) {
    if (frame.width !== video.videoWidth || frame.height !== video.videoHeight) {
      frame.width = overlay.width = video.videoWidth;
      frame.height = overlay.height = video.videoHeight;
    }
    ctx.drawImage(video,0,0);
    const t = performance.now()/1000;
    const poses = tools.pose.detect(frame).landmarks;
    const detected = tools.hands.detect(frame);
    step(observation(t,detected,poses));
    pen.clearRect(0,0,overlay.width,overlay.height);
    if (!get('outlines').checked) return;
    pen.lineWidth = 3;
    detected.landmarks.forEach((points,i) => {
      pen.strokeStyle = i ? '#58ffd9' : '#ffd860';
      pen.beginPath();
      for (const {start,end} of tools.edges) {
        pen.moveTo(points[start].x*overlay.width,points[start].y*overlay.height);
        pen.lineTo(points[end].x*overlay.width,points[end].y*overlay.height);
      }
      pen.stroke();
    });
  }

  async function start() {
    if (!navigator.mediaDevices?.getUserMedia) {
      stop('Open this app over HTTPS in a browser with camera support.');
      return;
    }
    active = true;
    const id = ++session;
    const step = signStream(data.model,update);
    button.textContent = 'Stop camera';
    get('message').textContent = 'Loading hand and pose tracking…';
    // Unlock the audio element on the user's click without playing a word.
    audio.src = 'data:audio/wav;base64,UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA==';
    audio.play().catch(() => {});
    try {
      if (!loading) {
        loading = trackers().then(result => {
          tools = result;
          if (disposed) release();
        });
      }
      await loading;
    } catch {
      loading = null;
      if (session === id) stop('Tracking could not load. Check access to jsDelivr and Google Storage, then retry.');
      return;
    }
    if (session !== id) return;
    get('message').textContent = 'Allow camera access in your browser.';
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video:{width:{ideal:640},height:{ideal:480},facingMode:'user'},audio:false
      });
      if (session !== id) { media.getTracks().forEach(track => track.stop()); return; }
      stream = media;
      video.srcObject = media;
      media.getVideoTracks()[0].onended = () => {
        if (session === id) stop('Camera disconnected. Reconnect and try again.');
      };
      await video.play();
    } catch {
      if (session === id) stop('Check camera permissions, close other camera apps and try again.');
      return;
    }
    if (session !== id) return;
    get('message').textContent = '';
    get('panel').classList.add('running');
    let previous = -1;
    function tick() {
      if (session !== id) return;
      const start = performance.now();
      if (video.readyState >= 2 && previous !== video.currentTime) {
        previous = video.currentTime;
        try { processFrame(step); }
        catch { stop('Tracking stopped. Enable the camera to try again.'); return; }
      }
      timer = setTimeout(tick,Math.max(5,1000/12-(performance.now()-start)));
    }
    tick();
  }

  function release() {
    tools?.hands.close();
    tools?.pose.close();
    tools = loading = null;
  }

  button.onclick = () => active ? stop() : start();
  get('voice').onchange = e => { if (!e.target.checked) audio.pause(); };
  get('mirror').onchange = e => get('feed').classList.toggle('mirror',e.target.checked);
  const hide = () => { if (document.hidden) stop(); };
  document.addEventListener('visibilitychange',hide);
  const leave = () => stop();
  window.addEventListener('pagehide',leave);
  return () => {
    creatorStyle?.remove();
    disposed = true;
    stop();
    release();
    document.removeEventListener('visibilitychange',hide);
    window.removeEventListener('pagehide',leave);
  };
}
