const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const camStartBtn = document.getElementById('camStart');
const camStopBtn  = document.getElementById('camStop');
const micStartBtn = document.getElementById('micStart');
const micStopBtn  = document.getElementById('micStop');
const textInput   = document.getElementById('textInput');
const textSendBtn = document.getElementById('textSend');
const textOut     = document.getElementById('textOut');
const fuseOnceBtn = document.getElementById('fuseOnce');
const fuseOut     = document.getElementById('fuseOut');
const autoRun     = document.getElementById('autoRun');
const micStatus   = document.getElementById('micStatus');
const vuFill      = document.getElementById('vuFill');

let camStream = null;
let micStream = null;

// Audio capture to WAV
let audioCtx, sourceNode, processor;
let audioBuffer = [];
let audioSampleRate = 16000;
let vuTimer = null;

function startMic() {
  if (micStream) return;
  navigator.mediaDevices.getUserMedia({audio: true}).then(stream => {
    micStream = stream;
    audioCtx = new (window.AudioContext || window.webkitAudioContext)({sampleRate: 48000});
    sourceNode = audioCtx.createMediaStreamSource(stream);
    processor = audioCtx.createScriptProcessor(4096, 1, 1);
    sourceNode.connect(processor);
    processor.connect(audioCtx.destination);
    processor.onaudioprocess = e => {
      const input = e.inputBuffer.getChannelData(0);
      const ratio = audioCtx.sampleRate / audioSampleRate;
      let idx = 0;
      const outLen = Math.floor(input.length / ratio);
      const out = new Float32Array(outLen);
      for (let i=0;i<outLen;i++){ out[i] = input[Math.floor(idx)]; idx += ratio; }
      audioBuffer.push(out);
      const total = audioBuffer.reduce((s,a)=>s+a.length,0);
      const target = audioSampleRate * 1.5; // keep ~1.5s of audio to ensure we have enough
      while (audioBuffer.length && audioBuffer[0].length < (total - target)) audioBuffer.shift();
    };

    // UI status
    if (micStatus) { micStatus.textContent = 'Mic: On'; micStatus.classList.remove('off'); micStatus.classList.add('on'); }
    if (vuTimer) clearInterval(vuTimer);
    // Simple VU meter using current time domain samples
    vuTimer = setInterval(()=>{
      if (!micStream || !audioCtx) return;
      try {
        // Read a short slice from the last buffer for level estimation
        const last = audioBuffer[audioBuffer.length-1];
        if (!last || last.length === 0) { if (vuFill) vuFill.style.width = '0%'; return; }
        let sum = 0;
        for (let i=0;i<last.length;i++) { const v = last[i]; sum += v*v; }
        const rms = Math.sqrt(sum / last.length); // 0..1
        const db = 20 * Math.log10(rms + 1e-6);   // approx -120..0 dBFS
        // Map db to 0..100%
        const pct = Math.min(100, Math.max(0, ((db + 60) / 60) * 100));
        if (vuFill) vuFill.style.width = pct.toFixed(1) + '%';
      } catch { if (vuFill) vuFill.style.width = '0%'; }
    }, 80);
  }).catch(err => alert('Mic error: '+err));
}
function stopMic() {
  if (processor) processor.disconnect();
  if (sourceNode) sourceNode.disconnect();
  if (audioCtx) audioCtx.close();
  if (micStream) micStream.getTracks().forEach(t=>t.stop());
  processor=sourceNode=audioCtx=micStream=null;
  audioBuffer=[];
  if (vuTimer) { clearInterval(vuTimer); vuTimer=null; }
  if (micStatus) { micStatus.textContent = 'Mic: Off'; micStatus.classList.remove('on'); micStatus.classList.add('off'); }
  if (vuFill) vuFill.style.width = '0%';
}
micStartBtn.onclick = startMic;
micStopBtn.onclick  = stopMic;

function startCam() {
  if (camStream) return;
  navigator.mediaDevices.getUserMedia({video:true}).then(stream => {
    camStream = stream;
    video.srcObject = stream;
  }).catch(err => alert('Camera error: '+err));
}
function stopCam() {
  if (!camStream) return;
  camStream.getTracks().forEach(t=>t.stop());
  camStream = null;
  video.srcObject = null;
}
camStartBtn.onclick = startCam;
camStopBtn.onclick  = stopCam;

async function blobFromFrame() {
  if (!camStream) return null;
  const w = video.videoWidth || 320, h = video.videoHeight || 240;
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, w, h);
  return await new Promise(res => canvas.toBlob(res, 'image/jpeg', 0.7));
}
function concatFloat32(chunks){
  if (!chunks || chunks.length===0) return null;
  const len = chunks.reduce((s,a)=>s+a.length,0);
  const out = new Float32Array(len);
  let off=0;
  for(const c of chunks){ out.set(c, off); off += c.length; }
  return out;
}
function floatTo16BitPCM(float32Array) {
  const buffer = new ArrayBuffer(float32Array.length * 2);
  const view = new DataView(buffer);
  let offset = 0;
  for (let i = 0; i < float32Array.length; i++, offset += 2) {
    let s = Math.max(-1, Math.min(1, float32Array[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return view;
}
function writeString(view, offset, string) {
  for (let i = 0; i < string.length; i++) view.setUint8(offset + i, string.charCodeAt(i));
}
function encodeWAV(samples, sampleRate) {
  const bytesPerSample = 2;
  const blockAlign = 1 * bytesPerSample;
  const buffer = new ArrayBuffer(44 + samples.length * bytesPerSample);
  const view = new DataView(buffer);
  writeString(view, 0, 'RIFF');
  view.setUint32(4, 36 + samples.length * bytesPerSample, true);
  writeString(view, 8, 'WAVE');
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeString(view, 36, 'data');
  view.setUint32(40, samples.length * bytesPerSample, true);
  const pcm = floatTo16BitPCM(samples);
  let offset = 44;
  for (let i=0; i<pcm.byteLength; i++) view.setUint8(offset+i, pcm.getUint8(i));
  return new Blob([view], {type: 'audio/wav'});
}
function wavFromBuffer() {
  const samples = concatFloat32(audioBuffer);
  if (!samples) return null;
  // require at least ~0.25s of audio to proceed
  if (samples.length < 16000/4) { console.debug('Audio samples too short:', samples.length); return null; }
  return encodeWAV(samples, 16000);
}

// Text analyze
textSendBtn.onclick = async () => {
  const text = textInput.value || '';
  const r = await fetch('/predict/text', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({text}) });
  textOut.textContent = JSON.stringify(await r.json(), null, 2);
};

async function runFusionOnce() {
  const fd = new FormData();
  const text = textInput.value || '';
  if (text) fd.append('text', text);
  const imgBlob = await blobFromFrame();
  if (imgBlob) fd.append('image', imgBlob, 'frame.jpg');
  const wavBlob = wavFromBuffer();
  if (wavBlob) fd.append('audio', wavBlob, 'chunk.wav');
  if (!text && !imgBlob && !wavBlob) { fuseOut.textContent = 'Nothing to send'; return; }
  const r = await fetch('/predict/fuse', { method:'POST', body: fd });
  fuseOut.textContent = JSON.stringify(await r.json(), null, 2);
}
fuseOnceBtn.onclick = runFusionOnce;
setInterval(()=>{ if (autoRun && autoRun.checked) runFusionOnce(); }, 1000);
