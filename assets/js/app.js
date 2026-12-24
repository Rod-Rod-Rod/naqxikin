/* ============ HELPERS-START ============ */
const pad = (n, w = 2) => String(n).padStart(w, '0');
const fmt = s => {
  s = Math.max(0, Math.floor(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  return h ? `${h}:${pad(m)}:${pad(x)}` : `${pad(m)}:${pad(x)}`;
};
const tag = s => { s = Math.floor(s); return pad(Math.floor(s / 60), 3) + 'm' + pad(s % 60) + 's'; };
const mb = b => (b / 1048576).toFixed(1) + ' MB';
const srtTime = t => {
  const ms = Math.round(Math.max(0, t) * 1000);
  const h = Math.floor(ms / 3600000), m = Math.floor(ms % 3600000 / 60000), s = Math.floor(ms % 60000 / 1000), r = ms % 1000;
  return `${pad(h)}:${pad(m)}:${pad(s)},${pad(r, 3)}`;
};
const safeName = n => (String(n).replace(/\.[^.]+$/, '').replace(/[\\/:*?"<>|\u0000-\u001f]+/g, '_').replace(/\s+/g, ' ').trim().slice(0, 80)) || 'video';
const normText = t => t.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
/* ============ HELPERS-END ============ */

/* ============ ENGINE-START ============ */
// Estas dos funciones corren igual en un Worker (segundo plano) o en la página.
function planSegments(audio) {
  // Tramos de ~24 s (<30 s, la ventana nativa de Whisper), cortados en el punto
  // más silencioso para no partir palabras.
  const SR = 16000, target = 24;
  const bounds = [0];
  const n = audio.length;
  const win = Math.floor(0.1 * SR);
  let pos = 0;
  while (n - pos > target * SR * 1.25) {
    const ideal = pos + target * SR;
    let best = ideal, bestE = Infinity;
    for (let i = ideal - 4 * SR; i < ideal + 4 * SR; i += win) {
      let e = 0;
      for (let j = i; j < i + win; j++) e += audio[j] * audio[j];
      if (e < bestE) { bestE = e; best = i + Math.floor(win / 2); }
    }
    bounds.push(best);
    pos = best;
  }
  bounds.push(n);
  return bounds;
}

async function runEngine(o, post) {
  const SR = 16000;
  const files = {};
  // Solo cuentan los archivos pesados del modelo (.onnx). Los de configuración pesan casi nada
  // y, si se cuentan, la barra llega al 98% antes de que empiece la descarga grande.
  const cb = p => {
    if (!p || !p.file || !/\.onnx/.test(p.file)) return;
    if (p.status === 'initiate' && !files[p.file]) files[p.file] = { loaded: 0, total: 0 };
    else if (p.status === 'progress' && p.total) files[p.file] = { loaded: p.loaded, total: p.total };
    else if (p.status === 'done' && files[p.file] && files[p.file].total) files[p.file].loaded = files[p.file].total;
    else return;
    let l = 0, t = 0, known = true;
    for (const k in files) { if (!files[k].total) known = false; l += files[k].loaded; t += files[k].total; }
    if (known && t) post({ type: 'download', loaded: l, total: t });
  };
  try { if (o.tf.env) o.tf.env.allowLocalModels = false; } catch (e) {}
  const pipeOpts = { progress_callback: cb };
  if (o.device === 'webgpu') { pipeOpts.device = 'webgpu'; pipeOpts.dtype = 'fp32'; }
  const asr = await o.tf.pipeline('automatic-speech-recognition', 'Xenova/whisper-' + o.model, pipeOpts);
  post({ type: 'ready' });

  const audio = o.audio;
  const b = planSegments(audio);
  const total = b.length - 1;
  for (let i = o.startIndex || 0; i < total; i++) {
    const seg = audio.subarray(b[i], b[i + 1]);
    const offset = b[i] / SR;
    let chunks = [];
    let en = 0, cnt = 0;
    for (let j = 0; j < seg.length; j += 16) { en += seg[j] * seg[j]; cnt++; }
    const rms = Math.sqrt(en / Math.max(1, cnt));
    if (seg.length >= SR * 0.5 && rms > 0.004) {
      const opts = { task: 'transcribe', return_timestamps: true, chunk_length_s: 30, stride_length_s: 5 };
      if (o.language) opts.language = o.language;
      let lastErr = null, ok = false;
      for (let t = 0; t < 2 && !ok; t++) {
        try {
          const out = await asr(seg, opts);
          chunks = (out.chunks || []).map(c => {
            const s0 = (c.timestamp && c.timestamp[0] != null ? c.timestamp[0] : 0) + offset;
            const e0 = (c.timestamp && c.timestamp[1] != null ? c.timestamp[1] : null);
            return { s: s0, e: e0 != null ? e0 + offset : s0, text: (c.text || '').trim() };
          }).filter(c => c.text);
          if (!chunks.length && out.text && out.text.trim()) chunks = [{ s: offset, e: offset + seg.length / SR, text: out.text.trim() }];
          ok = true;
        } catch (err) { lastErr = err; }
      }
      if (!ok) {
        if (o.tolerant) chunks = [{ s: offset, e: offset, text: '[tramo sin transcribir]' }];
        else throw lastErr;
      }
    }
    post({ type: 'segment', index: i, total, chunks });
  }
}
/* ============ ENGINE-END ============ */

const $ = id => document.getElementById(id);
const BASE_TITLE = 'Naqxikin · Transcripción y fotogramas de tu video';
const TF_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';

class CancelError extends Error {}
class SpawnError extends Error {}

/* ---------- Estado ---------- */
let file = null, mediaDuration = 0;
let frames = [], sheets = [], segs = [], vw = 0, vh = 0;
let zipBlob = null, zipName = '', objUrls = [];
let job = null, wakeLock = null;

const STAGES = {
  frames:     { label: 'Extracción de fotogramas', w: 3 },
  sheets:     { label: 'Hojas de fotogramas',      w: 1 },
  audio:      { label: 'Preparación del audio',    w: 1 },
  model:      { label: 'Motor de transcripción',   w: 2 },
  transcribe: { label: 'Transcripción',            w: 7 },
  pack:       { label: 'Empaquetado del archivo',  w: 1 },
};

/* ---------- Interfaz ---------- */
function goStep(n) {
  for (let i = 1; i <= 4; i++) $('p' + i).classList.toggle('hidden', i !== n);
  document.querySelectorAll('#stepper li').forEach((li, i) => {
    li.classList.toggle('active', i + 1 === n);
    li.classList.toggle('done', i + 1 < n);
  });
  window.scrollTo({ top: 0, behavior: 'smooth' });
}
let toastTimer;
function toast(msg) {
  const t = $('toast'); t.textContent = msg; t.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('show'), 2300);
}
function showNote(kind, text, partial) {
  $('note').className = 'note ' + kind;
  $('noteText').textContent = text;
  $('btnPartial').classList.toggle('hidden', !partial);
}
function hideNote() { $('note').classList.add('hidden'); }
const hasPartial = () => frames.length > 0 || segs.length > 0;
const selectedModel = () => document.querySelector('input[name=model]:checked').value;
const linesText = () => segs.map(c => `[${fmt(c.s)} - ${fmt(Math.max(c.e, c.s))}] ${c.text}`).join('\n');
function srtText() {
  return segs.map((c, i) => {
    const end = c.e > c.s ? c.e : c.s + 2;
    return `${i + 1}\n${srtTime(c.s)} --> ${srtTime(end)}\n${c.text}\n`;
  }).join('\n');
}

if (window.self !== window.top) $('frameWarn').classList.remove('hidden');

/* ---------- Paso 1 ---------- */
const drop = $('drop');
drop.addEventListener('click', () => $('file').click());
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => {
  e.preventDefault(); drop.classList.remove('over');
  if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
});
$('file').addEventListener('change', e => { if (e.target.files[0]) setFile(e.target.files[0]); });
$('btnChange').onclick = () => $('file').click();

function setFile(f) {
  const err = $('fileErr');
  if (f.type && !/^(video|audio)\//.test(f.type)) {
    err.classList.remove('hidden');
    err.querySelector('span').textContent = 'Ese archivo no parece un video ni un audio. Elige otro.';
    return;
  }
  err.classList.add('hidden');
  resetResults();
  file = f; mediaDuration = 0;
  const v = $('vid');
  v.src = URL.createObjectURL(f);
  v.style.display = 'block';
  v.onloadedmetadata = () => { mediaDuration = v.duration; $('fmeta').textContent = `${mb(f.size)} · ${fmt(mediaDuration)}`; updateEstimate(); };
  $('fname').textContent = f.name;
  $('fmeta').textContent = mb(f.size);
  $('filechip').classList.remove('hidden');
  drop.classList.add('hidden');
  $('bigWarn').classList.toggle('hidden', f.size < 1.5 * 1024 ** 3);
  $('btnNext1').disabled = false;
  $('hint1').textContent = 'Archivo listo. Pulsa Continuar.';
  hideNote();
}
$('btnNext1').onclick = () => { if (file) { updateEstimate(); goStep(2); } };
$('btnBack2').onclick = () => goStep(1);

/* ---------- Paso 2 ---------- */
function updateEstimate() {
  const doF = $('doFrames').checked, doA = $('doAudio').checked;
  const bits = [];
  if (mediaDuration) bits.push(`Duración: <b>${fmt(mediaDuration)}</b>`);
  if (mediaDuration && doF) {
    const every = Math.max(0.5, +$('every').value || 2);
    const n = Math.floor(mediaDuration / every) + 1;
    const per = +$('perSheet').value;
    bits.push(`≈ <b>${n}</b> fotogramas en ≈ <b>${Math.ceil(n / per)}</b> hojas`);
    if (n > 600) bits.push('son muchos: considera subir el intervalo');
  }
  if (doA) bits.push(selectedModel() === 'medium' ? 'transcripción de máxima calidad (lenta)' : 'transcripción activada');
  $('estimate').innerHTML = bits.join(' · ') || 'Activa al menos una opción.';
}
function syncSettings() {
  const doF = $('doFrames').checked, doA = $('doAudio').checked;
  ['every', 'width', 'perSheet'].forEach(id => $(id).disabled = !doF);
  ['lang', 'useGpu'].forEach(id => $(id).disabled = !doA);
  document.querySelectorAll('input[name=model]').forEach(r => r.disabled = !doA);
  $('panelFrames').classList.toggle('off', !doF);
  $('panelAudio').classList.toggle('off', !doA);
  $('btnStart').disabled = !(doF || doA);
  updateEstimate();
}
['doFrames', 'doAudio', 'every', 'perSheet'].forEach(id => $(id).addEventListener('input', syncSettings));
document.querySelectorAll('input[name=model]').forEach(r => r.addEventListener('change', syncSettings));
syncSettings();

/* ---------- Trabajos: progreso, registro, cancelación ---------- */
function newJob(plan) {
  job = { plan, p: {}, msg: {}, current: null, cancelled: false, onCancel: null, start: Date.now(),
          maxPct: 0, running: false, timer: null, every: 2, per: 6, segDone: 0, lastNorm: '', repeat: 0, log: [] };
}
function logLine(msg) {
  if (!job) return;
  const t = fmt((Date.now() - job.start) / 1000);
  job.log.push(`[${t}] ${msg}`);
  $('logBox').textContent = job.log.join('\n');
  $('logBox').scrollTop = 1e9;
}
function checkCancel() { if (job && job.cancelled) throw new CancelError('cancelado'); }

function buildTimeline() {
  const ul = $('tl'); ul.innerHTML = '';
  job.plan.forEach(k => {
    const li = document.createElement('li'); li.dataset.k = k; li.className = 'pending';
    li.innerHTML = '<span class="ico"></span><div class="body"><div class="t"></div><div class="s"></div></div><span class="pp"></span>';
    li.querySelector('.t').textContent = STAGES[k].label;
    ul.appendChild(li);
  });
  $('live').classList.add('hidden'); $('live').textContent = '';
  $('logBox').textContent = '';
  $('btnCancel').disabled = false;
  $('btnCancel').lastChild.textContent = 'Cancelar';
  renderProgress();
}

function setStage(key, frac = 0, msg, exact = false) {
  const idx = job.plan.indexOf(key);
  if (idx < 0) return;
  job.plan.forEach((k, i) => { if (i < idx) job.p[k] = 1; });
  const f = Math.max(0, Math.min(1, frac));
  job.p[key] = exact ? f : Math.max(job.p[key] || 0, f);
  job.current = key;
  if (msg) job.msg[key] = msg;
  renderProgress();
}

function renderProgress() {
  if (!job) return;
  const totalW = job.plan.reduce((s, k) => s + STAGES[k].w, 0);
  const done = job.plan.reduce((s, k) => s + STAGES[k].w * (job.p[k] || 0), 0);
  let pct = Math.min(100, done / totalW * 100);
  pct = Math.max(job.maxPct, pct); job.maxPct = pct;
  const r = Math.round(pct);
  $('pct').textContent = r + '%';
  $('barfill').style.width = pct + '%';
  $('bar').setAttribute('aria-valuenow', r);
  document.querySelectorAll('#tl li').forEach(li => {
    const k = li.dataset.k, p = job.p[k] || 0;
    const st = p >= 1 ? 'done' : (job.current === k ? 'active' : 'pending');
    li.className = st;
    li.querySelector('.s').textContent = st === 'pending' ? 'En espera' : (st === 'done' ? (job.msg[k] || 'Listo') : (job.msg[k] || 'Trabajando…'));
    li.querySelector('.pp').textContent = st === 'active' ? Math.round(p * 100) + '%' : '';
  });
  const elapsed = (Date.now() - job.start) / 1000;
  let t = `Transcurrido ${fmt(elapsed)}`;
  if (pct >= 3 && elapsed > 8 && pct < 100) t += `<br>Faltan ≈ ${fmt(elapsed * (100 - pct) / pct)}`;
  $('times').innerHTML = t;
  if (job.running) document.title = `${r}% · Procesando · RAYDC`;
}

$('btnCancel').onclick = () => {
  if (!job || !job.running || job.cancelled) return;
  job.cancelled = true;
  $('btnCancel').disabled = true;
  $('btnCancel').lastChild.textContent = 'Cancelando…';
  logLine('Cancelado por el usuario.');
  if (job.onCancel) job.onCancel();
};

window.addEventListener('beforeunload', e => {
  if (job && job.running) { e.preventDefault(); e.returnValue = ''; }
});

async function keepAwake(on) {
  try {
    if (on && navigator.wakeLock) wakeLock = await navigator.wakeLock.request('screen');
    else if (!on && wakeLock) { await wakeLock.release(); wakeLock = null; }
  } catch (e) { /* opcional */ }
}

async function runJob(plan, body, partial = false) {
  newJob(plan);
  job.every = Math.max(0.5, +$('every').value || 2);
  job.per = +$('perSheet').value || 6;
  hideNote(); goStep(3);
  $('procView').classList.remove('hidden'); $('errView').classList.add('hidden');
  $('procName').textContent = file ? file.name : '';
  buildTimeline();
  job.running = true;
  job.timer = setInterval(renderProgress, 500);
  keepAwake(true);
  logLine('Inicio del proceso.');
  try {
    await body();
    await pack();
    checkCancel();
    renderDone(partial);
  } catch (e) {
    if (e instanceof CancelError) onCancelled(); else onError(e);
  } finally {
    clearInterval(job.timer); job.running = false; job.onCancel = null;
    keepAwake(false);
    document.title = BASE_TITLE;
  }
}

function onCancelled() {
  const p = hasPartial();
  showNote('warn', p
    ? `Proceso cancelado. Se conservó lo ya procesado: ${frames.length} fotogramas y ${segs.length} líneas de transcripción.`
    : 'Proceso cancelado.', p);
  goStep(2);
}
function onError(e) {
  console.error(e);
  logLine('ERROR FINAL: ' + (e && e.message ? e.message : e));
  $('errMsg').textContent = e && e.message ? e.message : String(e);
  $('errLog').textContent = job.log.join('\n');
  $('btnErrPartial').classList.toggle('hidden', !hasPartial());
  $('procView').classList.add('hidden'); $('errView').classList.remove('hidden');
}

/* ---------- Fotogramas ---------- */
function seek(v, t) {
  return new Promise((res, rej) => {
    if (Math.abs(v.currentTime - t) < 0.01) return res();
    const cleanup = () => { clearTimeout(to); v.removeEventListener('seeked', ok); v.removeEventListener('error', bad); };
    const ok = () => { cleanup(); res(); };
    const bad = () => { cleanup(); rej(new Error('Error al leer el video.')); };
    const to = setTimeout(() => { cleanup(); rej(new Error('El video no responde al buscar ' + fmt(t) + '.')); }, 20000);
    v.addEventListener('seeked', ok); v.addEventListener('error', bad);
    v.currentTime = t;
  });
}
async function openVideo() {
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.preload = 'auto';
  const url = URL.createObjectURL(file);
  v.src = url;
  await new Promise((res, rej) => {
    v.onloadeddata = res;
    v.onerror = () => rej(new Error('No pude leer el video en el navegador. Prueba con un MP4 (H.264).'));
  });
  return { v, url };
}
function closeVideo(h) { try { h.v.removeAttribute('src'); h.v.load(); URL.revokeObjectURL(h.url); } catch (e) {} }

async function extractFrames() {
  const every = job.every;
  const maxW = +$('width').value || 1568;
  setStage('frames', 0, 'Abriendo el video…');
  let h = await openVideo();
  try {
    checkCancel();
    if (!h.v.videoWidth) {
      logLine('El archivo no tiene imagen: se omiten los fotogramas.');
      setStage('sheets', 1, 'Sin imagen (solo audio)');
      return;
    }
    const dur = h.v.duration;
    const sc = Math.min(1, maxW / h.v.videoWidth);
    const w = Math.round(h.v.videoWidth * sc), ht = Math.round(h.v.videoHeight * sc);
    vw = w; vh = ht;
    const c = document.createElement('canvas'); c.width = w; c.height = ht;
    const x = c.getContext('2d');
    const total = Math.floor(dur / every) + 1;
    let fails = 0, skipped = 0;

    for (let i = 0; i < total;) {
      checkCancel();
      const t = Math.min(i * every, Math.max(0, dur - 0.05));
      try {
        await seek(h.v, t);
        x.drawImage(h.v, 0, 0, w, ht);
        const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.92));
        if (!blob) throw new Error('No se pudo generar la imagen.');
        frames.push({ t, blob, name: `f_${tag(t)}.jpg` });
        setStage('frames', (i + 1) / total, `Fotograma ${i + 1} de ${total} · ${fmt(t)}`);
        i++; fails = 0;
      } catch (e) {
        if (e instanceof CancelError) throw e;
        fails++;
        logLine(`Fotograma ${i + 1}: ${e.message} (intento ${fails}/3)`);
        closeVideo(h);
        if (fails >= 3) {
          skipped++; i++; fails = 0;
          logLine(`Se omitió el fotograma en ${fmt(t)}.`);
          if (skipped > 5) throw new Error('Demasiados fotogramas fallaron. El formato del video puede no ser compatible; prueba con un MP4 (H.264).');
        }
        h = await openVideo();
      }
    }
  } finally { closeVideo(h); }
  await buildSheets();
}

async function buildSheets() {
  if (!frames.length) return;
  const per = job.per;
  const cols = per === 4 ? 2 : 3;
  const cw = Math.floor(1568 / cols);
  const ch = Math.round(cw * vh / vw);
  const fontPx = Math.max(18, Math.round(cw * 0.05));
  const groups = Math.ceil(frames.length / per);
  sheets = [];
  setStage('sheets', 0, 'Armando hojas…');
  for (let k = 0; k < groups; k++) {
    checkCancel();
    const group = frames.slice(k * per, (k + 1) * per);
    const rows = Math.ceil(group.length / cols);
    const c = document.createElement('canvas');
    c.width = cw * cols; c.height = ch * rows;
    const x = c.getContext('2d');
    x.fillStyle = '#000'; x.fillRect(0, 0, c.width, c.height);
    for (let i = 0; i < group.length; i++) {
      const bmp = await createImageBitmap(group[i].blob);
      const cx = (i % cols) * cw, cy = Math.floor(i / cols) * ch;
      x.drawImage(bmp, cx, cy, cw, ch);
      if (bmp.close) bmp.close();
      const label = fmt(group[i].t);
      x.font = `bold ${fontPx}px system-ui,sans-serif`;
      const tw = x.measureText(label).width, bh = fontPx + 14;
      x.fillStyle = 'rgba(0,0,0,.68)'; x.fillRect(cx + 8, cy + ch - bh - 8, tw + 22, bh);
      x.fillStyle = '#fff'; x.fillText(label, cx + 19, cy + ch - 8 - 8 - Math.round(fontPx * 0.12));
    }
    const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.9));
    const first = group[0].t, last = group[group.length - 1].t;
    sheets.push({ blob, name: `hoja_${pad(k + 1)}_${tag(first)}-${tag(last)}.jpg`, from: first, to: last });
    setStage('sheets', (k + 1) / groups, `Hoja ${k + 1} de ${groups}`);
  }
}

/* ---------- Audio ---------- */
async function getAudio16k() {
  setStage('audio', 0, 'Leyendo el audio del archivo…');
  const buf = await file.arrayBuffer();
  checkCancel();
  const AC = window.AudioContext || window.webkitAudioContext;
  const ac = new AC();
  let decoded;
  try { decoded = await ac.decodeAudioData(buf); }
  catch (e) { throw new Error('No pude leer el audio. Puede que el video no tenga audio o que el formato no sea compatible (prueba con MP4/MP3/WAV).'); }
  finally { if (ac.close) ac.close(); }
  checkCancel();
  setStage('audio', 0.5, 'Convirtiendo a 16 kHz mono…');
  const off = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
  const src = off.createBufferSource();
  src.buffer = decoded; src.connect(off.destination); src.start();
  const rendered = await off.startRendering();
  checkCancel();
  const data = rendered.getChannelData(0).slice();
  // Normalización de volumen (ganancia limitada) para que Whisper oiga mejor las voces bajas
  let peak = 0;
  for (let i = 0; i < data.length; i += 7) { const a = Math.abs(data[i]); if (a > peak) peak = a; }
  if (peak > 0.0005 && peak < 0.85) {
    const g = Math.min(10, 0.9 / peak);
    for (let i = 0; i < data.length; i++) data[i] *= g;
    logLine(`Volumen normalizado (x${g.toFixed(1)}).`);
  }
  setStage('audio', 1, `Audio listo · ${fmt(decoded.duration)}`);
  return data;
}

/* ---------- Transcripción con reintentos y motores de respaldo ---------- */
function workerSource() {
  return [
    planSegments.toString(),
    runEngine.toString(),
    'const TF_URL=' + JSON.stringify(TF_URL) + ';',
    "self.onmessage=async(e)=>{const d=e.data;try{postMessage({type:'loading'});let tf;try{tf=await import(TF_URL);}catch(err){throw new Error('No pude cargar la librería de transcripción desde internet.');}await runEngine(Object.assign({tf:tf},d),function(m){postMessage(m);});postMessage({type:'done'});}catch(err){postMessage({type:'error',message:String((err&&err.message)||err)});}};",
    "postMessage({type:'hello'});"
  ].join('\n');
}

function spawnWorker(type) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(new Blob([workerSource()], { type: 'text/javascript' }));
    let w;
    try { w = new Worker(url, { type }); }
    catch (e) { URL.revokeObjectURL(url); return reject(new SpawnError('El navegador no permitió crear el proceso en segundo plano (' + type + '): ' + (e.message || e))); }
    const timer = setTimeout(() => { w.terminate(); URL.revokeObjectURL(url); reject(new SpawnError('El proceso en segundo plano (' + type + ') no respondió.')); }, 10000);
    w.onmessage = ev => { if (ev.data && ev.data.type === 'hello') { clearTimeout(timer); w.onmessage = null; w.onerror = null; resolve({ w, url }); } };
    w.onerror = ev => { clearTimeout(timer); w.terminate(); URL.revokeObjectURL(url); reject(new SpawnError('No se pudo iniciar el proceso en segundo plano (' + type + ')' + (ev.message ? ': ' + ev.message : '.'))); };
  });
}

function addSegs(chunks) {
  for (const c of chunks) {
    const n = normText(c.text);
    if (!n) continue;
    if (n === job.lastNorm) { job.repeat++; if (job.repeat >= 2) continue; }
    else { job.lastNorm = n; job.repeat = 0; }
    segs.push(c);
  }
}

function onEngineMsg(m) {
  if (m.type === 'loading') {
    setStage('model', 0, 'Cargando el motor de transcripción…');
  } else if (m.type === 'download') {
    setStage('model', m.total ? (m.loaded / m.total) * 0.98 : 0, `Descargando modelo: ${mb(m.loaded)} de ${mb(m.total)}`, true);
  } else if (m.type === 'ready') {
    setStage('model', 1, 'Motor listo');
    setStage('transcribe', job.segDone / Math.max(1, job.segTotal || 1), job.segDone ? 'Reanudando…' : 'Empezando a transcribir…');
    logLine('Motor listo.');
  } else if (m.type === 'segment') {
    job.segDone = m.index + 1; job.segTotal = m.total;
    addSegs(m.chunks);
    setStage('transcribe', job.segDone / m.total, `Tramo ${job.segDone} de ${m.total}`);
    if (segs.length) { const l = $('live'); l.classList.remove('hidden'); l.innerHTML = '<b>Última línea:</b> '; l.appendChild(document.createTextNode(segs[segs.length - 1].text)); }
  }
}

async function runOnWorker(a, audio, model, language, tolerant) {
  const { w, url } = await spawnWorker(a.type);
  logLine(`Proceso en segundo plano (${a.type}) iniciado.`);
  return new Promise((resolve, reject) => {
    const finish = (fn, arg) => { w.terminate(); URL.revokeObjectURL(url); job.onCancel = null; fn(arg); };
    job.onCancel = () => finish(reject, new CancelError('cancelado'));
    w.onmessage = ev => {
      const m = ev.data;
      if (m.type === 'done') finish(resolve);
      else if (m.type === 'error') finish(reject, new Error(m.message));
      else onEngineMsg(m);
    };
    w.onerror = ev => finish(reject, new Error('Falló el proceso de transcripción' + (ev.message ? ': ' + ev.message : '.')));
    w.postMessage({ audio, model, language, device: a.device, startIndex: job.segDone, tolerant });
  });
}

async function runOnMain(a, audio, model, language, tolerant) {
  let tf;
  try { tf = await import(TF_URL); }
  catch (e) { throw new Error('No pude cargar la librería de transcripción desde internet.'); }
  try { tf.env.backends.onnx.wasm.proxy = !!a.proxy; } catch (e) {}
  await runEngine({ tf, audio, model, language, device: 'wasm', startIndex: job.segDone, tolerant }, m => {
    onEngineMsg(m);
    if (job.cancelled) throw new CancelError('cancelado');
  });
}

function buildAttempts(model) {
  const A = [];
  if ($('useGpu').checked && navigator.gpu && model !== 'medium') A.push({ where: 'worker', type: 'module', device: 'webgpu', label: 'GPU en segundo plano' });
  A.push({ where: 'worker', type: 'module', device: 'wasm', label: 'CPU en segundo plano' });
  A.push({ where: 'worker', type: 'classic', device: 'wasm', label: 'CPU en segundo plano (modo compatible)' });
  A.push({ where: 'main', proxy: true, device: 'wasm', label: 'CPU en la página (modo seguro)' });
  A.push({ where: 'main', proxy: false, device: 'wasm', label: 'CPU en la página (modo básico)' });
  return A;
}
const isNetErr = msg => /fetch|network|internet|failed to load|load failed|ERR_|timeout/i.test(msg || '');
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function transcribe() {
  const audio = await getAudio16k();
  checkCancel();
  const model = selectedModel(), language = $('lang').value;
  const attempts = buildAttempts(model);
  const broken = {};
  let lastErr = null;
  logLine(`Modelo: whisper-${model} · idioma: ${language || 'auto'}`);

  for (let ai = 0; ai < attempts.length; ai++) {
    const a = attempts[ai];
    if (a.where === 'worker' && broken[a.type]) continue;
    const isLast = attempts.slice(ai + 1).every(b => b.where === 'worker' && broken[b.type]);
    for (let tries = 0; tries < 3; tries++) {
      checkCancel();
      logLine(`Método ${ai + 1}/${attempts.length}: ${a.label}${tries ? ' (reintento ' + tries + ')' : ''}${job.segDone ? ' · reanudando en el tramo ' + (job.segDone + 1) : ''}`);
      try {
        if (a.where === 'worker') await runOnWorker(a, audio, model, language, isLast);
        else await runOnMain(a, audio, model, language, isLast);
        logLine('Transcripción terminada.');
        return;
      } catch (e) {
        if (e instanceof CancelError) throw e;
        lastErr = e;
        logLine(`Falló: ${e.message}`);
        if (e instanceof SpawnError) { broken[a.type] = true; break; }
        if (isNetErr(e.message) && tries < 2) {
          job.msg.transcribe = 'Sin conexión estable; reintentando en unos segundos…';
          renderProgress();
          await sleep(3000);
          continue;
        }
        break;
      }
    }
    const next = attempts.slice(ai + 1).find(b => !(b.where === 'worker' && broken[b.type]));
    if (next) {
      job.msg.transcribe = 'Reintentando automáticamente con otro método…';
      renderProgress();
    }
  }
  throw new Error((lastErr && lastErr.message) ? lastErr.message : 'No fue posible transcribir el audio.');
}

/* ---------- Empaquetado ---------- */
function readmeText() {
  const L = [];
  L.push('Naqxikin · Transcripción + Fotogramas · by RAYDC');
  L.push('='.repeat(46));
  L.push('Video: ' + (file ? file.name : ''));
  if (mediaDuration) L.push('Duración: ' + fmt(mediaDuration));
  if (frames.length) L.push(`Fotogramas: uno cada ${job ? job.every : 2} s (${frames.length} en total)`);
  L.push('');
  L.push('Contenido:');
  L.push('  transcripcion.txt  audio transcrito con tiempos [mm:ss - mm:ss]');
  L.push('  subtitulos.srt     la misma transcripción como subtítulos');
  L.push('  hojas/             imágenes con varios fotogramas (izq→der, arriba→abajo) y el mm:ss escrito en cada uno');
  L.push('  frames/            fotogramas sueltos; el nombre indica minuto y segundo');
  if (sheets.length) { L.push(''); L.push('Índice de hojas:'); sheets.forEach(s => L.push(`  ${s.name}: ${fmt(s.from)} → ${fmt(s.to)}`)); }
  return L.join('\n');
}

async function pack() {
  if (typeof JSZip === 'undefined') throw new Error('No pude cargar la librería para armar el .zip. ¿Tienes internet?');
  setStage('pack', 0, 'Armando el archivo final…');
  const z = new JSZip();
  frames.forEach(f => z.file('frames/' + f.name, f.blob));
  sheets.forEach(s => z.file('hojas/' + s.name, s.blob));
  if (segs.length) { z.file('transcripcion.txt', linesText()); z.file('subtitulos.srt', srtText()); }
  z.file('LEEME.txt', readmeText());
  zipBlob = await z.generateAsync({ type: 'blob', compression: 'STORE' }, m => setStage('pack', m.percent / 100));
  zipName = `${safeName(file ? file.name : 'video')} - by RAYDC.zip`;
  setStage('pack', 1, 'Archivo listo');
  logLine('Archivo final: ' + zipName + ' (' + mb(zipBlob.size) + ')');
}

/* ---------- Paso 4 ---------- */
function renderDone(partial) {
  $('doneTitle').textContent = partial ? 'Resultado parcial' : 'Archivo completado';
  $('doneSub').textContent = partial ? 'Es lo que alcanzó a procesarse antes de detener el proceso.' : 'Tu archivo está listo para descargar.';
  $('zipName').textContent = zipName;
  $('zipMeta').textContent = `ZIP · ${mb(zipBlob.size)}`;
  const elapsed = (Date.now() - job.start) / 1000;
  const stats = [[mb(zipBlob.size), 'Tamaño'], [fmt(elapsed), 'Tiempo total']];
  if (frames.length) stats.push([frames.length, 'Fotogramas'], [sheets.length, 'Hojas']);
  if (segs.length) stats.push([segs.length, 'Líneas de texto']);
  $('stats').innerHTML = stats.map(s => `<div class="stat"><b>${s[0]}</b><span>${s[1]}</span></div>`).join('');

  $('dlTxt').disabled = !segs.length; $('dlSrt').disabled = !segs.length; $('copyTxt').disabled = !segs.length;
  $('dlSheets').disabled = !sheets.length;
  $('txt').value = linesText();
  $('txtBox').classList.toggle('hidden', !segs.length);

  const sh = $('sheets'), th = $('frames');
  sh.innerHTML = ''; th.innerHTML = '';
  sheets.forEach(s => {
    const u = URL.createObjectURL(s.blob); objUrls.push(u);
    const f = document.createElement('figure');
    f.innerHTML = '<img alt=""><figcaption></figcaption>';
    f.querySelector('img').src = u; f.querySelector('figcaption').textContent = `${fmt(s.from)} → ${fmt(s.to)}`;
    sh.appendChild(f);
  });
  frames.forEach(fr => {
    const u = URL.createObjectURL(fr.blob); objUrls.push(u);
    const f = document.createElement('figure');
    f.innerHTML = '<img loading="lazy" alt=""><figcaption></figcaption>';
    f.querySelector('img').src = u; f.querySelector('figcaption').textContent = fmt(fr.t);
    th.appendChild(f);
  });
  $('sheetBox').classList.toggle('hidden', !sheets.length);
  document.title = '✓ Listo · ' + BASE_TITLE;
  goStep(4);
}

/* ---------- Descargas ---------- */
function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
$('dlZip').onclick = () => { if (zipBlob) { download(zipBlob, zipName); toast('Descargando…'); } };
$('dlTxt').onclick = () => download(new Blob([linesText()], { type: 'text/plain;charset=utf-8' }), 'transcripcion.txt');
$('dlSrt').onclick = () => download(new Blob([srtText()], { type: 'text/plain;charset=utf-8' }), 'subtitulos.srt');
$('copyTxt').onclick = async () => {
  try { await navigator.clipboard.writeText(linesText()); }
  catch (e) { $('txt').select(); document.execCommand('copy'); }
  toast('Transcripción copiada');
};
$('dlSheets').onclick = async () => {
  const z = new JSZip();
  sheets.forEach(s => z.file(s.name, s.blob));
  download(await z.generateAsync({ type: 'blob', compression: 'STORE' }), `${safeName(file.name)} - hojas - by RAYDC.zip`);
};

/* ---------- Arranque y reinicio ---------- */
function resetResults() {
  frames = []; sheets = []; segs = []; zipBlob = null; zipName = '';
  objUrls.forEach(u => URL.revokeObjectURL(u)); objUrls = [];
}

function startProcessing() {
  if (!file || (job && job.running)) return;
  const doF = $('doFrames').checked, doA = $('doAudio').checked;
  if (!doF && !doA) return;
  resetResults();
  const plan = [...(doF ? ['frames', 'sheets'] : []), ...(doA ? ['audio', 'model', 'transcribe'] : []), 'pack'];
  runJob(plan, async () => {
    if (doF) await extractFrames();
    checkCancel();
    if (doA) await transcribe();
  });
}
function showPartial() {
  if (job && job.running) return;
  const needSheets = frames.length > 0 && sheets.length === 0;
  runJob(needSheets ? ['sheets', 'pack'] : ['pack'], async () => { if (needSheets) await buildSheets(); }, true);
}

$('btnStart').onclick = startProcessing;
$('btnRetry').onclick = startProcessing;
$('btnPartial').onclick = showPartial;
$('btnErrPartial').onclick = showPartial;
$('btnErrBack').onclick = () => goStep(2);
$('btnCopyLog').onclick = async () => {
  try { await navigator.clipboard.writeText(job ? job.log.join('\n') : ''); toast('Detalles copiados'); } catch (e) { toast('No se pudo copiar'); }
};
$('btnAgain').onclick = () => { hideNote(); document.title = BASE_TITLE; goStep(2); };
$('btnNew').onclick = () => {
  resetResults(); file = null; mediaDuration = 0;
  const v = $('vid'); v.removeAttribute('src'); v.load(); v.style.display = 'none';
  $('file').value = ''; $('filechip').classList.add('hidden'); drop.classList.remove('hidden');
  $('btnNext1').disabled = true; $('hint1').textContent = 'Elige un archivo para poder continuar.';
  $('bigWarn').classList.add('hidden'); hideNote();
  document.title = BASE_TITLE;
  goStep(1);
};
