// Naqxikin — modo sin internet, estado de conexión y barra de proyecto
// Usa lo que ya define app.js: $, TF_URL, selectedModel, mb y toast.

(function () {
  'use strict';

  /* ---------- Service worker: guarda la página para abrirla sin internet ---------- */
  const local = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
  if ('serviceWorker' in navigator && (location.protocol === 'https:' || local)) {
    window.addEventListener('load', function () {
      navigator.serviceWorker.register('sw.js').catch(function (e) { console.warn('Sin modo offline:', e); });
    });
  }

  /* ---------- Estado de conexión, como el aviso de "sin conexión" ---------- */
  function pintarConexion() {
    const enLinea = navigator.onLine;
    $('net').classList.toggle('off', !enLinea);
    $('netText').textContent = enLinea ? 'En línea' : 'Sin conexión';
    $('offlineBar').classList.toggle('hidden', enLinea);
    pintarMotor();
  }
  window.addEventListener('online', function () { pintarConexion(); toast('Conexión recuperada'); });
  window.addEventListener('offline', function () { pintarConexion(); toast('Sin conexión: Naqxikin sigue funcionando'); });

  /* ---------- Barra de proyecto: nombre y código de tiempo ---------- */
  const tc = function (s) {
    s = Math.max(0, Math.floor(s || 0));
    const p = function (n) { return String(n).padStart(2, '0'); };
    return p(Math.floor(s / 3600)) + ':' + p(Math.floor(s % 3600 / 60)) + ':' + p(s % 60);
  };
  const nombre = $('fname'), vid = $('vid');
  new MutationObserver(function () {
    $('projName').textContent = nombre.textContent.trim() || 'Sin título';
  }).observe(nombre, { childList: true, characterData: true, subtree: true });
  const pintarTiempo = function () { $('projTc').textContent = tc(vid.currentTime); };
  vid.addEventListener('timeupdate', pintarTiempo);
  vid.addEventListener('loadedmetadata', function () {
    $('projTc').title = 'Duración: ' + tc(vid.duration);
    pintarTiempo();
  });
  vid.addEventListener('emptied', function () { $('projTc').textContent = '00:00:00'; $('projTc').title = ''; });

  /* ---------- Motores de transcripción guardados en el navegador ---------- */
  const MODELOS = ['base', 'small', 'medium'];
  let guardados = {};
  let guardando = false;

  async function revisarGuardados() {
    guardados = {};
    try {
      if (!('caches' in window)) return;
      const cache = await caches.open('transformers-cache');
      const urls = (await cache.keys()).map(function (r) { return r.url; });
      MODELOS.forEach(function (m) {
        const de = urls.filter(function (u) { return u.indexOf('/Xenova/whisper-' + m + '/') !== -1; });
        const hay = function (re) { return de.some(function (u) { return re.test(u); }); };
        guardados[m] = hay(/\/onnx\/encoder_model/) && hay(/\/onnx\/decoder_model/) &&
          hay(/\/config\.json$/) && hay(/\/tokenizer\.json$/) && hay(/\/preprocessor_config\.json$/);
      });
    } catch (e) { /* sin acceso a la caché: se queda vacío */ }
    pintarMotor();
  }

  function pintarMotor() {
    document.querySelectorAll('#quality input[name=model]').forEach(function (inp) {
      const b = inp.parentElement.querySelector('b');
      let tag = b.querySelector('.saved');
      if (guardados[inp.value]) {
        if (!tag) { tag = document.createElement('span'); tag.className = 'saved'; tag.textContent = 'SIN INTERNET ✓'; b.appendChild(tag); }
      } else if (tag) tag.remove();
    });
    if (guardando) return;
    const m = selectedModel(), st = $('saveState'), btn = $('btnSaveModel');
    st.className = 'save-state';
    if (guardados[m]) {
      st.classList.add('ok');
      st.textContent = 'Este motor ya está guardado: funciona sin internet.';
      $('saveLabel').textContent = 'Guardado';
      btn.disabled = true;
    } else if (!navigator.onLine) {
      st.classList.add('warn');
      st.textContent = 'Sin internet y este motor no está guardado. Puedes sacar solo los fotogramas.';
      $('saveLabel').textContent = 'Guardar para usar sin internet';
      btn.disabled = true;
    } else {
      st.textContent = 'Descárgalo una vez y después transcribe aunque no tengas internet.';
      $('saveLabel').textContent = 'Guardar para usar sin internet';
      btn.disabled = false;
    }
  }

  async function guardarMotor() {
    if (guardando) return;
    const model = selectedModel();
    const gpu = $('useGpu').checked && navigator.gpu && model !== 'medium';
    const st = $('saveState'), btn = $('btnSaveModel');
    guardando = true; btn.disabled = true;
    st.className = 'save-state';
    st.textContent = 'Preparando la descarga…';
    $('saveLabel').textContent = 'Guardando…';
    try {
      const tf = await import(TF_URL);
      const archivos = {};
      const progreso = function (p) {
        if (p && p.status === 'progress' && p.total) {
          archivos[p.file] = { l: p.loaded, t: p.total };
          let l = 0, t = 0;
          for (const k in archivos) { l += archivos[k].l; t += archivos[k].t; }
          st.textContent = 'Descargando: ' + mb(l) + ' de ' + mb(t) + ' (' + Math.round(l / t * 100) + '%)';
        }
      };
      const cargar = function (conGpu) {
        const o = { progress_callback: progreso };
        if (conGpu) { o.device = 'webgpu'; o.dtype = 'fp32'; }
        return tf.pipeline('automatic-speech-recognition', 'Xenova/whisper-' + model, o);
      };
      const espera = function (ms) { return new Promise(function (r) { setTimeout(r, ms); }); };
      let usarGpu = gpu;
      // A veces el navegador no termina de guardar algún archivo: se revisa y se completa lo que falte.
      for (let intento = 0; intento < 3; intento++) {
        let asr;
        try { asr = await cargar(usarGpu); }
        catch (e) { if (!usarGpu) throw e; usarGpu = false; asr = await cargar(false); }
        try { if (asr && asr.dispose) await asr.dispose(); } catch (e) {}
        await espera(1500);
        await revisarGuardados();
        if (guardados[model]) break;
        st.textContent = 'Completando archivos que faltan…';
      }
      try { if (navigator.storage && navigator.storage.persist) await navigator.storage.persist(); } catch (e) {}
      guardando = false;
      await revisarGuardados();
      if (!guardados[model]) throw new Error('el navegador no dejó guardar todos los archivos');
      toast('Motor guardado: ya puedes transcribir sin internet');
    } catch (e) {
      guardando = false;
      pintarMotor();
      st.className = 'save-state warn';
      st.textContent = 'No se pudo guardar: ' + ((e && e.message) || e) + '. Revisa tu conexión e intenta otra vez.';
    }
  }

  $('btnSaveModel').addEventListener('click', guardarMotor);
  document.querySelectorAll('#quality input[name=model]').forEach(function (inp) {
    inp.addEventListener('change', pintarMotor);
  });
  $('useGpu').addEventListener('change', pintarMotor);
  // Al terminar una transcripción, el motor queda en caché: volver a revisar.
  new MutationObserver(function () { if (!$('p2').classList.contains('hidden')) revisarGuardados(); })
    .observe($('p2'), { attributes: true, attributeFilter: ['class'] });

  pintarConexion();
  revisarGuardados();
})();
