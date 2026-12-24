# Naqxikin

**Transcribe tu video o audio y saca sus fotogramas. Gratis y sin subirlo a ningún lado.**

👉 **Úsalo aquí:** https://rod-rod-rod.github.io/naqxikin/

Eliges tu video o audio y Naqxikin te entrega un ZIP con:

- `transcripcion.txt`: todo lo que se dijo, con la hora de cada parte.
- `subtitulos.srt`: la misma transcripción como subtítulos.
- `hojas/`: hojas de 4, 6 o 9 fotogramas, cada uno con su minuto.
- `frames/`: los fotogramas sueltos.
- `LEEME.txt`: el índice de todo.

Todo pasa en tu navegador: el archivo nunca sale de tu computadora. Sin cuenta, sin pagos y sin anuncios.
Idiomas: español, inglés, portugués, francés, italiano, alemán o detección automática.

## Funciona sin internet

La primera vez que entras, Naqxikin se guarda en tu navegador. Después la página abre aunque no tengas conexión.

- **Fotogramas:** funcionan siempre sin internet.
- **Transcripción:** en *Ajustes*, toca **Guardar para usar sin internet** con el motor que quieras. Se descarga una sola vez y queda marcado con **SIN INTERNET ✓**.
- También puedes instalarla como app desde el navegador (icono de instalar en la barra de direcciones).

## El nombre

*Naqxikin* junta dos palabras del poqomchi', idioma maya de Alta y Baja Verapaz:
**naq' wachis** (ojo) y **xikinis** (oído). Mira tu video y escucha lo que dice.

## Cómo está hecho

Una sola página estática, con HTML, CSS y JavaScript por separado:

```
index.html             la página
assets/css/app.css     estilos (look de editor de video)
assets/js/app.js       lógica de fotogramas y transcripción
assets/js/offline.js   modo sin internet y barra de proyecto
sw.js                  service worker: guarda la página y librerías
manifest.webmanifest   para instalarla como app
assets/img/            logo e iconos
```

- Transcripción con Whisper usando [Transformers.js](https://github.com/huggingface/transformers.js).
- ZIP con [JSZip](https://stuk.github.io/jszip/).
- Fotogramas con `<video>` y `<canvas>` del navegador.

## Probarlo en tu compu

```bash
python -m http.server 8080
```

Y abre http://localhost:8080

## Autor

Hecho en Guatemala por **RAYDC Labs**.
