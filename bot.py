import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
import cv2
import numpy as np

DEVICE = "192.168.0.111:5555"
INTERVALO_BASE_SEG = 5.0
INTERVALO_MAX_SEG = 18.0
UMBRAL_CAMBIO_BAJO = 0.08
UMBRAL_CAMBIO_ALTO = 0.45
UMBRAL_CAMBIO_INSTANTE = 0.88
CAMBIO_PIXEL_MIN = 32
MARGEN_PX = 2
ESPERA_POST_INICIAR0_SEG = 1.2  # Pausa tras pulsar iniciar0 antes de buscar iniciar1
MODO_DEBUG = True
GUARDAR_DEBUG_IMG = True
ARCHIVO_LOG = None
PAUSA_INACTIVIDAD_SEG = 10.0
VENTANA_IGNORAR_BOT_SEG = 1.5
INTERVALO_NORMAL_AVISO_SEG = 5.0
INTERVALO_RAPIDO_AVISO_SEG = 0.75
VENTANA_RAPIDA_AVISO_SEG = 14.0
UMBRAL_AVISO_HUEVOS = 0.78
TIEMPO_REARME_AVISO_SEG = 3.0
ARCHIVO_SONIDO_ALERTA = "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"
DURACION_ALERTA_SEG = 2.5
ANCHO_CAPTURA_REFERENCIA = 2460
ALTO_CAPTURA_REFERENCIA = 1080

_lock_actividad = threading.Lock()
_ultima_actividad_externa = 0.0
_ultimo_tap_bot = 0.0
_contactos_activos = set()
_estado_boton_touch = {}
_tracking_por_dispositivo = {}
_proceso_getevent = None
_ultima_pantalla_reducida = None
_racha_sin_cambios = 0

UMBRALES = {
    "correr": 0.55,
    "iniciar0": 0.55,
    "iniciar1": 0.40,
}

# Permite detectar plantillas capturadas a una escala distinta de la pantalla actual.
ESCALAS_POR_OBJETIVO = {
    "correr": (1.0,),
    "iniciar0": (0.75, 0.85, 0.95, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.75),
    "iniciar1": (0.75, 0.85, 0.95, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.75),
}

# OpenCV Hue va de 0 a 179; el amarillo suele estar entre 18 y 35.
VERIFICACION_COLOR = {
    "iniciar1": ((16, 90, 120), (38, 255, 255), 0.35),
}


def log(nivel: str, msg: str):
    if nivel == "DEBUG" and not MODO_DEBUG:
        return
    ahora = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    linea = f"[{ahora}] [{nivel:<5}] {msg}"
    print(linea, flush=True)
    if ARCHIVO_LOG:
        try:
            with open(ARCHIVO_LOG, "a", encoding="utf-8") as f:
                f.write(linea + "\n")
        except OSError:
            pass


def marcar_tap_bot():
    global _ultimo_tap_bot
    with _lock_actividad:
        _ultimo_tap_bot = time.monotonic()


def registrar_evento_externo(dispositivo: str, codigo: str, valor: str):
    global _ultima_actividad_externa
    ahora = time.monotonic()
    es_actividad = codigo.startswith("ABS_MT_POSITION") or codigo == "BTN_TOUCH" or codigo == "ABS_MT_TRACKING_ID"
    if not es_actividad:
        return

    with _lock_actividad:
        if codigo == "BTN_TOUCH":
            try:
                activo = int(valor, 16) != 0
            except ValueError:
                activo = valor.upper() not in ("UP", "OFF", "0")
            _estado_boton_touch[dispositivo] = activo
            if not activo:
                _tracking_por_dispositivo.pop(dispositivo, None)
        elif codigo == "ABS_MT_TRACKING_ID":
            try:
                tracking_id = int(valor, 16)
                if tracking_id >= 0x80000000:
                    tracking_id -= 0x100000000
            except ValueError:
                return
            ids = _tracking_por_dispositivo.setdefault(dispositivo, set())
            if tracking_id < 0:
                ids.clear()
            else:
                ids.add(tracking_id)

        activo = _estado_boton_touch.get(dispositivo, False) or bool(
            _tracking_por_dispositivo.get(dispositivo)
        )
        if activo:
            _contactos_activos.add(dispositivo)
        else:
            _contactos_activos.discard(dispositivo)

        if ahora - _ultimo_tap_bot > VENTANA_IGNORAR_BOT_SEG:
            _ultima_actividad_externa = ahora


def esta_pausado_por_externo() -> tuple[bool, float]:
    with _lock_actividad:
        if _ultima_actividad_externa == 0.0:
            if _contactos_activos:
                return True, PAUSA_INACTIVIDAD_SEG
            return False, 0.0
        transcurrido = time.monotonic() - _ultima_actividad_externa
        restante = max(0.0, PAUSA_INACTIVIDAD_SEG - transcurrido)
        return bool(_contactos_activos) or restante > 0.0, restante


def esperar_pausa_externa() -> bool:
    espero = False
    while True:
        pausado, restante = esta_pausado_por_externo()
        if not pausado:
            if espero:
                log("INFO", "Actividad externa finalizada; se reanuda el bot.")
            return espero
        if not espero:
            log("INFO", "Pausado por actividad externa; se reanudará tras 10s sin tocar.")
        espero = True
        time.sleep(min(1.0, restante) if restante > 0.0 else 0.25)


def calcular_ratio_cambio(pantalla) -> float | None:
    global _ultima_pantalla_reducida
    if pantalla is None:
        return None

    reducida = cv2.resize(pantalla, (320, 180), interpolation=cv2.INTER_AREA)
    if _ultima_pantalla_reducida is None:
        _ultima_pantalla_reducida = reducida
        return None

    diferencia = cv2.absdiff(reducida, _ultima_pantalla_reducida)
    _ultima_pantalla_reducida = reducida
    pixeles_cambiados = np.max(diferencia, axis=2) >= CAMBIO_PIXEL_MIN
    return float(np.count_nonzero(pixeles_cambiados)) / float(pixeles_cambiados.size)


def calcular_siguiente_espera(ratio_cambio: float | None, hubo_accion: bool) -> float:
    global _racha_sin_cambios

    if ratio_cambio is None:
        return max(1.0, INTERVALO_BASE_SEG + random.uniform(-0.8, 1.2))

    if ratio_cambio >= UMBRAL_CAMBIO_INSTANTE:
        _racha_sin_cambios = 0
        espera = random.uniform(0.15, 0.65)
        log("INFO", f"Cambio extremo ({ratio_cambio * 100:.1f}% de pantalla): siguiente revisión en {espera:.2f}s.")
        return espera

    if hubo_accion:
        _racha_sin_cambios = 0
        return max(1.0, INTERVALO_BASE_SEG + random.uniform(-0.8, 1.2))

    if ratio_cambio <= UMBRAL_CAMBIO_BAJO:
        _racha_sin_cambios += 1
        progresion = min(
            INTERVALO_MAX_SEG - INTERVALO_BASE_SEG,
            (_racha_sin_cambios ** 1.4) * 1.2,
        )
        amplitud_jitter = min(4.0, 0.8 + (_racha_sin_cambios * 0.35))
        jitter = random.uniform(-amplitud_jitter * 0.6, amplitud_jitter)
        espera = min(
            INTERVALO_MAX_SEG,
            max(2.0, INTERVALO_BASE_SEG + progresion + jitter),
        )
        log(
            "DEBUG",
            f"Cambio bajo ({ratio_cambio * 100:.1f}%), racha={_racha_sin_cambios}, "
            f"jitter=[{-amplitud_jitter * 0.6:+.1f}s, {amplitud_jitter:+.1f}s]: espera {espera:.2f}s.",
        )
        return espera

    _racha_sin_cambios = 0
    variacion_maxima = 1.3 if ratio_cambio >= UMBRAL_CAMBIO_ALTO else 1.5
    espera = max(1.5, INTERVALO_BASE_SEG + random.uniform(-0.9, variacion_maxima))
    intensidad = "alto" if ratio_cambio >= UMBRAL_CAMBIO_ALTO else "moderado"
    log("DEBUG", f"Cambio {intensidad} ({ratio_cambio * 100:.1f}%): racha reiniciada, espera {espera:.2f}s.")
    return espera


def esperar_intervalo_con_pausa(segundos: float):
    fin = time.monotonic() + segundos
    while True:
        restante = fin - time.monotonic()
        if restante <= 0.0:
            return
        pausado, _ = esta_pausado_por_externo()
        if pausado:
            esperar_pausa_externa()
            return
        time.sleep(min(0.25, restante))


def monitor_toques_adb(device: str, detener: threading.Event):
    global _proceso_getevent
    while not detener.is_set():
        proc = None
        try:
            proc = subprocess.Popen(
                ["adb", "-s", device, "shell", "getevent", "-l"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            with _lock_actividad:
                _proceso_getevent = proc
            if proc.stdout is None:
                raise RuntimeError("getevent no proporcionó salida")

            log("INFO", f"Monitor de pantalla táctil activo para {device}.")
            for linea in proc.stdout:
                partes = linea.split()
                if len(partes) < 3 or ":" not in linea:
                    continue
                dispositivo = linea.split(":", 1)[0].split()[-1]
                registrar_evento_externo(dispositivo, partes[-2], partes[-1])
                if detener.is_set():
                    break
            if not detener.is_set():
                log("WARN", f"El monitor getevent terminó (código {proc.poll()}); reintentando.")
        except (OSError, RuntimeError) as exc:
            if not detener.is_set():
                log("WARN", f"No se pudo iniciar el monitor getevent: {exc}")
        finally:
            with _lock_actividad:
                if _proceso_getevent is proc:
                    _proceso_getevent = None
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        detener.wait(2.0)


def detener_monitor_getevent():
    with _lock_actividad:
        proc = _proceso_getevent
    if proc is not None and proc.poll() is None:
        proc.terminate()


def ejecutar_cmd(args: list[str], timeout: float = 10.0):
    t0 = time.monotonic()
    try:
        proc = subprocess.run(args, capture_output=True, timeout=timeout)
        dt_ms = (time.monotonic() - t0) * 1000
        return proc.returncode, proc.stdout, proc.stderr, dt_ms
    except subprocess.TimeoutExpired:
        dt_ms = (time.monotonic() - t0) * 1000
        return -1, b"", b"Timeout expired", dt_ms
    except OSError as exc:
        dt_ms = (time.monotonic() - t0) * 1000
        return -1, b"", str(exc).encode("utf-8", errors="replace"), dt_ms


def asegurar_adb_conectado(device: str) -> bool:
    log("DEBUG", f"Verificando estado ADB para {device}...")
    rc, out, err, dt_ms = ejecutar_cmd(["adb", "devices"], timeout=5.0)
    if rc != 0:
        log("ERROR", f"'adb devices' falló (rc={rc}, {dt_ms:.1f} ms): {err.decode(errors='replace').strip()}")
        return False

    lineas = [l.strip() for l in out.decode(errors="replace").splitlines() if l.strip()]
    for linea in lineas[1:]:
        partes = linea.split()
        if len(partes) >= 2 and partes[0] == device:
            estado = partes[1]
            if estado == "device":
                log("DEBUG", f"Dispositivo {device} en estado 'device' ({dt_ms:.1f} ms).")
                return True
            log("WARN", f"Dispositivo {device} en estado '{estado}'. Intentando reconectar...")
            break
    else:
        log("WARN", f"{device} no aparece en 'adb devices'. Intentando 'adb connect'...")

    rc_c, out_c, err_c, dt_c = ejecutar_cmd(["adb", "connect", device], timeout=8.0)
    txt_c = (out_c + err_c).decode(errors="replace").strip().replace("\n", " | ")
    if rc_c == 0 and ("connected" in txt_c.lower() or "already connected" in txt_c.lower()):
        log("INFO", f"Conexión ADB exitosa a {device} ({dt_c:.1f} ms): {txt_c}")
        return True

    log("ERROR", f"No se pudo conectar a {device} ({dt_c:.1f} ms): {txt_c}")
    return False


def tomar_captura_adb(device: str):
    log("DEBUG", f"Solicitando captura de pantalla a {device} vía 'adb exec-out screencap -p'...")
    rc, out, err, dt_ms = ejecutar_cmd(["adb", "-s", device, "exec-out", "screencap", "-p"], timeout=8.0)
    if rc != 0:
        log("ERROR", f"'screencap' falló (rc={rc}, {dt_ms:.1f} ms): {err.decode(errors='replace').strip()}")
        return None
    if not out:
        log("WARN", f"'screencap' devolvió 0 bytes ({dt_ms:.1f} ms).")
        return None

    log("DEBUG", f"Recibidos {len(out)} bytes de PNG en {dt_ms:.1f} ms. Decodificando imagen...")
    img_array = np.frombuffer(out, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        log("ERROR", "OpenCV no pudo decodificar el PNG recibido de ADB.")
        return None

    h, w = img.shape[:2]
    log("INFO", f"Captura decodificada: {w}x{h} px en {dt_ms:.1f} ms.")
    return img


def detectar_aviso_huevos(pantalla, plantilla) -> float:
    sh, sw = pantalla.shape[:2]
    escala = min(sw / ANCHO_CAPTURA_REFERENCIA, sh / ALTO_CAPTURA_REFERENCIA)
    ancho = max(1, int(round(plantilla.shape[1] * escala)))
    alto = max(1, int(round(plantilla.shape[0] * escala)))
    plantilla_escala = cv2.resize(plantilla, (ancho, alto), interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_CUBIC)

    x1, x2 = int(sw * 0.20), int(sw * 0.80)
    y1, y2 = int(sh * 0.05), int(sh * 0.35)
    roi = pantalla[y1:y2, x1:x2]
    if roi.shape[0] < alto or roi.shape[1] < ancho:
        return 0.0

    resultado = cv2.matchTemplate(roi, plantilla_escala, cv2.TM_CCOEFF_NORMED)
    return float(cv2.minMaxLoc(resultado)[1])


def notificar_aviso_huevos(similitud: float):
    log("ALERTA", f"¡Huevos raros a la vista! Coincidencia visual={similitud:.3f}.")
    if shutil.which("notify-send"):
        subprocess.Popen(
            ["notify-send", "-u", "critical", "Alerta del juego", "¡Huevos raros a la vista!"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        log("WARN", "No se encontró notify-send; se usará la alerta sonora.")
    threading.Thread(
        target=reproducir_sonido_alerta,
        name="alerta-sonido",
        daemon=True,
    ).start()


def reproducir_sonido_alerta():
    reproductor = next(
        (cmd for cmd in ("pw-play", "paplay", "ffplay", "mpv", "aplay") if shutil.which(cmd)),
        None,
    )
    tiene_sonido = os.path.isfile(ARCHIVO_SONIDO_ALERTA)
    fin = time.monotonic() + DURACION_ALERTA_SEG
    reproduccion_exitosa = False

    while reproductor and tiene_sonido and time.monotonic() < fin:
        restante = fin - time.monotonic()
        if reproductor == "ffplay":
            args = [reproductor, "-nodisp", "-autoexit", "-loglevel", "quiet", "-t", f"{restante:.2f}", ARCHIVO_SONIDO_ALERTA]
        elif reproductor == "mpv":
            args = [reproductor, "--no-video", "--really-quiet", f"--length={restante:.2f}", ARCHIVO_SONIDO_ALERTA]
        else:
            args = [reproductor, ARCHIVO_SONIDO_ALERTA]

        try:
            proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                proc.wait(timeout=restante)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                reproduccion_exitosa = True
                return
            if proc.returncode != 0:
                log("WARN", f"El reproductor '{reproductor}' terminó con código {proc.returncode}; se usará la campana de terminal.")
                break
            reproduccion_exitosa = True
        except OSError as exc:
            log("WARN", f"No se pudo reproducir el sonido con '{reproductor}': {exc}")
            break

    if not reproduccion_exitosa:
        while time.monotonic() < fin:
            print("\a", end="", flush=True)
            time.sleep(min(0.25, max(0.0, fin - time.monotonic())))


def clasificar_estado_noche(texto: str) -> str | None:
    normalizado = re.sub(r"[^a-z0-9]+", " ", texto.lower()).strip()
    compacto = normalizado.replace(" ", "")
    if "nocheen" in compacto or re.search(r"\bnoche\s+en\b", normalizado):
        return "noche_en"
    if re.search(r"\bnoche\b", normalizado):
        return "noche_00"
    return None


def leer_estado_noche(pantalla) -> str | None:
    sh, sw = pantalla.shape[:2]
    x1, x2 = int(sw * 0.40), int(sw * 0.60)
    y2 = int(sh * 0.09)
    roi = pantalla[:y2, x1:x2]
    ok, png = cv2.imencode(".png", roi)
    if not ok:
        return None
    try:
        proc = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", "spa", "--psm", "7"],
            input=png.tobytes(),
            capture_output=True,
            timeout=1.5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return clasificar_estado_noche(proc.stdout.decode(errors="replace"))


def actualizar_monitor_aviso(pantalla, plantilla, estado: dict):
    ahora = time.monotonic()
    estado_noche = leer_estado_noche(pantalla)
    if estado_noche == "noche_00" and estado["estado_noche_anterior"] != "noche_00":
        if estado["ventana_rapida_hasta"] <= ahora:
            log("INFO", "Detectado 'Noche' sin 'en'; se acelera la revisión durante la ventana del aviso.")
        estado["ventana_rapida_hasta"] = ahora + VENTANA_RAPIDA_AVISO_SEG
    estado["estado_noche_anterior"] = estado_noche

    if plantilla is None:
        return

    similitud = detectar_aviso_huevos(pantalla, plantilla)
    if similitud >= UMBRAL_AVISO_HUEVOS:
        if estado["armado"]:
            notificar_aviso_huevos(similitud)
            estado["armado"] = False
        estado["inicio_ausencia"] = None
    elif estado["inicio_ausencia"] is None:
        estado["inicio_ausencia"] = ahora
    elif ahora - estado["inicio_ausencia"] >= TIEMPO_REARME_AVISO_SEG:
        estado["armado"] = True


def cumple_color_en_caja(pantalla, nombre: str, x: int, y: int, w: int, h: int) -> bool:
    regla = VERIFICACION_COLOR.get(nombre)
    if regla is None:
        return True

    hsv_min, hsv_max, ratio_min = regla
    roi = pantalla[y : y + h, x : x + w]
    if roi.size == 0:
        log("WARN", f"[{nombre}] ROI vacío al verificar color en ({x},{y},{w}x{h}).")
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_min, dtype=np.uint8), np.array(hsv_max, dtype=np.uint8))
    ratio = float(np.count_nonzero(mask)) / float(mask.size)

    if ratio >= ratio_min:
        log("DEBUG", f"[{nombre}] Color OK: ratio_color={ratio:.2f} >= {ratio_min:.2f} en ({x},{y},{w}x{h}).")
        return True

    log("WARN", f"[{nombre}] Rechazado por color: ratio_color={ratio:.2f} < {ratio_min:.2f} en ({x},{y},{w}x{h}).")
    return False


def guardar_candidato_debug(pantalla, nombre: str, x: int, y: int, w: int, h: int, similitud: float, escala: float, estado: str):
    if not GUARDAR_DEBUG_IMG or pantalla is None or nombre != "iniciar1":
        return

    vis = pantalla.copy()
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
    etiqueta = f"{nombre}: {estado} sim={similitud:.3f} escala={escala:.2f}"
    cv2.putText(vis, etiqueta, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite("debug_ultimo.png", vis)
    log("DEBUG", f"Guardado candidato de '{nombre}' en 'debug_ultimo.png' ({estado}, similitud={similitud:.4f}, escala={escala:.2f}).")


def guardar_imagen_debug(pantalla, nombre: str, x: int, y: int, w: int, h: int, tap_x: int, tap_y: int):
    if not GUARDAR_DEBUG_IMG or pantalla is None:
        return
    vis = pantalla.copy()
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.circle(vis, (tap_x, tap_y), 6, (0, 0, 255), -1)
    cv2.putText(
        vis,
        f"{nombre} ({tap_x},{tap_y})",
        (x, max(20, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )
    cv2.imwrite("debug_ultimo.png", vis)
    log("DEBUG", f"Guardada 'debug_ultimo.png' para '{nombre}' (caja verde, toque rojo).")


def pulsar_dentro_de_caja(device: str, pantalla, nombre: str, x: int, y: int, w: int, h: int, margen: int = MARGEN_PX) -> bool | None:
    eff_m = min(margen, max(0, (min(w, h) - 1) // 2))
    x_min = x + eff_m
    x_max = x + max(0, w - 1 - eff_m)
    y_min = y + eff_m
    y_max = y + max(0, h - 1 - eff_m)

    tap_x = random.randint(x_min, x_max)
    tap_y = random.randint(y_min, y_max)
    dx = tap_x - (x + w // 2)
    dy = tap_y - (y + h // 2)

    guardar_imagen_debug(pantalla, nombre, x, y, w, h, tap_x, tap_y)

    pausa = random.uniform(0.05, 0.25)
    log(
        "DEBUG",
        f"[{nombre}] Caja=({x},{y},{w}x{h}), rango_x=[{x_min}..{x_max}], rango_y=[{y_min}..{y_max}], "
        f"pausa={pausa*1000:.0f}ms -> tap=({tap_x},{tap_y}) (offset centro: dx={dx:+d}, dy={dy:+d})",
    )
    time.sleep(pausa)

    if esperar_pausa_externa():
        return None
    marcar_tap_bot()

    rc, _, err, dt_ms = ejecutar_cmd(
        ["adb", "-s", device, "shell", "input", "tap", str(tap_x), str(tap_y)],
        timeout=5.0,
    )
    if rc == 0:
        log("INFO", f"[{nombre}] Toque enviado en ({tap_x}, {tap_y}) en {dt_ms:.1f} ms.")
        return True

    log("ERROR", f"[{nombre}] Falló 'input tap ({tap_x}, {tap_y})' (rc={rc}, {dt_ms:.1f} ms): {err.decode(errors='replace').strip()}")
    return False


def buscar_objetivo(pantalla, plantilla, nombre: str):
    if plantilla is None:
        log("DEBUG", f"[{nombre}] Omitido porque la plantilla no está cargada.")
        return None

    ph, pw = plantilla.shape[:2]
    sh, sw = pantalla.shape[:2]
    if sh < ph or sw < pw:
        log("WARN", f"[{nombre}] Plantilla ({pw}x{ph}) mayor que captura ({sw}x{sh}). Se omite.")
        return None

    umbral = UMBRALES.get(nombre, 0.55)
    t0 = time.monotonic()
    max_val = -1.0
    max_loc = (0, 0)
    mejor_escala = 1.0
    mejor_ancho, mejor_alto = pw, ph
    escalas = ESCALAS_POR_OBJETIVO.get(nombre, (1.0,))
    for escala in escalas:
        ancho = max(1, int(round(pw * escala)))
        alto = max(1, int(round(ph * escala)))
        if sh < alto or sw < ancho:
            continue

        plantilla_escala = plantilla
        if ancho != pw or alto != ph:
            interpolacion = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_CUBIC
            plantilla_escala = cv2.resize(plantilla, (ancho, alto), interpolation=interpolacion)

        resultado = cv2.matchTemplate(pantalla, plantilla_escala, cv2.TM_CCOEFF_NORMED)
        _, valor, _, ubicacion = cv2.minMaxLoc(resultado)
        if valor > max_val:
            max_val = float(valor)
            max_loc = ubicacion
            mejor_escala = escala
            mejor_ancho, mejor_alto = ancho, alto
    dt_ms = (time.monotonic() - t0) * 1000

    x, y = int(max_loc[0]), int(max_loc[1])
    if max_val >= umbral:
        log("INFO", f"[{nombre}] Candidato: similitud={max_val:.4f} >= {umbral:.2f} en ({x},{y},{mejor_ancho}x{mejor_alto}), escala={mejor_escala:.2f} ({dt_ms:.1f} ms).")
        if not cumple_color_en_caja(pantalla, nombre, x, y, mejor_ancho, mejor_alto):
            guardar_candidato_debug(pantalla, nombre, x, y, mejor_ancho, mejor_alto, max_val, mejor_escala, "rechazado-color")
            return None
        return (x, y, mejor_ancho, mejor_alto, float(max_val))

    log("DEBUG", f"[{nombre}] No supera umbral: max_similitud={max_val:.4f} < {umbral:.2f} (mejor en {x},{y}, escala={mejor_escala:.2f}, {dt_ms:.1f} ms).")
    guardar_candidato_debug(pantalla, nombre, x, y, mejor_ancho, mejor_alto, max_val, mejor_escala, "bajo-umbral")
    return None


def buscar_y_pulsar(device: str, pantalla, plantilla, nombre: str) -> bool | None:
    det = buscar_objetivo(pantalla, plantilla, nombre)
    if det is None:
        return False
    x, y, pw, ph, _ = det
    return pulsar_dentro_de_caja(device, pantalla, nombre, x, y, pw, ph)


def cargar_objetivos(directorio: str = "objetivos") -> dict:
    nombres = ["correr", "iniciar0", "iniciar1"]
    cargados = {}
    for nombre in nombres:
        ruta = os.path.join(directorio, f"{nombre}.png")
        if not os.path.exists(ruta):
            log("WARN", f"No existe '{ruta}'. No se usará '{nombre}'.")
            cargados[nombre] = None
            continue
        size_bytes = os.path.getsize(ruta)
        img = cv2.imread(ruta, cv2.IMREAD_COLOR)
        if img is None:
            log("ERROR", f"No se pudo leer '{ruta}' ({size_bytes} bytes). ¿Está corrupto o vacío?")
            cargados[nombre] = None
        else:
            h, w = img.shape[:2]
            log("INFO", f"Cargado '{nombre}' desde '{ruta}' ({w}x{h} px, {size_bytes} bytes).")
            cargados[nombre] = img
    return cargados


def main():
    log("INFO", f"=== Iniciando bot ADB | Dispositivo={DEVICE} | Intervalo base={INTERVALO_BASE_SEG}s | Umbrales={UMBRALES} ===")
    objetivos = cargar_objetivos("objetivos")
    plantilla_aviso = cv2.imread("objetivos/huevos_raros_zona.png", cv2.IMREAD_COLOR)
    if plantilla_aviso is None:
        log("WARN", "No se pudo cargar 'objetivos/huevos_raros_zona.png'; se desactiva la alerta de huevos raros.")
    else:
        log("INFO", "Detector de 'Huevos raros a la vista' preparado con plantilla visual.")
    if shutil.which("tesseract") is None:
        log("WARN", "No se encontró tesseract; no se podrá activar la ventana rápida por estado del contador.")

    if all(v is None for v in objetivos.values()):
        log("ERROR", "Ninguna plantilla válida en ./objetivos/. Revisa correr.png, iniciar0.png e iniciar1.png.")
        sys.exit(1)

    detener_monitor = threading.Event()
    monitor = threading.Thread(
        target=monitor_toques_adb,
        args=(DEVICE, detener_monitor),
        name="monitor-toques-adb",
        daemon=True,
    )
    monitor.start()
    estado_aviso = {
        "ventana_rapida_hasta": 0.0,
        "estado_noche_anterior": None,
        "armado": True,
        "inicio_ausencia": time.monotonic(),
    }

    ciclo = 0
    proximo_ciclo_bot = 0.0
    try:
        while True:
            esperar_pausa_externa()
            ciclo += 1
            inicio = time.monotonic()
            ejecutar_acciones = inicio >= proximo_ciclo_bot
            ratio_cambio = None
            acciones = 0
            log("DEBUG", f"--- Ciclo #{ciclo} iniciado ---")

            if not asegurar_adb_conectado(DEVICE):
                log("WARN", f"[Ciclo #{ciclo}] Sin conexión ADB válida. Esperando para reintentar.")
            else:
                pantalla = tomar_captura_adb(DEVICE)
                if pantalla is None:
                    log("WARN", f"[Ciclo #{ciclo}] No se obtuvo captura válida.")
                else:
                    actualizar_monitor_aviso(pantalla, plantilla_aviso, estado_aviso)
                    ratio_cambio = calcular_ratio_cambio(pantalla)
                    if ratio_cambio is None:
                        log("DEBUG", "Primera captura guardada como referencia para medir cambios visuales.")
                    else:
                        log("DEBUG", f"Cambio visual detectado: {ratio_cambio * 100:.1f}% de píxeles.")

                    if ejecutar_acciones:
                        # 1) Botón correr
                        resultado = buscar_y_pulsar(DEVICE, pantalla, objetivos.get("correr"), "correr")
                        if resultado is None:
                            log("INFO", f"[Ciclo #{ciclo}] Captura descartada tras la pausa externa.")
                            continue
                        if resultado:
                            acciones += 1

                        # 2) Secuencia iniciar0 -> pulsar -> esperar -> nueva captura -> buscar iniciar1 -> pulsar
                        log("DEBUG", "[secuencia-iniciar] Buscando paso 1 ('iniciar0')...")
                        resultado = buscar_y_pulsar(DEVICE, pantalla, objetivos.get("iniciar0"), "iniciar0")
                        if resultado is None:
                            log("INFO", f"[Ciclo #{ciclo}] Captura descartada tras la pausa externa.")
                            continue
                        if resultado:
                            acciones += 1
                            log("INFO", f"[secuencia-iniciar] 'iniciar0' pulsado. Esperando {ESPERA_POST_INICIAR0_SEG:.1f}s para buscar 'iniciar1'...")
                            time.sleep(ESPERA_POST_INICIAR0_SEG)

                            pantalla_paso2 = tomar_captura_adb(DEVICE)
                            if pantalla_paso2 is not None:
                                actualizar_monitor_aviso(pantalla_paso2, plantilla_aviso, estado_aviso)
                                log("DEBUG", "[secuencia-iniciar] Buscando paso 2 ('iniciar1')...")
                                resultado = buscar_y_pulsar(DEVICE, pantalla_paso2, objetivos.get("iniciar1"), "iniciar1")
                                if resultado is None:
                                    log("INFO", f"[Ciclo #{ciclo}] Captura descartada tras la pausa externa.")
                                    continue
                                if resultado:
                                    acciones += 1
                                else:
                                    log("INFO", "[secuencia-iniciar] 'iniciar1' no encontrado tras pulsar 'iniciar0'.")
                            else:
                                log("WARN", "[secuencia-iniciar] No se pudo obtener segunda captura para 'iniciar1'.")
                        else:
                            log("DEBUG", "[secuencia-iniciar] 'iniciar0' no detectado; se omite buscar 'iniciar1'.")
                            buscar_objetivo(pantalla, objetivos.get("iniciar1"), "iniciar1")
                    else:
                        log("DEBUG", f"[Ciclo #{ciclo}] Revisión de alerta solamente; las acciones siguen programadas para su intervalo normal.")

                    if ejecutar_acciones and acciones == 0:
                        log("INFO", f"[Ciclo #{ciclo}] Sin coincidencias. No se pulsa nada.")
                    elif acciones > 0:
                        log("INFO", f"[Ciclo #{ciclo}] Finalizado con {acciones} toque(s) ejecutado(s).")

            ahora = time.monotonic()
            if ejecutar_acciones:
                intervalo_bot = calcular_siguiente_espera(ratio_cambio, acciones > 0)
                proximo_ciclo_bot = inicio + intervalo_bot
            else:
                intervalo_bot = None

            if ahora < estado_aviso["ventana_rapida_hasta"]:
                intervalo_revision = INTERVALO_RAPIDO_AVISO_SEG
            else:
                intervalo_revision = INTERVALO_NORMAL_AVISO_SEG
            espera_revision = max(0.05, intervalo_revision - (ahora - inicio))
            espera = espera_revision
            if proximo_ciclo_bot > ahora:
                espera = min(espera, proximo_ciclo_bot - ahora)
            elif ejecutar_acciones:
                espera = min(espera, 0.05)
            log(
                "DEBUG",
                f"[Ciclo #{ciclo}] Próxima captura de revisión en {espera:.2f}s; "
                f"próximo ciclo de acciones en {max(0.0, proximo_ciclo_bot - ahora):.2f}s.",
            )
            esperar_intervalo_con_pausa(espera)
    finally:
        detener_monitor.set()
        detener_monitor_getevent()
        monitor.join(timeout=2.0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("INFO", "=== Bot detenido por el usuario (Ctrl+C). ===")