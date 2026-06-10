# TE3002B — Vehículos Aéreos no Tripulados (VAnT)

**Daniel Eduardo Hinojosa Alvarado — A00838156**
Módulo de UAVs · Dr. Herman Castañeda Cuevas · Tecnológico de Monterrey

## Proyecto del módulo: `Tello_Project/`

**Seguimiento autónomo de una persona mediante IBVS** (opción 6: visual servoing dinámico
con una característica no vista en clase). Un DJI Tello EDU sigue a una persona en
movimiento cerrando el lazo en el plano de la imagen a 20 Hz: MediaPipe Pose entrega los
4 puntos del torso, con ellos se construye el vector de características
φ = [φx, φy, φz, φψ] (momentos de imagen, esquema de cámara virtual) y un control PD
regula guiñada, altura y distancia (1.5 m). Incluye búsqueda activa al perder a la
persona, órbita comandada por gesto de apuntado y una capa de seguridad de bloqueos
independientes (el dron se aproxima a un humano — ver `Tello_Project/SAFETY.md`).

| Archivo | Rol |
|---|---|
| `config.py` | parámetros centralizados (IBVS, gesto, seguridad) |
| `pose_detector.py` | MediaPipe Tasks (PoseLandmarker) + HUD |
| `pose_features.py` | torso → φ, rango absoluto, aspecto, gesto de apuntado |
| `control_person.py` | ley PD + compuertas de seguridad (compartido tierra/vuelo) |
| `calibrate_person.py` | calibración por sujeto (sin volar) |
| `person_test.py` | prueba en tierra con hélices retiradas (sin volar) |
| `follow_person.py` | vuelo real: lazo 20 Hz, ascenso, búsqueda, watchdog |

Flujo de uso: `calibrate_person.py` → `person_test.py` (verificar signos y compuertas)
→ habilitar `SAFETY_CHECKLIST_ACK` → `follow_person.py`.

El reporte (LaTeX + figuras generadas de los registros de vuelo en `logs/`) está en
`Tello_Project/Reporte/`; el video demostrativo en `Reporte/Proyecto_UAVs.mp4`.

## Prácticas del módulo

- `First_Practice/` — primeros vuelos con `djitellopy`
- `Second_Practice/` — trayectorias (lineal, rotacional)
- `Third_Practice/` — video y trayectoria circular
- `Fourth_Practice/` — prácticas de visión
- `M4_UAVs_Tarea1/` — Tarea 1 (ensayo)

## Dependencias

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r Tello_Project/requirements.txt
```
