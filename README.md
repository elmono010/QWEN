# Video Processor - Cambio de Voz, Lip-Sync y Recorte 9:16

Programa completo para procesar videos con las siguientes funcionalidades:
- Cambiar el audio o voz de un video (soporta Edge TTS y **ElevenLabs**)
- Sincronizar la voz con los labios (lip-sync)
- Recortar el video seleccionando al personaje principal en formato 9:16 para redes sociales

## Requisitos

### Dependencias principales:
```bash
pip install -r requirements.txt
```

### Dependencias externas necesarias:
1. **FFmpeg** - Para procesamiento de video/audio
2. **dlib** - Para detección facial (requiere cmake)
3. **Wav2Lip** - Para sincronización labial (modelo pre-entrenado)

## Instalación

### 1. Instalar FFmpeg
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg

# Windows
# Descargar desde https://ffmpeg.org/download.html
```

### 2. Instalar dependencias de Python
```bash
pip install -r requirements.txt
```

### 3. Descargar modelo Wav2Lip
Descargar el modelo pre-entrenado desde:
https://iiitaphyd-my.sharepoint.com/:u:/g/personal/radrabha_m_research_iiit_ac_in/Eb3EzjTP0ydHnZp-F0x4Y5UBqX7h8PQfS8WvPKJQaI0Krw?download=1

Guardar como: `checkpoints/wav2lip_gan.pth`

## Uso

### Opción 1: Usar la interfaz de línea de comandos
```bash
python main.py --video input.mp4 --audio nuevo_audio.wav --output output.mp4
```

## Parámetros disponibles

- `--video`: Archivo de video de entrada
- `--audio`: Archivo de audio para reemplazar (opcional)
- `--text`: Texto para convertir a voz (opcional, usa TTS)
- `--voice`: Tipo de voz para TTS (Edge TTS o ID de ElevenLabs)
- `--elevenlabs`: Usar ElevenLabs para generación de voz
- `--elevenlabs-voice-id`: ID específico de voz de ElevenLabs (ej: tu voz clonada)
- `--elevenlabs-api-key`: API Key de ElevenLabs (opcional, ya configurada por defecto)
- `--stability`: Estabilidad de voz ElevenLabs (0.0-1.0, default: 0.5)
- `--similarity-boost`: Boost de similaridad ElevenLabs (0.0-1.0, default: 0.75)
- `--list-voices`: Listar voces Edge TTS disponibles
- `--list-elevenlabs-voices`: Listar voces de ElevenLabs disponibles
- `--output`: Archivo de salida
- `--crop-916`: Recortar a formato vertical 9:16
- `--no-lipsync`: No aplicar lip-sync

## Ejemplos

### Cambiar audio y hacer lip-sync:
```bash
python main.py --video mi_video.mp4 --audio nueva_voz.wav --output resultado.mp4
```

### Generar voz desde texto con Edge TTS:
```bash
python main.py --video mi_video.mp4 --text "Hola, este es un mensaje de prueba" --voice es-ES-AlvaroNeural --output resultado.mp4
```

### Usar ElevenLabs con tu voz clonada:
```bash
# Listar voces disponibles en tu cuenta de ElevenLabs
python main.py --list-elevenlabs-voices

# Usar tu voz clonada "timothy" (ID: GfOgJjAQI60kol28LNs9)
python main.py --video mi_video.mp4 --text "Hola mundo" --elevenlabs --voice GfOgJjAQI60kol28LNs9 --output resultado.mp4

# O usar el atajo --elevenlabs-voice-id
python main.py --video mi_video.mp4 --text "Hola mundo" --elevenlabs-voice-id GfOgJjAQI60kol28LNs9 --output resultado.mp4
```

### Usar una voz predefinida de ElevenLabs:
```bash
python main.py --video mi_video.mp4 --text "Mensaje de prueba" --elevenlabs --voice Rachel --output resultado.mp4
```

### Ajustar parámetros de voz en ElevenLabs:
```bash
python main.py --video mi_video.mp4 --text "Mensaje" --elevenlabs --voice Adam \
  --stability 0.7 --similarity-boost 0.8 --output resultado.mp4
```

### Recortar a formato 9:16 automáticamente:
```bash
python main.py --video mi_video.mp4 --crop-916 --output resultado_vertical.mp4
```

### Combinar todo: ElevenLabs + Lip-Sync + Recorte 9:16:
```bash
python main.py --video input.mp4 --text "Hola redes sociales" \
  --elevenlabs-voice-id GfOgJjAQI60kol28LNs9 \
  --crop-916 --output tiktok_video.mp4
```

## Estructura del proyecto

```
/workspace
├── main.py              # Punto de entrada principal
├── video_processor.py   # Lógica de procesamiento de video
├── audio_processor.py   # Procesamiento de audio y TTS
├── lip_sync.py         # Sincronización labial con Wav2Lip
├── face_detector.py    # Detección y seguimiento de rostros
├── crop_processor.py   # Recorte inteligente 9:16
├── gui.py              # Interfaz gráfica opcional
├── requirements.txt    # Dependencias
└── checkpoints/        # Modelos pre-entrenados
    └── wav2lip_gan.pth
```

## Notas importantes

1. El proceso de lip-sync puede tardar varios minutos dependiendo de la duración del video
2. Se recomienda usar videos cortos (< 5 minutos) para pruebas iniciales
3. La calidad del lip-sync depende de la calidad del video original y del audio
4. Para mejores resultados, el rostro debe estar bien iluminado y visible

## Licencia

MIT License