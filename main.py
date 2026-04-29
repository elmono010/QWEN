"""
Punto de entrada principal del programa
Integra todos los módulos para procesar videos con:
- Cambio de audio/voz
- Sincronización labial (lip-sync)
- Recorte a formato 9:16
"""

import os
import sys
import argparse
from typing import Optional

# Importar módulos
from audio_processor import AudioProcessor
from crop_processor import CropProcessor
from lip_sync import LipSyncProcessor
from face_detector import download_shape_predictor


class VideoProcessor:
    """Clase principal para procesar videos"""
    
    def __init__(self, checkpoint_dir: str = 'checkpoints', 
                 elevenlabs_api_key: Optional[str] = None,
                 use_elevenlabs: bool = False):
        """
        Inicializar el procesador de videos
        
        Args:
            checkpoint_dir: Directorio para modelos pre-entrenados
            elevenlabs_api_key: API Key de ElevenLabs (opcional)
            use_elevenlabs: Si True, usa ElevenLabs por defecto para TTS
        """
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.use_elevenlabs = use_elevenlabs
        
        # Inicializar procesadores
        self.audio_processor = AudioProcessor(elevenlabs_api_key=elevenlabs_api_key)
        self.crop_processor = CropProcessor()
        self.lipsync_processor = None
        
        # Intentar cargar lipsync
        lipsync_model = os.path.join(checkpoint_dir, 'wav2lip_gan.pth')
        if os.path.exists(lipsync_model):
            try:
                self.lipsync_processor = LipSyncProcessor(checkpoint_path=lipsync_model)
            except Exception as e:
                print(f"Advertencia: No se pudo cargar Wav2Lip: {e}")
                self.lipsync_processor = None
        else:
            print("Nota: Wav2Lip no disponible. Se usará reemplazo de audio básico.")
            print("Para lip-sync real, descarga el modelo:")
            print("https://iiitaphyd-my.sharepoint.com/:u:/g/personal/radrabha_m_research_iiit_ac_in/Eb3EzjTP0ydHnZp-F0x4Y5UBqX7h8PQfS8WvPKJQaI0Krw?download=1")
    
    def process(self, video_path: str, output_path: str,
                audio_path: Optional[str] = None,
                text: Optional[str] = None,
                voice: str = None,
                crop_916: bool = True,
                do_lipsync: bool = True,
                output_resolution: tuple = (1080, 1920),
                use_elevenlabs: Optional[bool] = None,
                stability: float = 0.5,
                similarity_boost: float = 0.75
                ) -> str:
        """
        Procesar video completo
        
        Args:
            video_path: Ruta al video de entrada
            output_path: Ruta para el video de salida
            audio_path: Ruta al audio de reemplazo (opcional)
            text: Texto para generar voz (opcional)
            voice: ID de voz para TTS
            crop_916: Si True, recorta a formato 9:16
            do_lipsync: Si True, aplica lip-sync
            output_resolution: Resolución de salida
            use_elevenlabs: Si True, usa ElevenLabs para TTS
            stability: Estabilidad de voz para ElevenLabs (0.0-1.0)
            similarity_boost: Boost de similaridad para ElevenLabs (0.0-1.0)
            
        Returns:
            Ruta al video procesado
        """
        import tempfile
        temp_dir = tempfile.mkdtemp()
        
        # Determinar si usar ElevenLabs
        if use_elevenlabs is None:
            use_elevenlabs = self.use_elevenlabs
        
        # Voice por defecto según el proveedor
        if voice is None:
            if use_elevenlabs:
                voice = 'Rachel'  # Voz popular de ElevenLabs
            else:
                voice = 'es-ES-AlvaroNeural'
        
        try:
            # Paso 1: Generar o preparar audio
            if text is not None:
                print(f"\n=== Paso 1: Generando voz desde texto ===")
                print(f"Texto: {text[:100]}...")
                
                if use_elevenlabs:
                    print(f"Usando ElevenLabs con voz: {voice}")
                    audio_path = self.audio_processor.generate_speech_elevenlabs(
                        text, voice, 
                        stability=stability,
                        similarity_boost=similarity_boost
                    )
                else:
                    print(f"Usando Edge TTS con voz: {voice}")
                    audio_path = self.audio_processor.generate_speech(text, voice)
                
                print(f"Audio generado: {audio_path}")
            elif audio_path is not None:
                print(f"\n=== Paso 1: Usando audio proporcionado ===")
                print(f"Audio: {audio_path}")
            else:
                print(f"\n=== Paso 1: Extrayendo audio del video original ===")
                audio_path = self.audio_processor.extract_audio_from_video(video_path)
                print(f"Audio extraído: {audio_path}")
            
            # Paso 2: Aplicar lip-sync (si está disponible y se solicita)
            if do_lipsync and self.lipsync_processor is not None:
                print(f"\n=== Paso 2: Aplicando lip-sync ===")
                lipsync_output = os.path.join(temp_dir, 'lipsync_temp.mp4')
                
                self.lipsync_processor.process_video(
                    video_path, audio_path, lipsync_output
                )
                
                video_path = lipsync_output
                print("Lip-sync completado")
            else:
                print(f"\n=== Paso 2: Saltando lip-sync ===")
                if not do_lipsync:
                    print("(deshabilitado por usuario)")
                else:
                    print("(modelo Wav2Lip no disponible)")
            
            # Paso 3: Recortar a formato 9:16
            if crop_916:
                print(f"\n=== Paso 3: Recortando a formato 9:16 ===")
                
                self.crop_processor.process_video(
                    video_path, output_path,
                    output_resolution=output_resolution,
                    use_face_tracking=True,
                    show_preview=False
                )
                
                print(f"Recorte completado: {output_path}")
            else:
                print(f"\n=== Paso 3: Combinando video y audio ===")
                
                # Solo combinar audio y video sin recorte
                from moviepy.editor import VideoFileClip, AudioFileClip
                
                video = VideoFileClip(video_path)
                audio = AudioFileClip(audio_path)
                
                # Ajustar duración
                if audio.duration > video.duration:
                    audio = audio.subclip(0, video.duration)
                
                video = video.set_audio(audio)
                video.write_videofile(output_path, codec='libx264', audio_codec='aac')
                
                video.close()
                audio.close()
                
                print(f"Video guardado: {output_path}")
            
            print(f"\n=== Proceso completado exitosamente! ===")
            print(f"Video final: {output_path}")
            
            return output_path
            
        finally:
            # Limpieza
            self.audio_processor.cleanup()
            
            # Limpiar temporales
            import shutil
            try:
                shutil.rmtree(temp_dir)
            except Exception:
                pass


def main():
    """Función principal con argumentos de línea de comandos"""
    parser = argparse.ArgumentParser(
        description='Procesador de Videos - Cambio de Voz, Lip-Sync y Recorte 9:16',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python main.py --video input.mp4 --audio nueva_voz.wav --output resultado.mp4
  python main.py --video input.mp4 --text "Hola mundo" --voice es-MX-DaliaNeural --output resultado.mp4
  python main.py --video input.mp4 --crop-916 --output vertical.mp4
  python main.py --video input.mp4 --text "Mensaje" --crop-916 --no-lipsync --output resultado.mp4
        """
    )
    
    parser.add_argument('--video', help='Ruta al video de entrada (no requerido para listar voces)')
    parser.add_argument('--output', default='output.mp4', help='Ruta para el video de salida')
    
    # Opciones de audio
    audio_group = parser.add_mutually_exclusive_group()
    audio_group.add_argument('--audio', help='Ruta al archivo de audio para reemplazar')
    audio_group.add_argument('--text', help='Texto para convertir a voz (TTS)')
    audio_group.add_argument('--elevenlabs-voice-id', 
                       help='ID específico de voz de ElevenLabs a usar (ej: GfOgJjAQI60kol28LNs9 para tu voz clonada "timothy")')
    
    parser.add_argument('--voice', default=None,
                       help='Voz para TTS (default: es-ES-AlvaroNeural para Edge TTS, Rachel para ElevenLabs)')
    parser.add_argument('--elevenlabs', action='store_true',
                       help='Usar ElevenLabs para generación de voz')
    parser.add_argument('--elevenlabs-api-key', 
                       help='API Key de ElevenLabs (opcional, usa la configurada por defecto si no se proporciona)')
    parser.add_argument('--stability', type=float, default=0.5,
                       help='Estabilidad de voz para ElevenLabs (0.0-1.0, default: 0.5)')
    parser.add_argument('--similarity-boost', type=float, default=0.75,
                       help='Boost de similaridad para ElevenLabs (0.0-1.0, default: 0.75)')
    parser.add_argument('--list-voices', action='store_true',
                       help='Listar voces disponibles (Edge TTS) y salir')
    parser.add_argument('--list-elevenlabs-voices', action='store_true',
                       help='Listar voces de ElevenLabs y salir')
    
    # Opciones de procesamiento
    parser.add_argument('--crop-916', action='store_true', default=True,
                       help='Recortar a formato 9:16 (default: True)')
    parser.add_argument('--no-crop', action='store_false', dest='crop_916',
                       help='No recortar el video')
    parser.add_argument('--lipsync', action='store_true', default=True,
                       help='Aplicar lip-sync (default: True si hay modelo)')
    parser.add_argument('--no-lipsync', action='store_false', dest='lipsync',
                       help='No aplicar lip-sync')
    parser.add_argument('--resolution', default='1080x1920',
                       help='Resolución de salida (default: 1080x1920)')
    
    args = parser.parse_args()
    
    # Listar voces
    if args.list_voices:
        processor = AudioProcessor()
        print("\n=== Voces Disponibles (Edge TTS) ===\n")
        for voice_id, voice_name in processor.list_available_voices(use_elevenlabs=False).items():
            print(f"  {voice_id}")
            print(f"    {voice_name}\n")
        return
    
    # Listar voces de ElevenLabs
    if args.list_elevenlabs_voices:
        api_key = args.elevenlabs_api_key or AudioProcessor.ELEVENLABS_API_KEY
        processor = AudioProcessor(elevenlabs_api_key=api_key)
        print("\n=== Voces Disponibles en ElevenLabs ===\n")
        voices = processor.list_available_voices(use_elevenlabs=True)
        if voices:
            for voice_id, voice_name in voices.items():
                print(f"  {voice_id}")
                print(f"    {voice_name}\n")
        else:
            print("No se pudieron obtener las voces. Verifica tu API Key.")
        return
    
    # Determinar voice_id para ElevenLabs
    elevenlabs_voice_id = None
    if args.elevenlabs_voice_id:
        elevenlabs_voice_id = args.elevenlabs_voice_id
        args.elevenlabs = True  # Forzar uso de ElevenLabs si se especifica un voice_id
    elif args.voice and args.elevenlabs:
        # Si se usa --elevenlabs y se especifica --voice, usar ese voice_id
        elevenlabs_voice_id = args.voice
    
    # Validar video si no es solo listar voces
    if not args.video:
        print("Error: --video es requerido (usa --list-voices para ver voces disponibles)")
        sys.exit(1)
    
    # Parsear resolución
    try:
        width, height = map(int, args.resolution.split('x'))
        output_resolution = (width, height)
    except ValueError:
        print(f"Error: Resolución inválida '{args.resolution}'. Formato esperado: 1080x1920")
        sys.exit(1)
    
    # Validar archivos de entrada
    if not os.path.exists(args.video):
        print(f"Error: El video no existe: {args.video}")
        sys.exit(1)
    
    if args.audio and not os.path.exists(args.audio):
        print(f"Error: El audio no existe: {args.audio}")
        sys.exit(1)
    
    # Descargar shape predictor si no existe
    download_shape_predictor()
    
    # Crear procesador
    print("=" * 60)
    print("PROCESADOR DE VIDEOS")
    print("Cambio de Voz | Lip-Sync | Recorte 9:16")
    print("=" * 60)
    
    # Configurar ElevenLabs si se solicita
    if args.elevenlabs or args.elevenlabs_api_key:
        api_key = args.elevenlabs_api_key or AudioProcessor.ELEVENLABS_API_KEY
        processor = VideoProcessor(elevenlabs_api_key=api_key, use_elevenlabs=args.elevenlabs)
        print(f"Usando ElevenLabs para generación de voz")
    else:
        processor = VideoProcessor()
    
    # Procesar
    try:
        # Usar el voice_id específico de ElevenLabs si se proporcionó
        voice_to_use = elevenlabs_voice_id if elevenlabs_voice_id else args.voice
        
        processor.process(
            video_path=args.video,
            output_path=args.output,
            audio_path=args.audio,
            text=args.text,
            voice=voice_to_use,
            crop_916=args.crop_916,
            do_lipsync=args.lipsync,
            output_resolution=output_resolution,
            use_elevenlabs=args.elevenlabs,
            stability=args.stability,
            similarity_boost=args.similarity_boost
        )
    except Exception as e:
        print(f"\nError durante el procesamiento: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
