"""
Procesador de audio y Text-to-Speech (TTS)
Soporta múltiples voces, ElevenLabs y generación de audio desde texto
"""

import os
import asyncio
import tempfile
from typing import Optional, List
import edge_tts
from pydub import AudioSegment
import soundfile as sf
import numpy as np
import requests


class AudioProcessor:
    """Clase para procesar audio y generar voz desde texto"""
    
    # Voces disponibles en español (Edge TTS)
    SPANISH_VOICES = {
        'es-ES-AlvaroNeural': 'Español (España) - Álvaro (Masculino)',
        'es-ES-ElviraNeural': 'Español (España) - Elvira (Femenino)',
        'es-MX-DaliaNeural': 'Español (México) - Dalia (Femenino)',
        'es-MX-JorgeNeural': 'Español (México) - Jorge (Masculino)',
        'es-AR-ElenaNeural': 'Español (Argentina) - Elena (Femenino)',
        'es-AR-TomasNeural': 'Español (Argentina) - Tomás (Masculino)',
        'es-CO-SalomeNeural': 'Español (Colombia) - Salomé (Femenino)',
        'es-CO-GonzaloNeural': 'Español (Colombia) - Gonzalo (Masculino)',
    }
    
    # API Key de ElevenLabs
    ELEVENLABS_API_KEY = "sk_dad528168c0db7be5665c7226bab218c25bc68b2b45e26d7"
    ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1"
    
    def __init__(self, elevenlabs_api_key: Optional[str] = None):
        """Inicializar el procesador de audio"""
        self.temp_dir = tempfile.mkdtemp()
        if elevenlabs_api_key:
            self.ELEVENLABS_API_KEY = elevenlabs_api_key
        self._elevenlabs_voices = None
    
    async def generate_speech_async(self, text: str, voice: str = 'es-ES-AlvaroNeural',
                                   output_file: Optional[str] = None) -> str:
        """
        Generar audio desde texto usando Edge TTS
        
        Args:
            text: Texto a convertir a voz
            voice: ID de la voz a usar
            output_file: Ruta de salida opcional
            
        Returns:
            Ruta al archivo de audio generado
        """
        if output_file is None:
            output_file = os.path.join(self.temp_dir, f'speech_{os.getpid()}.mp3')
        
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_file)
        
        return output_file
    
    def generate_speech(self, text: str, voice: str = 'es-ES-AlvaroNeural',
                       output_file: Optional[str] = None) -> str:
        """
        Generar audio desde texto (versión síncrona)
        
        Args:
            text: Texto a convertir a voz
            voice: ID de la voz a usar
            output_file: Ruta de salida opcional
            
        Returns:
            Ruta al archivo de audio generado
        """
        return asyncio.run(self.generate_speech_async(text, voice, output_file))
    
    def load_audio(self, audio_path: str) -> tuple:
        """
        Cargar un archivo de audio
        
        Args:
            audio_path: Ruta al archivo de audio
            
        Returns:
            Tuple (datos de audio, sample rate)
        """
        data, samplerate = sf.read(audio_path)
        return data, samplerate
    
    def save_audio(self, data: np.ndarray, samplerate: int, output_path: str):
        """
        Guardar audio a archivo
        
        Args:
            data: Datos de audio
            samplerate: Sample rate
            output_path: Ruta de salida
        """
        sf.write(output_path, data, samplerate)
    
    def convert_audio_format(self, input_path: str, output_path: str,
                            format: str = 'wav') -> str:
        """
        Convertir formato de audio
        
        Args:
            input_path: Ruta al archivo de entrada
            output_path: Ruta de salida
            format: Formato de salida (wav, mp3, etc.)
            
        Returns:
            Ruta al archivo convertido
        """
        audio = AudioSegment.from_file(input_path)
        audio.export(output_path, format=format)
        return output_path
    
    def adjust_audio_speed(self, audio_path: str, speed_factor: float,
                          output_path: Optional[str] = None) -> str:
        """
        Ajustar velocidad del audio
        
        Args:
            audio_path: Ruta al archivo de audio
            speed_factor: Factor de velocidad (>1 más rápido, <1 más lento)
            output_path: Ruta de salida opcional
            
        Returns:
            Ruta al archivo de audio ajustado
        """
        if output_path is None:
            output_path = os.path.join(self.temp_dir, f'speed_adjusted_{os.getpid()}.wav')
        
        audio = AudioSegment.from_file(audio_path)
        
        # Ajustar velocidad usando pydub
        # Nota: Esto cambia el pitch también
        adjusted = audio.speedup(playback_speed=speed_factor)
        
        adjusted.export(output_path, format='wav')
        return output_path
    
    def trim_audio(self, audio_path: str, start_time: float, end_time: float,
                  output_path: Optional[str] = None) -> str:
        """
        Recortar audio
        
        Args:
            audio_path: Ruta al archivo de audio
            start_time: Tiempo de inicio en segundos
            end_time: Tiempo de fin en segundos
            output_path: Ruta de salida opcional
            
        Returns:
            Ruta al audio recortado
        """
        if output_path is None:
            output_path = os.path.join(self.temp_dir, f'trimmed_{os.getpid()}.wav')
        
        audio = AudioSegment.from_file(audio_path)
        
        # Convertir a milisegundos
        start_ms = int(start_time * 1000)
        end_ms = int(end_time * 1000)
        
        trimmed = audio[start_ms:end_ms]
        trimmed.export(output_path, format='wav')
        
        return output_path
    
    def get_audio_duration(self, audio_path: str) -> float:
        """
        Obtener duración del audio en segundos
        
        Args:
            audio_path: Ruta al archivo de audio
            
        Returns:
            Duración en segundos
        """
        audio = AudioSegment.from_file(audio_path)
        return len(audio) / 1000.0
    
    def mix_audio(self, audio_paths: List[str], output_path: str,
                 volumes: Optional[List[float]] = None) -> str:
        """
        Mezclar múltiples archivos de audio
        
        Args:
            audio_paths: Lista de rutas a archivos de audio
            output_path: Ruta de salida
            volumes: Lista de volúmenes para cada audio (0.0 a 1.0)
            
        Returns:
            Ruta al audio mezclado
        """
        if volumes is None:
            volumes = [1.0] * len(audio_paths)
        
        # Cargar primer audio
        mixed = AudioSegment.from_file(audio_paths[0])
        mixed = mixed + (volumes[0] - 1) * mixed
        
        # Mezclar con los demás
        for i in range(1, len(audio_paths)):
            audio = AudioSegment.from_file(audio_paths[i])
            audio = audio + (volumes[i] - 1) * audio
            mixed = mixed.overlay(audio)
        
        mixed.export(output_path, format='wav')
        return output_path
    
    def normalize_audio(self, audio_path: str, target_db: float = -20.0,
                       output_path: Optional[str] = None) -> str:
        """
        Normalizar volumen del audio
        
        Args:
            audio_path: Ruta al archivo de audio
            target_db: Nivel objetivo en dB
            output_path: Ruta de salida opcional
            
        Returns:
            Ruta al audio normalizado
        """
        if output_path is None:
            output_path = os.path.join(self.temp_dir, f'normalized_{os.getpid()}.wav')
        
        audio = AudioSegment.from_file(audio_path)
        
        # Normalizar
        change_in_dbfs = target_db - audio.dBFS
        normalized = audio.apply_gain(change_in_dbfs)
        
        normalized.export(output_path, format='wav')
        return output_path
    
    def extract_audio_from_video(self, video_path: str, 
                                output_path: Optional[str] = None) -> str:
        """
        Extraer audio de un video
        
        Args:
            video_path: Ruta al video
            output_path: Ruta de salida opcional
            
        Returns:
            Ruta al audio extraído
        """
        if output_path is None:
            output_path = os.path.join(self.temp_dir, f'extracted_{os.getpid()}.wav')
        
        import ffmpeg
        try:
            ffmpeg.input(video_path).output(output_path, acodec='pcm_s16le', ar=16000).run(quiet=True)
        except Exception as e:
            # Fallback usando moviepy
            from moviepy.editor import VideoFileClip
            video = VideoFileClip(video_path)
            video.audio.write_audiofile(output_path)
            video.close()
        
        return output_path
    
    def get_elevenlabs_voices(self) -> List[dict]:
        """
        Obtener lista de voces disponibles en ElevenLabs
        
        Returns:
            Lista de diccionarios con información de las voces
        """
        if self._elevenlabs_voices is not None:
            return self._elevenlabs_voices
        
        try:
            url = f"{self.ELEVENLABS_BASE_URL}/voices"
            headers = {
                "xi-api-key": self.ELEVENLABS_API_KEY,
                "Content-Type": "application/json"
            }
            response = requests.get(url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                voices = []
                for voice in data.get('voices', []):
                    voices.append({
                        'voice_id': voice['voice_id'],
                        'name': voice['name'],
                        'category': voice.get('category', 'unknown'),
                        'description': voice.get('description', ''),
                        'preview_url': voice.get('preview_url', '')
                    })
                self._elevenlabs_voices = voices
                return voices
            else:
                print(f"Error al obtener voces de ElevenLabs: {response.status_code}")
                print(response.text)
                return []
        except Exception as e:
            print(f"Error conectando con ElevenLabs: {e}")
            return []
    
    def generate_speech_elevenlabs(self, text: str, voice_id: str,
                                   output_file: Optional[str] = None,
                                   stability: float = 0.5,
                                   similarity_boost: float = 0.75) -> str:
        """
        Generar audio desde texto usando ElevenLabs
        
        Args:
            text: Texto a convertir a voz
            voice_id: ID de la voz de ElevenLabs
            output_file: Ruta de salida opcional
            stability: Estabilidad de la voz (0.0 a 1.0)
            similarity_boost: Similaridad boost (0.0 a 1.0)
            
        Returns:
            Ruta al archivo de audio generado
        """
        if output_file is None:
            output_file = os.path.join(self.temp_dir, f'elevenlabs_{os.getpid()}.mp3')
        
        url = f"{self.ELEVENLABS_BASE_URL}/text-to-speech/{voice_id}"
        headers = {
            "xi-api-key": self.ELEVENLABS_API_KEY,
            "Content-Type": "application/json"
        }
        
        payload = {
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": stability,
                "similarity_boost": similarity_boost
            }
        }
        
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=60)
            
            if response.status_code == 200:
                with open(output_file, 'wb') as f:
                    f.write(response.content)
                print(f"Audio generado con ElevenLabs: {output_file}")
                return output_file
            else:
                print(f"Error en ElevenLabs API: {response.status_code}")
                print(f"Respuesta: {response.text}")
                raise Exception(f"ElevenLabs API error: {response.status_code} - {response.text}")
        except Exception as e:
            print(f"Error generando audio con ElevenLabs: {e}")
            raise
    
    def list_available_voices(self, language: str = 'es', use_elevenlabs: bool = False) -> dict:
        """
        Listar voces disponibles
        
        Args:
            language: Código de idioma ('es' para español)
            use_elevenlabs: Si True, obtiene voces de ElevenLabs
            
        Returns:
            Diccionario de voces disponibles
        """
        if use_elevenlabs:
            elevenlabs_voices = self.get_elevenlabs_voices()
            result = {}
            for voice in elevenlabs_voices:
                result[voice['voice_id']] = f"ElevenLabs - {voice['name']} ({voice['category']})"
            return result
        elif language == 'es':
            return self.SPANISH_VOICES
        else:
            # Para otros idiomas, se podría hacer una consulta a edge-tts
            return self.SPANISH_VOICES
    
    def cleanup(self):
        """Limpiar archivos temporales"""
        import shutil
        try:
            shutil.rmtree(self.temp_dir)
        except Exception:
            pass


async def test_tts():
    """Test básico del TTS"""
    processor = AudioProcessor()
    
    text = "Hola, este es un mensaje de prueba generado por inteligencia artificial."
    
    print("Generando voz con diferentes acentos...")
    
    for voice_id, voice_name in AudioProcessor.SPANISH_VOICES.items():
        print(f"\nProbando: {voice_name}")
        output = await processor.generate_speech_async(text, voice_id)
        print(f"Audio generado: {output}")
        
        duration = processor.get_audio_duration(output)
        print(f"Duración: {duration:.2f} segundos")
    
    processor.cleanup()


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        # Modo interactivo
        text = ' '.join(sys.argv[1:])
    else:
        text = "Hola, este es un mensaje de prueba generado por inteligencia artificial."
    
    print(f"Texto: {text}")
    print("\nVoces disponibles:")
    for voice_id, voice_name in AudioProcessor.SPANISH_VOICES.items():
        print(f"  {voice_id}: {voice_name}")
    
    print("\nGenerando audio con voz predeterminada (es-ES-AlvaroNeural)...")
    
    processor = AudioProcessor()
    output = processor.generate_speech(text, 'es-ES-AlvaroNeural')
    
    print(f"\nAudio generado: {output}")
    print(f"Duración: {processor.get_audio_duration(output):.2f} segundos")
    
    processor.cleanup()
