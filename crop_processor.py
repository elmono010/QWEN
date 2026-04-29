"""
Procesador de recorte inteligente 9:16
Detecta al personaje principal y recorta el video a formato vertical para redes sociales
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, List
from face_detector import FaceDetector


class CropProcessor:
    """Clase para recortar videos a formato 9:16 centrando en el personaje principal"""
    
    def __init__(self, target_aspect_ratio: Tuple[int, int] = (9, 16)):
        """
        Inicializar el procesador de recorte
        
        Args:
            target_aspect_ratio: Relación de aspecto objetivo (ancho, alto)
        """
        self.target_width, self.target_height = target_aspect_ratio
        self.face_detector = FaceDetector(use_landmarks=True)
    
    def calculate_crop_region(self, frame: np.ndarray, 
                             face_rect: Tuple[int, int, int, int],
                             frame_num: int = 0
                             ) -> Tuple[int, int, int, int]:
        """
        Calcular la región de recorte basada en el rostro detectado
        
        Args:
            frame: Frame de imagen BGR
            face_rect: Rectángulo del rostro (x, y, w, h)
            frame_num: Número de frame (para suavizado temporal)
            
        Returns:
            Región de recorte (x, y, width, height)
        """
        frame_h, frame_w = frame.shape[:2]
        
        # Calcular dimensiones del crop manteniendo aspect ratio 9:16
        if frame_w > frame_h:
            # Video horizontal -> recortar a vertical
            crop_height = frame_h
            crop_width = int(crop_height * self.target_width / self.target_height)
        else:
            # Video vertical -> ajustar ancho
            crop_width = frame_w
            crop_height = int(crop_width * self.target_height / self.target_width)
        
        # Limitar crop_width al ancho del frame
        crop_width = min(crop_width, frame_w)
        crop_height = min(crop_height, frame_h)
        
        # Centrar el crop en el rostro
        face_x, face_y, face_w, face_h = face_rect
        face_center_x = face_x + face_w // 2
        face_center_y = face_y + face_h // 3  # Un poco arriba del centro (ojos)
        
        # Calcular posición del crop
        crop_x = int(face_center_x - crop_width // 2)
        crop_y = int(face_center_y - crop_height // 2)
        
        # Ajustar para que no se salga del frame
        crop_x = max(0, min(crop_x, frame_w - crop_width))
        crop_y = max(0, min(crop_y, frame_h - crop_height))
        
        return (crop_x, crop_y, crop_width, crop_height)
    
    def smooth_crop_regions(self, crop_regions: List[Tuple[int, int, int, int]], 
                           window_size: int = 5
                           ) -> List[Tuple[int, int, int, int]]:
        """
        Suavizar las regiones de recorte entre frames consecutivos
        
        Args:
            crop_regions: Lista de regiones de recorte por frame
            window_size: Tamaño de la ventana para suavizado
            
        Returns:
            Lista de regiones de recorte suavizadas
        """
        smoothed = []
        
        for i in range(len(crop_regions)):
            # Ventana de frames alrededor del actual
            start = max(0, i - window_size // 2)
            end = min(len(crop_regions), i + window_size // 2 + 1)
            
            # Calcular promedio
            avg_x = int(np.mean([crop_regions[j][0] for j in range(start, end)]))
            avg_y = int(np.mean([crop_regions[j][1] for j in range(start, end)]))
            avg_w = int(np.mean([crop_regions[j][2] for j in range(start, end)]))
            avg_h = int(np.mean([crop_regions[j][3] for j in range(start, end)]))
            
            smoothed.append((avg_x, avg_y, avg_w, avg_h))
        
        return smoothed
    
    def crop_frame(self, frame: np.ndarray, 
                   crop_region: Tuple[int, int, int, int],
                   output_size: Optional[Tuple[int, int]] = None
                   ) -> np.ndarray:
        """
        Recortar un frame
        
        Args:
            frame: Frame de imagen BGR
            crop_region: Región de recorte (x, y, width, height)
            output_size: Tamaño de salida opcional (width, height)
            
        Returns:
            Frame recortado
        """
        x, y, w, h = crop_region
        
        # Asegurar que la región esté dentro del frame
        frame_h, frame_w = frame.shape[:2]
        x = max(0, min(x, frame_w - 1))
        y = max(0, min(y, frame_h - 1))
        w = min(w, frame_w - x)
        h = min(h, frame_h - y)
        
        # Recortar
        cropped = frame[y:y+h, x:x+w]
        
        # Redimensionar si se especificó tamaño de salida
        if output_size is not None:
            out_w, out_h = output_size
            cropped = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_AREA)
        
        return cropped
    
    def process_video(self, input_path: str, output_path: str,
                     output_resolution: Tuple[int, int] = (1080, 1920),
                     use_face_tracking: bool = True,
                     show_preview: bool = False
                     ) -> Dict:
        """
        Procesar video completo aplicando recorte 9:16
        
        Args:
            input_path: Ruta al video de entrada
            output_path: Ruta para el video de salida
            output_resolution: Resolución de salida (width, height)
            use_face_tracking: Si True, usa seguimiento facial
            show_preview: Si True, muestra preview del proceso
            
        Returns:
            Diccionario con estadísticas del procesamiento
        """
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {input_path}")
        
        # Obtener propiedades del video
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video: {frame_w}x{frame_h} @ {fps:.2f} FPS, {total_frames} frames")
        print(f"Resolución de salida: {output_resolution[0]}x{output_resolution[1]}")
        
        # Configurar writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, output_resolution)
        
        if not out.isOpened():
            raise ValueError(f"No se pudo crear el video de salida: {output_path}")
        
        # Procesamiento
        stats = {
            'total_frames': total_frames,
            'processed_frames': 0,
            'faces_detected': 0,
            'faces_not_detected': 0
        }
        
        previous_face_rect = None
        crop_regions = []
        frames_data = []
        
        frame_num = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detectar rostro
            if use_face_tracking:
                face_rect = self.face_detector.get_primary_face(frame, previous_face_rect)
            else:
                face_rect = self.face_detector.get_primary_face(frame)
            
            if face_rect is not None:
                stats['faces_detected'] += 1
                previous_face_rect = face_rect
                
                # Calcular región de recorte
                crop_region = self.calculate_crop_region(frame, face_rect, frame_num)
                crop_regions.append(crop_region)
            else:
                stats['faces_not_detected'] += 1
                
                # Si no hay rostro, usar el último crop o centro
                if crop_regions:
                    crop_region = crop_regions[-1]
                else:
                    # Crop centrado por defecto
                    crop_w = int(frame_h * self.target_width / self.target_height)
                    crop_h = frame_h
                    crop_x = (frame_w - crop_w) // 2
                    crop_region = (crop_x, 0, crop_w, crop_h)
                crop_regions.append(crop_region)
            
            frames_data.append({
                'frame': frame,
                'crop_region': crop_region,
                'face_rect': face_rect
            })
            
            frame_num += 1
            
            if frame_num % 30 == 0:
                print(f"Procesando: {frame_num}/{total_frames} frames")
        
        cap.release()
        
        # Suavizar crops
        print("Suavizando regiones de recorte...")
        smoothed_crops = self.smooth_crop_regions(crop_regions, window_size=7)
        
        # Segunda pasada: aplicar crops suavizados
        print("Aplicando recorte final...")
        for i, data in enumerate(frames_data):
            crop_region = smoothed_crops[i]
            cropped = self.crop_frame(data['frame'], crop_region, output_resolution)
            out.write(cropped)
            
            stats['processed_frames'] += 1
            
            if show_preview and i % 10 == 0:
                cv2.imshow('Preview', cropped)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        out.release()
        cv2.destroyAllWindows()
        
        # Estadísticas
        stats['detection_rate'] = stats['faces_detected'] / stats['total_frames'] * 100
        
        print(f"\n=== Estadísticas ===")
        print(f"Frames totales: {stats['total_frames']}")
        print(f"Frames procesados: {stats['processed_frames']}")
        print(f"Rostros detectados: {stats['faces_detected']} ({stats['detection_rate']:.1f}%)")
        print(f"Rostros no detectados: {stats['faces_not_detected']}")
        print(f"Video guardado en: {output_path}")
        
        return stats
    
    def create_static_crop(self, input_path: str, output_path: str,
                          output_resolution: Tuple[int, int] = (1080, 1920),
                          manual_crop: Optional[Tuple[int, int, int, int]] = None
                          ) -> Dict:
        """
        Crear recorte estático (mismo crop para todo el video)
        
        Args:
            input_path: Ruta al video de entrada
            output_path: Ruta para el video de salida
            output_resolution: Resolución de salida (width, height)
            manual_crop: Crop manual (x, y, width, height) o None para auto-detect
            
        Returns:
            Diccionario con estadísticas
        """
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {input_path}")
        
        # Obtener primer frame para determinar crop
        ret, first_frame = cap.read()
        if not ret:
            raise ValueError("No se pudo leer el primer frame")
        
        frame_h, frame_w = first_frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Determinar crop
        if manual_crop is not None:
            crop_region = manual_crop
        else:
            # Auto-detectar rostro principal
            face_rect = self.face_detector.get_primary_face(first_frame)
            
            if face_rect is not None:
                crop_region = self.calculate_crop_region(first_frame, face_rect)
            else:
                # Crop centrado por defecto
                crop_w = int(frame_h * self.target_width / self.target_height)
                crop_h = frame_h
                crop_x = (frame_w - crop_w) // 2
                crop_region = (crop_x, 0, crop_w, crop_h)
        
        print(f"Región de recorte: {crop_region}")
        
        # Configurar writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, output_resolution)
        
        # Procesar todos los frames
        frame_count = 0
        
        # Resetear al inicio
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            cropped = self.crop_frame(frame, crop_region, output_resolution)
            out.write(cropped)
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"Procesando: {frame_count}/{total_frames} frames")
        
        cap.release()
        out.release()
        
        stats = {
            'total_frames': total_frames,
            'processed_frames': frame_count,
            'crop_region': crop_region
        }
        
        print(f"\nVideo guardado en: {output_path}")
        print(f"Frames procesados: {frame_count}/{total_frames}")
        
        return stats


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python crop_processor.py <video_path> [output_path]")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'output_916.mp4'
    
    processor = CropProcessor()
    
    print(f"Procesando video: {input_path}")
    print("Modo: Seguimiento facial dinámico")
    
    stats = processor.process_video(
        input_path, 
        output_path,
        output_resolution=(1080, 1920),
        use_face_tracking=True,
        show_preview=False
    )
