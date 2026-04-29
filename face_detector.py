"""
Detector de rostros y seguimiento facial
Utiliza dlib y face_alignment para detectar y seguir rostros en videos
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict

# Importaciones opcionales
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    print("Advertencia: dlib no está instalado. La detección facial estará limitada.")

try:
    import face_alignment
    FACE_ALIGNMENT_AVAILABLE = True
except ImportError:
    FACE_ALIGNMENT_AVAILABLE = False


class FaceDetector:
    """Clase para detectar y seguir rostros en videos"""
    
    def __init__(self, use_landmarks: bool = True):
        """
        Inicializar el detector de rostros
        
        Args:
            use_landmarks: Si True, usa detección de puntos faciales (más preciso pero más lento)
        """
        self.use_landmarks = use_landmarks and DLIB_AVAILABLE
        
        # Inicializar detector HOG de dlib (más rápido que CNN)
        if DLIB_AVAILABLE:
            self.detector = dlib.get_frontal_face_detector()
        else:
            # Usar detector cascade de OpenCV como fallback
            self.cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            self.detector = None
        
        # Inicializar predictor de landmarks (68 puntos)
        if use_landmarks and DLIB_AVAILABLE:
            try:
                self.predictor = dlib.shape_predictor('checkpoints/shape_predictor_68_face_landmarks.dat')
            except Exception as e:
                print(f"Advertencia: No se pudo cargar el predictor de landmarks: {e}")
                self.predictor = None
                self.use_landmarks = False
        else:
            self.predictor = None
        
        # Inicializar tracker para seguimiento suave
        self.tracker = None
        self.current_face_rect = None
        
        # Para face-alignment (opcional, más preciso)
        self.fa = None
        if use_landmarks and FACE_ALIGNMENT_AVAILABLE:
            try:
                self.fa = face_alignment.FaceAlignment(
                    face_alignment.LandmarksType.TWO_D,
                    flip_input=False
                )
            except Exception as e:
                self.fa = None
    
    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detectar rostros en un frame
        
        Args:
            frame: Frame de imagen BGR
            
        Returns:
            Lista de rectángulos (x, y, w, h) para cada rostro detectado
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detectar rostros
        if self.detector is not None:
            # Usar dlib
            faces = self.detector(gray, 1)
            face_rects = []
            for face in faces:
                x1, y1 = face.left(), face.top()
                x2, y2 = face.right(), face.bottom()
                w, h = x2 - x1, y2 - y1
                face_rects.append((x1, y1, w, h))
        else:
            # Usar OpenCV cascade
            faces = self.cascade.detectMultiScale(gray, 1.3, 5)
            face_rects = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
        
        return face_rects
    
    def get_primary_face(self, frame: np.ndarray, 
                         previous_rect: Optional[Tuple[int, int, int, int]] = None
                         ) -> Optional[Tuple[int, int, int, int]]:
        """
        Obtener el rostro principal (más grande o más cercano al anterior)
        
        Args:
            frame: Frame de imagen BGR
            previous_rect: Rectángulo del rostro en el frame anterior (para seguimiento)
            
        Returns:
            Rectángulo (x, y, w, h) del rostro principal o None si no se detecta
        """
        faces = self.detect_faces(frame)
        
        if not faces:
            return None
        
        # Si hay un rostro previo, usarlo para tracking
        if previous_rect is not None and len(faces) > 0:
            # Encontrar el rostro más cercano al anterior
            prev_x, prev_y, prev_w, prev_h = previous_rect
            prev_center = (prev_x + prev_w // 2, prev_y + prev_h // 2)
            
            min_distance = float('inf')
            closest_face = None
            
            for face in faces:
                x, y, w, h = face
                center = (x + w // 2, y + h // 2)
                distance = np.sqrt((center[0] - prev_center[0])**2 + 
                                 (center[1] - prev_center[1])**2)
                
                if distance < min_distance:
                    min_distance = distance
                    closest_face = face
            
            # Si está muy cerca, usar ese rostro
            if min_distance < 100:  # Umbral de distancia
                return closest_face
        
        # Si no hay rostro previo o no se encontró coincidencia,
        # devolver el rostro más grande (asumimos que es el principal)
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        return largest_face
    
    def get_face_landmarks(self, frame: np.ndarray, 
                          face_rect: Tuple[int, int, int, int]
                          ) -> Optional[np.ndarray]:
        """
        Obtener landmarks faciales (68 puntos)
        
        Args:
            frame: Frame de imagen BGR
            face_rect: Rectángulo del rostro (x, y, w, h)
            
        Returns:
            Array de landmarks (68, 2) o None
        """
        if not self.use_landmarks or self.predictor is None:
            return None
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x, y, w, h = face_rect
        
        # Crear rectángulo para dlib
        rect = dlib.rectangle(x, y, x + w, y + h)
        
        # Predecir landmarks
        shape = self.predictor(gray, rect)
        
        # Extraer coordenadas
        landmarks = np.zeros((68, 2), dtype=np.int32)
        for i in range(68):
            landmarks[i] = (shape.part(i).x, shape.part(i).y)
        
        return landmarks
    
    def get_mouth_region(self, landmarks: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Obtener la región de la boca desde los landmarks
        
        Args:
            landmarks: Array de landmarks (68, 2)
            
        Returns:
            Rectángulo (x, y, w, h) de la boca o None
        """
        if landmarks is None or landmarks.shape[0] < 68:
            return None
        
        # Puntos de la boca (índices 48-67)
        mouth_points = landmarks[48:68]
        
        x_min = np.min(mouth_points[:, 0])
        y_min = np.min(mouth_points[:, 1])
        x_max = np.max(mouth_points[:, 0])
        y_max = np.max(mouth_points[:, 1])
        
        # Añadir margen
        margin = 10
        w = x_max - x_min + 2 * margin
        h = y_max - y_min + 2 * margin
        
        return (x_min - margin, y_min - margin, w, h)
    
    def track_face(self, frame: np.ndarray, 
                   initial_rect: Tuple[int, int, int, int]
                   ) -> Optional[Tuple[int, int, int, int]]:
        """
        Inicializar tracker para un rostro
        
        Args:
            frame: Frame de imagen BGR
            initial_rect: Rectángulo inicial del rostro
            
        Returns:
            Rectángulo rastreado o None
        """
        # Usar CSRT tracker (más preciso)
        self.tracker = cv2.TrackerCSRT_create()
        x, y, w, h = initial_rect
        self.tracker.init(frame, (x, y, w, h))
        self.current_face_rect = initial_rect
        return initial_rect
    
    def update_tracker(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Actualizar el tracker
        
        Args:
            frame: Frame de imagen BGR
            
        Returns:
            Rectángulo rastreado actualizado o None
        """
        if self.tracker is None:
            return None
        
        success, bbox = self.tracker.update(frame)
        
        if success:
            x, y, w, h = map(int, bbox)
            self.current_face_rect = (x, y, w, h)
            return self.current_face_rect
        else:
            return None
    
    def process_video_faces(self, video_path: str, 
                           callback=None) -> List[Dict]:
        """
        Procesar todo un video para detectar rostros
        
        Args:
            video_path: Ruta al video
            callback: Función callback por frame (frame_num, face_rect, landmarks)
            
        Returns:
            Lista de información de rostros por frame
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {video_path}")
        
        face_data = []
        previous_rect = None
        frame_num = 0
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Intentar tracking primero (cada 5 frames hacer detección completa)
            if frame_num % 5 == 0 or previous_rect is None:
                face_rect = self.get_primary_face(frame, previous_rect)
                
                # Si no se encuentra con tracking, reiniciar tracker
                if face_rect is not None:
                    self.track_face(frame, face_rect)
            else:
                face_rect = self.update_tracker(frame)
                
                # Si falla el tracker, hacer detección completa
                if face_rect is None:
                    face_rect = self.get_primary_face(frame, previous_rect)
                    if face_rect is not None:
                        self.track_face(frame, face_rect)
            
            # Obtener landmarks si están disponibles
            landmarks = None
            if face_rect is not None and self.use_landmarks:
                landmarks = self.get_face_landmarks(frame, face_rect)
            
            # Guardar datos
            face_data.append({
                'frame': frame_num,
                'face_rect': face_rect,
                'landmarks': landmarks
            })
            
            # Callback
            if callback:
                callback(frame_num, face_rect, landmarks)
            
            previous_rect = face_rect
            frame_num += 1
            
            # Progreso
            if frame_num % 30 == 0:
                print(f"Procesando frames: {frame_num}/{total_frames}")
        
        cap.release()
        return face_data


def download_shape_predictor(output_path: str = 'checkpoints/shape_predictor_68_face_landmarks.dat'):
    """
    Descargar el modelo de shape predictor de dlib
    
    Args:
        output_path: Ruta donde guardar el modelo
    """
    import os
    import urllib.request
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if os.path.exists(output_path):
        print(f"El predictor ya existe en: {output_path}")
        return
    
    url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
    print(f"Descargando shape predictor desde {url}...")
    
    try:
        urllib.request.urlretrieve(url, output_path + '.bz2')
        
        # Descomprimir
        import bz2
        with open(output_path + '.bz2', 'rb') as f_in:
            with open(output_path, 'wb') as f_out:
                f_out.write(bz2.decompress(f_in.read()))
        
        # Eliminar archivo comprimido
        os.remove(output_path + '.bz2')
        print(f"Shape predictor guardado en: {output_path}")
        
    except Exception as e:
        print(f"Error descargando el predictor: {e}")
        print("Descárgalo manualmente desde: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")


if __name__ == '__main__':
    # Test básico
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python face_detector.py <video_path>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    # Descargar predictor si no existe
    download_shape_predictor()
    
    detector = FaceDetector(use_landmarks=True)
    
    def on_frame(frame_num, face_rect, landmarks):
        if face_rect:
            print(f"Frame {frame_num}: Rostro en {face_rect}")
    
    print(f"Procesando video: {video_path}")
    face_data = detector.process_video_faces(video_path, callback=on_frame)
    
    print(f"\nTotal frames procesados: {len(face_data)}")
    faces_detected = sum(1 for f in face_data if f['face_rect'] is not None)
    print(f"Frames con rostros detectados: {faces_detected}")
