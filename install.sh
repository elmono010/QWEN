#!/bin/bash

# Script de instalación para Video Processor
# Ejecutar: chmod +x install.sh && ./install.sh

echo "=============================================="
echo "Instalación de Video Processor"
echo "Cambio de Voz | Lip-Sync | Recorte 9:16"
echo "=============================================="

# Verificar Python
echo ""
echo "[1/5] Verificando Python..."
python3 --version || { echo "Error: Python 3 no está instalado"; exit 1; }

# Verificar pip
echo ""
echo "[2/5] Verificando pip..."
pip3 --version || { echo "Error: pip no está instalado"; exit 1; }

# Instalar dependencias del sistema (Ubuntu/Debian)
echo ""
echo "[3/5] Instalando dependencias del sistema..."
if [ -f /etc/debian_version ]; then
    sudo apt-get update
    sudo apt-get install -y ffmpeg cmake build-essential libopenblas-dev liblapack-dev libboost-python-dev
elif [ -f /etc/redhat-release ]; then
    sudo yum install -y ffmpeg cmake gcc gcc-c++ openblas-devel lapack-devel boost-python-devel
elif [[ "$OSTYPE" == "darwin"* ]]; then
    brew install ffmpeg cmake
else
    echo "Advertencia: Sistema no reconocido. Instala ffmpeg y cmake manualmente."
fi

# Crear directorio de checkpoints
echo ""
echo "[4/5] Creando directorio de modelos..."
mkdir -p checkpoints

# Instalar dependencias de Python
echo ""
echo "[5/5] Instalando dependencias de Python..."
pip3 install -r requirements.txt

# Mensaje final
echo ""
echo "=============================================="
echo "¡Instalación completada!"
echo "=============================================="
echo ""
echo "Siguientes pasos:"
echo "1. Descargar shape predictor (se descargará automáticamente la primera vez)"
echo "2. Descargar modelo Wav2Lip para lip-sync real:"
echo "   https://iiitaphyd-my.sharepoint.com/:u:/g/personal/radrabha_m_research_iiit_ac_in/Eb3EzjTP0ydHnZp-F0x4Y5UBqX7h8PQfS8WvPKJQaI0Krw?download=1"
echo "   Guardar como: checkpoints/wav2lip_gan.pth"
echo ""
echo "Ejecutar el programa:"
echo "  python main.py --video tu_video.mp4 --text \"Hola mundo\" --output resultado.mp4"
echo ""
echo "Ver voces disponibles:"
echo "  python main.py --list-voices"
echo ""
