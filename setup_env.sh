#!/bin/bash

echo "🚀 Iniciando configuração do ambiente RESILIENTE (EasyOCR + DeepFace)..."

# Remover venv anterior para limpar conflitos do Paddle
if [ -d "venv_idv" ]; then
    echo "🧹 Limpando ambiente anterior..."
    rm -rf venv_idv
fi

# Criar ambiente virtual usando Python 3.10
echo "📦 Criando ambiente virtual venv_idv com Python 3.10..."
python3.10 -m venv venv_idv

if [ $? -ne 0 ]; then
    echo "❌ Erro ao criar venv. Verifique se tem o python3.10-venv instalado."
    exit 1
fi

# Ativar o ambiente virtual
source venv_idv/bin/activate

# Atualizar pip
pip install --upgrade pip

echo "📥 Instalando stack de alta estabilidade..."

# EasyOCR e DeepFace (TensorFlow) são muito mais estáveis juntos
pip install easyocr deepface opencv-python-headless tf-keras

echo "✅ Ambiente configurado com sucesso!"
echo "💡 Para rodar a demo sem erros, use:"
echo "   source venv_idv/bin/activate"
echo "   python3 demo_idp.py"
