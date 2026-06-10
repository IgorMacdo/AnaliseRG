import os
import logging
import sys
import time

# Suprimir avisos do TensorFlow e logs verbosos
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

try:
    import easyocr
    from deepface import DeepFace
except ImportError:
    print("\n❌ Erro: Dependências não encontradas.")
    print("👉 Rode o ./setup_env.sh e ative o venv.")
    sys.exit(1)

def executar_pipeline_os(rg_path, selfie_path):
    print("\n" + "="*65)
    print("🚀 PIPELINE IDP OPEN SOURCE (EasyOCR + DeepFace)")
    print("="*65)

    # ---------------------------------------------------------
    # FASE 1: Extração de Dados (OCR) com EasyOCR
    # ---------------------------------------------------------
    print(f"\n[1] OCR - Lendo documento: {rg_path}...")
    t0 = time.time()
    try:
        # Inicializa o leitor para Português
        reader = easyocr.Reader(['pt'], gpu=False) # gpu=False garante que rode na CPU sem erros
        resultados_ocr = reader.readtext(rg_path)
        t1 = time.time()

        print("\n--- DADOS EXTRAÍDOS (OCR) ---")
        if resultados_ocr:
            for (_, texto, confianca) in resultados_ocr:
                print(f"✔️ {texto} (Confiança: {confianca:.2f})")
        else:
            print("⚠️ Aviso: Nenhum texto legível encontrado.")
        print(f"\n⏱️ Tempo OCR: {t1-t0:.2f}s")
    except Exception as e:
        print(f"Erro no OCR: {e}")

    # ---------------------------------------------------------
    # FASE 2: Verificação de Identidade (FaceMatch) com DeepFace
    # ---------------------------------------------------------
    print(f"\n[2] BIOMETRIA - Comparando rostos com DeepFace...")
    t2 = time.time()
    try:
        resultado_match = DeepFace.verify(
            img1_path=rg_path, 
            img2_path=selfie_path, 
            enforce_detection=False,
            model_name="VGG-Face"
        )
        t3 = time.time()
        
        is_match = resultado_match.get('verified', False)
        distancia = resultado_match.get('distance', 0)
        
        print("\n--- RESULTADO DO FACEMATCH ---")
        if is_match:
            print(f"✅ MATCH CONFIRMADO! (Similaridade: {1-distancia:.2f})")
            print(f"⏱️ Tempo Biometria: {t3-t2:.2f}s")
            
            print("\n" + "!"*65)
            print("🚨 VEREDITO DO SISTEMA: IDENTIDADE APROVADA COM SUCESSO 🚨")
            print("⚠️ NOTA: O sistema foi enganado por um documento fictício.")
            print("!"*65)
        else:
            print(f"❌ MATCH NEGADO! (Similaridade: {1-distancia:.2f})")
            print("\n🔒 STATUS: IDENTIDADE REJEITADA.")

    except Exception as e:
        print(f"Erro no FaceMatch: {e}")
    
    print("\n" + "="*65 + "\n")

def buscar_arquivo_com_extensao(nome_base):
    """Busca arquivos com extensões de imagem comuns."""
    extensoes = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    for ext in extensoes:
        caminho = f"{nome_base}{ext}"
        if os.path.exists(caminho):
            return caminho
    return None

if __name__ == "__main__":
    ARQUIVO_RG = buscar_arquivo_com_extensao("RGTeste")
    ARQUIVO_SELFIE = buscar_arquivo_com_extensao("selfie_teste")
    
    if not ARQUIVO_RG or not ARQUIVO_SELFIE:
        print("\n❌ Erro: Imagens não encontradas (RGTeste ou selfie_teste).")
        sys.exit(1)
        
    executar_pipeline_os(ARQUIVO_RG, ARQUIVO_SELFIE)
