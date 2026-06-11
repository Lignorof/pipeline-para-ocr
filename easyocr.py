import os
import cv2
import numpy as np
import easyocr
import re

# =====================================================================
# INICIALIZAÇÃO DO EASYOCR (Executado apenas 1x para poupar o Notebook)
# Usamos 'en' porque a placa só tem caracteres alfanuméricos padrão.
# gpu=False garante que vai rodar na CPU do seu notebook sem estourar a RAM.
# =====================================================================
print("Carregando modelo do EasyOCR na memória (isso pode levar alguns segundos)...")
leitor_ocr = easyocr.Reader(['en'], gpu=False)
print("EasyOCR pronto!\n" + "-"*50)

def limpar_texto_mercosul(texto_sujo):
    """Faxina via Regex para forçar o padrão Mercosul LLLNLNN"""
    limpo = re.sub(r'[^A-Z0-9]', '', texto_sujo.upper())
    if len(limpo) < 7: return None

    match = re.search(r'[A-Z0-9]{7}', limpo)
    if not match: return None
        
    placa = list(match.group(0))
    L2N = {'O': '0', 'I': '1', 'Z': '2', 'S': '5', 'G': '6', 'B': '8'}
    N2L = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '6': 'G', '8': 'B'}
    
    for i in [0, 1, 2, 4]: 
        if placa[i] in N2L: placa[i] = N2L[placa[i]]
    for i in [3, 5, 6]: 
        if placa[i] in L2N: placa[i] = L2N[placa[i]]
            
    final = "".join(placa)
    return final if re.match(r'^[A-Z]{3}[0-9][A-Z][0-9]{2}$', final) else None

def processar_pasta_easyocr(diretorio, cascade_xml):
    cascade = cv2.CascadeClassifier(cascade_xml)
    if cascade.empty():
        print("ERRO: Arquivo XML do Haar Cascade não encontrado!")
        return

    arquivos = sorted([f for f in os.listdir(diretorio) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.JPG'))])
    
    with open('resultados_easyocr.txt', 'w', encoding='utf-8') as f:
        for nome in arquivos:
            caminho = os.path.join(diretorio, nome)
            img = cv2.imread(caminho)
            if img is None: continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 1. Detecção Haar Cascade (Rigidez aumentada para ignorar lixo)
            placas_brutas = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=10, minSize=(50, 15))
            
            placas_validas = 0
            
            for (x, y, w, h) in placas_brutas:
                proporcao = float(w) / float(h)
                
                # Peneira Geométrica: Ignora faróis e grades (Proporção Mercosul é ~3.07)
                if 2.2 < proporcao < 4.5:
                    placas_validas += 1
                    
                    roi_cinza = gray[y:y+h, x:x+w]
                    
                    # --- O SEU PIPELINE DE PRÉ-PROCESSAMENTO (PDI) ---
                    # Suavização leve para tirar ruído antes da matemática
                    blur = cv2.GaussianBlur(roi_cinza, (5, 5), 0)
                    
                    # Threshold Adaptativo Gaussiano (O terror das sombras do professor)
                    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 9)
                    
                    # Morfologia Closing (Tapa-buracos interno das letras)
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                    morfologia = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
                    
                    # Corte defensivo (arranca bordas e faixa azul)
                    h_roi, w_roi = morfologia.shape
                    cropped = morfologia[int(h_roi*0.15):int(h_roi*0.95), int(w_roi*0.05):int(w_roi*0.95)]
                    
                    # Inverte a imagem final (EasyOCR lê melhor texto preto em fundo branco, igual o Tesseract)
                    img_final = cv2.bitwise_not(cropped)
                    # -------------------------------------------------
                    
                    # --- LEITURA COM EASYOCR ---
                    # detail=0 faz ele retornar apenas uma lista de strings, sem coordenadas
                    resultado_ocr = leitor_ocr.readtext(img_final, detail=0)
                    
                    # Junta tudo que ele achou numa string só
                    texto_cru = "".join(resultado_ocr) 
                    
                    placa_limpa = limpar_texto_mercosul(texto_cru)
                    
                    if placa_limpa:
                        print(f"[SUCESSO] {nome} -> {placa_limpa}")
                        f.write(f"{nome} -> {placa_limpa}\n")
                        cv2.imshow(f"EasyOCR Leu: {placa_limpa}", img_final)
                    else:
                        print(f"[FALHA OCR] {nome} -> Leu lixo: '{texto_cru}'")
                        f.write(f"{nome} -> LIXO\n")
                        cv2.imshow(f"Falha EasyOCR ({nome})", img_final)
                        
                    # Trava a tela para você ver o resultado. Aperte 'Q' para passar para a próxima.
                    while True:
                        tecla = cv2.waitKey(0) & 0xFF
                        if tecla == ord('q') or tecla == ord('Q'):
                            break
                    cv2.destroyAllWindows()
            
            if placas_validas == 0:
                print(f"[FALHA DETECÇÃO] {nome} -> Cascade e Geometria não acharam a placa.")
                f.write(f"{nome} -> PLACA NAO DETECTADA\n")

    print("\n[FINALIZADO] Verifique o arquivo 'resultados_easyocr.txt'.")

if __name__ == "__main__":
    processar_pasta_easyocr('./placas_exercício', 'haarcascade_russian_plate_number.xml')
