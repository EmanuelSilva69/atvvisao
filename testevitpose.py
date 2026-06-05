import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import cv2
import time
from huggingface_hub import hf_hub_download
from easy_ViTPose import VitInference
from ultralytics import YOLO  # <-- Adicionamos o YOLO direto na fonte
import numpy as np # Coloque isso lá no topo com os outros imports!
print("="*50)
print("INICIALIZANDO MOTOR VITPOSE (VISION TRANSFORMER)")
print("="*50)

# 1. Download dos Pesos do ViTPose (Já deve passar direto agora)
print("[*] Baixando/Verificando pesos do ViTPose...")
caminho_vitpose = hf_hub_download(
    repo_id="JunkyByte/easy_ViTPose", 
    filename="torch/wholebody/vitpose-b-wholebody.pth"
)

# 2. Download dos Pesos do YOLOv8 (A Correção)
print("[*] Baixando/Verificando pesos do YOLOv8...")
# Essa linha força a biblioteca a baixar o 'yolov8s.pt' para a pasta atual
YOLO("yolov8s.pt") 
caminho_yolo = "yolov8s.pt" 
dataset = "wholebody"

print("[*] Pesos encontrados! Carregando o modelo para a RX 9060 XT...")

# Instancia a inferência (agora ele vai achar os dois arquivos!)
# Instancia a inferência forçando os nomes dos parâmetros
model = VitInference(
    model=caminho_vitpose, 
    yolo=caminho_yolo, 
    model_name='b',        # 'b' de Base (o tamanho do modelo que baixamos)
    dataset='wholebody',   # 'wholebody' para incluir as mãos e dedos
    yolo_size=320, 
    is_video=True, 
    device="cuda"
)

print("[SUCESSO] ViTPose carregado na GPU!")

# 3. Captura de Vídeo
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
p_time = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    
    # Inferência SOTA
    keypoints = model.inference(frame)
    frame_desenhado = model.draw(show_yolo=False)
    
    # -------------------------------------------------------------
    # A CORREÇÃO: Reorganiza a memória da imagem para o OpenCV aceitar
    # -------------------------------------------------------------
    frame_desenhado = np.ascontiguousarray(frame_desenhado)
    
    # Calcula FPS
    c_time = time.time()
    fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
    p_time = c_time
    
    cv2.putText(frame_desenhado, f"FPS (ViTPose + RX 9060 XT): {int(fps)}", (10, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    cv2.imshow('Naruto ViTPose Engine SOTA', frame_desenhado)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()