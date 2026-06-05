import os
# Impede que o OpenMP tente carregar múltiplas instâncias
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from easy_ViTPose import VitInference
from ultralytics import YOLO

from seals_vocab import HandSeal

DATASET_FILE = "selos_dataset_vitpose.csv"
FRAMES_PARA_GRAVAR = 100

def initialize_csv():
    if not os.path.exists(DATASET_FILE):
        headers = ['label'] + [f'x{i}{coord}' for i in range(42) for coord in ['x', 'y']]
        pd.DataFrame(columns=headers).to_csv(DATASET_FILE, index=False)
        print(f"[*] Arquivo {DATASET_FILE} criado/pronto!")

def main():
    initialize_csv()
    
    print("[*] Carregando o ViTPose na GPU...")
    caminho_vitpose = hf_hub_download(repo_id="JunkyByte/easy_ViTPose", filename="torch/wholebody/vitpose-b-wholebody.pth")
    YOLO("yolov8s.pt")
    
    # yolo_size=640 ajuda na precisão de detalhes pequenos como os dedos
    model = VitInference(model=caminho_vitpose, yolo="yolov8s.pt", model_name='b', dataset='wholebody', yolo_size=640, is_video=True, device="cuda")
    
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    is_recording = False
    current_label = HandSeal.DESCONHECIDO
    frames_recorded = 0
    dados_coletados = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # A inferência retorna um DICIONÁRIO {id_pessoa: array_de_pontos}
        keypoints = model.inference(frame)
        frame_desenhado = np.ascontiguousarray(model.draw(show_yolo=False))
        
        # UI Base
        cv2.putText(frame_desenhado, f"Selo: {HandSeal.get_ui_name(current_label) if hasattr(HandSeal, 'get_ui_name') else current_label.value}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        status_color = (0, 0, 255) if is_recording else (0, 255, 0)
        cv2.putText(frame_desenhado, f"Status: {'GRAVANDO...' if is_recording else 'PAUSADO'}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame_desenhado, f"Frames: {frames_recorded}/{FRAMES_PARA_GRAVAR}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Processo de Extração de Dados
        if is_recording:
            # Verifica se keypoints é um dicionário com dados
            if keypoints and isinstance(keypoints, dict):
                # Pega o array de pontos da primeira pessoa detectada (convertendo os valores do dict para lista)
                pessoa_kpts = list(keypoints.values())[0]
                
                # O array do wholebody tem shape (133, 3) -> [x, y, confianca]
                if isinstance(pessoa_kpts, np.ndarray) and pessoa_kpts.shape[0] >= 133:
                    # Extrai as duas mãos (índices 91 a 132 formam 42 pontos)
                    maos = pessoa_kpts[91:133]
                    
                    row_data = [current_label.value]
                    for ponto in maos:
                        x, y = ponto[0], ponto[1]
                        row_data.extend([x, y])
                    
                    dados_coletados.append(row_data)
                    frames_recorded += 1
                    
                    cv2.putText(frame_desenhado, "MAOS DETECTADAS E GRAVANDO", (50, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Salva no CSV e para quando chegar na meta
                    if frames_recorded >= FRAMES_PARA_GRAVAR:
                        df = pd.DataFrame(dados_coletados)
                        df.to_csv(DATASET_FILE, mode='a', header=False, index=False)
                        print(f"[*] {FRAMES_PARA_GRAVAR} frames do selo {current_label.name} salvos com sucesso!")
                        is_recording = False
                        frames_recorded = 0
                        dados_coletados = []
                else:
                    cv2.putText(frame_desenhado, "ESQUELETO INCOMPLETO", (50, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                cv2.putText(frame_desenhado, "MAO PERDIDA - AJUSTE A CAMERA", (50, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow('Coletor ViTPose - Jutsus', frame_desenhado)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            print("\n[PREPARAÇÃO] 5 segundos para se posicionar...")
            for i in range(5, 0, -1):
                temp_frame = frame_desenhado.copy()
                cv2.putText(temp_frame, f"INICIANDO EM: {i}", (w//2 - 150, h//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 4)
                cv2.imshow('Coletor ViTPose - Jutsus', temp_frame)
                cv2.waitKey(1000)
            
            is_recording = True
            frames_recorded = 0
            dados_coletados = []
            print("[GRAVAÇÃO] Começou!")
                
        elif key == ord('n'):
            is_recording = False
            print("\n" + "="*40)
            print("         SELOS DISPONÍVEIS")
            print("="*40)
            for s in HandSeal:
                if s != HandSeal.DESCONHECIDO:
                    # Mostra a formatação caso você tenha um método get_ui_name, senão mostra padrão
                    nome_exibicao = HandSeal.get_ui_name(s) if hasattr(HandSeal, 'get_ui_name') else s.value
                    print(f"- Digite: {s.name:10} | {nome_exibicao}")
            print("="*40)
            novo_selo = input("Digite o nome exato do selo: ").strip().upper()
            try:
                current_label = HandSeal[novo_selo]
                print(f"[*] Selo alterado para: {HandSeal.get_ui_name(current_label) if hasattr(HandSeal, 'get_ui_name') else current_label.name}.")
            except KeyError:
                print("[!] Selo inválido. Tente novamente.")
            print("\n")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()