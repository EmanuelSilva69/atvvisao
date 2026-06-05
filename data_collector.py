import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import os

# --- CONFIGURAÇÕES DO DATASET ---
DATASET_FILE = "selos_dataset.csv"

# Inicializa o MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1, # Vamos treinar para 1 mão para simplificar
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

def initialize_csv():
    """Cria o arquivo CSV com os cabeçalhos corretos, caso não exista."""
    if not os.path.exists(DATASET_FILE):
        # Nossos cabeçalhos: Label (Nome do Selo) + 21 landmarks (x, y, z) = 63 colunas
        headers = ['label']
        for i in range(21):
            headers.extend([f'x{i}', f'y{i}', f'z{i}'])
        
        # Cria um DataFrame vazio e salva como CSV
        df = pd.DataFrame(columns=headers)
        df.to_csv(DATASET_FILE, index=False)
        print(f"[*] Arquivo {DATASET_FILE} criado com sucesso!")

def main():
    initialize_csv()
    
    cap = cv2.VideoCapture(0)
    
    # Variáveis de Estado
    is_recording = False
    current_label = "DESCONHECIDO"
    frames_recorded = 0
    
    print("\n" + "="*50)
    print("COLETOR DE DADOS PARA JUTSUS INICIADO")
    print("="*50)
    print("Comandos na janela de vídeo:")
    print(" [N] - Digitar um Novo Nome de Selo (no terminal)")
    print(" [R] - Iniciar/Pausar Gravação dos frames")
    print(" [Q] - Sair do programa")
    print("="*50 + "\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = hands.process(rgb_frame)
        
        # UI Básica no frame
        cv2.putText(frame, f"Selo Atual: {current_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        status_color = (0, 0, 255) if is_recording else (0, 255, 0)
        status_text = "GRAVANDO..." if is_recording else "PAUSADO"
        cv2.putText(frame, f"Status: {status_text}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, f"Frames Salvos: {frames_recorded}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Se estiver gravando, extrai os dados e salva no CSV
                if is_recording:
                    # Extrai as coordenadas X, Y, Z de todos os 21 pontos (63 valores)
                    row_data = [current_label]
                    for landmark in hand_landmarks.landmark:
                        row_data.extend([landmark.x, landmark.y, landmark.z])
                    
                    # Salva (append) a linha no arquivo CSV
                    with open(DATASET_FILE, 'a') as f:
                        # Converte a lista para string separada por vírgulas
                        row_string = ",".join([str(item) for item in row_data])
                        f.write(row_string + "\n")
                    
                    frames_recorded += 1

        cv2.imshow('Coletor de Dados - Jutsus', frame)
        
        # Captura de Teclas
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            # Alterna entre gravando e pausado
            if current_label == "DESCONHECIDO":
                print("[!] Atenção: Você precisa definir um nome de selo antes de gravar! Pressione 'n'.")
            else:
                is_recording = not is_recording
                if is_recording:
                    print(f"[*] Gravação INICIADA para o selo: {current_label}")
                else:
                    print(f"[*] Gravação PAUSADA. Total salvo nesta sessão: {frames_recorded} frames.")
                    frames_recorded = 0 # Reseta o contador visual
                    
        elif key == ord('n'):
            # Pausa tudo e pede entrada pelo terminal
            is_recording = False
            cv2.putText(frame, "OLHE O TERMINAL", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            cv2.imshow('Coletor de Dados - Jutsus', frame)
            cv2.waitKey(1) # Atualiza a tela
            
            print("\n" + "-"*30)
            novo_selo = input("Digite o nome do selo EXATAMENTE como no seals_vocab.py (ex: TORA, NE, SARU): ").strip().upper()
            if novo_selo:
                current_label = novo_selo
                frames_recorded = 0
                print(f"[*] Selo alterado para: {current_label}. Pressione 'R' no vídeo para começar a gravar.")
            print("-"*30 + "\n")

    cap.release()
    cv2.destroyAllWindows()
    print("[*] Programa encerrado de forma segura.")

if __name__ == "__main__":
    main()