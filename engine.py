import os
# Impede que o OpenMP tente carregar múltiplas instâncias
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
import time
import pickle
import warnings # <-- NOVO IMPORT
from collections import deque
from huggingface_hub import hf_hub_download
from easy_ViTPose import VitInference
from ultralytics import YOLO

from seals_vocab import HandSeal
from db_manager import DatabaseManager

# <-- NOVA LINHA PARA SILENCIAR O SPAM -->
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from seals_vocab import HandSeal
from db_manager import DatabaseManager

class HandSealDetector:
    """Responsável por processar a imagem com ViTPose e classificar com Random Forest"""
    def __init__(self):
        print("[*] Carregando Engine SOTA na GPU...")
        caminho_vitpose = hf_hub_download(repo_id="JunkyByte/easy_ViTPose", filename="torch/wholebody/vitpose-b-wholebody.pth")
        YOLO("yolov8s.pt") 
        
        self.pose_estimator = VitInference(
            model=caminho_vitpose,
            yolo="yolov8s.pt",
            model_name='b',
            dataset='wholebody',
            yolo_size=320,
            is_video=True,
            device="cuda"
        )
        
        try:
            with open("modelo_jutsus_vitpose.pkl", 'rb') as f:
                self.ml_model = pickle.load(f)
            print("[*] Modelo de IA (Random Forest) carregado com sucesso!")
        except FileNotFoundError:
            print("[!] ERRO: modelo_jutsus_vitpose.pkl não encontrado.")
            self.ml_model = None

    def process_frame(self, frame):
        # O ViTPose retorna os keypoints (esqueleto) em formato de dicionário
        return self.pose_estimator.inference(frame)

    def draw_skeleton(self):
        # Usa o renderizador otimizado do easy_ViTPose
        img = self.pose_estimator.draw(show_yolo=False)
        return np.ascontiguousarray(img)

    def classify_seal(self, keypoints):
        """Extrai os pontos espaciais e alimenta a Inteligência Artificial"""
        if not self.ml_model or not keypoints or not isinstance(keypoints, dict):
            return HandSeal.DESCONHECIDO, None

        # Extrai a matriz da primeira pessoa detectada ignorando a chave (ID)
        pessoa_kpts = list(keypoints.values())[0]
        
        # Blindagem: Garante que a IA detectou o corpo inteiro antes de extrair as mãos
        if not isinstance(pessoa_kpts, np.ndarray) or pessoa_kpts.shape[0] < 133:
            return HandSeal.DESCONHECIDO, None

        maos = pessoa_kpts[91:133] # Filtra apenas as mãos
        
        # Ponto central para renderizar a UI (usamos o pulso direito - índice 21 local)
        x_c, y_c, _ = maos[21]
        hand_center = (int(x_c), int(y_c))
        
        row_data = []
        for ponto in maos:
            x, y, _ = ponto # Ignoramos a confiança
            row_data.extend([x, y])
        
        # ==========================================
        # NOVO: FILTRO DE CONFIANÇA (ANTI-OVERFLOW)
        # ==========================================
        probabilidades = self.ml_model.predict_proba([row_data])[0]
        confianca_maxima = np.max(probabilidades)
        LIMITE_CONFIANCA = 0.75 # A IA precisa ter 75% de certeza
        
        if confianca_maxima < LIMITE_CONFIANCA:
            return HandSeal.DESCONHECIDO, hand_center
            
        previsao = self.ml_model.classes_[np.argmax(probabilidades)]
        
        try:
            # Garante compatibilidade seja o modelo retornando o nome (str) ou o valor numérico
            if isinstance(previsao, str):
                return HandSeal[previsao.upper()], hand_center
            else:
                return HandSeal(previsao), hand_center
        except (KeyError, ValueError):
            return HandSeal.DESCONHECIDO, hand_center

class JutsuEngine:
    """Gerencia a Máquina de Estados e os combos"""
    def __init__(self):
        self.buffer = deque(maxlen=7) 
        self.last_seal = None
        self.last_detect_time = 0
        self.cooldown = 3.0 # <-- DELAY DE 3 SEGUNDOS AQUI (mude para 4.0 se preferir)
        
        # O DatabaseManager deve retornar um dict simples carregado do JSON
        self.jutsus = DatabaseManager.load_jutsus("jutsu_db.json") if hasattr(DatabaseManager, 'load_jutsus') else {}
        self.active_jutsu_data = None
        self.jutsu_trigger_time = 0

    def update_buffer(self, current_seal):
        # Se for DESCONHECIDO, ignora
        if not current_seal or current_seal == HandSeal.DESCONHECIDO: 
            return None

        current_time = time.time()
        
        # ========================================================
        # TRAVA ABSOLUTA: Ignora tudo durante os 3 segundos
        # ========================================================
        if (current_time - self.last_detect_time) < self.cooldown:
            return None

        # Se o delay já passou, adiciona o selo na lista!
        self.buffer.append(current_seal)
        self.last_seal = current_seal
        self.last_detect_time = current_time
        return self.check_combos()

    def check_combos(self):
        # Pega os nomes dos selos no buffer como uma lista. Ex: ['INU', 'I', 'TORA']
        buffer_names = [seal.name for seal in self.buffer]
        
        for length in range(1, len(self.buffer) + 1):
            sub_seq_names = buffer_names[-length:] 
            for nome_original, dados_jutsu in self.jutsus.items():
                if dados_jutsu.get("sequencia") == sub_seq_names:
                    self.active_jutsu_data = dados_jutsu
                    self.active_jutsu_data["nome_original"] = nome_original
                    self.jutsu_trigger_time = time.time()
                    self.buffer.clear() 
                    return self.active_jutsu_data
        return None

class VisualFX:
    @staticmethod
    def draw_ui(frame, fps, current_seal, buffer, engine_ref):
        cv2.putText(frame, f"FPS: {fps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        seal_display_name = HandSeal.get_ui_name(current_seal) if current_seal and hasattr(HandSeal, 'get_ui_name') else (current_seal.name if current_seal else 'Nenhuma mao')
        cv2.putText(frame, f"Selo Atual: {seal_display_name}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        buffer_str = " -> ".join([(HandSeal.get_ui_name(s) if hasattr(HandSeal, 'get_ui_name') else s.name) for s in buffer])
        cv2.putText(frame, f"Seq: [ {buffer_str} ]", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Desenha o aviso de Delay se estiver ativo
        tempo_passado = time.time() - engine_ref.last_detect_time
        if tempo_passado < engine_ref.cooldown:
            tempo_restante = engine_ref.cooldown - tempo_passado
            cv2.putText(frame, f"AGUARDE... ({tempo_restante:.1f}s)", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "PRONTO PARA O PROXIMO SELO!", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    @staticmethod
    def play_animation(frame, jutsu_data, center_point):
        h, w, _ = frame.shape
        
        # Forçamos a conversão para string (str) para o OpenCV não reclamar
        nome_amigavel = str(jutsu_data.get("nome_amigavel", "JUTSU DESCONHECIDO"))
        nome_original = str(jutsu_data.get("nome_original", ""))
        
        # Forçamos as cores a serem inteiros nativos do Python
        cor_rgb = tuple(int(c) for c in jutsu_data.get("cor_rgb", [255, 255, 255])) 
        
        cv2.putText(frame, "JUTSU ATIVADO!", (w//2 - 200, h//2 - 30), cv2.FONT_HERSHEY_COMPLEX, 1.5, (0, 0, 255), 4)
        cv2.putText(frame, nome_original, (w//2 - 200, h//2 + 30), cv2.FONT_HERSHEY_COMPLEX, 1.2, cor_rgb, 3)
        cv2.putText(frame, f"({nome_amigavel})", (w//2 - 200, h//2 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        if center_point:
            # Garantimos que as coordenadas X e Y do círculo sejam inteiros
            center_x, center_y = int(center_point[0]), int(center_point[1])
            cv2.circle(frame, (center_x, center_y), 100, cor_rgb, -1) 
            cv2.circle(frame, (center_x, center_y), 120, (255, 255, 255), 5)
def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    detector = HandSealDetector()
    engine = JutsuEngine()
    fx = VisualFX()
    
    p_time = 0
    is_analyzing = False # Controle de estado do sistema

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # 1. Inferência da Arquitetura (Sempre roda para mostrar o esqueleto)
        keypoints = detector.process_frame(frame)
        frame_desenhado = detector.draw_skeleton()
        
        c_time = time.time()
        fps = int(1 / (c_time - p_time)) if (c_time - p_time) > 0 else 0
        p_time = c_time
        
        # 2. Máquina de Estados
        if is_analyzing:
            # Classificação e Atualização
            current_seal, hand_center = detector.classify_seal(keypoints)
            engine.update_buffer(current_seal)
            
            # Interface e Efeitos
            fx.draw_ui(frame_desenhado, fps, current_seal, list(engine.buffer), engine)
            
            if engine.active_jutsu_data:
                tempo_max = engine.active_jutsu_data.get("tempo_animacao_segundos", 3.0)
                if (time.time() - engine.jutsu_trigger_time) < tempo_max:
                    target_point = hand_center if hand_center else (w//2, h//2)
                    fx.play_animation(frame_desenhado, engine.active_jutsu_data, target_point)
                else:
                    engine.active_jutsu_data = None 
        else:
            # Tela de Espera
            cv2.putText(frame_desenhado, f"FPS: {fps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame_desenhado, "APERTE 'R' PARA INICIAR O TESTE", (w//2 - 300, h//2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

        cv2.imshow('Naruto Jutsu Engine - ViTPose Edition', frame_desenhado)
        
        # 3. Controles
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r') and not is_analyzing:
            print("\n[PREPARAÇÃO] 5 segundos para o início da análise...")
            # Contagem regressiva na tela
            for i in range(5, 0, -1):
                temp_frame = frame_desenhado.copy()
                cv2.putText(temp_frame, f"INICIANDO EM: {i}", (w//2 - 150, h//2 + 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
                cv2.imshow('Naruto Jutsu Engine - ViTPose Edition', temp_frame)
                cv2.waitKey(1000)
            
            is_analyzing = True
            engine.buffer.clear()
            print("[*] Análise Iniciada!")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()