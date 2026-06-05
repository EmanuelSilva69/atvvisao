import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

# Importações dos nossos módulos personalizados
from seals_vocab import HandSeal
from db_manager import DatabaseManager

# ==============================================================================
# FUNDAMENTAÇÃO TEÓRICA E DOCUMENTAÇÃO DA ARQUITETURA
# ==============================================================================
"""
ARQUITETURA DO SISTEMA: MOTOR DE JUTSUS INTEGRADO

Esta é a versão de produção do motor, integrada ao banco de dados externo (JSON)
e ao vocabulário tipado (Enum). 

Vantagens desta atualização:
1. Desacoplamento de Dados: Nenhuma sequência ou nome de jutsu está hardcoded aqui.
2. Tipagem Segura: O uso do HandSeal(Enum) garante que erros de digitação não 
   quebrem o Sequence Matching.
3. UI Dinâmica: As cores, tempos de duração e nomes da interface são injetados 
   em tempo de execução pelo JSON.
"""
# ==============================================================================
""" versão antiga do HandSealDetector, mantida para referência e comparação
class HandSealDetector:
    """Responsável por processar a mão e classificar o selo atual usando Enums."""
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.hands.process(rgb_frame)

    def classify_seal(self, hand_landmarks):
        """
        Classificador Heurístico Simples adaptado para leitura de uma única mão.
        Retorna o objeto HandSeal.
        """
        fingers_up = []
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]

        for tip, pip in zip(tips, pips):
            if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
        
        # Mapeamento Heurístico
        if fingers_up == [1, 1, 1, 1]: return HandSeal.SARU
        if fingers_up == [0, 0, 0, 0]: return HandSeal.I
        if fingers_up == [1, 1, 0, 0]: return HandSeal.TORA
        if fingers_up == [1, 0, 0, 1]: return HandSeal.UMA
        if fingers_up == [1, 0, 0, 0]: return HandSeal.USHI
        if fingers_up == [0, 0, 0, 1]: return HandSeal.U
        if fingers_up == [0, 1, 1, 0]: return HandSeal.NE
        if fingers_up == [1, 1, 1, 0]: return HandSeal.JUUJI
        
        return HandSeal.DESCONHECIDO
"""
class HandSealDetector:
    """Responsável por processar a mão e classificar o selo atual usando IA."""
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Carrega o modelo de Machine Learning
        try:
            with open("modelo_jutsus.pkl", 'rb') as f:
                self.model = pickle.load(f)
        except FileNotFoundError:
            print("[!] ERRO CRÍTICO: modelo_jutsus.pkl não encontrado. Rode o model_trainer.py primeiro!")
            self.model = None

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.hands.process(rgb_frame)

    def classify_seal(self, hand_landmarks):
        """Usa a IA treinada (Random Forest) para classificar a mão"""
        if not self.model:
            return HandSeal.DESCONHECIDO

        # Extrai os 63 pontos (x,y,z) da mão
        row_data = []
        for landmark in hand_landmarks.landmark:
            row_data.extend([landmark.x, landmark.y, landmark.z])
        
        # Pede para a IA prever qual é o selo
        previsao = self.model.predict([row_data])[0]
        
        # Converte a string de volta para o Enum
        try:
            return HandSeal[previsao]
        except KeyError:
            return HandSeal.DESCONHECIDO
class JutsuEngine:
    """Gerencia a Máquina de Estados, consome o JSON e testa os combos."""
    def __init__(self):
        # Aumentado para 7 para permitir jutsus longos como Invocação
        self.buffer = deque(maxlen=7) 
        self.last_seal = None
        self.last_detect_time = 0
        self.cooldown = 0.8 # Reduzido ligeiramente para fluidez nos selos
        
        # Carrega o banco de dados dinamicamente!
        self.jutsus = DatabaseManager.load_jutsus("jutsu_db.json")
        if not self.jutsus:
            print("[!] AVISO CRÍTICO: Banco de Jutsus não carregado ou vazio.")
        
        self.active_jutsu_data = None
        self.jutsu_trigger_time = 0

    def update_buffer(self, current_seal):
        # Ignora se não há mão ou se o selo é "Desconhecido"
        if not current_seal or current_seal == HandSeal.DESCONHECIDO: 
            return None

        current_time = time.time()
        
        # Debounce: Só adiciona se for diferente ou passou o tempo
        if current_seal != self.last_seal or (current_time - self.last_detect_time) > self.cooldown:
            self.buffer.append(current_seal)
            self.last_seal = current_seal
            self.last_detect_time = current_time
            return self.check_combos()
        return None

    def check_combos(self):
        """Verifica se a sequência atual do buffer bate com algum jutsu no JSON."""
        # Extrai os valores em string (ex: "TORA") dos objetos Enum no buffer
        buffer_tuple = tuple(seal.value for seal in self.buffer)
        
        for length in range(1, len(buffer_tuple) + 1):
            sub_seq = buffer_tuple[-length:] 
            if sub_seq in self.jutsus:
                # Armazena todo o dicionário do Jutsu (nome, cor, tempo, etc)
                self.active_jutsu_data = self.jutsus[sub_seq]
                self.jutsu_trigger_time = time.time()
                self.buffer.clear() 
                return self.active_jutsu_data
        return None

class VisualFX:
    """Gerencia renderização adaptada ao banco de dados dinâmico."""
    @staticmethod
    def draw_ui(frame, fps, current_seal, buffer):
        # Texto principal
        cv2.putText(frame, f"FPS: {fps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Traduz o Enum atual para a interface do usuário
        seal_display_name = HandSeal.get_ui_name(current_seal) if current_seal else 'Nenhuma mao'
        cv2.putText(frame, f"Selo Atual: {seal_display_name}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        # Desenha o Buffer traduzindo cada Enum
        buffer_str = " -> ".join([HandSeal.get_ui_name(s) for s in buffer])
        cv2.putText(frame, f"Seq: [ {buffer_str} ]", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    @staticmethod
    def play_animation(frame, jutsu_data, center_point):
        """Usa os dados do JSON para renderizar a interface correta."""
        h, w, _ = frame.shape
        
        # Extrai dados do JSON
        nome_amigavel = jutsu_data.get("nome_amigavel", "JUTSU DESCONHECIDO")
        nome_original = jutsu_data.get("nome_original", "")
        # Converte lista [B, G, R] do JSON em tupla exigida pelo OpenCV
        cor_rgb = tuple(jutsu_data.get("cor_rgb", [255, 255, 255])) 
        
        cv2.putText(frame, "JUTSU ATIVADO!", (w//2 - 200, h//2 - 30), cv2.FONT_HERSHEY_COMPLEX, 1.5, (0, 0, 255), 4)
        cv2.putText(frame, nome_original, (w//2 - 200, h//2 + 30), cv2.FONT_HERSHEY_COMPLEX, 1.2, cor_rgb, 3)
        cv2.putText(frame, f"({nome_amigavel})", (w//2 - 200, h//2 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        if center_point:
            cv2.circle(frame, center_point, 100, cor_rgb, -1) # Círculo com cor do JSON
            cv2.circle(frame, center_point, 120, (255, 255, 255), 5) # Aura

# ==============================================================================
# LOOP PRINCIPAL (MAIN)
# ==============================================================================
def main():
    cap = cv2.VideoCapture(0)
    
    detector = HandSealDetector()
    engine = JutsuEngine()
    fx = VisualFX()
    
    p_time = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        results = detector.process_frame(frame)
        current_seal = None
        hand_center = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                detector.mp_draw.draw_landmarks(frame, hand_landmarks, detector.mp_hands.HAND_CONNECTIONS)
                
                # Classifica o selo retornando um objeto Enum Segura
                current_seal = detector.classify_seal(hand_landmarks)
                
                cx = int(hand_landmarks.landmark[9].x * w)
                cy = int(hand_landmarks.landmark[9].y * h)
                hand_center = (cx, cy)
        
        # Atualiza a Máquina de Estados (Ignora DESCONHECIDO e Lida com o JSON)
        engine.update_buffer(current_seal)
        
        c_time = time.time()
        fps = int(1 / (c_time - p_time)) if (c_time - p_time) > 0 else 0
        p_time = c_time
        
        # Renderiza UI passando a lista real do buffer
        fx.draw_ui(frame, fps, current_seal, list(engine.buffer))
        
        # Gerenciador de Animações lendo o timer dinâmico do JSON
        if engine.active_jutsu_data:
            tempo_max = engine.active_jutsu_data.get("tempo_animacao_segundos", 3.0)
            
            if (time.time() - engine.jutsu_trigger_time) < tempo_max:
                target_point = hand_center if hand_center else (w//2, h//2)
                # Passamos o dicionário inteiro do jutsu para a função de renderização
                fx.play_animation(frame, engine.active_jutsu_data, target_point)
            else:
                engine.active_jutsu_data = None # Reseta após o tempo esgotar
        
        cv2.imshow('Naruto Jutsu Engine', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()