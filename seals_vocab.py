import os
# Impede que o OpenMP tente carregar múltiplas instâncias
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from enum import Enum

class HandSeal(str, Enum):
    """
    Dicionário de Selos de Mão (Hand Seals).
    Herda de 'str' e 'Enum' para que possamos comparar diretamente com strings
    e serializar para JSON sem problemas, mantendo a segurança do autocompletar.
    """
    
    # --- Os 12 Selos Básicos (Zodíaco Chinês) ---
    NE = "NE"                 # Rato
    USHI = "USHI"             # Boi
    TORA = "TORA"             # Tigre
    U = "U"                   # Coelho
    TATSU = "TATSU"           # Dragão
    MII = "MII"               # Serpente
    UMA = "UMA"               # Cavalo
    HITSUJI = "HITSUJI"       # Carneiro
    SARU = "SARU"             # Macaco
    TORI = "TORI"             # Pássaro
    INU = "INU"               # Cachorro
    I = "I"                   # Javali

    # --- Selos Especiais / Assinaturas ---
    JUUJI = "JUUJI"           # Selo em Cruz (Clássico do Kage Bunshin)
    CLAPPING = "CLAPPING"     # Mãos batidas/espalmadas (Usado no Chibaku Tensei/Edo Tensei)
    
    # --- Estado de Fallback (Nenhuma mão ou pose confusa) ---
    DESCONHECIDO = "DESCONHECIDO"

    @classmethod
    def get_ui_name(cls, seal_value):
        """
        Retorna um nome amigável para exibir na Interface do Usuário (OpenCV).
        Você passa o valor (ex: HandSeal.TORA) e ele retorna "Tigre (Tora)".
        """
        traducoes = {
            cls.NE: "Rato (Ne)",
            cls.USHI: "Boi (Ushi)",
            cls.TORA: "Tigre (Tora)",
            cls.U: "Coelho (U)",
            cls.TATSU: "Dragão (Tatsu)",
            cls.MII: "Serpente (Mii)",
            cls.UMA: "Cavalo (Uma)",
            cls.HITSUJI: "Carneiro (Hitsuji)",
            cls.SARU: "Macaco (Saru)",
            cls.TORI: "Pássaro (Tori)",
            cls.INU: "Cachorro (Inu)",
            cls.I: "Javali (I)",
            cls.JUUJI: "Cruz (Kage Bunshin)",
            cls.CLAPPING: "Mãos Juntas",
            cls.DESCONHECIDO: "Procurando Selo..."
        }
        # Retorna a tradução ou o próprio valor como fallback
        return traducoes.get(seal_value, "Selo Inválido")

# =====================================================================
# Exemplo de uso (Você pode rodar este arquivo diretamente para testar)
# =====================================================================
if __name__ == "__main__":
    # 1. Segurança ao acessar
    meu_selo_detectado = HandSeal.TORA
    
    # 2. Comparação segura
    if meu_selo_detectado == HandSeal.TORA:
        print(f"Sucesso: Detectado o selo do {HandSeal.get_ui_name(meu_selo_detectado)}!")
    
    # 3. Listando todos os selos possíveis (útil para validar o JSON)
    print("\nLista de todos os selos válidos no sistema:")
    for selo in HandSeal:
        if selo != HandSeal.DESCONHECIDO:
            print(f"- {selo.name} ({HandSeal.get_ui_name(selo)})")