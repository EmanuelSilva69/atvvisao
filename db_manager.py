import os
# Impede que o OpenMP tente carregar múltiplas instâncias
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import json

class DatabaseManager:
    @staticmethod
    def load_jutsus(filepath="jutsu_db.json"):
        """
        Lê o JSON e retorna um dicionário otimizado para o sistema de visão.
        A chave será a tupla da sequência, e o valor será o dicionário com os dados do jutsu.
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as file:
                raw_data = json.load(file)
            
            engine_db = {}
            for jutsu_name, jutsu_info in raw_data.items():
                # Converte a lista do JSON em uma Tupla (necessário para ser chave de dicionário no Python)
                sequencia_tupla = tuple(jutsu_info["sequencia"])
                
                # Adiciona o nome original aos dados
                jutsu_info["nome_original"] = jutsu_name
                
                # Mapeia a Tupla para os dados do Jutsu
                engine_db[sequencia_tupla] = jutsu_info
                
            return engine_db
            
        except FileNotFoundError:
            print(f"Erro: O arquivo {filepath} não foi encontrado.")
            return {}
        except json.JSONDecodeError:
            print(f"Erro: O arquivo {filepath} contém um JSON inválido.")
            return {}

# --- Como testar se funcionou ---
if __name__ == "__main__":
    banco = DatabaseManager.load_jutsus()
    print("Banco de Jutsus carregado com sucesso!\n")
    for seq, dados in banco.items():
        print(f"Sequência: {seq} -> {dados['nome_original']} (Elemento: {dados['elemento']})")