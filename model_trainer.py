import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# --- CONFIGURAÇÕES ---
DATASET_FILE = "selos_dataset.csv"
MODEL_FILE = "modelo_jutsus.pkl"

def main():
    print("="*50)
    print("TREINADOR DE IA PARA JUTSUS INICIADO")
    print("="*50)

    # 1. Verifica se o dataset existe
    if not os.path.exists(DATASET_FILE):
        print(f"[ERRO] Arquivo {DATASET_FILE} não encontrado!")
        print("Rode o 'data_collector.py' primeiro para gravar seus selos.")
        return

    # 2. Carrega os dados
    print("[*] Carregando o dataset...")
    df = pd.DataFrame()
    try:
        df = pd.read_csv(DATASET_FILE)
    except Exception as e:
        print(f"[ERRO] Falha ao ler o CSV: {e}")
        return

    if df.empty:
        print("[ERRO] O dataset está vazio. Grave alguns dados primeiro.")
        return

    # Conta quantas amostras temos de cada selo
    print("\n[*] Distribuição de amostras por selo:")
    print(df['label'].value_counts())
    print("-" * 50)

    # 3. Separa o que é Pergunta (Features - Coordenadas) do que é Resposta (Label - Nome do Selo)
    X = df.drop('label', axis=1) # Todas as 63 colunas de coordenadas (x, y, z)
    y = df['label']              # Apenas a coluna com o nome do selo

    # 4. Divide os dados: 80% para a IA aprender, 20% para a gente testar se ela aprendeu mesmo
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. Cria e Treina o Modelo (Random Forest)
    print("\n[*] Treinando a Inteligência Artificial (Random Forest)...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 6. Testa o modelo com os dados que ele nunca viu (os 20% separados)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n" + "="*50)
    print(f"RESULTADO DO TREINAMENTO")
    print("="*50)
    print(f"Precisão (Accuracy) da IA: {accuracy * 100:.2f}%")
    print("\nRelatório Detalhado:")
    print(classification_report(y_test, y_pred))

    # 7. Salva o "Cérebro" da IA em um arquivo
    print("\n[*] Salvando o modelo treinado...")
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"[SUCESSO] Modelo salvo como '{MODEL_FILE}'.")
    print("Seu engine.py agora já pode carregar essa IA!")
    print("="*50)

if __name__ == "__main__":
    main()