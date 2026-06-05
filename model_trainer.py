import os
# Impede que o OpenMP tente carregar múltiplas instâncias
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

DATASET_FILE = "selos_dataset_vitpose.csv"
MODEL_FILE = "modelo_jutsus_vitpose.pkl"

def main():
    print("="*50)
    print("TREINADOR DE IA (RANDOM FOREST + VITPOSE)")
    print("="*50)

    if not os.path.exists(DATASET_FILE):
        print(f"[ERRO] Arquivo {DATASET_FILE} não encontrado!")
        return

    df = pd.read_csv(DATASET_FILE)
    if df.empty:
        print("[ERRO] O dataset está vazio.")
        return

    print("\n[*] Distribuição de amostras por selo:")
    print(df['label'].value_counts())
    print("-" * 50)

    # X agora possui 84 colunas espaciais (alta dimensionalidade)
    X = df.drop('label', axis=1) 
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("[*] Treinando a Inteligência Artificial...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n" + "="*50)
    print(f"Precisão (Accuracy) da IA: {accuracy * 100:.2f}%")
    print(classification_report(y_test, y_pred))

    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\n[SUCESSO] Modelo salvo como '{MODEL_FILE}'.")

if __name__ == "__main__":
    main()