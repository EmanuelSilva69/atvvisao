# 🥷 Naruto Jutsu Engine (ViTPose Edition)

Um sistema interativo de Visão Computacional e Machine Learning que detecta selos de mão reais pela webcam e ativa Jutsus baseados no universo de Naruto. 

O projeto utiliza **YOLOv8** e **ViTPose** para rastreamento de esqueleto (Wholebody Keypoints) e um modelo **Random Forest** (Scikit-learn) para classificar os selos das mãos com alta precisão e filtro de ruído.

---

## 📁 Estrutura do Projeto

* `engine.py`: O script principal (Motor de Inferência). Captura a webcam, detecta os selos em tempo real, gerencia a fila de combinações e exibe as animações.
* `data_collector.py`: Ferramenta para gravar novos selos. Extrai as coordenadas 2D das mãos usando ViTPose e salva em um arquivo CSV.
* `model_trainer.py`: Script que lê o CSV gravado e treina a Inteligência Artificial (Random Forest), gerando o arquivo `.pkl`.
* `jutsu_db.json`: Banco de dados configurável contendo as sequências de selos, cores e tempos de animação para cada Jutsu.
* `seals_vocab.py`: Dicionário padronizado (Enum) contendo os nomes dos selos em Japonês e Português.
* `db_manager.py`: Utilitário para ler o banco de dados JSON de forma segura.
* `selos_dataset_vitpose.csv`: Seu banco de dados bruto com as posições das mãos (features).
* `modelo_jutsus_vitpose.pkl`: O cérebro da IA já treinado e pronto para uso.

---

## ⚙️ Pré-requisitos e Instalação

Recomenda-se rodar este projeto em um ambiente virtual (como Conda ou Venv) rodando **Python 3.8 a 3.11**. Uma placa de vídeo NVIDIA (CUDA) ou AMD é recomendada para processamento fluido em tempo real.

**1. Clone o repositório e ative seu ambiente virtual**
*(Exemplo assumindo o ambiente `naruto_env`)*
```bash
conda activate naruto_env
