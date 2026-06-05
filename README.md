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

```

**2. Instale as dependências**
O arquivo `requirements.txt` contém todas as bibliotecas necessárias.

```bash
pip install -r requirements.txt

```

---

## 🚀 Como Jogar / Executar (Modo Usuário)

Como o modelo `.pkl` já está treinado e incluído nos arquivos, você pode pular a coleta de dados e ir direto para a ação!

**Execute o motor principal:**

```bash
python engine.py

```

* **Iniciando:** A tela abrirá mostrando o seu esqueleto. Pressione a tecla **R** no teclado para iniciar a análise. Haverá uma contagem regressiva de 5 segundos.
* **Fazendo Selos:** Faça um selo para a câmera. O sistema registrará e aplicará um cooldown (espera) de 3 segundos. Use esse tempo para montar o próximo selo da sequência!
* **Ativando o Jutsu:** Complete a sequência exata. Por exemplo, para o Henge no Jutsu (Transformação), faça:
*Cachorro (INU) ➔ (Aguarde 3s) ➔ Javali (I) ➔ (Aguarde 3s) ➔ Tigre (TORA).*
* **Sair:** Pressione **Q** para fechar a janela.

---

## 🛠️ Como Treinar Novos Selos (Modo Desenvolvedor)

Se você quiser adicionar selos novos (ou melhorar os antigos), siga este fluxo:

### Passo 1: Coleta de Dados

Execute o coletor de dados:

```bash
python data_collector.py

```

* Pressione **N** para escolher um selo da lista (ex: TATSU para Dragão).
* Pressione **R** para começar a gravar. Serão coletados 100 frames. Faça pequenas variações de ângulo durante a gravação para a IA ficar mais robusta.
* *Dica Anti-Ruído:* Grave a classe DESCONHECIDO fazendo movimentos aleatórios com as mãos para ensinar a IA a ignorar poses falsas.

### Passo 2: Treinamento da IA

Com os novos dados salvos no CSV, treine a IA novamente:

```bash
python model_trainer.py

```

Isso lerá o arquivo `selos_dataset_vitpose.csv` e sobrescreverá o `modelo_jutsus_vitpose.pkl` com os dados mais recentes, exibindo a taxa de precisão (Accuracy) no terminal.

### Passo 3: Criando o Jutsu

Abra o arquivo `jutsu_db.json` e adicione o seu novo jutsu seguindo a formatação. O `engine.py` vai ler as alterações automaticamente na próxima execução!

---

## ⚠️ Avisos e Troubleshooting

* **HF Hub Warning:** Você pode ver um aviso no terminal dizendo `"You are sending unauthenticated requests to the HF Hub"`. Isso é normal do easy_ViTPose e não impede o funcionamento do programa.
* **Mão Perdida:** Se o sistema reclamar que a mão foi perdida, certifique-se de que a câmera está pegando os contornos dos seus ombros. O ViTPose precisa ver a parte superior do tronco para estimar as mãos com precisão.
* **OpenCV Error:** Se houver erros visuais com fontes (`cv2.error`), o sistema já foi blindado para converter parâmetros RGB e de texto para formatos nativos do Python via VisualFX.

