import torch
import time

print("="*55)
print("DIAGNÓSTICO DE ACELERAÇÃO DE HARDWARE (AMD GPU)")
print("="*55)
print(f"Versão do PyTorch instalada: {torch.__version__}")

# --- Teste 1: Rota Nativa ROCm / CUDA ---
# O PyTorch mapeia o ROCm (HIP) da AMD dentro da mesma variável do CUDA.
rocm_disponivel = torch.cuda.is_available()
print(f"\n[1] Suporte Nativo ROCm/CUDA ativado? {rocm_disponivel}")

if rocm_disponivel:
    print(f"    -> Nome da Placa de Vídeo: {torch.cuda.get_device_name(0)}")
    # Mostra qual versão do compilador gráfico está rodando por baixo dos panos
    print(f"    -> Versão base compilada: {torch.version.cuda}")

# --- Teste 2: Rota DirectML (Windows) ---
dml_disponivel = False
try:
    import torch_directml
    dml_disponivel = torch_directml.is_available()
    print(f"\n[2] Suporte DirectML ativado? {dml_disponivel}")
    if dml_disponivel:
        print(f"    -> Dispositivo DML: {torch_directml.device_name(torch_directml.device())}")
except ImportError:
    print("\n[2] Suporte DirectML ativado? Falso (Biblioteca 'torch-directml' não instalada)")

# --- Teste Prático (Força Bruta na GPU) ---
print("\n" + "="*55)
print("TESTE DE ESTRESSE (Multiplicação de Matrizes Gigantes)")
print("="*55)

try:
    # Define quem vai ser o "motor" do cálculo
    if rocm_disponivel:
        device = torch.device("cuda")
        motor = "ROCm"
    elif dml_disponivel:
        device = torch_directml.device()
        motor = "DirectML"
    else:
        device = torch.device("cpu")
        motor = "CPU (Processador comum)"
        print("[!] AVISO: Nenhuma GPU detectada pelo PyTorch. O cálculo vai ser dolorosamente lento.")

    print(f"[*] Alocando memória e enviando dados para a {motor}...")
    
    # Criamos duas matrizes 10.000 x 10.000 diretamente na memória de vídeo
    t_inicio = time.time()
    matriz_a = torch.rand(10000, 10000, device=device)
    matriz_b = torch.rand(10000, 10000, device=device)
    
    print(f"[*] Multiplicando 100 milhões de números...")
    # Isso faria o computador travar por alguns bons segundos na CPU, 
    # mas deve ser instantâneo na sua RX 9060 XT.
    resultado = torch.matmul(matriz_a, matriz_b)
    
    # Força a GPU a sincronizar (garante que o cálculo terminou de verdade)
    if rocm_disponivel:
        torch.cuda.synchronize()
        
    t_fim = time.time()

    print(f"\n[SUCESSO] Operação concluída com perfeição na GPU!")
    print(f"[TEMPO] O cálculo levou apenas {t_fim - t_inicio:.4f} segundos.")

except Exception as e:
    print(f"\n[ERRO CRÍTICO] Falha ao executar o cálculo na GPU.")
    print(f"Detalhes técnicos para debugar: {e}")