import cv2

# Troque o 0 por 1, 2 ou 3 até a sua cara aparecer na tela!
indice_camera = 0

print(f"Tentando abrir a câmera {indice_camera}...")
cap = cv2.VideoCapture(indice_camera, cv2.CAP_DSHOW)

if not cap.isOpened():
    print(f"ERRO: Câmera {indice_camera} não existe ou está bloqueada.")
else:
    print("Câmera conectada! Pressione 'q' para sair.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Erro ao puxar a imagem (Frame vazio/preto).")
        break
    
    cv2.imshow('Buscando a Camera Real', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()