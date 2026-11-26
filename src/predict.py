import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from geopy.distance import geodesic


def predict(model: KMeans, scaler: StandardScaler, lat: float, lng: float) -> dict:
    """
    Dado um ponto (lat, lng), retorna o cluster mais próximo e a distância ao centróide.

    Passos esperados:
        1. Normalizar o ponto com o scaler recebido
        2. Predizer o cluster com o modelo
        3. Recuperar o centróide do cluster (invertendo a normalização)
        4. Calcular a distância geodésica em km entre o ponto e o centróide

    Parâmetros:
        model: modelo KMeans treinado
        scaler: StandardScaler usado no treino (para normalizar o ponto de entrada)
        lat: latitude do ponto a ser classificado
        lng: longitude do ponto a ser classificado

    Retorna:
        Dicionário com as chaves:
        - 'cluster': int — índice do cluster mais próximo
        - 'distance_km': float — distância em km ao centróide (arredondado em 4 casas)
    """
    # 1. Normalizar o ponto (shape (1, 2) exigido pelo scikit-learn)
    point = np.array([[lat, lng]])
    normalized_point = scaler.transform(point)

    # 2. Predizer o cluster mais próximo
    cluster = int(model.predict(normalized_point)[0])

    # 3. Recuperar o centróide e inverter a normalização para (lat, lng) reais
    normalized_centroid = model.cluster_centers_[cluster].reshape(1, -1)
    centroid_lat, centroid_lng = scaler.inverse_transform(normalized_centroid)[0]

    # 4. Calcular a distância geodésica em km (Fórmula de Haversine)
    distance_km = geodesic((lat, lng), (centroid_lat, centroid_lng)).km

    return {
        "cluster": cluster,
        "distance_km": round(distance_km, 4),
    }
