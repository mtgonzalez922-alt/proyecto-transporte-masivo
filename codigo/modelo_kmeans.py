
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

os.makedirs("resultados", exist_ok=True)

df = pd.read_csv("datos/transporte_masivo.csv")

print("DATOS DEL TRANSPORTE MASIVO")
print(df.head())

X = df[[
    "pasajeros_hora",
    "tiempo_espera",
    "buses_hora",
    "congestion"
]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

modelo = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["grupo"] = modelo.fit_predict(X_scaled)

print("\nAGRUPAMIENTO DE ESTACIONES")
print(df[["estacion", "grupo"]])

score = silhouette_score(X_scaled, df["grupo"])

print("\nRESULTADO DE EVALUACION")
print("Coeficiente Silhouette:", round(score, 4))

plt.figure(figsize=(10, 6))

plt.scatter(
    df["pasajeros_hora"],
    df["tiempo_espera"],
    c=df["grupo"],
    cmap="viridis",
    s=100
)

plt.xlabel("Pasajeros por hora")
plt.ylabel("Tiempo de espera (minutos)")
plt.title("Agrupamiento de estaciones - K-Means")

plt.colorbar(label="Grupo")
plt.grid(alpha=0.3)

plt.savefig("resultados/resultados_kmeans.png")
plt.show()

df.to_csv(
    "resultados/estaciones_agrupadas.csv",
    index=False
)

print("\nProceso terminado correctamente.")
