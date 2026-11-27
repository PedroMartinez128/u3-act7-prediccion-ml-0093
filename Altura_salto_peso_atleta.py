# =====================================================
# EJEMPLO 1: Predicción de ALTURA DE UN SALTO a partir del PESO DEL ATLETA
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
print("Pedro Martinez NC.0093")
# 2️⃣ CREAR LOS DATOS (simulamos 20 atletas)
# Peso del atleta en kg (entre 55 y 95 kg)
np.random.seed(42)  # Para que los resultados sean siempre iguales
pesos = np.random.uniform(55.0, 95.0, 20)

# Altura del salto en cm generada con una fórmula + ruido realista
# Fórmula base: salto ≈ 75 - 0.5*(peso - 55) (a mayor peso, menor altura de salto)
saltos = 75 - 0.5 * (pesos - 55) + np.random.normal(0, 2.5, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Peso_atleta_kg': pesos,
    'Altura_salto_cm': saltos
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (peso del atleta), y = salida (altura del salto)
X = datos[['Peso_atleta_kg']]   # debe ser matriz (con doble corchete)
y = datos['Altura_salto_cm']    # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Altura_salto = {modelo.intercept_:.2f} + ({modelo.coef_[0]:.2f} * Peso_atleta)")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevo_peso = np.array([[75.0]])  # atleta de 75 kg
salto_predicho = modelo.predict(nuevo_peso)
print(f"\n🏃 Para un atleta de 75.0 kg, la altura de salto predicha es: {salto_predicho[0]:.2f} cm")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Peso_atleta_kg'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Peso_atleta_kg'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(55, 95, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(75.0, salto_predicho, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title('🏅 NC.0093 - Predicción de Altura de un Salto a partir del Peso del Atleta  NC.0093 🏅', fontsize=14, fontweight='bold')
plt.xlabel('Peso del atleta (kg)')
plt.ylabel('Altura de un salto (cm)')
plt.legend()
plt.tight_layout()
plt.show()
print("Pedro Martinez NC.0093")