import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Importar los datos desde el archivo CSV correcto
df = pd.read_csv('medical_examination.csv')

# 2. Agregar la columna 'overweight' calculando el IMC (BMI)
# Peso en kg dividido por el cuadrado de la altura en metros (cm / 100)
df['overweight'] = (df['weight'] / ((df['height'] / 100) ** 2) > 25).astype(int)

# 3. Normalizar datos: 0 para valor 1 (bueno) y 1 para valores mayores a 1 (malo)
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)

# 4. Función para dibujar el Gráfico Categórico
def draw_cat_plot():
    # 5. Crear el DataFrame en formato largo usando pd.melt
    df_cat = pd.melt(df, id_vars=['cardio'], value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight'])

    # 6. Agrupar y renombrar columnas para que sns.catplot funcione correctamente
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total')
    
    # 7. Crear el gráfico de barras usando seaborn
    chart = sns.catplot(
        x='variable', 
        y='total', 
        hue='value', 
        col='cardio', 
        data=df_cat, 
        kind='bar'
    )

    # 8. Guardar la figura en la variable fig
    fig = chart.fig

    # 9. Guardar la imagen en el directorio
    fig.savefig('catplot.png')
    return fig


# 10. Función para dibujar el Mapa de Calor
def draw_heat_map():
    # 11. Limpiar datos incorrectos filtrando por presión y percentiles de altura/peso
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12. Matriz de correlación
    corr = df_heat.corr()

    # 13. Máscara para ocultar el triángulo superior repetido
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14. Configurar el lienzo de matplotlib
    fig, ax = plt.subplots(figsize=(12, 12))

    # 15. Dibujar el mapa de calor final
    sns.heatmap(
        corr, 
        mask=mask, 
        annot=True, 
        fmt=".1f", 
        cmap='coolwarm', 
        vmax=0.3, 
        vmin=-0.1, 
        center=0, 
        square=True, 
        linewidths=.5, 
        cbar_kws={"shrink": .5}
    )

    # 16. Guardar la imagen en el directorio
    fig.savefig('heatmap.png')
    return fig