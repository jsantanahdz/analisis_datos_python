# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 13:13:41 2026

@author: Jorge Santana
"""


import pandas as pd

df_original = pd.read_csv("D:\Cursos\Análisis Datos Python\Proyecto Final\dataset_banco_actualizado.csv")
df = None

# ==========================================
# LIMPIEZA DE DATOS
# ==========================================

def limpiar_bd(df_original):
    
    # Limpieza de texto
    columnas_texto = ["nombre_cliente", "segmento_bancario", "genero", "ciudad", "ocupacion"]
    
    for col in columnas_texto:
        if col in df_original.columns:
            df_original[col] = (
                df_original[col]
                .fillna("Desconocido")
                .astype(str)
                .str.strip()
                .str.capitalize()
            )   
  
    # Limpieza númerica    
    columnas_num = ["edad","ingreso_mensual", "antiguedad_cliente_anios", "saldo_promedio", "num_productos", "score_crediticio"]
    
    for col in columnas_num:
        if col in df_original.columns:
            df_original[col] = pd.to_numeric(df_original[col], errors='coerce')
            df_original[col] = df_original[col].fillna(df_original[col].median())
    

    # Limpieza binaria    
    if "tiene_credito" in df_original.columns:
        df_original["tiene_credito"] = (
            df_original["tiene_credito"]
            .fillna("No")
            .astype(str)
            .str.strip()
            .str.capitalize()
        )
    
    # Eliminar duplicados    
    df_original = df_original.drop_duplicates()
    
   
    print("- Valores nulos tratados")
    print("- Tipos de datos corregidos")
    print("- Texto estandarizado")
    print("- Duplicados eliminados")
    print("\nLimpieza y carga de datos completa")   
    
    return df_original 

df = limpiar_bd(df_original)
#print(df.head())

# ==========================================
# MATRIZ DE CORRELACIÓN, PAIRPLOT, GRÁFICAS DE DISPERSIÓN Y MEDIAS DE LOCACIÓN
# ==========================================

def matriz_correlacion(df):
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Seleccionar solo variables numéricas
    #df_num = df.select_dtypes(include=['int64', 'float64'])
    columnas = ["edad","ingreso_mensual", "antiguedad_cliente_anios", "saldo_promedio", "num_productos", "score_crediticio"]
    df_num = df[columnas]
     
    # Calcular correlación
    corr = df_num.corr()

    # Graficar heatmap
    plt.figure(figsize=(10,6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Matriz de correlación")
    plt.show()
    return corr

def grafico_pairplot(df):
    import seaborn as sns
    import matplotlib.pyplot as plt

    # Seleccionar solo variables numéricas
    #df_num = df.select_dtypes(include=['int64', 'float64'])    
    columnas = ["edad","ingreso_mensual", "antiguedad_cliente_anios", "saldo_promedio", "num_productos", "score_crediticio"]
    df_num = df[columnas]    
  
    #sns.pairplot(df[columnas], hue='segmento_bancario')
    sns.pairplot(df_num)
    plt.show()
    
def graficas_dispersion(df):
    import seaborn as sns
    import matplotlib.pyplot as plt

    # Ingreso vs saldo
    plt.figure()
    sns.scatterplot(x='ingreso_mensual', y='saldo_promedio', data=df)
    plt.title("Ingreso mensual vs saldo promedio")
    plt.show()

    # Edad vs score
    plt.figure()
    sns.scatterplot(x='edad', y='score_crediticio', data=df)
    plt.title("Edad vs score crediticio")
    plt.show()
  

def medidas_locacion(df):
    print("\nMedidas de locación:\n")
    
    #columnas = df.select_dtypes(include=['int64', 'float64']).columns
    # Seleccionar solo variables numéricas
    #df_num = df.select_dtypes(include=['int64', 'float64'])    
    columnas = ["edad","ingreso_mensual", "antiguedad_cliente_anios", "saldo_promedio", "num_productos", "score_crediticio"]
    
    for col in columnas:
        print(f"Variable: {col}")
        print(f"Media: {df[col].mean():.2f}")
        print(f"Mediana: {df[col].median():.2f}")
        print(f"Moda: {df[col].mode()[0]}")
        print("-" * 40)

def interpretar_correlaciones(corr):
    print("\n Interpretación de correlaciones:\n")

    for col in corr.columns:
        for fila in corr.index:
            valor = corr.loc[fila, col]

            if fila != col:
                if abs(valor) > 0.7:
                    print(f"Fuerte correlación entre {fila} y {col}: {valor:.2f}")
                elif abs(valor) > 0.4:
                    print(f"Correlación moderada entre {fila} y {col}: {valor:.2f}")

#corr = matriz_correlacion(df)
#interpretar_correlaciones(corr)

# ==========================================
# MODELO DE REGRESIÓN LINEAL
# ==========================================

def modelo_regresion(df, variables_X, variable_y, nombre_modelo):
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    
    # Seleccionar columnas necesarias
    df_modelo = df[variables_X + [variable_y]].dropna()

    # Definir variables
    X = df_modelo[variables_X]
    y = df_modelo[variable_y]

    # División de datos
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Modelo
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluación
    score = model.score(X_test, y_test)

    print(f"\n{nombre_modelo}")
    print(f"Variables independientes: {variables_X}")
    print(f"Variable dependiente: {variable_y}")
    print(f"R²: {score:.4f}")
    return model


# ==========================================
# REALIZACIÓN DE TREEMAP, SCATTERPLOTS, BINNING HEXAGONAL, BARRAS APILADAS.
# ==========================================

def treemap_multiple(df):
    import matplotlib.pyplot as plt
    import squarify

    variables = [
        'segmento_bancario',
        'ocupacion',
        'ciudad',
        'genero',
        'tiene_credito'
    ]

    for var in variables:
        data = df[var].value_counts()

        plt.figure(figsize=(6,4))
        squarify.plot(sizes=data.values, label=data.index)
        plt.title(f"Treemap de {var}")
        plt.axis('off')
        plt.show()
        

def scatterplots_multiple(df):
    import seaborn as sns
    import matplotlib.pyplot as plt

    relaciones = [
        ('ingreso_mensual', 'saldo_promedio'),
        ('edad', 'score_crediticio'),
        ('edad', 'saldo_promedio'),
        ('antiguedad_cliente_anios', 'num_productos'),
        ('ingreso_mensual', 'score_crediticio')
    ]

    for x, y in relaciones:
        plt.figure()
        sns.scatterplot(x=df[x], y=df[y])
        plt.title(f"{x} vs {y}")
        plt.show()
        
        
def hexbin_multiple(df):
    import matplotlib.pyplot as plt

    relaciones = [
        ('ingreso_mensual', 'saldo_promedio'),
        ('edad', 'saldo_promedio'),
        ('edad', 'score_crediticio'),
        ('antiguedad_cliente_anios', 'saldo_promedio'),
        ('ingreso_mensual', 'num_productos')
    ]

    for x, y in relaciones:
        plt.figure()
        plt.hexbin(df[x], df[y], gridsize=30)
        plt.title(f"{x} vs {y}")
        plt.xlabel(x)
        plt.ylabel(y)
        plt.colorbar()
        plt.show()
        
        
        
def barras_apiladas_multiple(df):
    import pandas as pd
    import matplotlib.pyplot as plt

    relaciones = [
        ('segmento_bancario', 'tiene_credito'),
        ('genero', 'tiene_credito'),
        ('ciudad', 'tiene_credito'),
        ('ocupacion', 'segmento_bancario'),
        ('genero', 'segmento_bancario')
    ]

    for x, y in relaciones:
        tabla = pd.crosstab(df[x], df[y])

        tabla.plot(kind='bar', stacked=True)
        plt.title(f"{x} vs {y}")
        plt.show()
        

## BUCLE MENU 
while True: 
    print("\n===== MENU DE OPCIONES =====")
    print("1.IMPRIMIR DATASET")
    print("2.MATRIZ DE CORRELACIÓN")
    print("3.PAIRPLOT")
    print("4.GRÁFICAS DE DISPERSIÓN")
    print("5.MEDIAS DE LOCACIÓN")    
    print("6.MODELO DE REGRESIÓN LINEAL")
    print("7.TREEMAP")
    print("8.SCATTERPLOTS")
    print("9.BINNING HEXAGONAL")
    print("10.BARRAS APILADAS")    
    print("11.SALIR")
    
    opcion = input("Selecciona una opción del Menú: ")
    
    if opcion == "1":        
        if df is not None:
            print(df.head())    
    elif opcion == "2":            
            matriz_correlacion(df)
    elif opcion == "3":      
            grafico_pairplot(df)
    elif opcion == "4": 
            graficas_dispersion(df)
    elif opcion == "5": 
            medidas_locacion(df)
    elif opcion == "6":       
            modelo1 = modelo_regresion(
                df,
                ['ingreso_mensual', 'edad'],
                'saldo_promedio',
                "Modelo 1: Predicción de saldo promedio"
            )
            modelo2 = modelo_regresion(
                df,
                ['ingreso_mensual', 'saldo_promedio', 'edad'],
                'score_crediticio',
                "Modelo 2: Predicción de score crediticio"
            )
            modelo3 = modelo_regresion(
                df,
                ['antiguedad_cliente_anios', 'saldo_promedio'],
                'num_productos',
                "Modelo 3: Predicción de número de productos"
            )            
    elif opcion == "7":          
            treemap_multiple(df)    
    elif opcion == "8":   
            scatterplots_multiple(df)
    elif opcion == "9":   
            hexbin_multiple(df)   
    elif opcion == "10":   
            barras_apiladas_multiple(df)       
    elif opcion == "11":
        print("Procesamiento terminado")
        break
    else:
        print("Opción no válida")
