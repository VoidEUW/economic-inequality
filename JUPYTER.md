# Data Science Libraries – Kurzreferenz für EDA

Ein praktischer Überblick über die wichtigsten Funktionen für explorative Datenanalyse in Jupyter.

---

## 1. Pandas – Daten laden, verstehen, bereinigen

### Laden & erste Übersicht

```python
import pandas as pd

df = pd.read_csv("data/dataset.csv")

df.shape          # (Zeilen, Spalten)
df.head(10)       # Erste 10 Zeilen
df.tail(5)        # Letzte 5 Zeilen
df.info()         # Datentypen + fehlende Werte auf einen Blick
df.describe()     # Statistische Kennzahlen (mean, std, min, max, quartile)
df.columns        # Alle Spaltennamen
df.dtypes         # Datentyp jeder Spalte
```

### Auswählen & Filtern

```python
df["column"]                          # Eine Spalte (Series)
df[["col1", "col2"]]                  # Mehrere Spalten (DataFrame)

df[df["poverty_rate"] > 30]           # Zeilen filtern (Bedingung)
df[(df["year"] == 2020) & (df["region"] == "Africa")]  # Mehrere Bedingungen

df.loc[0:5, "col1":"col3"]            # Zeilen & Spalten nach Label
df.iloc[0:5, 0:3]                     # Zeilen & Spalten nach Index
```

### Fehlende Werte

```python
df.isnull().sum()                     # Anzahl NaN pro Spalte
df.isnull().mean() * 100              # Anteil fehlender Werte in %

df.dropna()                           # Alle Zeilen mit NaN löschen
df.dropna(subset=["poverty_rate"])    # Nur wenn bestimmte Spalte fehlt
df.fillna(0)                          # NaN mit Wert ersetzen
df.fillna(df.mean(numeric_only=True)) # NaN mit Spaltenmittel ersetzen
```

### Neue Spalten & Transformationen

```python
df["log_gdp"] = df["gdp_per_capita"].apply(lambda x: x ** 0.5)  # Neue Spalte berechnen
df["is_poor"] = df["poverty_rate"] > 30                          # Boolean-Spalte

df.rename(columns={"old_name": "new_name"}, inplace=True)        # Umbenennen
df.drop(columns=["unwanted_col"], inplace=True)                  # Spalte löschen
```

### Aggregieren & Gruppieren

```python
df.groupby("region")["poverty_rate"].mean()          # Mittelwert pro Gruppe
df.groupby("region").agg({"poverty_rate": ["mean", "std", "min", "max"]})

df.sort_values("poverty_rate", ascending=False)      # Sortieren
df.value_counts("region")                            # Häufigkeit eines Werts
```

### Zeit & Korrelation

```python
df["year"] = pd.to_datetime(df["year"], format="%Y")   # Jahr als Datetime
df.corr(numeric_only=True)                             # Korrelationsmatrix (alle numerischen Spalten)
df["poverty_rate"].corr(df["gini_index"])              # Korrelation zweier Spalten
```

---

## 2. Seaborn – Statistische Visualisierungen

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")   # Globaler Style (whitegrid, darkgrid, ticks, white)
```

### Verteilungen

```python
# Histogramm + KDE-Kurve
sns.histplot(df["poverty_rate"], kde=True, bins=30)

# Nur KDE (glatte Kurve)
sns.kdeplot(df["poverty_rate"], fill=True)

# Boxplot – Median, Quartile, Ausreißer
sns.boxplot(x="region", y="poverty_rate", data=df)

# Violin – Boxplot + Verteilungsform kombiniert
sns.violinplot(x="region", y="poverty_rate", data=df)
```

### Zusammenhänge

```python
# Scatterplot
sns.scatterplot(x="gdp_per_capita", y="poverty_rate", data=df, hue="region")

# Scatterplot mit Regressionslinie
sns.regplot(x="gdp_per_capita", y="poverty_rate", data=df)

# Alle Paare auf einmal (dauert bei vielen Spalten lang)
sns.pairplot(df[["poverty_rate", "gini_index", "gdp_per_capita"]], hue="region")
```

### Kategoriale Daten

```python
# Balkendiagramm mit Fehlerbalken
sns.barplot(x="region", y="poverty_rate", data=df, errorbar="sd")

# Häufigkeiten zählen
sns.countplot(x="region", data=df)
```

### Heatmap (Korrelationsmatrix)

```python
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Korrelationsmatrix")
plt.tight_layout()
plt.savefig("figures/correlation_heatmap.png", dpi=150)
plt.show()
```

### Zeitreihen

```python
sns.lineplot(x="year", y="poverty_rate", hue="region", data=df)
```

---

## 3. Matplotlib – Kontrolle & Feintuning

Seaborn baut auf Matplotlib auf. Du brauchst es vor allem für Titel, Achsenbeschriftungen und Speichern.

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))           # Größe des Plots setzen

# --- hier dein sns-Plot ---

plt.title("Armutsrate nach Region")
plt.xlabel("Region")
plt.ylabel("Armutsrate (%)")
plt.xticks(rotation=45)              # Achsenbeschriftung drehen wenn zu lang
plt.tight_layout()                   # Verhindert abgeschnittene Labels
plt.savefig("figures/plot.png", dpi=150, bbox_inches="tight")
plt.show()
```

### Mehrere Plots nebeneinander (Subplots)

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.histplot(df["poverty_rate"], ax=axes[0], kde=True)
axes[0].set_title("Verteilung Armutsrate")

sns.scatterplot(x="gdp_per_capita", y="poverty_rate", data=df, ax=axes[1])
axes[1].set_title("GDP vs. Armutsrate")

plt.tight_layout()
plt.show()
```

---

## 4. NumPy – Numerische Grundlage

Du brauchst NumPy selten direkt in der EDA, aber ein paar Dinge sind nützlich:

```python
import numpy as np

np.log(df["gdp_per_capita"])         # Logarithmische Transformation (für schiefe Verteilungen)
np.sqrt(df["poverty_rate"])          # Wurzel-Transformation

np.percentile(df["poverty_rate"], [25, 50, 75])   # Quartile manuell
np.where(df["poverty_rate"] > 30, "arm", "reich")  # Bedingte Zuweisung (wie Excel IF)
```

---

## 5. Nützliche Jupyter-Tricks

```python
# Alle Spalten anzeigen (keine Kürzung)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)

# Plots direkt im Notebook anzeigen (meist automatisch, aber sicher ist sicher)
%matplotlib inline

# Ausführungszeit einer Zelle messen
%%time

# Alle Variablen im Namespace anzeigen
%whos
```

---

## 6. Typischer EDA-Ablauf

```python
# 1. Laden
df = pd.read_csv("data/dataset.csv")

# 2. Erste Übersicht
print(df.shape)
df.info()
df.describe()

# 3. Fehlende Werte
print(df.isnull().sum())

# 4. Verteilungen der wichtigsten Variablen
for col in ["poverty_rate", "gini_index", "gdp_per_capita"]:
    sns.histplot(df[col], kde=True)
    plt.title(col)
    plt.show()

# 5. Korrelationen
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.show()

# 6. Gruppenvergleiche
sns.boxplot(x="region", y="poverty_rate", data=df)
plt.xticks(rotation=45)
plt.show()

# 7. Zeitliche Trends
sns.lineplot(x="year", y="poverty_rate", hue="region", data=df)
plt.show()
```

---

*Generiert als Referenz für das Hauptseminar-Paper über Global Poverty & Economic Inequality.*