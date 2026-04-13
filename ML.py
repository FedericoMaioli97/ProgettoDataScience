import os
import warnings
warnings.filterwarnings("ignore")  # Nasconde messaggi di avviso non critici

#Librerie fondamentali per la manipolazione dei dati
import numpy as np
import pandas as pd
import pyarrow.parquet as pq  # Lettura efficiente del formato Parquet (file compressi a colonne)

#Librerie per la visualizzazione
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm        # Mappe di colore (palette)
import matplotlib.patches as mpatches  # Patch per legende personalizzate
import seaborn as sns       # Grafici statistici avanzati (built su matplotlib)

#Librerie di Machine Learning (scikit-learn)
from sklearn.cluster import KMeans                    # Algoritmo di clustering non supervisionato
from sklearn.ensemble import RandomForestClassifier  # Foresta di alberi decisionali
from sklearn.model_selection import train_test_split  # Divisione dati in train/test
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix  # Metriche per classificazione
)

#Impostazioni globali
# Il RANDOM_SEED garantisce riproducibilità: eseguendo il codice più volte
# si ottengono sempre gli stessi risultati (campioni casuali identici, ecc.)
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Cartella dove si trovano i file di dati
DATA_DIR = os.path.dirname(os.path.abspath(__file__))

# Dizionario di decodifica del tipo nave
# Lo standard AIS assegna un codice numerico al tipo di nave.
# Questo dizionario traduce quel codice in un'etichetta leggibile.
VESSEL_TYPE_MAP = {
    30: "Pesca", 31: "Rimorchio", 32: "Rimorchio", 33: "Dragaggio",
    36: "Vela", 37: "Diporto",
    60: "Passeggeri", 61: "Passeggeri", 62: "Passeggeri", 63: "Passeggeri",
    64: "Passeggeri", 65: "Passeggeri", 66: "Passeggeri", 67: "Passeggeri",
    68: "Passeggeri", 69: "Passeggeri",
    70: "Cargo", 71: "Cargo", 72: "Cargo", 73: "Cargo",
    74: "Cargo", 75: "Cargo", 76: "Cargo", 77: "Cargo",
    78: "Cargo", 79: "Cargo",
    80: "Tanker", 81: "Tanker", 82: "Tanker", 83: "Tanker",
    84: "Tanker", 85: "Tanker", 86: "Tanker", 87: "Tanker",
    88: "Tanker", 89: "Tanker",
    90: "Altro",
}

# Colori associati a ciascun tipo di nave per la visualizzazione sulla mappa
VESSEL_COLORS = {
    "Pesca": "#e6194b", "Rimorchio": "#f58231", "Dragaggio": "#ffe119",
    "Vela": "#3cb44b",  "Diporto": "#42d4f4",   "Passeggeri": "#4363d8",
    "Cargo": "#911eb4", "Tanker": "#f032e6",     "Altro": "#a9a9a9",
    "Sconosciuto": "#555555",
}

# SEZIONE 1 — CARICAMENTO DATI

# Parquet è un formato di file colonnare (i dati sono organizzati per colonna
# anziché per riga come in un CSV). Questo lo rende molto più veloce da leggere
# quando ci interessano solo alcune colonne, e occupa molto meno spazio grazie
# alla compressione integrata. Il file di log AIS è 3.76 GB ma contiene
# 264 milioni di righe: leggerlo tutto in memoria sarebbe impraticabile.
#
# Soluzione: leggiamo solo i primi 2 "row group" (blocchi di righe).
# Ogni row group contiene circa 1 milione di righe, quindi leggiamo 2 milioni
# di posizioni GPS, corrispondenti alle prime 6 ore del 1° maggio 2023.
# Questo è un campione rappresentativo e gestibile per le analisi.

print("\n=== 1. CARICAMENTO DATI ===")

logs_path  = os.path.join(DATA_DIR, "2023_NOAA_AIS_logs_05.parquet")
ships_path = os.path.join(DATA_DIR, "2023_NOAA_AIS_ships_05.parquet")

# Apre il file senza caricare tutto in memoria, poi legge solo i 2 blocchi necessari
pf = pq.ParquetFile(logs_path)
print(f"File logs: {pf.metadata.num_rows:,} righe totali, {pf.metadata.num_row_groups} row group")
print("Carico i primi 2 row group (~2M righe)...")

logs_raw  = pf.read_row_groups([0, 1]).to_pandas()  # Converte in DataFrame pandas
ships_raw = pd.read_parquet(ships_path)              # File piccolo (1.19 MB): lo leggiamo tutto

print(f"Logs caricati:  {logs_raw.shape[0]:,} righe")
print(f"Ships caricati: {ships_raw.shape[0]:,} righe")


# SEZIONE 2 — PULIZIA E SUBSET

print("\n=== 2. PULIZIA E SUBSET ===")

logs = logs_raw.copy()  # Lavoriamo su una copia per non modificare i dati originali

# Filtro 1: MMSI non validi
# L'MMSI (Maritime Mobile Service Identity) è un numero univoco a 9 cifre
# che identifica ogni nave. Valori piccoli come 0 o 1 sono dati di test
# o trasmissioni corrotte senza identità reale. Li escludiamo.
before = len(logs)
logs = logs[logs["MMSI"] > 100_000_000]
print(f"Rimozione MMSI invalidi:          {before - len(logs):,} righe rimosse")

# Filtro 2: Coordinate geografiche fuori range
# La latitudine (LAT) deve stare tra -90° e +90° (polo sud e polo nord).
# La longitudine (LON) deve stare tra -180° e +180°.
# Valori fuori questi range sono fisicamente impossibili: errori di sensore.
before = len(logs)
logs = logs[(logs["LAT"].between(-90, 90)) & (logs["LON"].between(-180, 180))]
print(f"Filtraggio coordinate fuori range: {before - len(logs):,} righe rimosse")

# Filtro 3: Posizione (0, 0) come dato mancante
# Quando un trasmettitore non ha ancora agganciato il segnale GPS, molti
# dispositivi inviano automaticamente LAT=0 e LON=0 (il Golfo di Guinea,
# al largo dell'Africa). Questi non sono dati reali di navigazione.
before = len(logs)
logs = logs[~((logs["LAT"] == 0) & (logs["LON"] == 0))]
print(f"Rimozione (0,0) falsi:             {before - len(logs):,} righe rimosse")

# Filtro 4: Velocità anomale (SOG = Speed Over Ground)
# La velocità massima di una nave commerciale è circa 30 nodi;
# anche i veicoli navali militari più veloci non superano i 60 nodi.
# Valori oltre 102 nodi indicano con certezza errori del sensore di velocità.
before = len(logs)
logs = logs[logs["SOG"] <= 102]
print(f"Filtraggio SOG > 102 nodi:         {before - len(logs):,} righe rimosse")

# Correzione: Heading non disponibile
# Nello standard AIS, il valore 511 per il campo Heading (direzione della prua)
# significa esplicitamente "non disponibile" (il giroscopio è assente o guasto).
# Sostituiamo 511 con NaN (Not a Number), il modo corretto in Python per
# rappresentare un dato mancante, così le operazioni statistiche successive
# lo ignoreranno automaticamente.
logs["Heading"] = logs["Heading"].where(logs["Heading"] != 511, other=np.nan)

# Deduplicazione
# Alcune navi inviano il segnale AIS a frequenze molto alte o con ridondanza.
# Se la stessa nave ha due record esatti allo stesso timestamp, uno è un duplicato.
# drop_duplicates rimuove le righe identiche su entrambe le colonne indicate.
before = len(logs)
logs = logs.drop_duplicates(subset=["MMSI", "BaseDateTime"])
print(f"Deduplicazione:                    {before - len(logs):,} righe rimosse")

# Ordiniamo i dati per nave (MMSI) e poi per tempo: così ogni "blocco" di righe
# appartenenti alla stessa nave forma una sequenza temporale ordinata.
logs = logs.sort_values(["MMSI", "BaseDateTime"]).reset_index(drop=True)

# Arricchimento con metadati nave
# Il file ships contiene informazioni statiche (nome, tipo, lunghezza).
# Uniamo (join) queste informazioni al dataset dei log usando MMSI come chiave
# di collegamento, esattamente come una JOIN in SQL.
# "left join" significa: teniamo tutte le righe di logs, e aggiungiamo le info
# di ships quando disponibili; se una nave non è nel registro, le colonne
# corrispondenti saranno NaN.
ships_meta = ships_raw.drop_duplicates(subset="MMSI")[["MMSI", "VesselName", "VesselType", "Length"]]
logs = logs.merge(ships_meta, on="MMSI", how="left")
logs["VesselLabel"] = logs["VesselType"].map(VESSEL_TYPE_MAP).fillna("Sconosciuto")

# Selezione del subset di lavoro
# Con 2 milioni di record e ~14.000 navi distinte, dobbiamo selezionare
# un sottoinsieme gestibile. La strategia è:
#   1. Teniamo solo navi con almeno 50 osservazioni (traiettorie corte
#      non hanno abbastanza dati per addestrare modelli predittivi).
#   2. Campioniamo casualmente 300 navi tra quelle valide.
#      Il seed fisso garantisce che il campione sia sempre lo stesso.
traj_counts  = logs.groupby("MMSI").size()
valid_mmsi   = traj_counts[traj_counts >= 50].index
rng          = np.random.RandomState(RANDOM_SEED)
sampled_mmsi = rng.choice(valid_mmsi, size=min(300, len(valid_mmsi)), replace=False)
logs = logs[logs["MMSI"].isin(sampled_mmsi)].reset_index(drop=True)

print(f"\nNavi con >= 50 punti:  {len(valid_mmsi):,}")
print(f"Navi campionate:       {logs['MMSI'].nunique()}")
print(f"Righe nel subset:      {len(logs):,}")
print(f"Periodo: {logs['BaseDateTime'].min()} → {logs['BaseDateTime'].max()}")
print("\nDistribuzione tipi nave nel campione:")
print(logs.drop_duplicates("MMSI")["VesselLabel"].value_counts())


# SEZIONE 3 — VISUALIZZAZIONE DELLE TRAIETTORIE

# Prima di costruire qualsiasi modello, visualizzare i dati è fondamentale:
# ci permette di individuare pattern, anomalie e capire cosa stiamo modellando.
# Produciamo due visualizzazioni complementari:
#   - Mappa traiettorie per tipo nave (PNG): linee colorate per categoria di vascello
#   - Plot statico (PNG): mostra la densità e la velocità in modo aggregato

print("\n=== 3. VISUALIZZAZIONE TRAIETTORIE ===")

# 3a. Mappa traiettorie per tipo nave (PNG)
# Ogni traiettoria è disegnata come una linea colorata in base al tipo di nave.
# I punti di partenza (verde) e arrivo (rosso) marcano l'inizio e la fine del tracciato.
fig, ax = plt.subplots(figsize=(18, 11))

# Raccoglie le etichette effettivamente usate per la legenda
used_labels = set()
for mmsi, group in logs.groupby("MMSI"):
    group = group.sort_values("BaseDateTime")
    lons  = group["LON"].values
    lats  = group["LAT"].values
    if len(lons) < 2:
        continue

    label = group["VesselLabel"].iloc[0]
    color = VESSEL_COLORS.get(label, "#777777")

    ax.plot(lons, lats, color=color, linewidth=0.8, alpha=0.6)
    ax.scatter(lons[0],  lats[0],  color="limegreen", s=8,  zorder=3, alpha=0.8)
    ax.scatter(lons[-1], lats[-1], color="red",       s=8,  zorder=3, alpha=0.8)
    used_labels.add(label)

# Legenda tipo nave
patches = [
    mpatches.Patch(color=VESSEL_COLORS.get(lbl, "#777777"), label=lbl)
    for lbl in sorted(used_labels)
]
patches += [
    mpatches.Patch(color="limegreen", label="Partenza"),
    mpatches.Patch(color="red",       label="Arrivo"),
]
ax.legend(handles=patches, loc="lower left", fontsize=9, framealpha=0.85)
ax.set_xlabel("Longitudine", fontsize=12)
ax.set_ylabel("Latitudine",  fontsize=12)
ax.set_title("Traiettorie Navi AIS — Maggio 2023 (colorato per tipo nave)", fontsize=14)
ax.grid(True, alpha=0.25)
plt.tight_layout()
traj_map_path = os.path.join(DATA_DIR, "trajectories_map.png")
plt.savefig(traj_map_path, dpi=150)
plt.close()
print(f"Mappa traiettorie salvata: {traj_map_path}")

# 3b. Plot statico con Matplotlib
# Ogni punto è una posizione GPS. Il colore rappresenta la velocità (SOG):
# i colori caldi (giallo/bianco) indicano navi veloci, quelli freddi (viola)
# navi lente o ferme. Questo ci permette di vedere a colpo d'occhio dove
# le navi accelerano (in mare aperto) o rallentano (vicino ai porti).

# Pre-calcolo per nave: partenza, arrivo e previsione traiettoria futura
start_lons, start_lats = [], []
end_lons,   end_lats   = [], []
pred_lines = []  # (lon0, lat0, lon1, lat1, sog)

for mmsi, group in logs.groupby("MMSI"):
    group = group.sort_values("BaseDateTime")
    lons = group["LON"].values
    lats = group["LAT"].values
    if len(lons) < 2:
        continue

    start_lons.append(lons[0]);  start_lats.append(lats[0])
    end_lons.append(lons[-1]);   end_lats.append(lats[-1])

    sog_final = group["SOG"].iloc[-1]
    if sog_final > 0.5:
        # Direzione stimata dagli ultimi 3 punti
        tail_lons = lons[-3:] if len(lons) >= 3 else lons
        tail_lats = lats[-3:] if len(lats) >= 3 else lats
        dx = np.mean(np.diff(tail_lons))
        dy = np.mean(np.diff(tail_lats))
        norm_len = np.hypot(dx, dy)

        if norm_len > 1e-8:
            dx_n, dy_n = dx / norm_len, dy / norm_len
        else:
            # Fallback: usa Heading se disponibile
            heading = group["Heading"].iloc[-1]
            if not np.isnan(heading):
                rad = np.radians(heading)
                dx_n, dy_n = np.sin(rad), np.cos(rad)
            else:
                continue  # direzione ignota, nessuna previsione

        length = sog_final * 0.15
        pred_lines.append((lons[-1], lats[-1],
                           lons[-1] + dx_n * length,
                           lats[-1] + dy_n * length,
                           sog_final))

fig, ax = plt.subplots(figsize=(16, 10))
sc = ax.scatter(
    logs["LON"], logs["LAT"],
    c=logs["SOG"], cmap="plasma", s=0.3, alpha=0.6, vmin=0, vmax=25
)

# Linee tratteggiate di previsione (colore = SOG, stessa cmap plasma)
_norm = plt.Normalize(0, 25)
_cmap = plt.cm.plasma
for lon0, lat0, lon1, lat1, sog in pred_lines:
    ax.plot([lon0, lon1], [lat0, lat1],
            color=_cmap(_norm(sog)), linewidth=0.8,
            linestyle="--", alpha=0.75, zorder=3)

# Punti di partenza (verde) e arrivo (rosso)
ax.scatter(start_lons, start_lats, color="limegreen", s=6, zorder=5,
           alpha=0.85, label="Partenza")
ax.scatter(end_lons,   end_lats,   color="red",       s=6, zorder=5,
           alpha=0.85, label="Arrivo")
ax.legend(loc="lower left", fontsize=8, framealpha=0.85)

cbar = plt.colorbar(sc, ax=ax, fraction=0.02, pad=0.02)
cbar.set_label("SOG (nodi)", fontsize=11)
ax.set_xlabel("Longitudine", fontsize=12)
ax.set_ylabel("Latitudine", fontsize=12)
ax.set_title("Traiettorie Navi AIS — Maggio 2023 (colorato per velocità SOG)", fontsize=14)
ax.grid(True, alpha=0.3)
plt.tight_layout()
static_path = os.path.join(DATA_DIR, "trajectories_static.png")
plt.savefig(static_path, dpi=150)
plt.close()
print(f"Plot statico salvato: {static_path}")


# SEZIONE 4 — PREVISIONE DEL PORTO DI DESTINAZIONE

# OBIETTIVO: guardando solo l'inizio di una traiettoria (il primo 30%),
# prevedere in quale "zona portuale" finirà la nave.
#
# PROBLEMA: i dati AIS non contengono un campo "porto di destinazione"
# Soluzione: costruiamo le etichette di destinazione automaticamente
# con il clustering degli endpoint (dove ogni nave ha smesso di trasmettere).
#
# FASE 1 — KMeans Clustering (non supervisionato)

# KMeans è un algoritmo che divide i dati in K gruppi (cluster) minimizzando
# la distanza interna a ciascun gruppo. In pratica:
#   1. Posiziona K centroidi casualmente nello spazio
#   2. Assegna ogni punto al centroide più vicino
#   3. Sposta ogni centroide alla media dei punti assegnati
#   4. Ripete i passi 2-3 fino a convergenza
#
# Applicato agli endpoint (lat_fine, lon_fine), raggruppa le posizioni finali
# in 15 zone geografiche. Ogni zona rappresenta un "porto virtuale".
# Perché 15 cluster? Un numero troppo basso creerebbe zone vastissime
# (poco informative); troppo alto avrebbe cluster con pochissime navi
# (difficile da classificare). 15 è un compromesso bilanciato per 300 navi.
#
# FASE 2 — Random Forest Classifier (supervisionato)

# Una volta assegnata a ogni nave l'etichetta del cluster (il suo "porto"),
# addestriamo un classificatore Random Forest che, guardando solo il
# primo 30% della traiettoria, deve prevedere in quale cluster finirà.
#
# Come funziona Random Forest?
# È un insieme (ensemble) di N alberi decisionali, ognuno addestrato su
# un sottoinsieme casuale dei dati e delle feature (principio del "bagging").
# La previsione finale è determinata a votazione: vince la classe predetta
# dalla maggioranza degli alberi.
#
# Perché Random Forest e non, per esempio, una rete neurale?
#   - Con solo 300 campioni, una rete neurale avrebbe pochi dati per imparare
#   - Random Forest è robusto con pochi campioni e molte feature
#   - È interpretabile: possiamo vedere quali feature sono più importanti
#   - Non richiede normalizzazione dei dati
#   - class_weight="balanced" compensa gli squilibri tra cluster
#     (alcuni porti hanno molte navi, altri pochissime)

print("\n=== 4. PREVISIONE PORTO DI DESTINAZIONE ===")

N_CLUSTERS = 15  # Numero di zone portuali virtuali da identificare

# Estrazione feature per ogni nave
# Per ogni nave costruiamo un singolo vettore di feature che descrive:
#   - Da dove è partita (posizione iniziale)
#   - Come si è mossa (velocità, direzione)
#   - Dove sta andando approssimativamente (direzione del moto)
ship_features = []
for mmsi, grp in logs.groupby("MMSI"):
    grp = grp.sort_values("BaseDateTime")
    n   = len(grp)
    if n < 10:
        continue

    # Endpoint = ultimo punto GPS registrato → usato come "destinazione"
    lat_end = grp["LAT"].iloc[-1]
    lon_end = grp["LON"].iloc[-1]

    # Usiamo solo il primo 30% della traiettoria come input al classificatore.
    # Questo simula uno scenario reale: la nave ha appena lasciato il porto
    # e vogliamo già prevedere la destinazione.
    cutoff  = max(5, int(n * 0.30))
    partial = grp.iloc[:cutoff]

    # Feature statistiche estratte dalla traiettoria parziale
    sog_mean  = partial["SOG"].mean()       # Velocità media
    sog_std   = partial["SOG"].std(ddof=0)  # Variabilità della velocità
    cog_mean  = partial["COG"].mean()       # Direzione media di navigazione
    cog_std   = partial["COG"].std(ddof=0)  # Variabilità della direzione (navi che zigzagano vs retta)
    lat_start = partial["LAT"].iloc[0]      # Latitudine di partenza
    lon_start = partial["LON"].iloc[0]      # Longitudine di partenza
    lat_mean  = partial["LAT"].mean()       # Posizione media (centro di gravità del tratto iniziale)
    lon_mean  = partial["LON"].mean()
    # Spostamento per passo = approssimazione della velocità di spostamento geografico
    # (diverso dalla SOG che è la velocità rispetto all'acqua)
    dlat = (partial["LAT"].iloc[-1] - partial["LAT"].iloc[0]) / cutoff
    dlon = (partial["LON"].iloc[-1] - partial["LON"].iloc[0]) / cutoff

    v_type = grp["VesselType"].iloc[0] if "VesselType" in grp.columns else np.nan
    length = grp["Length"].iloc[0]     if "Length"     in grp.columns else np.nan

    ship_features.append({
        "MMSI": mmsi, "lat_end": lat_end, "lon_end": lon_end,
        "lat_start": lat_start, "lon_start": lon_start,
        "lat_mean": lat_mean,   "lon_mean": lon_mean,
        "dlat": dlat, "dlon": dlon,
        "sog_mean": sog_mean, "sog_std": sog_std,
        "cog_mean": cog_mean, "cog_std": cog_std,
        "vessel_type": v_type if pd.notna(v_type) else 0,
        "length":      length if pd.notna(length) else 0,
    })

ship_df = pd.DataFrame(ship_features)
print(f"Navi per classificazione porto: {len(ship_df)}")

# KMeans: crea le etichette "porto" dagli endpoint
# Addestriamo KMeans sulle coordinate finali (lat_end, lon_end).
# n_init=10: ripete l'inizializzazione 10 volte e tiene il risultato migliore
# (KMeans è sensibile alla posizione iniziale dei centroidi).
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_SEED, n_init=10)
ship_df["port_cluster"] = kmeans.fit_predict(ship_df[["lat_end", "lon_end"]])
print("\nDistribuzione navi per cluster porto (top 5):")
print(ship_df["port_cluster"].value_counts().head())

# Random Forest Classifier: predice il porto dall'inizio della traiettoria
feat_cols = [
    "lat_start", "lon_start",  # Da dove parte la nave
    "lat_mean",  "lon_mean",   # Posizione media nel tratto iniziale
    "dlat",      "dlon",       # Direzione netta di spostamento
    "sog_mean",  "sog_std",    # Caratteristiche della velocità
    "cog_mean",  "cog_std",    # Caratteristiche della rotta
    "vessel_type", "length"    # Tipo e dimensione della nave
]
X_port = ship_df[feat_cols].fillna(0).values  # Matrice feature (300 navi × 12 feature)
y_port = ship_df["port_cluster"].values        # Etichette target (cluster 0-14)

# Split 80/20: addestriamo su 240 navi, valutiamo su 60 navi mai viste dal modello
X_tr, X_te, y_tr, y_te = train_test_split(
    X_port, y_port, test_size=0.2, random_state=RANDOM_SEED
)

# n_estimators=200: foresta con 200 alberi (più alberi → più stabile, ma più lento)
# class_weight="balanced": pesa di più le classi rare, evita che il modello
# ignori i cluster con poche navi
rf_port = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED
)
rf_port.fit(X_tr, y_tr)        # Addestramento del modello
y_pred_port = rf_port.predict(X_te)  # Predizioni sul set di test

acc = accuracy_score(y_te, y_pred_port)
print(f"\nAccuracy classificazione porto: {acc:.3f} ({acc*100:.1f}%)")

# Classification Report: per ogni classe (porto), mostra:
#   Precision = delle navi che ho detto "andranno al porto X", quante ci sono andate davvero?
#   Recall    = delle navi che sono andate al porto X, quante ne ho individuate correttamente?
#   F1-score  = media armonica di precision e recall (bilanciamento tra le due)
print("\nClassification Report:")
print(classification_report(y_te, y_pred_port))

# Feature Importance: misura quanto ogni feature contribuisce alle decisioni del modello.
# Un valore alto indica che quella feature è fondamentale per la previsione.
fi = pd.Series(rf_port.feature_importances_, index=feat_cols).sort_values(ascending=False)
print("Feature Importance (top 6):")
print(fi.head(6))

# --- Grafico Feature Importance ---
fig, ax = plt.subplots(figsize=(9, 6))
colors_fi = ["#2196F3" if i < 3 else "#90CAF9" for i in range(len(fi))]
ax.barh(fi.index[::-1], fi.values[::-1], color=colors_fi[::-1])
ax.set_xlabel("Importanza", fontsize=12)
ax.set_title("Feature Importance — Random Forest Previsione Porto", fontsize=13)
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
fi_path = os.path.join(DATA_DIR, "feature_importance.png")
plt.savefig(fi_path, dpi=150)
plt.close()
print(f"Grafico feature importance salvato: {fi_path}")

# Confusion Matrix
# Matrice N×N dove N = numero di classi (15 porti).
# La diagonale mostra le previsioni corrette; fuori diagonale gli errori.
# Una matrice con valori alti solo sulla diagonale indica un ottimo classificatore.
cm_arr = confusion_matrix(y_te, y_pred_port)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm_arr, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=range(N_CLUSTERS), yticklabels=range(N_CLUSTERS))
ax.set_xlabel("Cluster Predetto", fontsize=12)
ax.set_ylabel("Cluster Reale", fontsize=12)
ax.set_title(
    f"Confusion Matrix — Previsione Porto di Destinazione\nAccuracy: {acc:.1%}",
    fontsize=13
)
plt.tight_layout()
cm_path = os.path.join(DATA_DIR, "port_prediction_confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"\nConfusion matrix salvata: {cm_path}")

# Scatter plot cluster porti di destinazione (PNG)
# Ogni punto è l'endpoint di una nave, colorato per cluster KMeans.
# I centroidi (stelle nere) indicano la posizione "tipica" di ogni porto virtuale.
palette = cm.get_cmap("tab20", N_CLUSTERS)

fig, ax = plt.subplots(figsize=(14, 9))
sc = ax.scatter(
    ship_df["lon_end"], ship_df["lat_end"],
    c=[int(c) for c in ship_df["port_cluster"]],
    cmap="tab20", vmin=0, vmax=N_CLUSTERS - 1,
    s=40, alpha=0.8, edgecolors="none"
)
# Centroidi KMeans: la stella nera indica il "centro" geografico di ogni cluster
for i, (clat, clon) in enumerate(kmeans.cluster_centers_):
    ax.scatter(clon, clat, marker="*", s=300, color="black", zorder=5)
    ax.annotate(str(i), (clon, clat), textcoords="offset points",
                xytext=(5, 5), fontsize=8, fontweight="bold")

cbar = plt.colorbar(sc, ax=ax, ticks=range(N_CLUSTERS))
cbar.set_label("Cluster porto", fontsize=11)
ax.set_xlabel("Longitudine", fontsize=12)
ax.set_ylabel("Latitudine",  fontsize=12)
ax.set_title("Cluster Porti di Destinazione — KMeans (15 cluster)\n(★ = centroide cluster)", fontsize=13)
ax.grid(True, alpha=0.25)
plt.tight_layout()
dest_path = os.path.join(DATA_DIR, "destination_clusters_map.png")
plt.savefig(dest_path, dpi=150)
plt.close()
print(f"Scatter cluster destinazioni salvato: {dest_path}")

# --- Bar chart distribuzione navi per cluster porto ---
# Mostra quante navi sono assegnate a ciascun cluster (porto virtuale).
cluster_counts = ship_df["port_cluster"].value_counts().sort_index()
bar_colors = [palette(i / N_CLUSTERS) for i in cluster_counts.index]

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(cluster_counts.index, cluster_counts.values, color=bar_colors, edgecolor="white")
ax.set_xlabel("Cluster Porto", fontsize=12)
ax.set_ylabel("Numero di Navi", fontsize=12)
ax.set_title("Distribuzione Navi per Cluster Porto", fontsize=13)
ax.set_xticks(range(N_CLUSTERS))
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
dist_path = os.path.join(DATA_DIR, "cluster_distribution.png")
plt.savefig(dist_path, dpi=150)
plt.close()
print(f"Distribuzione cluster salvata: {dist_path}")

# ANALISI NAVI FERME IN PORTO
# Statistica per capire se i cluster porto sono realistici o la nave era ancora in viaggio
# Una nave è considerata ferma in porto se:
#   1. La media degli ultimi 10 valori di SOG < 0.5 nodi (quasi immobile)
#   2. La distanza tra punto iniziale e finale > 10 km
#      (ha navigato in precedenza, non era già ferma dall'inizio dei dati)

def haversine_km(lat1, lon1, lat2, lon2):
    """Distanza in km tra due punti geografici (formula di Haversine)."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi    = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

# Media degli ultimi 10 SOG per ogni nave
last10_sog = (
    logs.groupby("MMSI")["SOG"]
    .apply(lambda x: x.iloc[-10:].mean())
    .rename("sog_last10_mean")
    .reset_index()
)

# Unisce con le coordinate start/end già presenti in ship_df
port_analysis = ship_df[["MMSI", "lat_start", "lon_start", "lat_end", "lon_end"]].merge(
    last10_sog, on="MMSI", how="left"
)

# Distanza in km tra punto di partenza e punto finale della traiettoria
port_analysis["dist_start_end_km"] = port_analysis.apply(
    lambda r: haversine_km(r["lat_start"], r["lon_start"], r["lat_end"], r["lon_end"]),
    axis=1
)

# Filtra: SOG media ultimi 10 < 0.5 nodi E distanza percorsa > 10 km
navi_ferme = port_analysis[
    (port_analysis["sog_last10_mean"] < 0.5) &
    (port_analysis["dist_start_end_km"] > 10)
].copy()

# Aggiunge nome e tipo nave dai log
navi_ferme = navi_ferme.merge(
    logs.drop_duplicates("MMSI")[["MMSI", "VesselName", "VesselLabel"]],
    on="MMSI", how="left"
)

print("\n" + "=" * 60)
print("NAVI FERME IN PORTO")
print("=" * 60)
print(f"Navi analizzate:     {len(port_analysis)}")
print(f"Navi ferme in porto: {len(navi_ferme)}")
print()
if len(navi_ferme) > 0:
    for _, row in navi_ferme.iterrows():
        nome = row["VesselName"] if pd.notna(row.get("VesselName")) else "N/D"
        tipo = row["VesselLabel"] if pd.notna(row.get("VesselLabel")) else "N/D"
        print(f"  MMSI: {int(row['MMSI'])}  |  Nome: {nome}  |  Tipo: {tipo}")
        print(f"    SOG media ultimi 10 punti: {row['sog_last10_mean']:.3f} nodi")
        print(f"    Distanza start → end:      {row['dist_start_end_km']:.1f} km")
        print(f"    Posizione finale:           ({row['lat_end']:.4f}°, {row['lon_end']:.4f}°)")
        print()
else:
    print("  Nessuna nave trovata con i criteri specificati.")
print("=" * 60)

# RIEPILOGO FINALE E COMMENTO DEI RISULTATI

# RISULTATO: Previsione del Porto di Destinazione

# L'accuracy nella previsione del porto è il risultato principale dell'analisi.
# Guardando solo il primo 30% di una traiettoria, il modello prevede correttamente
# la zona di destinazione quasi sempre. La ragione è intuitiva: la posizione
# geografica di partenza (lon_start, lat_start) è già fortemente predittiva della
# La feature importance conferma questo: le coordinate geografiche iniziali
# dominano nettamente le altre feature.

print("\n" + "=" * 60)
print("RIEPILOGO ANALISI")
print("=" * 60)
print(f"Navi analizzate:              {logs['MMSI'].nunique()}")
print(f"Record nel subset:            {len(logs):,}")
ts_min = logs['BaseDateTime'].min().strftime('%Y-%m-%d %H:%M')
ts_max = logs['BaseDateTime'].max().strftime('%Y-%m-%d %H:%M')
print(f"Periodo dati:                 {ts_min} → {ts_max}")
print(f"Modello porto di dest.:       KMeans + Random Forest")
print(f"Accuracy previsione porto:    {acc:.1%} su {N_CLUSTERS} cluster")
print()
print("File generati:")
print("  trajectories_map.png                  (traiettorie per tipo nave)")
print("  trajectories_static.png               (scatter posizioni + velocità SOG)")
print("  feature_importance.png                (importanza feature Random Forest)")
print("  port_prediction_confusion_matrix.png  (confusion matrix classificatore porto)")
print("  destination_clusters_map.png          (scatter endpoint + centroidi KMeans)")
print("  cluster_distribution.png              (distribuzione navi per cluster porto)")
