"""PatagonIA · app de riesgo de incendio y alertas (Streamlit).

Una sola página que se recorre de arriba abajo:
  1. Portada: dónde se concentra el riesgo del mes, en una frase.
  2. Mapa: el riesgo como superficie continua, con focos de las últimas 24 h y
     el ranking de zonas a vigilar (tocar una zona centra el mapa en ella).
  3. Alertas: focos recientes, historial y cómo funciona el bot de Telegram.
  4. Modelo: qué predice, cómo le fue contra las líneas de base y qué no es.

Correr desde la raíz del proyecto:  streamlit run app/app.py
Modo demo (focos simulados):        streamlit run app/demo_focos.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from localidades import LOCALIDADES, mas_cercana
from superficie import degradado_css, superficie

AQUI = Path(__file__).parent
LAT_MAX, LON_MIN, RES = -38.0, -76.0, 0.1
FLARING = [[-70.0, -39.5], [-62.0, -39.5], [-62.0, -38.0], [-70.0, -38.0]]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
# Localidades que se rotulan en el mapa (las demás solo nombran zonas).
ROTULOS = {"Neuquén", "Choele Choel", "Viedma", "San Carlos de Bariloche",
           "Esquel", "Puerto Madryn", "Sarmiento", "Comodoro Rivadavia",
           "Perito Moreno", "Puerto Deseado", "Gobernador Gregores",
           "Puerto San Julián", "El Calafate", "Río Gallegos", "Río Grande",
           "Ushuaia"}
CORTOS = {"San Carlos de Bariloche": "Bariloche",
          "Puerto San Julián": "San Julián"}
CARACTERES = "".join(chr(i) for i in range(32, 127)) + "áéíóúÁÉÍÓÚñÑü"
NIVELES = [("Muy alto", 3.0), ("Alto", 1.0), ("Moderado", 1 / 3), ("Bajo", 0.0)]

st.set_page_config(page_title="PatagonIA · riesgo de incendio",
                   page_icon="🔥", layout="wide",
                   initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ estilos
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=Inter:wght@400;500;600;700&display=swap');
:root {
  --fondo: #0E0D0C; --superficie: #171513; --linea: #2A2622;
  --texto: #EDE6DA; --suave: #A39A8C; --brasa: #FF7A1A; --ambar: #FBA23A;
}
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input {
  font-family: 'Inter', system-ui, sans-serif;
}
header[data-testid="stHeader"], footer, #MainMenu,
div[data-testid="stToolbar"], div[data-testid="stDecoration"] {display: none !important;}
.block-container {padding: 0 2.4rem 3rem; max-width: 1500px;}
@media (max-width: 700px) {.block-container {padding: 0 1rem 2rem;}}
a {color: var(--ambar);}

.nav {display: flex; justify-content: space-between; align-items: center;
      padding: 1.1rem 0; border-bottom: 1px solid var(--linea); gap: 1rem;
      flex-wrap: wrap;}
.marca {font-family: 'Fraunces', serif; font-size: 1.45rem; font-weight: 650;
        letter-spacing: -.01em; color: var(--texto);}
.marca b {color: var(--brasa); font-weight: 650;}
.nav-links {display: flex; gap: 1.4rem; font-size: .9rem; flex-wrap: wrap;}
.nav-links a {color: var(--suave); text-decoration: none;}
.nav-links a:hover {color: var(--texto);}
.franja {background: #2A1608; border: 1px solid #4A2A10; color: #FBD3A5;
         border-radius: 10px; padding: .55rem .9rem; font-size: .85rem;
         margin: 1rem 0 0;}

.hero {padding: 3.2rem 0 2.2rem; max-width: 980px;}
.antetitulo {color: var(--brasa); font-weight: 600; font-size: .8rem;
             letter-spacing: .14em; text-transform: uppercase;}
.hero h1 {font-family: 'Fraunces', serif; font-weight: 500;
          font-size: clamp(2.1rem, 4.6vw, 3.9rem); line-height: 1.05;
          letter-spacing: -.02em; color: var(--texto); margin: .6rem 0 1rem;
          padding: 0;}
.hero h1 em {font-style: normal; color: var(--ambar);}
.hero p.bajada {font-size: 1.15rem; line-height: 1.55; color: #CFC6B8;
                max-width: 760px; margin: 0;}
.cifras {display: flex; gap: 2.6rem; margin-top: 2rem; flex-wrap: wrap;}
.cifra .n {font-family: 'Fraunces', serif; font-size: 2.4rem;
           color: var(--texto); line-height: 1;}
.cifra .t {color: var(--suave); font-size: .88rem; margin-top: .35rem;
           max-width: 210px; line-height: 1.35;}

.seccion {padding-top: 2.6rem;}
.seccion h2 {font-family: 'Fraunces', serif; font-weight: 500;
             font-size: 2rem; color: var(--texto); margin: 0 0 .3rem;
             padding: 0; letter-spacing: -.01em;}
.seccion p.sub {color: var(--suave); margin: 0 0 1.1rem; max-width: 760px;}

.leyenda {display: flex; align-items: center; gap: 1rem; flex-wrap: wrap;
          margin: .2rem 0 .7rem; font-size: .85rem; color: var(--suave);}
.barra {position: relative; width: min(420px, 100%); height: 12px;
        border-radius: 6px;}
.marcas {position: relative; width: min(420px, 100%); height: 1.1rem;
         font-size: .75rem; color: var(--suave);}
.marcas span {position: absolute; transform: translateX(-50%);
              white-space: nowrap;}
.punto-foco {display: inline-block; width: 10px; height: 10px;
             border-radius: 50%; background: #fff;
             box-shadow: 0 0 0 3px rgba(255,255,255,.25);}

.panel {background: var(--superficie); border: 1px solid var(--linea);
        border-radius: 14px; padding: 1.1rem 1.2rem;}
.panel h3 {font-size: 1rem; font-weight: 600; color: var(--texto);
           margin: 0 0 .5rem; padding: 0;}
.panel p, .panel li {color: #CFC6B8; font-size: .92rem; line-height: 1.5;}
.pasos {counter-reset: paso; list-style: none; padding: 0; margin: 0;}
.pasos li {counter-increment: paso; position: relative; padding-left: 2.2rem;
           margin-bottom: .9rem;}
.pasos li::before {content: counter(paso); position: absolute; left: 0;
                   top: -.05rem; width: 1.5rem; height: 1.5rem;
                   border-radius: 50%; background: #2A1608;
                   color: var(--ambar); font-weight: 700; font-size: .8rem;
                   display: grid; place-items: center;}

.telegram {background: #17212B; border-radius: 16px; padding: 1rem;
           max-width: 420px;}
.tg-cab {display: flex; align-items: center; gap: .6rem; color: #fff;
         font-weight: 600; font-size: .92rem; margin-bottom: .8rem;}
.tg-avatar {width: 34px; height: 34px; border-radius: 50%;
            background: linear-gradient(135deg, #FF7A1A, #B3263E);
            display: grid; place-items: center; font-size: 1rem;}
.tg-cab small {display: block; color: #7D8B99; font-weight: 400;}
.tg-msg {background: #182533; border: 1px solid #22313F; color: #E9EEF2;
         border-radius: 4px 14px 14px 14px; padding: .7rem .85rem;
         font-size: .88rem; line-height: 1.5; white-space: pre-line;}
.tg-msg .link {color: #6AB3F3;}
.tg-hora {text-align: right; color: #7D8B99; font-size: .72rem;
          margin-top: .3rem;}

.etiqueta {display: inline-block; border-radius: 999px; padding: .1rem .55rem;
           font-size: .78rem; font-weight: 600;}
.etq-alarma {background: #3B1414; color: #FCA5A5;}
.etq-aviso {background: #3A2508; color: #FCD34D;}
.foco {display: flex; justify-content: space-between; gap: 1rem;
       padding: .7rem 0; border-bottom: 1px solid var(--linea);}
.foco:last-child {border-bottom: none;}
.foco .donde {color: var(--texto); font-weight: 500;}
.foco .cuando {color: var(--suave); font-size: .82rem;}
.foco .riesgo {color: var(--texto); font-variant-numeric: tabular-nums;
               text-align: right; white-space: nowrap;}

.metricas {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem;
           margin: .4rem 0 1.4rem;}
@media (max-width: 800px) {.metricas {grid-template-columns: 1fr;}}
.metrica {border-top: 2px solid var(--brasa); padding-top: .7rem;}
.metrica .n {font-family: 'Fraunces', serif; font-size: 2rem;
             color: var(--texto); line-height: 1.1;}
.metrica .t {color: var(--suave); font-size: .88rem; line-height: 1.4;}

.pie {color: var(--suave); font-size: .8rem; margin-top: 3rem;
      border-top: 1px solid var(--linea); padding-top: 1rem;
      display: flex; justify-content: space-between; gap: 1rem;
      flex-wrap: wrap;}
div[data-testid="stDataFrame"] {border: 1px solid var(--linea);
                                border-radius: 12px; overflow: hidden;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ utilidades
def num(x: float, dec: int = 0) -> str:
    """Número con formato argentino (punto de miles, coma decimal)."""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(p: float, dec: int = 1) -> str:
    """Probabilidad como porcentaje con coma decimal."""
    if p < 10 ** -(dec + 2):
        return f"menos de {num(10 ** -dec, dec)} %"
    return f"{num(p * 100, dec)} %"


def nivel_de(r: float) -> str:
    """Nivel de riesgo para un riesgo relativo al umbral."""
    return next(n for n, desde in NIVELES if r >= desde)


def corto(nombre: str) -> str:
    """Nombre corto de una localidad para rótulos."""
    return CORTOS.get(nombre, nombre)


# ------------------------------------------------------------------ datos
@st.cache_data
def riesgo_actual() -> tuple[pd.DataFrame, dict]:
    """Celdas con su probabilidad de foco y metadatos del pronóstico."""
    z = np.load(AQUI / "modelo" / "riesgo_actual.npz")
    mascara = z["etiqueta"].astype(bool)
    f, c = np.nonzero(mascara)
    umbral = float(z["umbral"])
    lat = LAT_MAX - RES * (f + 0.5)
    lon = LON_MIN + RES * (c + 0.5)
    df = pd.DataFrame({"lat": lat, "lon": lon, "prob": z["prob"][f, c]})
    df["r"] = df.prob / umbral
    loc, prov, dist = mas_cercana(lat, lon)
    df["localidad"], df["provincia"], df["km"] = loc, prov, dist
    df["nivel"] = df.r.map(nivel_de)
    df["titulo"] = [f"{corto(l)}, {p}" if d < 8 else
                    f"A {d:.0f} km de {corto(l)}, {p}"
                    for l, p, d in zip(loc, prov, dist)]
    df["detalle"] = [f"Riesgo de foco este mes: {pct(p, 1)} · {n}"
                     for p, n in zip(df.prob, df.nivel)]
    df["km2"] = (RES * 111.32 * np.cos(np.radians(lat))) * (RES * 110.57)
    imagen, caja = superficie(z["prob"], mascara, umbral)
    anio, mes = str(z["mes"]).split("-")
    meta = {"mes": str(z["mes"]), "umbral": umbral, "imagen": imagen,
            "caja": caja, "mes_texto": MESES[int(mes) - 1], "anio": anio}
    met = AQUI / "modelo" / "metricas.json"
    meta["metricas"] = json.loads(met.read_text()) if met.exists() else {}
    arq = meta["metricas"].get("arquitectura", "")
    meta["modelo"] = {"cnn": "CNN", "cnn_lstm": "CNN + LSTM",
                      "lstm": "LSTM"}.get(arq, arq.upper())
    return df, meta


@st.cache_data
def provincias() -> dict:
    """Límites provinciales (Natural Earth, simplificados)."""
    return json.loads((AQUI / "geo" / "provincias.geojson").read_text())


def clave_firms() -> str | None:
    """Clave de FIRMS desde variable de entorno o secrets de Streamlit."""
    clave = os.environ.get("FIRMS_MAP_KEY")
    if not clave:
        try:
            clave = st.secrets.get("FIRMS_MAP_KEY")
        except Exception:  # sin archivo de secrets: se sigue sin focos
            clave = None
    return clave


@st.cache_data(ttl=1800, show_spinner="Consultando focos en NASA FIRMS…")
def focos_24h() -> tuple[pd.DataFrame, str | None]:
    """Focos de las últimas 24 h y, si no se pudieron traer, el motivo."""
    clave = clave_firms()
    if not clave:
        return pd.DataFrame(), "sin_clave"
    from alertas import focos_recientes, ubicar  # import local: requests
    try:
        z = dict(np.load(AQUI / "modelo" / "riesgo_actual.npz"))
        df = ubicar(focos_recientes(clave), z)
    except Exception as e:  # FIRMS caído o clave inválida: la app sigue
        return pd.DataFrame(), f"error: {e}"
    if len(df):
        loc, prov, dist = mas_cercana(df.latitude.to_numpy(),
                                      df.longitude.to_numpy())
        df["donde"] = [f"{corto(l)}, {p}" if d < 8 else
                       f"A {d:.0f} km de {corto(l)}, {p}"
                       for l, p, d in zip(loc, prov, dist)]
        hora = df.acq_time.astype(int).map(lambda h: f"{h:04d}")
        df["hora"] = hora.str[:2] + ":" + hora.str[2:] + " UTC"
        df["titulo"] = ("Foco detectado · " + df.acq_date.astype(str) + " "
                        + df.hora)
        df["detalle"] = [
            f"{'Alarma' if n == 'ALARMA' else 'Aviso'} · {d} · riesgo de la "
            f"zona {pct(p, 1)}" for n, d, p in zip(df.nivel, df.donde, df.riesgo)]
        df = df.sort_values("riesgo", ascending=False)
    return df, None


df, meta = riesgo_actual()
alto = df[df.r >= 1]
focos, estado_focos = focos_24h()
met = meta["metricas"].get("test", {})
mes_largo = f"{meta['mes_texto']} de {meta['anio']}"

zonas = (alto.groupby(["localidad", "provincia"])
         .agg(celdas=("prob", "size"), maximo=("prob", "max"),
              muy_alto=("nivel", lambda s: int((s == "Muy alto").sum())),
              lat=("lat", "mean"), lon=("lon", "mean"))
         .reset_index().sort_values(["celdas", "maximo"], ascending=False)
         .reset_index(drop=True))
top3 = [corto(l) for l in zonas.localidad.head(3)]

# ------------------------------------------------------------------ portada
st.markdown(f"""
<div class="nav">
  <div class="marca">Patagon<b>IA</b></div>
  <div class="nav-links">
    <a href="#mapa">Mapa</a><a href="#alertas">Alertas</a>
    <a href="#modelo">Cómo funciona</a>
  </div>
</div>
<div class="franja">⚠️ Herramienta académica de apoyo: <b>no reemplaza al
Servicio Nacional de Manejo del Fuego</b>. Ante un incendio, llamá al
<b>911</b>.</div>
<div class="hero">
  <div class="antetitulo">Pronóstico de {mes_largo}</div>
  <h1>Este {meta['mes_texto']}, el riesgo de incendio se concentra cerca de
  <em>{top3[0]}</em>, <em>{top3[1]}</em> y <em>{top3[2]}</em>.</h1>
  <p class="bajada">Una red neuronal convolucional mira dónde hubo fuego el
  último mes y la historia de cada zona, y estima la probabilidad de que
  aparezca al menos un foco en cada recuadro de ~11 km de la Patagonia
  argentina. Cuando el satélite detecta un foco, un bot avisa por Telegram.</p>
  <div class="cifras">
    <div class="cifra"><div class="n">{num(len(alto))}</div>
      <div class="t">zonas de ~11 km en riesgo alto ({pct(len(alto) / len(df), 0)}
      del territorio)</div></div>
    <div class="cifra"><div class="n">{pct(met.get('recall', 0), 0)}</div>
      <div class="t">de las zonas con focos en 2024-2026 estaban marcadas
      en riesgo alto</div></div>
    <div class="cifra"><div class="n">{num(met.get('pr_auc', 0) / max(met.get('tasa_pos', 1), 1e-9), 0)}×</div>
      <div class="t">mejor que el azar para ordenar las zonas por riesgo
      (PR-AUC)</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ mapa
st.markdown("""<div class="seccion" id="mapa"><h2>Mapa de riesgo</h2>
<p class="sub">Cuanto más claro, más probable que haya un foco este mes. Pasá
el mouse para ver cada zona; elegí una del ranking para acercarte.</p></div>""",
            unsafe_allow_html=True)

if "vuelta" not in st.session_state:
    st.session_state.vuelta = 0
clave_ranking = f"ranking_{st.session_state.vuelta}"
seleccion = st.session_state.get(clave_ranking)
fila_sel = (seleccion.selection.rows[0]
            if seleccion and seleccion.selection.rows else None)

col_mapa, col_rank = st.columns([2.35, 1], gap="large")
with col_rank:
    st.markdown("<h3 style='font-size:1.05rem;margin:0 0 .2rem'>Zonas a "
                "vigilar</h3><p style='color:#A39A8C;font-size:.86rem;"
                "margin:0 0 .6rem'>Zonas en riesgo alto agrupadas por la "
                "localidad más cercana.</p>", unsafe_allow_html=True)
    provs = ["Todas las provincias"] + sorted(zonas.provincia.unique())
    prov = st.selectbox("Provincia", provs, label_visibility="collapsed",
                        on_change=lambda: st.session_state.update(
                            vuelta=st.session_state.vuelta + 1))
    vista = zonas if prov == provs[0] else zonas[zonas.provincia == prov]
    vista = vista.reset_index(drop=True)
    tabla = pd.DataFrame({
        "Cerca de": vista.localidad.map(corto),
        "Provincia": vista.provincia,
        "Zonas": vista.celdas,
        "Máximo": vista.maximo.map(lambda p: pct(p, 0))})
    st.dataframe(tabla, hide_index=True, use_container_width=True, height=470,
                 on_select="rerun", selection_mode="single-row",
                 key=clave_ranking,
                 column_config={"Zonas": st.column_config.NumberColumn(
                     help="Recuadros de ~11 km en riesgo alto")})
    elegida = vista.iloc[fila_sel] if fila_sel is not None and \
        fila_sel < len(vista) else None
    if elegida is not None and st.button("← Ver toda la Patagonia",
                                         use_container_width=True):
        st.session_state.vuelta += 1
        st.rerun()

with col_mapa:
    b1, b2 = st.columns([1, 1])
    with b1:
        st.markdown(f"""
<div class="leyenda"><div style="width:min(420px,100%)">
  <div class="barra" style="background:{degradado_css()}"></div>
  <div class="marcas"><span style="left:0;transform:none">Moderado</span>
  <span style="left:32%">Alto</span><span style="left:79%">Muy alto</span></div>
</div></div>""", unsafe_allow_html=True)
    with b2:
        hay_focos = bool(len(focos))
        ver_focos = st.toggle(
            f"Focos de las últimas 24 h ({num(len(focos))})" if hay_focos
            else "Focos de las últimas 24 h (sin datos)",
            value=hay_focos, disabled=not hay_focos)

    capas = [
        pdk.Layer("BitmapLayer", image=pdk.types.String(meta["imagen"]), bounds=meta["caja"],
                  opacity=1.0),
        pdk.Layer("GeoJsonLayer", provincias(), stroked=True, filled=False,
                  get_line_color=[237, 230, 218, 70], line_width_min_pixels=1),
        pdk.Layer("PolygonLayer", data=[{
            "poligono": FLARING, "titulo": "Zona excluida del modelo",
            "detalle": "Flaring petrolero de Vaca Muerta: el satélite ve las "
                       "antorchas de gas, no incendios."}],
            get_polygon="poligono", get_fill_color=[120, 113, 104, 28],
            get_line_color=[163, 154, 140, 90], line_width_min_pixels=1,
            stroked=True, pickable=True),
        # Capa casi invisible que da el tooltip de cada zona.
        pdk.Layer("ScatterplotLayer", data=df[["lat", "lon", "titulo",
                                               "detalle"]],
                  get_position="[lon, lat]", get_radius=5600,
                  get_fill_color=[0, 0, 0, 1], pickable=True),
    ]
    rot = pd.DataFrame([{"nombre": corto(n), "lat": la, "lon": lo}
                        for n, _, la, lo in LOCALIDADES if n in ROTULOS])
    capas += [
        pdk.Layer("ScatterplotLayer", data=rot, get_position="[lon, lat]",
                  get_radius=1, radius_min_pixels=2.5,
                  get_fill_color=[237, 230, 218, 200]),
        pdk.Layer("TextLayer", data=rot, get_position="[lon, lat]",
                  get_text="nombre", get_size=12,
                  get_color=[237, 230, 218, 215], get_pixel_offset=[7, 0],
                  get_text_anchor="'start'",
                  get_alignment_baseline="'center'",
                  font_family=pdk.types.String("Inter, sans-serif"),
                  character_set=pdk.types.String(CARACTERES),
                  font_settings={"sdf": True}, outline_width=3,
                  outline_color=[14, 13, 12, 230]),
    ]
    if ver_focos and hay_focos:
        capas += [
            pdk.Layer("ScatterplotLayer", data=focos,
                      get_position="[longitude, latitude]", get_radius=9000,
                      radius_min_pixels=9, get_fill_color=[255, 255, 255, 45]),
            pdk.Layer("ScatterplotLayer", data=focos,
                      get_position="[longitude, latitude]", get_radius=3000,
                      radius_min_pixels=4, get_fill_color=[255, 255, 255, 255],
                      get_line_color=[14, 13, 12, 255], stroked=True,
                      line_width_min_pixels=1.5, pickable=True),
        ]
    if elegida is not None:
        vista_mapa = pdk.ViewState(latitude=float(elegida.lat),
                                   longitude=float(elegida.lon), zoom=6.6)
        capas.append(pdk.Layer(
            "ScatterplotLayer",
            data=[{"lat": float(elegida.lat), "lon": float(elegida.lon)}],
            get_position="[lon, lat]", get_radius=32000, filled=False,
            stroked=True, get_line_color=[251, 162, 58, 255],
            line_width_min_pixels=2))
    else:
        vista_mapa = pdk.ViewState(latitude=-46.8, longitude=-67.4, zoom=4.25,
                                   min_zoom=3.5)
    st.pydeck_chart(pdk.Deck(
        layers=capas, map_style=pdk.map_styles.DARK_NO_LABELS,
        initial_view_state=vista_mapa,
        tooltip={"html": "<div style='font-weight:600'>{titulo}</div>"
                         "<div style='color:#CFC6B8;margin-top:2px'>{detalle}</div>",
                 "style": {"backgroundColor": "#171513", "color": "#EDE6DA",
                           "border": "1px solid #2A2622", "borderRadius": "10px",
                           "padding": "8px 10px", "fontSize": "13px",
                           "fontFamily": "Inter, sans-serif"}}),
        height=600, use_container_width=True)

# ------------------------------------------------------------------ alertas
st.markdown("""<div class="seccion" id="alertas"><h2>Alertas</h2>
<p class="sub">Cada hora se cruzan los focos que detectan los satélites con el
mapa de riesgo del mes. Si un foco cae donde el modelo esperaba fuego, es una
alarma.</p></div>""", unsafe_allow_html=True)

a1, a2, a3 = st.columns([1.25, 1, 1], gap="large")
with a1:
    if estado_focos == "sin_clave":
        cuerpo = ("<p>Para ver los focos en casi tiempo real falta cargar la "
                  "clave gratuita de NASA FIRMS (<code>FIRMS_MAP_KEY</code>). "
                  "Mientras tanto, <code>ver_demo.bat</code> muestra la app "
                  "con focos simulados.</p>")
    elif estado_focos:
        cuerpo = "<p>NASA FIRMS no respondió. Se vuelve a consultar en 30 minutos.</p>"
    elif not len(focos):
        cuerpo = ("<p>No se detectaron focos en la Patagonia argentina en las "
                  "últimas 24 horas.</p>")
    else:
        filas = []
        for _, f in focos.head(8).iterrows():
            etq = ("<span class='etiqueta etq-alarma'>Alarma</span>"
                   if f.nivel == "ALARMA" else
                   "<span class='etiqueta etq-aviso'>Aviso</span>")
            filas.append(
                f"<div class='foco'><div>{etq} <span class='donde'>{f.donde}"
                f"</span><div class='cuando'>{f.acq_date} · {f.hora}</div></div>"
                f"<div class='riesgo'>{pct(f.riesgo, 1)}<div class='cuando'>"
                f"riesgo de la zona</div></div></div>")
        extra = (f"<p class='cuando'>Y {num(len(focos) - 8)} más.</p>"
                 if len(focos) > 8 else "")
        cuerpo = "".join(filas) + extra
    st.markdown(f"<div class='panel'><h3>Focos de las últimas 24 horas</h3>"
                f"{cuerpo}</div>", unsafe_allow_html=True)

with a2:
    if len(focos):
        f = focos.iloc[0]
        ej_nivel = "🔴 ALARMA" if f.nivel == "ALARMA" else "🟠 Aviso"
        ej_donde, ej_hora = f.donde, f"{f.acq_date} {f.hora}"
        ej_riesgo, ej_lat, ej_lon = pct(f.riesgo, 0), f.latitude, f.longitude
    else:
        g = df.sort_values("prob", ascending=False).iloc[0]
        ej_nivel, ej_donde = "🔴 ALARMA", g.titulo
        ej_hora, ej_riesgo = "2026-12-02 15:30 UTC", pct(g.prob, 0)
        ej_lat, ej_lon = g.lat, g.lon
    st.markdown(f"""
<div class="telegram">
  <div class="tg-cab"><div class="tg-avatar">🔥</div>
    <div>PatagonIA alertas<small>bot</small></div></div>
  <div class="tg-msg">{ej_nivel}: foco detectado por satélite
📍 {ej_donde}
<span class="link">{ej_lat:.3f}, {ej_lon:.3f} · ver en el mapa</span>
🕒 {ej_hora}
Riesgo pronosticado para la zona en {meta['mes_texto']}: {ej_riesgo}</div>
  <div class="tg-hora">Mensaje de ejemplo</div>
</div>""", unsafe_allow_html=True)

with a3:
    st.markdown("""
<div class="panel"><h3>Cómo funciona el bot</h3>
<ol class="pasos">
<li>Cada hora consulta los focos VIIRS de NASA FIRMS de las últimas 24 h.</li>
<li>Descarta el flaring petrolero y las fuentes de calor fijas, y ubica cada
foco en el mapa de riesgo del mes.</li>
<li>Avisa por Telegram: <b>todas las alarmas</b> (foco en zona de riesgo alto)
y hasta 5 avisos por hora, sin repetir focos ya avisados.</li>
</ol></div>""", unsafe_allow_html=True)

hist = AQUI / "estado" / "alertas.csv"
if hist.exists():
    with st.expander("Historial de alertas enviadas"):
        h = pd.read_csv(hist).tail(300).iloc[::-1]
        st.dataframe(pd.DataFrame({
            "Fecha": h.acq_date, "Hora (UTC)": h.acq_time.map(
                lambda t: f"{int(t):04d}"[:2] + ":" + f"{int(t):04d}"[2:]),
            "Nivel": h.nivel.str.capitalize(),
            "Riesgo de la zona": h.riesgo.map(lambda p: pct(p, 1)),
            "Lat": h.latitude.round(3), "Lon": h.longitude.round(3)}),
            hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ modelo
st.markdown("""<div class="seccion" id="modelo"><h2>Cómo funciona</h2>
<p class="sub">Qué mira el modelo, cómo se midió y qué no hay que pedirle.</p>
</div>""", unsafe_allow_html=True)

azar = met.get("tasa_pos", 0)
st.markdown(f"""
<div class="metricas">
  <div class="metrica"><div class="n">2012 → 2026</div><div class="t">Entrenado
  con 2012-2021, elegido con 2022-2023 y medido una sola vez en enero de 2024
  a noviembre de 2026, años que nunca vio.</div></div>
  <div class="metrica"><div class="n">{num(met.get('pr_auc', 0), 2)}</div>
  <div class="t">PR-AUC en esos años. Una regla al azar da {num(azar, 3)}: los
  focos son raros (~0,5 % de las zonas por mes).</div></div>
  <div class="metrica"><div class="n">{num(meta['metricas'].get('parametros', 0))}</div>
  <div class="t">parámetros de la red ({meta['modelo']}). Exportada también a
  TensorFlow Lite ({num(meta['metricas'].get('kb_tflite', 0))} KB).</div></div>
</div>""", unsafe_allow_html=True)

m1, m2 = st.columns([1, 1.15], gap="large")
with m1:
    st.markdown("""
<div class="panel"><h3>Qué mira</h3>
<p>Los focos del último mes en un recuadro de ~165 × 165 km alrededor de cada
zona, si hay tierra o mar, y cuántas veces hubo fuego ahí en ese mes del año
(la climatología). La convolución aprende patrones espaciales: un foco
aislado no pesa lo mismo que un frente.</p>
<h3 style="margin-top:1rem">Qué no es</h3>
<p>Las etiquetas son <b>detecciones satelitales</b>, no incendios confirmados:
incluyen quemas agrícolas, y se pierden focos bajo nubes o humo. No usa el
pronóstico del tiempo (probamos agregar clima y no mejoró). Es un trabajo
académico y <b>no reemplaza al Servicio Nacional de Manejo del Fuego</b>.</p>
</div>""", unsafe_allow_html=True)

with m2:
    comp = AQUI / "modelo" / "comparacion.json"
    if comp.exists():
        c = pd.DataFrame(json.loads(comp.read_text())).T
        c.index = [i.replace(" sin clima", "") for i in c.index]
        c = (c[["pr_auc"]].astype(float).sort_values("pr_auc", ascending=False)
             .reset_index().rename(columns={"index": "Modelo"}))
        c["en_uso"] = c.Modelo == meta["modelo"]
        c["texto"] = c.pr_auc.map(lambda v: num(v, 3))
        base = alt.Chart(c).encode(
            y=alt.Y("Modelo:N", sort=None, title=None,
                    axis=alt.Axis(labelColor="#EDE6DA", labelFontSize=13,
                                  domain=False, ticks=False, labelPadding=8)),
            x=alt.X("pr_auc:Q", title=None, axis=None,
                    scale=alt.Scale(domain=[0, float(c.pr_auc.max()) * 1.18])))
        barras = base.mark_bar(cornerRadiusEnd=5, height=22).encode(
            color=alt.condition("datum.en_uso", alt.value("#FF7A1A"),
                                alt.value("#3A342E")))
        textos = base.mark_text(align="left", dx=6, fontSize=13).encode(
            text="texto:N",
            color=alt.condition("datum.en_uso", alt.value("#FBA23A"),
                                alt.value("#A39A8C")))
        st.markdown("<h3 style='font-size:1rem;margin:0 0 .4rem'>Contra qué "
                    "se comparó</h3><p style='color:#CFC6B8;font-size:.92rem'>"
                    "PR-AUC en 2024-2026 (más es mejor). La CNN, que usa la "
                    "app, le gana a repetir el mes anterior (persistencia), "
                    "al promedio histórico (climatología) y a un XGBoost; "
                    "agregarle memoria con una LSTM no la mejoró.</p>",
                    unsafe_allow_html=True)
        st.altair_chart(
            (barras + textos).properties(height=250, background="transparent")
            .configure_view(stroke=None), use_container_width=True)
        st.markdown("<p style='color:#A39A8C;font-size:.8rem;margin-top:-.4rem'>"
                    "Redes: ensamble de 3 entrenamientos (semillas 42, 7 y "
                    "2026).</p>", unsafe_allow_html=True)

st.markdown(f"""
<div class="pie">
  <div>PatagonIA · Trabajo final de IA y Aprendizaje Automático II · UCA
  Rosario, 2026 · Grupo 3: Juan Cruz Chocobares, Agustín Formenti y Victoria
  Ortiz.</div>
  <div>Datos: NASA FIRMS (VIIRS) · Mapa base © OpenStreetMap, © CARTO ·
  Pronóstico de {mes_largo}.</div>
</div>""", unsafe_allow_html=True)
