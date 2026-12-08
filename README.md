# GDP Chile: ciclo mundial y commodities

Investigación exploratoria realizada el 27-11-2026. Objetivo: replicar la métrica de cuatrienios móviles del gráfico de Óscar Landerretche y evaluar cuánto cambia el crecimiento real por habitante al ajustar por condiciones externas, incluyendo el efecto indirecto de los commodities sobre sectores no mineros.

## Archivos

- `imacec_commodities.py`: modelo mensual, incluye las observaciones de IMACEC, población y CTOT como datos embebidos.
- `imacec_commodities_series.csv`: series mensuales observadas, ajustadas y de sensibilidad.
- `imacec_chile_ajustado_commodities.png`: gráfico mensual.
- `imacec_ciclo_mundial.py`: segundo modelo anual, depende del CSV mensual e incluye la serie de crecimiento mundial.
- `imacec_ciclo_mundial_series.csv`: resultados anuales, variables de regresión y especificaciones alternativas.
- `imacec_ciclo_mundial.png`: gráfico con ajuste conjunto.
- `fetch_external_data.py`: descarga y construye el panel trimestral de variables externas oficiales (FRED, OECD SDMX, World Bank WDI, BIS, DBnomics/FMI y pesos UN Comtrade 2007).
- `datos_externos_trimestrales.csv` y `datos_externos_metadata.json`: snapshot reproducible (1995Q1–2026Q3) y metadatos de fuentes, ponderadores y cobertura.
- `imacec_soe_trimestral.py`: modelo trimestral de economía pequeña y abierta (**SVAR-SOE** con exogeneidad en bloque, descomposición histórica, valores de Shapley en los 120 ordenamientos de Cholesky, FEVD con prueba nula Monte Carlo, bootstrap de 400 réplicas, ARDL/ECM y Proyecciones Locales de Jordà).
- `imacec_soe_series.csv`, `imacec_soe_robustez.csv` y `imacec_soe_diagnosticos.json`: series trimestrales, matriz de robustez (16 especificaciones) y diagnósticos econométricos.
- `imacec_soe_contrafactual.png` y `imacec_soe_descomposicion_irf.png`: gráficos principales del contrafactual trimestral, canales externos, FEVD e impulsos-respuesta.
- `requirements.txt`: versiones de las dependencias utilizadas en la reproducción local.

Los dos scripts originales (`imacec_commodities.py` y `imacec_ciclo_mundial.py`) conservan el contenido de la primera iteración (SHA-256 verificado). Los CSV y PNG fueron generados en Windows con `uv` en un entorno aislado.

## Reproducción

Ejecutar desde esta carpeta:

```powershell
# 1. Modelos originales (baseline)
uv run --no-project --with-requirements requirements.txt python imacec_commodities.py
uv run --no-project --with-requirements requirements.txt python imacec_ciclo_mundial.py

# 2. Modelo trimestral SVAR-SOE (usa datos_externos_trimestrales.csv offline; opcionalmente refrescar fuentes)
uv run --no-project --with-requirements requirements.txt python fetch_external_data.py
uv run --no-project --with-requirements requirements.txt python imacec_soe_trimestral.py
```

Los scripts originales no descargan datos de Internet al ejecutarse. `imacec_soe_trimestral.py` corre completamente offline a partir de `imacec_commodities_series.csv` y `datos_externos_trimestrales.csv`; `fetch_external_data.py` vuelve a consultar las APIs públicas oficiales cuando se requiere actualizar el snapshot.

## Fuentes y cobertura

- Banco Central de Chile (BDE): IMACEC total, serie F032.IMC.IND.Z.Z.EP18.Z.Z.0.M; IMACEC no minero, F032.IMC.IND.Z.Z.EP18.N03.Z.0.M. Enero 1996 a septiembre 2026.
  https://si3.bcentral.cl/siete/ES/Siete/Cuadro/CAP_CCNN/MN_CCNN76/CCNN2018_IMACEC_01_A?idSerie=F032.IMC.IND.Z.Z.EP18.Z.Z.0.M
  https://si3.bcentral.cl/siete/ES/Siete/Cuadro/CAP_CCNN/MN_CCNN76/CCNN2018_IMACEC_01_A?idSerie=F032.IMC.IND.Z.Z.EP18.N03.Z.0.M
- INE, población estimada/proyectada base Censo 2024, publicada por BDE; serie F049.POB.STO.INE1.01.A. Interpolación logarítmica entre estimaciones anuales al 30 de junio.
  https://si3.bcentral.cl/siete/ES/Siete/Cuadro/CAP_ESTADIST_GENERO/MN_GENERO1/ED_DEM_PNSEXA_2?idSerie=F049.POB.STO.INE1.01.A
- FMI, Commodity Terms of Trade (CTOT), Chile, exportaciones netas ponderadas por PIB, pesos fijos. DBnomics IMF/PCTOT/M.CL.xm_gdp.R_FW_IX. Datos utilizados desde julio 1993 hasta marzo 2025, redondeados a cuatro decimales. No se extrapolan meses posteriores.
  https://api.db.nomics.world/v22/series/IMF/PCTOT/M.CL.xm_gdp.R_FW_IX?observations=1
- Banco Mundial, WDI, crecimiento real del PIB mundial, NY.GDP.MKTP.KD.ZG. Serie 1996–2025 incorporada desde la publicación secundaria Groundfact (snapshot 2026-08-09 según el script). El modelo conjunto usa años completos hasta 2024.
  https://data.worldbank.org/indicator/NY.GDP.MKTP.KD.ZG
  https://groundfact.com/world/indicators/gdp_growth

## Metodología

Para cada mes se calcula el IMACEC dividido por la población mensual. La métrica es 100 * [(promedio de los últimos 48 meses / promedio de los 48 meses anteriores)^(1/4) - 1]. No corresponde exactamente a un mandato presidencial ni al crecimiento interanual puntual.

1. Modelo mensual: OLS de diferencias logarítmicas mensuales del IMACEC per cápita; cambios logarítmicos del CTOT agrupados en rezagos 0–2, 3–5, 6–11 y 12–23 meses; estacionalidad mensual, tendencia lineal, errores HAC (12 rezagos). Se excluye 2020–2021 del entrenamiento, pero se aplica la contribución estimada a esos años. 326 observaciones por regresión. La trayectoria ajustada resta la contribución acumulada de los precios en logaritmos.
2. Modelo anual: OLS de cambios logarítmicos de promedios anuales de IMACEC per cápita; CTOT contemporáneo y rezagado un año, desviación del crecimiento mundial respecto a 1998–2019 (referencia geométrica 3,10845 %), tendencia lineal y errores HAC (1 rezago). 25 observaciones; 2020–2021 excluidos del ajuste base. Se incluyen alternativas con pandemia y sin tendencia. No se interpola el PIB mundial. Los puntos anuales se comparan en diciembre.

## Resultados principales reproducidos

IMACEC total per cápita, % anualizado. Las columnas de ajuste anual y mensual por commodities proceden de regresiones distintas; no son intercambiables.

| Fin de período | Observado | Solo CTOT mensual | Solo CTOT anual | CTOT + mundo anual |
|---|---:|---:|---:|---:|
| Dic. 2008 | 4,46 | 2,85 | 2,34 | 2,48 |
| Dic. 2013 | 3,12 | 2,84 | 2,81 | 3,16 |
| Dic. 2017 | 1,74 | 1,90 | 1,92 | 1,91 |
| Dic. 2023 | 0,28 | -0,10 | -0,21 | 0,35 |
| Dic. 2024 | 1,43 | consultar CSV | 0,98 | 1,27 |
| Mar. 2025 | 1,56 | 1,25 | N/D | N/D |
| Sep. 2026 | 1,42 | N/D | N/D | N/D |

Coeficiente de crecimiento mundial (controlando por CTOT y tendencia): 0,4927 total (p=0,053), 0,4503 no minero (p=0,141). R² anual conjunto: 57,68 % y 55,65 %, respectivamente.

Entre 2008 y 2023, la caída observada del crecimiento total es 4,18 pp; bajo el ajuste anual conjunto es 2,13 pp. La diferencia de 2,05 pp equivale a ~49 % de la caída observada, pero no debe interpretarse como proporción causal atribuible al exterior.

## Interpretación y límites

- El IMACEC no minero está expuesto a commodities mediante inversión minera, proveedores, construcción, demanda doméstica, política fiscal, tipo de cambio y financiamiento.
- Los ajustes son asociaciones econométricas, no contrafactuales causales identificados ni estimaciones de PIB potencial.
- El modelo anual tiene una muestra pequeña. La tendencia lineal puede absorber efectos externos persistentes. La magnitud del ajuste depende de la especificación: incluyendo 2020–2021, el total ajustado de diciembre 2023 cambia de 0,35 % a 1,23 %.
- El CTOT ponderado por PIB no es un precio del cobre ni un índice de precios de exportaciones convencional. Su interpretación depende de la metodología del FMI.
- La actividad mundial puede impulsar simultáneamente los precios y la demanda de exportaciones. Incluir ambas variables reduce el doble conteo mecánico, pero no resuelve endogeneidad ni identifica causalmente los shocks.
- No se recuperó un CTOT posterior a marzo de 2025; no se rellenaron datos faltantes. La serie mundial proviene de una publicación secundaria, no de una extracción directa archivada de WDI.

## Segunda iteración: modelo trimestral SVAR-SOE (`imacec_soe_trimestral.py`)

### Fuentes adicionales (oficiales, sin clave de API)

- **FRED:** precio global del cobre (`PCOPPUSDM`), petróleo Brent (`POILBREUSDM`), IPC EE. UU. (`CPIAUCSL`; brecha de octubre 2025 interpolada en log-IPC y documentada en `datos_externos_metadata.json`), tasa real de EE. UU. a 10 años de la Fed de Cleveland (`REAINTRATREARAT10Y`), `VIXCLS`, y PIB real trimestral de EE. UU. (`GDPC1`), Eurozona (`CLVMNACSCAB1GQEA19`), Japón (`JPNRGDPEXP`), Corea (`NGDPRSAXDCKRQ`) y Brasil (`NGDPRSAXDCBRQ`).
- **BIS SDMX:** índice amplio nominal del dólar estadounidense (`WS_EER/M.N.B.US`, 1994–2026).
- **OECD SDMX QNA:** crecimiento trimestral real del PIB de G20 y China (`DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_G20`, China oficial desde 2011Q1; G20 sin interpolación desde 1997Q2).
- **World Bank WDI:** crecimiento real anual del PIB (`NY.GDP.MKTP.KD.ZG`), usado para la retroproyección de flujo anual (Boot–Feibes–Lisman truncada en 2010) de China pre-2011.
- **UN Comtrade (2007):** ponderadores fijos de exportaciones de bienes de Chile para 6 socios principales (cobertura 70,54 %: Eurozona 29,59 %, China 21,67 %, EE. UU. 17,90 %, Japón 15,51 %, Corea 8,32 % y Brasil 7,01 %).

### Metodología SVAR-SOE

- **Agregación trimestral exacta:** promedio aritmético trimestral del IMACEC per cápita mensual (1996Q1–2026Q3). En los cierres de trimestre, la métrica móvil de 16 trimestres vs. los 16 anteriores reproduce exactamente la métrica de 48 meses del baseline (error $< 10^{-10}$ pp).
- **SVAR con exogeneidad en bloque (`p_ext = 2`, `p_dom = 4`, muestra estimada 1997Q2–2026Q2, $N_{\text{est}} = 109$ trimestres no pandémicos):** el bloque externo (socios comerciales, cobre real, Brent real, cambio en tasa real de EE. UU. y factor de estrés financiero USD/VIX) evoluciona sin retroalimentación desde Chile. Los 4 rezagos domésticos eliminan la autocorrelación estacional residual (`Ljung-Box(4) p = 0,723` total / `0,703` no minero) y minimizan el AIC en muestra común.
- **Rango de identificación (tendencia vs. desaceleración de socios):** la especificación principal (`trend_mode="chile_only"`) incluye tendencia lineal solo en la ecuación de Chile (resulta nula: $t = -0{,}44$ total y $t = -0{,}03$ no minero) para proteger contra una caída doméstica tendencial mientras mantiene la desaceleración secular de socios/China en el bloque externo. La cota inferior (`trend_mode="both"`) remueve tendencia en ambos bloques para aislar solo shocks cíclicos.
- **Controles cruzados:** valores exactos de **Shapley sobre los 120 ordenamientos de Cholesky** (la suma conjunta externa es invariante al orden dentro de $10^{-15}$), **FEVD** estándar ($0\dots h-1$) con prueba nula Monte Carlo (300 réplicas sin efecto externo), bootstrap residual de 400 réplicas, **ARDL(4, 11Q)** + test ECM de cointegración (sin evidencia de cointegración: $F = 2{,}19\text{–}3{,}75$) y **Proyecciones Locales de Jordà** ($h = 0\dots 20$ trimestres excluyendo ventanas que cruzan 2020–2021).

### Resultados principales SVAR-SOE (IMACEC total y no minero)

| Especificación (IMACEC total per cápita) | 2008Q4 | 2013Q4 | 2023Q4 | 2026Q2 | Caída 08→23 explicada | Caída 13→23 explicada |
|---|---:|---:|---:|---:|---:|---:|
| **Observado (BCCh / INE)** | **4,46 %** | **3,12 %** | **0,28 %** | **1,46 %** | — | — |
| **SVAR-SOE Principal (6 socios Comtrade 07, tend. solo Chile)** | **2,37 %** | **2,92 %** | **1,39 %** | **3,07 %** | **76,6 %** `[45,2–102,1]` | **46,1 %** `[8,3–80,1]` |
| SVAR-SOE Cota inferior (ambos bloques sin tendencia: solo ciclo) | 3,24 % | 3,17 % | 0,55 % | 1,90 % | 35,6 % | 7,6 % |
| SVAR-SOE con PIB G20 OECD (cero retroproyección China) | 2,94 % | 3,19 % | 0,90 % | 2,43 % | 51,1 % | 19,1 % |
| SVAR-SOE con $p_{\text{ext}}=4, p_{\text{dom}}=4$ | 2,44 % | 3,22 % | 1,15 % | 2,36 % | 69,1 % | 27,1 % |
| SVAR-SOE con IMF CTOT oficial (hasta 2025Q1) | 2,38 % | 3,01 % | 1,63 % | 3,19 %* | 81,9 % | 51,3 % |
| ARDL(4, 11Q) dinámico con tendencia en Chile | 2,57 % | 2,76 % | 0,57 % | 2,15 % | 52,2 % | 22,9 % |

*\*Último trimestre disponible en CTOT oficial: 2025Q1. La tabla completa (total y no minero) está en `imacec_soe_robustez.csv`.*

- **IMACEC no minero:** el bloque externo explica **86,9 %** de la caída 2008→2023 en el principal (`IC 90 %: [54,4 %, 115,8 %]`; cota cíclica inferior **35,9 %**) y **56,0 %** de 2013→2023 (`cota inferior 9,0 %`), con $R^2$ parcial externo de **27,2 %** y FEVD de crecimiento a 16 trimestres de **27,1 %** (por encima del percentil 95 de la simulación nula sin efecto externo: 24,2 % y 23,6 %). En niveles acumulados a 16 trimestres, el FEVD corregido por sesgo alcanza **43,0 %** (total) y **48,3 %** (no minero).
- **Aporte por canal externo (Shapley sobre 120 órdenes, caída 2008→2023):** socios comerciales **+1,61 pp** total / **+2,11 pp** no minero; cobre real **+1,14 pp** total / **+1,41 pp** no minero (canal #1 en 2013→2023 con +0,73 pp total / +0,91 pp no minero); estrés financiero/USD **+0,25 pp**; petróleo Brent **+0,15 pp**; tasa real EE. UU. **+0,06 pp**.

![Contrafactual SVAR-SOE trimestral](imacec_soe_contrafactual.png)

![Descomposición de canales Shapley, FEVD e impulsos-respuesta](imacec_soe_descomposicion_irf.png)

## Próxima iteración (posibles extensiones)

- Incorporar bloque doméstico ampliado con inversión fija desagregada (maquinaria vs. construcción; minera vs. no minera), tipo de cambio real, tasa real UF a 10 años e índices de incertidumbre/confianza (EPU/IMCE).
- Agregar un benchmark internacional mediante Control Sintético ajustado por CTOT país-específico y Synthetic DiD (SDID) con corte pre-estallido (2018 / 2019Q3).
- No usar modelos macro agregados para atribuir causalmente reformas internas específicas ni diferencias entre gobiernos.

Literatura de referencia: FMI, *End of the Supercycle* (WP 15/242, 2015), *Mining Spillovers in Chile* (WP 17/177, 2017); OCDE, *Economic Survey: Chile* (2018); Banco Central de Chile, Documentos de Trabajo N° 753 (Pedersen, 2015), N° 773 (Fornero, Kirchner y Yany, 2014), N° 883 (Becerra y Sagner, 2020) y N° 1085 (Gillmore et al.).
