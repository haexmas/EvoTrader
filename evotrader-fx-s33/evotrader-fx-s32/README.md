# evotrader-fx-s32 (`S-0032`: BIS Daily Policy Rates + CFTC Disaggregated TFF + `10:00-NY` Hysteresis)

Komplettes, vorregistrierbares Forschungspaket fuer **`S-0032`** auf Basis eures Pre-Holdout-Dukascopy-Stores (`dukascopy_fx20y_preholdout`, strikt `<= 2025-06-30`).

## Kern-Architektur

1. **`macro_fetchers.py` – Cutoff-bounded Makro-Adapter mit hartem `2025-06-30`-Ende:**
   - **BIS `WS_CBPOL` Tages-Leitzinsen (`US, XM, GB, JP, AU, CA, CH, NZ`):** Unterstuetzt SDMX-REST-CSV, `WS_CBPOL_csv_flat.zip` und `WS_CBPOL_csv_col.zip` sowie lokalen Datei-Drop-in. Jede Beobachtung `D` wird erst ab `D + 8` Kalendertagen freigeschaltet; das ist ein konservativer Datums-Puffer fuer den BIS-Mittwochs-Release-Rhythmus, keine historische Vintageregel.
   - **Disaggregierter `CFTC TFF` Report (`2006–2025`):** Streamt `fut_fin_txt_2006_2016.zip` und `fut_fin_txt_2017..2025.zip` zeilenweise, verwirft Nach-Cutoff-Zeilen vor dem numerischen Parsing, ordnet alle 7 CME-Hauptkontrakte (inkl. `NZD` `112741` und `GBP` `096742` ueber den Namenswechsel hinweg) zu und trennt institutionellen Fluss (`Asset Manager - Dealer`) von spekulativer Ueberfuellung (`Leveraged Funds` 52w-Z-Score, `+7` Kalendertage Verfuegbarkeits-Puffer fuer Feiertags-Releases).
2. **`panel_builder.py` – Kausales `10:00 America/New_York`-Tagespanel:**
   - Alle 7 Paare (`EURUSD, GBPUSD, AUDUSD, NZDUSD, USDCAD, USDCHF, USDJPY`) sind einheitlich in Richtung `Nicht-USD / USD` normiert.
   - Features an Tag `d` lesen ausschliesslich das um `10:00:00 NY` abgeschlossene 24h-Fenster (`pre10_close` der `09:00..10:00 NY`-Kerze); gehandelt wird zu `Open` und Halbspread `S / 2` der `10:00..11:00 NY`-Kerze.
   - Enthaelt einen globalen Safe-Haven-Volatilitaetssensor (`g_jpy_chf_stress`) aus den JPY- und CHF-Paaren.
3. **`simulator.py` & `cma_hysteresis.py` – Dollar-neutraler 14-Gen-Hysterese-Agent:**
   - Kann pro Tag `0 %` (`Flat`), `50 %` (1 Long/Short-Paar à `±0.25`) oder `100 %` (2 Paare à `±0.25`) Brutto-Exposure einnehmen.
   - **Portfolio-Gewichts-Komitee:** Alle 5 `sep-CMA-ES`-Seeds fuehren ihre eigene Hysterese-Zustandsmaschine aus; die Mittelung ihrer Zielgewichte bewahrt die Dollar-Neutralitaet exakt und senkt den Umschlag bei Uneinigkeit.
4. **`preflight.py` & `walk_forward.py` – Schocktests, Carry-Haircut-Stress & Projekt-DSR:**
   - Kombinierter Preis-, BIS-Zins- und TFF-Zukunftsschocktest (`0` geaenderte Vergangenheitswerte).
   - Stresstest mit `1.25x` Transaktionskosten **zuzueglich `50 bps/Jahr` auf die gesamte gehaltene Brutto-Exponierung** (`0.005` annualer Haircut bei 100 % Brutto-Exposure).

## Preregistrierte Zählung und Zeitgrenzen

- `K_project = 208`: 206 unterschiedliche Register-Konfigurationen mit gespeicherten Ergebnissen bis einschließlich S-0031 plus die zwei vorregistrierten S-0032-Arme. Es wird kein Korrelationsrabatt abgezogen.
- BIS-Verfügbarkeit ist als Beobachtungsdatum plus acht Kalendertage implementiert. Das ist eine konservative date-level Annahme, keine historische Veröffentlichungsvintage.
- Der TFF-Report erhält sieben Kalendertage Verzögerung. Der Entwicklungsdatensatz endet strikt vor 2025-07-01.
- Seit dem 2026-12-23 kennt der Code die verspäteten CFTC-Termine und eine Handelbarkeitsmaske ohne Blick auf den Folgetag. Die registrierten Studien S-0032 und S-0033A/B sowie der Dry-Run rechnen weiter mit den alten Konventionen, damit ihre Ergebnisse reproduzierbar bleiben. Einzelheiten stehen unter „Korrekturen vor dem Post-Mortem“.
- Die S-0032-Karte wurde vor dem Lauf im privaten FWBG-Register angelegt. Beide Arme werden beim Walk-forward registriert.
- Der Holdout ab 2025-07-01 bleibt gesperrt. Er wird erst nach abgeschlossener Datenerfassung bis zum vorab festgelegten Ende 2026 und nur nach Bestehen aller Entwicklungs-Gates betrachtet.

`macro_fetchers.py` enthält beide Quellenparser in einer Datei, damit der gemeinsame Cutoff und die Verfügbarkeitskonvention an einer Stelle bleiben. Wenn eine Quelle abweicht oder ein dritter Adapter hinzukommt, wird der Code in BIS- und CFTC-Module geteilt.

`walk_forward.py` hält Fold-Erzeugung, Arm-Orchestrierung und Ergebnisbericht zusammen, weil diese drei Teile denselben Fold- und DSR-Kontext brauchen. Bei Hinzunahme weiterer Studienarme wird die Ergebnisaggregation in ein separates Modul ausgelagert.

Setze `FWBG_WORKSPACE` vor dem Lauf in der Shell auf den privaten FWBG-Workspace-Pfad.

## Schnellstart

```bash
uv sync --extra dev --extra jit
uv run pytest

# Schritt 1: BIS-Tageszinsen & CFTC-TFF bis 2025-06-30 abrufen und auditieren
uv run python scripts/fetch_s32_macro.py \
  --macro-dir "$FWBG_WORKSPACE/data/evotrader/fx_s32_macro" \
  --registered-s32-lag

# Schritt 2: vorregistrierten Walk-Forward S-0032 (2014-2025H1) starten
FWBG_WORKSPACE="$FWBG_WORKSPACE" uv run python scripts/run_s32_study.py \
  --dukascopy-dir "$FWBG_WORKSPACE/data/evotrader/dukascopy_fx20y_preholdout" \
  --macro-dir "$FWBG_WORKSPACE/data/evotrader/fx_s32_macro" \
  --output-dir "$FWBG_WORKSPACE/test_results/fx_s32_tff_bis_hysteresis" \
  --prior-project-arms 206
```

---

## S-0033 Erweiterung (`v0.2.0`): Zweistufige Kostenrealismus- & Ursachenanalyse

Setzt den zweistufigen Forschungsplan ohne Holdout-Verbrauch (`< 2025-07-01`) um. Die C1-C4-Werte sind generische, modellierte Stressannahmen; ohne festgelegten Zielbroker sind sie keine Broker-Kalibrierung.

### Stufe 1 (Vorregistriert, `0` Neutraining): `run_s33a_frozen_cost_audit.py`
Prüft das **eingefrorene `T-000251`-Komitee** (`cma_committee_genomes.npz`) gegen fünf feste Kosten- und Übernacht-Finanzierungsfälle (`C0` Reproduktions-Check bis `C4` `11:00-NY`-Delay & Option-Cut-Slippage), inklusive:
- Näherungsweisem `T+2`- bzw. `T+1`-Valutakalender auf Wochentagsbasis; Währungsfeiertage sind nicht abgebildet,
- `ACT/360`- vs. `ACT/365`-Geldmarktkonventionen, Cross-Currency-Basis und asymmetrischen Broker-Tom-Next-Markups,
- Paar-spezifischen Mindestspreads, `10:00..11:00-NY`-H1-Range-Slippage & numerischer Break-Even-Grenze,
- Eingefrorener **Leave-One-Currency-Out (LOCO)**- und **Makro-Regime-Fragilität** (Prioritäten 1 & 4).

```bash
uv run python scripts/run_s33a_frozen_cost_audit.py \
  --dukascopy-dir "$FWBG_WORKSPACE/data/evotrader/dukascopy_fx20y_preholdout" \
  --macro-dir "$FWBG_WORKSPACE/data/evotrader/fx_s32_macro" \
  --frozen-genomes-npz results/s32_development_2014_2025h1/cma_committee_genomes.npz \
  --output-dir "$FWBG_WORKSPACE/test_results/fx_s33a_frozen_cost_audit" \
  --prior-project-arms 208 \
  --register-fwbg
```

### Stufe 2 (Explorativ markiert, erst NACH Stufe 1): `run_s33b_exploratory_ablations.py`
Prüft die S-0033A-Zusammenfassung auf eingefrorene Genome, bestandenen C0-Abgleich, unverändertes K und geschlossenen Holdout. Danach erhöht Stufe 2 `K_project` für alle `12` neuen Diagnose-Varianten transparent von `208` auf `220`:
- **Priorität 3 (Nutzen der Evolution):** Vergleicht `T-000251` auf identischen Features mit konstanter `74,9 %`-Exposition, kausaler 60d-Volatilitätssteuerung (`2,57 %` Ziel-Vol), Score-Dispersions-Gate und täglichem Top-3/Bottom-3-Rangpuffer ohne CMA.
- **Priorität 2 (Kontrollierte Ablationsleiter `S-0031 → S-0032`):** Trennt `alpha=25 → 250`, `+NZD` (6 → 7 Paare), `+BIS-Zinsniveau`, `+BIS-60d-Zinsänderung`, `+TFF-Institutionen-Flow`, `+TFF-Leveraged-Crowding` sowie CMA ohne TFF vs. CMA ohne nichtlineare Stress-/Crowding-Gates.

```bash
uv run python scripts/run_s33b_exploratory_ablations.py \
  --dukascopy-dir "$FWBG_WORKSPACE/data/evotrader/dukascopy_fx20y_preholdout" \
  --macro-dir "$FWBG_WORKSPACE/data/evotrader/fx_s32_macro" \
  --frozen-genomes-npz results/s32_development_2014_2025h1/cma_committee_genomes.npz \
  --stage1-summary-json "$FWBG_WORKSPACE/test_results/fx_s33a_frozen_cost_audit/cost_audit_summary.json" \
  --output-dir "$FWBG_WORKSPACE/test_results/fx_s33b_exploratory_ablations" \
  --prior-project-arms 208 \
  --confirm-stage1-completed \
  --register-fwbg
```

### Optionaler Vorab-Check für Priorität 5 (ohne Renditeberechnung): `audit_s33c_universe_readiness.py`
Prüft reine Daten-, `10:00-NY`-Spread- und TFF-Verfügbarkeit für Erweiterungskandidaten (`NOK, SEK, MXN, BRL, ZAR, PLN, CZK, SGD`) vor `2025-07-01`.

### S-0033D Vorab-Dry-Run (kein Holdout-Zugriff)
Prüft das eingefrorene `fold_2025H1`-Komitee von `T-000251` unter `C0_S32_RECONCILE` gegen den gespeicherten Wert `-3.2784917575 bps/Woche`. Der Lauf akzeptiert ausschließlich die fest codierte Vor-Holdout-Grenze `2025-07-01`, nutzt nur vollständige lokale Makro-Caches und trainiert keine Parameter neu.

Die H1-Dateien `<PAAR>_HOUR_1.csv` haben die Spalten `T,O,H,L,C,S`: `T` in UTC, `O/H/L/C` als Mittelkurs aus Bid und Ask, `S` als Ask minus Bid am **Kerzenschluss**. Am 2026-12-23 wurden Kurse und Makrodaten neu von Dukascopy, BIS und CFTC geladen; der Dry-Run traf den Referenzwert mit einer Abweichung unter `1e-12` bps/Woche. Mit dem Spread zur Kerzeneröffnung verfehlt er ihn (`-3.3868`).

```bash
uv run python -m evotrader_fx_s32.s33d_preholdout_dry_run \
  --dukascopy-dir "$FWBG_WORKSPACE/data/evotrader/dukascopy_fx20y_preholdout" \
  --macro-dir "$FWBG_WORKSPACE/data/evotrader/fx_s32_macro" \
  --frozen-genomes-npz results/s32_development_2014_2025h1/cma_committee_genomes.npz \
  --output-dir results/s33d_dry_run_2025h1
```

Der spätere einmalige Post-Mortem-Lauf verwendet dasselbe Kommando mit `--final-postmortem-2027`. Er bleibt vor `2027-01-01 00:00 UTC` gesperrt, wertet anschließend Positionen vom `2025-07-01` bis `2026-12-30` aus und liquidiert am `2026-12-31` um `10:00 NY`. Dafür muss `--dukascopy-dir` auf ein vollständiges Preisarchiv mit der historischen Datenreihe und Stundenkerzen bis zur Liquidation am `2026-12-31` zeigen; das oben verwendete `dukascopy_fx20y_preholdout`-Archiv reicht dafür nicht. Er schreibt `holdout_input_manifest.json`, `postmortem_summary.json`, `postmortem_cost_cases.csv` und `postmortem_report.md`; die repo-weite Einmal-Sperre wird erst nach dauerhaftem Schreiben aller vier Artefakte gesetzt.

Für den finalen Lauf ist ein eigenes, anfangs leeres Makro-Verzeichnis nötig, damit die vorregistrierten S-0032-Caches erhalten bleiben. Es wird ab `2027-01-01 00:00 UTC` so befüllt; vorher und in einem Verzeichnis mit anderem Cutoff bricht der Befehl ab:

```bash
uv run python scripts/fetch_s32_macro.py \
  --macro-dir "$FWBG_WORKSPACE/data/evotrader/fx_s33d_postmortem_macro" \
  --final-postmortem-2027
```

Die Verzögerungen (TFF 7, BIS 8 Kalendertage) sind dabei fest. Der Abruf speichert sie zusammen mit den Prüfsummen der Dateien in `macro_cutoff_audit.json`. Der Post-Mortem-Lauf startet nur, wenn dieses Audit vollständig ist und zu den Dateien passt.

### Korrekturen vor dem Post-Mortem (2026-12-23)

Diese drei Regeln weichen von S-0032 ab. Sie wurden festgelegt, bevor Holdout-Ergebnisse berechnet wurden, und gelten nur für den Post-Mortem-Lauf und neue Studien. Genome, Zeitraum und Kostenszenarien bleiben unverändert.

1. **Verspätete CFTC-Reports** (`cftc_release_calendar.py`): In den Shutdowns 2013, 2018/19 und 2025 und nach dem ION-Ausfall 2023 sowie an den Feiertagen Ende 2014 und 2020 erschienen Reports bis zu sieben Wochen nach dem Stichtag. Ein Report zählt jetzt frühestens am Tag nach seiner Veröffentlichung. Für 2013 und 2018/19 sind es angekündigte Termine; wo nur eine Woche genannt war, gilt deren letzter Arbeitstag. Ist der letzte Report älter als 28 Tage nach seiner Verfügbarkeit, handelt die Strategie nicht. Das trifft im Post-Mortem-Fenster auf Ende Oktober bis 19. November 2025 zu.
2. **Zwei Reports je Woche:** Seit Mitte Dezember 2026 veröffentlicht die CFTC Montags- und Mittwochsstände. Die 4- und 52-Wochen-Fenster zählen Zeilen, deshalb wird nur der erste Report jeder Woche verwendet.
3. **Fehlende Ausführungskerzen:** Fehlt einem Paar am Folgetag die 10:00-NY-Kerze, bleibt es am Entscheidungstag handelbar. Die Position wird zum nächsten vorhandenen Kurs mit dessen Spread aufgelöst; die Finanzierung der Wartezeit wird nicht berechnet. Rendite und Schließungskosten werden an den Tagen vor dieser Kerze gebucht, Exposure und Umschlag enden also etwas früher als bei einer echten Schließung. Eine vorhandene Kerze zählt immer, auch wenn ihr Vorfenster für ein neues Signal zu dünn ist oder ihr Tag wegen zu weniger Paare nicht im Signalraster liegt. Fehlt einem Paar die Schlusskerze am letzten Tag, bricht der Lauf ab, ohne die Einmal-Sperre zu verbrauchen.

Wer S-0032 mit den korrigierten CFTC-Terminen neu rechnen will, lädt die Makrodaten ohne `--registered-s32-lag` in ein neues Verzeichnis. Das ist ein neuer Lauf und zählt in `K_project`.
