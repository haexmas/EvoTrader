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
  --macro-dir "$FWBG_WORKSPACE/data/evotrader/fx_s32_macro"

# Schritt 2: vorregistrierten Walk-Forward S-0032 (2014-2025H1) starten
FWBG_WORKSPACE="$FWBG_WORKSPACE" uv run python scripts/run_s32_study.py \
  --dukascopy-dir "$FWBG_WORKSPACE/data/evotrader/dukascopy_fx20y_preholdout" \
  --macro-dir "$FWBG_WORKSPACE/data/evotrader/fx_s32_macro" \
  --output-dir "$FWBG_WORKSPACE/test_results/fx_s32_tff_bis_hysteresis" \
  --prior-project-arms 206
```
