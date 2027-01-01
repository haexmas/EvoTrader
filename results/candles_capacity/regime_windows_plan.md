# Nächste Forschungsfrage · rollende Trainingszeiträume

## Hypothese

FX-Märkte verändern sich. Ältere Daten können zusätzliche Beispiele liefern und zugleich überholte Muster einbringen. Zu prüfen ist, ob ein jährlich erneuertes Kerzenmodell mit einem begrenzten jüngeren Fenster besser generalisiert als ein Modell, das die gesamte verfügbare Vorgeschichte nutzt.

## Geplanter Vergleich

- Erste Runde nur H1, auf denselben fünf Hauptpaaren. So bleibt der Versuch breit über Märkte, aber von den drei Zeitachsen überschaubar.
- Ein-Paar-Training je Hauptpaar, feste Kerzenarchitektur mit 8 verborgenen Einheiten und 188 Parametern, fester Rückblick von 128 Kerzen.
- Testjahre sind 2019–2024. Für jedes Testjahr Y ist Y−1 ausschließlich Validierung; das Trainingsfenster endet Ende Y−2. Die Größen 3, 5 und 10 zählen volle Kalenderjahre direkt vor dem Validierungsjahr. „Gesamthistorie“ nutzt alle verfügbaren Balken ab 2010 bis Ende Y−2.
- Jedes Fenster erhält dasselbe Populations-, Generations- und Episodenbudget sowie drei Seeds. Mehr Historie erhöht also die Auswahl möglicher Abschnitte, nicht die Zahl der Fitnessbewertungen.
- Die gemeinsame Kerzenhistorie beginnt 2010. Bei frühen Testjahren ist daher das nominelle 10-Jahresfenster kürzer und kann mit „gesamte Vorgeschichte“ zusammenfallen; jedes Modell protokolliert die tatsächlichen Start- und Endzeitpunkte.
- Vorab definierte Referenz: einmal auf die gesamte Historie 2010–2017 trainierte 188-Parameter-Gewichte mit Validierung 2018, die danach unverändert auf allen Testjahren laufen. Diese Gewichte sind zugleich die „gesamte Historie“-Variante für 2019.
- Primärer Vergleich: jährliche Renditen nach derselben Kostenregel, positive Testjahre, Trades, Drawdown, Verzögerung und 1,5x/2x Kostenstress.
- M15 und H4 folgen nur als eigene zweite Runde, falls H1 einen belastbaren Hinweis auf einen Fenstereffekt zeigt.

## Schutz vor Informationsleck

Für ein Testjahr Y endet jede Trainings- und Validierungsbeobachtung vor dem ersten Balken von Y. Der Simulator setzt die Position am Jahresanfang zurück. Fenster werden nur verwendet, wenn die Datendeckung vollständig ist. Die Modellgewichte und Auswahlregeln werden vor dem Öffnen des jeweiligen Testjahrs gespeichert. Jede Änderung nach einem Testjahr gilt als neue Versuchsvariante und wird protokolliert. Das jährliche Validierungsjahr ist in allen Fenstern dasselbe; es wird nicht in die Fitness-Trainingsabschnitte gemischt.

## Zweite Frage, getrennt auswerten

Erst nach dem Vergleich der Fensterlängen wird geprüft, ob ein jährlicher Neustart besser ist als eine vorsichtige Fortsetzung der Vorjahresgewichte. Diese Anpassungsmethode erhält einen eigenen Versuchseintrag. Fensterlänge und Warmstart werden nicht gleichzeitig optimiert, damit ihre Effekte unterscheidbar bleiben.

## Zeitliche Einschränkung

Der bestehende Kerzenversuch hat 2020–2024 bereits zur Auswahl und Prüfung verwendet. Diese Jahre eignen sich für eine retrospektive Analyse von Regimewechseln, aber nicht mehr als unberührter Gesamtprojekt-Holdout. Daten ab 2025 wurden in anderen EvoTrader-Forschungszweigen betrachtet. Ein späterer Test kann daher nur als neuer, vorab festgelegter Kerzenvergleich beschrieben werden, nicht als bislang ungesehener Gesamtprojektzeitraum.
