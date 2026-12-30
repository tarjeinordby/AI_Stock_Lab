# Jegerboten

Kjøper aksjer med lekepenger og måler om AI-valg slår tilfeldige valg.

**Startet** 30. desember 2026 som prøvekjøring med tilfeldige valg. `enabled: false` i `config.yml` stopper boten. AI er avslått til `ai_enabled: true`. Alle regler og grenser står i den filen.

## Hvordan den virker

- **Kravene:** Selskaper i S&P 400 og 600 som er verdt 300 millioner til 5 milliarder dollar, tjener penger, har lite gjeld og er rimelig priset. Bank, forsikring og eiendom er utelatt.
- **Jegerboten:** AI leser rapportene, gir alle kandidatene poeng, og boten kjøper de beste. 20 aksjer, høyst 4 per sektor.
- **Loddtrekningene:** 100 porteføljer med samme krav og regler, men tilfeldige valg.
- **AI-speideren:** Egen portefølje. AI leter etter temaer og selskaper på nettet og X. Høyst 2 kjøp i uken. Måles mot 100 tilfeldige trekninger i samme sektor og størrelse, og mot sektorfond kjøpt samme dag.
- **Salg:** 35 % fall fra høyeste sluttkurs, eller to kvartaler på rad med tap. Speideren selger også etter et år hvis aksjen ligger bak S&P 500. Nyheter selger aldri noe.
- **Brems:** 40 % fall fra toppen stopper nye kjøp i seks måneder. 50 % stopper boten til et menneske har sett på det.

En beslutning tatt etter stengetid utføres alltid til neste åpningskurs. Kostnaden er 0,25 % per handel.

## Filer

| Fil | Innhold |
|---|---|
| `bot.py` | Daglig kjøring, månedlig valg, speideren, nyhetssjekk |
| `engine.py` | Porteføljereglene |
| `universe.py`, `sec.py`, `prices.py` | Selskaper, regnskap og kurser |
| `ai.py`, `news.py`, `xapi.py` | AI, nyheter og X |
| `replay.py` | Kjører boten på gamle kurser, uten AI |
| `report.py`, `common.py` | Meldinger, lagring og kostnadstak |

Resultatene lagres i `data_hunter/`. Tekster fra X lagres aldri, bare antall, id-er og AI-ens egne notater.

## Nøkler (GitHub secrets)

| Navn | Til |
|---|---|
| `ANTHROPIC_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Finnes fra før |
| `SEC_USER_AGENT` | Rapporttekster og innsidekjøp. SEC krever navn og kontaktadresse |
| `X_BEARER_TOKEN` | X. Uten den hoppes X over |

## Kjøring

```
python -m hunter.bot start          # prøvekjøring
python -m hunter.bot resume         # opphever stoppen etter 50 % fall
python -m hunter.bot start --real   # arkiverer prøven og starter målingen
python -m hunter.bot daily
python -m hunter.bot news
python -m hunter.bot check          # AI vurderer ti selskaper, kjøper ingenting
```
