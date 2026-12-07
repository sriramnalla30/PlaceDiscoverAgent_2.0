# PlaceDiscoverAgent 2.0

A place-finding assistant for people in India. A **coordinator** agent talks to the person and keeps control of the flow. A **scout** agent turns the request into a Google Maps search (it finds the map pin, runs the scraper) and the page shows every place with all its data: rating, reviews, opening hours (open or closed right now), distance, phone, links, and everything else Google returned. The project also holds the evals and the simulator that test the agents.

**Live:** https://ramplacesearch.netlify.app

![Follow-up answer with two places side by side, next to the full list of results](screenshots/app-compare.jpg)

*Ask a follow-up question and an **answer agent** reads the saved results. When you compare places, a box under the reply can set them side by side, and the full list stays open on the right.*

---

## The app

### Start with one sentence

![Home screen with example searches and a card showing what Scout can do](screenshots/app-home.jpg)

### Results you can act on

![Results page with summary numbers, top picks, filters, place cards and the steps the agents took](screenshots/app-results.jpg)

Summary numbers, the best, most reviewed and closest places, sorting and filters, and one card per place with call and directions buttons. The panel on the right shows each step the agents took.

### The results panel

Ask a question about the places and the list moves into a panel on the right, so you can chat and look through the places at the same time.

![Two searches open as tabs in the right-hand panel, next to a side-by-side comparison in the chat](screenshots/panel-tabs.jpg)

*Ask about two searches and both stay in the panel, as tabs.*

![A place card opened in the panel, with the hours for each day and everything the search returned](screenshots/panel-details.jpg)

*Each card opens to show the week's hours and everything the search returned.*

#### The whole panel, top to bottom

One search with 20 places, shown in full and cut into columns so it fits this page. Click a picture to see it at full size.

![The panel from its header down to place 9: summary numbers, top picks, filters and place cards](screenshots/panel-whole-1.jpg)

![Places 10 to 20 and the download buttons at the end of the panel](screenshots/panel-whole-2.jpg)

### On a phone

<p align="center">
  <img src="screenshots/phone-home.jpg" width="300" alt="Home screen on a phone">
  &nbsp;&nbsp;&nbsp;
  <img src="screenshots/phone-list.jpg" width="300" alt="List of results on a phone">
</p>

---

## The simulator

A fake user types into the chat page, answers the coordinator's questions, and is then checked on what the agents did.

### Test cases

![Test cases, each with what the fake user types, what is expected and the last result](screenshots/simulator-cases.jpg)

### Watching a run

![A finished run with the arguments built for the search tool and all nine checks passed](screenshots/simulator-run.jpg)

The card at the bottom left lists every check for the run. The run page uses the simulator's own copy of the chat page, which is an older design than the app's current one.

### All runs

![Totals of passed, failed and errored runs above a table of every run](screenshots/simulator-runs.jpg)

### Timeline

![Step-by-step view of who sent what to whom between the person, the coordinator, the scout agent and its tools](screenshots/simulator-timeline.jpg)

Each step names who is talking to whom, what they were given and what they returned.

---

## The evals dashboard

### Seven evals

![One card per eval with its pass, fail and review counts](screenshots/evals-summary.jpg)

### Every session against every eval

![Table with one row per chat session and one column per eval](screenshots/evals-table.jpg)

### Why a result failed

![Side panel showing the reply that was judged, the scores and the reason it failed](screenshots/evals-detail.jpg)

Press any result to see what was checked and why it got that verdict.

---

## Older versions

The earlier versions of this project (SerpStack search, review analysis and SMS negotiation) are kept on the branch [`older-version`](https://github.com/sriramnalla30/PlaceDiscoverAgent_2.0/tree/older-version) and in this repository's history.

**Video Demo:** https://drive.google.com/file/d/1HZJYOx-oEaGraIHzRkI5JS-NOYnM-SDk/view?usp=drive_link

**Concepts Explained:** https://drive.google.com/file/d/1piOMcCW5CnnaE6LSVltsSZVLI1VurMfT/view?usp=drive_link

---

## What is in this repository

| Folder | What it is |
|---|---|
| `Place_Discover_Negotiating-AGENT/` | The app: coordinator and scout agents (LangGraph, Groq), the Google Maps search, the chat page, deployment files. Its own `README.md` explains it. |
| `simulator/` | A fake user that drives the app, a dashboard of test cases, run pages and the Evals page. |
| `evals suit/` | Evals for the coordinator and scout agents, one folder each. `evals.md` describes them. |
| `documentary/` | Notes on the problems met while building it, and ideas. |

The folders sit side by side on purpose: the simulator and the evals find the app's `.env` and virtual environment in `../Place_Discover_Negotiating-AGENT`.

## Run it

```powershell
cd Place_Discover_Negotiating-AGENT
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m playwright install chromium
copy .env.example .env        # then add GROQ_API_KEY
.\.venv\Scripts\python.exe -m app.server      # http://127.0.0.1:8000
```

The Google Maps scraper binary (`gmaps`, gosom google-maps-scraper v1.18.1) goes in `Place_Discover_Negotiating-AGENT/bin/`, or set `GMAPS_BIN`. `Place_Discover_Negotiating-AGENT/run.txt` lists the servers and how to start each.

## Deployment

The page runs on Netlify and the API on Render (a Docker image with Chromium and the scraper). See `Place_Discover_Negotiating-AGENT/docs/DEPLOYMENT.md`.

## Tests

```powershell
cd Place_Discover_Negotiating-AGENT
.\.venv\Scripts\python.exe -m unittest discover -s tests -v     # offline: no model, no network
```

The evals need Langfuse and Gemini keys in the app's `.env`; see `evals suit/evals.md`.

---

**Repository:** [github.com/sriramnalla30/PlaceDiscoverAgent_2.0](https://github.com/sriramnalla30/PlaceDiscoverAgent_2.0)
