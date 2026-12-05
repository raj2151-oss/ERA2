# Equity Research Agent: deployment guide

A free Streamlit dashboard for equity research. Search any NSE or BSE company by name or ticker. The app fetches statements and price
from Yahoo Finance, scores the company on the 19-metric EIIS framework plus 22 advanced ratios and a 30-ratio library, and explains every
metric in plain English. It also has market-risk metrics, a return simulation, investor-type scorecards, sector peer comparison and an optional AI chat agent.

THIS ZIP CONTAINS ONLY WHAT YOU NEED
- app.py            the whole application (engine and TCS/TMPV data are inside it)
- requirements.txt  the libraries Streamlit installs
- README.md         this guide

## A. Put the files on GitHub (about 3 minutes)
1. Unzip this file on your computer. You get a folder with app.py, requirements.txt and README.md.
2. Sign in at github.com (create a free account if needed).
3. Click "+" (top right) > "New repository". Name it equity-research-agent. Choose Public. Click "Create repository".
4. On the new repository page click "uploading an existing file" (or Add file > Upload files).
5. Drag app.py and requirements.txt into the page. Upload the FILES, not the zip and not the outer folder.
6. Click "Commit changes".
7. Check the repository front page: app.py and requirements.txt must be listed at the top level.

## B. Deploy on Streamlit Community Cloud (about 3 minutes plus build time)
1. Go to share.streamlit.io and click "Continue with GitHub". Authorize access.
2. Click "Create app" > "Deploy a public app from GitHub".
3. Repository: your-username/equity-research-agent. Branch: main. Main file path: app.py.
4. App URL: choose a name, for example equityresearchagent.
5. (Optional) click "Advanced settings" and choose Python 3.12.
6. Click "Deploy". The first build takes 2 to 5 minutes.
7. Your dashboard opens at https://<name>.streamlit.app. Share that link.

## C. Test it
1. The page opens on TCS (verified filing data). Type "infosys" in the search box, pick Infosys from the list, and wait a few seconds for live data.
2. Try a BSE code such as 500325, or a full ticker such as RELIANCE.NS.
3. Read the plain-English summary, then open the tabs: Metrics explained, Financial trends, Valuation & decision, Market risk, Peers, Ask the agent, Data.
4. Open "Settings" to change assumptions or enter related-party and governance inputs from the annual report.

## D. Optional: switch on the AI chat agent
1. Get an Anthropic API key (console.anthropic.com). This is a paid service; the rest of the dashboard is free.
2. In Streamlit open your app > Manage app (bottom right) > three dots > Settings > Secrets.
3. Paste:
       ANTHROPIC_API_KEY = "your-key-here"
   Optional: ANTHROPIC_MODEL = "claude-sonnet-5-5"
4. Save. The "Ask the agent" tab becomes a chat. Without a key it shows a ready-made prompt you can paste into any AI assistant.

## E. Updating the app later
Open a file in GitHub, click the pencil icon, edit, Commit changes. Streamlit redeploys in about a minute.
To restart manually: Manage app > three dots > Reboot app.

## F. Run on your own computer instead
1. Install Python 3.10 or newer.
2. In the unzipped folder run:  pip install -r requirements.txt
3. Then run:  streamlit run app.py   (opens at http://localhost:8501)

## G. Troubleshooting
- "ModuleNotFoundError: No module named X": requirements.txt is missing, misspelled, or not at the top level of the repository.
- "File not found: app.py": the files went into a subfolder. Set Main file path to folder/app.py or re-upload at the top level.
- Search returns nothing or data fails to load: Yahoo sometimes rate-limits shared servers. Wait a few minutes, retry, or use Curated or Upload JSON.
- Warnings about "not found, set to 0": Yahoo lacks that line for the company. Check the figure in the annual report.
- App is asleep: free apps sleep after days without visitors. Open the link and click "Yes, get this app back up".
- For any other error: Manage app > read the last lines of the log.

## H. What to know before relying on it
Yahoo Finance is an aggregator; verify key lines against NSE/BSE filings and the annual report. Banks and NBFCs need a different model.
Related-party and governance inputs come from the annual report and are entered in the sidebar. REM, Ohlson, Fulmer and KZ are not implemented.
Thresholds are starting heuristics. This is a screening aid, not investment advice.

## Banks, NBFCs and other financial companies
Search any bank or NBFC and the app switches automatically to a dedicated financial-company mode with six pillars: asset quality, capital and liquidity,
profitability, growth, valuation (P/B against justified P/B) and stability and market risk. Yahoo does not carry NPAs, capital adequacy, CASA or provision coverage:
enter them in Settings (from the annual report or investor presentation) to complete the asset-quality and capital scores. Insurers are routed to the same mode,
but loan and deposit metrics will show n/a because the model is built for lenders.
