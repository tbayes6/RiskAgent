# 10-K Risk Factor Agent - web app

A browser app for the final demo: pick a company, click **Analyze**, and see how its 10-K risk
factors changed between its last two filings, with the agent's cited summary and the evidence paragraphs.

## Option A - run it on your laptop (best for the live demo)
1. Install Python 3.11 or newer (python.org).
2. Open a terminal in this folder and run:
   pip install -r requirements.txt
3. Add your OpenAI key (same key as in Colab):
   - Mac:      export OPENAI_API_KEY="sk-..."
   - Windows:  set OPENAI_API_KEY=sk-...
4. Start the app:
   streamlit run app.py
   Your browser opens at http://localhost:8501.

## Option B - put it online with a link (Streamlit Community Cloud, free)
1. Create a GitHub repository and upload every file in this folder (all are under 25 MB). Do not unzip the .csv.gz file.
2. Go to share.streamlit.io, sign in with GitHub, click "Create app" and pick the repo and app.py.
3. In the app's Settings -> Secrets, add:
   OPENAI_API_KEY = "sk-..."
4. Share the link. Anyone who opens it uses your OpenAI key, so make the repo private
   or turn the app off after the presentation.

## Notes
- Without an API key the app still shows the chart and evidence paragraphs; only the written summary is skipped.
- Data files: topic_model.joblib (our saved model) and paragraphs_with_themes.csv.gz (compressed to fit GitHub's 25 MB upload limit; 33,979 paragraphs, FY2019-2025).
