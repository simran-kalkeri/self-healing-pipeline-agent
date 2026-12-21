FROM python:3.12-slim
WORKDIR /srv
COPY app ./app
COPY results ./results
RUN pip install --no-cache-dir -r app/requirements.txt && useradd --create-home app
USER app
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
