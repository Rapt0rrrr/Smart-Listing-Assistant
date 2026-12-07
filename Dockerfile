FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --retries 15 --timeout 120 -r requirements.txt

COPY src/ ./src/
COPY data/ ./data/
COPY models/ ./models/

EXPOSE 8501

CMD ["streamlit", "run", "src/app.py", "--server.address=0.0.0.0", "--server.port=8501"]