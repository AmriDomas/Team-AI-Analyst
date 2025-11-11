FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y build-essential libpq-dev curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt

# --- Stabilize pip and mirrors ---
RUN pip install --upgrade pip
RUN pip config set global.index-url https://pypi.org/simple
RUN pip config set global.timeout 120
RUN pip config set global.retries 5
RUN pip config set global.progress_bar off

# --- Preinstall heavy deps first ---
RUN pip install --no-cache-dir faiss-cpu pyarrow

# --- Install remaining packages ---
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
