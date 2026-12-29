FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY small_model ./small_model
COPY data ./data
RUN python -m small_model.train
EXPOSE 8000
CMD ["python", "-m", "small_model.api", "--host", "0.0.0.0"]
