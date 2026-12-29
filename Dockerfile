FROM python:3.12-slim-bookworm
ARG PSYKI_VERSION
EXPOSE 8888
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless && apt-get clean
RUN python -m pip install --no-cache-dir jupyter "psyki==$PSYKI_VERSION"
WORKDIR /notebook
CMD ["jupyter", "notebook", "--allow-root", "--no-browser", "--ip=0.0.0.0"]
