FROM ryukinix/pdm:3.11.2

COPY pyproject.toml setup.cfg pdm.lock /app/
RUN pdm install --no-self -G web

ADD README.md setup.py /app/
COPY egsis /app/egsis
COPY datasets/grabcut/data /app/datasets/grabcut/data
RUN pdm install --no-editable -G web

RUN chmod -R 777 /app /tmp
EXPOSE 8877
CMD ["egsis", "web", "--host", "0.0.0.0", "--port", "8877"]
