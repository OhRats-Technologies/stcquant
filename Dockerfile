FROM python:3.14-alpine

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WATER_HOST=0.0.0.0 \
    WATER_PORT=8080 \
    WATER_HOME=/data

WORKDIR /app

RUN addgroup -g 1000 appuser \
    && adduser -D -u 1000 -G appuser appuser \
    && mkdir -p /data \
    && chown -R appuser:appuser /data

COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -q -O /dev/null http://127.0.0.1:8080/ || exit 1

CMD ["sh", "-c", "if [ -z \"${WATER_PASSWORD:-}\" ] && [ -n \"${SITE_PASSWORD:-}\" ]; then export WATER_PASSWORD=\"$SITE_PASSWORD\"; fi; exec python -m water_server"]
