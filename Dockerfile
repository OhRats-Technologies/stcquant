FROM golang:1.27.5-alpine AS builder

WORKDIR /build
COPY deploy/server/go.mod deploy/server/main.go ./
RUN CGO_ENABLED=0 go build -o /app/stcquant-server .

FROM alpine:3.25
WORKDIR /app
RUN apk upgrade --no-cache \
    && addgroup -g 1000 appuser && adduser -D -u 1000 -G appuser appuser
COPY --from=builder /app/stcquant-server ./stcquant-server
COPY site/ /srv/site/
RUN chown -R appuser:appuser /app /srv/site
USER appuser
ENV SITE_DIR=/srv/site PORT=8080
EXPOSE 8080
CMD ["./stcquant-server"]
