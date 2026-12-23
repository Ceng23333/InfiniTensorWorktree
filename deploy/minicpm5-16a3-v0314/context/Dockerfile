FROM dl-vllm-v0.21.0-docker-image:MR-4.1.2-202606032315-ubuntu22.04-x86_64-20260603
LABEL org.opencontainers.image.title="InfiniStack QY c610" \
      org.opencontainers.image.version="0.0.1a0+qy.c610.4.3.0" \
      org.opencontainers.image.revision="c0095769caed8d231de39bf2608c2b1f24ce71e0" \
      org.opencontainers.image.source="https://github.com/Ceng23333/InfiniTensorWorktree/tree/v2026.12.23-minicpm5-16a3-qy-main-paged-c610"
WORKDIR /opt/infinistack
COPY *.whl SHA256SUMS ./
RUN sha256sum -c SHA256SUMS && \
    python3 -m pip install --no-index --no-cache-dir --disable-pip-version-check --no-deps ./*.whl && \
    rm ./*.whl
COPY entrypoint.sh verify.py native.sha256 ./
ENV OMP_NUM_THREADS=2 INFINILM_SERVER_REQUEST_TIMEOUT=3600 PYTHONUNBUFFERED=1
RUN chmod 755 entrypoint.sh && python3 verify.py --metadata
STOPSIGNAL SIGINT
HEALTHCHECK --interval=30s --timeout=8s --start-period=180s --retries=3 CMD curl -fsS --max-time 6 http://127.0.0.1:18193/v1/models >/dev/null || exit 1
ENTRYPOINT ["/opt/infinistack/entrypoint.sh"]
CMD ["serve"]
