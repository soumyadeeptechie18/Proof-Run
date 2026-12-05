FROM python:3.11-slim

# Keep Python clean inside read-only containers:
# - PYTHONDONTWRITEBYTECODE: avoid creating __pycache__ directories
# - PYTHONUNBUFFERED: flush prints immediately before timeouts can cut them off
# - PYTHONIOENCODING: prevent Unicode crashes when printing symbols or emojis
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8

# Install pytest into the image so containers never need internet access at runtime
RUN pip install --no-cache-dir "pytest>=8.0,<9.0"

# Create a low-privilege non-root user to run untrusted code
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin sandbox

WORKDIR /workspace
USER sandbox
