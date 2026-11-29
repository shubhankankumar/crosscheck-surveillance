# One-command run with Podman (or Docker):
#   podman build -t crosscheck .
#   podman run --rm -p 8000:8000 -p 8001:8001 crosscheck                       # simulation
#   podman run --rm -p 8000:8000 -p 8001:8001 --env-file .env crosscheck --source live --attacks
# Then open http://localhost:8000

# Stage 1: build the C++ tracker and run its tests; the image fails to build if they fail.
FROM docker.io/library/python:3.12-alpine AS build
RUN apk add --no-cache g++ eigen-dev
WORKDIR /src
COPY core core
RUN mkdir bin \
 && g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -I/usr/include/eigen3 -static core/main.cpp -o bin/tracker \
 && g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -I/usr/include/eigen3 core/test_core.cpp -o bin/test_core \
 && bin/test_core

# Stage 2: just Python, the tracker binary and the page. No compiler, no secrets, not root.
# Alpine instead of Debian slim: ~70 MB smaller; the tracker is linked statically so it needs no C++ runtime.
FROM docker.io/library/python:3.12-alpine
WORKDIR /app
COPY requirements.txt .
# Libraries' own test folders and pip itself are never used at run time: drop them in the same layer.
RUN pip install --no-cache-dir -r requirements.txt \
 && find /usr/local/lib/python3.12/site-packages -depth -type d -name tests -exec rm -rf {} + \
 && pip uninstall -y pip
COPY --from=build /src/bin/tracker bin/tracker
COPY py py
COPY web web
COPY recordings/sample_frankfurt.jsonl recordings/
RUN adduser -D app && chown -R app /app
USER app
EXPOSE 8000 8001
ENTRYPOINT ["python", "-u", "py/server.py", "--host", "0.0.0.0"]
CMD ["--source", "sim"]
