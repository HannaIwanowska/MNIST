# syntax=docker/dockerfile:1
# ↑ Pierwsza linia mówi Dockerowi, której wersji składni Dockerfile użyć.
#   Dzięki niej działa opcja `--mount=type=cache` w poleceniach RUN niżej.

# =============================================================================
# 1. Obraz bazowy
# =============================================================================

# Każdy obraz Dockera buduje się "na czymś". Tu zaczynamy od gotowego, odchudzonego
# Linuksa (Debian) z zainstalowanym Pythonem 3.12, tą samą wersją co w .python-version.
# "slim" oznacza wersję bez zbędnych narzędzi systemowych, więc obraz jest mniejszy.
FROM python:3.12-slim

# Kopiujemy gotowe programy uv i uvx z oficjalnego obrazu uv prosto do /bin/.
# `COPY --from=<obraz>` bierze pliki z innego obrazu, więc nie trzeba instalować uv przez pip.
# Wersja 0.10.12 to ta sama, której używasz lokalnie.
COPY --from=ghcr.io/astral-sh/uv:0.10.12 /uv /uvx /bin/

# Zmienne środowiskowe sterujące zachowaniem uv i Pythona:
#   UV_COMPILE_BYTECODE=1  uv od razu kompiluje pliki .py do .pyc, więc kontener
#                          startuje szybciej (nie robi tego dopiero przy pierwszym imporcie).
#   UV_LINK_MODE=copy      pakiety z cache uv są kopiowane, a nie linkowane. Cache
#                          (patrz --mount niżej) leży w innym miejscu niż /app,
#                          więc linkowanie i tak by nie zadziałało, a uv wypisywałby ostrzeżenie.
#   UV_PYTHON_DOWNLOADS=0  uv ma użyć Pythona, który już jest w obrazie,
#                          zamiast ściągać własny.
#   PYTHONUNBUFFERED=1     Python wypisuje logi od razu, bez buforowania, więc
#                          widzisz je na bieżąco w `docker logs`.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    PYTHONUNBUFFERED=1

# Katalog roboczy w kontenerze (Docker sam go utworzy). Wszystkie kolejne
# polecenia COPY / RUN / CMD działają względem /app, tak jakby zrobić `cd /app`.
WORKDIR /app


# =============================================================================
# 2. Instalacja zależności (osobna warstwa, żeby rebuildy były szybkie)
# =============================================================================

# Docker zapisuje wynik każdego polecenia jako osobną "warstwę" i przy kolejnym
# buildzie używa jej ponownie (cache), jeśli pliki wejściowe się nie zmieniły.
# Dlatego najpierw kopiujemy TYLKO pliki z listą zależności. Dopóki pyproject.toml
# i uv.lock są takie same, ciężki krok z instalacją torcha NIE będzie
# powtarzany, nawet jeśli zmienisz kod w src/.
COPY pyproject.toml uv.lock .python-version ./

# Instalujemy zależności do wirtualnego środowiska /app/.venv.
# Kontener działa na Linuksie, więc dzięki markerom w [tool.uv.sources]
# w pyproject.toml uv bierze z uv.lock torcha w wersji CPU (bez bibliotek NVIDIA),
# a nie CUDA jak na Twoim Windowsie. Obraz jest przez to kilka razy mniejszy.
#   --mount=type=cache,...  katalog z cache uv jest przechowywany między buildami
#                           (poza obrazem), więc paczki nie są ściągane od nowa
#                           przy każdym buildzie.
#   --locked                instaluje dokładnie wersje z uv.lock. Jeśli uv.lock nie pasuje
#                           do pyproject.toml, build się przerwie, zamiast po cichu
#                           zmienić wersje.
#   --no-dev                pomija grupę dev (pytest, ipykernel), bo do serwowania
#                           API nie jest potrzebna.
#   --no-install-project    instaluje tylko zależności, bez samego pakietu `mnist`,
#                           bo jego kodu jeszcze nie skopiowaliśmy.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project


# =============================================================================
# 3. Kod aplikacji i model
# =============================================================================

# README.md jest potrzebny, bo pyproject.toml zawiera `readme = "README.md"`
# i bez tego pliku zbudowanie pakietu `mnist` się nie powiedzie.
COPY README.md ./

# Kod źródłowy: api.py, preprocess.py, data.py, static/index.html itd.
COPY src ./src

# Wyeksportowany model MLflow (MLmodel + data/model.pth), który ładuje api.py.
COPY models ./models

# Drugi `uv sync`, tym razem instaluje też sam pakiet `mnist`. Instalacja jest
# w trybie edytowalnym, czyli jako odnośnik do /app/src, dzięki czemu api.py
# znajduje folder models/ obok src/. Zależności już są, więc trwa to kilka sekund.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev


# =============================================================================
# 4. Ustawienia uruchomieniowe
# =============================================================================

#   PATH        dopisujemy /app/.venv/bin na początek, więc polecenia `uvicorn`
#               i `python` pochodzą z wirtualnego środowiska. To odpowiednik
#               "aktywowania" venv.
#   MODEL_PATH  api.py czyta tę zmienną, żeby wiedzieć, skąd załadować model.
#               Ustawiamy ją jawnie. Można ją nadpisać przy uruchomieniu:
#               `docker run -e MODEL_PATH=... `.
ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/mnist_model

# Domyślnie kontener działa jako root (administrator). Gdyby ktoś przejął aplikację,
# miałby pełne uprawnienia w kontenerze. Dlatego tworzymy zwykłego użytkownika
# `appuser` i od tej linii wszystko działa jako on. Pliki w /app należą do roota,
# ale appuser może je czytać, a do serwowania API to wystarcza.
RUN useradd --create-home appuser
USER appuser

# Informacja (dokumentacja), że aplikacja słucha na porcie 8000. Samo EXPOSE
# niczego nie otwiera. Port trzeba wystawić przy uruchomieniu: `docker run -p 8000:8000 ...`.
EXPOSE 8000

# Polecenie uruchamiane przy starcie kontenera: serwer uvicorn z obiektem `app`
# (FastAPI) z modułu mnist.api.
#   --host 0.0.0.0  słuchaj na wszystkich interfejsach sieciowych. Z domyślnym
#                   127.0.0.1 serwer byłby osiągalny tylko z wnętrza kontenera,
#                   a nie z Twojej przeglądarki.
#   --port 8000     ten sam port co w EXPOSE.
# Zapis w nawiasach [...] (tzw. exec form) uruchamia uvicorn bezpośrednio, bez
# powłoki pośrodku, więc poprawnie dostaje sygnał zatrzymania od `docker stop`.
CMD ["uvicorn", "mnist.api:app", "--host", "0.0.0.0", "--port", "8000"]
