# Pothik — Cloud VPC-Style Docker, Nginx & FastAPI Setup

This repository contains the Dockerized setup for **Pothik**, designed to simulate a cloud **Public / Private VPC** architecture using isolated Docker networks (`public_net` and `private_net`), an **Nginx** frontend/reverse-proxy tier, and a **FastAPI** backend service.

## Architecture Overview

- **Public Tier (`public_net`):** Serves the web frontend (`frontend/index.html`) and handles reverse proxying / API routing through **Nginx** (`frontend/nginx.conf`).
- **Private Tier (`private_net`):** Runs the **FastAPI** backend (`backend/app.py`) isolated from direct external exposure.
- **Container Orchestration:** Defined in `docker-compose.yml` along with `frontend/Dockerfile` and `backend/Dockerfile`.

## Prerequisites

- **Docker** and **Docker Compose** (`docker compose`) installed on the host system.
- Model/weights file (such as `best.pt`, if excluded by `.gitignore`) placed in the expected directory before starting the services.

## How to Run

### 1. Clone the repository
git clone git@github.com:mohiul000/pothik-cloud-vpc.git && cd pothik-cloud-vpc

### 2. Build and start the containers
docker compose up -d --build

### 3. Verify running containers and inspect logs
docker compose ps && docker compose logs -f

### 4. Stop and remove containers
docker compose down

## Notes

- Any separate experimental or benchmarking files present in the repository belong to independent work and do not interfere with the Docker, Nginx, and FastAPI setup.
