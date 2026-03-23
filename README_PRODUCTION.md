# Nexus-BTC: Production Deployment Guide

## Architecture Overview
Nexus-BTC has evolved from a monolithic testbed into a **distributed, self-evolving High-Frequency-Trading (HFT) microservices architecture**. For maximum performance, uptime, and modularity, the system runs on Docker Compose, splitting responsibilities across dedicated containers connected by a sub-1ms Redis Streams memory bus and an asynchronous TimescaleDB historical data lake.

### Deployed Services
1. **`nexus-ingestion`**: Connects to Exchange WebSockets (CCXT Pro), normalizes incoming tick and orderbook data, and pipes it into the Redis memory bus.
2. **`nexus-brain`**: The AI Inference engine. Subscribes to the live Orderbook stream, calculates multi-factor matrices (OIB, EMA, RSI) in sub-millisecond timeframes, and broadcasts execution signals.
3. **`nexus-executor`**: The trigger mechanism. Subscribes to signals, applies the Global Kill Switch and Max Loss constraints from the UI, and issues real exchange orders.
4. **`nexus-storage`**: Subscribes to the ingestion funnel and bulk-writes structured Tick data asynchronously into the PostgreSQL data lake for later learning.
5. **`nexus-evolution`**: Wakes up daily to perform unsupervised Walk-Forward Cross Validation on newly accumulated data, pushing hot-reloaded weights to the `nexus-brain` without downtime.
6. **`nexus-ui`**: A React/Next.js dashboard with WebGL 3D order flow and natural language strategy explanations, serving as the command cockpit.
7. **`timescaledb`**: Persistent time-series database.
8. **`redis-bus`**: A RAM-only Redis instance configured for zero-persistence and maximum bandwidth, serving as the nervous system.

---

## Deployment Instructions

### Prerequisites
* Docker & Docker Compose V2 installed.
* At least 4GB of RAM (8GB+ recommended for live AI training).

### 1. Configure the Environment
Copy the example environment template or create a `.env` in the root folder with the following production keys.

```env
# Database Credentials
DB_PASS=SuperSecurePassword123

# Exchange API Keys (Binance / Bitget / OKX)
BINANCE_API_KEY=your_read_write_api_key_here
BINANCE_SECRET=your_read_write_api_secret_here

# Alerting (Optional)
TELEGRAM_BOT_TOKEN=bot_token
TELEGRAM_CHAT_ID=chat_id
```

### 2. Build and Launch
Initiate the entire cluster. Docker Compose will automatically build the multi-stage Linux `Dockerfile` for Python backend dependencies and the Next.js frontend production bundle.

```bash
docker-compose up -d --build
```

### 3. Verify Health States
Check if all microservices successfully synchronized:
```bash
docker-compose ps
docker-compose logs -f nexus-brain
```

### 4. Access the Cockpit
Navigate to **http://localhost:3000** to access the live High-Frequency Trading terminal. 

> [!WARNING]
> By default, the interface runs in **PAPER AUTO ACCOUNT** mode. To enable Live Trading execution, you must use the UI Control Panel, toggle "LIVE TRADING", and ensure your `.env` contains valid Exchange API parameters with trading permissions.

---

## Troubleshooting & Emergency Protocols

### The Global Kill Switch
If the AI system behaves erratically in turbulent market conditions, click the red **EMERGENCY HALT** button in the top-right Control Panel of the UI. This permanently switches `nexus-executor` into a dropped-execution state without restarting the container, safely preserving market data history and active WebSockets.

### Resetting the AI Configuration
To force the AI to forget the hot-reloaded daily hyperparameters and revert to the `AnalysisBrain` baseline defaults:
```bash
docker-compose restart nexus-brain
```
