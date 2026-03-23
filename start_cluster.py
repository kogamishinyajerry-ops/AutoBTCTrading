import subprocess
import sys
import time
import os
import signal
import socket

def is_port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0

def check_redis():
    print("🔍 正在检查本地 Redis 心跳总线...")
    if not is_port_in_use(6379):
        print("❌ [错误] 未检测到本地 Redis 服务 (端口 6379)。")
        print("💡 [方案 1] 如果您有 Docker，可以单独拉起 Redis：\n    docker run -d -p 6379:6379 --name nexus_redis redis:7-alpine")
        print("💡 [方案 2] 下载 Windows 版 Redis (如 Memurai) 并在本地后台运行。")
        print("等待 Redis 启动中 (按 Ctrl+C 取消)...")
        while not is_port_in_use(6379):
            time.sleep(2)
    print("✅ Redis 总线已就绪！\n")

def main():
    print("🚀 ========================================================")
    print("🚀 NEXUS-BTC 极速量化终端 - 本地集群一键启动引擎 (Native Mode)")
    print("🚀 ========================================================\n")
    
    check_redis()

    # Define the microservices to run
    services = [
        {"name": "INGESTION", "script": "backend/service_ingestion.py", "color": "\033[94m"},  # Blue
        {"name": "BRAIN", "script": "backend/service_brain.py", "color": "\033[95m"},      # Magenta
        {"name": "EXECUTOR", "script": "backend/service_executor.py", "color": "\033[93m"},   # Yellow
        {"name": "STORAGE", "script": "backend/service_storage.py", "color": "\033[96m"}     # Cyan
    ]

    processes = []
    
    # 强制将所有服务切到正确的环境中 (共享使用系统当前 Python 环境)
    env = os.environ.copy()
    env["REDIS_URL"] = "redis://localhost:6379/0"

    print("⚡ 正在点火发射 AI 微服务阵列...")
    try:
        for srv in services:
            print(f"{srv['color']}[STARTING]{srv['name']} 面板已通电...\033[0m")
            # 开启子进程
            p = subprocess.Popen(
                [sys.executable, srv['script']],
                env=env,
                # stdin=subprocess.DEVNULL,
            )
            processes.append((srv['name'], p))
            time.sleep(1) # stagger startups slightly
            
        print("\n🟢 所有 AI 核心节点已在后台全速并行运行。")
        print("🟢 前端控制台请访问: http://localhost:3000")
        print("\n⚠️  按 [Ctrl+C] 可一键紧急关停所有节点。\n")
        
        # Keep main thread alive to catch KeyboardInterrupt and wait for children
        for _, p in processes:
            p.wait()

    except KeyboardInterrupt:
        print("\n🛑 接收到全局关停指令，正在切断所有微服务电源...")
        for name, p in processes:
            print(f"关闭节点: {name} (PID: {p.pid})")
            p.terminate()
            
        # Give them a moment to exit gracefully
        time.sleep(1)
        for _, p in processes:
            if p.poll() is None:
                p.kill()
        print("🏁 集群已安全关闭。")

if __name__ == "__main__":
    # Ensure Windows ANSI colors work if passed through certain terminals
    os.system('color')
    main()
