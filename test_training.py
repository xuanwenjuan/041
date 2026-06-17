import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.services import TrainingService
from backend.config import settings


def main():
    print("=" * 60)
    print("微电网MARL训练 - 快速测试")
    print("=" * 60)

    service = TrainingService()
    print("\n[1/3] 初始化环境和算法...")
    if not service.initialize(use_storage=False):
        print("初始化失败!")
        return
    print("初始化完成!")

    print("\n[2/3] 运行推理测试（模拟1天24小时）...")
    history = service.simulate_episode(max_steps=24)
    total_reward = sum(step.get("rewards", {}).get("pv", 0) for step in history[1:])
    print(f"总奖励: {total_reward:.2f}")
    print(f"模拟步数: {len(history) - 1}")

    if len(history) > 1:
        last = history[-1]
        print(f"\n最终状态:")
        print(f"  - 光伏输出: {last.get('pv_output', 0):.2f} kW")
        print(f"  - 储能SOC: {last.get('soc', 0) * 100:.1f}%")
        print(f"  - 柴油机出力: {last.get('diesel_output', 0):.2f} kW")
        print(f"  - 柔性负荷: {last.get('flex_load', 0):.2f} kW")
        print(f"  - 电网交互: {last.get('grid_power', 0):.2f} kW")
        print(f"  - 电压标幺值: {last.get('voltage_pu', 1.0):.4f} pu")
        print(f"  - 运行成本: {last.get('cost', 0):.2f}")

    print("\n[3/3] 启动短训练（10 episodes）...")

    def on_episode_end(episode, data):
        avg_r = data["total_reward"] / max(1, data["steps"])
        print(f"  Episode {episode:3d} | Reward: {data['total_reward']:8.2f} | Avg/Step: {avg_r:6.2f}")

    service.set_callbacks(on_episode_end=on_episode_end)
    service.start_training(total_episodes=10, save_interval=100)

    import time
    while service.is_training:
        time.sleep(0.5)

    print("\n训练完成!")
    print("\n所有测试通过!")


if __name__ == "__main__":
    main()
